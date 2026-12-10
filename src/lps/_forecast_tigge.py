"""Offline single-file ECDS TIGGE decoding for the historical Atlas route.

Derived from monsoon-low-atlas b3aef8c, TiggeAdapter._read_fields and
_load_member in forecast_pipeline/sources.py, plus forecast_core.py.
These specific numerical conventions are confined to checksummed replays.
"""
from __future__ import annotations

import hashlib
import math
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np

from ._forecast_v56 import EARTH_RADIUS_KM, ForecastTrackingResult, track_fields
from .fields import interpolate_hourly

GRID_LATS = np.arange(-15, 46, dtype=np.float32)
GRID_LONS = np.arange(45, 121, dtype=np.float32)
LEVELS = (850, 700, 500)
FieldKey = tuple[str, int, str, int]


def _indices(source: np.ndarray, target: np.ndarray) -> np.ndarray:
    """Match the original nearest-neighbour sampling and tie order."""
    order = np.argsort(source)
    indices = order[np.abs(source[order, None] - target[None, :]).argmin(axis=0)]
    if np.max(np.abs(source[indices] - target)) > 0.51:
        raise ValueError("TIGGE field does not cover the 1-degree Atlas domain")
    return indices


def _decode(ec: Any, handle: int, name: str) -> np.ndarray:
    if ec.codes_get(handle, "gridType") not in {"regular_ll", "regular_gg"}:
        raise ValueError("Expected a regular latitude/longitude TIGGE grid")
    shape = int(ec.codes_get(handle, "Nj")), int(ec.codes_get(handle, "Ni"))

    def array(key: str) -> np.ndarray:
        return np.asarray(ec.codes_get_array(handle, key), dtype=np.float64).reshape(shape)

    lat, lon = array("latitudes"), np.mod(array("longitudes"), 360.0)
    if not (np.all(lat == lat[:, :1]) and np.all(lon == lon[:1, :])):
        raise ValueError("Unsupported TIGGE scanning order")
    rows = _indices(lat[:, 0], GRID_LATS)
    cols = _indices(lon[0, :], GRID_LONS)
    values = array("values")[np.ix_(rows, cols)].astype(np.float32)
    if not np.isfinite(values).all() or (
        ec.codes_get(handle, "bitmapPresent") and (values == ec.codes_get(handle, "missingValue")).any()
    ):
        raise ValueError(f"Missing values on the historical TIGGE grid in {name}")
    if name == "msl":
        return values / 100.0 if float(np.nanmedian(values)) > 2_000 else values
    if name == "tp":
        units = str(ec.codes_get(handle, "units")).lower().replace(" ", "")
        values = np.maximum(values, 0.0)
        # Enforce the archived magnitude heuristic here only, even for kg m-2.
        if units in {"m", "metres", "metre"} or float(np.nanmax(values)) < 5.0:
            return values * 1000.0
    return values


def read_fields(
    path: Path, cycle: datetime, members: list[str], steps: list[int]
) -> tuple[dict[FieldKey, np.ndarray], str, str]:
    """Decode requested members and reject conflicting duplicates before resampling."""
    try:
        import eccodes as ec
    except ImportError as exc:
        raise ImportError("Install eccodes to replay a TIGGE GRIB file") from exc

    fields: dict[FieldKey, np.ndarray] = {}
    digests: dict[FieldKey, bytes] = {}
    origins: set[str] = set()
    with path.open("rb") as stream:
        while (handle := ec.codes_grib_new_from_file(stream)) is not None:
            try:
                def get(key: str) -> Any:
                    return ec.codes_get(handle, key)

                if (int(get("dataDate")), int(get("dataTime"))) != (
                    int(cycle.strftime("%Y%m%d")), int(cycle.strftime("%H%M"))
                ):
                    raise ValueError("TIGGE header date disagrees with the requested cycle")
                origins.add(str(get("centre")))
                kind = str(get("type"))
                if kind == "pf":
                    member = f'p{int(get("perturbationNumber")):02d}'
                elif kind in {"cf", "fc"}:
                    member = "c00" if kind == "cf" else "h00"
                else:
                    raise ValueError(f"Unsupported TIGGE forecast type {kind!r}")
                if member not in members:
                    continue
                step = int(get("endStep"))
                if int(get("stepUnits")) != 1:
                    raise ValueError("Expected TIGGE leads in hours")
                name = str(get("shortName"))
                if step not in steps or name not in {"msl", "u", "v", "10u", "10v", "tp"}:
                    continue
                level = int(get("level"))
                if name in {"u", "v"} and str(get("typeOfLevel")) != "isobaricInhPa":
                    raise ValueError(f"Expected isobaric TIGGE {name} in hPa")
                key = member, step, name, level
                digest = hashlib.sha256(ec.codes_get_message(handle)).digest()
                if key in digests:
                    if digest != digests[key]:
                        raise ValueError(f"Conflicting duplicate TIGGE field {key}")
                    continue
                fields[key] = _decode(ec, handle, name)
                digests[key] = digest
            finally:
                ec.codes_release(handle)
    if len(origins) != 1:
        raise ValueError("Expected a non-empty single-centre TIGGE GRIB file")
    return fields, origins.pop(), str(ec.codes_get_api_version())


def _legacy_vorticity(u: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Atlas convention, omitting the spherical metric derivative of u."""
    dy = EARTH_RADIUS_KM * 1000.0 * math.radians(1.0)
    dx = dy * np.cos(np.deg2rad(GRID_LATS))[:, None]
    dv = np.gradient(np.asarray(v, dtype=np.float64), axis=-1) / dx
    du = np.gradient(np.asarray(u, dtype=np.float64), axis=-2) / dy
    return ((dv - du) * 1.0e5).astype(np.float32)


def _legacy_precip(
    fields: dict[FieldKey, np.ndarray], member: str, steps: list[int], zero: np.ndarray
) -> tuple[np.ndarray, list[int]]:
    """Replay the running maximum and mask both intervals around a missing frame."""
    frames = []
    gaps = []
    for step in steps:
        field = fields.get((member, step, "tp", 0))
        if field is None:
            field = frames[-1] if frames else zero
            if step != 0:
                gaps.append(step)
        frames.append(field)
    cumulative = np.maximum.accumulate(np.stack(frames), axis=0)
    hourly = interpolate_hourly(cumulative, steps, historical=True)
    increments = np.empty_like(hourly)
    increments[0] = np.nan
    increments[1:] = np.maximum(hourly[1:] - hourly[:-1], 0.0)
    for start, stop in zip(steps, steps[1:]):
        if start in gaps or stop in gaps:
            increments[start - steps[0] + 1:stop - steps[0] + 1] = np.nan
    return increments, gaps


def replay_member(
    fields: dict[FieldKey, np.ndarray], cycle: datetime, steps: list[int], member: str
) -> tuple[ForecastTrackingResult, list[int]]:
    def values(name: str, level: int = 0) -> np.ndarray:
        frames = []
        for step in steps:
            key = member, step, name, level
            if key not in fields:
                raise ValueError(f"TIGGE member {member} lacks {name}/{level} at +{step} h")
            frames.append(fields[key])
        return np.stack(frames)

    mslp = values("msl")
    winds = {level: (values("u", level), values("v", level)) for level in LEVELS}
    vo = {level: _legacy_vorticity(*winds[level]) for level in LEVELS}
    precip, gaps = _legacy_precip(fields, member, steps, np.zeros_like(mslp[0]))
    result = track_fields(
        cycle=cycle,
        steps=steps,
        member=member,
        role="control" if member in {"c00", "h00"} else "perturbed",
        latitudes=GRID_LATS,
        longitudes=GRID_LONS,
        mslp_hpa=mslp,
        vorticity_by_level=vo,
        wind_by_level=winds,
        wind_10m=(values("10u", 10), values("10v", 10)),
        precip_1h=precip,
        historical=True,
    )
    return result, gaps
