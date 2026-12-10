"""Forecast guidance for prepared xarray data and verified offline TIGGE replay."""
from __future__ import annotations

import gzip
import hashlib
import json
import re
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd
import xarray as xr

from ._forecast_tigge import LEVELS, read_fields, replay_member
from ._forecast_v56 import ForecastTrackingResult, assign_systems, track_fields
from .fields import relative_vorticity_x1e5
from .parameters import parameter_sha256
from .records import digest, save

# ECDS centre codes recorded by the original TIGGE request builder.
_CENTRES = {
    "tigge-bom": "ammc", "tigge-cma": "babj", "tigge-cptec": "sbsj", "tigge-dwd": "edzw",
    "tigge-eccc": "cwao", "tigge-ecmwf": "ecmf", "tigge-imd": "vabb", "tigge-jma": "rjtd",
    "tigge-kma": "rksl", "tigge-mf": "lfpw", "tigge-ncep": "kwbc", "tigge-ncmrwf": "dems",
    "tigge-ukmo": "egrr",
}
_PARAMETER_HASH = "361bd54413215a674fbf77c7701f6ddff3dd3ba321d66b0d0de5dbc8a809cb8d"


@dataclass(frozen=True)
class _Fixture:
    model: str
    cycle: str
    horizon: int
    member_count: int
    grib_hash: str
    ensemble_hash: str
    member: str
    member_hash: str
    candidates: int

    @property
    def members(self) -> list[str]:
        return ["c00", *(f"p{i:02d}" for i in range(1, self.member_count))]


# Hashes of canonical JSON from the archived Atlas records, never regenerated
# by the tracking code. No meteorological data or per-position records bundled.
_MF = _Fixture(
    "tigge-mf", "2025071100", 48, 35,
    "134ed5c5bc31e1cb85f5b9f8084536ea26741b271180e34c90e9bf63c002c338",
    "6eb42e0d993088d19704c1631a9844e06ff41d6de9600ef136bf7774f3ed01f8",
    "p02", "4defc70c01cd4688a6040fbe0dc319fdb064f96f13db20e13f944f7e58a7f52f", 819,
)
_UKMO = _Fixture(
    "tigge-ukmo", "2016062900", 174, 12,
    "f17dd7d38c1900d575c7915b66d170adfd38cf7ee1037a880f88eacc2682587a",
    "73d1e60981708131cda61aaed2cfef1dc8ae194e1e9320f75ff86140ccfafa0b",
    "c00", "b595be9d6fb74e7cd570f1d85b7fa66ce9ede7677f80d91c61433f2ee7cf888e", 2041,
)
_FIXTURES = {
    "mf-2025071100": (_MF, True),
    "mf-2025071100-p02": (_MF, False),
    "ukmo-2016062900": (_UKMO, True),
    "ukmo-2016062900-c00": (_UKMO, False),
}


def _digest(value: Any) -> str:
    encoded = json.dumps(value, allow_nan=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(encoded.encode()).hexdigest()


def _archive(path: Path) -> dict:
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as stream:
        archive = json.load(stream)
    try:
        members = archive["members"]["ids"]
        steps = archive["steps"]
        if archive["model"]["id"] not in _CENTRES:
            raise ValueError("Expected a supported TIGGE centre in the archive")
        if not re.fullmatch(r"[0-9]{10}", archive["cycle"]):
            raise ValueError("Expected a YYYYMMDDHH cycle in the TIGGE archive")
        datetime.strptime(archive["cycle"], "%Y%m%d%H")
        if archive["method"]["parameter_sha256"] != _PARAMETER_HASH:
            raise ValueError("The archive used different forecast parameters")
        if (not isinstance(members, list) or not members or len(set(members)) != len(members)
                or any(not re.fullmatch(r"c00|h00|p[0-9]{2,3}", m) for m in members)
                or len(members) != archive["members"]["available"]):
            raise ValueError("Expected a complete list of distinct archived TIGGE members")
        if (not isinstance(steps, list) or len(steps) < 2 or any(type(s) is not int for s in steps)
                or steps[0] < 0 or any(b - a != 6 for a, b in zip(steps, steps[1:]))):
            raise ValueError("Expected complete six-hourly TIGGE lead times")
        if steps[-1] != archive["horizon_hours"]:
            raise ValueError("TIGGE archive horizon disagrees with its lead times")
        if not isinstance(archive["tracks"], list) or not isinstance(archive["systems"], list):
            raise ValueError("Expected archived TIGGE tracks and systems")
    except (TypeError, KeyError, AttributeError) as exc:
        raise ValueError(f"Incomplete TIGGE reference archive {path}") from exc
    return archive


def reproduce(config: dict, output: Path) -> dict:
    """Verify one historical member or all archived members in their recorded order.

    A new output directory is created only after identity and result checks pass.
    See docs/forecast.md for pinned fixtures and arbitrary archive-based replays.
    """
    unknown = set(config) - {"recipe", "_base", "fixture", "grib", "retained_root", "archive", "sha256"}
    if unknown:
        raise ValueError(f"Unknown TIGGE replay keys: {sorted(unknown)}")
    if config.get("recipe", "tigge-v5.6") != "tigge-v5.6":
        raise ValueError("Expected recipe tigge-v5.6")
    if output.exists():
        raise FileExistsError(output)
    if parameter_sha256() != _PARAMETER_HASH:
        raise ValueError("Packaged parameter SHA-256 differs from the archived v5.6 forecast method")
    base = Path(config.get("_base", "."))
    archive = _archive(base / config["archive"]) if "archive" in config else None
    fixture = config.get("fixture")
    if fixture is not None:
        if fixture not in _FIXTURES:
            raise ValueError(f"Choose a TIGGE fixture from {sorted(_FIXTURES)}")
        spec, ensemble = _FIXTURES[fixture]
        model, cycle_text = spec.model, spec.cycle
        members = spec.members if ensemble else [spec.member]
        steps = list(range(0, spec.horizon + 1, 6))
        expected_input = spec.grib_hash
        if "sha256" in config and config["sha256"] != expected_input:
            raise ValueError("Explicit sha256 disagrees with the selected TIGGE fixture")
        expected_result = spec.ensemble_hash if ensemble else spec.member_hash
        if archive is not None and (
            archive["model"]["id"] != model or archive["cycle"] != cycle_text
            or archive["steps"] != steps or archive["members"]["ids"] != spec.members
        ):
            raise ValueError("Archive identity, steps or members disagree with the selected fixture")
    else:
        if archive is None or "sha256" not in config:
            raise ValueError("Provide a pinned fixture or both an archive and the GRIB sha256")
        model, cycle_text = archive["model"]["id"], archive["cycle"]
        ensemble, members, steps = True, archive["members"]["ids"], archive["steps"]
        expected_input = config["sha256"]
        expected_result = _digest({"tracks": archive["tracks"], "systems": archive["systems"]})

    if not isinstance(expected_input, str) or not re.fullmatch(r"[a-f0-9]{64}", expected_input):
        raise ValueError("Expected a 64-character lowercase GRIB sha256")
    if ("grib" in config) == ("retained_root" in config):
        raise ValueError("Provide exactly one of grib and retained_root")
    if "grib" in config:
        path = base / config["grib"]
    else:
        path = base / config["retained_root"] / model / cycle_text / f"{expected_input}.grib"
    if digest(path) != expected_input:
        raise ValueError(f"TIGGE GRIB SHA-256 mismatch for {path.name}")
    cycle = datetime.strptime(cycle_text, "%Y%m%d%H").replace(tzinfo=UTC)
    fields, centre, eccodes_version = read_fields(path, cycle, members, steps)
    if centre != _CENTRES[model]:
        raise ValueError(f"TIGGE GRIB centre {centre!r} disagrees with archived model {model}")
    tracks: list[dict] = []
    audit = {}
    for member in members:
        result, gaps = replay_member(fields, cycle, steps, member)
        tracks.extend(result.tracks)
        audit[member] = {
            "detector_candidates": result.detector_candidates,
            "precipitation_gap_steps": gaps,
            "motion_rejections": result.motion_rejections,
            "published_tracks": len(result.tracks),
        }
    if fixture is not None and audit[spec.member]["detector_candidates"] != spec.candidates:
        raise ValueError(f"Detector candidate count mismatch for {spec.member}")
    # Assignment mutates each track to add the ensemble-dependent system ID.
    systems = assign_systems(tracks) if ensemble else None
    actual = {"tracks": tracks, "systems": systems} if ensemble else tracks
    actual_digest = _digest(actual)
    if actual_digest != expected_result:
        raise ValueError(f"Forecast result SHA-256 mismatch, expected {expected_result}, got {actual_digest}")
    if archive is not None:
        reference = {"tracks": archive["tracks"], "systems": archive["systems"]} if ensemble else [
            {k: v for k, v in track.items() if k != "system_id"}
            for track in archive["tracks"] if track["member"] in members
        ]
        if _digest(reference) != actual_digest:
            raise ValueError("Replayed tracks disagree with the supplied TIGGE archive")

    summary = {
        "recipe": "tigge-v5.6",
        "fixture": fixture,
        "model": model,
        "cycle": cycle_text,
        "steps": steps,
        "members": members,
        "scope": "archive-members-with-systems" if ensemble else "member-without-system-id",
        "centre": centre,
        "eccodes": eccodes_version,
        "grib_sha256": expected_input,
        "parameter_sha256": _PARAMETER_HASH,
        "result_sha256": actual_digest,
        "tracks": len(tracks),
        "points": sum(len(t["points"]) for t in tracks),
        "systems": len(systems) if systems is not None else None,
        "member_diagnostics": audit,
        "verified": True,
    }
    if archive is not None:
        summary["archive_sha256"] = digest(base / config["archive"])
    payloads = {"tracks.json": tracks}
    if ensemble:
        payloads["systems.json"] = systems
    payloads["summary.json"] = summary
    output.mkdir(mode=0o700, parents=True, exist_ok=False)
    for name, payload in payloads.items():
        save(output / name, payload)
    return summary


def _leads(
    dataset: xr.Dataset, cycle: datetime | str | None, expected: Sequence[int] | None
) -> tuple[datetime, list[int]]:
    times = dataset.indexes.get("time")
    if not isinstance(times, pd.DatetimeIndex) or len(times) < 2 or times.hasnans:
        raise ValueError("Expected at least two decoded forecast valid times")
    times = times.tz_localize("UTC") if times.tz is None else times.tz_convert("UTC")
    if isinstance(cycle, str) and len(cycle) == 10 and cycle.isdigit():
        cycle = datetime.strptime(cycle, "%Y%m%d%H")
    origin = times[0] if cycle is None else pd.Timestamp(cycle)
    origin = origin.tz_localize("UTC") if origin.tzinfo is None else origin.tz_convert("UTC")
    if not times.equals(times.floor("h")) or origin != origin.floor("h"):
        raise ValueError("Forecast initialization and valid times must be whole UTC hours")
    steps = ((times - origin) // pd.Timedelta(hours=1)).tolist()
    gaps = np.diff(steps)
    if steps[0] < 0 or (gaps <= 0).any() or (gaps > 6).any():
        raise ValueError("Expected increasing nonnegative forecast leads spaced 1–6 hours apart")
    if expected is not None:
        if steps != list(expected):
            raise ValueError("Valid times disagree with the expected forecast leads")
    elif not np.all(gaps == gaps[0]):
        raise ValueError("Irregular forecast leads require an explicit expected_steps list")
    return origin.to_pydatetime(), steps


def _hourly_mm(values: np.ndarray, steps: list[int], kind: str) -> np.ndarray:
    """Spread each complete native increment uniformly over its own interval."""
    source = np.asarray(values, dtype=np.float64)
    if kind == "cumulative":
        if np.any(source < 0) or not np.isfinite(source).all():
            raise ValueError("Cumulative precipitation must be finite and nonnegative")
        totals = np.diff(source, axis=0)
    elif kind == "interval":
        totals = source[1:]
    else:
        raise ValueError("Expected precipitation='cumulative' or 'interval' in mm")
    if not np.isfinite(totals).all() or (totals < 0).any():
        raise ValueError("Missing, negative or resetting precipitation accumulation")
    widths = np.diff(steps)
    hourly = np.full((steps[-1] - steps[0] + 1, *source.shape[1:]), np.nan, dtype=np.float32)
    hourly[1:] = np.repeat(totals / widths[:, None, None], widths, axis=0)
    return hourly


def track_member(
    dataset: xr.Dataset,
    *,
    cycle: datetime | str | None = None,
    member: str = "c00",
    role: str = "control",
    precipitation: str = "cumulative",
    expected_steps: Sequence[int] | None = None,
) -> ForecastTrackingResult:
    """Track one prepared member on its native regular latitude/longitude grid.

    Use lps.inputs.prepare for file discovery, unit conversion and sorting.
    This low-level API takes canonical arrays in m/s, hPa, 10^-5/s and mm.
    The optional precip field is cumulative by default, or end-stamped
    native interval totals. Missing precipitation is omitted from scoring.
    The first valid time is lead zero unless cycle is specified.
    """
    if not isinstance(member, str) or not member.strip() or not isinstance(role, str) or not role.strip():
        raise ValueError("Supply a nonempty member ID and role")
    cycle, steps = _leads(dataset, cycle, expected_steps)
    for axis in ("latitude", "longitude", "level"):
        if axis not in dataset.coords or dataset[axis].dims != (axis,):
            raise ValueError(f"Expected a one-dimensional {axis} coordinate")
    levels = dataset.indexes["level"]
    if not levels.is_unique or not set(LEVELS).issubset(levels):
        raise ValueError("Forecast tracking requires distinct levels at 850, 700 and 500 hPa")
    lat = np.asarray(dataset.latitude.values, dtype=np.float32)
    lon = np.asarray(dataset.longitude.values, dtype=np.float32)
    for axis, grid in (("latitude", lat), ("longitude", lon)):
        spacing = np.diff(np.asarray(grid, dtype=float))
        if (grid.size < 3 or not np.isfinite(grid).all() or (spacing <= 0).any()
                or not np.allclose(spacing, spacing[0], rtol=1e-3, atol=1e-6)):
            raise ValueError(f"Expected an ascending regular {axis} grid with at least three points")
    if lat[0] > 32 or lat[-1] < 0 or lon[0] > 100 or lon[-1] < 65:
        raise ValueError("Grid does not intersect the forecast release domain (65–100 E, 0–32 N)")

    def field(name: str, level: int | None = None) -> np.ndarray:
        if name not in dataset.data_vars:
            raise ValueError(f"Missing forecast field {name}")
        array = dataset[name]
        if level is not None:
            if "level" not in array.dims:
                raise ValueError(f"Expected a pressure level dimension on {name}")
            array = array.sel(level=level)
        if set(array.dims) != {"time", "latitude", "longitude"}:
            raise ValueError(f"Unexpected dimensions on {name}, select one member and cycle")
        values = array.transpose("time", "latitude", "longitude").values
        if name != "precip" and (np.isinf(values).any() or not np.isfinite(values).any(axis=(1, 2)).all()):
            raise ValueError(f"Invalid or entirely missing frame in {name}")
        return values

    winds = {level: (field("u", level), field("v", level)) for level in LEVELS}
    vo = {
        level: field("vo", level) if "vo" in dataset else relative_vorticity_x1e5(
            *winds[level], latitudes=lat, longitudes=lon
        )
        for level in LEVELS
    }
    if "precip" in dataset:
        hourly = _hourly_mm(field("precip"), steps, precipitation)
    else:
        hourly = np.full((steps[-1] - steps[0] + 1, len(lat), len(lon)), np.nan, dtype=np.float32)
    return track_fields(
        cycle=cycle, steps=steps, member=member, role=role, latitudes=lat, longitudes=lon,
        mslp_hpa=field("msl"), vorticity_by_level=vo, wind_by_level=winds,
        wind_10m=(field("u10"), field("v10")), precip_1h=hourly, historical=False,
    )
