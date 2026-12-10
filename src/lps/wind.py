"""Wind-only candidates. No pressure, rainfall, or storm classification is inferred."""
from __future__ import annotations

from dataclasses import dataclass
import math
import warnings

import numpy as np
import pandas as pd

from ._engine.detection import candidate_frame
from ._engine.lps53_detect import apply_pressure_level_validity, compute_score_v53, with_v53_defaults
from ._engine.lps53_link import EMPTY_ACCEPTED_COLUMNS, EMPTY_REJECTED_COLUMNS, link_candidate_dataframe
from .fields import interpolate_hourly, relative_vorticity_x1e5
from .parameters import load_parameters

METHOD = "v56-wind-only-candidate-tracks-south-asia-scs-v1"
KERALA_METHOD = "v56-wind-only-kerala-2018-single-run-v1"
DEFAULT_DOMAIN = [50., 115., 0., 32.]
LEVELS = [850, 700, 500]


@dataclass
class WindResult:
    candidates: pd.DataFrame
    accepted: pd.DataFrame
    rejected: pd.DataFrame
    tracks: pd.DataFrame
    summary: dict
    parameters: dict


def check_domain(domain):
    if not isinstance(domain, (list, tuple)) or len(domain) != 4:
        raise ValueError("domain must be [west, east, south, north] in degrees")
    w, e, s, n = map(float, domain)
    if not (-180 <= w < e <= 360 and e - w <= 360 and -90 < s < n < 90):
        raise ValueError("Invalid domain bounds. Use increasing, non-wrapping longitude and latitude")
    return w, e, s, n


def parameters(method, domain=None):
    p = load_parameters()
    changes = {
        "detect": {"candidate_domain_lon_min": 50., "candidate_domain_lon_max": 115.},
        "link53": {"domain_lon_min": 50., "domain_lon_max": 115.,
                   "domain_buffer_lon_min": 50., "domain_buffer_lon_max": 115.},
        "link": {"domain_lon_min": 50., "domain_lon_max": 115.},
    }
    if domain is not None:
        w, e, s, n = check_domain(domain)
        for name, value in zip(("lon_min", "lon_max", "lat_min", "lat_max"), (w, e, s, n)):
            changes["detect"]["candidate_domain_" + name] = value
            for section in ("link53", "link"):
                changes[section]["domain_" + name] = value
            changes["link53"]["domain_buffer_" + name] = value
    for section, updates in changes.items():
        p[section].update(updates)
    p["metadata"].update(experiment_method=method, experiment_changes=changes)
    return p


def track_winds(ds, *, source="winds", cycle="continuous", domain=None, historical=False,
                method="wind-only-v1", partition_precision="float32"):
    """Detect and link one uniformly sampled, normalized wind dataset."""
    native = pd.DatetimeIndex(ds.time.values)
    origin = native[0]
    step = (native[1] - origin) / pd.Timedelta(hours=1) if len(native) > 1 else 0
    if not (1 <= step <= 6 and step.is_integer()) or not native.equals(
            pd.date_range(origin, periods=len(native), freq=pd.Timedelta(hours=step))):
        raise ValueError("Expected at least two regularly spaced frames, 1–6 whole hours apart")
    step = int(step)
    minimum = math.ceil(24 / step) + 1
    steps = np.arange(len(native)) * step
    times = pd.date_range(origin, native[-1], freq="h")
    lats, lons = (np.asarray(ds[name].values, dtype=np.float32) for name in ("latitude", "longitude"))
    w, e, s, n = check_domain(DEFAULT_DOMAIN if domain is None else domain)
    if lons.max() < w or lons.min() > e or lats.max() < s or lats.min() > n:
        raise ValueError("Input grid misses the tracking domain. Specify domain: [west, east, south, north]")
    arrays = {}
    for lev in LEVELS:
        u, v = (ds[name].sel(level=lev).transpose("time", "latitude", "longitude")
                .values.astype(np.float32) for name in ("u", "v"))
        vo = relative_vorticity_x1e5(u, v, latitudes=lats, longitudes=lons)
        for key, val in (("u", u), ("v", v), ("vo", vo)):
            arrays[f"{key}{lev}"] = interpolate_hourly(val, steps, historical=historical)
    missing = np.full_like(arrays["vo850"], np.nan)
    arrays.update(msl_hpa=missing, prcp_24h=missing,
                  prcp_24h_count_grid=np.zeros_like(missing, dtype=np.uint8))
    p = parameters(method, domain)
    dp = with_v53_defaults(p["detect"])
    dp["partition_precision"] = partition_precision
    apply_pressure_level_validity(arrays, dp)
    score = compute_score_v53(arrays, lats, lons, dp)
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message=".*(All-NaN slice|Mean of empty slice).*", category=RuntimeWarning)
        candidates = candidate_frame(arrays, score, times, dp, lats, lons)
    if not candidates.empty:
        linked = link_candidate_dataframe(candidates, p)
        accepted, rejected, summary = linked.accepted.copy(), linked.rejected.copy(), linked.summary
    else:
        accepted = pd.DataFrame(columns=EMPTY_ACCEPTED_COLUMNS)
        rejected = pd.DataFrame(columns=EMPTY_REJECTED_COLUMNS)
        summary = {}
    accepted["source"] = source
    accepted["initialization"] = "" if cycle == "continuous" else origin.isoformat()
    accepted["valid_time"] = pd.to_datetime(accepted.time)
    accepted["lead_hours"] = (accepted.valid_time - origin).dt.total_seconds() / 3600
    accepted["native_output_time"] = accepted.valid_time.isin(native)
    accepted["native_detection"] = accepted.native_output_time & accepted.position_source.eq("observed")
    accepted["input_interpolated_in_time"] = ~accepted.native_output_time
    accepted["near_domain_boundary"] = ((accepted.lon < w + 2) | (accepted.lon > e - 2)
                                        | (accepted.lat < s + 2) | (accepted.lat > n - 2))
    # Only archived raw candidate files retain the original zero placeholders.
    for frame in ([accepted] if historical else [candidates, accepted, rejected]):
        for column in frame.columns:
            if column.startswith("imd_") or column == "closed_isobars_2hpa_local":
                frame[column] = np.nan
    accepted["method"] = method
    accepted["physical_lps_validation"] = "unavailable_surface_inputs"
    support = accepted[accepted.native_detection].groupby("track_id").valid_time.agg(["min", "max", "count"])
    keep = support.index[((support["max"] - support["min"]) >= pd.Timedelta(hours=24))
                         & (support["count"] >= minimum)]
    tracks = accepted[accepted.track_id.isin(keep)].copy()
    details = dict(source=source, cycle=cycle, method=method, start=origin, end=native[-1],
                   native_times=len(native), native_step_hours=step, minimum_native_detections=minimum,
                   partition_precision=partition_precision, historical_interpolation=historical,
                   candidate_count=len(candidates), linked_points=len(accepted), track_hours=len(tracks),
                   tracks_24h=int(tracks.track_id.nunique()), linker_summary=summary)
    return WindResult(candidates, accepted, rejected, tracks, details, p)
