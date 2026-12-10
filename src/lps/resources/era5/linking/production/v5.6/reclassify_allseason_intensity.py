#!/usr/bin/env python3
"""Apply the v5.5.1 wind-plus-land-pressure intensity method to v5.6."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from lps53_link import GRADE_LABELS, persistent_category  # noqa: E402


METRIC = "p95_anomaly_wind_125km_ms"
PERSISTENCE_HOURS = 6
LAND_FRACTION_MINIMUM = 0.95
LAND_DEPRESSION_CLOSED_ISOBARS = 2
LAND_DEPRESSION_CIRCULATION_MS = 17.0 * 0.514444
THRESHOLDS_MS = {
    "depression": 10.864504601961277,
    "deep_depression": 14.212801616020542,
    "cyclonic_storm": 18.83486906837853,
    "severe_cyclonic_storm": 26.590403390652043,
    "very_severe_or_extremely_severe": 35.45387118753606,
    "super_cyclonic_storm": 66.47600847663011,
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def raw_wind_category(metric: pd.Series) -> np.ndarray:
    values = pd.to_numeric(metric, errors="coerce").to_numpy(float)
    thresholds = np.asarray(list(THRESHOLDS_MS.values()), dtype=float)
    categories = np.digitize(values, thresholds, right=False).astype(np.int8) + 1
    categories[~np.isfinite(values)] = 0
    return categories


def load_contours(directory: Path) -> pd.DataFrame:
    paths = sorted(directory.glob("closed-isobars-*.parquet"))
    if not paths:
        raise FileNotFoundError(f"no closed-isobar files found in {directory}")
    frame = pd.concat([pd.read_parquet(path) for path in paths], ignore_index=True)
    if frame["row_id"].duplicated().any():
        raise ValueError("closed-isobar diagnostics contain duplicate row_id values")
    return frame


def counts(values: pd.Series) -> dict[str, int]:
    numeric = pd.to_numeric(values, errors="coerce").dropna().astype(int)
    return {str(key): int(value) for key, value in numeric.value_counts().sort_index().items()}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--contour-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--summary", type=Path, required=True)
    args = parser.parse_args()
    for path in (args.output, args.summary):
        if path.exists():
            raise FileExistsError(path)
        path.parent.mkdir(parents=True, exist_ok=True)

    frame = pd.read_parquet(args.input)
    frame["time"] = pd.to_datetime(frame["time"], errors="raise")
    frame.sort_values(["track_id", "time"], inplace=True)
    frame.reset_index(drop=True, inplace=True)
    if frame.duplicated(["track_id", "time"]).any():
        raise ValueError("input contains duplicate event/time rows")
    if frame["row_id"].duplicated().any():
        raise ValueError("input row_id is not unique")

    contours = load_contours(args.contour_dir)
    if len(contours) != len(frame):
        raise ValueError(f"contour rows {len(contours)} != catalogue rows {len(frame)}")
    contour_columns = [
        "closed_isobars_2hpa_actual",
        "closed_isobar_outermost_level_hpa",
        "closed_isobar_outermost_component_gridcells",
        "closed_isobar_local_minimum_hpa",
        "closed_isobar_analysis_window_lat_deg",
        "closed_isobar_method",
    ]
    frame.drop(columns=[column for column in contour_columns if column in frame], inplace=True)
    frame = frame.merge(contours, on="row_id", how="left", validate="one_to_one")
    identity = (
        frame["track_id"].eq(frame["track_id_contour_audit"])
        & frame["time"].eq(pd.to_datetime(frame["time_contour_audit"]))
        & frame["position_source"].astype(str).eq(
            frame["position_source_contour_audit"].astype(str)
        )
    )
    if not identity.all():
        raise ValueError("closed-isobar audit identity does not match catalogue")
    frame.drop(
        columns=[
            "track_id_contour_audit",
            "time_contour_audit",
            "position_source_contour_audit",
        ],
        inplace=True,
    )

    rename: dict[str, str] = {}
    for current in (
        "imd_category", "imd_label", "imd_category_raw", "imd_label_raw",
        "event_peak_imd_category", "event_peak_imd_label", "intensity_metric",
        "intensity_method", "intensity_persistence_hours",
    ):
        if current in frame:
            previous = f"{current}_v55"
            if previous in frame:
                frame.drop(columns=previous, inplace=True)
            rename[current] = previous
    frame.rename(columns=rename, inplace=True)
    old_peak = frame.groupby("track_id")["event_peak_imd_category_v55"].first().astype(int)

    frame["imd_category_wind_raw"] = raw_wind_category(frame[METRIC])
    pressure_support = (
        frame["land_fraction"].ge(LAND_FRACTION_MINIMUM)
        & frame["closed_isobars_2hpa_actual"].ge(LAND_DEPRESSION_CLOSED_ISOBARS)
        & frame[METRIC].ge(LAND_DEPRESSION_CIRCULATION_MS)
    )
    frame["land_pressure_depression_support_raw"] = pressure_support
    frame["imd_category_pressure_raw"] = np.where(pressure_support, 2, 1).astype(np.int8)
    frame["imd_category_raw"] = np.maximum(
        frame["imd_category_wind_raw"].to_numpy(np.int8),
        frame["imd_category_pressure_raw"].to_numpy(np.int8),
    )
    frame["imd_label_raw"] = frame["imd_category_raw"].map(GRADE_LABELS)
    frame["imd_category_wind_persistent"] = np.int8(0)
    frame["imd_category"] = np.int8(0)
    peak: dict[int, int] = {}
    wind_peak: dict[int, int] = {}
    event_basis: dict[int, str] = {}
    for track_id, group in frame.groupby("track_id", sort=False):
        hours = group["time"].astype("int64").to_numpy(float) / 3.6e12
        if len(hours) > 1 and not np.allclose(np.diff(hours), 1.0):
            raise ValueError(f"event {track_id} is not hourly complete")
        wind_persistent = persistent_category(
            group["imd_category_wind_raw"], PERSISTENCE_HOURS, hours,
            nominal_cadence_hours=1.0,
        ).astype(np.int8)
        combined = persistent_category(
            group["imd_category_raw"], PERSISTENCE_HOURS, hours,
            nominal_cadence_hours=1.0,
        ).astype(np.int8)
        frame.loc[group.index, "imd_category_wind_persistent"] = wind_persistent
        frame.loc[group.index, "imd_category"] = combined
        wind_peak[int(track_id)] = int(wind_persistent.max())
        peak[int(track_id)] = int(combined.max())
        if peak[int(track_id)] > wind_peak[int(track_id)]:
            event_basis[int(track_id)] = "land_closed_isobar_assist"
        elif peak[int(track_id)] >= 2:
            event_basis[int(track_id)] = "circulation_wind"
        else:
            event_basis[int(track_id)] = "below_depression_threshold"

    frame["imd_label"] = frame["imd_category"].map(GRADE_LABELS)
    frame["intensity_basis"] = np.where(
        frame["imd_category"].gt(frame["imd_category_wind_persistent"]),
        "land_closed_isobar_assist",
        np.where(
            frame["imd_category"].ge(2),
            "circulation_wind",
            "below_depression_threshold",
        ),
    )
    frame["event_peak_imd_category"] = frame["track_id"].map(peak).astype(np.int8)
    frame["event_peak_imd_label"] = frame["event_peak_imd_category"].map(GRADE_LABELS)
    frame["event_peak_intensity_basis"] = frame["track_id"].map(event_basis)
    frame["intensity_metric"] = METRIC
    frame["intensity_method"] = "v56_v551_hourly_wind_plus_land_closed_isobar_d_floor"
    frame["intensity_persistence_hours"] = PERSISTENCE_HOURS
    frame["intensity_land_fraction_minimum"] = LAND_FRACTION_MINIMUM
    frame["intensity_land_depression_closed_isobars"] = LAND_DEPRESSION_CLOSED_ISOBARS
    frame["intensity_land_depression_circulation_ms"] = LAND_DEPRESSION_CIRCULATION_MS
    frame.to_parquet(args.output, index=False, compression="zstd")

    new_peak = pd.Series(peak, name="v56")
    wind_peak_series = pd.Series(wind_peak, name="wind")
    checks = {
        "row_count_preserved": len(frame) == len(contours),
        "row_id_unique": frame["row_id"].nunique() == len(frame),
        "contour_diagnostic_complete": frame["closed_isobars_2hpa_actual"].notna().all(),
        "hourly_category_complete": frame["imd_category"].between(1, 7).all(),
        "event_peak_constant": frame.groupby("track_id")["event_peak_imd_category"].nunique().eq(1).all(),
        "no_event_demoted_from_v55": bool(new_peak.ge(old_peak).all()),
    }
    pressure_assisted = new_peak[new_peak.gt(wind_peak_series)].index
    summary = {
        "schema": "lps-v5.6-allseason-intensity-v1",
        "status": "pass" if all(checks.values()) else "fail",
        "completed_at_utc": datetime.now(timezone.utc).isoformat(),
        "method": {
            "metric": METRIC,
            "wind_thresholds_ms": THRESHOLDS_MS,
            "persistence_hours": PERSISTENCE_HOURS,
            "land_fraction_minimum": LAND_FRACTION_MINIMUM,
            "land_depression_closed_isobars": LAND_DEPRESSION_CLOSED_ISOBARS,
            "land_depression_circulation_ms": LAND_DEPRESSION_CIRCULATION_MS,
            "land_pressure_maximum_category": "depression",
        },
        "checks": {key: bool(value) for key, value in checks.items()},
        "statistics": {
            "rows": int(len(frame)),
            "events": int(frame["track_id"].nunique()),
            "pressure_assisted_events": int(len(pressure_assisted)),
            "event_peak_categories": counts(new_peak),
        },
        "inputs": {
            "catalogue": {"path": str(args.input.resolve()), "sha256": sha256(args.input)},
            "contour_directory": str(args.contour_dir.resolve()),
        },
        "output": {"path": str(args.output.resolve()), "sha256": sha256(args.output)},
    }
    args.summary.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))
    if summary["status"] != "pass":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
