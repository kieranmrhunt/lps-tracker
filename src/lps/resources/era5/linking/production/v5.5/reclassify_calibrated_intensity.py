#!/usr/bin/env python3
"""Assign frozen v5.5 intensity from the circulation-attributed wind metric."""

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
THRESHOLDS_MS = {
    "depression": 10.864504601961277,
    "deep_depression": 14.212801616020542,
    "cyclonic_storm": 18.83486906837853,
    "severe_cyclonic_storm": 26.590403390652043,
    "very_severe_or_extremely_severe": 35.45387118753606,
    "super_cyclonic_storm": 66.47600847663011,
}
CATALOGUE_START = pd.Timestamp("1940-01-01 00:00:00")
CATALOGUE_END = pd.Timestamp("2025-12-31 23:00:00")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def raw_category(metric: pd.Series) -> np.ndarray:
    values = pd.to_numeric(metric, errors="coerce").to_numpy(float)
    category = np.select(
        [
            values < THRESHOLDS_MS["depression"],
            values < THRESHOLDS_MS["deep_depression"],
            values < THRESHOLDS_MS["cyclonic_storm"],
            values < THRESHOLDS_MS["severe_cyclonic_storm"],
            values < THRESHOLDS_MS["very_severe_or_extremely_severe"],
            values < THRESHOLDS_MS["super_cyclonic_storm"],
        ],
        [1, 2, 3, 4, 5, 6],
        default=7,
    ).astype(int)
    category[~np.isfinite(values)] = 0
    return category


def counts(values: pd.Series) -> dict[str, int]:
    numeric = pd.to_numeric(values, errors="coerce").dropna().astype(int)
    return {
        str(key): int(value)
        for key, value in numeric.value_counts().sort_index().items()
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--summary", type=Path, required=True)
    args = parser.parse_args()
    for path in (args.output, args.summary):
        if path.exists():
            raise FileExistsError(path)
        path.parent.mkdir(parents=True, exist_ok=True)
    frame = pd.read_parquet(args.input)
    frame["time"] = pd.to_datetime(frame["time"], errors="raise")
    frame = frame.sort_values(["track_id", "time"]).reset_index(drop=True)
    if frame.duplicated(["track_id", "time"]).any():
        raise ValueError("input has duplicate event/time rows")
    if not np.isfinite(pd.to_numeric(frame[METRIC], errors="coerce")).all():
        raise ValueError(f"{METRIC} must be finite on every row")

    rename = {}
    for current, previous in (
        ("imd_category", "imd_category_pre_v55"),
        ("imd_label", "imd_label_pre_v55"),
        ("imd_category_raw", "imd_category_raw_pre_v55"),
        ("imd_label_raw", "imd_label_raw_pre_v55"),
    ):
        if current in frame.columns:
            if previous in frame.columns:
                frame.drop(columns=[previous], inplace=True)
            rename[current] = previous
    frame.rename(columns=rename, inplace=True)
    frame["imd_category_raw"] = raw_category(frame[METRIC])
    frame["imd_label_raw"] = frame["imd_category_raw"].map(GRADE_LABELS)
    frame["imd_category"] = np.nan
    frame["imd_label"] = pd.NA
    peak: dict[int, int] = {}
    for track_id, group in frame.groupby("track_id", sort=False):
        observed = group[
            group["position_source"].astype(str).str.lower().eq("observed")
        ].sort_values("time")
        if observed.empty:
            raise RuntimeError(f"event {track_id} has no observed rows")
        hours = observed["time"].astype("int64").to_numpy(float) / 3.6e12
        persistent = persistent_category(
            observed["imd_category_raw"],
            PERSISTENCE_HOURS,
            hours,
            nominal_cadence_hours=1.0,
        )
        frame.loc[observed.index, "imd_category"] = persistent.astype(float)
        frame.loc[observed.index, "imd_label"] = pd.Series(
            persistent, index=observed.index
        ).map(GRADE_LABELS)
        peak[int(track_id)] = int(np.max(persistent))
    frame["event_peak_imd_category"] = frame["track_id"].map(peak).astype(int)
    frame["event_peak_imd_label"] = frame["event_peak_imd_category"].map(GRADE_LABELS)
    frame["intensity_metric"] = METRIC
    frame["intensity_method"] = "v55_background_removed_125km_p95_six_hour_persistence"
    frame["intensity_persistence_hours"] = PERSISTENCE_HOURS
    for name, value in THRESHOLDS_MS.items():
        frame[f"intensity_threshold_{name}_ms"] = value
    event_start = frame.groupby("track_id")["time"].transform("min")
    event_end = frame.groupby("track_id")["time"].transform("max")
    frame["left_censored_at_catalogue_start"] = event_start.eq(CATALOGUE_START)
    frame["right_censored_at_catalogue_end"] = event_end.eq(CATALOGUE_END)
    frame.to_parquet(args.output, index=False, compression="zstd")

    event_peaks = pd.Series(peak, name="category")
    checks = {
        "one_peak_per_event": len(event_peaks) == frame["track_id"].nunique(),
        "every_event_is_classified": bool(event_peaks.ge(1).all()),
        "posterior_rows_unclassified": bool(
            frame.loc[
                ~frame["position_source"].astype(str).str.lower().eq("observed"),
                "imd_category",
            ].isna().all()
        ),
        "observed_rows_classified": bool(
            frame.loc[
                frame["position_source"].astype(str).str.lower().eq("observed"),
                "imd_category",
            ].notna().all()
        ),
        "source_calendar_end_not_exceeded": frame["time"].max() <= CATALOGUE_END,
    }
    summary = {
        "schema": "lps-v5.5-calibrated-intensity-v1",
        "status": "pass" if all(checks.values()) else "fail",
        "completed_at_utc": datetime.now(timezone.utc).isoformat(),
        "metric": METRIC,
        "persistence_hours": PERSISTENCE_HOURS,
        "thresholds_ms": THRESHOLDS_MS,
        "checks": checks,
        "statistics": {
            "rows": int(len(frame)),
            "events": int(frame["track_id"].nunique()),
            "observed_rows": int(
                frame["position_source"].astype(str).str.lower().eq("observed").sum()
            ),
            "right_censored_events": int(
                frame.loc[frame["right_censored_at_catalogue_end"], "track_id"].nunique()
            ),
            "point_categories": counts(frame["imd_category"]),
            "event_peak_categories": counts(event_peaks),
        },
        "input": {"path": str(args.input.resolve()), "sha256": sha256(args.input)},
        "output": {"path": str(args.output.resolve()), "sha256": sha256(args.output)},
    }
    args.summary.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))
    if summary["status"] != "pass":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
