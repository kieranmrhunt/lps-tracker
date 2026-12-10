#!/usr/bin/env python3
"""Apply the frozen v5.5 physical-event existence gate after final physics."""

from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd


THRESHOLDS = {
    "minimum_supported_hours": 12,
    "minimum_contiguous_supported_hours": 12,
    "minimum_observed_span_hours": 72,
    "minimum_observed_positions": 36,
    "minimum_release_domain_qualifying_positions": 3,
    "support": {
        "vorticity": 5.0,
        "pressure_deficit_hpa": 2.0,
        "closed_isobars_2hpa": 1.0,
        "vorticity_distance_km": 225.0,
        "pressure_distance_km": 250.0,
        "extrema_separation_km": 300.0,
    },
    "release_domain": [65.0, 100.0, 0.0, 32.0],
    "release_domain_qualifying": {
        "minimum_category": 1.0,
        "vorticity": 7.036606,
        "pressure_deficit_hpa": 3.495224,
        "maximum_heat_low_score": 0.544212,
    },
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read(path: Path) -> pd.DataFrame:
    if path.suffix.lower() == ".parquet":
        return pd.read_parquet(path)
    return pd.read_csv(path, low_memory=False)


def write(frame: pd.DataFrame, path: Path) -> None:
    if path.suffix.lower() == ".parquet":
        frame.to_parquet(path, index=False, compression="zstd")
    else:
        frame.to_csv(path, index=False)


def longest_contiguous(mask: np.ndarray, time: pd.Series) -> int:
    if len(mask) == 0 or not np.any(mask):
        return 0
    clock = pd.to_datetime(time).astype("int64").to_numpy(float) / 3.6e12
    longest = current_start = None
    best = 0.0
    for index in range(len(mask) + 1):
        value = bool(mask[index]) if index < len(mask) else False
        continuation = (
            value
            and current_start is not None
            and index > current_start
            and clock[index] - clock[index - 1] <= 1.5
        )
        if value and current_start is None:
            current_start = index
        elif value and not continuation:
            best = max(best, clock[index - 1] - clock[current_start] + 1.0)
            current_start = index
        elif not value and current_start is not None:
            best = max(best, clock[index - 1] - clock[current_start] + 1.0)
            current_start = None
    return int(round(best))


def build_summary(frame: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    support = THRESHOLDS["support"]
    strong = THRESHOLDS["release_domain_qualifying"]
    west, east, south, north = THRESHOLDS["release_domain"]
    for track_id, full in frame.groupby("track_id", sort=True):
        full = full.sort_values("time")
        observed = full[
            full["position_source"].astype(str).str.lower().eq("observed")
        ].copy()
        if observed.empty:
            raise RuntimeError(f"track {track_id} has no observed rows")
        physical = (
            observed["max_vort_smoothed_v54rean"].ge(support["vorticity"])
            & observed["pressure_deficit_hpa_v54rean"].ge(support["pressure_deficit_hpa"])
            & observed["closed_isobars_2hpa_local_v54rean"].ge(support["closed_isobars_2hpa"])
            & observed["vort_peak_distance_km_v54rean"].le(support["vorticity_distance_km"])
            & observed["mslp_min_distance_km_v54rean"].le(support["pressure_distance_km"])
            & observed["vort_mslp_extrema_separation_km_v54rean"].le(support["extrema_separation_km"])
        ).fillna(False)
        release_domain_qualifying = (
            observed["lon"].between(west, east)
            & observed["lat"].between(south, north)
            & observed["imd_category_raw_v54rean"].ge(strong["minimum_category"])
            & observed["max_vort_smoothed_v54rean"].ge(strong["vorticity"])
            & observed["pressure_deficit_hpa_v54rean"].ge(strong["pressure_deficit_hpa"])
            & observed["heat_low_score"].le(strong["maximum_heat_low_score"])
        ).fillna(False)
        span = int(round((
            observed["time"].iloc[-1] - observed["time"].iloc[0]
        ).total_seconds() / 3600.0))
        supported = int(physical.sum())
        contiguous = longest_contiguous(physical.to_numpy(bool), observed["time"])
        core = int(release_domain_qualifying.sum())
        selected = (
            supported >= THRESHOLDS["minimum_supported_hours"]
            and contiguous >= THRESHOLDS["minimum_contiguous_supported_hours"]
            and span >= THRESHOLDS["minimum_observed_span_hours"]
            and len(observed) >= THRESHOLDS["minimum_observed_positions"]
            and core >= THRESHOLDS["minimum_release_domain_qualifying_positions"]
        )
        failures = []
        if supported < THRESHOLDS["minimum_supported_hours"]:
            failures.append("supported_hours")
        if contiguous < THRESHOLDS["minimum_contiguous_supported_hours"]:
            failures.append("contiguous_supported_hours")
        if span < THRESHOLDS["minimum_observed_span_hours"]:
            failures.append("observed_span")
        if len(observed) < THRESHOLDS["minimum_observed_positions"]:
            failures.append("observed_positions")
        if core < THRESHOLDS["minimum_release_domain_qualifying_positions"]:
            failures.append("release_domain_support")
        rows.append({
            "track_id": int(track_id),
            "start_time": full["time"].iloc[0],
            "end_time": full["time"].iloc[-1],
            "observed_start_time": observed["time"].iloc[0],
            "observed_end_time": observed["time"].iloc[-1],
            "rows": int(len(full)),
            "observed_positions": int(len(observed)),
            "observed_span_hours": span,
            "physically_supported_hours": supported,
            "maximum_contiguous_supported_hours": contiguous,
            "release_domain_qualifying_positions": core,
            "core_selected": selected,
            "rejection_reasons": ";".join(failures) if failures else "pass",
            "endpoint_reconciliation_count": int(
                pd.to_numeric(
                    full.get("v55_endpoint_reconciliation_count", pd.Series([0])),
                    errors="coerce",
                ).fillna(0).max()
            ),
        })
    return pd.DataFrame(rows).sort_values("track_id").reset_index(drop=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--track-summary", type=Path, required=True)
    parser.add_argument("--summary", type=Path, required=True)
    args = parser.parse_args()
    for path in (args.output, args.track_summary, args.summary):
        if path.exists():
            raise FileExistsError(path)
        path.parent.mkdir(parents=True, exist_ok=True)
    frame = read(args.input)
    frame["time"] = pd.to_datetime(frame["time"], errors="raise")
    tracks = build_summary(frame)
    tracks.to_parquet(args.track_summary, index=False, compression="zstd")
    selected_ids = set(tracks.loc[tracks["core_selected"], "track_id"].astype(int))
    output = frame[frame["track_id"].astype(int).isin(selected_ids)].copy()
    output["event_id"] = output["track_id"].astype(int)
    output["continuity_parent_track_id"] = output["track_id"].astype(int)
    audit_columns = {
        "v55_physically_supported_hours": "physically_supported_hours",
        "v55_maximum_contiguous_supported_hours": "maximum_contiguous_supported_hours",
        "v55_observed_span_hours": "observed_span_hours",
        "v55_observed_positions": "observed_positions",
        "v55_release_domain_qualifying_positions": "release_domain_qualifying_positions",
    }
    mapping = tracks.set_index("track_id")
    for output_column, summary_column in audit_columns.items():
        output[output_column] = output["track_id"].map(mapping[summary_column])
    output["v55_event_existence_gate"] = "calibrated_physical_support_v1"
    write(output, args.output)
    checks = {
        "every_output_event_passes": bool(
            tracks[tracks["track_id"].isin(selected_ids)]["core_selected"].all()
        ),
        "no_rows_added": len(output) <= len(frame),
        "identity_is_event_identity": bool(
            output["track_id"].eq(output["event_id"]).all()
            and output["track_id"].eq(output["continuity_parent_track_id"]).all()
        ),
        "all_output_metrics_finite": bool(
            np.isfinite(output["p95_anomaly_wind_125km_ms"]).all()
        ),
    }
    summary = {
        "schema": "lps-v5.5-calibrated-event-existence-v1",
        "status": "pass" if all(checks.values()) else "fail",
        "completed_at_utc": datetime.now(timezone.utc).isoformat(),
        "population_rule": (
            "genesis is not used; global physical coherence plus at least three "
            "strong observed positions in the India-influencing release domain"
        ),
        "thresholds": THRESHOLDS,
        "checks": checks,
        "statistics": {
            "input_events": int(len(tracks)),
            "selected_events": int(tracks["core_selected"].sum()),
            "rejected_events": int((~tracks["core_selected"]).sum()),
            "input_rows": int(len(frame)),
            "selected_rows": int(len(output)),
            "selected_reconciled_events": int(
                tracks[tracks["core_selected"]]["endpoint_reconciliation_count"].gt(0).sum()
            ),
        },
        "input": {"path": str(args.input.resolve()), "sha256": sha256(args.input)},
        "output": {"path": str(args.output.resolve()), "sha256": sha256(args.output)},
        "track_summary": {
            "path": str(args.track_summary.resolve()),
            "sha256": sha256(args.track_summary),
        },
    }
    args.summary.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))
    if summary["status"] != "pass":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
