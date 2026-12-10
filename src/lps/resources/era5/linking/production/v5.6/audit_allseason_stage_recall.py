#!/usr/bin/env python3
"""Compare all-season IBTrACS position recall through catalogue stages."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import polars as pl
import pyarrow.parquet as pq
from scipy.optimize import linear_sum_assignment

from audit_allseason_candidate_recall import (
    haversine_matrix_km,
    nearest_candidate_time,
    read_reference,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ibtracs", type=Path, nargs="+", required=True)
    parser.add_argument(
        "--stage", action="append", required=True,
        help="NAME=PARQUET; repeat for each processing stage",
    )
    parser.add_argument("--start", default="2015-01-01")
    parser.add_argument("--end", default="2026-01-01")
    parser.add_argument("--domain", type=float, nargs=4, default=(65, 100, 0, 32))
    parser.add_argument("--minimum-reference-fixes", type=int, default=3)
    parser.add_argument("--time-tolerance-hours", type=float, default=1.6)
    parser.add_argument("--distance-gates-km", type=float, nargs="+", default=(150, 225, 350))
    parser.add_argument("--output-dir", type=Path, required=True)
    return parser.parse_args()


def parse_stages(values: list[str]) -> list[tuple[str, Path]]:
    stages = []
    names = set()
    for value in values:
        if "=" not in value:
            raise ValueError(f"stage must be NAME=PARQUET: {value}")
        name, path_text = value.split("=", 1)
        name = name.strip()
        path = Path(path_text).resolve()
        if not name or name in names:
            raise ValueError(f"stage name is empty or duplicated: {name!r}")
        if not path.is_file():
            raise FileNotFoundError(path)
        names.add(name)
        stages.append((name, path))
    return stages


def read_stage(path: Path, args: argparse.Namespace) -> pd.DataFrame:
    if path.suffix.lower() in {".csv", ".gz"}:
        start = pd.Timestamp(args.start, tz="UTC")
        end = pd.Timestamp(args.end, tz="UTC")
        lazy = pl.scan_csv(
            path,
            schema_overrides={
                "lps53_member_tracklets": pl.String,
                "track_member_tracklets": pl.String,
            },
            try_parse_dates=False,
        )
        names = set(lazy.collect_schema().names())
        identity = "continuity_parent_track_id" if "continuity_parent_track_id" in names else "track_id"
        required = {identity, "time", "lon", "lat"}
        missing = sorted(required - names)
        if missing:
            raise ValueError(f"{path}: missing columns {missing}")
        expressions = [
            pl.col(identity).cast(pl.String).alias("track_id"),
            pl.col("time").cast(pl.String).str.to_datetime(strict=False).alias("time"),
            pl.col("lon").cast(pl.Float64),
            pl.col("lat").cast(pl.Float64),
        ]
        for optional in ("position_source", "candidate_diagnostics_available"):
            if optional in names:
                expressions.append(pl.col(optional))
        lazy = lazy.select(expressions).filter(
            pl.col("time").is_between(
                start.tz_localize(None).to_pydatetime(),
                end.tz_localize(None).to_pydatetime(),
                closed="left",
            )
        )
        frame = lazy.collect(engine="streaming").to_pandas()
        frame["time"] = pd.to_datetime(frame["time"], utc=True, errors="coerce")
        if "position_source" in frame:
            frame = frame[frame["position_source"].astype(str).str.lower().eq("observed")].copy()
        elif "candidate_diagnostics_available" in frame:
            frame = frame[frame["candidate_diagnostics_available"].fillna(False).astype(bool)].copy()
        west, east, south, north = args.domain
        buffer_degrees = max(args.distance_gates_km) / 90.0 + 1.0
        frame = frame[
            frame["lon"].between(west - buffer_degrees, east + buffer_degrees)
            & frame["lat"].between(south - buffer_degrees, north + buffer_degrees)
        ].copy()
        frame.sort_values(["time", "track_id"], inplace=True)
        frame.drop_duplicates(["time", "track_id"], keep="first", inplace=True)
        return frame[["track_id", "time", "lon", "lat"]]

    schema = pq.ParquetFile(path).schema_arrow
    names = set(schema.names)
    identity = "continuity_parent_track_id" if "continuity_parent_track_id" in names else "track_id"
    required = {identity, "time", "lon", "lat"}
    missing = sorted(required - names)
    if missing:
        raise ValueError(f"{path}: missing columns {missing}")
    columns = [identity, "time", "lon", "lat"]
    for optional in ("position_source", "candidate_diagnostics_available", "year"):
        if optional in names:
            columns.append(optional)
    start = pd.Timestamp(args.start, tz="UTC")
    end = pd.Timestamp(args.end, tz="UTC")
    filters = None
    if "year" in names:
        filters = [("year", ">=", start.year), ("year", "<=", end.year)]
    frame = pq.read_table(path, columns=columns, filters=filters).to_pandas()
    frame.rename(columns={identity: "track_id"}, inplace=True)
    frame["time"] = pd.to_datetime(frame["time"], utc=True, errors="coerce")
    frame["lon"] = pd.to_numeric(frame["lon"], errors="coerce")
    frame["lat"] = pd.to_numeric(frame["lat"], errors="coerce")
    frame = frame[
        frame["time"].between(start, end, inclusive="left")
        & frame[["track_id", "lon", "lat"]].notna().all(axis=1)
    ].copy()
    if "position_source" in frame:
        frame = frame[frame["position_source"].astype(str).str.lower().eq("observed")].copy()
    elif "candidate_diagnostics_available" in frame:
        frame = frame[frame["candidate_diagnostics_available"].fillna(False).astype(bool)].copy()
    west, east, south, north = args.domain
    buffer_degrees = max(args.distance_gates_km) / 90.0 + 1.0
    frame = frame[
        frame["lon"].between(west - buffer_degrees, east + buffer_degrees)
        & frame["lat"].between(south - buffer_degrees, north + buffer_degrees)
    ].copy()
    frame["track_id"] = frame["track_id"].astype(str)
    frame.sort_values(["time", "track_id"], inplace=True)
    frame.drop_duplicates(["time", "track_id"], keep="first", inplace=True)
    return frame[["track_id", "time", "lon", "lat"]]


def assign_stage(
    reference: pd.DataFrame,
    positions: pd.DataFrame,
    gates: list[float],
    tolerance_hours: float,
) -> pd.DataFrame:
    grouped = {
        int(pd.Timestamp(time).value): group.reset_index(drop=True)
        for time, group in positions.groupby("time", sort=True)
    }
    times_ns = np.asarray(sorted(grouped), dtype=np.int64)
    empty = positions.iloc[0:0]
    rows = []
    for reference_time, systems in reference.groupby("time", sort=True):
        target_ns = int(pd.Timestamp(reference_time).value)
        position_ns = nearest_candidate_time(times_ns, target_ns, tolerance_hours)
        snapshot = grouped.get(position_ns, empty)
        distances = haversine_matrix_km(
            systems["lat"].to_numpy(float), systems["lon"].to_numpy(float),
            snapshot["lat"].to_numpy(float), snapshot["lon"].to_numpy(float),
        ) if len(snapshot) else np.empty((len(systems), 0))
        systems = systems.reset_index(drop=True)
        for gate in gates:
            cost = np.full((len(systems), len(snapshot) + len(systems)), gate + 1.0)
            if len(snapshot):
                cost[:, :len(snapshot)] = np.where(distances <= gate, distances, 1.0e9)
            row_indexes, columns = linear_sum_assignment(cost)
            selected = dict(zip(row_indexes.tolist(), columns.tolist()))
            for index, system in systems.iterrows():
                column = selected[index]
                assigned = bool(column < len(snapshot) and distances[index, column] <= gate)
                rows.append({
                    "distance_gate_km": gate,
                    "sid": str(system["SID"]),
                    "reference_time": reference_time,
                    "simultaneous_reference_systems": len(systems),
                    "assigned": assigned,
                    "track_id": str(snapshot.iloc[column]["track_id"]) if assigned else "",
                    "distance_km": float(distances[index, column]) if assigned else np.nan,
                })
    return pd.DataFrame(rows)


def coverage_table(assignments: pd.DataFrame, storms: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (gate, sid), group in assignments.groupby(["distance_gate_km", "sid"], sort=True):
        assigned = group[group["assigned"]]
        identities = assigned["track_id"].value_counts()
        sustained = identities[identities >= 3]
        rows.append({
            "distance_gate_km": gate,
            "sid": sid,
            "reference_fixes": len(group),
            "assigned_fixes": int(group["assigned"].sum()),
            "fix_recall": float(group["assigned"].mean()),
            "detected_at_least_three_fixes": int(group["assigned"].sum()) >= 3,
            "assigned_identity_count": int(len(identities)),
            "sustained_identity_count": int(len(sustained)),
            "dominant_identity": identities.index[0] if len(identities) else "",
            "dominant_identity_fixes": int(identities.iloc[0]) if len(identities) else 0,
            "dominant_identity_fraction": float(identities.iloc[0] / len(assigned)) if len(assigned) else 0.0,
            "median_distance_km": float(assigned["distance_km"].median()) if len(assigned) else np.nan,
            "p90_distance_km": float(assigned["distance_km"].quantile(0.9)) if len(assigned) else np.nan,
        })
    return pd.DataFrame(rows).merge(storms, left_on="sid", right_on="SID", how="left")


def stage_summary(name: str, positions: pd.DataFrame, assignments: pd.DataFrame, coverage: pd.DataFrame) -> dict:
    gates = {}
    for gate, group in assignments.groupby("distance_gate_km", sort=True):
        events = coverage[coverage["distance_gate_km"].eq(gate)]
        concurrent = group[group["simultaneous_reference_systems"].gt(1)]
        by_season = []
        for season in ("DJF", "MAM", "JJAS", "ON"):
            subset = events[events["season"].eq(season)]
            by_season.append({
                "season": season,
                "reference_events": int(len(subset)),
                "events_with_three_fixes": int(subset["detected_at_least_three_fixes"].sum()),
                "event_recall": float(subset["detected_at_least_three_fixes"].mean()) if len(subset) else None,
                "mean_fix_recall": float(subset["fix_recall"].mean()) if len(subset) else None,
                "median_dominant_identity_fraction": float(subset["dominant_identity_fraction"].median()) if len(subset) else None,
            })
        gates[f"{gate:g}"] = {
            "reference_events": int(len(events)),
            "events_with_three_fixes": int(events["detected_at_least_three_fixes"].sum()),
            "event_recall": float(events["detected_at_least_three_fixes"].mean()),
            "reference_fixes": int(len(group)),
            "assigned_fixes": int(group["assigned"].sum()),
            "fix_recall": float(group["assigned"].mean()),
            "simultaneous_fix_recall": float(concurrent["assigned"].mean()) if len(concurrent) else None,
            "median_dominant_identity_fraction": float(events["dominant_identity_fraction"].median()),
            "events_with_multiple_sustained_identities": int(events["sustained_identity_count"].gt(1).sum()),
            "by_entry_season": by_season,
        }
    return {
        "stage": name,
        "observed_position_rows": int(len(positions)),
        "observed_tracks": int(positions["track_id"].nunique()),
        "by_gate_km": gates,
    }


def main() -> None:
    args = parse_args()
    stages = parse_stages(args.stage)
    gates = sorted(set(map(float, args.distance_gates_km)))
    reference, storms = read_reference(args)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    summaries = []
    for name, path in stages:
        positions = read_stage(path, args)
        assignments = assign_stage(reference, positions, gates, args.time_tolerance_hours)
        coverage = coverage_table(assignments, storms)
        assignments.to_parquet(args.output_dir / f"{name}_assignments.parquet", index=False, compression="zstd")
        coverage.to_csv(args.output_dir / f"{name}_event_coverage.csv", index=False)
        summary = stage_summary(name, positions, assignments, coverage)
        summary["path"] = str(path)
        summaries.append(summary)
        print(json.dumps(summary, indent=2, allow_nan=False))
    payload = {
        "schema": "lps-v5.6-allseason-stage-recall-v1",
        "period": {"start": args.start, "end_exclusive": args.end},
        "release_domain": list(map(float, args.domain)),
        "reference_events": int(storms["SID"].nunique()),
        "reference_fixes": int(len(reference)),
        "stages": summaries,
    }
    (args.output_dir / "stage_recall_summary.json").write_text(
        json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
