#!/usr/bin/env python3
"""Audit all-season pre-link candidate recall against IBTrACS.

This is deliberately a detector-ceiling diagnostic.  Official identities are
used only after detection, and simultaneous reference systems compete one to
one for distinct candidate centres.  Only the four candidate columns needed
for the audit are read, avoiding the multi-gigabyte memory footprint of the
legacy general-purpose oracle.
"""

from __future__ import annotations

import argparse
import glob
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment


IBTRACS_COLUMNS = ["SID", "NAME", "ISO_TIME", "LAT", "LON", "TRACK_TYPE"]
SEASONS = {
    1: "DJF", 2: "DJF", 3: "MAM", 4: "MAM", 5: "MAM",
    6: "JJAS", 7: "JJAS", 8: "JJAS", 9: "JJAS",
    10: "ON", 11: "ON", 12: "DJF",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ibtracs", type=Path, nargs="+", required=True)
    parser.add_argument("--candidate-glob", action="append", required=True)
    parser.add_argument("--start", default="2015-01-01")
    parser.add_argument("--end", default="2026-01-01")
    parser.add_argument(
        "--domain", type=float, nargs=4, default=(65.0, 100.0, 0.0, 32.0),
        metavar=("WEST", "EAST", "SOUTH", "NORTH"),
    )
    parser.add_argument("--minimum-reference-fixes", type=int, default=3)
    parser.add_argument("--time-tolerance-hours", type=float, default=1.6)
    parser.add_argument("--distance-gates-km", type=float, nargs="+", default=(150, 225, 350, 450))
    parser.add_argument("--output-prefix", type=Path, required=True)
    return parser.parse_args()


def read_reference(args: argparse.Namespace) -> tuple[pd.DataFrame, pd.DataFrame]:
    frames = []
    for source_rank, path in enumerate(args.ibtracs):
        frame = pd.read_csv(
            path, skiprows=[1], usecols=IBTRACS_COLUMNS, low_memory=False,
            na_values=[" ", ""],
        )
        frame["source_rank"] = source_rank
        frames.append(frame)
    data = pd.concat(frames, ignore_index=True)
    data["time"] = pd.to_datetime(data["ISO_TIME"], utc=True, errors="coerce")
    data["lat"] = pd.to_numeric(data["LAT"], errors="coerce")
    data["lon"] = pd.to_numeric(data["LON"], errors="coerce")
    data["track_type"] = data["TRACK_TYPE"].fillna("").astype(str).str.upper()
    start = pd.Timestamp(args.start, tz="UTC")
    end = pd.Timestamp(args.end, tz="UTC")
    west, east, south, north = args.domain
    valid = (
        data["SID"].notna()
        & data["time"].between(start, end, inclusive="left")
        & data["lat"].between(south, north)
        & data["lon"].between(west, east)
        & (data["track_type"].eq("MAIN") | data["track_type"].str.contains("PROVISIONAL"))
    )
    reference = data.loc[valid, ["SID", "NAME", "time", "lat", "lon", "source_rank"]].copy()
    reference.sort_values(["SID", "time", "source_rank"], inplace=True)
    reference.drop_duplicates(["SID", "time"], keep="first", inplace=True)
    counts = reference.groupby("SID")["time"].size()
    retained = counts[counts >= args.minimum_reference_fixes].index
    reference = reference[reference["SID"].isin(retained)].copy()
    storms = (
        reference.sort_values("time")
        .groupby("SID", sort=True)
        .agg(
            name=("NAME", lambda values: next((str(v).strip() for v in values if pd.notna(v) and str(v).strip()), "")),
            entry_time=("time", "first"),
            exit_time=("time", "last"),
            domain_reference_fixes=("time", "size"),
        )
        .reset_index()
    )
    storms["entry_month"] = storms["entry_time"].dt.month
    storms["season"] = storms["entry_month"].map(SEASONS)
    return reference, storms


def candidate_paths(patterns: list[str]) -> list[Path]:
    paths: list[Path] = []
    seen: set[Path] = set()
    for pattern in patterns:
        matches = [Path(value).resolve() for value in sorted(glob.glob(pattern))]
        if not matches:
            raise FileNotFoundError(f"candidate glob matched no files: {pattern}")
        for path in matches:
            if path not in seen:
                seen.add(path)
                paths.append(path)
    return paths


def read_candidates(patterns: list[str], start: str, end: str) -> tuple[pd.DataFrame, list[Path]]:
    paths = candidate_paths(patterns)
    parts = []
    wanted = {"time", "lon", "lat", "candidate_id"}
    for file_index, path in enumerate(paths):
        frame = pd.read_csv(path, usecols=lambda column: column in wanted, low_memory=False)
        frame["time"] = pd.to_datetime(frame["time"], utc=True, errors="coerce")
        frame["lon"] = pd.to_numeric(frame["lon"], errors="coerce")
        frame["lat"] = pd.to_numeric(frame["lat"], errors="coerce")
        frame["candidate_uid"] = file_index * 100_000 + np.arange(len(frame), dtype=np.int64)
        parts.append(frame[["time", "lon", "lat", "candidate_uid"]])
    candidates = pd.concat(parts, ignore_index=True)
    start_time = pd.Timestamp(start, tz="UTC")
    end_time = pd.Timestamp(end, tz="UTC")
    candidates = candidates[
        candidates["time"].between(start_time, end_time, inclusive="left")
        & candidates[["lon", "lat"]].notna().all(axis=1)
    ].copy()
    candidates.sort_values(["time", "candidate_uid"], inplace=True)
    return candidates, paths


def haversine_matrix_km(
    ref_lat: np.ndarray, ref_lon: np.ndarray, cand_lat: np.ndarray, cand_lon: np.ndarray
) -> np.ndarray:
    radius = 6371.0088
    phi1 = np.radians(ref_lat)[:, None]
    phi2 = np.radians(cand_lat)[None, :]
    dphi = phi2 - phi1
    dlon = np.radians(cand_lon)[None, :] - np.radians(ref_lon)[:, None]
    value = np.sin(dphi / 2) ** 2 + np.cos(phi1) * np.cos(phi2) * np.sin(dlon / 2) ** 2
    return radius * 2 * np.arctan2(np.sqrt(value), np.sqrt(np.maximum(0, 1 - value)))


def nearest_candidate_time(times_ns: np.ndarray, target_ns: int, tolerance_hours: float) -> int | None:
    position = int(np.searchsorted(times_ns, target_ns))
    indexes = [index for index in (position - 1, position) if 0 <= index < len(times_ns)]
    if not indexes:
        return None
    best = min(indexes, key=lambda index: (abs(int(times_ns[index]) - target_ns), int(times_ns[index])))
    if abs(int(times_ns[best]) - target_ns) > tolerance_hours * 3_600_000_000_000:
        return None
    return int(times_ns[best])


def audit(
    reference: pd.DataFrame,
    candidates: pd.DataFrame,
    gates: list[float],
    tolerance_hours: float,
) -> pd.DataFrame:
    grouped_candidates = {
        int(pd.Timestamp(time).value): group.reset_index(drop=True)
        for time, group in candidates.groupby("time", sort=True)
    }
    candidate_times = np.asarray(sorted(grouped_candidates), dtype=np.int64)
    rows: list[dict[str, object]] = []
    for ref_time, systems in reference.groupby("time", sort=True):
        target_ns = int(pd.Timestamp(ref_time).value)
        candidate_ns = nearest_candidate_time(candidate_times, target_ns, tolerance_hours)
        snapshot = grouped_candidates.get(candidate_ns, candidates.iloc[0:0])
        distances = haversine_matrix_km(
            systems["lat"].to_numpy(float), systems["lon"].to_numpy(float),
            snapshot["lat"].to_numpy(float), snapshot["lon"].to_numpy(float),
        ) if len(snapshot) else np.empty((len(systems), 0))
        for gate in gates:
            unmatched_cost = gate + 1.0
            cost = np.full((len(systems), len(snapshot) + len(systems)), unmatched_cost)
            if len(snapshot):
                cost[:, :len(snapshot)] = np.where(distances <= gate, distances, 1.0e9)
            assigned_rows, assigned_columns = linear_sum_assignment(cost)
            assignments = dict(zip(assigned_rows.tolist(), assigned_columns.tolist()))
            for system_index, (_, system) in enumerate(systems.reset_index(drop=True).iterrows()):
                column = assignments[system_index]
                assigned = bool(column < len(snapshot) and distances[system_index, column] <= gate)
                rows.append({
                    "distance_gate_km": float(gate),
                    "sid": str(system["SID"]),
                    "reference_time": ref_time,
                    "reference_lon": float(system["lon"]),
                    "reference_lat": float(system["lat"]),
                    "simultaneous_reference_systems": int(len(systems)),
                    "candidate_time": pd.Timestamp(candidate_ns, tz="UTC") if candidate_ns is not None else pd.NaT,
                    "candidate_rows": int(len(snapshot)),
                    "assigned": assigned,
                    "distance_km": float(distances[system_index, column]) if assigned else np.nan,
                    "candidate_lon": float(snapshot.iloc[column]["lon"]) if assigned else np.nan,
                    "candidate_lat": float(snapshot.iloc[column]["lat"]) if assigned else np.nan,
                    "candidate_uid": int(snapshot.iloc[column]["candidate_uid"]) if assigned else pd.NA,
                })
    return pd.DataFrame(rows)


def summarise(assignments: pd.DataFrame, storms: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, object]]:
    coverage = (
        assignments.groupby(["distance_gate_km", "sid"], sort=True)
        .agg(
            reference_fixes=("assigned", "size"),
            assigned_fixes=("assigned", "sum"),
            median_distance_km=("distance_km", "median"),
            p90_distance_km=("distance_km", lambda values: values.quantile(0.9)),
        )
        .reset_index()
        .merge(storms, left_on="sid", right_on="SID", how="left")
    )
    coverage["fix_recall"] = coverage["assigned_fixes"] / coverage["reference_fixes"]
    coverage["ever_detected"] = coverage["assigned_fixes"] > 0
    by_gate: dict[str, object] = {}
    for gate, group in assignments.groupby("distance_gate_km", sort=True):
        events = coverage[coverage["distance_gate_km"].eq(gate)]
        season_rows = []
        for season in ("DJF", "MAM", "JJAS", "ON"):
            subset = events[events["season"].eq(season)]
            season_rows.append({
                "season": season,
                "reference_events": int(len(subset)),
                "events_ever_detected": int(subset["ever_detected"].sum()),
                "event_detection_recall": float(subset["ever_detected"].mean()) if len(subset) else None,
                "mean_event_fix_recall": float(subset["fix_recall"].mean()) if len(subset) else None,
            })
        simultaneous = group[group["simultaneous_reference_systems"].gt(1)]
        by_gate[f"{gate:g}"] = {
            "reference_events": int(events["sid"].nunique()),
            "reference_fixes": int(len(group)),
            "assigned_fixes": int(group["assigned"].sum()),
            "one_to_one_candidate_fix_recall": float(group["assigned"].mean()),
            "events_ever_detected": int(events["ever_detected"].sum()),
            "event_detection_recall": float(events["ever_detected"].mean()),
            "mean_event_fix_recall": float(events["fix_recall"].mean()),
            "simultaneous_reference_fixes": int(len(simultaneous)),
            "simultaneous_fix_recall": float(simultaneous["assigned"].mean()) if len(simultaneous) else None,
            "median_assigned_distance_km": float(group.loc[group["assigned"], "distance_km"].median()),
            "p90_assigned_distance_km": float(group.loc[group["assigned"], "distance_km"].quantile(0.9)),
            "by_entry_season": season_rows,
        }
    return coverage, {"by_gate_km": by_gate}


def main() -> None:
    args = parse_args()
    if args.minimum_reference_fixes < 1:
        raise ValueError("--minimum-reference-fixes must be positive")
    gates = sorted(set(float(value) for value in args.distance_gates_km))
    reference, storms = read_reference(args)
    candidates, paths = read_candidates(args.candidate_glob, args.start, args.end)
    assignments = audit(reference, candidates, gates, args.time_tolerance_hours)
    coverage, summary = summarise(assignments, storms)
    prefix = args.output_prefix
    prefix.parent.mkdir(parents=True, exist_ok=True)
    assignments_path = prefix.with_name(prefix.name + "_assignments.parquet")
    coverage_path = prefix.with_name(prefix.name + "_event_coverage.csv")
    summary_path = prefix.with_name(prefix.name + "_summary.json")
    assignments.to_parquet(assignments_path, index=False, compression="zstd")
    coverage.to_csv(coverage_path, index=False)
    payload = {
        "schema": "lps-v5.6-allseason-candidate-recall-v1",
        "period": {"start": args.start, "end_exclusive": args.end},
        "release_domain": list(map(float, args.domain)),
        "minimum_reference_fixes": args.minimum_reference_fixes,
        "time_tolerance_hours": args.time_tolerance_hours,
        "distance_gates_km": gates,
        "reference": {
            "events": int(storms["SID"].nunique()),
            "fixes": int(len(reference)),
            "files": [str(path.resolve()) for path in args.ibtracs],
        },
        "candidates": {"rows": int(len(candidates)), "files": len(paths)},
        **summary,
        "outputs": {
            "assignments": str(assignments_path.resolve()),
            "event_coverage": str(coverage_path.resolve()),
        },
    }
    summary_path.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps(payload, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
