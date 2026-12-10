#!/usr/bin/env python3
"""Audit close contemporaneous centres in a selected v5.5 catalogue."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import defaultdict
from datetime import datetime, timezone
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd


EARTH_RADIUS_KM = 6371.0088
MAXIMUM_AUDIT_DISTANCE_KM = 400.0
CASE_TIME = pd.Timestamp("1973-07-09 12:00:00")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def haversine_km(lon1: float, lat1: float, lon2: float, lat2: float) -> float:
    phi1, phi2 = np.deg2rad([lat1, lat2])
    dphi = phi2 - phi1
    dlon = np.deg2rad(lon2 - lon1)
    value = (
        np.sin(dphi / 2.0) ** 2
        + np.cos(phi1) * np.cos(phi2) * np.sin(dlon / 2.0) ** 2
    )
    return float(
        2.0 * EARTH_RADIUS_KM * np.arcsin(np.sqrt(np.clip(value, 0.0, 1.0)))
    )


def longest_hourly_run(times: list[pd.Timestamp]) -> int:
    if not times:
        return 0
    ordered = sorted(set(times))
    best = current = 1
    for previous, value in zip(ordered[:-1], ordered[1:]):
        if value - previous == pd.Timedelta(hours=1):
            current += 1
        else:
            best = max(best, current)
            current = 1
    return max(best, current)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--pairs", type=Path, required=True)
    parser.add_argument("--summary", type=Path, required=True)
    args = parser.parse_args()
    for path in (args.pairs, args.summary):
        if path.exists():
            raise FileExistsError(path)
        path.parent.mkdir(parents=True, exist_ok=True)

    columns = [
        "track_id", "time", "lon", "lat", "position_source",
        "event_peak_imd_category", "event_peak_imd_label",
    ]
    frame = pd.read_parquet(args.input, columns=columns)
    frame["time"] = pd.to_datetime(frame["time"], errors="raise")
    observed = frame[
        frame["position_source"].astype(str).str.lower().eq("observed")
    ].copy()
    records: dict[tuple[int, int], dict[str, object]] = defaultdict(
        lambda: {"distances": [], "times_100": [], "times_200": [], "times_300": [], "times_400": []}
    )
    for valid_time, group in observed.groupby("time", sort=True):
        if len(group) < 2:
            continue
        rows = list(group[["track_id", "lon", "lat"]].itertuples(index=False))
        for left, right in combinations(rows, 2):
            distance = haversine_km(left.lon, left.lat, right.lon, right.lat)
            if distance > MAXIMUM_AUDIT_DISTANCE_KM:
                continue
            pair = tuple(sorted((int(left.track_id), int(right.track_id))))
            record = records[pair]
            record["distances"].append(distance)
            record["times_400"].append(valid_time)
            for threshold in (100, 200, 300):
                if distance <= threshold:
                    record[f"times_{threshold}"].append(valid_time)

    event = (
        observed.groupby("track_id", sort=True)
        .agg(
            start_time=("time", "min"),
            end_time=("time", "max"),
            peak_category=("event_peak_imd_category", "first"),
            peak_label=("event_peak_imd_label", "first"),
        )
    )
    rows: list[dict[str, object]] = []
    for (left, right), record in sorted(records.items()):
        distances = np.asarray(record["distances"], dtype=float)
        row = {
            "track_id_a": left,
            "track_id_b": right,
            "peak_label_a": event.at[left, "peak_label"],
            "peak_label_b": event.at[right, "peak_label"],
            "minimum_distance_km": float(np.min(distances)),
            "median_close_distance_km": float(np.median(distances)),
            "close_hours_100km": len(record["times_100"]),
            "close_hours_200km": len(record["times_200"]),
            "close_hours_300km": len(record["times_300"]),
            "close_hours_400km": len(record["times_400"]),
            "maximum_contiguous_hours_300km": longest_hourly_run(record["times_300"]),
            "first_close_time": min(record["times_400"]),
            "last_close_time": max(record["times_400"]),
        }
        row["duplicate_review_candidate"] = bool(
            row["close_hours_300km"] >= 6
            and row["maximum_contiguous_hours_300km"] >= 3
        )
        rows.append(row)
    pairs = pd.DataFrame(rows)
    if len(pairs):
        pairs.sort_values(
            ["duplicate_review_candidate", "close_hours_300km", "minimum_distance_km"],
            ascending=[False, False, True],
            inplace=True,
        )
    pairs.to_csv(args.pairs, index=False)

    case = observed[observed["time"].eq(CASE_TIME)].copy()
    case = case[
        case["lon"].between(50.0, 78.0)
        & case["lat"].between(5.0, 30.0)
    ]
    summary = {
        "schema": "lps-v5.5-contemporaneous-centre-audit-v1",
        "status": "diagnostic",
        "completed_at_utc": datetime.now(timezone.utc).isoformat(),
        "definition": (
            "Pairs of distinct selected events with observed published centres "
            "within 400 km at the same UTC hour; review flag requires at least "
            "six hours within 300 km including a run of at least three hours."
        ),
        "statistics": {
            "selected_events": int(observed["track_id"].nunique()),
            "observed_rows": int(len(observed)),
            "pairs_within_400km": int(len(pairs)),
            "duplicate_review_candidates": int(
                pairs.get("duplicate_review_candidate", pd.Series(dtype=bool)).sum()
            ),
            "case_1973_07_09_12_arabian_sea_centres": int(len(case)),
            "case_1973_07_09_12_arabian_sea_track_ids": sorted(
                case["track_id"].astype(int).tolist()
            ),
        },
        "input": {"path": str(args.input.resolve()), "sha256": sha256(args.input)},
        "pairs": {"path": str(args.pairs.resolve()), "sha256": sha256(args.pairs)},
    }
    args.summary.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
