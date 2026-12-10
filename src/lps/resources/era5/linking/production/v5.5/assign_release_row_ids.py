#!/usr/bin/env python3
"""Assign deterministic, non-null row IDs after final event reconciliation."""

from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd


METHOD = "track_time_sorted_int64_v1"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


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
    required = {"track_id", "time", "position_source", "candidate_uid"}
    missing = sorted(required - set(frame.columns))
    if missing:
        raise KeyError(f"input is missing columns: {missing}")
    if "detector_row_id" in frame.columns:
        raise ValueError("input already contains detector_row_id")

    frame["time"] = pd.to_datetime(frame["time"], errors="raise")
    frame.sort_values(["track_id", "time"], kind="mergesort", inplace=True)
    frame.reset_index(drop=True, inplace=True)
    if frame.duplicated(["track_id", "time"]).any():
        raise ValueError("input contains duplicate event/time rows")

    if "row_id" in frame.columns:
        frame.rename(columns={"row_id": "detector_row_id"}, inplace=True)
    else:
        frame["detector_row_id"] = pd.Series(pd.NA, index=frame.index, dtype="Int64")
    frame["row_id"] = np.arange(len(frame), dtype=np.int64)
    frame["row_id_method"] = METHOD

    observed = frame["position_source"].astype(str).str.lower().eq("observed")
    checks = {
        "one_row_per_event_time": not frame.duplicated(["track_id", "time"]).any(),
        "row_id_non_null": bool(frame["row_id"].notna().all()),
        "row_id_unique": int(frame["row_id"].nunique()) == len(frame),
        "row_id_contiguous": bool(
            np.array_equal(frame["row_id"].to_numpy(), np.arange(len(frame)))
        ),
        "observed_candidate_uids_present": bool(
            frame.loc[observed, "candidate_uid"].notna().all()
        ),
        "observed_detector_row_ids_present": bool(
            frame.loc[observed, "detector_row_id"].notna().all()
        ),
    }
    frame.to_parquet(args.output, index=False, compression="zstd")
    summary = {
        "schema": "lps-v5.5-publication-row-identity-v1",
        "status": "pass" if all(checks.values()) else "fail",
        "completed_at_utc": datetime.now(timezone.utc).isoformat(),
        "method": METHOD,
        "checks": checks,
        "statistics": {
            "rows": int(len(frame)),
            "events": int(frame["track_id"].nunique()),
            "observed_rows": int(observed.sum()),
            "detector_row_ids_present": int(frame["detector_row_id"].notna().sum()),
            "row_id_minimum": int(frame["row_id"].min()),
            "row_id_maximum": int(frame["row_id"].max()),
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
