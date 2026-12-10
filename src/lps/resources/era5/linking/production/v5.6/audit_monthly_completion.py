#!/usr/bin/env python3
"""Audit manifest-partitioned recomputation outputs and report missing task IDs."""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd


def compress_task_ids(values: list[int]) -> str:
    if not values:
        return ""
    ranges: list[str] = []
    start = previous = values[0]
    for value in values[1:]:
        if value == previous + 1:
            previous = value
            continue
        ranges.append(str(start) if start == previous else f"{start}-{previous}")
        start = previous = value
    ranges.append(str(start) if start == previous else f"{start}-{previous}")
    return ",".join(ranges)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--stem", default="diagnostics")
    parser.add_argument("--audit", type=Path, required=True)
    parser.add_argument("--require-complete", action="store_true")
    args = parser.parse_args()

    manifest = pd.read_csv(args.manifest, dtype={"yyyymm": str})
    if manifest["task_id"].tolist() != list(range(len(manifest))):
        raise ValueError("manifest task IDs are not contiguous")
    completed: list[int] = []
    missing: list[dict[str, object]] = []
    for row in manifest.itertuples(index=False):
        parquet = args.output_dir / f"{args.stem}-{row.yyyymm}.parquet"
        status_path = args.output_dir / f"{args.stem}-{row.yyyymm}.status.json"
        reason = None
        status: dict[str, object] = {}
        if not parquet.is_file():
            reason = "parquet_missing"
        elif not status_path.is_file():
            reason = "status_missing"
        else:
            try:
                status = json.loads(status_path.read_text(encoding="utf-8"))
            except Exception as error:
                reason = f"status_unreadable:{type(error).__name__}"
            if reason is None and status.get("status") != "complete":
                reason = f"status_{status.get('status', 'unknown')}"
            if reason is None and int(status.get("rows", -1)) != int(row.rows):
                reason = "row_count_mismatch"
            if reason is None and status.get("input_sha256") != row.sha256:
                reason = "input_hash_mismatch"
        if reason is None:
            completed.append(int(row.task_id))
        else:
            missing.append(
                {"task_id": int(row.task_id), "yyyymm": row.yyyymm, "reason": reason}
            )
    missing_ids = [record["task_id"] for record in missing]
    payload = {
        "schema": "lps-v5.6-monthly-completion-audit-v1",
        "status": "pass" if not missing else "incomplete",
        "completed_at_utc": datetime.now(timezone.utc).isoformat(),
        "manifest": str(args.manifest.resolve()),
        "output_directory": str(args.output_dir.resolve()),
        "expected_tasks": int(len(manifest)),
        "completed_tasks": len(completed),
        "missing_tasks": len(missing),
        "missing_array_spec": compress_task_ids(missing_ids),
        "missing": missing,
    }
    args.audit.parent.mkdir(parents=True, exist_ok=True)
    args.audit.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: value for key, value in payload.items() if key != "missing"}, indent=2))
    if args.require_complete and missing:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
