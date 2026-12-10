#!/usr/bin/env python3
"""Join monthly v5.5 wind metrics one-to-one onto complete final-centre physics."""

from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import polars as pl


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--monthly-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--summary", type=Path, required=True)
    args = parser.parse_args()
    for path in (args.output, args.summary):
        if path.exists():
            raise FileExistsError(path)
        path.parent.mkdir(parents=True, exist_ok=True)
    manifest = pd.read_csv(args.manifest, dtype={"yyyymm": str})
    files: list[str] = []
    monthly: list[dict[str, object]] = []
    for item in manifest.itertuples(index=False):
        path = args.monthly_dir / f"wind-{item.yyyymm}.parquet"
        status_path = args.monthly_dir / f"wind-{item.yyyymm}.status.json"
        if not path.is_file() or not status_path.is_file():
            raise FileNotFoundError(f"missing wind output/status: {item.yyyymm}")
        status = json.loads(status_path.read_text(encoding="utf-8"))
        if (
            status.get("status") != "complete"
            or status.get("input_sha256") != item.sha256
            or status.get("output_sha256") != sha256(path)
        ):
            raise RuntimeError(f"invalid wind status: {item.yyyymm}")
        files.append(str(path))
        monthly.append({
            "yyyymm": item.yyyymm,
            "rows": int(status["rows"]),
            "path": str(path.resolve()),
            "sha256": status["output_sha256"],
        })
    source = pl.scan_parquet(args.input)
    wind = pl.scan_parquet(files)
    output = source.join(
        wind, on="row_id", how="left", maintain_order="left", validate="1:1"
    )
    output.sink_parquet(
        args.output, compression="zstd", compression_level=7, engine="streaming"
    )
    stats = pl.scan_parquet(args.output).select(
        pl.len().alias("rows"),
        pl.col("row_id").n_unique().alias("unique_row_ids"),
        pl.col("p95_anomaly_wind_125km_ms").is_null().sum().alias("null_metric"),
        pl.col("track_id_wind_audit").is_null().sum().alias("null_track_audit"),
        (pl.col("track_id") != pl.col("track_id_wind_audit")).sum().alias("track_mismatch"),
        (pl.col("time").cast(pl.String) != pl.col("time_wind_audit").cast(pl.String)).sum().alias("time_mismatch"),
    ).collect(engine="streaming").row(0, named=True)
    checks = {
        "one_metric_per_row": stats["rows"] == stats["unique_row_ids"],
        "metric_complete": stats["null_metric"] == 0,
        "audit_keys_complete": stats["null_track_audit"] == 0,
        "track_keys_match": stats["track_mismatch"] == 0,
        "time_keys_match": stats["time_mismatch"] == 0,
        "manifest_row_count_matches": stats["rows"] == int(manifest["rows"].sum()),
    }
    summary = {
        "schema": "lps-v5.5-wind-metric-merge-v1",
        "status": "pass" if all(checks.values()) else "fail",
        "completed_at_utc": datetime.now(timezone.utc).isoformat(),
        "checks": checks,
        "statistics": stats,
        "input": {"path": str(args.input.resolve()), "sha256": sha256(args.input)},
        "output": {"path": str(args.output.resolve()), "sha256": sha256(args.output)},
        "monthly_outputs": monthly,
    }
    args.summary.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))
    if summary["status"] != "pass":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
