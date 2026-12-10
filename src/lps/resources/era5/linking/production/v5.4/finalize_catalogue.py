#!/usr/bin/env python3
"""Merge monthly v5.4 physics products and enforce publication completeness."""

from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import polars as pl
import pyarrow as pa
import pyarrow.parquet as pq


REQUIRED = [
	"max_vort_smoothed", "precip_1hr", "precip_24hr", "precip_24hr_valid_hours",
	"max_wind", "pressure_deficit_hpa",
	"q850_mean_gkg", "q700_mean_gkg", "q500_mean_gkg",
	"rh850_mean_pct", "rh700_mean_pct", "rh500_mean_pct",
	"t850_mean_k", "t700_mean_k", "t500_mean_k", "orography_m", "land_fraction",
	"rh_deep_mean_pct", "q_deep_mean_gkg", "mean_vort_deep",
]


def sha256(path: Path) -> str:
	digest = hashlib.sha256()
	with path.open("rb") as stream:
		for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
			digest.update(chunk)
	return digest.hexdigest()


def main() -> None:
	parser = argparse.ArgumentParser()
	parser.add_argument("--manifest", type=Path, required=True)
	parser.add_argument("--monthly-dir", type=Path, required=True)
	parser.add_argument("--out", type=Path, required=True)
	parser.add_argument("--summary", type=Path, required=True)
	args = parser.parse_args()
	for path in (args.out, args.summary):
		if path.exists():
			raise FileExistsError(path)
		path.parent.mkdir(parents=True, exist_ok=True)
	manifest = pd.read_csv(args.manifest, dtype={"yyyymm": str})
	temporary = args.out.with_name(args.out.name + ".partial")
	writer: pq.ParquetWriter | None = None
	monthly = []
	rows = 0
	try:
		for item in manifest.itertuples(index=False):
			path = args.monthly_dir / f"diagnostics-{item.yyyymm}.parquet"
			status_path = args.monthly_dir / f"diagnostics-{item.yyyymm}.status.json"
			if not path.is_file() or not status_path.is_file():
				raise FileNotFoundError(f"missing monthly output/status: {item.yyyymm}")
			status = json.loads(status_path.read_text())
			if (
				status.get("status") != "complete"
				or status.get("input_sha256") != item.sha256
				or status.get("output_sha256") != sha256(path)
			):
				raise RuntimeError(f"invalid monthly status: {item.yyyymm}")
			table = pq.read_table(path)
			if writer is None:
				writer = pq.ParquetWriter(temporary, table.schema, compression="zstd", compression_level=7)
			else:
				table = table.cast(writer.schema, safe=False)
			writer.write_table(table, row_group_size=len(table))
			rows += len(table)
			monthly.append({
				"yyyymm": item.yyyymm, "rows": len(table), "input_sha256": item.sha256,
				"path": str(path.resolve()), "sha256": status["output_sha256"],
			})
	finally:
		if writer is not None:
			writer.close()
	if rows != int(manifest["rows"].sum()):
		raise RuntimeError(f"final rows {rows} != manifest rows {int(manifest['rows'].sum())}")
	temporary.replace(args.out)
	lf = pl.scan_parquet(args.out)
	stats = lf.select(
		pl.len().alias("rows"), pl.col("track_id").n_unique().alias("tracks"),
		(pl.col("position_source") == "observed").sum().alias("observed_rows"),
		(pl.col("position_source") != "observed").sum().alias("posterior_rows"),
		pl.col("physics_complete").fill_null(False).sum().alias("physics_complete_rows"),
		(pl.col("physics_source") != "era5_resampled_at_published_centre").sum().alias("invalid_physics_source_rows"),
		((~pl.col("lon").is_between(55.0, 105.0)) | (~pl.col("lat").is_between(-5.0, 37.0))).sum().alias("outside_buffer_rows"),
		*[pl.col(column).is_null().sum().alias(f"null_{column}") for column in REQUIRED],
	).collect(engine="streaming").row(0, named=True)
	null_counts = {column: int(stats[f"null_{column}"]) for column in REQUIRED}
	qa = {
		"row_count_matches_manifest": stats["rows"] == rows,
		"all_rows_have_complete_physics": stats["physics_complete_rows"] == rows,
		"all_rows_have_published_centre_provenance": stats["invalid_physics_source_rows"] == 0,
		"required_fields_have_no_nulls": all(value == 0 for value in null_counts.values()),
	}
	summary = {
		"schema": "lps-v5.4-core-complete-physics-v1",
		"status": "pass" if all(qa.values()) else "fail",
		"completed_at_utc": datetime.now(timezone.utc).isoformat(),
		"output": {"path": str(args.out.resolve()), "sha256": sha256(args.out), "bytes": args.out.stat().st_size},
		"statistics": stats, "required_field_null_counts": null_counts, "qa": qa,
		"monthly_manifest": {"path": str(args.manifest.resolve()), "sha256": sha256(args.manifest), "months": len(manifest)},
		"monthly_outputs": monthly,
	}
	args.summary.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
	print(json.dumps(summary, indent=2, sort_keys=True))
	if summary["status"] != "pass":
		raise SystemExit(1)


if __name__ == "__main__":
	main()
