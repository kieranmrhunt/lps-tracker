#!/usr/bin/env python3
"""Append detector diagnostics to the frozen v5.3.1 linked catalogue.

The production linker intentionally used its memory-efficient column set.  This
utility reconstructs the scientifically richer output without changing any
association, position, track identity, or posterior row.  Observed rows are
joined one-to-one to the immutable detector archive by ``candidate_uid``;
posterior rows retain null detector diagnostics.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import OrderedDict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq


ROOT = Path(__file__).resolve().parent
DEFAULT_TRACKS = ROOT / "tracks/lps_v5.3.1-era5-1940-2025-parallel.csv"
DEFAULT_CANDIDATES = ROOT / "parts_lps_v5.3.1_era5_1940_2025"
DEFAULT_COLLECTION = ROOT / "tracks/lps_v5.3.json"
DEFAULT_OUT = ROOT / "tracks/lps_v5.3.1-era5-1940-2025-parallel-enriched.parquet"

NA_VALUES = ["", "nan", "NaN", "NA", "na", "None", "null"]
CANDIDATE_STRING_COLUMNS = {
	"candidate_uid", "time", "imd_label_raw", "centre_method", "candidate_tile",
	"legacy_emit_reasons", "retention_reason", "pressure_level_validity_source",
}
DERIVED_COLUMNS = [
	"rh_deep_mean_pct", "q_deep_mean_gkg", "mean_vort_deep",
	"t850_minus_t500_k", "t700_minus_t500_k",
	"t_inner_minus_annulus_deep_k", "vort500_to_850_ratio",
	"steering_speed_ms", "track_speed_ms",
]


def sha256(path: Path) -> str:
	digest = hashlib.sha256()
	with path.open("rb") as stream:
		for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
			digest.update(block)
	return digest.hexdigest()


def utc_now() -> str:
	return datetime.now(timezone.utc).isoformat()


def header(path: Path) -> list[str]:
	with path.open(newline="") as stream:
		return next(csv.reader(stream))


def parse_args() -> argparse.Namespace:
	parser = argparse.ArgumentParser(description=__doc__)
	parser.add_argument("--tracks", type=Path, default=DEFAULT_TRACKS)
	parser.add_argument("--candidate-dir", type=Path, default=DEFAULT_CANDIDATES)
	parser.add_argument("--candidate-collection", type=Path, default=DEFAULT_COLLECTION)
	parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
	parser.add_argument("--summary-out", type=Path)
	parser.add_argument("--chunk-rows", type=int, default=100_000)
	parser.add_argument("--candidate-cache-months", type=int, default=18)
	parser.add_argument("--force", action="store_true")
	return parser.parse_args()


def candidate_path(directory: Path, year: int, month: int) -> Path:
	return directory / f"candidates-{year:04d}{month:02d}.csv"


class CandidateCache:
	def __init__(self, directory: Path, columns: list[str], string_columns: set[str], limit: int):
		self.directory = directory
		self.columns = columns
		self.string_columns = string_columns
		self.limit = max(1, limit)
		self.frames: OrderedDict[str, pd.DataFrame] = OrderedDict()
		self.files_read = 0
		self.rows_read = 0

	def get(self, year: int, month: int) -> pd.DataFrame:
		key = f"{year:04d}{month:02d}"
		if key in self.frames:
			frame = self.frames.pop(key)
			self.frames[key] = frame
			return frame
		path = candidate_path(self.directory, year, month)
		if not path.is_file():
			raise FileNotFoundError(path)
		read_columns = ["candidate_uid", *self.columns]
		frame = pd.read_csv(
			path, usecols=read_columns, keep_default_na=True, na_values=NA_VALUES,
			low_memory=False, dtype={"candidate_uid": "string"},
		)
		if frame["candidate_uid"].isna().any() or frame["candidate_uid"].duplicated().any():
			raise RuntimeError(f"{path}: candidate_uid is null or duplicated")
		for column in self.columns:
			if column in self.string_columns:
				frame[column] = frame[column].astype("string")
			else:
				frame[column] = pd.to_numeric(frame[column], errors="coerce").astype("float64")
		frame.set_index("candidate_uid", inplace=True, verify_integrity=True)
		self.files_read += 1
		self.rows_read += len(frame)
		self.frames[key] = frame
		while len(self.frames) > self.limit:
			self.frames.popitem(last=False)
		return frame


def add_derived(frame: pd.DataFrame) -> None:
	def row_mean(columns: list[str]) -> pd.Series:
		return frame[columns].apply(pd.to_numeric, errors="coerce").mean(axis=1)

	frame["rh_deep_mean_pct"] = row_mean(["rh850_mean_pct", "rh700_mean_pct", "rh500_mean_pct"])
	frame["q_deep_mean_gkg"] = row_mean(["q850_mean_gkg", "q700_mean_gkg", "q500_mean_gkg"])
	frame["mean_vort_deep"] = row_mean(["mean_vort_850", "mean_vort_700", "mean_vort_500"])
	frame["t850_minus_t500_k"] = pd.to_numeric(frame["t850_mean_k"], errors="coerce") - pd.to_numeric(frame["t500_mean_k"], errors="coerce")
	frame["t700_minus_t500_k"] = pd.to_numeric(frame["t700_mean_k"], errors="coerce") - pd.to_numeric(frame["t500_mean_k"], errors="coerce")
	frame["t_inner_minus_annulus_deep_k"] = row_mean([
		"t850_inner_minus_annulus_k", "t700_inner_minus_annulus_k", "t500_inner_minus_annulus_k",
	])
	denominator = pd.to_numeric(frame["mean_vort_850"], errors="coerce").replace(0.0, np.nan)
	frame["vort500_to_850_ratio"] = pd.to_numeric(frame["mean_vort_500"], errors="coerce") / denominator
	frame["steering_speed_ms"] = np.hypot(
		pd.to_numeric(frame["steering_u_ms"], errors="coerce"),
		pd.to_numeric(frame["steering_v_ms"], errors="coerce"),
	)
	frame["track_speed_ms"] = np.hypot(
		pd.to_numeric(frame["track_u_ms"], errors="coerce"),
		pd.to_numeric(frame["track_v_ms"], errors="coerce"),
	)


def main() -> None:
	args = parse_args()
	tracks = args.tracks.resolve()
	candidate_dir = args.candidate_dir.resolve()
	collection_path = args.candidate_collection.resolve()
	out = args.out.resolve()
	summary_out = (args.summary_out or out.with_name(out.stem + "-summary.json")).resolve()
	if out.exists() and not args.force:
		raise FileExistsError(out)
	if not tracks.is_file() or not candidate_dir.is_dir() or not collection_path.is_file():
		raise FileNotFoundError("tracks, candidate directory, and collection manifest must exist")
	collection = json.loads(collection_path.read_text())
	if collection.get("month_count") != 1032 or not collection.get("provenance_complete"):
		raise RuntimeError("candidate collection is not the complete provenance-checked production archive")
	first_candidate = candidate_path(candidate_dir, 1940, 1)
	track_columns = header(tracks)
	candidate_columns = header(first_candidate)
	added_columns = [column for column in candidate_columns if column not in track_columns]
	string_added = CANDIDATE_STRING_COLUMNS.intersection(added_columns)
	cache = CandidateCache(candidate_dir, added_columns, string_added, args.candidate_cache_months)

	out.parent.mkdir(parents=True, exist_ok=True)
	temporary = out.with_name(out.name + ".partial")
	if temporary.exists():
		temporary.unlink()
	writer: pq.ParquetWriter | None = None
	rows = observed_rows = posterior_rows = matched_observed = matched_posterior = 0
	nonnull = {column: 0 for column in [
		"precip_1hr", "precip_24hr", "mean_vort_850", "mean_vort_700", "mean_vort_500",
		"t850_mean_k", "t700_mean_k", "t500_mean_k", "orography_m", "land_fraction",
	]}
	started = utc_now()
	try:
		for chunk_number, frame in enumerate(pd.read_csv(tracks, chunksize=args.chunk_rows, low_memory=False), start=1):
			frame["candidate_uid"] = frame["candidate_uid"].astype("string")
			for column in added_columns:
				if column in string_added:
					frame[column] = pd.Series(pd.NA, index=frame.index, dtype="string")
				else:
					frame[column] = np.nan
			available = np.zeros(len(frame), dtype=bool)
			years = pd.to_numeric(frame["year"], errors="raise").astype(int).to_numpy()
			months = pd.to_numeric(frame["month"], errors="raise").astype(int).to_numpy()
			for year, month in sorted(set(zip(years.tolist(), months.tolist()))):
				positions = np.flatnonzero((years == year) & (months == month))
				lookup = cache.get(year, month)
				uids = frame.iloc[positions]["candidate_uid"].astype("string")
				matched = lookup.reindex(uids.astype(str).to_numpy())
				found = matched.index.isin(lookup.index)
				available[positions] = found
				for column in added_columns:
					values = matched[column].to_numpy()
					frame.iloc[positions, frame.columns.get_loc(column)] = values
			frame["candidate_diagnostics_available"] = available
			frame["candidate_diagnostics_source"] = pd.Series(
				np.where(available, "detector candidate_uid join", "not available: posterior row"),
				index=frame.index, dtype="string",
			)
			add_derived(frame)
			observed = frame["position_source"].astype(str).str.lower().eq("observed").to_numpy()
			bad_observed = observed & ~available
			if bad_observed.any():
				examples = frame.loc[bad_observed, ["track_id", "time", "candidate_uid"]].head(8)
				raise RuntimeError(f"{int(bad_observed.sum())} observed rows did not match detector archive:\n{examples}")
			rows += len(frame)
			observed_rows += int(observed.sum())
			posterior_rows += int((~observed).sum())
			matched_observed += int((observed & available).sum())
			matched_posterior += int((~observed & available).sum())
			for column in nonnull:
				nonnull[column] += int(pd.to_numeric(frame[column], errors="coerce").notna().sum())
			table = pa.Table.from_pandas(frame, preserve_index=False)
			if writer is None:
				writer = pq.ParquetWriter(temporary, table.schema, compression="zstd", compression_level=7)
			else:
				table = table.cast(writer.schema, safe=False)
			writer.write_table(table, row_group_size=len(frame))
			if chunk_number == 1 or chunk_number % 5 == 0:
				print(
					f"chunk={chunk_number} rows={rows:,} observed={observed_rows:,} "
					f"candidate_files_read={cache.files_read}", flush=True,
				)
	finally:
		if writer is not None:
			writer.close()
	if matched_posterior:
		raise RuntimeError(f"unexpected detector matches on {matched_posterior} posterior rows")
	temporary.replace(out)
	metadata = pq.read_metadata(out)
	if metadata.num_rows != rows:
		raise RuntimeError(f"Parquet row count {metadata.num_rows} != input rows {rows}")
	summary: dict[str, Any] = {
		"schema": "lps-v5.3.1-enriched-catalogue-v1",
		"status": "complete",
		"started_at_utc": started,
		"completed_at_utc": utc_now(),
		"scientific_policy": {
			"association_changes": False,
			"position_changes": False,
			"track_identity_changes": False,
			"observed_diagnostics": "exact one-to-one join to detector output by candidate_uid",
			"posterior_diagnostics": "null; no physical structure is invented between observations",
		},
		"input": {
			"catalogue": str(tracks),
			"catalogue_sha256": sha256(tracks),
			"catalogue_columns": len(track_columns),
			"candidate_collection": str(collection_path),
			"candidate_collection_sha256": sha256(collection_path),
			"candidate_rows": int(collection["candidate_rows"]),
			"candidate_files": int(collection["month_count"]),
		},
		"output": {
			"catalogue": str(out),
			"catalogue_sha256": sha256(out),
			"bytes": out.stat().st_size,
			"rows": rows,
			"columns": metadata.num_columns,
			"row_groups": metadata.num_row_groups,
			"added_detector_columns": added_columns,
			"added_derived_columns": DERIVED_COLUMNS,
		},
		"qa": {
			"observed_rows": observed_rows,
			"posterior_rows": posterior_rows,
			"matched_observed_rows": matched_observed,
			"matched_posterior_rows": matched_posterior,
			"every_observed_row_matched_exactly_once": matched_observed == observed_rows,
			"no_posterior_row_received_detector_diagnostics": matched_posterior == 0,
			"selected_nonnull_counts": nonnull,
			"candidate_files_read": cache.files_read,
			"candidate_rows_read": cache.rows_read,
		},
	}
	summary_out.parent.mkdir(parents=True, exist_ok=True)
	summary_out.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
	print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
	main()
