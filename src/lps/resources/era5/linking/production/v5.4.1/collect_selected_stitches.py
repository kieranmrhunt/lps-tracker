#!/usr/bin/env python3
"""Collect one stable-UID stitch ledger from overlapping annual link audits."""

from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd


COLUMNS = [
	"audit_stage", "link_type", "source_group_id", "target_group_id",
	"source_tracklet_id", "target_tracklet_id",
	"source_candidate_uid", "target_candidate_uid", "source_time", "target_time",
	"source_frame", "target_frame", "source_lon", "source_lat", "target_lon", "target_lat",
	"gap_hours", "cost", "benefit", "forward_residual_km", "backward_residual_km",
	"heading_difference_deg", "feature_cost", "bridge_support_fraction",
	"bridge_support_median_distance_km", "ambiguity_margin", "selected", "reason",
]


def sha256(path: Path) -> str:
	digest = hashlib.sha256()
	with path.open("rb") as stream:
		for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
			digest.update(chunk)
	return digest.hexdigest()


def main() -> None:
	parser = argparse.ArgumentParser()
	parser.add_argument("--run-dir", type=Path, required=True)
	parser.add_argument("--out", type=Path, required=True)
	parser.add_argument("--summary", type=Path, required=True)
	args = parser.parse_args()
	for path in (args.out, args.summary):
		if path.exists():
			raise FileExistsError(path)
		path.parent.mkdir(parents=True, exist_ok=True)
	manifest_path = args.run_dir / "task_manifest.csv"
	manifest = pd.read_csv(manifest_path, dtype=str, keep_default_na=False)
	parts: list[pd.DataFrame] = []
	input_rows = selected_rows = halo_rows_discarded = 0
	block_records = []
	for item in manifest.itertuples(index=False):
		core_year = int(item.core_year)
		task_dir = Path(item.task_dir)
		status_path = task_dir / "status.json"
		links_path = task_dir / "links.csv"
		if not status_path.is_file() or not links_path.is_file():
			raise FileNotFoundError(f"incomplete block {core_year}")
		status = json.loads(status_path.read_text())
		if status.get("status") != "complete" or status.get("links_sha256") != sha256(links_path):
			raise RuntimeError(f"invalid link status/hash for block {core_year}")
		block_input = block_selected = block_core = 0
		for chunk in pd.read_csv(links_path, usecols=COLUMNS, low_memory=False, chunksize=250_000):
			block_input += len(chunk)
			selected = chunk["selected"]
			if selected.dtype != bool:
				selected = selected.astype(str).str.lower().eq("true")
			keep = chunk["link_type"].eq("global_tracklet_stitch") & selected
			work = chunk.loc[keep].copy()
			block_selected += len(work)
			if not len(work):
				continue
			source_time = pd.to_datetime(work["source_time"], utc=True, errors="coerce")
			if source_time.isna().any():
				raise RuntimeError(f"selected stitch lacks stable source time in block {core_year}")
			work = work.loc[source_time.dt.year.eq(core_year)].copy()
			block_core += len(work)
			work["link_block_year"] = core_year
			parts.append(work)
		input_rows += block_input
		selected_rows += block_selected
		halo_rows_discarded += block_selected - block_core
		block_records.append({
			"core_year": core_year,
			"link_rows": block_input,
			"selected_stitches": block_selected,
			"source_year_core_stitches": block_core,
			"path": str(links_path.resolve()),
			"sha256": sha256(links_path),
		})
	ledger = pd.concat(parts, ignore_index=True, sort=False)
	required = [
		"source_candidate_uid", "target_candidate_uid", "source_time", "target_time",
		"source_frame", "target_frame", "bridge_support_fraction",
		"bridge_support_median_distance_km",
	]
	nulls = {column: int(ledger[column].isna().sum()) for column in required}
	if any(nulls.values()):
		raise RuntimeError(f"stable stitch ledger has missing required values: {nulls}")
	numeric = ["gap_hours", "bridge_support_fraction", "source_frame", "target_frame"]
	if not all(np.isfinite(pd.to_numeric(ledger[column], errors="coerce")).all() for column in numeric):
		raise RuntimeError("stable stitch ledger contains non-finite decision values")
	duplicate = ledger.duplicated(["source_candidate_uid", "target_candidate_uid"], keep=False)
	if duplicate.any():
		examples = ledger.loc[duplicate, ["source_candidate_uid", "target_candidate_uid"]].head().to_dict("records")
		raise RuntimeError(f"duplicate stable stitch edges after source-year ownership: {examples}")
	ledger.sort_values(["source_frame", "target_frame", "source_candidate_uid"], inplace=True)
	ledger.to_csv(args.out, index=False)
	summary = {
		"schema": "lps-v5.4.1-stable-selected-stitch-ledger-v1",
		"status": "complete",
		"completed_at_utc": datetime.now(timezone.utc).isoformat(),
		"ownership_rule": "retain an annual-block stitch iff source_time year equals core_year",
		"input_link_rows": input_rows,
		"selected_stitches_before_halo_ownership": selected_rows,
		"halo_selected_stitches_discarded": halo_rows_discarded,
		"ledger_stitches": len(ledger),
		"required_value_nulls": nulls,
		"manifest": {"path": str(manifest_path.resolve()), "sha256": sha256(manifest_path)},
		"blocks": block_records,
		"output": {"path": str(args.out.resolve()), "sha256": sha256(args.out)},
	}
	args.summary.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
	print(json.dumps({key: value for key, value in summary.items() if key != "blocks"}, indent=2))


if __name__ == "__main__":
	main()

