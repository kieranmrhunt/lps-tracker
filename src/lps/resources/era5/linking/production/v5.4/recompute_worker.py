#!/usr/bin/env python3
"""Run one manifest-selected monthly all-point ERA5 recomputation."""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[2]


def sha256(path: Path) -> str:
	digest = hashlib.sha256()
	with path.open("rb") as stream:
		for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
			digest.update(chunk)
	return digest.hexdigest()


def main() -> None:
	parser = argparse.ArgumentParser()
	parser.add_argument("--manifest", type=Path, required=True)
	parser.add_argument("--task-id", type=int, required=True)
	parser.add_argument("--out-dir", type=Path, required=True)
	parser.add_argument("--params", type=Path, default=ROOT / "params/lps_v5.4_domain_only.json")
	args = parser.parse_args()
	manifest = pd.read_csv(args.manifest, dtype={"yyyymm": str})
	if args.task_id >= len(manifest):
		print(f"task {args.task_id}: no non-empty core month")
		return
	row = manifest.iloc[args.task_id]
	source = Path(row["path"])
	if sha256(source) != row["sha256"]:
		raise RuntimeError(f"monthly input changed: {source}")
	yyyymm = str(row["yyyymm"])
	args.out_dir.mkdir(parents=True, exist_ok=True)
	out = args.out_dir / f"diagnostics-{yyyymm}.parquet"
	status = args.out_dir / f"diagnostics-{yyyymm}.status.json"
	if out.is_file() and status.is_file():
		existing = json.loads(status.read_text())
		if (
			existing.get("status") == "complete"
			and existing.get("input_sha256") == row["sha256"]
			and existing.get("output_sha256") == sha256(out)
		):
			print(f"task {args.task_id}: {yyyymm} already complete")
			return
	command = [
		sys.executable, str(ROOT / "lps52_recompute_smoothed.py"), str(source),
		"--out", str(out), "--params", str(args.params),
		"--static-file", str(ROOT / "inputs/era5_static_SA/era5_invariants_0p25_SA.nc"),
		"--suffix", "_v54rean", "--replace-main", "--aux-nonstrict", "--quiet",
	]
	status.write_text(json.dumps({
		"status": "running", "input": str(source.resolve()), "input_sha256": row["sha256"],
		"command": command, "started_at_utc": datetime.now(timezone.utc).isoformat(),
	}, indent=2) + "\n")
	try:
		subprocess.run(command, cwd=ROOT, check=True)
	except Exception as exc:
		status.write_text(json.dumps({"status": "failed", "error": repr(exc), "command": command}, indent=2) + "\n")
		raise
	result = pd.read_parquet(out, columns=["track_id", "physics_complete", "physics_source"])
	record = {
		"status": "complete", "yyyymm": yyyymm, "rows": len(result),
		"physics_complete_rows": int(result["physics_complete"].fillna(False).sum()),
		"input": str(source.resolve()), "input_sha256": row["sha256"],
		"output": str(out.resolve()), "output_sha256": sha256(out), "command": command,
		"completed_at_utc": datetime.now(timezone.utc).isoformat(),
	}
	status.write_text(json.dumps(record, indent=2, sort_keys=True) + "\n")
	print(json.dumps(record, indent=2, sort_keys=True))


if __name__ == "__main__":
	main()
