#!/usr/bin/env python3
"""Partition the candidate-enriched v5.4 core catalogue into non-empty months."""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

import pandas as pd


def sha256(path: Path) -> str:
	digest = hashlib.sha256()
	with path.open("rb") as stream:
		for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
			digest.update(chunk)
	return digest.hexdigest()


def main() -> None:
	parser = argparse.ArgumentParser()
	parser.add_argument("--core", type=Path, required=True)
	parser.add_argument("--out-dir", type=Path, required=True)
	parser.add_argument("--manifest", type=Path, required=True)
	args = parser.parse_args()
	if args.manifest.exists():
		raise FileExistsError(args.manifest)
	args.out_dir.mkdir(parents=True, exist_ok=True)
	frame = pd.read_parquet(args.core)
	time = pd.to_datetime(frame["time"], utc=True)
	frame["_yyyymm"] = time.dt.strftime("%Y%m")
	records = []
	for task_id, (yyyymm, group) in enumerate(frame.groupby("_yyyymm", sort=True)):
		path = args.out_dir / f"core-{yyyymm}.parquet"
		group.drop(columns="_yyyymm").to_parquet(path, index=False, compression="zstd")
		records.append({"task_id": task_id, "yyyymm": yyyymm, "rows": len(group), "path": str(path.resolve()), "sha256": sha256(path)})
	pd.DataFrame(records).to_csv(args.manifest, index=False)
	print(f"wrote {args.manifest} tasks={len(records)} rows={len(frame)}")


if __name__ == "__main__":
	main()
