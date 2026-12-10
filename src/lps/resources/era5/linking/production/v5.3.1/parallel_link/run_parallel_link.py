#!/usr/bin/env python3
"""Run and reconcile overlapping annual production links for LPS v5.3.1."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment


SCHEMA = "lps-v5.3.1-parallel-production-link-v1"
SCRIPT = Path(__file__).resolve()
ROOT = SCRIPT.parents[3]
DEFAULT_PROTOCOL = SCRIPT.with_name("protocol.json")
DEFAULT_RUN = SCRIPT.with_name("run")


def sha256(path: Path) -> str:
	digest = hashlib.sha256()
	with path.open("rb") as stream:
		for chunk in iter(lambda: stream.read(1024 * 1024), b""):
			digest.update(chunk)
	return digest.hexdigest()


def utc_now() -> str:
	return datetime.now(timezone.utc).isoformat()


def atomic_json(path: Path, value: Any) -> None:
	path.parent.mkdir(parents=True, exist_ok=True)
	temporary = path.with_name(path.name + f".tmp-{os.getpid()}")
	temporary.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n")
	temporary.replace(path)


def resolve(root: Path, value: str | Path) -> Path:
	path = Path(value)
	return path.resolve() if path.is_absolute() else (root / path).resolve()


def verify(root: Path, record: dict[str, Any], label: str) -> Path:
	path = resolve(root, record["path"])
	if not path.is_file():
		raise FileNotFoundError(f"{label}: {path}")
	actual = sha256(path)
	if actual != record["sha256"]:
		raise RuntimeError(f"{label} changed: {actual} != {record['sha256']}")
	return path


def load_protocol(root: Path, path: Path) -> dict[str, Any]:
	protocol = json.loads(path.read_text())
	if protocol.get("schema") != SCHEMA or protocol.get("status") != "frozen_before_block_execution":
		raise RuntimeError("parallel production protocol is not frozen")
	for label, record in protocol["inputs"].items():
		verify(root, record, label)
	for label, record in protocol["development_evidence"].items():
		if isinstance(record, dict) and "path" in record:
			verify(root, record, f"development evidence {label}")
	return protocol


def months(start: str, end: str) -> list[str]:
	return [value.strftime("%Y%m") for value in pd.period_range(start, end, freq="M")]


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
	path.parent.mkdir(parents=True, exist_ok=True)
	with path.open("w", newline="") as stream:
		writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
		writer.writeheader()
		writer.writerows(rows)


def prepare(args: argparse.Namespace) -> None:
	root = Path(args.root).resolve()
	protocol_path = resolve(root, args.protocol)
	protocol = load_protocol(root, protocol_path)
	run = resolve(root, args.run_dir)
	manifest_path = run / "task_manifest.csv"
	if manifest_path.exists() and not args.force:
		raise FileExistsError(f"parallel run already prepared: {run}")
	collection_path = verify(root, protocol["inputs"]["candidate_collection"], "candidate collection")
	collection = json.loads(collection_path.read_text())
	if not collection.get("provenance_complete") or collection.get("month_count") != 1032:
		raise RuntimeError("candidate collection is not the complete production collection")
	records = {record["month"]: record for record in collection["files"]}
	first_year = int(protocol["period"]["first_year"])
	last_year = int(protocol["period"]["last_year"])
	rows: list[dict[str, Any]] = []
	for task_id, year in enumerate(range(first_year, last_year + 1)):
		first = f"{year:04d}01" if year == first_year else f"{year - 1:04d}12"
		last = f"{year:04d}12" if year == last_year else f"{year + 1:04d}01"
		selected_months = months(first, last)
		missing = sorted(set(selected_months) - set(records))
		if missing:
			raise RuntimeError(f"year {year} lacks candidate months: {missing}")
		task_dir = run / "tasks" / str(year)
		candidate_list = task_dir / "candidate_list.txt"
		candidate_list.parent.mkdir(parents=True, exist_ok=True)
		candidate_list.write_text("\n".join(records[month]["path"] for month in selected_months) + "\n")
		rows.append({
			"task_id": task_id,
			"core_year": year,
			"first_month": first,
			"last_month": last,
			"month_count": len(selected_months),
			"candidate_list": str(candidate_list.resolve()),
			"candidate_list_sha256": sha256(candidate_list),
			"task_dir": str(task_dir.resolve()),
			"tracks": str((task_dir / "tracks.csv").resolve()),
		})
	write_csv(manifest_path, rows)
	atomic_json(run / "input_snapshot.json", {
		"schema": SCHEMA,
		"protocol": str(protocol_path),
		"protocol_sha256": sha256(protocol_path),
		"candidate_collection": str(collection_path),
		"candidate_collection_sha256": sha256(collection_path),
		"candidate_months": collection["months"],
		"candidate_rows": collection["candidate_rows"],
		"candidate_bytes": collection["candidate_bytes"],
		"parameters_sha256": protocol["inputs"]["parameters"]["sha256"],
		"linker_sha256": protocol["inputs"]["linker"]["sha256"],
	})
	atomic_json(run / "state.json", {
		"schema": SCHEMA,
		"status": "prepared",
		"prepared_at_utc": utc_now(),
		"protocol_sha256": sha256(protocol_path),
		"script_sha256": sha256(SCRIPT),
		"task_manifest_sha256": sha256(manifest_path),
		"task_count": len(rows),
	})
	(run / "logs").mkdir(parents=True, exist_ok=True)
	print(json.dumps({"status": "prepared", "tasks": len(rows), "run_dir": str(run)}, indent=2))


def selected_task(path: Path, task_id: int) -> dict[str, Any]:
	frame = pd.read_csv(path, dtype=str, keep_default_na=False)
	selected = frame[pd.to_numeric(frame["task_id"]) == task_id]
	if len(selected) != 1:
		raise RuntimeError(f"task {task_id} absent or duplicated")
	return selected.iloc[0].to_dict()


def worker(args: argparse.Namespace) -> None:
	root = Path(args.root).resolve()
	protocol = load_protocol(root, resolve(root, args.protocol))
	run = resolve(root, args.run_dir)
	row = selected_task(run / "task_manifest.csv", args.task_id)
	task_dir = Path(row["task_dir"])
	status_path = task_dir / "status.json"
	tracks = Path(row["tracks"])
	if status_path.exists() and tracks.exists() and json.loads(status_path.read_text()).get("status") == "complete" and not args.force:
		print(f"task {args.task_id} already complete")
		return
	candidate_list = Path(row["candidate_list"])
	if sha256(candidate_list) != row["candidate_list_sha256"]:
		raise RuntimeError("candidate list changed after preparation")
	params = verify(root, protocol["inputs"]["parameters"], "parameters")
	linker = verify(root, protocol["inputs"]["linker"], "linker")
	command = [
		sys.executable, str(linker),
		"--candidate-list", str(candidate_list),
		"--params", str(params),
		"--out", str(tracks),
		"--rejected-out", str(task_dir / "rejected.csv"),
		"--links-out", str(task_dir / "links.csv"),
		"--summary-out", str(task_dir / "summary.json"),
		"--tuning-light", "--verbose",
	]
	started = time.time()
	atomic_json(status_path, {"status": "running", "started_at_utc": utc_now(), "command": command})
	try:
		subprocess.run(command, cwd=root, check=True)
	except Exception as exc:
		atomic_json(status_path, {
			"status": "failed", "updated_at_utc": utc_now(),
			"elapsed_seconds": time.time() - started, "error": repr(exc), "command": command,
		})
		raise
	atomic_json(status_path, {
		"status": "complete", "completed_at_utc": utc_now(),
		"elapsed_seconds": time.time() - started, "command": command,
		"tracks_sha256": sha256(tracks),
		"rejected_sha256": sha256(task_dir / "rejected.csv"),
		"links_sha256": sha256(task_dir / "links.csv"),
		"summary_sha256": sha256(task_dir / "summary.json"),
	})


class DisjointSet:
	def __init__(self) -> None:
		self.parent: dict[str, str] = {}

	def find(self, value: str) -> str:
		self.parent.setdefault(value, value)
		if self.parent[value] != value:
			self.parent[value] = self.find(self.parent[value])
		return self.parent[value]

	def union(self, left: str, right: str) -> None:
		a, b = self.find(left), self.find(right)
		if a != b:
			self.parent[max(a, b)] = min(a, b)


def observed_identities(path: Path, year: int) -> pd.DataFrame:
	frame = pd.read_csv(path, usecols=["candidate_uid", "track_id", "position_source"])
	frame = frame[frame["position_source"].astype(str) == "observed"].copy()
	frame["candidate_uid"] = frame["candidate_uid"].astype(str)
	frame["node"] = str(year) + ":" + frame["track_id"].astype(str)
	if frame["candidate_uid"].duplicated().any():
		raise RuntimeError(f"duplicate observed candidate UID in {path}")
	return frame[["candidate_uid", "node"]]


def load_tasks(run: Path) -> list[dict[str, Any]]:
	rows = pd.read_csv(run / "task_manifest.csv", dtype=str, keep_default_na=False).to_dict("records")
	for row in rows:
		status_path = Path(row["task_dir"]) / "status.json"
		if not status_path.exists() or json.loads(status_path.read_text()).get("status") != "complete":
			raise RuntimeError(f"block is incomplete: {row['core_year']}")
	return rows


def merge(args: argparse.Namespace) -> None:
	root = Path(args.root).resolve()
	protocol_path = resolve(root, args.protocol)
	protocol = load_protocol(root, protocol_path)
	run = resolve(root, args.run_dir)
	tasks = load_tasks(run)
	dsu = DisjointSet()
	audit: list[dict[str, Any]] = []
	previous_year: int | None = None
	previous: pd.DataFrame | None = None
	for row in tasks:
		year = int(row["core_year"])
		current = observed_identities(Path(row["tracks"]), year)
		for node in current["node"].unique():
			dsu.find(str(node))
		if previous is not None and previous_year is not None:
			shared = previous.merge(current, on="candidate_uid", suffixes=("_left", "_right"), how="inner")
			counts = shared.groupby(["node_left", "node_right"]).size().rename("n").reset_index()
			left_nodes = sorted(counts["node_left"].unique())
			right_nodes = sorted(counts["node_right"].unique())
			matrix = np.zeros((len(left_nodes), len(right_nodes)), dtype=np.int64)
			left_index = {value: index for index, value in enumerate(left_nodes)}
			right_index = {value: index for index, value in enumerate(right_nodes)}
			for item in counts.itertuples(index=False):
				matrix[left_index[item.node_left], right_index[item.node_right]] = int(item.n)
			row_indices, column_indices = linear_sum_assignment(-matrix)
			selected = 0
			selected_uids = 0
			for row_index, column_index in zip(row_indices, column_indices):
				weight = int(matrix[row_index, column_index])
				if weight <= 0:
					continue
				dsu.union(left_nodes[row_index], right_nodes[column_index])
				selected += 1
				selected_uids += weight
			audit.append({
				"left_year": previous_year, "right_year": year,
				"shared_candidate_uids": int(len(shared)),
				"candidate_track_pairs": int(len(counts)),
				"selected_one_to_one_pairs": selected,
				"selected_pair_shared_uids": selected_uids,
			})
		previous_year, previous = year, current
	earliest: dict[str, pd.Timestamp] = {}
	for row in tasks:
		year = int(row["core_year"])
		frame = pd.read_csv(row["tracks"], usecols=["track_id", "time"])
		timestamps = pd.to_datetime(frame["time"], utc=True)
		frame = frame[timestamps.dt.year == year].copy()
		frame["time"] = timestamps[timestamps.dt.year == year]
		frame["root"] = (str(year) + ":" + frame["track_id"].astype(str)).map(dsu.find)
		for key, value in frame.groupby("root")["time"].min().items():
			if key not in earliest or value < earliest[key]:
				earliest[key] = value
	ordered_roots = sorted(earliest, key=lambda key: (earliest[key], key))
	global_ids = {key: index for index, key in enumerate(ordered_roots)}
	output = resolve(root, protocol["outputs"]["catalogue"])
	if output.exists() and not args.force:
		raise FileExistsError(f"merged output already exists: {output}")
	output.parent.mkdir(parents=True, exist_ok=True)
	observed_uids: set[str] = set()
	rows_written = observed_rows = posterior_rows = 0
	minimum_time: pd.Timestamp | None = None
	maximum_time: pd.Timestamp | None = None
	columns: list[str] | None = None
	for position, row in enumerate(tasks):
		year = int(row["core_year"])
		frame = pd.read_csv(row["tracks"])
		timestamps = pd.to_datetime(frame["time"], utc=True)
		frame = frame[timestamps.dt.year == year].copy()
		timestamps = timestamps[timestamps.dt.year == year]
		local_ids = frame["track_id"].copy()
		roots = (str(year) + ":" + local_ids.astype(str)).map(dsu.find)
		frame["parallel_block_year"] = year
		frame["parallel_local_track_id"] = local_ids
		frame["track_id"] = roots.map(global_ids).astype(np.int64)
		if columns is None:
			columns = list(frame.columns)
		else:
			frame = frame.reindex(columns=columns)
		observed = frame["position_source"].astype(str) == "observed"
		uids = frame.loc[observed, "candidate_uid"].astype(str)
		duplicates = observed_uids.intersection(uids)
		if duplicates:
			raise RuntimeError(f"duplicate observed candidate UIDs across cores: {list(duplicates)[:5]}")
		observed_uids.update(uids)
		rows_written += len(frame)
		observed_rows += int(observed.sum())
		posterior_rows += int((~observed).sum())
		if len(timestamps):
			minimum_time = timestamps.min() if minimum_time is None else min(minimum_time, timestamps.min())
			maximum_time = timestamps.max() if maximum_time is None else max(maximum_time, timestamps.max())
		frame.to_csv(output, mode="w" if position == 0 else "a", header=position == 0, index=False)
	block_records = []
	for row in tasks:
		status_path = Path(row["task_dir"]) / "status.json"
		block_records.append({
			"core_year": int(row["core_year"]),
			"first_month": row["first_month"], "last_month": row["last_month"],
			"tracks": row["tracks"], "tracks_sha256": sha256(Path(row["tracks"])),
			"status": str(status_path), "status_sha256": sha256(status_path),
		})
	summary = {
		"schema": SCHEMA,
		"status": "complete",
		"completed_at_utc": utc_now(),
		"blocks": len(tasks),
		"accepted_output_rows": rows_written,
		"accepted_observed_rows": observed_rows,
		"posterior_rows": posterior_rows,
		"accepted_tracks": len(global_ids),
		"first_time": minimum_time.isoformat() if minimum_time is not None else None,
		"last_time": maximum_time.isoformat() if maximum_time is not None else None,
		"catalogue": str(output),
		"catalogue_sha256": sha256(output),
		"reconciliation": audit,
	}
	summary_path = resolve(root, protocol["outputs"]["summary"])
	atomic_json(summary_path, summary)
	run_manifest = {
		"schema": SCHEMA,
		"status": "complete",
		"protocol": str(protocol_path), "protocol_sha256": sha256(protocol_path),
		"script": str(SCRIPT), "script_sha256": sha256(SCRIPT),
		"task_manifest": str((run / "task_manifest.csv").resolve()),
		"task_manifest_sha256": sha256(run / "task_manifest.csv"),
		"candidate_collection_sha256": protocol["inputs"]["candidate_collection"]["sha256"],
		"parameters_sha256": protocol["inputs"]["parameters"]["sha256"],
		"linker_sha256": protocol["inputs"]["linker"]["sha256"],
		"blocks": block_records,
		"summary": summary,
	}
	run_manifest_path = resolve(root, protocol["outputs"]["run_manifest"])
	atomic_json(run_manifest_path, run_manifest)
	atomic_json(run / "merge_status.json", {
		"status": "complete", "completed_at_utc": utc_now(),
		"catalogue_sha256": summary["catalogue_sha256"],
		"summary_sha256": sha256(summary_path),
		"run_manifest_sha256": sha256(run_manifest_path),
	})
	print(json.dumps(summary, indent=2, sort_keys=True))


def build_parser() -> argparse.ArgumentParser:
	parser = argparse.ArgumentParser(allow_abbrev=False)
	parser.add_argument("--root", default=str(ROOT))
	parser.add_argument("--protocol", default=str(DEFAULT_PROTOCOL))
	parser.add_argument("--run-dir", default=str(DEFAULT_RUN))
	subparsers = parser.add_subparsers(dest="command", required=True)
	prepare_parser = subparsers.add_parser("prepare")
	prepare_parser.add_argument("--force", action="store_true")
	worker_parser = subparsers.add_parser("worker")
	worker_parser.add_argument("--task-id", type=int, required=True)
	worker_parser.add_argument("--force", action="store_true")
	merge_parser = subparsers.add_parser("merge")
	merge_parser.add_argument("--force", action="store_true")
	return parser


def main() -> None:
	args = build_parser().parse_args()
	if args.command == "prepare":
		prepare(args)
	elif args.command == "worker":
		worker(args)
	elif args.command == "merge":
		merge(args)


if __name__ == "__main__":
	main()
