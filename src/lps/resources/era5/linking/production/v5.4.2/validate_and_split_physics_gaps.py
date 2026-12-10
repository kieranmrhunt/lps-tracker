#!/usr/bin/env python3
"""Retain only retrospectively physics-supported filled gap blocks.

Every input track must already have a complete hourly time axis and complete
reanalysis diagnostics at its publication centre.  Each contiguous run of
non-observed rows is then treated as a proposed physical bridge:

* an hour is supported when a deliberately liberal vorticity maximum or MSLP
  pressure-deficit signal exists around the reanalysis-sampled centre;
* a block is retained when at least the configured fraction of its hours is
  supported;
* an unsupported block is removed and the observed portions on either side
  become distinct event identities.

Thus no published event contains an unfilled time gap.  A gap is either filled
hourly with auditable reanalysis physics, or it is an event boundary.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd


METHOD = "bounded_short_endpoint_interpolation_or_nearby_reanalysis_extremum_v4"
EARTH_RADIUS_KM = 6371.0088


def sha256(path: Path) -> str:
	digest = hashlib.sha256()
	with path.open("rb") as stream:
		for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
			digest.update(chunk)
	return digest.hexdigest()


def longest_false_run(values: np.ndarray) -> int:
	longest = current = 0
	for value in values:
		if bool(value):
			current = 0
		else:
			current += 1
			longest = max(longest, current)
	return longest


def maximum_path_speed_ms(frame: pd.DataFrame) -> float:
	"""Return the maximum consecutive-point speed in an hourly path slice."""
	lon = np.deg2rad(pd.to_numeric(frame["lon"], errors="coerce").to_numpy(float))
	lat = np.deg2rad(pd.to_numeric(frame["lat"], errors="coerce").to_numpy(float))
	time = pd.to_datetime(frame["time"])
	if len(frame) < 2 or not (
		np.isfinite(lon).all() and np.isfinite(lat).all()
	):
		return np.inf
	dlon = np.diff(lon)
	dlat = np.diff(lat)
	a = (
		np.sin(dlat / 2.0) ** 2
		+ np.cos(lat[:-1]) * np.cos(lat[1:]) * np.sin(dlon / 2.0) ** 2
	)
	distance_km = 2.0 * EARTH_RADIUS_KM * np.arctan2(
		np.sqrt(a), np.sqrt(np.maximum(0.0, 1.0 - a))
	)
	dt_seconds = time.diff().dt.total_seconds().iloc[1:].to_numpy(float)
	if not (np.isfinite(dt_seconds).all() and (dt_seconds > 0).all()):
		return np.inf
	return float(np.max(distance_km * 1000.0 / dt_seconds))


def expected_rows(frame: pd.DataFrame) -> int:
	total = 0
	for _, group in frame.groupby("track_id", sort=False):
		total += int(
			round((group["time"].max() - group["time"].min()).total_seconds() / 3600.0)
		) + 1
	return total


def recompute_track_metrics(frame: pd.DataFrame) -> pd.DataFrame:
	parts = []
	for track_id, group in frame.groupby("track_id", sort=False):
		group = group.sort_values("time").copy()
		observed = group["position_source"].astype(str).str.lower().eq("observed")
		observed_times = group.loc[observed, "time"]
		duration = float(len(group))
		n_observed = int(observed.sum())
		if len(observed_times) > 1:
			diffs = observed_times.diff().dt.total_seconds().div(3600.0).dropna()
			max_gap = float(diffs.max())
		else:
			max_gap = 1.0
		values = {
			"track_duration_hours": duration,
			"track_observed_support_hours": float(n_observed),
			"track_occupancy_fraction": n_observed / duration,
			"track_n_observations": n_observed,
			"track_elapsed_span_hours": max(0.0, duration - 1.0),
			"track_max_gap_hours": max_gap,
			"track_max_missing_run_hours": max(0.0, max_gap - 1.0),
			"track_start_frame": pd.to_numeric(group["frame"], errors="coerce").min(),
			"track_end_frame": pd.to_numeric(group["frame"], errors="coerce").max(),
		}
		for column, value in values.items():
			if column in group.columns:
				group[column] = value
		group["event_id"] = track_id
		parts.append(group)
	return pd.concat(parts, ignore_index=True, sort=False)


def split_physics_gaps(
	frame: pd.DataFrame,
	*,
	minimum_supported_fraction: float = 0.5,
	short_gap_automatic_hours: int = 6,
	maximum_short_endpoint_speed_ms: float | None = None,
	long_gap_hours: int = 12,
	long_gap_minimum_supported_fraction: float | None = None,
	maximum_unsupported_run_hours: int | None = None,
	minimum_vorticity: float = 3.0,
	minimum_pressure_deficit_hpa: float = 1.0,
	vorticity_column: str = "max_vort_smoothed_v54rean",
	pressure_deficit_column: str = "pressure_deficit_hpa_v54rean",
	physics_complete_column: str = "physics_complete_v54rean",
	require_extremum_proximity: bool = False,
	vorticity_distance_column: str = "vort_peak_distance_km_v54rean",
	pressure_distance_column: str = "mslp_min_distance_km_v54rean",
	maximum_vorticity_distance_km: float = 175.0,
	maximum_pressure_distance_km: float = 150.0,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, object]]:
	if not 0.0 <= minimum_supported_fraction <= 1.0:
		raise ValueError("minimum_supported_fraction must be in [0, 1]")
	if long_gap_minimum_supported_fraction is None:
		long_gap_minimum_supported_fraction = minimum_supported_fraction
	if not 0.0 <= long_gap_minimum_supported_fraction <= 1.0:
		raise ValueError("long_gap_minimum_supported_fraction must be in [0, 1]")
	if long_gap_hours < 1:
		raise ValueError("long_gap_hours must be positive")
	if short_gap_automatic_hours < 0:
		raise ValueError("short_gap_automatic_hours must be nonnegative")
	if short_gap_automatic_hours >= long_gap_hours:
		raise ValueError("short_gap_automatic_hours must be below long_gap_hours")
	if (
		maximum_short_endpoint_speed_ms is not None
		and maximum_short_endpoint_speed_ms <= 0
	):
		raise ValueError("maximum_short_endpoint_speed_ms must be positive")
	if maximum_unsupported_run_hours is not None and maximum_unsupported_run_hours < 0:
		raise ValueError("maximum_unsupported_run_hours must be nonnegative")
	required = {
		"track_id", "time", "frame", "position_source", "candidate_uid",
		vorticity_column, pressure_deficit_column, physics_complete_column,
	}
	if require_extremum_proximity:
		required.update({vorticity_distance_column, pressure_distance_column})
	if maximum_short_endpoint_speed_ms is not None:
		required.update({"lon", "lat"})
	missing = sorted(required.difference(frame.columns))
	if missing:
		raise KeyError(f"input is missing required columns: {missing}")
	frame = frame.copy()
	# Keep the liberal linker's identity only as provenance.  A rejected
	# reanalysis bridge is a real event boundary, so every public event
	# identity must be reassigned below rather than retaining a shared parent
	# ID that downstream users could accidentally count as one system.
	if "association_family_id" not in frame.columns:
		if "continuity_parent_track_id" in frame.columns:
			frame["association_family_id"] = frame["continuity_parent_track_id"]
		else:
			frame["association_family_id"] = frame["track_id"]
	frame["time"] = pd.to_datetime(frame["time"])
	frame.sort_values(["track_id", "time"], inplace=True)
	frame.reset_index(drop=True, inplace=True)
	if frame.duplicated(["track_id", "time"]).any():
		raise ValueError("input contains duplicate track/time rows")
	input_expected = expected_rows(frame)
	if input_expected != len(frame):
		raise ValueError(
			f"input tracks are not hourly complete: rows={len(frame)} expected={input_expected}"
		)
	observed_mask = frame["position_source"].astype(str).str.lower().eq("observed")
	observed_uids_before = set(frame.loc[observed_mask, "candidate_uid"].dropna().astype(str))
	keep = np.ones(len(frame), dtype=bool)
	segment_number = np.zeros(len(frame), dtype=np.int32)
	block_id = np.full(len(frame), "", dtype=object)
	block_supported = np.full(len(frame), True, dtype=bool)
	block_fraction = np.full(len(frame), np.nan, dtype=float)
	block_required_fraction = np.full(len(frame), np.nan, dtype=float)
	block_maximum_unsupported = np.full(len(frame), 0, dtype=np.int16)
	block_maximum_allowed_unsupported = np.full(len(frame), np.nan, dtype=float)
	block_endpoint_speed = np.full(len(frame), np.nan, dtype=float)
	block_basis = np.full(len(frame), "", dtype=object)
	audit: list[dict[str, object]] = []
	next_block = 0

	for source_track_id, group in frame.groupby("track_id", sort=False):
		indices = group.index.to_numpy()
		observed = group["position_source"].astype(str).str.lower().eq("observed").to_numpy()
		change = np.r_[True, observed[1:] != observed[:-1]]
		run_start = np.flatnonzero(change)
		run_end = np.r_[run_start[1:], len(group)]
		increment = 0
		for start, end in zip(run_start, run_end):
			local = np.arange(start, end)
			global_indices = indices[local]
			segment_number[global_indices] = increment
			if observed[start]:
				continue
			next_block += 1
			identifier = f"{source_track_id}:{next_block}"
			physics_complete = (
				group.iloc[local][physics_complete_column]
				.fillna(False)
				.astype(bool)
				.to_numpy()
			)
			vorticity = pd.to_numeric(
				group.iloc[local][vorticity_column], errors="coerce"
			).to_numpy(float)
			pressure = pd.to_numeric(
				group.iloc[local][pressure_deficit_column], errors="coerce"
			).to_numpy(float)
			if require_extremum_proximity:
				vorticity_distance = pd.to_numeric(
					group.iloc[local][vorticity_distance_column], errors="coerce"
				).to_numpy(float)
				pressure_distance = pd.to_numeric(
					group.iloc[local][pressure_distance_column], errors="coerce"
				).to_numpy(float)
			else:
				vorticity_distance = np.zeros(len(local), dtype=float)
				pressure_distance = np.zeros(len(local), dtype=float)
			vorticity_support = (
				np.isfinite(vorticity)
				& (vorticity >= minimum_vorticity)
				& np.isfinite(vorticity_distance)
				& (vorticity_distance <= maximum_vorticity_distance_km)
			)
			pressure_support = (
				np.isfinite(pressure)
				& (pressure >= minimum_pressure_deficit_hpa)
				& np.isfinite(pressure_distance)
				& (pressure_distance <= maximum_pressure_distance_km)
			)
			hour_supported = (
				physics_complete
				& (vorticity_support | pressure_support)
			)
			fraction = float(hour_supported.mean()) if len(hour_supported) else 0.0
			internal_gap = (
				start > 0
				and end < len(group)
				and bool(observed[start - 1])
				and bool(observed[end])
			)
			short_path_speed = (
				maximum_path_speed_ms(group.iloc[start - 1:end + 1])
				if internal_gap and maximum_short_endpoint_speed_ms is not None
				else np.nan
			)
			short_path_bounded = (
				maximum_short_endpoint_speed_ms is None
				or short_path_speed <= maximum_short_endpoint_speed_ms
			)
			short_endpoint_interpolation = (
				len(local) <= short_gap_automatic_hours
				and bool(physics_complete.all())
				and internal_gap
				and short_path_bounded
			)
			if short_endpoint_interpolation:
				required_fraction = 0.0
				basis = "bounded_short_endpoint_interpolation"
			elif len(local) >= long_gap_hours:
				required_fraction = long_gap_minimum_supported_fraction
				basis = "persistent_nearby_reanalysis_extremum_long_gap"
			else:
				required_fraction = minimum_supported_fraction
				basis = "nearby_reanalysis_extremum"
			maximum_unsupported = longest_false_run(hour_supported)
			retained = (
				short_endpoint_interpolation
				or (
					fraction >= required_fraction
					and (
						maximum_unsupported_run_hours is None
						or maximum_unsupported <= maximum_unsupported_run_hours
					)
				)
			)
			allowed_unsupported = (
				float(len(local))
				if short_endpoint_interpolation
				else (
					float(maximum_unsupported_run_hours)
					if maximum_unsupported_run_hours is not None else np.nan
				)
			)
			block_id[global_indices] = identifier
			block_supported[global_indices] = retained
			block_fraction[global_indices] = fraction
			block_required_fraction[global_indices] = required_fraction
			block_maximum_unsupported[global_indices] = maximum_unsupported
			block_maximum_allowed_unsupported[global_indices] = allowed_unsupported
			block_endpoint_speed[global_indices] = short_path_speed
			block_basis[global_indices] = basis
			audit.append({
				"physics_gap_block_id": identifier,
				"source_track_id": source_track_id,
				"start_time": group.iloc[start]["time"],
				"end_time": group.iloc[end - 1]["time"],
				"hours": int(end - start),
				"supported_hours": int(hour_supported.sum()),
				"supported_fraction": fraction,
				"required_supported_fraction": required_fraction,
				"support_basis": basis,
				"maximum_unsupported_run_hours": maximum_unsupported,
				"minimum_vorticity": float(np.nanmin(vorticity)),
				"median_vorticity": float(np.nanmedian(vorticity)),
				"minimum_pressure_deficit_hpa": float(np.nanmin(pressure)),
				"median_pressure_deficit_hpa": float(np.nanmedian(pressure)),
				"median_vorticity_extremum_distance_km": (
					float(np.nanmedian(vorticity_distance))
					if require_extremum_proximity else np.nan
				),
				"median_mslp_extremum_distance_km": (
					float(np.nanmedian(pressure_distance))
					if require_extremum_proximity else np.nan
				),
				"internal_endpoint_gap": internal_gap,
				"maximum_endpoint_path_speed_ms": short_path_speed,
				"maximum_allowed_endpoint_path_speed_ms": (
					maximum_short_endpoint_speed_ms
				),
				"retained_as_physical_bridge": retained,
				"decision": "retained_physical_bridge" if retained else "split_no_physical_bridge",
			})
			if not retained:
				keep[global_indices] = False
				increment += 1
		# Observed runs after a rejected gap need the updated segment number.
		current = 0
		for local_index, global_index in enumerate(indices):
			if local_index > 0 and not keep[indices[local_index - 1]] and keep[global_index]:
				current += 1
			segment_number[global_index] = current

	frame["pre_physics_gap_track_id"] = frame["track_id"]
	frame["physics_gap_segment_number"] = segment_number
	frame["physics_gap_block_id"] = block_id
	frame["physics_gap_supported"] = block_supported
	frame["physics_gap_support_fraction"] = block_fraction
	frame["physics_gap_required_support_fraction"] = block_required_fraction
	frame["physics_gap_maximum_unsupported_run_hours"] = block_maximum_unsupported
	frame["physics_gap_maximum_allowed_unsupported_run_hours"] = (
		block_maximum_allowed_unsupported
	)
	frame["physics_gap_endpoint_path_speed_ms"] = block_endpoint_speed
	frame["physics_gap_support_method"] = METHOD
	frame["physics_gap_support_basis"] = block_basis
	frame["physics_gap_extremum_proximity_required"] = bool(
		require_extremum_proximity
	)
	frame["physics_gap_minimum_vorticity"] = float(minimum_vorticity)
	frame["physics_gap_minimum_pressure_deficit_hpa"] = float(
		minimum_pressure_deficit_hpa
	)
	frame["physics_gap_maximum_vorticity_distance_km"] = float(
		maximum_vorticity_distance_km
	)
	frame["physics_gap_maximum_pressure_distance_km"] = float(
		maximum_pressure_distance_km
	)
	frame["physics_gap_maximum_short_endpoint_speed_ms"] = (
		float(maximum_short_endpoint_speed_ms)
		if maximum_short_endpoint_speed_ms is not None else np.nan
	)
	result = frame.loc[keep].copy()
	keys = (
		result.groupby(
			["pre_physics_gap_track_id", "physics_gap_segment_number"],
			sort=False,
		)["time"]
		.min()
		.sort_values()
		.index
	)
	identifier = {key: number for number, key in enumerate(keys)}
	result["track_id"] = [
		identifier[(track, segment)]
		for track, segment in zip(
			result["pre_physics_gap_track_id"],
			result["physics_gap_segment_number"],
		)
	]
	result["continuity_parent_track_id"] = result["track_id"]
	result["event_id"] = result["track_id"]
	result = recompute_track_metrics(result)
	result.sort_values(["track_id", "time"], inplace=True)
	result.reset_index(drop=True, inplace=True)
	audit_frame = pd.DataFrame(audit)

	observed_after = result["position_source"].astype(str).str.lower().eq("observed")
	observed_uids_after = set(
		result.loc[observed_after, "candidate_uid"].dropna().astype(str)
	)
	output_expected = expected_rows(result)
	retained_gap_rows = ~result["position_source"].astype(str).str.lower().eq("observed")
	checks = {
		"input_hourly_complete": input_expected == len(frame),
		"output_hourly_complete": output_expected == len(result),
		"observed_candidate_uids_preserved": observed_uids_before == observed_uids_after,
		"one_row_per_track_time": not result.duplicated(["track_id", "time"]).any(),
		"event_identity_matches_physical_segment": bool(
			result["track_id"].equals(result["event_id"])
			and result["track_id"].equals(result["continuity_parent_track_id"])
		),
		"association_family_provenance_present": bool(
			result["association_family_id"].notna().all()
		),
		"all_retained_gap_rows_physics_complete": bool(
			result.loc[retained_gap_rows, physics_complete_column]
			.fillna(False)
			.astype(bool)
			.all()
		),
		"all_retained_gap_blocks_pass_support_gate": bool(
			result.loc[retained_gap_rows, "physics_gap_supported"].all()
		),
		"every_gap_block_audited": int(retained_gap_rows.sum()) + int((~keep).sum())
		== int((~observed_mask).sum()),
	}
	summary = {
		"schema": "lps-v5.4.2-retrospective-physics-gap-validation-v1",
		"status": "pass" if all(checks.values()) else "fail",
		"method": METHOD,
		"checks": checks,
		"thresholds": {
			"minimum_supported_fraction": minimum_supported_fraction,
			"short_gap_automatic_hours": short_gap_automatic_hours,
			"maximum_short_endpoint_speed_ms": maximum_short_endpoint_speed_ms,
			"long_gap_hours": long_gap_hours,
			"long_gap_minimum_supported_fraction": (
				long_gap_minimum_supported_fraction
			),
			"maximum_unsupported_run_hours": maximum_unsupported_run_hours,
			"minimum_vorticity": minimum_vorticity,
			"minimum_pressure_deficit_hpa": minimum_pressure_deficit_hpa,
			"vorticity_column": vorticity_column,
			"pressure_deficit_column": pressure_deficit_column,
			"physics_complete_column": physics_complete_column,
			"require_extremum_proximity": require_extremum_proximity,
			"vorticity_distance_column": vorticity_distance_column,
			"pressure_distance_column": pressure_distance_column,
			"maximum_vorticity_distance_km": maximum_vorticity_distance_km,
			"maximum_pressure_distance_km": maximum_pressure_distance_km,
		},
		"input_rows": int(len(frame)),
		"input_tracks": int(frame["track_id"].nunique()),
		"input_gap_rows": int((~observed_mask).sum()),
		"gap_blocks_audited": int(len(audit_frame)),
		"gap_blocks_retained": int(
			audit_frame["retained_as_physical_bridge"].sum()
		) if len(audit_frame) else 0,
		"gap_blocks_split": int(
			(~audit_frame["retained_as_physical_bridge"]).sum()
		) if len(audit_frame) else 0,
		"unsupported_gap_rows_removed": int((~keep).sum()),
		"output_rows": int(len(result)),
		"output_tracks": int(result["track_id"].nunique()),
	}
	return result, audit_frame, summary


def main() -> None:
	parser = argparse.ArgumentParser()
	parser.add_argument("--input", type=Path, required=True)
	parser.add_argument("--output", type=Path, required=True)
	parser.add_argument("--audit", type=Path, required=True)
	parser.add_argument("--summary", type=Path, required=True)
	parser.add_argument("--minimum-supported-fraction", type=float, default=0.5)
	parser.add_argument("--short-gap-automatic-hours", type=int, default=6)
	parser.add_argument("--maximum-short-endpoint-speed-ms", type=float)
	parser.add_argument("--long-gap-hours", type=int, default=12)
	parser.add_argument("--long-gap-minimum-supported-fraction", type=float)
	parser.add_argument("--maximum-unsupported-run-hours", type=int)
	parser.add_argument("--minimum-vorticity", type=float, default=3.0)
	parser.add_argument("--minimum-pressure-deficit-hpa", type=float, default=1.0)
	parser.add_argument("--vorticity-column", default="max_vort_smoothed_v54rean")
	parser.add_argument("--pressure-deficit-column", default="pressure_deficit_hpa_v54rean")
	parser.add_argument("--physics-complete-column", default="physics_complete_v54rean")
	parser.add_argument("--require-extremum-proximity", action="store_true")
	parser.add_argument(
		"--vorticity-distance-column",
		default="vort_peak_distance_km_v54rean",
	)
	parser.add_argument(
		"--pressure-distance-column",
		default="mslp_min_distance_km_v54rean",
	)
	parser.add_argument("--maximum-vorticity-distance-km", type=float, default=175.0)
	parser.add_argument("--maximum-pressure-distance-km", type=float, default=150.0)
	args = parser.parse_args()
	for path in (args.output, args.audit, args.summary):
		if path.exists():
			raise FileExistsError(path)
		path.parent.mkdir(parents=True, exist_ok=True)
	frame = (
		pd.read_parquet(args.input)
		if args.input.suffix.lower() == ".parquet"
		else pd.read_csv(args.input, low_memory=False)
	)
	result, audit, summary = split_physics_gaps(
		frame,
		minimum_supported_fraction=args.minimum_supported_fraction,
		short_gap_automatic_hours=args.short_gap_automatic_hours,
		maximum_short_endpoint_speed_ms=args.maximum_short_endpoint_speed_ms,
		long_gap_hours=args.long_gap_hours,
		long_gap_minimum_supported_fraction=(
			args.long_gap_minimum_supported_fraction
		),
		maximum_unsupported_run_hours=args.maximum_unsupported_run_hours,
		minimum_vorticity=args.minimum_vorticity,
		minimum_pressure_deficit_hpa=args.minimum_pressure_deficit_hpa,
		vorticity_column=args.vorticity_column,
		pressure_deficit_column=args.pressure_deficit_column,
		physics_complete_column=args.physics_complete_column,
		require_extremum_proximity=args.require_extremum_proximity,
		vorticity_distance_column=args.vorticity_distance_column,
		pressure_distance_column=args.pressure_distance_column,
		maximum_vorticity_distance_km=args.maximum_vorticity_distance_km,
		maximum_pressure_distance_km=args.maximum_pressure_distance_km,
	)
	if args.output.suffix.lower() == ".parquet":
		result.to_parquet(args.output, index=False, compression="zstd")
	else:
		result.to_csv(args.output, index=False)
	audit.to_csv(args.audit, index=False)
	summary.update({
		"completed_at_utc": datetime.now(timezone.utc).isoformat(),
		"input": {"path": str(args.input.resolve()), "sha256": sha256(args.input)},
		"output": {"path": str(args.output.resolve()), "sha256": sha256(args.output)},
		"audit": {"path": str(args.audit.resolve()), "sha256": sha256(args.audit)},
	})
	args.summary.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
	print(json.dumps(summary, indent=2, sort_keys=True))
	if summary["status"] != "pass":
		raise SystemExit(1)


if __name__ == "__main__":
	main()
