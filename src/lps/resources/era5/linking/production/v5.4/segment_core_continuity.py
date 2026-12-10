#!/usr/bin/env python3
"""Split physically unsupported stitches after core-track selection.

The linker remains liberal and the core tier is evaluated on the complete
candidate identity.  Only then are selected stitch edges checked against all
liberal candidates.  A rejected edge becomes a publication boundary: observed
centres on both sides are retained, while unsupported posterior rows spanning
the boundary are removed.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd


def member_set(value: object) -> set[str]:
	values: set[str] = set()
	for item in str(value).split(";"):
		try:
			number = float(item)
			values.add(str(int(number)) if number.is_integer() else str(number))
		except ValueError:
			values.add(item)
	return values


def distance_km(left: pd.Series, right: pd.Series) -> float:
	lon1, lat1 = math.radians(float(left["lon_detected"])), math.radians(float(left["lat_detected"]))
	lon2, lat2 = math.radians(float(right["lon_detected"])), math.radians(float(right["lat_detected"]))
	value = (
		math.sin((lat2 - lat1) / 2.0) ** 2
		+ math.cos(lat1) * math.cos(lat2) * math.sin((lon2 - lon1) / 2.0) ** 2
	)
	return 2.0 * 6371.0 * math.asin(math.sqrt(min(1.0, max(0.0, value))))


def selected_stitches(links: pd.DataFrame) -> pd.DataFrame:
	selected = links["selected"]
	if selected.dtype != bool:
		selected = selected.astype(str).str.lower().eq("true")
	return links[links["link_type"].eq("global_tracklet_stitch") & selected].copy()


def recompute_segment_metrics(frame: pd.DataFrame, cadence: float) -> pd.DataFrame:
	frame = frame.sort_values("frame").copy()
	observed = frame["position_source"].astype(str).str.lower().eq("observed")
	observed_frame = pd.to_numeric(frame.loc[observed, "frame"], errors="coerce").dropna().sort_values()
	duration = float(frame["frame"].max() - frame["frame"].min() + cadence)
	observed_support = min(duration, float(len(observed_frame)) * cadence)
	mature = pd.to_numeric(frame.loc[observed, "is_mature_detection"], errors="coerce").fillna(0).gt(0)
	mature_support = min(duration, float(mature.sum()) * cadence)
	diffs = np.diff(observed_frame.to_numpy(float))
	max_gap = float(np.max(diffs)) if len(diffs) else cadence
	values = {
		"track_duration_hours": duration,
		"track_observed_support_hours": observed_support,
		"track_mature_support_hours": mature_support,
		"track_occupancy_fraction": observed_support / duration if duration else 0.0,
		"track_n_observations": int(len(observed_frame)),
		"track_elapsed_span_hours": max(0.0, duration - cadence),
		"track_max_gap_hours": max_gap,
		"track_max_missing_run_hours": max(0.0, max_gap - cadence),
		"track_start_frame": float(frame["frame"].min()),
		"track_end_frame": float(frame["frame"].max()),
	}
	for column, value in values.items():
		frame[column] = value
	segment_members: set[str] = set()
	for value in frame.loc[observed, "association_tracklet_id"].dropna():
		segment_members.update(member_set(value))
	if segment_members:
		joined = ";".join(sorted(segment_members, key=lambda value: int(value)))
		frame["track_member_tracklets"] = joined
		frame["lps53_member_tracklets"] = joined
	return frame


def split_residual_discontinuities(
	parent: pd.DataFrame,
	parent_id: object,
	nominal_cadence_hours: float,
) -> tuple[pd.DataFrame, list[dict[str, object]]]:
	"""Renumber provisional segments at every remaining temporal discontinuity.

	Rejected stitch intervals can cross.  In that case an observed endpoint of
	one rejected edge may lie inside the posterior interval removed for another
	edge.  It must be retained, but it cannot remain in a segment separated from
	the preceding retained row by missing hours.  This final topology pass makes
	every such discontinuity an explicit publication boundary.
	"""
	parent = parent.sort_values("frame").copy()
	if not len(parent):
		return parent, []
	frames = pd.to_numeric(parent["frame"], errors="raise").astype(float)
	provisional = pd.to_numeric(
		parent["continuity_segment_number"],
		errors="raise",
	).astype(int)
	frame_difference = frames.diff()
	provisional_change = provisional.ne(provisional.shift())
	residual_gap = (
		~provisional_change
		& frame_difference.gt(nominal_cadence_hours + 1.0e-6)
	)
	boundary = provisional_change | residual_gap
	parent["continuity_segment_number"] = boundary.cumsum().astype(int) - 1
	records: list[dict[str, object]] = []
	for position in np.flatnonzero(residual_gap.to_numpy()):
		left = parent.iloc[position - 1]
		right = parent.iloc[position]
		gap = float(right["frame"] - left["frame"])
		records.append({
			"parent_track_id": parent_id,
			"source_candidate_uid": left.get("candidate_uid"),
			"target_candidate_uid": right.get("candidate_uid"),
			"source_end_frame": float(left["frame"]),
			"target_start_frame": float(right["frame"]),
			"gap_hours": gap,
			"endpoint_gap_hours": gap,
			"selected_by_linker": False,
			"publication_split": True,
			"reason": "residual_temporal_discontinuity_after_crossing_cuts",
		})
	return parent, records


def assess_stitch(
	edge: pd.Series,
	left: pd.Series,
	right: pd.Series,
	parent_id: object,
	*,
	minimum_gap_hours: float,
	minimum_support_fraction: float,
	maximum_unverified_displacement_km: float,
	nominal_cadence_hours: float,
	maximum_stitch_speed_ms: float | None = None,
) -> tuple[dict[str, object], tuple[float, float] | None]:
	gap = float(edge["gap_hours"])
	left_frame = float(left["frame"])
	right_frame = float(right["frame"])
	displacement = distance_km(left, right)
	record: dict[str, object] = {
		"parent_track_id": parent_id,
		"source_group_id": edge.get("source_group_id"),
		"target_group_id": edge.get("target_group_id"),
		"source_candidate_uid": edge.get("source_candidate_uid"),
		"target_candidate_uid": edge.get("target_candidate_uid"),
		"source_end_frame": left_frame,
		"target_start_frame": right_frame,
		"gap_hours": gap,
		"endpoint_gap_hours": right_frame - left_frame,
		"endpoint_displacement_km": displacement,
		"endpoint_speed_kmh": displacement / max(gap, nominal_cadence_hours),
		"bridge_support_fraction": float(edge["bridge_support_fraction"]),
		"bridge_support_median_distance_km": float(edge["bridge_support_median_distance_km"]),
		"selected_by_linker": True,
	}
	if right_frame <= left_frame:
		record.update({"publication_split": False, "reason": "invalid_endpoint_order"})
		return record, None
	if not math.isclose(right_frame - left_frame, gap, abs_tol=1.0e-6):
		record.update({"publication_split": False, "reason": "endpoint_gap_mismatch"})
		return record, None
	if (
		maximum_stitch_speed_ms is not None
		and record["endpoint_speed_kmh"] > maximum_stitch_speed_ms * 3.6
	):
		split = True
		reason = "publication_endpoint_speed_gate"
	elif gap < minimum_gap_hours:
		split = False
		reason = "short_gap"
	elif float(edge["bridge_support_fraction"]) >= minimum_support_fraction:
		split = False
		reason = "liberal_candidate_bridge"
	elif displacement <= maximum_unverified_displacement_km:
		split = False
		reason = "quasi_stationary_exemption"
	else:
		split = True
		reason = "unsupported_publication_stitch"
	record.update({"publication_split": split, "reason": reason})
	return record, (left_frame, right_frame) if split else None


def assess_observed_anchor_feasibility(
	left: pd.Series,
	right: pd.Series,
	parent_id: object,
	*,
	maximum_speed_ms: float,
	maximum_observed_residual_km: float,
	nominal_cadence_hours: float,
) -> tuple[dict[str, object], tuple[float, float] | None]:
	"""Split an observed jump that no bounded publication path can satisfy."""
	left_frame = float(left["frame"])
	right_frame = float(right["frame"])
	gap = right_frame - left_frame
	displacement = distance_km(left, right)
	maximum_connectable_distance = (
		maximum_speed_ms * 3.6 * max(gap, nominal_cadence_hours)
		+ 2.0 * maximum_observed_residual_km
	)
	split = (
		right_frame > left_frame
		and displacement > maximum_connectable_distance + 1.0e-6
	)
	record: dict[str, object] = {
		"parent_track_id": parent_id,
		"source_candidate_uid": left.get("candidate_uid"),
		"target_candidate_uid": right.get("candidate_uid"),
		"source_end_frame": left_frame,
		"target_start_frame": right_frame,
		"gap_hours": gap,
		"endpoint_gap_hours": gap,
		"endpoint_displacement_km": displacement,
		"maximum_connectable_distance_km": maximum_connectable_distance,
		"feasibility_excess_km": displacement - maximum_connectable_distance,
		"selected_by_linker": False,
		"publication_split": split,
		"reason": (
			"infeasible_observed_anchor_pair"
			if split else "observed_anchor_pair_feasible"
		),
	}
	return record, (left_frame, right_frame) if split else None


def globally_infeasible_anchor_cuts(
	observed: pd.DataFrame,
	parent_id: object,
	existing_cuts: list[tuple[float, float, dict[str, object]]],
	*,
	maximum_speed_ms: float,
	maximum_observed_residual_km: float,
	nominal_cadence_hours: float,
) -> tuple[
	list[tuple[float, float, dict[str, object]]],
	list[dict[str, object]],
]:
	"""Recursively split anchor sequences that have no speed-bounded path.

	The adjacent-anchor condition is necessary but not sufficient: a sequence of
	individually feasible fast steps can still outrun the endpoint allowances
	over a longer interval.  For each violating anchor pair, split at the
	intervening adjacent transition requiring the largest combined endpoint
	adjustment, then test both sides recursively.
	"""
	ordered = observed.sort_values("frame").copy()
	if len(ordered) < 2:
		return [], []
	existing_boundaries = sorted({float(cut[1]) for cut in existing_cuts})
	labels = np.searchsorted(
		np.asarray(existing_boundaries, dtype=float),
		pd.to_numeric(ordered["frame"], errors="raise").to_numpy(float),
		side="right",
	)
	new_cuts: list[tuple[float, float, dict[str, object]]] = []
	records: list[dict[str, object]] = []

	def recurse(sequence: pd.DataFrame) -> None:
		if len(sequence) < 2:
			return
		sequence = sequence.sort_values("frame").reset_index(drop=True)
		frames = pd.to_numeric(
			sequence["frame"],
			errors="raise",
		).to_numpy(float)
		longitudes = np.radians(
			pd.to_numeric(sequence["lon_detected"], errors="raise").to_numpy(float)
		)
		latitudes = np.radians(
			pd.to_numeric(sequence["lat_detected"], errors="raise").to_numpy(float)
		)
		worst: tuple[float, int, int, float, float] | None = None
		for left_position in range(len(sequence) - 1):
			right_slice = slice(left_position + 1, None)
			dlat = latitudes[right_slice] - latitudes[left_position]
			dlon = longitudes[right_slice] - longitudes[left_position]
			a = (
				np.sin(dlat / 2.0) ** 2
				+ np.cos(latitudes[left_position])
				* np.cos(latitudes[right_slice])
				* np.sin(dlon / 2.0) ** 2
			)
			displacements = (
				2.0 * 6371.0
				* np.arcsin(np.minimum(1.0, np.sqrt(np.maximum(0.0, a))))
			)
			gaps = np.maximum(
				frames[right_slice] - frames[left_position],
				nominal_cadence_hours,
			)
			maximum_connectable = (
				maximum_speed_ms * 3.6 * gaps
				+ 2.0 * maximum_observed_residual_km
			)
			excess = displacements - maximum_connectable
			offset = int(np.argmax(excess))
			if worst is None or float(excess[offset]) > worst[0]:
				worst = (
					float(excess[offset]),
					left_position,
					left_position + 1 + offset,
					float(displacements[offset]),
					float(maximum_connectable[offset]),
				)
		if worst is None or worst[0] <= 1.0e-6:
			return
		_excess, conflict_left, conflict_right, conflict_distance, conflict_limit = worst
		start, stop = conflict_left, conflict_right + 1
		dlat = np.diff(latitudes[start:stop])
		dlon = np.diff(longitudes[start:stop])
		a = (
			np.sin(dlat / 2.0) ** 2
			+ np.cos(latitudes[start:stop - 1])
			* np.cos(latitudes[start + 1:stop])
			* np.sin(dlon / 2.0) ** 2
		)
		adjacent_displacement = (
			2.0 * 6371.0
			* np.arcsin(np.minimum(1.0, np.sqrt(np.maximum(0.0, a))))
		)
		adjacent_gap = np.maximum(
			np.diff(frames[start:stop]),
			nominal_cadence_hours,
		)
		burdens = (
			adjacent_displacement
			- maximum_speed_ms * 3.6 * adjacent_gap
		)
		cut_position = start + int(np.argmax(burdens))
		left = sequence.iloc[cut_position]
		right = sequence.iloc[cut_position + 1]
		record, _unused = assess_observed_anchor_feasibility(
			left,
			right,
			parent_id,
			maximum_speed_ms=maximum_speed_ms,
			maximum_observed_residual_km=maximum_observed_residual_km,
			nominal_cadence_hours=nominal_cadence_hours,
		)
		cut_pair_infeasible = bool(record["publication_split"])
		record.update({
			"publication_split": True,
			"reason": (
				"infeasible_observed_anchor_pair"
				if cut_pair_infeasible
				else "globally_infeasible_observed_anchor_chain"
			),
			"conflict_source_candidate_uid": sequence.iloc[conflict_left].get("candidate_uid"),
			"conflict_target_candidate_uid": sequence.iloc[conflict_right].get("candidate_uid"),
			"conflict_endpoint_displacement_km": conflict_distance,
			"conflict_maximum_connectable_distance_km": conflict_limit,
			"conflict_feasibility_excess_km": worst[0],
		})
		cut = (float(left["frame"]), float(right["frame"]), record)
		new_cuts.append(cut)
		records.append(record)
		recurse(sequence.iloc[:cut_position + 1])
		recurse(sequence.iloc[cut_position + 1:])

	for label in np.unique(labels):
		recurse(ordered.iloc[np.flatnonzero(labels == label)])
	return new_cuts, records


def segment_catalogue(
	tracks: pd.DataFrame,
	links: pd.DataFrame,
	*,
	minimum_gap_hours: float,
	minimum_support_fraction: float,
	maximum_unverified_displacement_km: float,
	nominal_cadence_hours: float,
	maximum_stitch_speed_ms: float | None = None,
	maximum_observed_residual_km: float | None = None,
	identity_column: str = "track_id",
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, object]]:
	tracks = tracks.copy()
	if identity_column not in tracks.columns:
		raise KeyError(f"identity column is absent: {identity_column}")
	if identity_column != "track_id":
		tracks["input_publication_track_id"] = tracks["track_id"]
		tracks["track_id"] = tracks[identity_column]
	tracks["time"] = pd.to_datetime(tracks["time"])
	stitches = selected_stitches(links)
	parts: list[pd.DataFrame] = []
	audit: list[dict[str, object]] = []
	observed_before = int(tracks["position_source"].astype(str).str.lower().eq("observed").sum())
	posterior_removed = 0
	uid_columns = {"source_candidate_uid", "target_candidate_uid"}
	uid_endpoint_mode = (
		uid_columns.issubset(stitches.columns)
		and stitches["source_candidate_uid"].notna().any()
		and stitches["target_candidate_uid"].notna().any()
	)
	stitches_by_parent: dict[object, list[tuple[pd.Series, pd.Series, pd.Series]]] = {}
	duplicate_ledger_edges = 0
	edges_outside_core = 0
	unmapped_core_edges = 0
	edges_across_core_parents = 0
	residual_temporal_splits = 0
	unique_publication_boundaries = 0
	infeasible_observed_anchor_splits = 0
	if uid_endpoint_mode:
		stitches = stitches.copy()
		stitches["_edge_key"] = (
			stitches["source_candidate_uid"].astype(str)
			+ "\x1f"
			+ stitches["target_candidate_uid"].astype(str)
		)
		duplicate_ledger_edges = int(stitches["_edge_key"].duplicated().sum())
		stitches = stitches.drop_duplicates("_edge_key", keep="first")
		observed = tracks[tracks["position_source"].astype(str).str.lower().eq("observed")].copy()
		if observed["candidate_uid"].duplicated().any():
			raise RuntimeError("observed candidate UIDs are not unique in the core catalogue")
		observed_lookup = {
			str(row["candidate_uid"]): row
			for _, row in observed.iterrows()
		}
		for _, edge in stitches.iterrows():
			left = observed_lookup.get(str(edge["source_candidate_uid"]))
			right = observed_lookup.get(str(edge["target_candidate_uid"]))
			if left is None and right is None:
				edges_outside_core += 1
				continue
			if left is None or right is None:
				unmapped_core_edges += 1
				audit.append({
					"parent_track_id": (
						left["track_id"] if left is not None else right["track_id"]
					),
					"source_candidate_uid": edge.get("source_candidate_uid"),
					"target_candidate_uid": edge.get("target_candidate_uid"),
					"gap_hours": float(edge["gap_hours"]),
					"selected_by_linker": True,
					"publication_split": False,
					"reason": "one_endpoint_outside_core",
				})
				continue
			if left["track_id"] != right["track_id"]:
				edges_across_core_parents += 1
				continue
			stitches_by_parent.setdefault(left["track_id"], []).append((edge, left, right))
	for parent_id, parent in tracks.sort_values(["track_id", "frame"]).groupby("track_id", sort=False):
		parent = parent.copy()
		observed = parent[parent["position_source"].astype(str).str.lower().eq("observed")].copy()
		cuts: list[tuple[float, float, dict[str, object]]] = []
		if uid_endpoint_mode:
			parent_edges = stitches_by_parent.get(parent_id, [])
			for edge, left, right in parent_edges:
				record, cut = assess_stitch(
					edge, left, right, parent_id,
					minimum_gap_hours=minimum_gap_hours,
					minimum_support_fraction=minimum_support_fraction,
					maximum_unverified_displacement_km=maximum_unverified_displacement_km,
					nominal_cadence_hours=nominal_cadence_hours,
					maximum_stitch_speed_ms=maximum_stitch_speed_ms,
				)
				audit.append(record)
				if cut is not None:
					cuts.append((cut[0], cut[1], record))
		else:
			parent_members = member_set(parent["lps53_member_tracklets"].dropna().iloc[0])
			observed["_member"] = observed["association_tracklet_id"].apply(member_set)
			for _, edge in stitches.iterrows():
				source_members = member_set(edge["source_tracklet_id"])
				target_members = member_set(edge["target_tracklet_id"])
				if not source_members.issubset(parent_members) or not target_members.issubset(parent_members):
					continue
				left = observed[
					observed["_member"].apply(lambda values: bool(values.intersection(source_members)))
				].sort_values("frame")
				right = observed[
					observed["_member"].apply(lambda values: bool(values.intersection(target_members)))
				].sort_values("frame")
				if not len(left) or not len(right):
					audit.append({
						"parent_track_id": parent_id,
						"source_group_id": edge.get("source_group_id"),
						"target_group_id": edge.get("target_group_id"),
						"gap_hours": float(edge["gap_hours"]),
						"selected_by_linker": True,
						"publication_split": False,
						"reason": "unmapped_edge",
					})
					continue
				record, cut = assess_stitch(
					edge, left.iloc[-1], right.iloc[0], parent_id,
					minimum_gap_hours=minimum_gap_hours,
					minimum_support_fraction=minimum_support_fraction,
					maximum_unverified_displacement_km=maximum_unverified_displacement_km,
					nominal_cadence_hours=nominal_cadence_hours,
					maximum_stitch_speed_ms=maximum_stitch_speed_ms,
				)
				audit.append(record)
				if cut is not None:
					cuts.append((cut[0], cut[1], record))
		if (
			maximum_stitch_speed_ms is not None
			and maximum_observed_residual_km is not None
			and len(observed) >= 2
		):
			anchor_cuts, anchor_records = globally_infeasible_anchor_cuts(
				observed,
				parent_id,
				cuts,
				maximum_speed_ms=maximum_stitch_speed_ms,
				maximum_observed_residual_km=maximum_observed_residual_km,
				nominal_cadence_hours=nominal_cadence_hours,
			)
			cuts.extend(anchor_cuts)
			audit.extend(anchor_records)
			infeasible_observed_anchor_splits += len(anchor_cuts)
		segment_number = np.zeros(len(parent), dtype=int)
		keep = np.ones(len(parent), dtype=bool)
		for left_frame, right_frame, _record in sorted(
			cuts,
			key=lambda item: (item[0], item[1]),
		):
			between = parent["frame"].gt(left_frame) & parent["frame"].lt(right_frame)
			unsupported_posterior = (
				between
				& ~parent["position_source"].astype(str).str.lower().eq("observed")
			)
			keep &= ~unsupported_posterior.to_numpy()
			segment_number += parent["frame"].ge(right_frame).to_numpy(int)
		posterior_removed += int((~keep).sum())
		parent = parent.loc[keep].copy()
		parent["continuity_parent_track_id"] = parent_id
		parent["continuity_segment_number"] = segment_number[keep]
		parent, residual_records = split_residual_discontinuities(
			parent,
			parent_id,
			nominal_cadence_hours,
		)
		audit.extend(residual_records)
		residual_temporal_splits += len(residual_records)
		parent_boundary_count = max(
			0,
			int(parent["continuity_segment_number"].nunique()) - 1,
		)
		unique_publication_boundaries += parent_boundary_count
		for segment, sub in parent.groupby("continuity_segment_number", sort=True):
			sub = recompute_segment_metrics(sub, nominal_cadence_hours)
			sub["continuity_publication_split_count"] = parent_boundary_count
			parts.append(sub)
	result = pd.concat(parts, ignore_index=True, sort=False)
	result.sort_values(["time", "continuity_parent_track_id", "continuity_segment_number"], inplace=True)
	keys = (
		result[["continuity_parent_track_id", "continuity_segment_number", "time"]]
		.groupby(["continuity_parent_track_id", "continuity_segment_number"], sort=False)["time"]
		.min()
		.sort_values()
		.index
	)
	identifier = {key: value for value, key in enumerate(keys)}
	result["track_id"] = [
		identifier[(parent, segment)]
		for parent, segment in zip(
			result["continuity_parent_track_id"],
			result["continuity_segment_number"],
		)
	]
	result.sort_values(["track_id", "time"], inplace=True)
	result.reset_index(drop=True, inplace=True)
	observed_after = int(result["position_source"].astype(str).str.lower().eq("observed").sum())
	duplicate_track_times = int(result.duplicated(["track_id", "time"]).sum())
	expected_rows = 0
	for _, group in result.groupby("track_id"):
		expected_rows += int(round(
			(group["time"].max() - group["time"].min()).total_seconds()
			/ 3600.0 / nominal_cadence_hours
		)) + 1
	summary = {
		"schema": "lps-v5.4-post-core-continuity-segmentation-v1",
		"input_identity_column": identity_column,
		"input_tracks": int(tracks["track_id"].nunique()),
		"output_tracks": int(result["track_id"].nunique()),
		"input_rows": len(tracks),
		"output_rows": len(result),
		"observed_rows_before": observed_before,
		"observed_rows_after": observed_after,
		"observed_rows_preserved": observed_before == observed_after,
		"posterior_rows_removed_at_unsupported_stitches": posterior_removed,
		"publication_splits": int(sum(bool(row["publication_split"]) for row in audit)),
		"residual_temporal_splits_after_crossing_cuts": residual_temporal_splits,
		"infeasible_observed_anchor_splits": infeasible_observed_anchor_splits,
		"unique_publication_boundaries": unique_publication_boundaries,
		"stitch_endpoint_mode": "candidate_uid" if uid_endpoint_mode else "legacy_tracklet_membership",
		"selected_stitch_edges_input": int(len(selected_stitches(links))),
		"duplicate_stitch_ledger_edges": duplicate_ledger_edges,
		"stitch_edges_outside_core": edges_outside_core,
		"stitch_edges_with_one_core_endpoint": unmapped_core_edges,
		"stitch_edges_across_core_parents": edges_across_core_parents,
		"stitch_edges_assessed_within_core_parents": (
			int(sum(len(values) for values in stitches_by_parent.values()))
			if uid_endpoint_mode else int(len(audit))
		),
		"duplicate_track_times": duplicate_track_times,
		"expected_hourly_rows": expected_rows,
		"complete_hourly_spans": expected_rows == len(result),
		"thresholds": {
			"minimum_gap_hours": minimum_gap_hours,
			"minimum_support_fraction": minimum_support_fraction,
			"maximum_unverified_displacement_km": maximum_unverified_displacement_km,
			"maximum_stitch_speed_ms": maximum_stitch_speed_ms,
			"maximum_observed_residual_km": maximum_observed_residual_km,
			"nominal_cadence_hours": nominal_cadence_hours,
		},
	}
	if not summary["observed_rows_preserved"]:
		raise RuntimeError("post-core segmentation lost observed centres")
	if duplicate_track_times:
		raise RuntimeError("post-core segmentation created duplicate track times")
	if not summary["complete_hourly_spans"]:
		raise RuntimeError("post-core segmentation left incomplete hourly spans")
	return result, pd.DataFrame(audit), summary


def main() -> None:
	parser = argparse.ArgumentParser()
	parser.add_argument("tracks", type=Path)
	parser.add_argument("--links", type=Path, required=True)
	parser.add_argument("--out", type=Path, required=True)
	parser.add_argument("--audit-out", type=Path, required=True)
	parser.add_argument("--summary-out", type=Path, required=True)
	parser.add_argument("--minimum-gap-hours", type=float, default=12.0)
	parser.add_argument("--minimum-support-fraction", type=float, default=0.1)
	parser.add_argument("--maximum-unverified-displacement-km", type=float, default=100.0)
	parser.add_argument("--maximum-stitch-speed-ms", type=float)
	parser.add_argument("--maximum-observed-residual-km", type=float)
	parser.add_argument("--nominal-cadence-hours", type=float, default=1.0)
	parser.add_argument("--identity-column", default="track_id")
	args = parser.parse_args()
	for path in (args.out, args.audit_out, args.summary_out):
		if path.exists():
			raise FileExistsError(path)
		path.parent.mkdir(parents=True, exist_ok=True)
	tracks = (
		pd.read_parquet(args.tracks)
		if args.tracks.suffix.lower() == ".parquet"
		else pd.read_csv(args.tracks, low_memory=False)
	)
	links = pd.read_csv(args.links, low_memory=False)
	result, audit, summary = segment_catalogue(
		tracks,
		links,
		minimum_gap_hours=args.minimum_gap_hours,
		minimum_support_fraction=args.minimum_support_fraction,
		maximum_unverified_displacement_km=args.maximum_unverified_displacement_km,
		nominal_cadence_hours=args.nominal_cadence_hours,
		maximum_stitch_speed_ms=args.maximum_stitch_speed_ms,
		maximum_observed_residual_km=args.maximum_observed_residual_km,
		identity_column=args.identity_column,
	)
	if args.out.suffix.lower() == ".parquet":
		result.to_parquet(args.out, index=False)
	else:
		result.to_csv(args.out, index=False)
	audit.to_csv(args.audit_out, index=False)
	args.summary_out.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
	print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
	main()
