#!/usr/bin/env python3
"""Synthetic regression tests for the v5.3 probabilistic linker."""

from __future__ import annotations

import random
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from lps._engine.lps53_link import (
	CandidateArrays,
	_group_from_tracklet,
	StitchEdge,
	TrackGroup,
	apply_stitch_ambiguity_gate,
	augmented_assignment,
	build_bridge_ownership,
	candidate_paths,
	duplicate_pair_diagnostic,
	first_pass_tracklets,
	link_candidate_dataframe,
	load_lps53_params,
	maximum_benefit_matching,
	persistent_category,
	prepare_candidate_dataframe,
	resolve_overlapping_duplicates,
	stitch_edge_diagnostic,
	stitch_groups_global,
	support_metrics,
	transition_diagnostic,
)


def test_params(**overrides):
	params = load_lps53_params(None)
	config = params["link53"]
	config.update({
		"first_pass_max_miss_hours": 2.0,
		"min_duration_hours": 1.0,
		"min_observed_support_hours": 1.0,
		"min_mature_support_hours": 0.0,
		"min_occupancy_fraction": 0.0,
		"domain_lon_min": 0.0,
		"domain_lon_max": 180.0,
		"domain_lat_min": -30.0,
		"domain_lat_max": 60.0,
		"stitch_max_gap_hours": 24.0,
	})
	config.update(overrides)
	return params


def candidate(
	frame: int,
	lon: float,
	lat: float,
	*,
	uid: str,
	truth: str = "",
	quality: float = 5.0,
	score: float = 2.0,
	deficit: float = 8.0,
	vorticity: float = 10.0,
	wind: float = 10.0,
	mature: int = 1,
	parent_object: int | None = None,
	steering_u_ms: float = np.nan,
	steering_v_ms: float = np.nan,
) -> dict:
	row = {
		"candidate_uid": uid,
		"time": pd.Timestamp("2000-01-01") + pd.Timedelta(hours=frame),
		"frame": frame,
		"lon": lon,
		"lat": lat,
		"candidate_quality": quality,
		"centre_score": score,
		"pressure_deficit_hpa": deficit,
		"max_vort_smoothed": vorticity,
		"max_wind": wind,
		"heat_low_score": 0.0,
		"is_mature_detection": mature,
		"is_seed_detection": 1 - mature,
		"steering_u_ms": steering_u_ms,
		"steering_v_ms": steering_v_ms,
		"truth": truth,
	}
	if parent_object is not None:
		row["parent_object_id_frame"] = parent_object
	return row


class TestAugmentedAssignment(unittest.TestCase):
	def test_duplicate_candidate_uid_is_rejected(self):
		row = candidate(0, 80.0, 15.0, uid="duplicate")
		with self.assertRaises(ValueError):
			prepare_candidate_dataframe(pd.DataFrame([row, row]), test_params())

	def test_duplicate_candidate_file_selection_is_rejected(self):
		with tempfile.TemporaryDirectory() as directory:
			root = Path(directory)
			candidate_file = root / "candidates.csv"
			candidate_file.write_text("candidate_uid,time,lon,lat\n")
			candidate_list = root / "files.txt"
			candidate_list.write_text(f"{candidate_file}\n{candidate_file}\n")
			with self.assertRaises(ValueError):
				candidate_paths("unused", str(candidate_list))

	def test_forced_hungarian_counterexample_is_pre_masked(self):
		# Without pre-masking, forced Hungarian prefers A->2 + B->1 (2.20)
		# over A->1 + B->2 (infinite), and a post-filter then loses A->1.
		cost = np.asarray([[0.10, 2.00], [0.20, np.inf]])
		matches, missed, born = augmented_assignment(
			cost,
			miss_cost=[1.20, 1.20],
			birth_cost=[1.20, 1.20],
			max_real_cost=1.85,
		)
		self.assertEqual(matches, [(0, 0)])
		self.assertEqual(missed, [1])
		self.assertEqual(born, [1])

	def test_optional_short_step_acceleration_penalises_lobe_reversal(self):
		rows = [
			candidate(0, 80.0, 15.0, uid="main-0"),
			candidate(1, 80.2, 15.0, uid="main-1"),
			candidate(2, 79.4, 15.0, uid="reversal-2"),
		]
		baseline = test_params()
		prepared = prepare_candidate_dataframe(pd.DataFrame(rows), baseline)
		ca = CandidateArrays.from_df(prepared, baseline["link53"])
		track = TrackGroup(0, [0, 1], (0,))
		without = transition_diagnostic(track, 2, ca, baseline["link53"])
		tuned = test_params(
			short_step_acceleration_weight=1.0,
			short_step_acceleration_free_kmh_per_h=0.0,
			short_step_acceleration_scale_kmh_per_h=40.0,
		)
		with_penalty = transition_diagnostic(track, 2, ca, tuned["link53"])
		self.assertEqual(without.short_step_acceleration_cost, 0.0)
		self.assertGreater(with_penalty.short_step_acceleration_cost, 4.0)
		self.assertGreater(with_penalty.cost, without.cost + 4.0)

	def test_optional_soft_speed_penalty_preserves_liberal_hard_gate(self):
		rows = [
			candidate(0, 80.0, 15.0, uid="main-0"),
			candidate(1, 80.1, 15.0, uid="main-1"),
			candidate(2, 81.0, 15.0, uid="fast-2"),
		]
		params = test_params(
			max_translation_speed_ms=30.0,
			short_step_speed_weight=1.0,
			short_step_speed_threshold_ms=20.0,
			short_step_speed_scale_ms=5.0,
		)
		prepared = prepare_candidate_dataframe(pd.DataFrame(rows), params)
		ca = CandidateArrays.from_df(prepared, params["link53"])
		diagnostic = transition_diagnostic(
			TrackGroup(0, [0, 1], (0,)),
			2,
			ca,
			params["link53"],
		)
		self.assertGreater(diagnostic.short_step_speed_cost, 1.0)
		self.assertNotEqual(diagnostic.reason, "translation_speed_gate")


class TestGlobalStitching(unittest.TestCase):
	def test_ambiguity_gate_is_disabled_at_zero(self):
		edges = [
			StitchEdge(0, 2, 5.0, 0.0, 6.0, 0.0, 0.0, 0.0, 0.0),
			StitchEdge(0, 3, 4.8, 0.0, 6.0, 0.0, 0.0, 0.0, 0.0),
		]
		apply_stitch_ambiguity_gate(edges, 0.0)
		self.assertTrue(all(edge.reason == "viable" for edge in edges))
		self.assertAlmostEqual(edges[0].ambiguity_margin, 0.2)

	def test_ambiguity_gate_abstains_on_close_competitors(self):
		edges = [
			StitchEdge(0, 2, 5.0, 0.0, 6.0, 0.0, 0.0, 0.0, 0.0),
			StitchEdge(0, 3, 4.8, 0.0, 6.0, 0.0, 0.0, 0.0, 0.0),
			StitchEdge(1, 4, 3.0, 0.0, 6.0, 0.0, 0.0, 0.0, 0.0),
		]
		apply_stitch_ambiguity_gate(edges, 0.5)
		self.assertEqual(edges[0].reason, "ambiguous_competition")
		self.assertEqual(edges[1].reason, "ambiguous_competition")
		self.assertEqual(edges[2].reason, "viable")

	def test_maximum_benefit_is_global_not_greedy(self):
		# Greedy chooses A->X=0.10 and stops.  Global matching chooses the
		# two-edge solution A->Y + B->X = 0.35.
		selected = maximum_benefit_matching(
			2,
			2,
			[(0, 0, 0.10), (0, 1, 0.20), (1, 0, 0.15)],
		)
		self.assertEqual(set(selected), {(0, 1), (1, 0)})

	def test_path_cover_allows_a_group_to_be_target_then_source(self):
		selected = maximum_benefit_matching(
			3,
			3,
			[(0, 1, 2.0), (1, 2, 2.0), (0, 2, 0.5)],
		)
		self.assertEqual(set(selected), {(0, 1), (1, 2)})

	def test_three_fragment_chain_materialises_two_stitches(self):
		rows = []
		for start in (0, 6, 12):
			for frame in range(start, start + 3):
				rows.append(candidate(frame, 90.0 - 0.08 * frame, 15.0, uid=f"chain-{frame}", truth="chain"))
		result = link_candidate_dataframe(
			pd.DataFrame(rows),
			test_params(first_pass_max_miss_hours=1.0, stitch_max_gap_hours=14.0),
			no_smoothing=True,
			no_duplicate_collapse=True,
		)
		self.assertEqual(result.summary["first_pass_tracklets"], 3)
		self.assertEqual(result.summary["selected_stitch_edges"], 2)
		self.assertEqual(result.summary["accepted_tracks"], 1)
		self.assertEqual(result.accepted.iloc[0]["track_stitch_count"], 2)

	def test_gap_reconnection_recovers_weak_precursor(self):
		rows = []
		for frame in (0, 1, 2):
			rows.append(candidate(frame, 90.0 - 0.10 * frame, 15.0, uid=f"seed-{frame}", truth="system", mature=0))
		for frame in (9, 10, 11):
			rows.append(candidate(frame, 90.0 - 0.10 * frame, 15.0, uid=f"mature-{frame}", truth="system", mature=1))
		params = test_params(
			first_pass_max_miss_hours=2.0,
			stitch_max_gap_hours=12.0,
			min_duration_hours=10.0,
			min_observed_support_hours=6.0,
			min_mature_support_hours=3.0,
		)
		result = link_candidate_dataframe(pd.DataFrame(rows), params, no_smoothing=True, no_duplicate_collapse=True)
		self.assertEqual(result.summary["first_pass_tracklets"], 2)
		self.assertEqual(result.summary["accepted_tracks"], 1)
		observed = result.accepted[result.accepted["position_source"] == "observed"]
		posterior = result.accepted[result.accepted["position_source"] == "interpolated"]
		self.assertEqual(set(observed["frame"]), {0, 1, 2, 9, 10, 11})
		self.assertEqual(set(posterior["frame"]), {3, 4, 5, 6, 7, 8})
		self.assertTrue(posterior["lon_detected"].isna().all())
		self.assertTrue((posterior["position_sigma_km"] > 0).all())
		self.assertEqual(result.accepted.sort_values("frame")["life_stage"].iloc[0], "seed")
		selected = result.links[(result.links["link_type"] == "global_tracklet_stitch") & (result.links["selected"] == True)]
		self.assertEqual(len(selected), 1)
		edge = selected.iloc[0]
		self.assertEqual(edge["source_candidate_uid"], "seed-2")
		self.assertEqual(edge["target_candidate_uid"], "mature-9")
		self.assertEqual(int(edge["source_frame"]), 2)
		self.assertEqual(int(edge["target_frame"]), 9)

	def test_false_bridge_with_opposite_headings_is_rejected(self):
		rows = []
		for frame in (0, 1, 2):
			rows.append(candidate(frame, 80.0 + 0.10 * frame, 15.0, uid=f"east-{frame}", truth="east"))
		for frame in (8, 9, 10):
			rows.append(candidate(frame, 81.2 - 0.10 * (frame - 8), 15.0, uid=f"west-{frame}", truth="west"))
		params = test_params(first_pass_max_miss_hours=1.0, stitch_max_gap_hours=12.0, audit_rejected_stitch_edges=True)
		prepared = prepare_candidate_dataframe(pd.DataFrame(rows), params)
		ca = CandidateArrays.from_df(prepared, params["link53"])
		tracklets, _, _ = first_pass_tracklets(ca, params["link53"])
		self.assertEqual(len(tracklets), 2)
		groups = [_group_from_tracklet(tracklet, ca) for tracklet in tracklets]
		merged, edges = stitch_groups_global(groups, ca, params["link53"])
		self.assertEqual(len(merged), 2)
		self.assertFalse(any(edge.selected for edge in edges))
		self.assertIn("endpoint_heading_gate", {edge.reason for edge in edges})

	def test_stitch_speed_cap_is_independent_of_liberal_first_pass_gate(self):
		rows = [
			candidate(0, 80.0, 15.0, uid="left-0"),
			candidate(1, 80.1, 15.0, uid="left-1"),
			candidate(8, 84.0, 15.0, uid="right-8"),
			candidate(9, 84.1, 15.0, uid="right-9"),
		]
		params = test_params(
			max_translation_speed_ms=30.0,
			stitch_max_translation_speed_ms=12.0,
			stitch_max_gap_hours=12.0,
			stitch_gate_sigma=100.0,
			stitch_gate_max_km=5000.0,
		)
		prepared = prepare_candidate_dataframe(pd.DataFrame(rows), params)
		ca = CandidateArrays.from_df(prepared, params["link53"])
		index = {uid: i for i, uid in enumerate(prepared["candidate_uid"])}
		groups = [
			TrackGroup(0, [index["left-0"], index["left-1"]], (0,)),
			TrackGroup(1, [index["right-8"], index["right-9"]], (1,)),
		]
		edge = stitch_edge_diagnostic(0, 1, groups, ca, params["link53"])
		self.assertEqual(edge.reason, "endpoint_speed_gate")
		self.assertEqual(params["link53"]["max_translation_speed_ms"], 30.0)

	def test_long_stitch_requires_intervening_physical_candidates_when_enabled(self):
		rows = [
			candidate(0, 80.0, 15.0, uid="left-0"),
			candidate(1, 80.1, 15.0, uid="left-1"),
			candidate(8, 80.8, 15.0, uid="right-8"),
			candidate(9, 80.9, 15.0, uid="right-9"),
		]
		params = test_params(
			stitch_bridge_support_min_gap_hours=6.0,
			stitch_bridge_support_radius_km=150.0,
			stitch_bridge_support_min_fraction=0.6,
		)
		prepared = prepare_candidate_dataframe(pd.DataFrame(rows), params)
		ca = CandidateArrays.from_df(prepared, params["link53"])
		index = {uid: i for i, uid in enumerate(prepared["candidate_uid"])}
		groups = [
			TrackGroup(0, [index["left-0"], index["left-1"]], (0,)),
			TrackGroup(1, [index["right-8"], index["right-9"]], (1,)),
		]
		edge = stitch_edge_diagnostic(0, 1, groups, ca, params["link53"])
		self.assertEqual(edge.reason, "physical_bridge_support")
		self.assertEqual(edge.bridge_support_fraction, 0.0)

	def test_long_stitch_accepts_liberal_candidate_bridge_evidence(self):
		rows = [
			candidate(0, 80.0, 15.0, uid="left-0"),
			candidate(1, 80.1, 15.0, uid="left-1"),
			*[candidate(frame, 80.0 + 0.1 * frame, 15.0, uid=f"bridge-{frame}") for frame in range(2, 8)],
			candidate(8, 80.8, 15.0, uid="right-8"),
			candidate(9, 80.9, 15.0, uid="right-9"),
		]
		params = test_params(
			stitch_bridge_support_min_gap_hours=6.0,
			stitch_bridge_support_radius_km=150.0,
			stitch_bridge_support_min_fraction=0.6,
		)
		prepared = prepare_candidate_dataframe(pd.DataFrame(rows), params)
		ca = CandidateArrays.from_df(prepared, params["link53"])
		index = {uid: i for i, uid in enumerate(prepared["candidate_uid"])}
		groups = [
			TrackGroup(0, [index["left-0"], index["left-1"]], (0,)),
			TrackGroup(1, [index["right-8"], index["right-9"]], (1,)),
		]
		edge = stitch_edge_diagnostic(0, 1, groups, ca, params["link53"])
		self.assertNotEqual(edge.reason, "physical_bridge_support")
		self.assertEqual(edge.bridge_support_fraction, 1.0)

	def test_quasi_stationary_long_stitch_can_use_small_displacement_exemption(self):
		rows = [
			candidate(0, 80.0, 15.0, uid="left-0"),
			candidate(1, 80.02, 15.0, uid="left-1"),
			candidate(8, 80.08, 15.0, uid="right-8"),
			candidate(9, 80.10, 15.0, uid="right-9"),
		]
		params = test_params(
			stitch_bridge_support_min_gap_hours=6.0,
			stitch_bridge_support_radius_km=150.0,
			stitch_bridge_support_min_fraction=0.6,
			stitch_bridge_support_max_unverified_displacement_km=50.0,
		)
		prepared = prepare_candidate_dataframe(pd.DataFrame(rows), params)
		ca = CandidateArrays.from_df(prepared, params["link53"])
		index = {uid: i for i, uid in enumerate(prepared["candidate_uid"])}
		groups = [
			TrackGroup(0, [index["left-0"], index["left-1"]], (0,)),
			TrackGroup(1, [index["right-8"], index["right-9"]], (1,)),
		]
		edge = stitch_edge_diagnostic(0, 1, groups, ca, params["link53"])
		self.assertNotEqual(edge.reason, "physical_bridge_support")
		self.assertEqual(edge.bridge_support_fraction, 0.0)

	def test_candidate_stream_owned_by_another_track_cannot_bridge_identity(self):
		rows = [
			candidate(0, 80.0, 15.0, uid="left-0"),
			candidate(1, 80.1, 15.0, uid="left-1"),
			*[candidate(frame, 80.0 + 0.1 * frame, 15.0, uid=f"competitor-{frame}") for frame in range(2, 8)],
			candidate(8, 80.8, 15.0, uid="right-8"),
			candidate(9, 80.9, 15.0, uid="right-9"),
		]
		params = test_params(
			stitch_bridge_support_min_gap_hours=6.0,
			stitch_bridge_support_radius_km=150.0,
			stitch_bridge_support_min_fraction=0.0,
			stitch_bridge_competitor_min_observations=4,
			stitch_bridge_competitor_min_span_hours=4.0,
			stitch_bridge_exclusive_min_fraction=0.25,
			stitch_bridge_competing_min_fraction=0.60,
		)
		prepared = prepare_candidate_dataframe(pd.DataFrame(rows), params)
		ca = CandidateArrays.from_df(prepared, params["link53"])
		index = {uid: i for i, uid in enumerate(prepared["candidate_uid"])}
		groups = [
			TrackGroup(0, [index["left-0"], index["left-1"]], (0,)),
			TrackGroup(1, [index["right-8"], index["right-9"]], (1,)),
			TrackGroup(2, [index[f"competitor-{frame}"] for frame in range(2, 8)], (2,)),
		]
		ownership = build_bridge_ownership(groups, ca, params["link53"])
		edge = stitch_edge_diagnostic(
			0,
			1,
			groups,
			ca,
			params["link53"],
			ownership=ownership,
		)
		self.assertEqual(edge.reason, "competing_track_bridge")
		self.assertEqual(edge.bridge_support_fraction, 1.0)
		self.assertEqual(edge.bridge_support_exclusive_fraction, 0.0)
		self.assertEqual(edge.bridge_support_competing_fraction, 1.0)
		self.assertEqual(edge.bridge_support_competing_group_count, 1)
		self.assertTrue(edge.merge_split_ambiguous)


class TestIdentityAndDuplicates(unittest.TestCase):
	def test_crossing_tracks_keep_identity(self):
		rows = []
		for frame in range(13):
			rows.append(candidate(
				frame,
				80.0 + 0.15 * frame,
				15.00,
				uid=f"A-{frame}",
				truth="A",
				deficit=4.0,
				vorticity=7.0,
				quality=5.0,
				parent_object=1,
			))
			rows.append(candidate(
				frame,
				81.8 - 0.15 * frame,
				15.08,
				uid=f"B-{frame}",
				truth="B",
				deficit=13.0,
				vorticity=16.0,
				quality=5.0,
				parent_object=2,
			))
		random.Random(7321).shuffle(rows)
		result = link_candidate_dataframe(
			pd.DataFrame(rows),
			test_params(first_pass_max_miss_hours=1.0, min_observed_support_hours=10.0),
			no_smoothing=True,
			no_stitch=True,
			no_duplicate_collapse=True,
		)
		self.assertEqual(result.summary["accepted_tracks"], 2)
		truth_sets = [set(group["truth"]) for _, group in result.accepted.groupby("track_id")]
		self.assertCountEqual(truth_sets, [{"A"}, {"B"}])

	def test_overlapping_parallel_lobes_collapse_to_one_smooth_track(self):
		rows = []
		for frame in range(13):
			rows.append(candidate(
				frame,
				80.0 + 0.05 * frame,
				15.0,
				uid=f"primary-{frame}",
				truth="primary",
				quality=7.0,
				parent_object=1,
			))
			rows.append(candidate(
				frame,
				80.0 + 0.05 * frame,
				15.20,
				uid=f"lobe-{frame}",
				truth="lobe",
				quality=4.0,
				parent_object=1,
			))
		result = link_candidate_dataframe(
			pd.DataFrame(rows),
			test_params(min_observed_support_hours=10.0),
			no_smoothing=True,
			no_stitch=True,
		)
		self.assertEqual(result.summary["accepted_tracks"], 1)
		self.assertEqual(result.accepted["frame"].nunique(), 13)
		self.assertEqual(len(result.accepted), 13)
		self.assertEqual(set(result.accepted["truth"]), {"primary"})
		duplicates = result.links[result.links["link_type"] == "duplicate_candidate"]
		self.assertTrue(bool(duplicates["selected"].any()))

	def test_three_simultaneous_distinct_parent_objects_are_retained(self):
		rows = []
		for frame in range(13):
			for number, (name, latitude) in enumerate((("one", 15.0), ("two", 15.55), ("three", 16.10)), start=1):
				rows.append(candidate(
					frame,
					80.0 + 0.04 * frame,
					latitude,
					uid=f"{name}-{frame}",
					truth=name,
					parent_object=number,
				))
		result = link_candidate_dataframe(
			pd.DataFrame(rows),
			test_params(min_observed_support_hours=10.0, audit_rejected_duplicate_pairs=True),
			no_smoothing=True,
			no_stitch=True,
		)
		self.assertEqual(result.summary["accepted_tracks"], 3)
		truth_sets = [set(group["truth"]) for _, group in result.accepted.groupby("track_id")]
		self.assertCountEqual(truth_sets, [{"one"}, {"two"}, {"three"}])
		decisions = result.links[result.links["link_type"] == "duplicate_candidate"]
		self.assertIn("distinct_parent_objects", ";".join(decisions["reason"].astype(str)))

	def test_alternating_observations_of_same_centre_are_collapsed(self):
		rows = [
			candidate(frame, 80.0 + 0.05 * frame, 15.0, uid=f"left-{frame}", truth="same")
			for frame in range(0, 14, 2)
		] + [
			candidate(frame, 80.0 + 0.05 * frame, 15.0, uid=f"right-{frame}", truth="same")
			for frame in range(1, 14, 2)
		]
		params = test_params(duplicate_complementary_enabled=True)
		prepared = prepare_candidate_dataframe(pd.DataFrame(rows), params)
		ca = CandidateArrays.from_df(prepared, params["link53"])
		left_indices = prepared.index[prepared["candidate_uid"].str.startswith("left-")].tolist()
		right_indices = prepared.index[prepared["candidate_uid"].str.startswith("right-")].tolist()
		groups = [
			TrackGroup(0, left_indices, (0,)),
			TrackGroup(1, right_indices, (1,)),
		]
		diagnostic = duplicate_pair_diagnostic(groups[0], groups[1], ca, params["link53"])
		self.assertTrue(diagnostic["selected"])
		self.assertEqual(diagnostic["reason"], "duplicate_complementary_observations")
		self.assertEqual(diagnostic["shared_observations"], 0)
		resolved, decisions = resolve_overlapping_duplicates(groups, ca, params["link53"])
		self.assertEqual(len(resolved), 1)
		self.assertEqual(len(resolved[0].indices), 14)
		self.assertTrue(decisions[0]["selected"])

	def test_complementary_collapse_can_be_deferred_until_after_stitching(self):
		rows = [
			candidate(frame, 82.0 + 0.03 * frame, 16.0, uid=f"left-{frame}")
			for frame in range(0, 14, 2)
		] + [
			candidate(frame, 82.0 + 0.03 * frame, 16.0, uid=f"right-{frame}")
			for frame in range(1, 14, 2)
		]
		params = test_params(duplicate_complementary_enabled=True)
		prepared = prepare_candidate_dataframe(pd.DataFrame(rows), params)
		ca = CandidateArrays.from_df(prepared, params["link53"])
		groups = [
			TrackGroup(
				0,
				prepared.index[
					prepared["candidate_uid"].str.startswith("left-")
				].tolist(),
				(0,),
			),
			TrackGroup(
				1,
				prepared.index[
					prepared["candidate_uid"].str.startswith("right-")
				].tolist(),
				(1,),
			),
		]
		deferred, decisions = resolve_overlapping_duplicates(
			groups,
			ca,
			params["link53"],
			allow_complementary=False,
		)
		self.assertEqual(len(deferred), 2)
		self.assertEqual(decisions, [])
		resolved, decisions = resolve_overlapping_duplicates(
			groups,
			ca,
			params["link53"],
			allow_complementary=True,
		)
		self.assertEqual(len(resolved), 1)
		self.assertTrue(any(row["selected"] for row in decisions))

	def test_spatially_distinct_alternating_tracks_are_not_collapsed(self):
		rows = [
			candidate(frame, 80.0 + 0.05 * frame, 15.0, uid=f"left-{frame}", truth="left")
			for frame in range(0, 14, 2)
		] + [
			candidate(frame, 80.0 + 0.05 * frame, 17.0, uid=f"right-{frame}", truth="right")
			for frame in range(1, 14, 2)
		]
		params = test_params(duplicate_complementary_enabled=True)
		prepared = prepare_candidate_dataframe(pd.DataFrame(rows), params)
		ca = CandidateArrays.from_df(prepared, params["link53"])
		groups = [
			TrackGroup(0, prepared.index[prepared["candidate_uid"].str.startswith("left-")].tolist(), (0,)),
			TrackGroup(1, prepared.index[prepared["candidate_uid"].str.startswith("right-")].tolist(), (1,)),
		]
		diagnostic = duplicate_pair_diagnostic(groups[0], groups[1], ca, params["link53"])
		self.assertFalse(diagnostic["selected"])
		self.assertIn("median_separation", diagnostic["reason"])

	def test_complementary_heading_is_compared_during_common_lifetime(self):
		# The groups follow the same eastward centre while both exist.  The
		# longer one turns only after the shorter one ends, so that later motion
		# must not veto their common alternating path.
		rows = [
			candidate(frame, 80.0 + 0.05 * frame, 15.0, uid=f"long-{frame}", truth="same")
			for frame in range(0, 14, 2)
		] + [
			candidate(frame, 80.0 + 0.05 * frame, 15.0, uid=f"short-{frame}", truth="same")
			for frame in range(1, 14, 2)
		] + [
			candidate(frame, 80.7 - 0.15 * (frame - 14), 15.0, uid=f"long-{frame}", truth="same")
			for frame in range(14, 31, 2)
		]
		params = test_params(duplicate_complementary_enabled=True)
		prepared = prepare_candidate_dataframe(pd.DataFrame(rows), params)
		ca = CandidateArrays.from_df(prepared, params["link53"])
		groups = [
			TrackGroup(0, prepared.index[prepared["candidate_uid"].str.startswith("long-")].tolist(), (0,)),
			TrackGroup(1, prepared.index[prepared["candidate_uid"].str.startswith("short-")].tolist(), (1,)),
		]
		diagnostic = duplicate_pair_diagnostic(groups[0], groups[1], ca, params["link53"])
		self.assertTrue(diagnostic["selected"])
		self.assertEqual(diagnostic["reason"], "duplicate_complementary_observations")
		self.assertLess(diagnostic["heading_difference_deg"], 5.0)


class TestIrregularSupport(unittest.TestCase):
	def test_smoother_treats_missing_score_as_uncertain_not_nan_state(self):
		rows = [
			candidate(frame, 80.0 + 0.05 * frame, 15.0, uid=f"missing-score-{frame}", score=np.nan)
			for frame in range(6)
		]
		result = link_candidate_dataframe(
			pd.DataFrame(rows),
			test_params(min_observed_support_hours=4.0),
			no_stitch=True,
			no_duplicate_collapse=True,
		)
		self.assertEqual(result.summary["accepted_tracks"], 1)
		self.assertTrue(np.isfinite(result.accepted["lon_smooth"]).all())
		self.assertTrue(np.isfinite(result.accepted["lat_smooth"]).all())

	def test_category_persistence_uses_elapsed_contiguous_support(self):
		contiguous = persistent_category([4, 4, 4], 3, [0, 1, 2])
		gappy = persistent_category([4, 4, 4], 3, [0, 3, 6])
		self.assertEqual(contiguous.tolist(), [4, 4, 4])
		self.assertEqual(gappy.tolist(), [1, 1, 1])

	def test_irregular_observations_have_cadence_aware_metrics(self):
		metrics = support_metrics([0, 3, 9], [0, 1, 0], nominal_cadence_hours=1.0)
		self.assertEqual(metrics["n_observations"], 3)
		self.assertEqual(metrics["duration_hours"], 10.0)
		self.assertEqual(metrics["elapsed_span_hours"], 9.0)
		self.assertEqual(metrics["observed_support_hours"], 3.0)
		self.assertEqual(metrics["mature_support_hours"], 1.0)
		self.assertAlmostEqual(metrics["occupancy_fraction"], 0.3)
		self.assertEqual(metrics["max_gap_hours"], 6.0)
		self.assertEqual(metrics["max_missing_run_hours"], 5.0)

	def test_irregular_track_output_does_not_call_row_count_duration(self):
		rows = [
			candidate(0, 80.0, 15.0, uid="i0", truth="irregular", mature=0),
			candidate(3, 80.3, 15.0, uid="i3", truth="irregular", mature=1),
			candidate(9, 80.9, 15.0, uid="i9", truth="irregular", mature=0),
		]
		result = link_candidate_dataframe(
			pd.DataFrame(rows),
			test_params(
				first_pass_max_miss_hours=10.0,
				min_duration_hours=10.0,
				min_observed_support_hours=3.0,
				min_mature_support_hours=1.0,
				min_occupancy_fraction=0.30,
			),
			no_smoothing=True,
			no_stitch=True,
			no_duplicate_collapse=True,
		)
		self.assertEqual(result.summary["accepted_tracks"], 1)
		first = result.accepted.iloc[0]
		self.assertEqual(first["track_duration_hours"], 10.0)
		self.assertEqual(first["track_observed_support_hours"], 3.0)
		self.assertEqual(first["track_n_observations"], 3)
		self.assertAlmostEqual(first["track_occupancy_fraction"], 0.3)

	def test_empty_outputs_have_stable_headers(self):
		empty = pd.DataFrame(columns=["candidate_uid", "time", "frame", "lon", "lat"])
		result = link_candidate_dataframe(empty, test_params(), no_smoothing=True)
		self.assertIn("track_id", result.accepted.columns)
		self.assertIn("time", result.accepted.columns)
		self.assertIn("reject_reason", result.rejected.columns)
		self.assertIn("link_type", result.links.columns)

	def test_post_stitch_duplicate_audit_rows_are_not_quadratically_duplicated(self):
		# Two independent pairs of alternating observations separated by ~42 km
		# (above first_pass_max_speed_kmh=25 for a 1 h jump, but within
		# duplicate_complementary_median_distance_km=60). With pre-stitch
		# complementary collapse disabled, both pairs resolve post-stitch.
		rows = []
		for pair_idx, (base_lon, base_lat) in enumerate(((80.0, 15.0), (90.0, 18.0))):
			for frame in range(0, 24, 2):
				rows.append(candidate(frame, base_lon + 0.03 * frame, base_lat, uid=f"p{pair_idx}-l-{frame}"))
			for frame in range(1, 24, 2):
				rows.append(candidate(frame, base_lon + 0.4 + 0.03 * frame, base_lat, uid=f"p{pair_idx}-r-{frame}"))
		params = test_params(
			max_translation_speed_ms=7.0,
			duplicate_complementary_enabled=True,
			duplicate_complementary_pre_stitch_enabled=False,
			min_duration_hours=6.0,
			min_observed_support_hours=4.0,
		)
		result = link_candidate_dataframe(pd.DataFrame(rows), params, no_smoothing=True)
		post_rows = result.links[result.links["audit_stage"] == "post_stitch_duplicate_resolution"]
		# Exactly 2 duplicate pairs -> must have 2 audit rows, not 2*2=4.
		self.assertEqual(len(post_rows), 2)
		self.assertEqual(len(post_rows.drop_duplicates()), 2)


if __name__ == "__main__":
	unittest.main(verbosity=2)
