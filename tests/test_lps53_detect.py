#!/usr/bin/env python3
"""Synthetic regression tests for the v5.3 object-aware detector."""

from __future__ import annotations

import math
import unittest

import numpy as np
import pandas as pd

from lps._engine.lps53_detect import (
	CANDIDATE_COLUMNS,
	OUTPUT_COLUMNS,
	apply_pressure_level_validity,
	annular_steering,
	candidates_in_domain,
	compute_score_v53,
	heat_low_score_v53,
	object_candidates_for_frame,
	rolling_precip24,
	select_diverse_candidates,
	with_v53_defaults,
)
from lps._engine.lps52_common import (
	expected_hourly_month_index,
	validate_hourly_month_inputs,
	validate_hourly_month_time_axis,
)


def gaussian(lats: np.ndarray, lons: np.ndarray, lon0: float, lat0: float, sigma: float, amplitude: float = 1.0) -> np.ndarray:
	lon2, lat2 = np.meshgrid(lons, lats)
	return amplitude * np.exp(-((lon2 - lon0) ** 2 + (lat2 - lat0) ** 2) / (2.0 * sigma ** 2))


def object_params(**updates: float | int) -> dict[str, float | int]:
	base: dict[str, float | int] = {
		"seed_score_threshold": 0.55,
		"object_vort_floor": 0.25,
		"object_min_gridcells": 1,
		"object_centroid_blend": 0.65,
		"object_peak_min_separation_km": 80.0,
		"object_peak_min_prominence": 0.05,
		"candidate_tile_deg": 8.0,
		"max_candidates_per_tile": 0,
		"hard_max_candidates_per_time": 0,
		"max_candidates_per_time": 1,
		"candidate_domain_lon_min": 60.0,
		"candidate_domain_lon_max": 90.0,
		"candidate_domain_lat_min": 0.0,
		"candidate_domain_lat_max": 30.0,
	}
	base.update(updates)
	return with_v53_defaults(base)


class HourlyInputQATests(unittest.TestCase):
	def test_complete_leap_month_and_equivalent_utc_axis_pass(self) -> None:
		expected = expected_hourly_month_index("202002")
		aware = expected.tz_localize("UTC")
		validate_hourly_month_inputs("202002", expected, aware, expected)
		self.assertEqual(len(expected), 29 * 24)

	def test_missing_or_wrong_month_hours_fail_clearly(self) -> None:
		expected = expected_hourly_month_index("202107")
		with self.assertRaisesRegex(ValueError, r"vorticity.*missing 1 hour"):
			validate_hourly_month_time_axis(expected.delete(300), "202107", "vorticity")
		with self.assertRaisesRegex(ValueError, r"requested month 202107.*outside requested month"):
			validate_hourly_month_time_axis(expected + pd.Timedelta(days=31), "202107", "surface")

	def test_duplicate_and_nonmonotonic_axes_are_rejected_before_set_comparison(self) -> None:
		expected = expected_hourly_month_index("202108")
		duplicate = expected.insert(10, expected[10])
		with self.assertRaisesRegex(ValueError, "duplicate timestamp"):
			validate_hourly_month_time_axis(duplicate, "202108", "precipitation")
		reversed_pair = expected.to_numpy(copy=True)
		reversed_pair[[20, 21]] = reversed_pair[[21, 20]]
		with self.assertRaisesRegex(ValueError, "not strictly increasing"):
			validate_hourly_month_time_axis(reversed_pair, "202108", "surface")

	def test_only_exact_january_1940_precipitation_gap_is_allowed(self) -> None:
		expected = expected_hourly_month_index("194001")
		known_source = expected[7:]
		validate_hourly_month_time_axis(
			known_source,
			"194001",
			"precipitation",
			allow_known_194001_precip_gap=True,
		)
		with self.assertRaisesRegex(ValueError, "complete hourly coverage"):
			validate_hourly_month_time_axis(known_source, "194001", "vorticity")
		with self.assertRaisesRegex(ValueError, "only permitted exception"):
			validate_hourly_month_time_axis(
				expected.delete(8),
				"194001",
				"precipitation",
				allow_known_194001_precip_gap=True,
			)


class ObjectDetectionTests(unittest.TestCase):
	def test_v52_candidate_schema_is_a_strict_subset(self) -> None:
		self.assertTrue(set(CANDIDATE_COLUMNS).issubset(OUTPUT_COLUMNS))

	def test_distinct_nearby_objects_are_not_duplicate_suppressed(self) -> None:
		lats = np.arange(13.5, 16.51, 0.05)
		lons = np.arange(69.5, 73.01, 0.05)
		# The first two centres are about 140 km apart: v5.2's default 180-km
		# duplicate radius could suppress one, but their dynamical footprints
		# are disconnected and therefore represent distinct observations.
		dynamic = (
			gaussian(lats, lons, 70.2, 15.0, 0.13, 1.3)
			+ gaussian(lats, lons, 71.5, 15.0, 0.13, 1.1)
			+ gaussian(lats, lons, 72.5, 14.3, 0.14, 0.9)
		)
		score = 0.2 + 1.8 * dynamic
		p = object_params(max_candidates_per_time=1)
		objects = object_candidates_for_frame(score, dynamic, lats, lons, p)
		selected = select_diverse_candidates(objects, p)
		self.assertEqual(len(objects), 3)
		self.assertEqual(len(selected), 3, "legacy whole-domain max_candidates_per_time must not delete objects")

	def test_connected_centring_is_not_pulled_into_neighbouring_object(self) -> None:
		lats = np.arange(13.5, 16.51, 0.05)
		lons = np.arange(69.0, 73.01, 0.05)
		# An asymmetric connected object plus a stronger but disconnected
		# neighbour within the old broad centroid radius.
		left = gaussian(lats, lons, 70.0, 15.0, 0.18, 1.0) + gaussian(lats, lons, 70.32, 15.08, 0.20, 0.62)
		right = gaussian(lats, lons, 72.1, 15.0, 0.16, 1.8)
		dynamic = left + right
		score = 0.2 + 1.7 * dynamic
		p = object_params(object_vort_floor=0.24)
		objects = object_candidates_for_frame(score, dynamic, lats, lons, p)
		self.assertEqual(len(objects), 2)
		left_obj = min(objects, key=lambda item: item["object_peak_lon"])
		self.assertLess(left_obj["object_centroid_lon"], 70.5)
		self.assertLessEqual(left_obj["object_bbox_lon_min"], left_obj["lon"])
		self.assertGreaterEqual(left_obj["object_bbox_lon_max"], left_obj["lon"])
		self.assertEqual(left_obj["centre_inside_object"], 1)

	def test_connected_trough_with_two_peaks_is_partitioned(self) -> None:
		lats = np.arange(13.5, 16.51, 0.05)
		lons = np.arange(69.0, 73.01, 0.05)
		lon2, lat2 = np.meshgrid(lons, lats)
		ridge = 0.31 * np.exp(-((lat2 - 15.0) ** 2) / (2.0 * 0.24 ** 2))
		dynamic = ridge + gaussian(lats, lons, 70.0, 15.0, 0.17, 1.0) + gaussian(lats, lons, 72.0, 15.0, 0.17, 0.95)
		score = 0.2 + 1.8 * dynamic
		p = object_params(object_vort_floor=0.25, object_peak_min_separation_km=100.0)
		objects = object_candidates_for_frame(score, dynamic, lats, lons, p)
		self.assertEqual(len(objects), 2)
		self.assertEqual(len({item["parent_object_id_frame"] for item in objects}), 1)
		self.assertEqual(sorted(item["object_peak_number"] for item in objects), [1, 2])
		self.assertLess(objects[0]["object_equivalent_radius_km"], 250.0)

	def test_single_peak_connected_object_is_not_split(self) -> None:
		lats = np.arange(13.5, 16.51, 0.05)
		lons = np.arange(69.0, 73.01, 0.05)
		dynamic = gaussian(lats, lons, 71.0, 15.0, 0.55, 1.2)
		score = 0.2 + 1.8 * dynamic
		objects = object_candidates_for_frame(score, dynamic, lats, lons, object_params(object_vort_floor=0.25))
		self.assertEqual(len(objects), 1)
		self.assertEqual(objects[0]["object_peak_count"], 1)

	def test_hard_safety_cap_round_robins_across_tiles(self) -> None:
		objects = [
			{"lon": 61.0, "lat": 10.0, "object_score_max": 9.0},
			{"lon": 61.2, "lat": 10.1, "object_score_max": 8.8},
			{"lon": 70.0, "lat": 10.0, "object_score_max": 8.0},
			{"lon": 80.0, "lat": 10.0, "object_score_max": 7.0},
		]
		p = object_params(candidate_tile_deg=5.0, hard_max_candidates_per_time=2)
		selected = select_diverse_candidates(objects, p)
		self.assertEqual(len(selected), 2)
		self.assertEqual(len({item["candidate_tile"] for item in selected}), 2)

	def test_candidate_domain_is_applied_before_the_safety_cap(self) -> None:
		objects = [
			{"lon": 130.0, "lat": 15.0, "object_score_max": 20.0},
			{"lon": 140.0, "lat": 15.0, "object_score_max": 19.0},
			{"lon": 70.0, "lat": 15.0, "object_score_max": 2.0},
			{"lon": 80.0, "lat": 15.0, "object_score_max": 1.8},
		]
		p = object_params(hard_max_candidates_per_time=2)
		eligible = candidates_in_domain(objects, p)
		selected = select_diverse_candidates(objects, p)
		self.assertEqual([item["lon"] for item in eligible], [70.0, 80.0])
		self.assertEqual({item["lon"] for item in selected}, {70.0, 80.0})

	def test_bad_candidate_domain_is_rejected(self) -> None:
		p = object_params(candidate_domain_lon_min=90.0, candidate_domain_lon_max=60.0)
		with self.assertRaisesRegex(ValueError, "candidate domain bounds must be ordered"):
			candidates_in_domain([], p)


class SteeringTests(unittest.TestCase):
	def setUp(self) -> None:
		self.lats = np.arange(10.0, 20.01, 0.25)
		self.lons = np.arange(70.0, 80.01, 0.25)
		self.p = with_v53_defaults({
			"steering_annulus_inner_km": 100.0,
			"steering_annulus_outer_km": 300.0,
			"steering_min_points_per_level": 5,
		})

	def test_missing_steering_remains_nan_not_zero(self) -> None:
		result = annular_steering({}, 0, self.lats, self.lons, 75.0, 15.0, self.p)
		self.assertEqual(result["steering_is_missing"], 1)
		self.assertTrue(math.isnan(result["steering_u_ms"]))
		self.assertTrue(math.isnan(result["steering_v_ms"]))

		shape = (1, len(self.lats), len(self.lons))
		arrays = {
			"u850": np.full(shape, np.nan, dtype=np.float32),
			"v850": np.full(shape, np.nan, dtype=np.float32),
			"valid_850": np.ones(shape, dtype=np.uint8),
		}
		result = annular_steering(arrays, 0, self.lats, self.lons, 75.0, 15.0, self.p)
		self.assertEqual(result["steering_is_missing"], 1)
		self.assertTrue(math.isnan(result["steering_u_ms"]))

	def test_uniform_annular_flow_is_recovered_with_level_renormalisation(self) -> None:
		shape = (1, len(self.lats), len(self.lons))
		arrays = {
			"u700": np.full(shape, 5.0, dtype=np.float32),
			"v700": np.full(shape, -2.0, dtype=np.float32),
			"valid_700": np.ones(shape, dtype=np.uint8),
		}
		result = annular_steering(arrays, 0, self.lats, self.lons, 75.0, 15.0, self.p)
		self.assertEqual(result["steering_is_missing"], 0)
		self.assertEqual(result["steering_valid_levels"], 1)
		self.assertAlmostEqual(result["steering_u_ms"], 5.0, places=6)
		self.assertAlmostEqual(result["steering_v_ms"], -2.0, places=6)


class ScoreAvailabilityTests(unittest.TestCase):
	def test_estimated_surface_pressure_masks_below_ground_levels(self) -> None:
		shape = (1, 1, 2)
		arrays = {
			"vo850": np.ones(shape, dtype=np.float32),
			"vo700": np.ones(shape, dtype=np.float32),
			"vo500": np.ones(shape, dtype=np.float32),
			"sp_estimate_hpa": np.asarray([[[1013.0, 844.0]]], dtype=np.float32),
		}
		apply_pressure_level_validity(arrays, with_v53_defaults({
			"use_estimated_surface_pressure_for_level_validity": True,
		}))
		self.assertEqual(arrays["valid_850"].tolist(), [[[1, 0]]])
		self.assertEqual(arrays["valid_700"].tolist(), [[[1, 1]]])
		self.assertTrue(np.isnan(arrays["vo850"][0, 0, 1]))
		self.assertTrue(np.isfinite(arrays["vo700"][0, 0, 1]))

	def test_estimated_surface_pressure_is_non_destructive_by_default(self) -> None:
		shape = (1, 1, 2)
		arrays = {
			"vo850": np.ones(shape, dtype=np.float32),
			"vo700": np.ones(shape, dtype=np.float32),
			"vo500": np.ones(shape, dtype=np.float32),
			"sp_estimate_hpa": np.asarray([[[1013.0, 844.0]]], dtype=np.float32),
		}
		apply_pressure_level_validity(arrays, with_v53_defaults({}))
		self.assertEqual(arrays["valid_850"].tolist(), [[[1, 1]]])
		self.assertTrue(np.isfinite(arrays["vo850"]).all())

	def test_optional_score_weights_are_renormalised_and_audited(self) -> None:
		lats = np.linspace(10.0, 20.0, 31)
		lons = np.linspace(75.0, 85.0, 31)
		vortex = gaussian(lats, lons, 80.0, 15.0, 1.0, amplitude=2.0)[None, :, :]
		low = (1008.0 - gaussian(lats, lons, 80.0, 15.0, 1.4, amplitude=5.0))[None, :, :]
		shape = vortex.shape
		arrays = {
			"vort_core": vortex.astype(np.float32),
			"msl_hpa": low.astype(np.float32),
			"vo700": np.full(shape, np.nan, dtype=np.float32),
			"vo500": np.full(shape, np.nan, dtype=np.float32),
			"prcp_24h": np.full(shape, np.nan, dtype=np.float32),
			"prcp_24h_count_grid": np.zeros(shape, dtype=np.uint8),
		}
		params = with_v53_defaults({
			"vort_scale": 0.65,
			"pressure_scale": 1.8,
			"deep_scale": 0.9,
			"q700_offset_gkg": 3.0,
			"q700_scale_gkg": 5.0,
			"rh700_offset_pct": 35.0,
			"rh700_scale_pct": 35.0,
			"precip_scale_mm": 18.0,
			"weight_pressure": 0.30,
			"weight_deep": 0.18,
			"weight_moist": 0.16,
			"weight_precip": 0.08,
		})
		score = compute_score_v53(arrays, lats, lons, params)
		centre = (0, len(lats) // 2, len(lons) // 2)
		self.assertTrue(np.isfinite(score[centre]))
		self.assertAlmostEqual(float(arrays["score_available_weight_fraction"][centre]), 0.30 / 0.72, places=5)
		self.assertAlmostEqual(float(arrays["score_optional_weight_renormalisation"][centre]), 0.72 / 0.30, places=5)


class PrecipitationTests(unittest.TestCase):
	def test_month_start_without_history_is_missing_not_dry(self) -> None:
		current = np.ones((24, 2, 2), dtype=np.float32)
		pr24, counts = rolling_precip24(current, None, min_valid_hours=24)
		self.assertEqual(int(counts[0, 0, 0]), 1)
		self.assertTrue(np.isnan(pr24[0, 0, 0]))
		self.assertEqual(int(counts[-1, 0, 0]), 24)
		self.assertAlmostEqual(float(pr24[-1, 0, 0]), 24.0)

	def test_previous_month_halo_makes_first_window_complete(self) -> None:
		current = np.ones((2, 2, 2), dtype=np.float32)
		history = np.ones((23, 2, 2), dtype=np.float32)
		pr24, counts = rolling_precip24(current, history, min_valid_hours=24)
		self.assertEqual(int(counts[0, 0, 0]), 24)
		self.assertAlmostEqual(float(pr24[0, 0, 0]), 24.0)

	def test_incomplete_window_cannot_trigger_dry_heat_low_evidence(self) -> None:
		p = with_v53_defaults({
			"heat_lon_min": 60.0,
			"heat_lon_max": 73.0,
			"heat_lat_min": 22.0,
			"heat_lat_max": 34.5,
		})
		base = {
			"lon": 68.0,
			"lat": 27.0,
			"q700_mean_gkg": 4.0,
			"rh700_mean_pct": np.nan,
			"precip_24hr": 0.0,
			"mean_vort_500": 0.1,
			"mean_vort_700": 0.2,
			"t850_inner_minus_annulus_k": 2.0,
		}
		complete = dict(base, precip_24hr_valid_hours=24)
		incomplete = dict(base, precip_24hr_valid_hours=3)
		complete_score, complete_fraction = heat_low_score_v53(complete, p)
		incomplete_score, incomplete_fraction = heat_low_score_v53(incomplete, p)
		self.assertGreater(complete_score, incomplete_score)
		self.assertGreater(complete_fraction, incomplete_fraction)


if __name__ == "__main__":
	unittest.main()
