#!/usr/bin/env python3
"""Probabilistic v5.3 linker for South Asian low-pressure systems.

The linker accepts both v5.2 point-candidate CSVs and the object-aware v5.3
candidate schema.  It deliberately separates permissive observation retention
from final track acceptance.  Association is performed in three stages:

1. conservative forward probabilistic tracklets with an augmented Hungarian
   assignment containing explicit miss and birth alternatives;
2. conservative consolidation of overlapping lobe/duplicate tracklets;
3. a sparse, global maximum-benefit path-cover solve for non-overlapping
   tracklets, followed by a second duplicate check.

Every retained association is auditable.  Final acceptance uses elapsed
duration, cadence-aware observed and mature support, and occupancy; a row count
is never labelled as a number of hours.
"""

from __future__ import annotations

import argparse
import glob
import heapq
import json
import math
import os
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

REF_TIME = pd.Timestamp("1940-01-01T00:00:00")
BIG_COST = 1.0e12


# Keep the linker lightweight: unlike the detector, association does not need
# xarray.  The v5.2 common module imports xarray at module import time, so the
# small compatibility subset required here is intentionally local.
GRADE_LABELS = {
	0: "unclassified",
	1: "low",
	2: "depression",
	3: "deep_depression",
	4: "cyclonic_storm",
	5: "severe_cyclonic_storm",
	6: "very_severe_to_extremely_severe_cyclonic_storm",
	7: "super_cyclonic_storm",
}


DEFAULT_PARAMS: dict[str, Any] = {
	"detect": {
		"mature_score_threshold": 1.05,
		"mature_vort_threshold": 12.0,
		"mature_pressure_deficit_hpa": 10.0,
		"heat_low_score_threshold": 0.68,
	},
	"link": {
		"min_total_hours": 36,
		"min_mature_hours": 24,
		"domain_lon_min": 65.0,
		"domain_lon_max": 100.0,
		"domain_lat_min": 0.0,
		"domain_lat_max": 32.0,
		"category_persistence_hours": 6,
	},
	"smooth": {
		"accel_sigma_kmh2": 8.0,
		"obs_sigma_min_km": 12.0,
		"obs_sigma_max_km": 95.0,
		"obs_sigma_base_km": 42.0,
		"obs_heat_low_penalty_km": 15.0,
	},
}


def deep_update(base: dict[str, Any], extra: Mapping[str, Any]) -> dict[str, Any]:
	out = _copy_json(base)
	for key, value in extra.items():
		if isinstance(value, Mapping) and isinstance(out.get(key), dict):
			out[key] = deep_update(out[key], value)
		else:
			out[key] = value
	return out


def _wind_category(wind_ms: float) -> int:
	if not np.isfinite(wind_ms):
		return 0
	knots = wind_ms / 0.514444
	for threshold, category in ((17, 1), (28, 2), (34, 3), (48, 4), (64, 5), (120, 6)):
		if knots < threshold:
			return category
	return 7


def _pressure_category(deficit_hpa: float) -> int:
	if not np.isfinite(deficit_hpa) or deficit_hpa < 2:
		return 0
	for threshold, category in ((4, 1), (6, 2), (8, 3), (12, 4), (16, 5), (24, 6)):
		if deficit_hpa < threshold:
			return category
	return 7


def imd_category(wind_ms: float, pressure_deficit_hpa: float, over_land: int | float = -1) -> int:
	wind = _wind_category(float(wind_ms))
	pressure = _pressure_category(float(pressure_deficit_hpa))
	if over_land == 1 and pressure >= 4 and wind < 3:
		pressure = 3
	return int(max(wind, pressure if over_land == 1 else 0))


def persistent_category(
	raw: Sequence[Any],
	hours: int,
	frames: Sequence[Any] | None = None,
	*,
	nominal_cadence_hours: float = 1.0,
) -> np.ndarray:
	raw_array = pd.to_numeric(pd.Series(raw), errors="coerce").fillna(0).to_numpy(dtype=int)
	if hours <= 1 or len(raw_array) == 0:
		return raw_array
	frame_array = np.arange(len(raw_array), dtype=float) if frames is None else pd.to_numeric(pd.Series(frames), errors="coerce").to_numpy(float)
	if len(frame_array) != len(raw_array) or not np.isfinite(frame_array).all():
		raise ValueError("persistent category frames must be finite and match raw categories")
	cadence = float(nominal_cadence_hours)
	if cadence <= 0:
		raise ValueError("nominal category cadence must be positive")
	out = raw_array.copy()
	for category in range(7, 1, -1):
		mask = raw_array >= category
		start: int | None = None
		for index in range(len(mask) + 1):
			value = bool(mask[index]) if index < len(mask) else False
			continuation = (
				value
				and start is not None
				and index > start
				and frame_array[index] - frame_array[index - 1] <= 1.5 * cadence
			)
			if value and start is None:
				start = index
			elif value and not continuation:
				support = frame_array[index - 1] - frame_array[start] + cadence
				if support < hours:
					out[start:index] = np.minimum(out[start:index], category - 1)
				start = index
			elif not value and start is not None:
				support = frame_array[index - 1] - frame_array[start] + cadence
				if support < hours:
					out[start:index] = np.minimum(out[start:index], category - 1)
				start = None
	return out


LPS53_DEFAULT: dict[str, Any] = {
	"linker_version": "5.3",
	"nominal_cadence_hours": 1.0,
	"first_pass_max_miss_hours": 4.0,
	"motion_window_observations": 8,
	"steering_blend": 0.24,
	"steering_disagreement_scale_kmh": 45.0,
	"max_translation_speed_ms": 28.0,
	"observation_sigma_base_km": 38.0,
	"observation_sigma_min_km": 10.0,
	"observation_sigma_max_km": 110.0,
	"process_sigma_km_per_h32": 5.5,
	"velocity_sigma_default_kmh": 18.0,
	"gate_sigma": 3.2,
	"gate_min_km": 70.0,
	"gate_max_km": 380.0,
	"transition_max_cost": 9.0,
	"miss_cost_base": 2.6,
	"miss_cost_per_hour": 0.38,
	"birth_cost_base": 2.8,
	"birth_quality_reward": 0.20,
	"tentative_birth_min_quality_z": -4.0,
	"position_weight": 0.70,
	"heading_weight": 0.65,
	"speed_weight": 0.25,
	# Optional soft penalties for short-step lobe hopping.  They are disabled in
	# the default configuration so historical parameter files remain bitwise
	# reproducible.  Unlike the liberal hard translation gate, these terms can
	# prefer a coherent candidate without making a weak candidate unrecoverable.
	"short_step_speed_weight": 0.0,
	"short_step_speed_threshold_ms": 20.0,
	"short_step_speed_scale_ms": 5.0,
	"short_step_acceleration_weight": 0.0,
	"short_step_acceleration_free_kmh_per_h": 20.0,
	"short_step_acceleration_scale_kmh_per_h": 40.0,
	"short_step_acceleration_max_interval_hours": 3.0,
	"feature_weight": 0.55,
	"gap_weight": 0.30,
	"feature_names": [
		"centre_score",
		"pressure_deficit_hpa",
		"max_vort_smoothed",
		"max_wind",
		"heat_low_score",
	],
	"feature_weights": [0.18, 0.25, 0.25, 0.17, 0.15],
	"feature_fallback_scales": [1.0, 4.0, 5.0, 5.0, 0.30],
	"stitch_max_gap_hours": 36.0,
	# Optional stitch-only cap.  ``None`` preserves the liberal first-pass cap.
	"stitch_max_translation_speed_ms": None,
	"stitch_gate_sigma": 3.0,
	"stitch_gate_max_km": 700.0,
	"stitch_link_reward": 5.2,
	"stitch_min_benefit": 0.15,
	# Optional abstention gate for locally ambiguous stitch choices.  Zero keeps
	# the v5.3 matching behaviour exactly; positive values require a candidate
	# edge to beat every edge sharing its source or target by this benefit margin.
	"stitch_min_ambiguity_margin": 0.0,
	"stitch_position_weight": 0.72,
	"stitch_heading_weight": 0.72,
	"stitch_max_heading_difference_deg": 105.0,
	"stitch_speed_weight": 0.35,
	"stitch_feature_weight": 0.58,
	"stitch_gap_cost_per_hour": 0.075,
	"stitch_support_bonus_max": 0.45,
	# Optional ownership-aware bridge test.  The legacy bridge fraction remains
	# available for reproducibility, while the exclusive fraction omits support
	# already explained by another sufficiently persistent track group.
	"stitch_bridge_competitor_min_observations": 6,
	"stitch_bridge_competitor_min_span_hours": 6.0,
	"stitch_bridge_exclusive_min_fraction": 0.0,
	"stitch_bridge_competing_min_fraction": 2.0,
	"audit_rejected_stitch_edges": False,
	"duplicate_min_shared_observations": 6,
	"duplicate_min_overlap_hours": 8.0,
	"duplicate_min_overlap_fraction": 0.25,
	"duplicate_median_distance_km": 115.0,
	"duplicate_same_object_median_distance_km": 210.0,
	"duplicate_p90_distance_km": 240.0,
	"duplicate_max_heading_difference_deg": 55.0,
	"duplicate_max_feature_distance": 1.20,
	# Disabled by default so old parameter files reproduce exactly.  v5.4.2
	# enables this conservative fallback for near-identical tracks which
	# alternate possession of the only detected centre.
	"duplicate_complementary_enabled": False,
	# Complementary duplicates can be resolved after global stitching without
	# changing the stitch graph of a much longer coherent system.  Historical
	# behaviour is preserved by default; v5.4.2 production disables only the
	# pre-stitch complementary pass.
	"duplicate_complementary_pre_stitch_enabled": True,
	"duplicate_complementary_max_interp_gap_hours": 6.0,
	"duplicate_complementary_min_comparisons": 8,
	"duplicate_complementary_min_fraction": 0.50,
	"duplicate_complementary_median_distance_km": 60.0,
	"duplicate_complementary_p90_distance_km": 120.0,
	"duplicate_beam_width": 24,
	"duplicate_node_quality_weight": 0.12,
	"duplicate_transition_weight": 0.80,
	"audit_rejected_duplicate_pairs": False,
	"emit_posterior_gap_rows": True,
	"posterior_max_gap_hours": 24.0,
	"posterior_process_sigma_km_per_sqrt_hour": 18.0,
	"min_duration_hours": 24.0,
	"min_observed_support_hours": 18.0,
	"min_mature_support_hours": 6.0,
	"min_occupancy_fraction": 0.25,
	"domain_lon_min": 65.0,
	"domain_lon_max": 100.0,
	"domain_lat_min": 0.0,
	"domain_lat_max": 32.0,
	"category_persistence_hours": 6,
}


LIGHT_COLUMNS = {
	"candidate_id",
	"candidate_uid",
	"time",
	"frame",
	"year",
	"month",
	"day",
	"hour",
	"lon",
	"lat",
	"centre_score",
	"candidate_quality",
	"heat_low_score",
	"pressure_deficit_hpa",
	"max_vort_smoothed",
	"max_wind",
	"imd_category_raw",
	"precip_24hr",
	"mean_vort_500",
	"steering_u_ms",
	"steering_v_ms",
	"steering_spread_ms",
	"steering_is_missing",
	"centre_sigma_major_km",
	"centre_sigma_minor_km",
	"object_id_frame",
	"parent_object_id_frame",
	"is_mature_detection",
	"is_seed_detection",
	"is_heat_low_like",
}


EMPTY_ACCEPTED_COLUMNS = [
	"track_id", "time", "frame", "lon", "lat", "lon_detected", "lat_detected", "lon_smooth", "lat_smooth",
	"position_source", "position_sigma_km", "life_stage", "is_mature_detection", "candidate_uid",
	"track_duration_hours", "track_observed_support_hours", "track_mature_support_hours", "track_occupancy_fraction",
]
EMPTY_REJECTED_COLUMNS = ["candidate_uid", "time", "frame", "lon", "lat", "reject_reason"]
LINK_AUDIT_COLUMNS = [
	"audit_stage", "link_type", "source_group_id", "target_group_id", "source_tracklet_id", "target_tracklet_id",
	"source_candidate_uid", "target_candidate_uid", "source_time", "target_time",
	"source_frame", "target_frame", "source_lon", "source_lat", "target_lon", "target_lat",
	"gap_hours", "cost", "benefit",
	"residual_km", "forward_residual_km", "backward_residual_km", "gate_km", "position_cost", "heading_cost",
	"speed_cost", "short_step_speed_cost", "short_step_acceleration_cost",
	"acceleration_kmh_per_h", "feature_cost", "gap_cost", "heading_difference_deg", "bridge_support_fraction",
	"bridge_support_median_distance_km", "bridge_support_exclusive_fraction",
	"bridge_support_exclusive_median_distance_km", "bridge_support_competing_fraction",
	"bridge_support_competing_group_count", "merge_split_ambiguous",
	"ambiguity_margin", "selected", "reason",
]


def _copy_json(value: Any) -> Any:
	return json.loads(json.dumps(value))


def load_lps53_params(path: str | None = None) -> dict[str, Any]:
	"""Load legacy parameters plus the v5.3 linking section.

	A v5.2-only parameter file remains valid.  Legacy acceptance/domain values
	are used only when the supplied JSON does not explicitly define the
	corresponding ``link53`` key.
	"""
	base = _copy_json(DEFAULT_PARAMS)
	base["link53"] = _copy_json(LPS53_DEFAULT)
	user: dict[str, Any] = {}
	if path:
		with open(path) as handle:
			user = json.load(handle)
		base = deep_update(base, user)
	explicit = set(user.get("link53", {}))
	legacy = base.get("link", {})
	link53 = base["link53"]
	legacy_map = {
		"min_observed_support_hours": "min_total_hours",
		"min_mature_support_hours": "min_mature_hours",
		"domain_lon_min": "domain_lon_min",
		"domain_lon_max": "domain_lon_max",
		"domain_lat_min": "domain_lat_min",
		"domain_lat_max": "domain_lat_max",
		"category_persistence_hours": "category_persistence_hours",
	}
	for new_name, old_name in legacy_map.items():
		if new_name not in explicit and old_name in legacy:
			link53[new_name] = legacy[old_name]
	if "min_duration_hours" not in explicit and "min_total_hours" in legacy:
		link53["min_duration_hours"] = legacy["min_total_hours"]
	return base


def candidate_paths(candidate_glob: str, candidate_list: str | None = None) -> list[str]:
	if candidate_list:
		path = Path(candidate_list)
		if not path.exists():
			raise FileNotFoundError(f"candidate list not found: {path}")
		files = [line.strip() for line in path.read_text().splitlines() if line.strip() and not line.lstrip().startswith("#")]
	else:
		files = sorted(glob.glob(candidate_glob))
	if not files:
		raise FileNotFoundError("No candidate files selected")
	resolved = [str(Path(path).resolve()) for path in files]
	if len(set(resolved)) != len(resolved):
		raise ValueError("Candidate selection contains the same file more than once")
	missing = [path for path in resolved if not Path(path).exists()]
	if missing:
		raise FileNotFoundError(f"Candidate file(s) missing; first: {missing[:5]}")
	return resolved


def _read_candidate_file(path: str, light: bool) -> pd.DataFrame:
	if not light:
		return pd.read_csv(path)
	header = pd.read_csv(path, nrows=0).columns
	return pd.read_csv(path, usecols=[column for column in header if column in LIGHT_COLUMNS])


def read_candidates(
	files: Sequence[str],
	params: Mapping[str, Any],
	*,
	light: bool = False,
	verbose: bool = False,
) -> pd.DataFrame:
	parts: list[pd.DataFrame] = []
	for number, path in enumerate(files, start=1):
		part = _read_candidate_file(path, light)
		part["source_file"] = path
		part["source_row"] = np.arange(len(part), dtype=np.int64)
		parts.append(part)
		if verbose:
			print(f"LPS53 read {number}/{len(files)} rows={len(part):,} path={path}", flush=True)
	df = pd.concat(parts, ignore_index=True, sort=False)
	return prepare_candidate_dataframe(df, params)


def prepare_candidate_dataframe(df: pd.DataFrame, params: Mapping[str, Any]) -> pd.DataFrame:
	"""Normalise a v5.2/v5.3 candidate table without hard emission filtering."""
	out = df.copy()
	if "time" in out.columns:
		out["time"] = pd.to_datetime(out["time"], errors="coerce", utc=True).dt.tz_convert(None)
	elif {"year", "month", "day", "hour"}.issubset(out.columns):
		out["time"] = pd.to_datetime(out[["year", "month", "day", "hour"]], errors="coerce")
	else:
		raise KeyError("Candidates require time or year/month/day/hour")
	if "frame" not in out.columns:
		out["frame"] = ((out["time"] - REF_TIME).dt.total_seconds() / 3600.0).round()
	numeric = [
		"frame",
		"lon",
		"lat",
		"centre_score",
		"candidate_quality",
		"heat_low_score",
		"pressure_deficit_hpa",
		"max_vort_smoothed",
		"max_wind",
		"steering_u_ms",
		"steering_v_ms",
		"steering_spread_ms",
		"centre_sigma_major_km",
		"centre_sigma_minor_km",
	]
	for column in numeric:
		if column not in out.columns:
			out[column] = np.nan
		out[column] = pd.to_numeric(out[column], errors="coerce")
	out = out.dropna(subset=["time", "frame", "lon", "lat"]).copy()
	out["frame"] = out["frame"].round().astype(np.int64)
	for column in ("centre_score", "heat_low_score", "pressure_deficit_hpa", "max_vort_smoothed", "max_wind"):
		out[column] = out[column].astype(float)
	if out["candidate_quality"].isna().any():
		quality = (
			0.55 * out["centre_score"].fillna(0.0)
			+ 0.25 * out["pressure_deficit_hpa"].fillna(0.0)
			+ 0.20 * out["max_vort_smoothed"].fillna(0.0)
			- 0.75 * out["heat_low_score"].fillna(0.0)
		)
		out["candidate_quality"] = out["candidate_quality"].fillna(quality)
	detect = params.get("detect", DEFAULT_PARAMS["detect"])
	if "is_heat_low_like" not in out.columns:
		out["is_heat_low_like"] = (out["heat_low_score"].fillna(0.0) >= float(detect["heat_low_score_threshold"])).astype(np.int8)
	else:
		out["is_heat_low_like"] = pd.to_numeric(out["is_heat_low_like"], errors="coerce").fillna(0).astype(np.int8)
	if "is_mature_detection" not in out.columns:
		out["is_mature_detection"] = (
			(out["centre_score"].fillna(-np.inf) >= float(detect["mature_score_threshold"]))
			& (out["max_vort_smoothed"].fillna(-np.inf) >= float(detect["mature_vort_threshold"]))
			& (out["pressure_deficit_hpa"].fillna(-np.inf) >= float(detect["mature_pressure_deficit_hpa"]))
			& (out["is_heat_low_like"] == 0)
		).astype(np.int8)
	else:
		out["is_mature_detection"] = pd.to_numeric(out["is_mature_detection"], errors="coerce").fillna(0).astype(np.int8)
	out["is_seed_detection"] = (1 - out["is_mature_detection"]).astype(np.int8)
	if "candidate_uid" not in out.columns:
		source = out.get("source_file", pd.Series("memory", index=out.index)).astype(str)
		source_row = out.get("source_row", pd.Series(out.index, index=out.index)).astype(str)
		out["candidate_uid"] = source + ":" + source_row
	else:
		out["candidate_uid"] = out["candidate_uid"].astype(str)
	# Duplicate provenance is an input error, not something to hide by silently
	# dropping a possible parallel identity. Spatially distinct candidates in the
	# same frame are intentionally retained.
	out = out.sort_values(["frame", "candidate_quality", "candidate_uid"], ascending=[True, False, True])
	if out["candidate_uid"].duplicated().any():
		examples = out.loc[out["candidate_uid"].duplicated(keep=False), "candidate_uid"].head(5).tolist()
		raise ValueError(f"candidate_uid is not globally unique; examples: {examples}")
	out["_lon_round"] = out["lon"].round(5)
	out["_lat_round"] = out["lat"].round(5)
	out = out.drop_duplicates(["frame", "_lon_round", "_lat_round"], keep="first")
	out = out.drop(columns=["_lon_round", "_lat_round"]).reset_index(drop=True)
	out["row_id"] = np.arange(len(out), dtype=np.int64)
	return out


def _robust_centre_scale(values: np.ndarray, fallback: float) -> tuple[float, float]:
	finite = values[np.isfinite(values)]
	if finite.size == 0:
		return 0.0, float(fallback)
	centre = float(np.nanmedian(finite))
	mad = float(1.4826 * np.nanmedian(np.abs(finite - centre)))
	q25, q75 = np.nanpercentile(finite, [25.0, 75.0])
	iqr_scale = float((q75 - q25) / 1.349)
	# ``fallback`` is a physically meaningful minimum scale, not merely an
	# emergency value.  A quiet calibration slice must not make tiny numerical
	# differences dominate association.
	scale = max(mad, iqr_scale, float(fallback))
	if not np.isfinite(scale) or scale <= 0:
		scale = float(fallback)
	return centre, scale


@dataclass
class CandidateArrays:
	df: pd.DataFrame
	lon: np.ndarray
	lat: np.ndarray
	frame: np.ndarray
	quality: np.ndarray
	quality_z: np.ndarray
	mature: np.ndarray
	steer_u: np.ndarray
	steer_v: np.ndarray
	steer_spread: np.ndarray
	obs_sigma: np.ndarray
	features: np.ndarray
	feature_centres: np.ndarray
	feature_scales: np.ndarray
	feature_weights: np.ndarray
	parent_object: np.ndarray
	by_frame: list[tuple[int, np.ndarray]]
	by_frame_map: dict[int, np.ndarray]

	@classmethod
	def from_df(cls, df: pd.DataFrame, config: Mapping[str, Any]) -> "CandidateArrays":
		frames = df["frame"].to_numpy(np.int64)
		unique, starts, counts = np.unique(frames, return_index=True, return_counts=True)
		by_frame = [(int(frame), np.arange(start, start + count, dtype=np.int64)) for frame, start, count in zip(unique, starts, counts)]
		quality = pd.to_numeric(df["candidate_quality"], errors="coerce").to_numpy(float)
		qcentre, qscale = _robust_centre_scale(quality, 2.0)
		quality_z = np.clip((np.nan_to_num(quality, nan=qcentre) - qcentre) / qscale, -4.0, 4.0)
		feature_names = list(config["feature_names"])
		fallback = np.asarray(config["feature_fallback_scales"], dtype=float)
		features = np.column_stack([
			pd.to_numeric(df.get(name, pd.Series(np.nan, index=df.index)), errors="coerce").to_numpy(float)
			for name in feature_names
		])
		centres = np.empty(len(feature_names), dtype=float)
		scales = np.empty(len(feature_names), dtype=float)
		for k in range(len(feature_names)):
			centres[k], scales[k] = _robust_centre_scale(features[:, k], fallback[k])
		major = pd.to_numeric(df.get("centre_sigma_major_km", pd.Series(np.nan, index=df.index)), errors="coerce").to_numpy(float)
		minor = pd.to_numeric(df.get("centre_sigma_minor_km", pd.Series(np.nan, index=df.index)), errors="coerce").to_numpy(float)
		score = pd.to_numeric(df["centre_score"], errors="coerce").to_numpy(float)
		fallback_sigma = float(config["observation_sigma_base_km"]) / np.sqrt(np.maximum(np.nan_to_num(score, nan=0.25), 0.25))
		object_sigma = np.sqrt(np.maximum(major, 0.0) * np.maximum(minor, 0.0))
		obs_sigma = np.where(np.isfinite(object_sigma) & (object_sigma > 0.0), object_sigma, fallback_sigma)
		obs_sigma = np.clip(obs_sigma, float(config["observation_sigma_min_km"]), float(config["observation_sigma_max_km"]))
		parent_raw = df.get("parent_object_id_frame", pd.Series("", index=df.index))
		parent_object = np.asarray([
			f"{int(frame)}:{value}" if pd.notna(value) and str(value) not in ("", "nan", "None") else ""
			for frame, value in zip(frames, parent_raw)
		], dtype=object)
		return cls(
			df=df,
			lon=df["lon"].to_numpy(float),
			lat=df["lat"].to_numpy(float),
			frame=frames,
			quality=quality,
			quality_z=quality_z,
			mature=df["is_mature_detection"].to_numpy(np.int8),
			steer_u=pd.to_numeric(df["steering_u_ms"], errors="coerce").to_numpy(float),
			steer_v=pd.to_numeric(df["steering_v_ms"], errors="coerce").to_numpy(float),
			steer_spread=pd.to_numeric(df["steering_spread_ms"], errors="coerce").to_numpy(float),
			obs_sigma=obs_sigma,
			features=features,
			feature_centres=centres,
			feature_scales=scales,
			feature_weights=np.asarray(config["feature_weights"], dtype=float),
			parent_object=parent_object,
			by_frame=by_frame,
			by_frame_map={frame: indices for frame, indices in by_frame},
		)


@dataclass
class MotionEstimate:
	u_kmh: float
	v_kmh: float
	sigma_kmh: float
	reliable: bool
	steering_weight: float


@dataclass
class Prediction:
	lon: float
	lat: float
	sigma_km: float
	u_kmh: float
	v_kmh: float
	reliable_velocity: bool
	steering_weight: float


@dataclass
class Tracklet:
	tracklet_id: int
	indices: list[int]
	ever_mature: bool = False

	def first(self, ca: CandidateArrays) -> int:
		return min(self.indices, key=lambda index: int(ca.frame[index]))

	def last(self, ca: CandidateArrays) -> int:
		return max(self.indices, key=lambda index: int(ca.frame[index]))


@dataclass
class TrackGroup:
	group_id: int
	indices: list[int]
	member_tracklets: tuple[int, ...]
	stitch_count: int = 0
	duplicate_component_size: int = 1

	def first(self, ca: CandidateArrays) -> int:
		return min(self.indices, key=lambda index: int(ca.frame[index]))

	def last(self, ca: CandidateArrays) -> int:
		return max(self.indices, key=lambda index: int(ca.frame[index]))


@dataclass
class TransitionDiagnostic:
	valid: bool
	cost: float
	residual_km: float
	gate_km: float
	sigma_km: float
	position_cost: float
	heading_cost: float
	speed_cost: float
	feature_cost: float
	gap_cost: float
	dt_hours: float
	reason: str
	short_step_speed_cost: float = 0.0
	short_step_acceleration_cost: float = 0.0
	acceleration_kmh_per_h: float = np.nan


@dataclass
class StitchEdge:
	source: int
	target: int
	benefit: float
	cost: float
	gap_hours: float
	forward_residual_km: float
	backward_residual_km: float
	heading_difference_deg: float
	feature_cost: float
	bridge_support_fraction: float = np.nan
	bridge_support_median_distance_km: float = np.nan
	bridge_support_exclusive_fraction: float = np.nan
	bridge_support_exclusive_median_distance_km: float = np.nan
	bridge_support_competing_fraction: float = np.nan
	bridge_support_competing_group_count: int = 0
	merge_split_ambiguous: bool = False
	selected: bool = False
	ambiguity_margin: float = np.nan
	reason: str = "viable"


@dataclass
class LinkResult:
	accepted: pd.DataFrame
	rejected: pd.DataFrame
	links: pd.DataFrame
	summary: dict[str, Any]
	groups: list[TrackGroup] = field(default_factory=list)


def _delta_xy_km(lon0: float, lat0: float, lon1: float, lat1: float) -> tuple[float, float]:
	latm = 0.5 * (float(lat0) + float(lat1))
	x = (float(lon1) - float(lon0)) * 111.32 * math.cos(math.radians(latm))
	y = (float(lat1) - float(lat0)) * 110.57
	return x, y


def _distance_km(lon0: float, lat0: float, lon1: float, lat1: float) -> float:
	x, y = _delta_xy_km(lon0, lat0, lon1, lat1)
	return float(math.hypot(x, y))


def _advance(lon: float, lat: float, u_kmh: float, v_kmh: float, dt_hours: float) -> tuple[float, float]:
	lat_new = float(lat) + float(v_kmh) * float(dt_hours) / 110.57
	coslat = max(0.2, math.cos(math.radians(float(lat))))
	lon_new = float(lon) + float(u_kmh) * float(dt_hours) / (111.32 * coslat)
	return lon_new, lat_new


def _angle_difference_deg(u0: float, v0: float, u1: float, v1: float) -> float:
	if math.hypot(u0, v0) < 1.0e-6 or math.hypot(u1, v1) < 1.0e-6:
		return 0.0
	dot = u0 * u1 + v0 * v1
	cosine = np.clip(dot / (math.hypot(u0, v0) * math.hypot(u1, v1)), -1.0, 1.0)
	return float(math.degrees(math.acos(float(cosine))))


def _ordered_unique_indices(indices: Iterable[int], ca: CandidateArrays) -> list[int]:
	# If an upstream operation accidentally supplies two observations in a frame,
	# keep the higher-quality one deterministically.
	best: dict[int, int] = {}
	for index in indices:
		frame = int(ca.frame[index])
		current = best.get(frame)
		if current is None or ca.quality_z[index] > ca.quality_z[current]:
			best[frame] = int(index)
	return [best[frame] for frame in sorted(best)]


def estimate_motion(
	indices: Sequence[int],
	ca: CandidateArrays,
	config: Mapping[str, Any],
	*,
	tail: bool = True,
) -> MotionEstimate:
	ordered = _ordered_unique_indices(indices, ca)
	window = max(2, int(config["motion_window_observations"]) + 1)
	work = ordered[-window:] if tail else ordered[:window]
	velocities: list[tuple[float, float]] = []
	for left, right in zip(work[:-1], work[1:]):
		dt = float(ca.frame[right] - ca.frame[left])
		if dt <= 0:
			continue
		dx, dy = _delta_xy_km(ca.lon[left], ca.lat[left], ca.lon[right], ca.lat[right])
		u, v = dx / dt, dy / dt
		if math.hypot(u, v) <= float(config["max_translation_speed_ms"]) * 3.6 * 1.5:
			velocities.append((u, v))
	if velocities:
		arr = np.asarray(velocities, dtype=float)
		u_motion = float(np.nanmedian(arr[:, 0]))
		v_motion = float(np.nanmedian(arr[:, 1]))
		sigma_u = float(1.4826 * np.nanmedian(np.abs(arr[:, 0] - u_motion)))
		sigma_v = float(1.4826 * np.nanmedian(np.abs(arr[:, 1] - v_motion)))
		velocity_sigma = max(3.0, math.hypot(sigma_u, sigma_v))
		reliable = len(velocities) >= 2
	else:
		u_motion = v_motion = 0.0
		velocity_sigma = float(config["velocity_sigma_default_kmh"])
		reliable = False
	steering_indices = work[-3:] if tail else work[:3]
	su = ca.steer_u[steering_indices] * 3.6
	sv = ca.steer_v[steering_indices] * 3.6
	valid = np.isfinite(su) & np.isfinite(sv)
	if np.any(valid):
		u_steer = float(np.nanmedian(su[valid]))
		v_steer = float(np.nanmedian(sv[valid]))
		if velocities:
			disagreement = math.hypot(u_steer - u_motion, v_steer - v_motion)
			weight = float(config["steering_blend"]) * math.exp(-disagreement / float(config["steering_disagreement_scale_kmh"]))
		else:
			weight = min(0.85, max(0.35, 2.5 * float(config["steering_blend"])))
		u = (1.0 - weight) * u_motion + weight * u_steer
		v = (1.0 - weight) * v_motion + weight * v_steer
		spread = ca.steer_spread[steering_indices]
		if np.any(np.isfinite(spread)):
			velocity_sigma = math.hypot(velocity_sigma, float(np.nanmedian(spread[np.isfinite(spread)])) * 3.6 * weight)
	else:
		weight = 0.0
		u, v = u_motion, v_motion
	speed = math.hypot(u, v)
	cap = float(config["max_translation_speed_ms"]) * 3.6
	if speed > cap:
		u *= cap / speed
		v *= cap / speed
	return MotionEstimate(u, v, max(3.0, velocity_sigma), reliable, weight)


def predict_track(
	indices: Sequence[int],
	ca: CandidateArrays,
	target_frame: float,
	config: Mapping[str, Any],
	*,
	from_tail: bool = True,
) -> Prediction:
	ordered = _ordered_unique_indices(indices, ca)
	anchor = ordered[-1] if from_tail else ordered[0]
	dt = float(target_frame - ca.frame[anchor])
	motion = estimate_motion(ordered, ca, config, tail=from_tail)
	lon, lat = _advance(ca.lon[anchor], ca.lat[anchor], motion.u_kmh, motion.v_kmh, dt)
	process = float(config["process_sigma_km_per_h32"]) * abs(dt) ** 1.5
	velocity = motion.sigma_kmh * abs(dt)
	sigma = math.sqrt(float(ca.obs_sigma[anchor]) ** 2 + process ** 2 + velocity ** 2)
	return Prediction(lon, lat, sigma, motion.u_kmh, motion.v_kmh, motion.reliable, motion.steering_weight)


def _column_nanmedian(values: np.ndarray) -> np.ndarray:
	array = np.asarray(values, dtype=float)
	if array.ndim == 1:
		array = array[None, :]
	out = np.full(array.shape[1], np.nan, dtype=float)
	for column in range(array.shape[1]):
		finite = array[:, column][np.isfinite(array[:, column])]
		if finite.size:
			out[column] = float(np.median(finite))
	return out


def _feature_vector(indices: Sequence[int], ca: CandidateArrays, *, tail: bool, count: int = 4) -> np.ndarray:
	ordered = _ordered_unique_indices(indices, ca)
	work = ordered[-count:] if tail else ordered[:count]
	values = ca.features[work]
	return _column_nanmedian(values)


def _feature_distance(left: np.ndarray, right: np.ndarray, ca: CandidateArrays) -> float:
	valid = np.isfinite(left) & np.isfinite(right) & np.isfinite(ca.feature_scales) & (ca.feature_scales > 0)
	if not np.any(valid):
		return 0.0
	diff = np.clip(np.abs(left[valid] - right[valid]) / ca.feature_scales[valid], 0.0, 4.0)
	weights = ca.feature_weights[valid]
	return float(np.sum(weights * diff) / max(np.sum(weights), 1.0e-9))


def transition_diagnostic(
	track: Tracklet | TrackGroup,
	candidate_index: int,
	ca: CandidateArrays,
	config: Mapping[str, Any],
) -> TransitionDiagnostic:
	last = track.last(ca)
	dt = float(ca.frame[candidate_index] - ca.frame[last])
	if dt <= 0:
		return TransitionDiagnostic(False, np.inf, np.nan, np.nan, np.nan, 0, 0, 0, 0, 0, dt, "nonpositive_time")
	pred = predict_track(track.indices, ca, ca.frame[candidate_index], config, from_tail=True)
	residual = _distance_km(pred.lon, pred.lat, ca.lon[candidate_index], ca.lat[candidate_index])
	combined_sigma = math.sqrt(pred.sigma_km ** 2 + float(ca.obs_sigma[candidate_index]) ** 2)
	gate = float(np.clip(float(config["gate_sigma"]) * combined_sigma, float(config["gate_min_km"]), float(config["gate_max_km"])))
	direct_distance = _distance_km(ca.lon[last], ca.lat[last], ca.lon[candidate_index], ca.lat[candidate_index])
	direct_speed = direct_distance / dt
	if residual > gate:
		return TransitionDiagnostic(False, np.inf, residual, gate, combined_sigma, 0, 0, 0, 0, 0, dt, "innovation_gate")
	if direct_speed > float(config["max_translation_speed_ms"]) * 3.6:
		return TransitionDiagnostic(False, np.inf, residual, gate, combined_sigma, 0, 0, 0, 0, 0, dt, "translation_speed_gate")
	position_cost = float(config["position_weight"]) * 0.5 * (residual / max(combined_sigma, 1.0)) ** 2
	dx, dy = _delta_xy_km(ca.lon[last], ca.lat[last], ca.lon[candidate_index], ca.lat[candidate_index])
	u_obs, v_obs = dx / dt, dy / dt
	angle = _angle_difference_deg(pred.u_kmh, pred.v_kmh, u_obs, v_obs) if pred.reliable_velocity else 0.0
	heading_cost = float(config["heading_weight"]) * (angle / 90.0) ** 2
	speed_scale = max(15.0, math.hypot(pred.u_kmh, pred.v_kmh) + 15.0)
	speed_cost = float(config["speed_weight"]) * ((math.hypot(u_obs, v_obs) - math.hypot(pred.u_kmh, pred.v_kmh)) / speed_scale) ** 2
	speed_threshold = float(config.get("short_step_speed_threshold_ms", 20.0))
	speed_soft_scale = max(
		1.0e-6, float(config.get("short_step_speed_scale_ms", 5.0))
	)
	speed_excess_ms = max(0.0, direct_speed / 3.6 - speed_threshold)
	short_step_speed_cost = (
		float(config.get("short_step_speed_weight", 0.0))
		* (speed_excess_ms / speed_soft_scale) ** 2
	)
	short_step_acceleration_cost = 0.0
	acceleration_kmh_per_h = np.nan
	ordered = _ordered_unique_indices(track.indices, ca)
	maximum_acceleration_interval = float(
		config.get("short_step_acceleration_max_interval_hours", 3.0)
	)
	if len(ordered) >= 2 and dt <= maximum_acceleration_interval:
		previous = ordered[-2]
		previous_last = ordered[-1]
		previous_dt = float(ca.frame[previous_last] - ca.frame[previous])
		if 0.0 < previous_dt <= maximum_acceleration_interval:
			previous_dx, previous_dy = _delta_xy_km(
				ca.lon[previous],
				ca.lat[previous],
				ca.lon[previous_last],
				ca.lat[previous_last],
			)
			previous_u = previous_dx / previous_dt
			previous_v = previous_dy / previous_dt
			velocity_change = math.hypot(
				u_obs - previous_u, v_obs - previous_v
			)
			acceleration_kmh_per_h = velocity_change / max(
				1.0, 0.5 * (previous_dt + dt)
			)
			acceleration_excess = max(
				0.0,
				acceleration_kmh_per_h
				- float(config.get("short_step_acceleration_free_kmh_per_h", 20.0)),
			)
			acceleration_scale = max(
				1.0e-6,
				float(config.get("short_step_acceleration_scale_kmh_per_h", 40.0)),
			)
			short_step_acceleration_cost = (
				float(config.get("short_step_acceleration_weight", 0.0))
				* (acceleration_excess / acceleration_scale) ** 2
			)
	feature_left = _feature_vector(track.indices, ca, tail=True)
	feature_cost = float(config["feature_weight"]) * _feature_distance(feature_left, ca.features[candidate_index], ca)
	missing = max(0.0, dt - float(config["nominal_cadence_hours"]))
	gap_cost = float(config["gap_weight"]) * missing
	cost = (
		position_cost
		+ heading_cost
		+ speed_cost
		+ short_step_speed_cost
		+ short_step_acceleration_cost
		+ feature_cost
		+ gap_cost
	)
	valid = bool(np.isfinite(cost) and cost <= float(config["transition_max_cost"]))
	return TransitionDiagnostic(
		valid,
		cost,
		residual,
		gate,
		combined_sigma,
		position_cost,
		heading_cost,
		speed_cost,
		feature_cost,
		gap_cost,
		dt,
		"viable" if valid else "transition_cost",
		short_step_speed_cost=short_step_speed_cost,
		short_step_acceleration_cost=short_step_acceleration_cost,
		acceleration_kmh_per_h=acceleration_kmh_per_h,
	)


def augmented_assignment(
	real_cost: np.ndarray,
	miss_cost: Sequence[float],
	birth_cost: Sequence[float],
	*,
	max_real_cost: float = np.inf,
) -> tuple[list[tuple[int, int]], list[int], list[int]]:
	"""Solve track/candidate association with explicit miss and birth dummies.

	Pairs above ``max_real_cost`` are forbidden *before* optimisation.  This is
	the critical difference from the v5.2 post-Hungarian rejection bug.
	"""
	real = np.asarray(real_cost, dtype=float)
	if real.ndim != 2:
		raise ValueError("real_cost must be a 2-D matrix")
	m, n = real.shape
	miss = np.asarray(miss_cost, dtype=float)
	birth = np.asarray(birth_cost, dtype=float)
	if miss.shape != (m,) or birth.shape != (n,):
		raise ValueError("miss/birth cost lengths do not match real_cost")
	if m == 0:
		return [], [], list(range(n))
	if n == 0:
		return [], list(range(m)), []
	matrix = np.full((m + n, n + m), BIG_COST, dtype=float)
	allowed = np.isfinite(real) & (real <= float(max_real_cost))
	matrix[:m, :n] = np.where(allowed, real, BIG_COST)
	for i in range(m):
		matrix[i, n + i] = miss[i]
	for j in range(n):
		matrix[m + j, j] = birth[j]
	# Dummy birth rows absorb unused miss columns (and vice versa) at zero cost.
	matrix[m:, n:] = 0.0
	rows, cols = linear_sum_assignment(matrix)
	matches: list[tuple[int, int]] = []
	missed: list[int] = []
	born: list[int] = []
	for row, col in zip(rows, cols):
		if row < m and col < n and allowed[row, col]:
			matches.append((int(row), int(col)))
		elif row < m and col == n + row:
			missed.append(int(row))
		elif row >= m and col < n and row == m + col:
			born.append(int(col))
	# Numerical/tie safety: report every unmatched real entity explicitly.
	matched_rows = {row for row, _ in matches}
	matched_cols = {col for _, col in matches}
	missed = sorted(set(missed).union(set(range(m)) - matched_rows))
	born = sorted(set(born).union(set(range(n)) - matched_cols))
	return sorted(matches), missed, born


def _association_margin(
	costs: np.ndarray,
	row: int,
	col: int,
	miss_cost: float,
	birth_cost: float,
	max_cost: float,
) -> float:
	chosen = float(costs[row, col])
	row_alternatives = [float(miss_cost)]
	row_alternatives.extend(float(value) for j, value in enumerate(costs[row]) if j != col and np.isfinite(value) and value <= max_cost)
	col_alternatives = [float(birth_cost)]
	col_alternatives.extend(float(value) for i, value in enumerate(costs[:, col]) if i != row and np.isfinite(value) and value <= max_cost)
	return float(min(min(row_alternatives), min(col_alternatives)) - chosen)


def first_pass_tracklets(
	ca: CandidateArrays,
	config: Mapping[str, Any],
	*,
	verbose: bool = False,
	max_active: int = 0,
) -> tuple[list[Tracklet], list[dict[str, Any]], dict[int, dict[str, Any]]]:
	active: list[Tracklet] = []
	finished: list[Tracklet] = []
	audit: list[dict[str, Any]] = []
	candidate_audit: dict[int, dict[str, Any]] = {}
	next_id = 0
	cadence = float(config["nominal_cadence_hours"])
	for frame_number, (frame, candidate_indices) in enumerate(ca.by_frame, start=1):
		still_active: list[Tracklet] = []
		for track in active:
			gap = float(frame - ca.frame[track.last(ca)])
			if gap <= float(config["first_pass_max_miss_hours"]) + cadence:
				still_active.append(track)
			else:
				finished.append(track)
				audit.append({
					"link_type": "termination",
					"source_tracklet_id": track.tracklet_id,
					"source_frame": int(ca.frame[track.last(ca)]),
					"target_frame": int(frame),
					"gap_hours": gap,
					"selected": True,
					"reason": "miss_limit",
				})
		active = still_active
		if max_active > 0 and len(active) > max_active:
			active.sort(key=lambda track: (track.ever_mature, ca.quality_z[track.last(ca)], len(track.indices)), reverse=True)
			finished.extend(active[max_active:])
			active = active[:max_active]
		m, n = len(active), len(candidate_indices)
		costs = np.full((m, n), np.inf, dtype=float)
		diagnostics: dict[tuple[int, int], TransitionDiagnostic] = {}
		for i, track in enumerate(active):
			for j, candidate_index in enumerate(candidate_indices):
				diagnostic = transition_diagnostic(track, int(candidate_index), ca, config)
				diagnostics[(i, j)] = diagnostic
				if diagnostic.valid:
					costs[i, j] = diagnostic.cost
		miss_cost = np.asarray([
			float(config["miss_cost_base"])
			+ float(config["miss_cost_per_hour"]) * max(0.0, float(frame - ca.frame[track.last(ca)]) - cadence)
			for track in active
		], dtype=float)
		birth_cost = np.asarray([
			float(config["birth_cost_base"]) - float(config["birth_quality_reward"]) * ca.quality_z[int(index)]
			for index in candidate_indices
		], dtype=float)
		matches, missed, born = augmented_assignment(costs, miss_cost, birth_cost, max_real_cost=float(config["transition_max_cost"]))
		assigned_candidates: set[int] = set()
		for i, j in matches:
			track = active[i]
			candidate_index = int(candidate_indices[j])
			diagnostic = diagnostics[(i, j)]
			margin = _association_margin(costs, i, j, miss_cost[i], birth_cost[j], float(config["transition_max_cost"]))
			previous = track.last(ca)
			track.indices.append(candidate_index)
			track.ever_mature = track.ever_mature or bool(ca.mature[candidate_index])
			assigned_candidates.add(candidate_index)
			candidate_audit[candidate_index] = {
				"association_kind": "transition",
				"association_cost": diagnostic.cost,
				"association_margin": margin,
				"association_residual_km": diagnostic.residual_km,
				"association_gate_km": diagnostic.gate_km,
				"association_tracklet_id": track.tracklet_id,
			}
			audit.append({
				"link_type": "observation_transition",
				"source_tracklet_id": track.tracklet_id,
				"target_tracklet_id": track.tracklet_id,
				"source_candidate_uid": ca.df.iloc[previous]["candidate_uid"],
				"target_candidate_uid": ca.df.iloc[candidate_index]["candidate_uid"],
				"source_frame": int(ca.frame[previous]),
				"target_frame": int(ca.frame[candidate_index]),
				"gap_hours": diagnostic.dt_hours,
				"cost": diagnostic.cost,
				"benefit": np.nan,
				"residual_km": diagnostic.residual_km,
				"gate_km": diagnostic.gate_km,
				"position_cost": diagnostic.position_cost,
				"heading_cost": diagnostic.heading_cost,
				"speed_cost": diagnostic.speed_cost,
				"short_step_speed_cost": diagnostic.short_step_speed_cost,
				"short_step_acceleration_cost": diagnostic.short_step_acceleration_cost,
				"acceleration_kmh_per_h": diagnostic.acceleration_kmh_per_h,
				"feature_cost": diagnostic.feature_cost,
				"gap_cost": diagnostic.gap_cost,
				"ambiguity_margin": margin,
				"selected": True,
				"reason": diagnostic.reason,
			})
		for i in missed:
			if i >= len(active):
				continue
			track = active[i]
			audit.append({
				"link_type": "track_miss",
				"source_tracklet_id": track.tracklet_id,
				"source_frame": int(ca.frame[track.last(ca)]),
				"target_frame": int(frame),
				"gap_hours": float(frame - ca.frame[track.last(ca)]),
				"cost": float(miss_cost[i]),
				"selected": True,
				"reason": "explicit_miss_dummy",
			})
		for j in born:
			candidate_index = int(candidate_indices[j])
			if candidate_index in assigned_candidates:
				continue
			if ca.quality_z[candidate_index] < float(config["tentative_birth_min_quality_z"]):
				continue
			track = Tracklet(next_id, [candidate_index], bool(ca.mature[candidate_index]))
			next_id += 1
			active.append(track)
			candidate_audit[candidate_index] = {
				"association_kind": "tentative_birth",
				"association_cost": float(birth_cost[j]),
				"association_margin": np.nan,
				"association_residual_km": np.nan,
				"association_gate_km": np.nan,
				"association_tracklet_id": track.tracklet_id,
			}
			audit.append({
				"link_type": "tentative_birth",
				"target_tracklet_id": track.tracklet_id,
				"target_candidate_uid": ca.df.iloc[candidate_index]["candidate_uid"],
				"target_frame": int(frame),
				"cost": float(birth_cost[j]),
				"selected": True,
				"reason": "explicit_birth_dummy",
			})
		if verbose and (frame_number == 1 or frame_number % 1000 == 0 or frame_number == len(ca.by_frame)):
			print(f"LPS53 frame {frame_number:,}/{len(ca.by_frame):,} active={len(active):,} finished={len(finished):,}", flush=True)
	finished.extend(active)
	return finished, audit, candidate_audit


def _group_from_tracklet(tracklet: Tracklet, ca: CandidateArrays) -> TrackGroup:
	return TrackGroup(tracklet.tracklet_id, _ordered_unique_indices(tracklet.indices, ca), (tracklet.tracklet_id,))


def _endpoint_heading(group: TrackGroup, ca: CandidateArrays, config: Mapping[str, Any], *, tail: bool) -> MotionEstimate:
	return estimate_motion(group.indices, ca, config, tail=tail)


@dataclass(frozen=True)
class BridgeOwnership:
	owner_by_candidate: np.ndarray
	competitor_group: np.ndarray


def build_bridge_ownership(
	groups: Sequence[TrackGroup],
	ca: CandidateArrays,
	config: Mapping[str, Any],
) -> BridgeOwnership:
	"""Record which retained group already explains each detector candidate."""
	owner = np.full(len(ca.df), -1, dtype=np.int64)
	competitor = np.zeros(len(groups), dtype=bool)
	minimum_observations = int(config.get("stitch_bridge_competitor_min_observations", 6))
	minimum_span = float(config.get("stitch_bridge_competitor_min_span_hours", 6.0))
	cadence = float(config["nominal_cadence_hours"])
	for group_index, group in enumerate(groups):
		ordered = _ordered_unique_indices(group.indices, ca)
		if not ordered:
			continue
		for candidate_index in ordered:
			if owner[candidate_index] >= 0 and owner[candidate_index] != group_index:
				owner[candidate_index] = -2
			else:
				owner[candidate_index] = group_index
		span = float(ca.frame[ordered[-1]] - ca.frame[ordered[0]] + cadence)
		competitor[group_index] = (
			len(ordered) >= minimum_observations
			and span >= minimum_span
		)
	return BridgeOwnership(owner, competitor)


def stitch_bridge_support(
	left: int,
	right: int,
	ca: CandidateArrays,
	config: Mapping[str, Any],
	*,
	source_group_index: int | None = None,
	target_group_index: int | None = None,
	ownership: BridgeOwnership | None = None,
) -> tuple[float, float, float, float, float, int]:
	"""Measure liberal detector support along a proposed long stitch.

	The stitch optimisation historically considered only the two endpoint
	tracklets.  That can join unrelated systems across a long, meteorologically
	empty interval.  Both the historical all-candidate fraction and a new
	ownership-aware fraction are returned.  The latter counts unassigned/weak
	candidates but excludes candidates already explained by another viable group.
	"""
	gap = float(ca.frame[right] - ca.frame[left])
	minimum_gap = float(config.get("stitch_bridge_support_min_gap_hours", np.inf))
	if gap < minimum_gap:
		return 1.0, 0.0, 1.0, 0.0, 0.0, 0
	cadence = float(config["nominal_cadence_hours"])
	steps = int(round(gap / cadence))
	if steps <= 1 or not math.isclose(steps * cadence, gap, abs_tol=1.0e-6):
		return 0.0, np.inf, 0.0, np.inf, 0.0, 0
	all_distances: list[float] = []
	exclusive_distances: list[float] = []
	competing_distances: list[float] = []
	competing_groups: set[int] = set()
	endpoint_groups = {value for value in (source_group_index, target_group_index) if value is not None}
	for step in range(1, steps):
		frame = float(ca.frame[left]) + step * cadence
		frame_key = int(round(frame))
		if not math.isclose(frame_key, frame, abs_tol=1.0e-6):
			all_distances.append(np.inf)
			exclusive_distances.append(np.inf)
			competing_distances.append(np.inf)
			continue
		candidates = ca.by_frame_map.get(frame_key)
		if candidates is None or not len(candidates):
			all_distances.append(np.inf)
			exclusive_distances.append(np.inf)
			competing_distances.append(np.inf)
			continue
		fraction = step / steps
		lon = float(ca.lon[left]) + fraction * (float(ca.lon[right]) - float(ca.lon[left]))
		lat = float(ca.lat[left]) + fraction * (float(ca.lat[right]) - float(ca.lat[left]))
		candidate_distances = {
			int(index): _distance_km(lon, lat, float(ca.lon[index]), float(ca.lat[index]))
			for index in candidates
		}
		all_distances.append(float(min(candidate_distances.values())))
		exclusive: list[float] = []
		competing: list[float] = []
		for candidate_index, distance in candidate_distances.items():
			owner = int(ownership.owner_by_candidate[candidate_index]) if ownership is not None else -1
			is_competitor = (
				ownership is not None
				and owner >= 0
				and owner not in endpoint_groups
				and bool(ownership.competitor_group[owner])
			)
			if is_competitor:
				competing.append(distance)
			else:
				exclusive.append(distance)
		exclusive_distances.append(float(min(exclusive)) if exclusive else np.inf)
		competing_distances.append(float(min(competing)) if competing else np.inf)
	radius = float(config.get("stitch_bridge_support_radius_km", 250.0))
	if not all_distances:
		return 1.0, 0.0, 1.0, 0.0, 0.0, 0
	all_values = np.asarray(all_distances, dtype=float)
	exclusive_values = np.asarray(exclusive_distances, dtype=float)
	competing_values = np.asarray(competing_distances, dtype=float)
	all_fraction = float(np.mean(all_values <= radius))
	exclusive_fraction = float(np.mean(exclusive_values <= radius))
	competing_fraction = float(np.mean(competing_values <= radius))
	for step, distance in enumerate(competing_values, start=1):
		if distance > radius:
			continue
		frame_key = int(round(float(ca.frame[left]) + step * cadence))
		for candidate_index in ca.by_frame_map.get(frame_key, np.asarray([], dtype=np.int64)):
			owner = int(ownership.owner_by_candidate[int(candidate_index)]) if ownership is not None else -1
			if (
				owner >= 0
				and owner not in endpoint_groups
				and bool(ownership.competitor_group[owner])
				and _distance_km(
					float(ca.lon[left]) + step / steps * (float(ca.lon[right]) - float(ca.lon[left])),
					float(ca.lat[left]) + step / steps * (float(ca.lat[right]) - float(ca.lat[left])),
					float(ca.lon[int(candidate_index)]),
					float(ca.lat[int(candidate_index)]),
				) <= radius
			):
				competing_groups.add(owner)
	all_finite = all_values[np.isfinite(all_values)]
	exclusive_finite = exclusive_values[np.isfinite(exclusive_values)]
	return (
		all_fraction,
		float(np.median(all_finite)) if all_finite.size else np.inf,
		exclusive_fraction,
		float(np.median(exclusive_finite)) if exclusive_finite.size else np.inf,
		competing_fraction,
		len(competing_groups),
	)


def stitch_edge_diagnostic(
	source_index: int,
	target_index: int,
	groups: Sequence[TrackGroup],
	ca: CandidateArrays,
	config: Mapping[str, Any],
	*,
	ownership: BridgeOwnership | None = None,
) -> StitchEdge:
	source = groups[source_index]
	target = groups[target_index]
	left = source.last(ca)
	right = target.first(ca)
	gap = float(ca.frame[right] - ca.frame[left])
	if gap <= 0:
		return StitchEdge(source_index, target_index, -np.inf, np.inf, gap, np.nan, np.nan, np.nan, np.nan, reason="temporal_overlap")
	if gap > float(config["stitch_max_gap_hours"]):
		return StitchEdge(source_index, target_index, -np.inf, np.inf, gap, np.nan, np.nan, np.nan, np.nan, reason="gap_limit")
	forward = predict_track(source.indices, ca, ca.frame[right], config, from_tail=True)
	backward = predict_track(target.indices, ca, ca.frame[left], config, from_tail=False)
	forward_residual = _distance_km(forward.lon, forward.lat, ca.lon[right], ca.lat[right])
	backward_residual = _distance_km(backward.lon, backward.lat, ca.lon[left], ca.lat[left])
	forward_sigma = math.sqrt(forward.sigma_km ** 2 + ca.obs_sigma[right] ** 2)
	backward_sigma = math.sqrt(backward.sigma_km ** 2 + ca.obs_sigma[left] ** 2)
	forward_gate = min(float(config["stitch_gate_max_km"]), float(config["stitch_gate_sigma"]) * forward_sigma)
	backward_gate = min(float(config["stitch_gate_max_km"]), float(config["stitch_gate_sigma"]) * backward_sigma)
	if forward_residual > forward_gate or backward_residual > backward_gate:
		return StitchEdge(source_index, target_index, -np.inf, np.inf, gap, forward_residual, backward_residual, np.nan, np.nan, reason="endpoint_innovation_gate")
	direct = _distance_km(ca.lon[left], ca.lat[left], ca.lon[right], ca.lat[right])
	stitch_speed_cap = config.get("stitch_max_translation_speed_ms")
	if stitch_speed_cap is None:
		stitch_speed_cap = config["max_translation_speed_ms"]
	if direct / gap > float(stitch_speed_cap) * 3.6:
		return StitchEdge(source_index, target_index, -np.inf, np.inf, gap, forward_residual, backward_residual, np.nan, np.nan, reason="endpoint_speed_gate")
	motion_left = _endpoint_heading(source, ca, config, tail=True)
	motion_right = _endpoint_heading(target, ca, config, tail=False)
	heading = _angle_difference_deg(motion_left.u_kmh, motion_left.v_kmh, motion_right.u_kmh, motion_right.v_kmh) if motion_left.reliable and motion_right.reliable else 0.0
	if motion_left.reliable and motion_right.reliable and heading > float(config["stitch_max_heading_difference_deg"]):
		return StitchEdge(source_index, target_index, -np.inf, np.inf, gap, forward_residual, backward_residual, heading, np.nan, reason="endpoint_heading_gate")
	(
		bridge_fraction,
		bridge_median,
		bridge_exclusive_fraction,
		bridge_exclusive_median,
		bridge_competing_fraction,
		bridge_competing_group_count,
	) = stitch_bridge_support(
		left,
		right,
		ca,
		config,
		source_group_index=source_index,
		target_group_index=target_index,
		ownership=ownership,
	)
	exclusive_minimum = float(config.get("stitch_bridge_exclusive_min_fraction", 0.0))
	competing_minimum = float(config.get("stitch_bridge_competing_min_fraction", 2.0))
	merge_split_ambiguous = (
		gap >= float(config.get("stitch_bridge_support_min_gap_hours", np.inf))
		and exclusive_minimum > 0.0
		and bridge_exclusive_fraction < exclusive_minimum
		and bridge_competing_fraction >= competing_minimum
	)
	if merge_split_ambiguous:
		return StitchEdge(
			source_index,
			target_index,
			-np.inf,
			np.inf,
			gap,
			forward_residual,
			backward_residual,
			heading,
			np.nan,
			bridge_support_fraction=bridge_fraction,
			bridge_support_median_distance_km=bridge_median,
			bridge_support_exclusive_fraction=bridge_exclusive_fraction,
			bridge_support_exclusive_median_distance_km=bridge_exclusive_median,
			bridge_support_competing_fraction=bridge_competing_fraction,
			bridge_support_competing_group_count=bridge_competing_group_count,
			merge_split_ambiguous=True,
			reason="competing_track_bridge",
		)
	minimum_bridge_fraction = float(config.get("stitch_bridge_support_min_fraction", 0.0))
	maximum_unverified_displacement = float(
		config.get("stitch_bridge_support_max_unverified_displacement_km", -1.0)
	)
	if (
		minimum_bridge_fraction > 0.0
		and bridge_fraction < minimum_bridge_fraction
		and direct > maximum_unverified_displacement
	):
		return StitchEdge(
			source_index,
			target_index,
			-np.inf,
			np.inf,
			gap,
			forward_residual,
			backward_residual,
			heading,
			np.nan,
			bridge_support_fraction=bridge_fraction,
			bridge_support_median_distance_km=bridge_median,
			bridge_support_exclusive_fraction=bridge_exclusive_fraction,
			bridge_support_exclusive_median_distance_km=bridge_exclusive_median,
			bridge_support_competing_fraction=bridge_competing_fraction,
			bridge_support_competing_group_count=bridge_competing_group_count,
			reason="physical_bridge_support",
		)
	feature_cost = _feature_distance(_feature_vector(source.indices, ca, tail=True), _feature_vector(target.indices, ca, tail=False), ca)
	position_cost = float(config["stitch_position_weight"]) * 0.25 * (
		(forward_residual / max(forward_sigma, 1.0)) ** 2
		+ (backward_residual / max(backward_sigma, 1.0)) ** 2
	)
	heading_cost = float(config["stitch_heading_weight"]) * (heading / 90.0) ** 2
	speed_left = math.hypot(motion_left.u_kmh, motion_left.v_kmh)
	speed_right = math.hypot(motion_right.u_kmh, motion_right.v_kmh)
	speed_cost = float(config["stitch_speed_weight"]) * ((speed_left - speed_right) / max(20.0, speed_left + speed_right)) ** 2
	feature_term = float(config["stitch_feature_weight"]) * feature_cost
	missing = max(0.0, gap - float(config["nominal_cadence_hours"]))
	gap_cost = float(config["stitch_gap_cost_per_hour"]) * missing
	cost = position_cost + heading_cost + speed_cost + feature_term + gap_cost
	support = min(len(source.indices), len(target.indices)) * float(config["nominal_cadence_hours"])
	support_bonus = min(float(config["stitch_support_bonus_max"]), 0.02 * math.sqrt(max(0.0, support)))
	benefit = float(config["stitch_link_reward"]) + support_bonus - cost
	reason = "viable" if benefit >= float(config["stitch_min_benefit"]) else "nonpositive_benefit"
	return StitchEdge(
		source_index,
		target_index,
		benefit,
		cost,
		gap,
		forward_residual,
		backward_residual,
		heading,
		feature_cost,
		bridge_support_fraction=bridge_fraction,
		bridge_support_median_distance_km=bridge_median,
		bridge_support_exclusive_fraction=bridge_exclusive_fraction,
		bridge_support_exclusive_median_distance_km=bridge_exclusive_median,
		bridge_support_competing_fraction=bridge_competing_fraction,
		bridge_support_competing_group_count=bridge_competing_group_count,
		reason=reason,
	)


def maximum_benefit_matching(
	n_left: int,
	n_right: int,
	edges: Sequence[tuple[int, int, float]],
	*,
	min_benefit: float = 0.0,
) -> list[tuple[int, int]]:
	"""Sparse connected-component maximum-benefit bipartite matching."""
	valid_edges = [(int(i), int(j), float(benefit)) for i, j, benefit in edges if np.isfinite(benefit) and benefit > min_benefit]
	if not valid_edges:
		return []
	left_adj: dict[int, set[int]] = defaultdict(set)
	right_adj: dict[int, set[int]] = defaultdict(set)
	benefit_map: dict[tuple[int, int], float] = {}
	for i, j, benefit in valid_edges:
		if not (0 <= i < n_left and 0 <= j < n_right):
			raise IndexError("matching edge outside bipartite dimensions")
		left_adj[i].add(j)
		right_adj[j].add(i)
		benefit_map[(i, j)] = max(benefit, benefit_map.get((i, j), -np.inf))
	seen_left: set[int] = set()
	seen_right: set[int] = set()
	selected: list[tuple[int, int]] = []
	for seed in sorted(left_adj):
		if seed in seen_left:
			continue
		component_left: set[int] = set()
		component_right: set[int] = set()
		queue: list[tuple[str, int]] = [("L", seed)]
		while queue:
			side, node = queue.pop()
			if side == "L":
				if node in component_left:
					continue
				component_left.add(node)
				queue.extend(("R", right) for right in left_adj[node])
			else:
				if node in component_right:
					continue
				component_right.add(node)
				queue.extend(("L", left) for left in right_adj[node])
		seen_left.update(component_left)
		seen_right.update(component_right)
		lefts = sorted(component_left)
		rights = sorted(component_right)
		nl, nr = len(lefts), len(rights)
		li = {value: index for index, value in enumerate(lefts)}
		rj = {value: index for index, value in enumerate(rights)}
		matrix = np.full((nl + nr, nr + nl), BIG_COST, dtype=float)
		for left in lefts:
			for right in left_adj[left].intersection(component_right):
				matrix[li[left], rj[right]] = -benefit_map[(left, right)]
		for index in range(nl):
			matrix[index, nr + index] = 0.0
		for index in range(nr):
			matrix[nl + index, index] = 0.0
		matrix[nl:, nr:] = 0.0
		rows, cols = linear_sum_assignment(matrix)
		for row, col in zip(rows, cols):
			if row < nl and col < nr and matrix[row, col] < 0.0:
				selected.append((lefts[row], rights[col]))
	return sorted(selected)


def apply_stitch_ambiguity_gate(edges: Sequence[StitchEdge], min_margin: float) -> None:
	"""Annotate stitch margins and optionally abstain from contested choices.

	The global matching is still responsible for finding the best path cover.
	This pre-matching gate only acts when explicitly enabled and is deliberately
	conservative: if the best local continuation is not clearly separated from a
	competitor sharing either endpoint, all choices inside that ambiguity are
	left unstitched for the later track-tier logic to handle.
	"""
	viable = [edge for edge in edges if edge.reason == "viable"]
	for edge in viable:
		alternatives = [
			other.benefit
			for other in viable
			if (other.source == edge.source or other.target == edge.target)
			and (other.source, other.target) != (edge.source, edge.target)
		]
		edge.ambiguity_margin = float(edge.benefit - max([0.0, *alternatives]))
		if min_margin > 0.0 and alternatives and edge.ambiguity_margin < min_margin:
			edge.reason = "ambiguous_competition"


def stitch_groups_global(
	groups: Sequence[TrackGroup],
	ca: CandidateArrays,
	config: Mapping[str, Any],
) -> tuple[list[TrackGroup], list[StitchEdge]]:
	if len(groups) < 2:
		return list(groups), []
	starts = np.asarray([ca.frame[group.first(ca)] for group in groups], dtype=float)
	order = np.argsort(starts)
	start_sorted = starts[order]
	edges: list[StitchEdge] = []
	ownership = build_bridge_ownership(groups, ca, config)
	max_gap = float(config["stitch_max_gap_hours"])
	for source_index, source in enumerate(groups):
		end_frame = float(ca.frame[source.last(ca)])
		lo = int(np.searchsorted(start_sorted, end_frame, side="right"))
		hi = int(np.searchsorted(start_sorted, end_frame + max_gap, side="right"))
		for target_index in order[lo:hi]:
			if int(target_index) == source_index:
				continue
			edge = stitch_edge_diagnostic(
				source_index,
				int(target_index),
				groups,
				ca,
				config,
				ownership=ownership,
			)
			if edge.reason == "viable" or bool(config.get("audit_rejected_stitch_edges", False)):
				edges.append(edge)
	apply_stitch_ambiguity_gate(edges, float(config.get("stitch_min_ambiguity_margin", 0.0)))
	viable = [(edge.source, edge.target, edge.benefit) for edge in edges if edge.reason == "viable"]
	selected_pairs = set(maximum_benefit_matching(len(groups), len(groups), viable, min_benefit=float(config["stitch_min_benefit"])))
	for edge in edges:
		edge.selected = (edge.source, edge.target) in selected_pairs
	next_map = {source: target for source, target in selected_pairs}
	prev_map = {target: source for source, target in selected_pairs}
	merged: list[TrackGroup] = []
	used: set[int] = set()
	next_group_id = 0
	for index in range(len(groups)):
		if index in prev_map or index in used:
			continue
		chain = [index]
		while chain[-1] in next_map:
			chain.append(next_map[chain[-1]])
		indices: list[int] = []
		members: list[int] = []
		stitch_count = 0
		duplicate_size = 1
		for member in chain:
			used.add(member)
			indices.extend(groups[member].indices)
			members.extend(groups[member].member_tracklets)
			stitch_count += groups[member].stitch_count
			duplicate_size = max(duplicate_size, groups[member].duplicate_component_size)
		stitch_count += max(0, len(chain) - 1)
		merged.append(TrackGroup(next_group_id, _ordered_unique_indices(indices, ca), tuple(sorted(set(members))), stitch_count, duplicate_size))
		next_group_id += 1
	for index, group in enumerate(groups):
		if index not in used:
			merged.append(TrackGroup(next_group_id, list(group.indices), group.member_tracklets, group.stitch_count, group.duplicate_component_size))
		next_group_id += 1
	return merged, edges


def _frame_index_map(group: TrackGroup, ca: CandidateArrays) -> dict[int, int]:
	return {int(ca.frame[index]): int(index) for index in _ordered_unique_indices(group.indices, ca)}


def _interpolated_group_position(
	frame: int,
	frame_map: Mapping[int, int],
	ordered_frames: Sequence[int],
	ca: CandidateArrays,
	maximum_gap_hours: float,
) -> tuple[float, float, bool] | None:
	if frame in frame_map:
		index = frame_map[frame]
		return float(ca.lon[index]), float(ca.lat[index]), True
	position = int(np.searchsorted(ordered_frames, frame))
	if position <= 0 or position >= len(ordered_frames):
		return None
	left_frame = int(ordered_frames[position - 1])
	right_frame = int(ordered_frames[position])
	gap = float(right_frame - left_frame)
	if gap <= 0.0 or gap > maximum_gap_hours:
		return None
	fraction = float(frame - left_frame) / gap
	left_index = frame_map[left_frame]
	right_index = frame_map[right_frame]
	return (
		float(ca.lon[left_index]) + fraction * (float(ca.lon[right_index]) - float(ca.lon[left_index])),
		float(ca.lat[left_index]) + fraction * (float(ca.lat[right_index]) - float(ca.lat[left_index])),
		False,
	)


def complementary_duplicate_diagnostic(
	left: TrackGroup,
	right: TrackGroup,
	ca: CandidateArrays,
	config: Mapping[str, Any],
) -> dict[str, Any]:
	"""Compare alternating observations after short, bounded interpolation."""
	left_map = _frame_index_map(left, ca)
	right_map = _frame_index_map(right, ca)
	left_frames = sorted(left_map)
	right_frames = sorted(right_map)
	shared_observations = len(set(left_frames).intersection(right_frames))
	base = {
		"selected": False,
		"comparison_mode": "complementary_observations",
		"shared_observations": shared_observations,
	}
	if not left_frames or not right_frames:
		return {**base, "reason": "no_observations"}
	start = max(left_frames[0], right_frames[0])
	end = min(left_frames[-1], right_frames[-1])
	if end < start:
		return {**base, "reason": "no_temporal_overlap"}
	maximum_gap = float(config.get("duplicate_complementary_max_interp_gap_hours", 6.0))
	comparison_frames = sorted(
		frame
		for frame in set(left_frames).union(right_frames)
		if start <= frame <= end
	)
	distances: list[float] = []
	complementary_count = 0
	retained_frames: list[int] = []
	for frame in comparison_frames:
		left_position = _interpolated_group_position(frame, left_map, left_frames, ca, maximum_gap)
		right_position = _interpolated_group_position(frame, right_map, right_frames, ca, maximum_gap)
		if left_position is None or right_position is None:
			continue
		if not left_position[2] and not right_position[2]:
			continue
		retained_frames.append(frame)
		complementary_count += int(left_position[2] != right_position[2])
		distances.append(_distance_km(
			left_position[0],
			left_position[1],
			right_position[0],
			right_position[1],
		))
	minimum_comparisons = int(config.get("duplicate_complementary_min_comparisons", 8))
	if len(distances) < minimum_comparisons:
		return {
			**base,
			"reason": "too_few_complementary_comparisons",
			"complementary_comparisons": len(distances),
		}
	values = np.asarray(distances, dtype=float)
	cadence = float(config["nominal_cadence_hours"])
	overlap_hours = float(retained_frames[-1] - retained_frames[0] + cadence)
	left_duration = float(left_frames[-1] - left_frames[0] + cadence)
	right_duration = float(right_frames[-1] - right_frames[0] + cadence)
	overlap_fraction = min(
		1.0,
		len(retained_frames) * cadence / max(cadence, min(left_duration, right_duration)),
	)
	complementary_fraction = float(complementary_count / len(retained_frames))
	median_distance = float(np.nanmedian(values))
	p90_distance = float(np.nanpercentile(values, 90.0))
	# Compare motion during the common lifetime.  A terminal-motion comparison
	# is invalid when one group continues after the other and later turns.
	left_overlap_indices = [left_map[frame] for frame in left_frames if start <= frame <= end]
	right_overlap_indices = [right_map[frame] for frame in right_frames if start <= frame <= end]
	left_motion = estimate_motion(left_overlap_indices, ca, config, tail=True)
	right_motion = estimate_motion(right_overlap_indices, ca, config, tail=True)
	heading = (
		_angle_difference_deg(left_motion.u_kmh, left_motion.v_kmh, right_motion.u_kmh, right_motion.v_kmh)
		if left_motion.reliable and right_motion.reliable
		else 0.0
	)
	left_features = _column_nanmedian(ca.features[left_overlap_indices])
	right_features = _column_nanmedian(ca.features[right_overlap_indices])
	feature_distance = _feature_distance(left_features, right_features, ca)
	median_limit = float(config.get("duplicate_complementary_median_distance_km", 60.0))
	p90_limit = float(config.get("duplicate_complementary_p90_distance_km", 120.0))
	reasons: list[str] = []
	if overlap_hours < float(config["duplicate_min_overlap_hours"]):
		reasons.append("short_overlap")
	if overlap_fraction < float(config["duplicate_min_overlap_fraction"]):
		reasons.append("small_overlap_fraction")
	if complementary_fraction < float(config.get("duplicate_complementary_min_fraction", 0.5)):
		reasons.append("not_complementary")
	if median_distance > median_limit:
		reasons.append("median_separation")
	if p90_distance > p90_limit:
		reasons.append("p90_separation")
	if heading > float(config["duplicate_max_heading_difference_deg"]):
		reasons.append("heading_difference")
	if feature_distance > float(config["duplicate_max_feature_distance"]):
		reasons.append("feature_difference")
	confidence = (
		max(0.0, 1.0 - median_distance / max(median_limit, 1.0))
		+ overlap_fraction
		+ complementary_fraction
		+ max(0.0, 1.0 - heading / 90.0)
	) / 4.0
	return {
		**base,
		"selected": not reasons,
		"reason": "duplicate_complementary_observations" if not reasons else ";".join(reasons),
		"complementary_comparisons": len(distances),
		"complementary_fraction": complementary_fraction,
		"overlap_hours": overlap_hours,
		"overlap_fraction": overlap_fraction,
		"median_distance_km": median_distance,
		"p90_distance_km": p90_distance,
		"heading_difference_deg": heading,
		"feature_distance": feature_distance,
		"confidence": confidence,
	}


def duplicate_pair_diagnostic(
	left: TrackGroup,
	right: TrackGroup,
	ca: CandidateArrays,
	config: Mapping[str, Any],
	*,
	allow_complementary: bool = True,
) -> dict[str, Any]:
	left_map = _frame_index_map(left, ca)
	right_map = _frame_index_map(right, ca)
	shared = sorted(set(left_map).intersection(right_map))
	if len(shared) < int(config["duplicate_min_shared_observations"]):
		if (
			allow_complementary
			and bool(config.get("duplicate_complementary_enabled", False))
		):
			return complementary_duplicate_diagnostic(left, right, ca, config)
		return {"selected": False, "reason": "too_few_shared_observations", "shared_observations": len(shared)}
	distances = np.asarray([
		_distance_km(ca.lon[left_map[frame]], ca.lat[left_map[frame]], ca.lon[right_map[frame]], ca.lat[right_map[frame]])
		for frame in shared
	], dtype=float)
	median_distance = float(np.nanmedian(distances))
	p90_distance = float(np.nanpercentile(distances, 90.0))
	cadence = float(config["nominal_cadence_hours"])
	overlap_hours = float(shared[-1] - shared[0] + cadence)
	left_duration = float(max(left_map) - min(left_map) + cadence)
	right_duration = float(max(right_map) - min(right_map) + cadence)
	overlap_fraction = min(1.0, len(shared) * cadence / max(cadence, min(left_duration, right_duration)))
	parents_equal = [
		ca.parent_object[left_map[frame]] != "" and ca.parent_object[left_map[frame]] == ca.parent_object[right_map[frame]]
		for frame in shared
	]
	same_object_fraction = float(np.mean(parents_equal)) if parents_equal else 0.0
	parents_distinct = [
		ca.parent_object[left_map[frame]] != ""
		and ca.parent_object[right_map[frame]] != ""
		and ca.parent_object[left_map[frame]] != ca.parent_object[right_map[frame]]
		for frame in shared
	]
	distinct_object_fraction = float(np.mean(parents_distinct)) if parents_distinct else 0.0
	left_motion = estimate_motion(left.indices, ca, config, tail=True)
	right_motion = estimate_motion(right.indices, ca, config, tail=True)
	heading = _angle_difference_deg(left_motion.u_kmh, left_motion.v_kmh, right_motion.u_kmh, right_motion.v_kmh) if left_motion.reliable and right_motion.reliable else 0.0
	left_features = _column_nanmedian(ca.features[[left_map[frame] for frame in shared]])
	right_features = _column_nanmedian(ca.features[[right_map[frame] for frame in shared]])
	feature_distance = _feature_distance(left_features, right_features, ca)
	distance_limit = float(config["duplicate_same_object_median_distance_km"]) if same_object_fraction >= 0.5 else float(config["duplicate_median_distance_km"])
	reasons: list[str] = []
	if distinct_object_fraction >= 0.8:
		reasons.append("distinct_parent_objects")
	if overlap_hours < float(config["duplicate_min_overlap_hours"]):
		reasons.append("short_overlap")
	if overlap_fraction < float(config["duplicate_min_overlap_fraction"]):
		reasons.append("small_overlap_fraction")
	if median_distance > distance_limit:
		reasons.append("median_separation")
	if p90_distance > float(config["duplicate_p90_distance_km"]):
		reasons.append("p90_separation")
	if heading > float(config["duplicate_max_heading_difference_deg"]):
		reasons.append("heading_difference")
	if feature_distance > float(config["duplicate_max_feature_distance"]):
		reasons.append("feature_difference")
	confidence = (
		max(0.0, 1.0 - median_distance / max(distance_limit, 1.0))
		+ min(1.0, overlap_fraction)
		+ same_object_fraction
		+ max(0.0, 1.0 - heading / 90.0)
	) / 4.0
	return {
		"selected": not reasons,
		"reason": "duplicate_parallel_lobes" if not reasons else ";".join(reasons),
		"comparison_mode": "simultaneous_observations",
		"shared_observations": len(shared),
		"overlap_hours": overlap_hours,
		"overlap_fraction": overlap_fraction,
		"median_distance_km": median_distance,
		"p90_distance_km": p90_distance,
		"same_parent_object_fraction": same_object_fraction,
		"distinct_parent_object_fraction": distinct_object_fraction,
		"heading_difference_deg": heading,
		"feature_distance": feature_distance,
		"confidence": confidence,
	}


@dataclass
class _PathHypothesis:
	cost: float
	indices: tuple[int, ...]


def _smooth_candidate_path(indices: Sequence[int], ca: CandidateArrays, config: Mapping[str, Any]) -> list[int]:
	options_by_frame: dict[int, list[int]] = defaultdict(list)
	for index in indices:
		options_by_frame[int(ca.frame[index])].append(int(index))
	frames = sorted(options_by_frame)
	if not frames:
		return []
	beam = [_PathHypothesis(-float(config["duplicate_node_quality_weight"]) * ca.quality_z[index], (index,)) for index in options_by_frame[frames[0]]]
	beam_width = max(2, int(config["duplicate_beam_width"]))
	for frame in frames[1:]:
		expanded: list[_PathHypothesis] = []
		for hypothesis in beam:
			for candidate_index in options_by_frame[frame]:
				previous = hypothesis.indices[-1]
				dt = float(ca.frame[candidate_index] - ca.frame[previous])
				if dt <= 0:
					continue
				if len(hypothesis.indices) >= 2:
					prediction = predict_track(hypothesis.indices, ca, frame, config, from_tail=True)
					residual = _distance_km(prediction.lon, prediction.lat, ca.lon[candidate_index], ca.lat[candidate_index])
					scale = max(35.0, prediction.sigma_km)
				else:
					residual = _distance_km(ca.lon[previous], ca.lat[previous], ca.lon[candidate_index], ca.lat[candidate_index])
					scale = max(50.0, float(config["max_translation_speed_ms"]) * 3.6 * dt * 0.55)
				feature = _feature_distance(ca.features[previous], ca.features[candidate_index], ca)
				transition = float(config["duplicate_transition_weight"]) * (residual / scale) ** 2 + 0.20 * feature
				node = -float(config["duplicate_node_quality_weight"]) * ca.quality_z[candidate_index] - 0.08 * float(ca.mature[candidate_index])
				expanded.append(_PathHypothesis(hypothesis.cost + transition + node, hypothesis.indices + (candidate_index,)))
		beam = sorted(expanded, key=lambda hypothesis: (hypothesis.cost, hypothesis.indices))[:beam_width]
		if not beam:
			# This should require duplicate observations at one frame with no positive
			# time progression; keep the best-quality deterministic fallback.
			fallback = max(options_by_frame[frame], key=lambda index: ca.quality_z[index])
			beam = [_PathHypothesis(0.0, (fallback,))]
	return list(min(beam, key=lambda hypothesis: (hypothesis.cost, hypothesis.indices)).indices)


def resolve_overlapping_duplicates(
	groups: Sequence[TrackGroup],
	ca: CandidateArrays,
	config: Mapping[str, Any],
	*,
	allow_complementary: bool = True,
) -> tuple[list[TrackGroup], list[dict[str, Any]]]:
	if len(groups) < 2:
		return list(groups), []
	starts = np.asarray([ca.frame[group.first(ca)] for group in groups], dtype=float)
	ends = np.asarray([ca.frame[group.last(ca)] for group in groups], dtype=float)
	order = np.argsort(starts)
	decisions: list[dict[str, Any]] = []
	selected_pairs: list[tuple[float, int, int, int]] = []
	active_heap: list[tuple[float, int]] = []
	active_indices: set[int] = set()
	for i_value in order:
		i = int(i_value)
		while active_heap and active_heap[0][0] < starts[i]:
			_end, expired = heapq.heappop(active_heap)
			active_indices.discard(expired)
		for j in sorted(active_indices):
			diagnostic = duplicate_pair_diagnostic(
				groups[j],
				groups[i],
				ca,
				config,
				allow_complementary=allow_complementary,
			)
			viable_duplicate = bool(diagnostic["selected"])
			record = {
				"link_type": "duplicate_candidate",
				"source_group_id": groups[j].group_id,
				"target_group_id": groups[i].group_id,
				"source_tracklet_id": ";".join(map(str, groups[j].member_tracklets)),
				"target_tracklet_id": ";".join(map(str, groups[i].member_tracklets)),
				**diagnostic,
				"viable": viable_duplicate,
				"selected": False,
			}
			if viable_duplicate or bool(config.get("audit_rejected_duplicate_pairs", False)):
				decisions.append(record)
				decision_index = len(decisions) - 1
			else:
				decision_index = -1
			if viable_duplicate:
				selected_pairs.append((float(diagnostic.get("confidence", 0.0)), j, i, decision_index))
		active_indices.add(i)
		heapq.heappush(active_heap, (ends[i], i))
	parent = list(range(len(groups)))
	members: dict[int, set[int]] = {i: {i} for i in range(len(groups))}

	def find(value: int) -> int:
		while parent[value] != value:
			parent[value] = parent[parent[value]]
			value = parent[value]
		return value

	selected_lookup = {tuple(sorted((i, j))) for _, i, j, _ in selected_pairs}
	for _confidence, i, j, decision_index in sorted(selected_pairs, reverse=True):
		ri, rj = find(i), find(j)
		if ri == rj:
			if decision_index >= 0:
				decisions[decision_index]["selected"] = True
			continue
		# Complete-link guard: transitive lobe chains must not merge two groups
		# which overlap but failed the conservative duplicate test directly.
		compatible = True
		for left in members[ri]:
			for right in members[rj]:
				if max(starts[left], starts[right]) <= min(ends[left], ends[right]):
					if tuple(sorted((left, right))) not in selected_lookup:
						compatible = False
						break
			if not compatible:
				break
		if not compatible:
			if decision_index >= 0:
				decisions[decision_index]["reason"] = str(decisions[decision_index]["reason"]) + ";component_complete_link_guard"
			continue
		parent[rj] = ri
		members[ri].update(members.pop(rj))
		if decision_index >= 0:
			decisions[decision_index]["selected"] = True
	components: dict[int, list[int]] = defaultdict(list)
	for i in range(len(groups)):
		components[find(i)].append(i)
	resolved: list[TrackGroup] = []
	for new_id, component in enumerate(sorted(components.values(), key=lambda values: min(starts[values]))):
		if len(component) == 1:
			group = groups[component[0]]
			resolved.append(TrackGroup(new_id, list(group.indices), group.member_tracklets, group.stitch_count, group.duplicate_component_size))
			continue
		all_indices: list[int] = []
		tracklets: list[int] = []
		stitch_count = 0
		for index in component:
			all_indices.extend(groups[index].indices)
			tracklets.extend(groups[index].member_tracklets)
			stitch_count += groups[index].stitch_count
		path = _smooth_candidate_path(all_indices, ca, config)
		resolved.append(TrackGroup(
			new_id,
			path,
			tuple(sorted(set(tracklets))),
			stitch_count,
			sum(groups[index].duplicate_component_size for index in component),
		))
	return resolved, decisions


def split_groups_at_domain_buffer(
	groups: Sequence[TrackGroup],
	ca: CandidateArrays,
	config: Mapping[str, Any],
) -> tuple[list[TrackGroup], dict[str, int]]:
	"""Split stitched chains at crossings of a generous publication buffer.

	Candidate creation remains liberal over the detector domain.  The split acts
	only after association and duplicate resolution, and it never discards a
	candidate: buffer-interior and buffer-exterior runs become separate groups.
	The normal release-domain acceptance check subsequently rejects remote runs.
	"""
	stats = {
		"domain_buffer_input_groups": int(len(groups)),
		"domain_buffer_output_groups": int(len(groups)),
		"domain_buffer_split_source_groups": 0,
		"domain_buffer_boundary_crossings": 0,
		"domain_buffer_exterior_segments": 0,
	}
	if not bool(config.get("split_on_domain_buffer_exit", False)):
		return list(groups), stats
	lon_min = float(config["domain_buffer_lon_min"])
	lon_max = float(config["domain_buffer_lon_max"])
	lat_min = float(config["domain_buffer_lat_min"])
	lat_max = float(config["domain_buffer_lat_max"])
	if not (lon_min < lon_max and lat_min < lat_max):
		raise ValueError("domain buffer bounds must be ordered")
	segments: list[TrackGroup] = []
	next_group_id = 0
	for group in groups:
		ordered = _ordered_unique_indices(group.indices, ca)
		if not ordered:
			continue
		inside = np.asarray([
			lon_min <= float(ca.lon[index]) <= lon_max
			and lat_min <= float(ca.lat[index]) <= lat_max
			for index in ordered
		], dtype=bool)
		boundaries = np.flatnonzero(inside[1:] != inside[:-1]) + 1
		runs = np.split(np.asarray(ordered, dtype=np.int64), boundaries)
		if len(runs) > 1:
			stats["domain_buffer_split_source_groups"] += 1
			stats["domain_buffer_boundary_crossings"] += len(runs) - 1
		for run in runs:
			if not len(run):
				continue
			if not (
				lon_min <= float(ca.lon[int(run[0])]) <= lon_max
				and lat_min <= float(ca.lat[int(run[0])]) <= lat_max
			):
				stats["domain_buffer_exterior_segments"] += 1
			segments.append(TrackGroup(
				next_group_id,
				[int(value) for value in run],
				group.member_tracklets,
				group.stitch_count,
				group.duplicate_component_size,
			))
			next_group_id += 1
	stats["domain_buffer_output_groups"] = int(len(segments))
	return segments, stats


def support_metrics(
	frames: Sequence[float],
	mature: Sequence[int | bool],
	*,
	nominal_cadence_hours: float = 1.0,
) -> dict[str, float | int]:
	if len(frames) != len(mature):
		raise ValueError("frames and mature must have the same length")
	if not frames:
		return {
			"n_observations": 0,
			"duration_hours": 0.0,
			"elapsed_span_hours": 0.0,
			"observed_support_hours": 0.0,
			"mature_support_hours": 0.0,
			"occupancy_fraction": 0.0,
			"max_gap_hours": 0.0,
			"max_missing_run_hours": 0.0,
		}
	cadence = float(nominal_cadence_hours)
	if cadence <= 0:
		raise ValueError("nominal_cadence_hours must be positive")
	frame_to_mature: dict[float, bool] = {}
	for frame, value in zip(frames, mature):
		frame_to_mature[float(frame)] = frame_to_mature.get(float(frame), False) or bool(value)
	ordered = np.asarray(sorted(frame_to_mature), dtype=float)
	diffs = np.diff(ordered)
	elapsed = float(ordered[-1] - ordered[0])
	duration = elapsed + cadence
	n_observations = int(len(ordered))
	observed_support = min(duration, n_observations * cadence)
	mature_support = min(duration, sum(frame_to_mature.values()) * cadence)
	max_gap = float(np.max(diffs)) if diffs.size else cadence
	max_missing = max(0.0, max_gap - cadence)
	return {
		"n_observations": n_observations,
		"duration_hours": duration,
		"elapsed_span_hours": elapsed,
		"observed_support_hours": observed_support,
		"mature_support_hours": mature_support,
		"occupancy_fraction": float(observed_support / duration) if duration > 0 else 0.0,
		"max_gap_hours": max_gap,
		"max_missing_run_hours": max_missing,
	}


def group_metrics(group: TrackGroup, ca: CandidateArrays, config: Mapping[str, Any]) -> dict[str, Any]:
	ordered = _ordered_unique_indices(group.indices, ca)
	metrics = support_metrics(
		[float(ca.frame[index]) for index in ordered],
		[int(ca.mature[index]) for index in ordered],
		nominal_cadence_hours=float(config["nominal_cadence_hours"]),
	)
	metrics.update({
		"start_frame": int(ca.frame[ordered[0]]) if ordered else None,
		"end_frame": int(ca.frame[ordered[-1]]) if ordered else None,
		"member_tracklets": ";".join(map(str, group.member_tracklets)),
		"stitch_count": int(group.stitch_count),
		"duplicate_component_size": int(group.duplicate_component_size),
	})
	return metrics


def acceptance_reason(group: TrackGroup, ca: CandidateArrays, config: Mapping[str, Any]) -> tuple[str | None, dict[str, Any]]:
	metrics = group_metrics(group, ca, config)
	if float(metrics["duration_hours"]) < float(config["min_duration_hours"]):
		return "duration_too_short", metrics
	if float(metrics["observed_support_hours"]) < float(config["min_observed_support_hours"]):
		return "observed_support_too_small", metrics
	if float(metrics["mature_support_hours"]) < float(config["min_mature_support_hours"]):
		return "mature_support_too_small", metrics
	if float(metrics["occupancy_fraction"]) < float(config["min_occupancy_fraction"]):
		return "occupancy_too_low", metrics
	indices = _ordered_unique_indices(group.indices, ca)
	domain = [
		float(config["domain_lon_min"]) <= ca.lon[index] <= float(config["domain_lon_max"])
		and float(config["domain_lat_min"]) <= ca.lat[index] <= float(config["domain_lat_max"])
		for index in indices
		if ca.mature[index]
	]
	if not domain:
		domain = [
			float(config["domain_lon_min"]) <= ca.lon[index] <= float(config["domain_lon_max"])
			and float(config["domain_lat_min"]) <= ca.lat[index] <= float(config["domain_lat_max"])
			for index in indices
		]
	if not any(domain):
		return "outside_lps_domain", metrics
	return None, metrics


def kalman_smooth_one(sub: pd.DataFrame, smooth: Mapping[str, Any]) -> pd.DataFrame:
	"""Retain the v5.2 RTS output schema, with irregular-time support."""
	sub = sub.sort_values("frame").copy()
	if len(sub) < 3:
		sub["lon_smooth"] = sub["lon_detected"]
		sub["lat_smooth"] = sub["lat_detected"]
		sub["track_u_ms"] = np.nan
		sub["track_v_ms"] = np.nan
		sub["centre_residual_km"] = 0.0
		return sub
	lon0 = float(sub["lon_detected"].mean())
	lat0 = float(sub["lat_detected"].mean())
	x = (sub["lon_detected"].to_numpy(float) - lon0) * 111.32 * math.cos(math.radians(lat0))
	y = (sub["lat_detected"].to_numpy(float) - lat0) * 110.57
	frames = sub["frame"].to_numpy(float)
	n = len(sub)
	state = np.zeros((n, 4), dtype=float)
	cov = np.zeros((n, 4, 4), dtype=float)
	state[0] = [x[0], y[0], 0.0, 0.0]
	cov[0] = np.diag([50.0, 50.0, 50.0, 50.0]) ** 2
	q_acc = float(smooth.get("accel_sigma_kmh2", 8.0))
	predicted_state = np.zeros_like(state)
	predicted_cov = np.zeros_like(cov)
	for k in range(1, n):
		dt = max(1.0e-6, float(frames[k] - frames[k - 1]))
		F = np.array([[1, 0, dt, 0], [0, 1, 0, dt], [0, 0, 1, 0], [0, 0, 0, 1]], dtype=float)
		G = np.array([[0.5 * dt * dt, 0], [0, 0.5 * dt * dt], [dt, 0], [0, dt]], dtype=float)
		Q = (q_acc ** 2) * (G @ G.T)
		pred = F @ state[k - 1]
		Ppred = F @ cov[k - 1] @ F.T + Q
		predicted_state[k] = pred
		predicted_cov[k] = Ppred
		score = float(sub["centre_score"].iloc[k]) if "centre_score" in sub else 1.0
		heat = float(sub["heat_low_score"].iloc[k]) if "heat_low_score" in sub else 0.0
		if not np.isfinite(score):
			score = 0.25
		if not np.isfinite(heat):
			heat = 0.0
		obs_sigma = float(np.clip(
			float(smooth.get("obs_sigma_base_km", 42.0)) / math.sqrt(max(score, 0.25))
			+ float(smooth.get("obs_heat_low_penalty_km", 15.0)) * max(heat, 0.0),
			float(smooth.get("obs_sigma_min_km", 12.0)),
			float(smooth.get("obs_sigma_max_km", 95.0)),
		))
		H = np.array([[1, 0, 0, 0], [0, 1, 0, 0]], dtype=float)
		R = np.diag([obs_sigma, obs_sigma]) ** 2
		S = H @ Ppred @ H.T + R
		K = Ppred @ H.T @ np.linalg.pinv(S)
		state[k] = pred + K @ (np.array([x[k], y[k]]) - H @ pred)
		cov[k] = (np.eye(4) - K @ H) @ Ppred
	for k in range(n - 2, -1, -1):
		dt = max(1.0e-6, float(frames[k + 1] - frames[k]))
		F = np.array([[1, 0, dt, 0], [0, 1, 0, dt], [0, 0, 1, 0], [0, 0, 0, 1]], dtype=float)
		Ppred = predicted_cov[k + 1]
		if not np.any(Ppred):
			Ppred = F @ cov[k] @ F.T
		C = cov[k] @ F.T @ np.linalg.pinv(Ppred)
		state[k] = state[k] + C @ (state[k + 1] - predicted_state[k + 1])
		cov[k] = cov[k] + C @ (cov[k + 1] - Ppred) @ C.T
	sub["lon_smooth"] = lon0 + state[:, 0] / (111.32 * max(0.2, math.cos(math.radians(lat0))))
	sub["lat_smooth"] = lat0 + state[:, 1] / 110.57
	sub["track_u_ms"] = state[:, 2] / 3.6
	sub["track_v_ms"] = state[:, 3] / 3.6
	residuals = [
		_distance_km(raw_lon, raw_lat, smooth_lon, smooth_lat)
		for raw_lon, raw_lat, smooth_lon, smooth_lat in zip(sub["lon_detected"], sub["lat_detected"], sub["lon_smooth"], sub["lat_smooth"])
	]
	sub["centre_residual_km"] = residuals
	return sub


def _insert_posterior_gap_rows(
	sub: pd.DataFrame,
	track_id: int,
	ca: CandidateArrays,
	config: Mapping[str, Any],
	first_mature: int,
	last_mature: int,
) -> pd.DataFrame:
	"""Insert clearly flagged hourly posterior positions through permitted gaps.

	Meteorological candidate diagnostics are deliberately left missing on these
	rows.  They are state estimates, never relabelled as detections.
	"""
	work = sub.sort_values("frame").copy()
	work["position_source"] = "observed"
	work["posterior_gap_hours"] = 0.0
	work["posterior_fraction"] = 0.0
	work["position_sigma_km"] = [
		float(ca.obs_sigma[int(row_id)]) if np.isfinite(row_id) and 0 <= int(row_id) < len(ca.obs_sigma) else np.nan
		for row_id in pd.to_numeric(work.get("row_id", pd.Series(np.nan, index=work.index)), errors="coerce")
	]
	if not bool(config.get("emit_posterior_gap_rows", True)) or len(work) < 2:
		return work
	cadence = float(config["nominal_cadence_hours"])
	maximum_gap = float(config["posterior_max_gap_hours"])
	process_scale = float(config["posterior_process_sigma_km_per_sqrt_hour"])
	rows: list[dict[str, Any]] = []
	records = list(work.to_dict(orient="records"))
	for position, left in enumerate(records):
		rows.append(left)
		if position == len(records) - 1:
			continue
		right = records[position + 1]
		gap = float(right["frame"] - left["frame"])
		if gap <= cadence + 1.0e-9 or gap > maximum_gap + 1.0e-9:
			continue
		steps = int(round(gap / cadence))
		if not math.isclose(steps * cadence, gap, abs_tol=1.0e-6):
			continue
		left_time = pd.Timestamp(left["time"])
		left_sigma = float(left.get("position_sigma_km", np.nan))
		right_sigma = float(right.get("position_sigma_km", np.nan))
		if not np.isfinite(left_sigma):
			left_sigma = float(config["observation_sigma_base_km"])
		if not np.isfinite(right_sigma):
			right_sigma = float(config["observation_sigma_base_km"])
		dx, dy = _delta_xy_km(float(left["lon_smooth"]), float(left["lat_smooth"]), float(right["lon_smooth"]), float(right["lat_smooth"]))
		for step in range(1, steps):
			fraction = step / steps
			frame = float(left["frame"]) + step * cadence
			lon = float(left["lon_smooth"]) + fraction * (float(right["lon_smooth"]) - float(left["lon_smooth"]))
			lat = float(left["lat_smooth"]) + fraction * (float(right["lat_smooth"]) - float(left["lat_smooth"]))
			timestamp = left_time + pd.Timedelta(hours=step * cadence)
			posterior = {column: np.nan for column in work.columns}
			for column, value in left.items():
				if column.startswith("track_") or column.startswith("lps53_") or column in ("track_id", "reject_reason", "genesis_frame"):
					posterior[column] = value
			posterior.update({
				"track_id": track_id,
				"candidate_uid": f"posterior:{track_id}:{frame:g}",
				"time": timestamp,
				"frame": int(frame) if float(frame).is_integer() else frame,
				"year": int(timestamp.year),
				"month": int(timestamp.month),
				"day": int(timestamp.day),
				"hour": int(timestamp.hour),
				"lon": lon,
				"lat": lat,
				"lon_detected": np.nan,
				"lat_detected": np.nan,
				"lon_smooth": lon,
				"lat_smooth": lat,
				"track_u_ms": dx / gap / 3.6,
				"track_v_ms": dy / gap / 3.6,
				"centre_residual_km": np.nan,
				"position_source": "interpolated",
				"posterior_gap_hours": gap,
				"posterior_fraction": fraction,
				"association_kind": "gap_posterior",
				"association_cost": np.nan,
				"association_margin": np.nan,
				"association_residual_km": np.nan,
				"association_gate_km": np.nan,
				"life_stage": "seed" if frame < first_mature else ("post_mature" if frame > last_mature else "mature"),
				"source_file": "<posterior>",
			})
			process = process_scale * math.sqrt(max(0.0, gap * fraction * (1.0 - fraction)))
			posterior["position_sigma_km"] = math.sqrt(((1.0 - fraction) * left_sigma) ** 2 + (fraction * right_sigma) ** 2 + process ** 2)
			rows.append(posterior)
	return pd.DataFrame(rows).sort_values("frame").reset_index(drop=True)


def materialise(
	groups: Sequence[TrackGroup],
	ca: CandidateArrays,
	params: Mapping[str, Any],
	config: Mapping[str, Any],
	candidate_audit: Mapping[int, Mapping[str, Any]],
	*,
	no_smoothing: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, int]]:
	accepted_groups: list[tuple[TrackGroup, dict[str, Any]]] = []
	rejected_parts: list[pd.DataFrame] = []
	reason_counts: dict[str, int] = defaultdict(int)
	for group in groups:
		reason, metrics = acceptance_reason(group, ca, config)
		indices = _ordered_unique_indices(group.indices, ca)
		if reason:
			reason_counts[reason] += 1
			sub = ca.df.iloc[indices].copy()
			sub["reject_reason"] = reason
			for key, value in metrics.items():
				sub[f"track_{key}"] = value
			rejected_parts.append(sub)
		else:
			accepted_groups.append((group, metrics))
	out_parts: list[pd.DataFrame] = []
	accepted_groups.sort(key=lambda item: (item[1]["start_frame"], item[1]["end_frame"]))
	for track_id, (group, metrics) in enumerate(accepted_groups):
		indices = _ordered_unique_indices(group.indices, ca)
		sub = ca.df.iloc[indices].sort_values("frame").copy()
		sub["track_id"] = track_id
		sub["lon_detected"] = sub["lon"].astype(float)
		sub["lat_detected"] = sub["lat"].astype(float)
		if no_smoothing:
			sub["lon_smooth"] = sub["lon_detected"]
			sub["lat_smooth"] = sub["lat_detected"]
			sub["track_u_ms"] = np.nan
			sub["track_v_ms"] = np.nan
			sub["centre_residual_km"] = 0.0
		else:
			sub = kalman_smooth_one(sub, params.get("smooth", DEFAULT_PARAMS["smooth"]))
		sub["lon"] = sub["lon_smooth"]
		sub["lat"] = sub["lat_smooth"]
		mature_frames = sub.loc[sub["is_mature_detection"] == 1, "frame"]
		if len(mature_frames):
			first_mature, last_mature = int(mature_frames.min()), int(mature_frames.max())
		else:
			first_mature, last_mature = int(sub["frame"].min()), int(sub["frame"].max())
		sub["life_stage"] = np.where(sub["frame"] < first_mature, "seed", np.where(sub["frame"] > last_mature, "post_mature", "mature"))
		sub["genesis_frame"] = first_mature
		if "imd_category_raw" not in sub.columns:
			sub["imd_category_raw"] = [imd_category(wind, deficit) for wind, deficit in zip(sub["max_wind"], sub["pressure_deficit_hpa"])]
		sub["imd_category"] = persistent_category(
			sub["imd_category_raw"],
			int(config["category_persistence_hours"]),
			sub["frame"],
			nominal_cadence_hours=float(config["nominal_cadence_hours"]),
		)
		sub["imd_label"] = sub["imd_category"].map(GRADE_LABELS).fillna("unknown")
		sub["position_source"] = "observed"
		sub["lps53_member_tracklets"] = ";".join(map(str, group.member_tracklets))
		for key, value in metrics.items():
			sub[f"track_{key}"] = value
		audit_rows = [candidate_audit.get(int(index), {}) for index in indices]
		for name in (
			"association_kind",
			"association_cost",
			"association_margin",
			"association_residual_km",
			"association_gate_km",
			"association_tracklet_id",
		):
			sub[name] = [row.get(name, np.nan) for row in audit_rows]
		margin_values = pd.to_numeric(sub["association_margin"], errors="coerce").to_numpy(float)
		sub["association_probability"] = np.where(
			np.isfinite(margin_values),
			1.0 / (1.0 + np.exp(-np.clip(margin_values, -30.0, 30.0))),
			np.nan,
		)
		sub["reject_reason"] = "accepted"
		sub = _insert_posterior_gap_rows(sub, track_id, ca, config, first_mature, last_mature)
		out_parts.append(sub)
	accepted = pd.concat(out_parts, ignore_index=True, sort=False) if out_parts else pd.DataFrame(columns=EMPTY_ACCEPTED_COLUMNS)
	rejected = pd.concat(rejected_parts, ignore_index=True, sort=False) if rejected_parts else pd.DataFrame(columns=EMPTY_REJECTED_COLUMNS)
	if len(accepted):
		front = [
			"track_id", "time", "lon", "lat", "lon_detected", "lat_detected", "lon_smooth", "lat_smooth",
			"life_stage", "imd_category", "imd_label", "imd_category_raw", "centre_score", "candidate_quality",
			"heat_low_score", "is_mature_detection", "centre_residual_km", "position_source",
			"association_kind", "association_cost", "association_margin", "association_probability", "association_residual_km", "association_gate_km",
			"position_sigma_km", "posterior_gap_hours", "posterior_fraction",
			"track_duration_hours", "track_observed_support_hours", "track_mature_support_hours", "track_occupancy_fraction",
		]
		front = [column for column in front if column in accepted.columns]
		accepted = accepted[front + [column for column in accepted.columns if column not in front]]
	return accepted, rejected, dict(reason_counts)


def _stitch_records(
	edges: Sequence[StitchEdge],
	groups: Sequence[TrackGroup],
	ca: CandidateArrays,
) -> list[dict[str, Any]]:
	records: list[dict[str, Any]] = []
	for edge in edges:
		source = groups[edge.source] if edge.source < len(groups) else None
		target = groups[edge.target] if edge.target < len(groups) else None
		left = source.last(ca) if source is not None else None
		right = target.first(ca) if target is not None else None
		records.append({
			"link_type": "global_tracklet_stitch",
			"source_group_id": source.group_id if source is not None else edge.source,
			"target_group_id": target.group_id if target is not None else edge.target,
			"source_tracklet_id": ";".join(map(str, source.member_tracklets)) if source is not None else edge.source,
			"target_tracklet_id": ";".join(map(str, target.member_tracklets)) if target is not None else edge.target,
			"source_candidate_uid": ca.df.iloc[left]["candidate_uid"] if left is not None else np.nan,
			"target_candidate_uid": ca.df.iloc[right]["candidate_uid"] if right is not None else np.nan,
			"source_time": ca.df.iloc[left]["time"] if left is not None else np.nan,
			"target_time": ca.df.iloc[right]["time"] if right is not None else np.nan,
			"source_frame": int(ca.frame[left]) if left is not None else np.nan,
			"target_frame": int(ca.frame[right]) if right is not None else np.nan,
			"source_lon": float(ca.lon[left]) if left is not None else np.nan,
			"source_lat": float(ca.lat[left]) if left is not None else np.nan,
			"target_lon": float(ca.lon[right]) if right is not None else np.nan,
			"target_lat": float(ca.lat[right]) if right is not None else np.nan,
			"gap_hours": edge.gap_hours,
			"cost": edge.cost,
			"benefit": edge.benefit,
			"forward_residual_km": edge.forward_residual_km,
			"backward_residual_km": edge.backward_residual_km,
			"heading_difference_deg": edge.heading_difference_deg,
			"feature_cost": edge.feature_cost,
			"bridge_support_fraction": edge.bridge_support_fraction,
			"bridge_support_median_distance_km": edge.bridge_support_median_distance_km,
			"bridge_support_exclusive_fraction": edge.bridge_support_exclusive_fraction,
			"bridge_support_exclusive_median_distance_km": edge.bridge_support_exclusive_median_distance_km,
			"bridge_support_competing_fraction": edge.bridge_support_competing_fraction,
			"bridge_support_competing_group_count": edge.bridge_support_competing_group_count,
			"merge_split_ambiguous": edge.merge_split_ambiguous,
			"ambiguity_margin": edge.ambiguity_margin,
			"selected": edge.selected,
			"reason": edge.reason,
		})
	return records


def link_candidate_dataframe(
	df: pd.DataFrame,
	params: Mapping[str, Any] | None = None,
	*,
	no_smoothing: bool = False,
	no_stitch: bool = False,
	no_duplicate_collapse: bool = False,
	verbose: bool = False,
	max_active: int = 0,
) -> LinkResult:
	if params is None:
		params = load_lps53_params(None)
	elif "link53" not in params:
		params = deep_update(load_lps53_params(None), params)
	config = params["link53"]
	prepared = prepare_candidate_dataframe(df, params)
	ca = CandidateArrays.from_df(prepared, config)
	tracklets, first_audit, candidate_audit = first_pass_tracklets(ca, config, verbose=verbose, max_active=max_active)
	groups = [_group_from_tracklet(tracklet, ca) for tracklet in tracklets]
	for row in first_audit:
		row["audit_stage"] = "first_pass"
	links: list[dict[str, Any]] = list(first_audit)
	duplicate_decisions_1: list[dict[str, Any]] = []
	pre_stitch_duplicate_collapse_count = 0
	if not no_duplicate_collapse:
		before = len(groups)
		groups, duplicate_decisions_1 = resolve_overlapping_duplicates(
			groups,
			ca,
			config,
			allow_complementary=bool(
				config.get("duplicate_complementary_pre_stitch_enabled", True)
			),
		)
		pre_stitch_duplicate_collapse_count = before - len(groups)
		for row in duplicate_decisions_1:
			row["audit_stage"] = "pre_stitch_duplicate_resolution"
		links.extend(duplicate_decisions_1)
	stitch_edges: list[StitchEdge] = []
	if not no_stitch:
		pre_stitch_groups = list(groups)
		groups, stitch_edges = stitch_groups_global(groups, ca, config)
		stitch_records = _stitch_records(stitch_edges, pre_stitch_groups, ca)
		for row in stitch_records:
			row["audit_stage"] = "global_path_cover"
		links.extend(stitch_records)
	duplicate_decisions_2: list[dict[str, Any]] = []
	post_stitch_duplicate_collapse_count = 0
	if not no_duplicate_collapse:
		before = len(groups)
		groups, duplicate_decisions_2 = resolve_overlapping_duplicates(
			groups,
			ca,
			config,
			allow_complementary=True,
		)
		post_stitch_duplicate_collapse_count = before - len(groups)
		for row in duplicate_decisions_2:
			row["audit_stage"] = "post_stitch_duplicate_resolution"
			links.extend(duplicate_decisions_2)
	groups, domain_buffer_stats = split_groups_at_domain_buffer(groups, ca, config)
	accepted, rejected, rejection_reasons = materialise(groups, ca, params, config, candidate_audit, no_smoothing=no_smoothing)
	links_df = pd.DataFrame(links)
	if len(links_df):
		links_df = links_df.reindex(columns=LINK_AUDIT_COLUMNS + [column for column in links_df.columns if column not in LINK_AUDIT_COLUMNS])
	else:
		links_df = pd.DataFrame(columns=LINK_AUDIT_COLUMNS)
	summary = {
		"linker_version": str(config.get("linker_version", "5.3")),
		"candidate_rows": int(len(prepared)),
		"first_pass_tracklets": int(len(tracklets)),
		"pre_stitch_duplicate_collapses": int(pre_stitch_duplicate_collapse_count),
		"viable_stitch_edges": int(sum(edge.reason == "viable" for edge in stitch_edges)),
		"selected_stitch_edges": int(sum(edge.selected for edge in stitch_edges)),
		"post_stitch_duplicate_collapses": int(post_stitch_duplicate_collapse_count),
		**domain_buffer_stats,
		"final_groups": int(len(groups)),
		"accepted_tracks": int(accepted["track_id"].nunique()) if len(accepted) else 0,
		"accepted_observations": int((accepted["position_source"] == "observed").sum()) if len(accepted) else 0,
		"posterior_gap_positions": int((accepted["position_source"] == "interpolated").sum()) if len(accepted) else 0,
		"accepted_output_rows": int(len(accepted)),
		"rejected_groups_by_reason": rejection_reasons,
		"nominal_cadence_hours": float(config["nominal_cadence_hours"]),
	}
	if len(accepted):
		track_level = accepted.groupby("track_id", sort=False).head(1)
		summary["median_track_occupancy_fraction"] = float(track_level["track_occupancy_fraction"].median())
		summary["median_track_duration_hours"] = float(track_level["track_duration_hours"].median())
	return LinkResult(accepted, rejected, links_df, summary, groups)


def parse_args() -> argparse.Namespace:
	parser = argparse.ArgumentParser(description="Probabilistic v5.3 LPS candidate linker.", allow_abbrev=False)
	parser.add_argument("--candidates-glob", default="parts_v5_3/candidates-*.csv")
	parser.add_argument("--candidate-list")
	parser.add_argument("--tuning-light", action="store_true")
	parser.add_argument("--params")
	parser.add_argument("--out", default="../tracks/lps_v5_3.csv")
	parser.add_argument("--rejected-out")
	parser.add_argument("--links-out")
	parser.add_argument("--summary-out")
	parser.add_argument("--no-smoothing", action="store_true")
	parser.add_argument("--no-stitch", action="store_true")
	parser.add_argument("--no-duplicate-collapse", action="store_true")
	parser.add_argument("--verbose", action="store_true")
	parser.add_argument("--max-active", type=int, default=0)
	return parser.parse_args()


def atomic_csv(frame: pd.DataFrame, path: Path) -> None:
	path.parent.mkdir(parents=True, exist_ok=True)
	temporary = path.with_name(path.name + f".tmp-{os.getpid()}")
	frame.to_csv(temporary, index=False)
	temporary.replace(path)


def atomic_json(path: Path, payload: Mapping[str, Any]) -> None:
	path.parent.mkdir(parents=True, exist_ok=True)
	temporary = path.with_name(path.name + f".tmp-{os.getpid()}")
	temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
	temporary.replace(path)


def main() -> None:
	args = parse_args()
	params = load_lps53_params(args.params)
	files = candidate_paths(args.candidates_glob, args.candidate_list)
	df = read_candidates(files, params, light=args.tuning_light, verbose=args.verbose)
	result = link_candidate_dataframe(
		df,
		params,
		no_smoothing=args.no_smoothing,
		no_stitch=args.no_stitch,
		no_duplicate_collapse=args.no_duplicate_collapse,
		verbose=args.verbose,
		max_active=args.max_active,
	)
	out = Path(args.out)
	atomic_csv(result.accepted, out)
	rejected_out = Path(args.rejected_out) if args.rejected_out else out.with_name(out.stem + "-rejected.csv")
	atomic_csv(result.rejected, rejected_out)
	links_out = Path(args.links_out) if args.links_out else out.with_name(out.stem + "-links.csv")
	atomic_csv(result.links, links_out)
	summary_out = Path(args.summary_out) if args.summary_out else out.with_name(out.stem + "-summary.json")
	atomic_json(summary_out, result.summary)
	print(json.dumps(result.summary, indent=2, sort_keys=True))


if __name__ == "__main__":
	main()
