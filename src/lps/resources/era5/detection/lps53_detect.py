#!/usr/bin/env python3
"""LPS v5.3 object-aware monthly candidate detector.

This detector deliberately writes a permissive observation cache.  Catalogue
acceptance, heat-low rejection and final identity belong after association; a
linker cannot recover a vortex observation which the detector discarded.

The v5.2 candidate columns are retained for compatibility.  Additional columns
describe the connected dynamical object, centre uncertainty/provenance,
steering validity, terrain/input validity and the legacy gates which would have
deleted an observation.
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import os
import sys
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter, label, maximum_filter

from lps52_common import (
	Aux3HConfig,
	CANDIDATE_COLUMNS,
	DEFAULT_AUX3H_DIR,
	DEFAULT_PRECIP_DIR,
	DEFAULT_SFC_DIR,
	DEFAULT_VORT_DIR,
	GRADE_LABELS,
	PRECIP_NAMES,
	annulus_mask,
	candidate_month_file,
	extract_hourly_arrays,
	get_time_index,
	get_var,
	haversine_km,
	imd_category,
	load_aux3h_arrays,
	load_params,
	local_diagnostics,
	month_id,
	open_dataset,
	open_hourly_inputs,
	precip_to_hourly_mm,
	subgrid_peak,
	to_pressure_hpa,
	validate_hourly_month_time_axis,
	window_indices,
)
from lps53_static import estimate_surface_pressure_hpa, load_static_surface_fields


LOGGER = logging.getLogger("lps53.detect")


V53_DEFAULTS: dict[str, Any] = {
	# Dynamical-object definition.  Values are in the existing 1e-5 s-1
	# vorticity units and kilometres respectively.
	"object_vort_floor": 0.16,
	"object_min_gridcells": 1,
	"object_centroid_blend": 0.65,
	"object_peak_min_separation_km": 140.0,
	"object_peak_min_prominence": 0.08,
	"inner_smooth_km": 100.0,
	"outer_smooth_km": 610.0,
	"vertical_smooth_km": 135.0,
	"filter_min_valid_weight": 0.35,
	"renormalise_optional_score_weights": True,
	"max_optional_score_renormalisation": 2.5,
	# The v5.2 global max_candidates_per_time is intentionally not a
	# scientific cap in v5.3.  These are emergency safety controls only.
	# Limit the observation cache to the scientific LPS domain plus a generous
	# 15-degree association halo.  The source grid is much wider (30--165 E),
	# so applying the emergency cap before this filter would let unrelated
	# systems crowd out weak South Asian observations.
	"candidate_domain_lon_min": 50.0,
	"candidate_domain_lon_max": 115.0,
	"candidate_domain_lat_min": -15.0,
	"candidate_domain_lat_max": 45.0,
	"candidate_tile_deg": 8.0,
	"max_candidates_per_tile": 0,
	"hard_max_candidates_per_time": 128,
	# A complete previous 23-h halo is normally loaded.  If it is not
	# available, incomplete accumulations are missing rather than dry.
	"precip_min_valid_hours_for_score": 24,
	"precip_min_valid_hours_for_heat_low": 24,
	# Environmental steering is sampled outside the rotating core.
	"steering_annulus_inner_km": 200.0,
	"steering_annulus_outer_km": 600.0,
	"steering_trim_quantile": 0.90,
	"steering_min_points_per_level": 12,
	"pressure_level_surface_buffer_hpa": 20.0,
	# Estimated pressure and terrain masks are audit-first.  Enabling them in
	# detector physics moved marginal reference systems outside the oracle gate;
	# weak candidates are safer to filter after association than to delete here.
	"use_estimated_surface_pressure_for_level_validity": False,
	"use_orography_for_mslp_score": False,
	"mslp_max_orography_m": 1500.0,
}


AUDIT_COLUMNS = [
	"candidate_uid",
	"detector_version",
	"centre_method",
	"candidate_rank_frame",
	"candidate_tile",
	"candidate_tile_rank",
	"candidate_count_pre_domain",
	"candidate_count_pre_cap",
	"candidate_count_post_cap",
	"legacy_max_candidates_per_time",
	"hard_candidate_safety_cap",
	"object_id_frame",
	"parent_object_id_frame",
	"object_n_gridcells",
	"object_area_km2",
	"object_equivalent_radius_km",
	"object_peak_vort_band",
	"object_mean_vort_band",
	"object_integrated_vort_km2",
	"object_score_max",
	"object_threshold_vort_band",
	"object_peak_count",
	"object_peak_number",
	"object_eccentricity",
	"object_major_axis_km",
	"object_minor_axis_km",
	"object_orientation_deg",
	"object_centroid_lon",
	"object_centroid_lat",
	"object_peak_lon",
	"object_peak_lat",
	"object_bbox_lon_min",
	"object_bbox_lon_max",
	"object_bbox_lat_min",
	"object_bbox_lat_max",
	"centre_inside_object",
	"centre_snapped_to_object",
	"centre_peak_to_centroid_km",
	"centre_sigma_major_km",
	"centre_sigma_minor_km",
	"centre_uncertainty_orientation_deg",
	"score_component_vort_centre",
	"score_component_low_centre",
	"score_component_deep_centre",
	"score_component_moist_centre",
	"score_component_precip_centre",
	"score_low_valid",
	"score_deep_valid",
	"score_moist_valid",
	"score_precip_valid",
	"score_available_weight_fraction",
	"score_optional_weight_renormalisation",
	"precip_history_complete",
	"precip_used_in_score",
	"steering_is_missing",
	"steering_valid_levels",
	"steering_valid_points",
	"steering_spread_ms",
	"steering_annulus_inner_km",
	"steering_annulus_outer_km",
	"steering_u_850_ms",
	"steering_v_850_ms",
	"steering_spread_850_ms",
	"steering_n_850",
	"steering_u_700_ms",
	"steering_v_700_ms",
	"steering_spread_700_ms",
	"steering_n_700",
	"steering_u_500_ms",
	"steering_v_500_ms",
	"steering_spread_500_ms",
	"steering_n_500",
	"heat_low_feature_fraction",
	"passes_mature_physics",
	"passes_legacy_emit_gate",
	"legacy_emit_reasons",
	"retention_reason",
	"candidate_quality_missing_components",
	"aux_fields_available",
	"surface_pressure_available",
	"surface_pressure_estimate_available",
	"estimated_pressure_used_for_level_validity",
	"orography_used_for_mslp_score",
	"pressure_level_validity_source",
	"orography_available",
	"land_fraction_available",
	"surface_pressure_hpa",
	"surface_pressure_estimate_hpa",
	"orography_m",
	"land_fraction",
	"valid_850_at_centre",
	"valid_700_at_centre",
	"valid_500_at_centre",
	"estimated_valid_850_at_centre",
	"estimated_valid_700_at_centre",
	"estimated_valid_500_at_centre",
]


OUTPUT_COLUMNS = list(dict.fromkeys(CANDIDATE_COLUMNS + AUDIT_COLUMNS))


def parse_args() -> argparse.Namespace:
	p = argparse.ArgumentParser(description="Detect v5.3 object-aware LPS candidates for one ERA5 month.", allow_abbrev=False)
	p.add_argument("month", nargs="?", help="YYYYMM or YYYYMM.nc")
	p.add_argument("--params", help="JSON parameter file; unknown v5.3 detect keys are accepted")
	p.add_argument("--write-default-params", help="Write defaults including v5.3 detector keys and exit")
	p.add_argument("--vort-dir", default=DEFAULT_VORT_DIR)
	p.add_argument("--precip-dir", default=DEFAULT_PRECIP_DIR)
	p.add_argument("--sfc-dir", default=DEFAULT_SFC_DIR)
	p.add_argument("--static-file", help="Fixed geopotential/land-sea-mask NetCDF on the hourly grid")
	p.add_argument("--aux-dir", default=DEFAULT_AUX3H_DIR)
	p.add_argument("--no-aux", action="store_true")
	p.add_argument("--aux-nonstrict", action="store_true")
	p.add_argument("--out-dir", default="parts_v5_3")
	p.add_argument("--quiet", action="store_true")
	p.add_argument("--very-verbose", action="store_true")
	p.add_argument("--debug", action="store_true")
	p.add_argument("--log-file")
	p.add_argument("--progress-every", type=int, default=24)
	p.add_argument("--candidate-log-limit", type=int, default=8)
	p.add_argument("--peak-log-limit", type=int, default=8)
	p.add_argument("--array-stats", action="store_true")
	p.add_argument("--profile", action="store_true")
	return p.parse_args()


def configure_logging(args: argparse.Namespace) -> None:
	level = logging.ERROR if args.quiet else logging.INFO
	if args.debug or args.very_verbose:
		level = logging.DEBUG
	handlers: list[logging.Handler] = [logging.StreamHandler(sys.stdout)]
	if args.log_file:
		Path(args.log_file).parent.mkdir(parents=True, exist_ok=True)
		handlers.append(logging.FileHandler(args.log_file))
	logging.basicConfig(
		level=level,
		format="%(asctime)s | %(levelname)-7s | %(message)s",
		handlers=handlers,
		force=True,
	)


def with_v53_defaults(params: Mapping[str, Any]) -> dict[str, Any]:
	out = dict(params)
	for key, value in V53_DEFAULTS.items():
		out.setdefault(key, value)
	return out


def write_v53_defaults(path: str | Path) -> None:
	params = load_params(None)
	params["detect"].update(V53_DEFAULTS)
	Path(path).write_text(json.dumps(params, indent=2, sort_keys=True) + "\n")


def previous_month(yyyymm: str) -> str:
	year = int(yyyymm[:4])
	month = int(yyyymm[4:]) - 1
	if month == 0:
		year -= 1
		month = 12
	return f"{year:04d}{month:02d}"


def _sigma_gridpoints(lats: np.ndarray, lons: np.ndarray, sigma_km: float) -> tuple[float, float]:
	lat_res = float(np.nanmedian(np.abs(np.diff(lats))))
	lon_res = float(np.nanmedian(np.abs(np.diff(lons))))
	lat_ref = float(np.nanmedian(lats))
	sy = max(sigma_km / 110.57 / lat_res, 0.01)
	sx = max(sigma_km / (111.32 * max(0.2, math.cos(math.radians(lat_ref)))) / lon_res, 0.01)
	return sy, sx


def nan_gaussian_xy(
	arr: np.ndarray,
	lats: np.ndarray,
	lons: np.ndarray,
	sigma_km: float,
	min_valid_weight: float = 0.35,
) -> np.ndarray:
	"""NaN-safe horizontal Gaussian smoothing with approximate metric scales."""
	a = np.asarray(arr, dtype=np.float32)
	valid = np.isfinite(a)
	sy, sx = _sigma_gridpoints(lats, lons, sigma_km)
	sigma = (0.0, sy, sx) if a.ndim == 3 else (sy, sx)
	num = gaussian_filter(np.where(valid, a, 0.0), sigma=sigma, mode="reflect")
	den = gaussian_filter(valid.astype(np.float32), sigma=sigma, mode="reflect")
	with np.errstate(invalid="ignore", divide="ignore"):
		out = num / den
	out[den < float(min_valid_weight)] = np.nan
	return out.astype(np.float32)


def rolling_precip24(
	current: np.ndarray,
	history: np.ndarray | None = None,
	*,
	window: int = 24,
	min_valid_hours: int = 24,
) -> tuple[np.ndarray, np.ndarray]:
	"""Return target-period trailing sums and per-grid valid-hour counts.

	`history` should contain up to the preceding `window - 1` consecutive hours,
	with missing source hours represented by NaN.  Incomplete windows are emitted
	as NaN, never as artificially dry accumulations.
	"""
	cur = np.asarray(current, dtype=np.float32)
	if cur.ndim != 3:
		raise ValueError("current precipitation must have shape time, latitude, longitude")
	if history is None:
		hist = np.empty((0,) + cur.shape[1:], dtype=np.float32)
	else:
		hist = np.asarray(history, dtype=np.float32)
		if hist.ndim != 3 or hist.shape[1:] != cur.shape[1:]:
			raise ValueError("history precipitation grid does not match current")
		if hist.shape[0] > window - 1:
			hist = hist[-(window - 1):]
	combo = np.concatenate([hist, cur], axis=0)
	valid = np.isfinite(combo)
	data = np.where(valid, combo, 0.0).astype(np.float64)
	csum = np.concatenate([np.zeros((1,) + cur.shape[1:], dtype=np.float64), np.cumsum(data, axis=0)], axis=0)
	ccount = np.concatenate([np.zeros((1,) + cur.shape[1:], dtype=np.int16), np.cumsum(valid, axis=0, dtype=np.int16)], axis=0)
	out = np.empty_like(cur, dtype=np.float32)
	counts = np.empty_like(cur, dtype=np.uint8)
	nhist = hist.shape[0]
	for k in range(cur.shape[0]):
		end = nhist + k + 1
		start = max(0, end - window)
		s = csum[end] - csum[start]
		c = ccount[end] - ccount[start]
		out[k] = np.where(c >= min_valid_hours, s, np.nan).astype(np.float32)
		counts[k] = np.minimum(c, 255).astype(np.uint8)
	return out, counts


def load_previous_precip_history(
	yyyymm: str,
	precip_dir: str | Path,
	current_start: pd.Timestamp,
	lats: np.ndarray,
	lons: np.ndarray,
	window: int = 24,
) -> np.ndarray:
	"""Load a fixed, timestamp-aligned previous-hour halo, filling gaps with NaN."""
	shape = (window - 1, len(lats), len(lons))
	history = np.full(shape, np.nan, dtype=np.float32)
	path = candidate_month_file(precip_dir, previous_month(yyyymm))
	if path is None:
		return history
	ds = open_dataset(path)
	try:
		if not np.allclose(ds["latitude"].values, lats) or not np.allclose(ds["longitude"].values, lons):
			raise ValueError(f"previous precipitation grid does not match current grid: {path}")
		times = validate_hourly_month_time_axis(
			get_time_index(ds),
			previous_month(yyyymm),
			f"previous-month precipitation ({path})",
			allow_known_194001_precip_gap=True,
		)
		values = precip_to_hourly_mm(get_var(ds, PRECIP_NAMES))
		wanted = pd.date_range(current_start - pd.Timedelta(hours=window - 1), current_start - pd.Timedelta(hours=1), freq="h")
		positions = {pd.Timestamp(t): i for i, t in enumerate(times)}
		for k, t in enumerate(wanted):
			idx = positions.get(pd.Timestamp(t))
			if idx is not None:
				history[k] = values[idx]
	finally:
		ds.close()
	return history


def prepare_precip24(
	yyyymm: str,
	arrays: dict[str, np.ndarray],
	times: pd.DatetimeIndex,
	lats: np.ndarray,
	lons: np.ndarray,
	precip_dir: str | Path,
	p: Mapping[str, Any],
) -> None:
	current = np.asarray(arrays["prcp_1h"], dtype=np.float32).copy()
	# lps52_common preserves compatibility with the documented 1940-01 source
	# by padding its missing first seven hours. Restore only those inserted
	# values to missing; do not erase genuine data from a future complete file.
	padding_hours = int(np.asarray(arrays.get("prcp_input_padding_hours", 0)).item())
	if padding_hours:
		current[:padding_hours] = np.nan
	history = load_previous_precip_history(yyyymm, precip_dir, pd.Timestamp(times[0]), lats, lons)
	pr24, counts = rolling_precip24(
		current,
		history,
		min_valid_hours=int(p["precip_min_valid_hours_for_score"]),
	)
	arrays["prcp_1h"] = current
	arrays["prcp_24h"] = pr24
	arrays["prcp_24h_count_grid"] = counts
	arrays["prcp_24h_count"] = np.min(counts.reshape((counts.shape[0], -1)), axis=1).astype(np.int16)


def _array_values(da: Any) -> np.ndarray:
	return np.asarray(da.values, dtype=np.float32)


def add_optional_surface_fields(sds: Any, arrays: dict[str, np.ndarray]) -> None:
	sp = get_var(sds, ("sp", "surface_pressure", "pres_sfc"), required=False)
	if sp is not None:
		arrays["sp_hpa"] = to_pressure_hpa(sp)
	lsm = get_var(sds, ("lsm", "land_sea_mask", "land_fraction"), required=False)
	if lsm is not None:
		arrays["land_fraction"] = np.clip(_array_values(lsm), 0.0, 1.0)
	z = get_var(sds, ("z", "orography", "surface_geopotential", "elevation"), required=False)
	if z is not None:
		arr = _array_values(z)
		units = str(z.attrs.get("units", "")).lower().replace(" ", "")
		if "m**2" in units or "m2s-2" in units or np.nanpercentile(np.abs(arr), 95) > 9000.0:
			arr = arr / np.float32(9.80665)
		arrays["orography_m"] = arr.astype(np.float32)


def add_static_surface_fields(
	static_file: str | Path,
	arrays: dict[str, np.ndarray],
	latitudes: np.ndarray,
	longitudes: np.ndarray,
) -> None:
	"""Add grid-validated fixed attributes and a clearly labelled estimate."""
	arrays.update(load_static_surface_fields(static_file, latitudes, longitudes))
	if "sp_hpa" not in arrays:
		arrays["sp_estimate_hpa"] = estimate_surface_pressure_hpa(
			arrays["msl_hpa"],
			arrays["orography_m"],
		)


def _broadcast_static(arr: np.ndarray, shape: tuple[int, int, int]) -> np.ndarray:
	a = np.asarray(arr)
	if a.ndim == 2:
		return np.broadcast_to(a[None, :, :], shape)
	if a.ndim == 3:
		return a
	raise ValueError(f"expected 2-D or 3-D surface field, got {a.shape}")


def apply_pressure_level_validity(arrays: dict[str, np.ndarray], p: Mapping[str, Any]) -> None:
	shape = np.asarray(arrays["vo700"]).shape
	sp = arrays.get("sp_hpa")
	if sp is None and bool(p["use_estimated_surface_pressure_for_level_validity"]):
		sp = arrays.get("sp_estimate_hpa")
	if sp is not None:
		sp3 = _broadcast_static(np.asarray(sp), shape)
	else:
		sp3 = None
	buffer = float(p["pressure_level_surface_buffer_hpa"])
	for level in (850, 700, 500):
		base = arrays.get(f"vo{level}")
		if base is None:
			valid = np.zeros(shape, dtype=bool)
		else:
			valid = np.isfinite(base)
		if sp3 is not None:
			valid &= sp3 >= float(level) + buffer
		arrays[f"valid_{level}"] = valid.astype(np.uint8)
		for prefix in ("vo", "u", "v", "t", "q", "rh"):
			name = f"{prefix}{level}"
			if name in arrays:
				arrays[name] = np.where(valid, arrays[name], np.nan).astype(np.float32)
	# Rebuild the lower-tropospheric core with valid-level weight
	# renormalisation.  Missing 850 hPa over terrain need not kill 700 hPa.
	vo850 = np.asarray(arrays["vo850"], dtype=np.float32)
	vo700 = np.asarray(arrays["vo700"], dtype=np.float32)
	w850 = np.where(np.isfinite(vo850), 0.58, 0.0)
	w700 = np.where(np.isfinite(vo700), 0.42, 0.0)
	den = w850 + w700
	num = np.nan_to_num(vo850) * w850 + np.nan_to_num(vo700) * w700
	vort_core = np.full_like(num, np.nan, dtype=np.float32)
	np.divide(num, den, out=vort_core, where=den > 0.0)
	arrays["vort_core"] = vort_core


def compute_score_v53(
	arrays: dict[str, np.ndarray],
	lats: np.ndarray,
	lons: np.ndarray,
	p: Mapping[str, Any],
) -> np.ndarray:
	min_weight = float(p["filter_min_valid_weight"])
	inner_km = float(p["inner_smooth_km"])
	outer_km = float(p["outer_smooth_km"])
	vertical_km = float(p["vertical_smooth_km"])
	vort = arrays["vort_core"]
	vort_s = nan_gaussian_xy(vort, lats, lons, inner_km, min_weight)
	vort_bg = nan_gaussian_xy(vort, lats, lons, outer_km, min_weight)
	vort_band = vort_s - vort_bg
	arrays["score_vort_smooth"] = vort_s.astype(np.float32)
	arrays["score_vort_band"] = vort_band.astype(np.float32)

	msl_work = np.asarray(arrays["msl_hpa"], dtype=np.float32)
	if "orography_m" in arrays and bool(p["use_orography_for_mslp_score"]):
		oro = _broadcast_static(np.asarray(arrays["orography_m"]), msl_work.shape)
		msl_work = np.where(oro <= float(p["mslp_max_orography_m"]), msl_work, np.nan)
	msl_s = nan_gaussian_xy(msl_work, lats, lons, inner_km, min_weight)
	msl_bg = nan_gaussian_xy(msl_work, lats, lons, outer_km, min_weight)
	msl_anom = msl_s - msl_bg

	vo700_s = nan_gaussian_xy(arrays["vo700"], lats, lons, vertical_km, min_weight)
	vo500_s = nan_gaussian_xy(arrays["vo500"], lats, lons, vertical_km, min_weight)
	vort_component = np.clip(vort_band / float(p["vort_scale"]), -1.5, 5.0)
	low_valid = np.isfinite(msl_anom)
	low_component = np.where(low_valid, np.clip((-msl_anom) / float(p["pressure_scale"]), 0.0, 3.0), 0.0)

	w700 = np.where(np.isfinite(vo700_s), 0.65, 0.0)
	w500 = np.where(np.isfinite(vo500_s), 0.35, 0.0)
	deep_den = w700 + w500
	deep_raw = np.where(
		deep_den > 0.0,
		(np.nan_to_num(vo700_s) * w700 + np.nan_to_num(vo500_s) * w500) / np.maximum(deep_den, 1.0e-6),
		0.0,
	)
	deep_valid = deep_den > 0.0
	deep_component = np.where(deep_valid, np.clip(deep_raw / float(p["deep_scale"]), 0.0, 2.0), 0.0)

	moist_component = np.zeros_like(vort_component, dtype=np.float32)
	moist_valid = np.zeros_like(vort_component, dtype=bool)
	if "q700" in arrays:
		q = nan_gaussian_xy(arrays["q700"], lats, lons, vertical_km, min_weight)
		q_valid = np.isfinite(q)
		q_component = np.clip((q - float(p["q700_offset_gkg"])) / float(p["q700_scale_gkg"]), 0.0, 1.5)
		moist_component = np.where(q_valid, q_component, moist_component)
		moist_valid |= q_valid
	if "rh700" in arrays:
		rh = nan_gaussian_xy(arrays["rh700"], lats, lons, vertical_km, min_weight)
		rh_valid = np.isfinite(rh) & ~moist_valid
		rh_component = np.clip((rh - float(p["rh700_offset_pct"])) / float(p["rh700_scale_pct"]), 0.0, 1.5)
		moist_component = np.where(rh_valid, rh_component, moist_component)
		moist_valid |= rh_valid

	pr24 = np.asarray(arrays["prcp_24h"], dtype=np.float32)
	counts = np.asarray(arrays["prcp_24h_count_grid"], dtype=np.uint8)
	precip_valid = np.isfinite(pr24) & (counts >= int(p["precip_min_valid_hours_for_score"]))
	precip_component = np.where(
		precip_valid,
		np.clip(np.log1p(np.maximum(pr24, 0.0)) / np.log1p(float(p["precip_scale_mm"])), 0.0, 1.5),
		0.0,
	)

	optional_weighted = (
		float(p["weight_pressure"]) * low_component
		+ float(p["weight_deep"]) * deep_component
		+ float(p["weight_moist"]) * moist_component
		+ float(p["weight_precip"]) * precip_component
	)
	arrays["score_component_vort"] = vort_component.astype(np.float32)
	arrays["score_component_low"] = low_component.astype(np.float32)
	arrays["score_component_deep"] = deep_component.astype(np.float32)
	arrays["score_component_moist"] = moist_component.astype(np.float32)
	arrays["score_component_precip"] = precip_component.astype(np.float32)
	arrays["score_valid_low"] = low_valid.astype(np.uint8)
	arrays["score_valid_deep"] = deep_valid.astype(np.uint8)
	arrays["score_valid_moist"] = moist_valid.astype(np.uint8)
	arrays["score_valid_precip"] = precip_valid.astype(np.uint8)
	optional_total = float(p["weight_pressure"]) + float(p["weight_deep"]) + float(p["weight_moist"]) + float(p["weight_precip"])
	available = (
		float(p["weight_pressure"]) * low_valid
		+ float(p["weight_deep"]) * deep_valid
		+ float(p["weight_moist"]) * moist_valid
		+ float(p["weight_precip"]) * precip_valid
	)
	if bool(p["renormalise_optional_score_weights"]):
		renormalisation = np.where(
			available > 0.0,
			np.minimum(optional_total / np.maximum(available, 1.0e-6), float(p["max_optional_score_renormalisation"])),
			0.0,
		)
	else:
		renormalisation = np.where(available > 0.0, 1.0, 0.0)
	score = vort_component + optional_weighted * renormalisation
	score = np.where(np.isfinite(vort_component), score, np.nan)
	arrays["score_available_weight_fraction"] = np.where(optional_total > 0.0, available / optional_total, 1.0).astype(np.float32)
	arrays["score_optional_weight_renormalisation"] = renormalisation.astype(np.float32)
	return score.astype(np.float32)


def gridcell_areas_km2(lats: np.ndarray, lons: np.ndarray) -> np.ndarray:
	"""Approximate spherical grid-cell areas for a rectilinear lat/lon grid."""
	lat = np.asarray(lats, dtype=float)
	lon = np.asarray(lons, dtype=float)
	if len(lat) < 2 or len(lon) < 2:
		return np.ones((len(lat), len(lon)), dtype=float)
	lat_edges = np.empty(len(lat) + 1, dtype=float)
	lat_edges[1:-1] = 0.5 * (lat[:-1] + lat[1:])
	lat_edges[0] = lat[0] - 0.5 * (lat[1] - lat[0])
	lat_edges[-1] = lat[-1] + 0.5 * (lat[-1] - lat[-2])
	dlon = math.radians(float(np.nanmedian(np.abs(np.diff(lon)))))
	row = 6371.0 ** 2 * dlon * np.abs(np.sin(np.deg2rad(lat_edges[1:])) - np.sin(np.deg2rad(lat_edges[:-1])))
	return np.repeat(row[:, None], len(lon), axis=1)


def _nearest_component_cell(
	lon: float,
	lat: float,
	ii: np.ndarray,
	jj: np.ndarray,
	lats: np.ndarray,
	lons: np.ndarray,
) -> tuple[int, int]:
	d = haversine_km(lon, lat, lons[jj], lats[ii])
	k = int(np.nanargmin(d))
	return int(ii[k]), int(jj[k])


def _object_geometry(
	ii: np.ndarray,
	jj: np.ndarray,
	weights: np.ndarray,
	lats: np.ndarray,
	lons: np.ndarray,
	lon_c: float,
	lat_c: float,
) -> tuple[float, float, float, float]:
	x = (lons[jj] - lon_c) * 111.32 * math.cos(math.radians(lat_c))
	y = (lats[ii] - lat_c) * 110.57
	w = np.asarray(weights, dtype=float)
	if not np.isfinite(w).any() or np.nansum(w) <= 0.0:
		w = np.ones_like(x, dtype=float)
	w = w / np.sum(w)
	cxx = float(np.sum(w * x * x))
	cyy = float(np.sum(w * y * y))
	cxy = float(np.sum(w * x * y))
	cov = np.array([[cxx, cxy], [cxy, cyy]], dtype=float)
	vals, vecs = np.linalg.eigh(cov)
	order = np.argsort(vals)[::-1]
	vals = np.maximum(vals[order], 0.0)
	vec = vecs[:, order[0]]
	major = 2.0 * math.sqrt(float(vals[0]))
	minor = 2.0 * math.sqrt(float(vals[1]))
	ecc = math.sqrt(max(0.0, 1.0 - float(vals[1]) / max(float(vals[0]), 1.0e-9)))
	orientation = math.degrees(math.atan2(float(vec[1]), float(vec[0])))
	return major, minor, ecc, orientation


def object_candidates_for_frame(
	score: np.ndarray,
	dynamic: np.ndarray,
	lats: np.ndarray,
	lons: np.ndarray,
	p: Mapping[str, Any],
) -> list[dict[str, Any]]:
	"""Extract one connected, dynamically centred observation per object."""
	s = np.asarray(score, dtype=float)
	dyn = np.asarray(dynamic, dtype=float)
	floor = float(p["object_vort_floor"])
	mask = np.isfinite(s) & np.isfinite(dyn) & (dyn >= floor)
	labels, nlabels = label(mask, structure=np.ones((3, 3), dtype=np.int8))
	areas = gridcell_areas_km2(lats, lons)
	seed_threshold = float(p["seed_score_threshold"])
	min_cells = max(1, int(p["object_min_gridcells"]))
	objects: list[dict[str, Any]] = []
	lat_spacing_km = max(1.0, float(np.nanmedian(np.abs(np.diff(lats)))) * 110.57)
	lon_spacing_km = max(1.0, float(np.nanmedian(np.abs(np.diff(lons)))) * 111.32 * math.cos(math.radians(float(np.nanmedian(lats)))))
	nsep = max(1, int(round(float(p["object_peak_min_separation_km"]) / max(lat_spacing_km, lon_spacing_km))))
	local_max = maximum_filter(dyn, size=2 * nsep + 1, mode="nearest")
	child_object_id = 0
	for parent_object_id in range(1, nlabels + 1):
		parent_ii, parent_jj = np.where(labels == parent_object_id)
		if len(parent_ii) < min_cells:
			continue
		parent_peak_mask = (
			(labels == parent_object_id)
			& (dyn == local_max)
			& (dyn >= floor + float(p["object_peak_min_prominence"]))
			& (s >= seed_threshold)
		)
		peak_points = [tuple(map(int, point)) for point in np.argwhere(parent_peak_mask)]
		if not peak_points:
			parent_values = dyn[parent_ii, parent_jj]
			peak_k = int(np.nanargmax(parent_values))
			peak_points = [(int(parent_ii[peak_k]), int(parent_jj[peak_k]))]
		peak_points.sort(key=lambda point: float(dyn[point]), reverse=True)
		kept_peaks: list[tuple[int, int]] = []
		minimum_peak_distance = float(p["object_peak_min_separation_km"])
		for peak_i, peak_j in peak_points:
			if all(
				float(haversine_km(lons[peak_j], lats[peak_i], lons[other_j], lats[other_i])) >= minimum_peak_distance
				for other_i, other_j in kept_peaks
			):
				kept_peaks.append((peak_i, peak_j))
		if not kept_peaks:
			continue

		# A monsoon-trough filament can connect several genuine vortices above the
		# dynamical floor.  Treating that whole footprint as one object recreates
		# the old global top-N failure.  Partition a multi-peak parent into
		# conservative nearest-peak subobjects; this is a dependency-free
		# watershed approximation and retains the parent identifier for audit.
		if len(kept_peaks) == 1:
			partitions = [np.ones(len(parent_ii), dtype=bool)]
		else:
			lat_ref = float(np.nanmean(lats[parent_ii]))
			cell_x = lons[parent_jj] * 111.32 * math.cos(math.radians(lat_ref))
			cell_y = lats[parent_ii] * 110.57
			peak_x = np.asarray([lons[j] * 111.32 * math.cos(math.radians(lat_ref)) for i, j in kept_peaks])
			peak_y = np.asarray([lats[i] * 110.57 for i, j in kept_peaks])
			distance2 = (cell_x[:, None] - peak_x[None, :]) ** 2 + (cell_y[:, None] - peak_y[None, :]) ** 2
			owner = np.argmin(distance2, axis=1)
			partitions = [owner == index for index in range(len(kept_peaks))]

		for peak_number, ((peak_i, peak_j), partition) in enumerate(zip(kept_peaks, partitions, strict=True), start=1):
			ii = parent_ii[partition]
			jj = parent_jj[partition]
			if len(ii) < min_cells:
				continue
			obj_scores = s[ii, jj]
			if not np.isfinite(obj_scores).any():
				continue
			score_max = float(np.nanmax(obj_scores))
			if score_max < seed_threshold:
				continue
			obj_dyn = dyn[ii, jj]
			lon_peak, lat_peak, dx, dy = subgrid_peak(dyn, peak_i, peak_j, lats, lons)
			cell_area = areas[ii, jj]
			weights = np.maximum(obj_dyn - floor, 0.0) * cell_area
			if not np.isfinite(weights).any() or np.nansum(weights) <= 0.0:
				weights = cell_area
			lon_centroid = float(np.nansum(lons[jj] * weights) / np.nansum(weights))
			lat_centroid = float(np.nansum(lats[ii] * weights) / np.nansum(weights))
			blend = float(np.clip(p["object_centroid_blend"], 0.0, 1.0))
			lon_c = (1.0 - blend) * lon_peak + blend * lon_centroid
			lat_c = (1.0 - blend) * lat_peak + blend * lat_centroid
			near_i = int(np.argmin(np.abs(lats - lat_c)))
			near_j = int(np.argmin(np.abs(lons - lon_c)))
			inside = int(np.any((ii == near_i) & (jj == near_j)))
			snapped = 0
			if not inside:
				near_i, near_j = _nearest_component_cell(lon_c, lat_c, ii, jj, lats, lons)
				lon_c = float(lons[near_j])
				lat_c = float(lats[near_i])
				inside = 1
				snapped = 1
			major, minor, eccentricity, orientation = _object_geometry(ii, jj, weights, lats, lons, lon_centroid, lat_centroid)
			area = float(np.sum(cell_area))
			child_object_id += 1
			objects.append({
				"lon": lon_c,
				"lat": lat_c,
				"peak_i": peak_i,
				"peak_j": peak_j,
				"subgrid_dx_gridpoints": float(dx),
				"subgrid_dy_gridpoints": float(dy),
				"object_id_frame": int(child_object_id),
				"parent_object_id_frame": int(parent_object_id),
				"object_n_gridcells": int(len(ii)),
				"object_area_km2": area,
				"object_equivalent_radius_km": math.sqrt(area / math.pi),
				"object_peak_vort_band": float(dyn[peak_i, peak_j]),
				"object_mean_vort_band": float(np.average(obj_dyn, weights=cell_area)),
				"object_integrated_vort_km2": float(np.sum(np.maximum(obj_dyn - floor, 0.0) * cell_area)),
				"object_score_max": score_max,
				"object_threshold_vort_band": floor,
				"object_peak_count": int(len(kept_peaks)),
				"object_peak_number": int(peak_number),
				"object_eccentricity": float(eccentricity),
				"object_major_axis_km": float(major),
				"object_minor_axis_km": float(minor),
				"object_orientation_deg": float(orientation),
				"object_centroid_lon": lon_centroid,
				"object_centroid_lat": lat_centroid,
				"object_peak_lon": float(lon_peak),
				"object_peak_lat": float(lat_peak),
				"object_bbox_lon_min": float(np.min(lons[jj])),
				"object_bbox_lon_max": float(np.max(lons[jj])),
				"object_bbox_lat_min": float(np.min(lats[ii])),
				"object_bbox_lat_max": float(np.max(lats[ii])),
				"centre_inside_object": inside,
				"centre_snapped_to_object": snapped,
				"centre_peak_to_centroid_km": float(haversine_km(lon_peak, lat_peak, lon_centroid, lat_centroid)),
				"centre_sigma_major_km": float(max(8.0, 0.5 * major)),
				"centre_sigma_minor_km": float(max(8.0, 0.5 * minor)),
				"centre_uncertainty_orientation_deg": float(orientation),
			})
	return objects


def _candidate_tile(obj: Mapping[str, Any], p: Mapping[str, Any]) -> tuple[int, int]:
	tile = max(0.5, float(p["candidate_tile_deg"]))
	lon0 = float(p["candidate_domain_lon_min"])
	lat0 = float(p["candidate_domain_lat_min"])
	return int(math.floor((float(obj["lon"]) - lon0) / tile)), int(math.floor((float(obj["lat"]) - lat0) / tile))


def candidates_in_domain(objects: Sequence[dict[str, Any]], p: Mapping[str, Any]) -> list[dict[str, Any]]:
	"""Retain the declared LPS association domain before any safety cap."""
	lon_min = float(p["candidate_domain_lon_min"])
	lon_max = float(p["candidate_domain_lon_max"])
	lat_min = float(p["candidate_domain_lat_min"])
	lat_max = float(p["candidate_domain_lat_max"])
	if not lon_min < lon_max or not lat_min < lat_max:
		raise ValueError(
			"candidate domain bounds must be ordered: "
			f"lon={lon_min}:{lon_max} lat={lat_min}:{lat_max}"
		)
	return [
		item for item in objects
		if lon_min <= float(item["lon"]) <= lon_max and lat_min <= float(item["lat"]) <= lat_max
	]


def select_diverse_candidates(objects: Sequence[dict[str, Any]], p: Mapping[str, Any]) -> list[dict[str, Any]]:
	"""Apply only explicit safety caps, preserving spatial diversity.

	The legacy `max_candidates_per_time` is deliberately ignored.  If a hard
	safety cap is reached, candidates are selected round-robin across spatial
	tiles rather than taking a whole-domain top-N list.
	"""
	groups: dict[tuple[int, int], list[dict[str, Any]]] = {}
	for obj in candidates_in_domain(objects, p):
		item = dict(obj)
		key = _candidate_tile(item, p)
		item["candidate_tile"] = f"{key[0]}:{key[1]}"
		groups.setdefault(key, []).append(item)
	for key, values in groups.items():
		values.sort(key=lambda x: float(x["object_score_max"]), reverse=True)
		for rank, value in enumerate(values, start=1):
			value["candidate_tile_rank"] = rank
	per_tile = int(p["max_candidates_per_tile"])
	if per_tile > 0:
		for key in list(groups):
			groups[key] = groups[key][:per_tile]
	hard_cap = int(p["hard_max_candidates_per_time"])
	available = sum(len(v) for v in groups.values())
	if hard_cap <= 0 or available <= hard_cap:
		selected = [item for values in groups.values() for item in values]
		return sorted(selected, key=lambda x: float(x["object_score_max"]), reverse=True)
	keys = sorted(groups, key=lambda key: float(groups[key][0]["object_score_max"]), reverse=True)
	selected: list[dict[str, Any]] = []
	round_id = 0
	while len(selected) < hard_cap:
		added = False
		for key in keys:
			if round_id < len(groups[key]):
				selected.append(groups[key][round_id])
				added = True
				if len(selected) >= hard_cap:
					break
		if not added:
			break
		round_id += 1
	return sorted(selected, key=lambda x: float(x["object_score_max"]), reverse=True)


def robust_vector_mean(u: np.ndarray, v: np.ndarray, weights: np.ndarray, trim_quantile: float) -> tuple[float, float, float, int]:
	finite = np.isfinite(u) & np.isfinite(v) & np.isfinite(weights) & (weights > 0.0)
	if not finite.any():
		return np.nan, np.nan, np.nan, 0
	uu = np.asarray(u[finite], dtype=float)
	vv = np.asarray(v[finite], dtype=float)
	ww = np.asarray(weights[finite], dtype=float)
	med_u = float(np.median(uu))
	med_v = float(np.median(vv))
	residual = np.hypot(uu - med_u, vv - med_v)
	if len(residual) >= 8:
		cut = float(np.quantile(residual, float(np.clip(trim_quantile, 0.5, 1.0))))
		keep = residual <= cut
		if np.count_nonzero(keep) >= 3:
			uu = uu[keep]
			vv = vv[keep]
			ww = ww[keep]
	ww = ww / np.sum(ww)
	mean_u = float(np.sum(ww * uu))
	mean_v = float(np.sum(ww * vv))
	spread = float(math.sqrt(np.sum(ww * ((uu - mean_u) ** 2 + (vv - mean_v) ** 2))))
	return mean_u, mean_v, spread, int(len(uu))


def annular_steering(
	arrays: Mapping[str, np.ndarray],
	tidx: int,
	lats: np.ndarray,
	lons: np.ndarray,
	lon: float,
	lat: float,
	p: Mapping[str, Any],
) -> dict[str, Any]:
	inner = float(p["steering_annulus_inner_km"])
	outer = float(p["steering_annulus_outer_km"])
	si, sj = window_indices(lats, lons, lon, lat, outer)
	lon2, lat2 = np.meshgrid(lons[sj], lats[si])
	mask = annulus_mask(lon2, lat2, lon, lat, inner, outer)
	area_weights = np.maximum(np.cos(np.deg2rad(lat2)), 0.05)
	level_weights = {850: 0.45, 700: 0.35, 500: 0.20}
	level_results: dict[int, tuple[float, float, float, int]] = {}
	for level in (850, 700, 500):
		uarr = arrays.get(f"u{level}")
		varr = arrays.get(f"v{level}")
		if uarr is None or varr is None:
			level_results[level] = (np.nan, np.nan, np.nan, 0)
			continue
		u = uarr[tidx, si, sj] if uarr.ndim == 3 else uarr[si, sj]
		v = varr[tidx, si, sj] if varr.ndim == 3 else varr[si, sj]
		valid = mask.copy()
		level_valid = arrays.get(f"valid_{level}")
		if level_valid is not None:
			lv = level_valid[tidx, si, sj] if level_valid.ndim == 3 else level_valid[si, sj]
			valid &= lv.astype(bool)
		result = robust_vector_mean(
			np.where(valid, u, np.nan),
			np.where(valid, v, np.nan),
			area_weights,
			float(p["steering_trim_quantile"]),
		)
		if result[3] < int(p["steering_min_points_per_level"]):
			result = (np.nan, np.nan, np.nan, result[3])
		level_results[level] = result
	valid_levels = [level for level, result in level_results.items() if np.isfinite(result[0]) and np.isfinite(result[1])]
	if valid_levels:
		den = sum(level_weights[level] for level in valid_levels)
		u = sum(level_weights[level] * level_results[level][0] for level in valid_levels) / den
		v = sum(level_weights[level] * level_results[level][1] for level in valid_levels) / den
		spread = math.sqrt(sum(level_weights[level] * level_results[level][2] ** 2 for level in valid_levels) / den)
		missing = 0
	else:
		u = v = spread = np.nan
		missing = 1
	out: dict[str, Any] = {
		"steering_u_ms": float(u),
		"steering_v_ms": float(v),
		"steering_is_missing": missing,
		"steering_valid_levels": int(len(valid_levels)),
		"steering_valid_points": int(sum(level_results[level][3] for level in valid_levels)),
		"steering_spread_ms": float(spread),
		"steering_annulus_inner_km": inner,
		"steering_annulus_outer_km": outer,
	}
	for level in (850, 700, 500):
		lu, lv, ls, n = level_results[level]
		out[f"steering_u_{level}_ms"] = float(lu)
		out[f"steering_v_{level}_ms"] = float(lv)
		out[f"steering_spread_{level}_ms"] = float(ls)
		out[f"steering_n_{level}"] = int(n)
	return out


def heat_low_score_v53(row: Mapping[str, Any], p: Mapping[str, Any]) -> tuple[float, float]:
	lon = float(row["lon"])
	lat = float(row["lat"])
	inside = float(p["heat_lon_min"]) <= lon <= float(p["heat_lon_max"]) and float(p["heat_lat_min"]) <= lat <= float(p["heat_lat_max"])
	if not inside:
		return 0.0, 0.0
	# Fixed feature slots prevent missing fields from silently changing all
	# remaining weights.  Missing evidence is neutral (0.5), not dry/heat-like.
	features = [0.45]
	available = 0
	q = float(row.get("q700_mean_gkg", np.nan))
	rh = float(row.get("rh700_mean_pct", np.nan))
	if np.isfinite(q):
		features.append(float(np.clip((7.0 - q) / 3.0, 0.0, 1.0)))
		available += 1
	elif np.isfinite(rh):
		features.append(float(np.clip((65.0 - rh) / 20.0, 0.0, 1.0)))
		available += 1
	else:
		features.append(0.5)
	pr = float(row.get("precip_24hr", np.nan))
	valid_hours = int(row.get("precip_24hr_valid_hours", 0) or 0)
	if np.isfinite(pr) and valid_hours >= int(p["precip_min_valid_hours_for_heat_low"]):
		features.append(float(np.clip((5.0 - pr) / 3.5, 0.0, 1.0)))
		available += 1
	else:
		features.append(0.5)
	v500 = float(row.get("mean_vort_500", np.nan))
	v700 = float(row.get("mean_vort_700", np.nan))
	if np.isfinite(v500) and np.isfinite(v700):
		features.append(1.0 if (v500 < 0.35 and v700 < 0.8) else 0.0)
		available += 1
	else:
		features.append(0.5)
	t850a = float(row.get("t850_inner_minus_annulus_k", np.nan))
	if np.isfinite(t850a):
		features.append(float(np.clip((t850a - 0.5) / 1.5, 0.0, 1.0)))
		available += 1
	else:
		features.append(0.5)
	return float(np.mean(features)), float(available / 4.0)


def legacy_emit_audit(row: Mapping[str, Any], p: Mapping[str, Any]) -> tuple[int, str]:
	reasons: list[str] = []
	if bool(p.get("emit_require_not_heat_low", True)) and int(row.get("is_heat_low_like", 0)) == 1:
		reasons.append("heat_low")
	for column, parameter in (
		("candidate_quality", "emit_min_quality"),
		("max_vort_smoothed", "emit_min_vort_smoothed"),
		("pressure_deficit_hpa", "emit_min_pressure_deficit_hpa"),
	):
		value = float(row.get(column, np.nan))
		threshold = float(p.get(parameter, -np.inf))
		if not np.isfinite(value):
			reasons.append(f"{column}_missing")
		elif value < threshold:
			reasons.append(f"{column}_low")
	return int(not reasons), ";".join(reasons) if reasons else "pass"


def _sample_array(arrays: Mapping[str, np.ndarray], name: str, tidx: int, i: int, j: int) -> float:
	arr = arrays.get(name)
	if arr is None:
		return np.nan
	if arr.ndim == 3:
		return float(arr[tidx, i, j])
	return float(arr[i, j])


def _precip_valid_hours(arrays: Mapping[str, np.ndarray], tidx: int, i: int, j: int) -> int:
	count = arrays.get("prcp_24h_count_grid")
	if count is None:
		value = arrays.get("prcp_24h_count")
		return int(value[tidx]) if value is not None else 0
	return int(count[tidx, i, j])


def _candidate_quality(row: Mapping[str, Any]) -> tuple[float, int]:
	values = [
		float(row.get("centre_score", np.nan)),
		float(row.get("pressure_deficit_hpa", np.nan)),
		float(row.get("max_vort_smoothed", np.nan)),
		float(row.get("heat_low_score", np.nan)),
	]
	missing = sum(not np.isfinite(value) for value in values)
	score, pdef, vort, heat = [value if np.isfinite(value) else 0.0 for value in values]
	return float(0.55 * score + 0.25 * pdef + 0.20 * vort - 0.75 * heat), int(missing)


def build_candidate_row(
	obj: Mapping[str, Any],
	candidate_id: int,
	yyyymm: str,
	ts: pd.Timestamp,
	tidx: int,
	arrays: dict[str, np.ndarray],
	score: np.ndarray,
	lats: np.ndarray,
	lons: np.ndarray,
	p: Mapping[str, Any],
	pre_domain_count: int,
	pre_cap_count: int,
	post_cap_count: int,
	rank: int,
) -> dict[str, Any]:
	lon = float(obj["lon"])
	lat = float(obj["lat"])
	ii = int(np.argmin(np.abs(lats - lat)))
	jj = int(np.argmin(np.abs(lons - lon)))
	frame = int(round((pd.Timestamp(ts) - pd.Timestamp("1940-01-01")).total_seconds() / 3600.0))
	row: dict[str, Any] = {
		"candidate_id": candidate_id,
		"candidate_uid": f"{yyyymm}-{frame:07d}-{int(obj['object_id_frame']):03d}",
		"detector_version": "5.3",
		"time": pd.Timestamp(ts).isoformat(),
		"frame": frame,
		"year": int(ts.year),
		"month": int(ts.month),
		"day": int(ts.day),
		"hour": int(ts.hour),
		"lon": lon,
		"lat": lat,
		"centre_score": float(score[tidx, ii, jj]),
		"lon_grid_peak": float(lons[int(obj["peak_j"])]),
		"lat_grid_peak": float(lats[int(obj["peak_i"])]),
		"subgrid_dx_gridpoints": float(obj["subgrid_dx_gridpoints"]),
		"subgrid_dy_gridpoints": float(obj["subgrid_dy_gridpoints"]),
		"centre_centroid_lon": float(obj["object_centroid_lon"]),
		"centre_centroid_lat": float(obj["object_centroid_lat"]),
		"centre_method": "connected_vorticity_object",
		"candidate_rank_frame": int(rank),
		"candidate_count_pre_domain": int(pre_domain_count),
		"candidate_count_pre_cap": int(pre_cap_count),
		"candidate_count_post_cap": int(post_cap_count),
		"legacy_max_candidates_per_time": int(p.get("max_candidates_per_time", 0)),
		"hard_candidate_safety_cap": int(p["hard_max_candidates_per_time"]),
		"near_sri_lanka": int(float(p["sri_lon_min"]) <= lon <= float(p["sri_lon_max"]) and float(p["sri_lat_min"]) <= lat <= float(p["sri_lat_max"])),
		"retention_reason": "dynamical_object_seed",
	}
	for key, value in obj.items():
		if key not in ("peak_i", "peak_j", "subgrid_dx_gridpoints", "subgrid_dy_gridpoints"):
			row[key] = value
	row.update(local_diagnostics(lon, lat, tidx, arrays, lats, lons, p))
	row["precip_24hr_valid_hours"] = _precip_valid_hours(arrays, tidx, ii, jj)
	row["precip_history_complete"] = int(row["precip_24hr_valid_hours"] >= 24)
	row.update(annular_steering(arrays, tidx, lats, lons, lon, lat, p))
	heat, heat_fraction = heat_low_score_v53(row, p)
	row["heat_low_score"] = heat
	row["heat_low_feature_fraction"] = heat_fraction
	row["is_heat_low_like"] = int(heat >= float(p["heat_low_score_threshold"]))
	passes_mature = int(
		float(row["centre_score"]) >= float(p["mature_score_threshold"])
		and float(row["max_vort_smoothed"]) >= float(p["mature_vort_threshold"])
		and float(row["pressure_deficit_hpa"]) >= float(p["mature_pressure_deficit_hpa"])
	)
	row["passes_mature_physics"] = passes_mature
	row["is_mature_detection"] = int(passes_mature and row["is_heat_low_like"] == 0)
	row["is_seed_detection"] = 1 - row["is_mature_detection"]
	row["candidate_quality"], row["candidate_quality_missing_components"] = _candidate_quality(row)
	over_land = -1
	land_fraction = _sample_array(arrays, "land_fraction", tidx, ii, jj)
	if np.isfinite(land_fraction):
		over_land = int(land_fraction >= 0.5)
	row["imd_category_raw"] = imd_category(float(row["max_wind"]), float(row["pressure_deficit_hpa"]), over_land)
	row["imd_label_raw"] = GRADE_LABELS.get(int(row["imd_category_raw"]), "unknown")
	row["passes_legacy_emit_gate"], row["legacy_emit_reasons"] = legacy_emit_audit(row, p)
	row["score_component_vort_centre"] = _sample_array(arrays, "score_component_vort", tidx, ii, jj)
	row["score_component_low_centre"] = _sample_array(arrays, "score_component_low", tidx, ii, jj)
	row["score_component_deep_centre"] = _sample_array(arrays, "score_component_deep", tidx, ii, jj)
	row["score_component_moist_centre"] = _sample_array(arrays, "score_component_moist", tidx, ii, jj)
	row["score_component_precip_centre"] = _sample_array(arrays, "score_component_precip", tidx, ii, jj)
	row["score_low_valid"] = int(_sample_array(arrays, "score_valid_low", tidx, ii, jj) == 1)
	row["score_deep_valid"] = int(_sample_array(arrays, "score_valid_deep", tidx, ii, jj) == 1)
	row["score_moist_valid"] = int(_sample_array(arrays, "score_valid_moist", tidx, ii, jj) == 1)
	row["score_precip_valid"] = int(_sample_array(arrays, "score_valid_precip", tidx, ii, jj) == 1)
	row["precip_used_in_score"] = row["score_precip_valid"]
	row["score_available_weight_fraction"] = _sample_array(arrays, "score_available_weight_fraction", tidx, ii, jj)
	row["score_optional_weight_renormalisation"] = _sample_array(arrays, "score_optional_weight_renormalisation", tidx, ii, jj)
	row["aux_fields_available"] = int(any(name in arrays for name in ("u850", "q700", "rh700", "t850")))
	row["surface_pressure_available"] = int("sp_hpa" in arrays)
	row["surface_pressure_estimate_available"] = int("sp_estimate_hpa" in arrays)
	row["estimated_pressure_used_for_level_validity"] = int(
		"sp_hpa" not in arrays
		and "sp_estimate_hpa" in arrays
		and bool(p["use_estimated_surface_pressure_for_level_validity"])
	)
	row["orography_used_for_mslp_score"] = int(
		"orography_m" in arrays and bool(p["use_orography_for_mslp_score"])
	)
	if "sp_hpa" in arrays:
		row["pressure_level_validity_source"] = "observed_surface_pressure"
	elif row["estimated_pressure_used_for_level_validity"]:
		row["pressure_level_validity_source"] = "mslp_orography_standard_atmosphere_estimate"
	elif "sp_estimate_hpa" in arrays:
		row["pressure_level_validity_source"] = "finite_pressure_level_fields_estimate_available_for_audit"
	else:
		row["pressure_level_validity_source"] = "finite_pressure_level_fields_only"
	row["orography_available"] = int("orography_m" in arrays)
	row["land_fraction_available"] = int("land_fraction" in arrays)
	row["surface_pressure_hpa"] = _sample_array(arrays, "sp_hpa", tidx, ii, jj)
	row["surface_pressure_estimate_hpa"] = _sample_array(arrays, "sp_estimate_hpa", tidx, ii, jj)
	row["orography_m"] = _sample_array(arrays, "orography_m", tidx, ii, jj)
	row["land_fraction"] = land_fraction
	pressure_estimate = row["surface_pressure_estimate_hpa"]
	for level in (850, 700, 500):
		row[f"valid_{level}_at_centre"] = int(_sample_array(arrays, f"valid_{level}", tidx, ii, jj) == 1)
		row[f"estimated_valid_{level}_at_centre"] = int(
			np.isfinite(pressure_estimate)
			and pressure_estimate >= float(level) + float(p["pressure_level_surface_buffer_hpa"])
		)
	return row


def detect_month(yyyymm: str, args: argparse.Namespace, params: Mapping[str, Any]) -> pd.DataFrame:
	p = with_v53_defaults(params["detect"])
	LOGGER.info("Opening hourly inputs for %s", yyyymm)
	vds, pds, sds = open_hourly_inputs(yyyymm, args.vort_dir, args.precip_dir, args.sfc_dir)
	try:
		arrays, times, lats, lons = extract_hourly_arrays(vds, pds, sds)
		add_optional_surface_fields(sds, arrays)
	finally:
		vds.close()
		pds.close()
		sds.close()
	if args.static_file:
		add_static_surface_fields(args.static_file, arrays, lats, lons)
	prepare_precip24(yyyymm, arrays, times, lats, lons, args.precip_dir, p)
	if not args.no_aux:
		aux = load_aux3h_arrays(
			yyyymm,
			times,
			lats,
			lons,
			Aux3HConfig(aux_dir=args.aux_dir, strict_next_month=not args.aux_nonstrict),
		)
		arrays.update(aux)
	apply_pressure_level_validity(arrays, p)
	score = compute_score_v53(arrays, lats, lons, p)
	rows: list[dict[str, Any]] = []
	candidate_id = 0
	for tidx, ts in enumerate(times):
		objects = object_candidates_for_frame(score[tidx], arrays["score_vort_band"][tidx], lats, lons, p)
		domain_objects = candidates_in_domain(objects, p)
		selected = select_diverse_candidates(domain_objects, p)
		for rank, obj in enumerate(selected, start=1):
			row = build_candidate_row(
				obj,
				candidate_id,
				yyyymm,
				pd.Timestamp(ts),
				tidx,
				arrays,
				score,
				lats,
				lons,
				p,
				len(objects),
				len(domain_objects),
				len(selected),
				rank,
			)
			rows.append(row)
			candidate_id += 1
		if tidx % max(1, int(args.progress_every)) == 0 or tidx == len(times) - 1:
			LOGGER.info(
				"frame %d/%d %s objects=%d in_domain=%d retained=%d total=%d",
				tidx + 1,
				len(times),
				pd.Timestamp(ts).strftime("%Y-%m-%d %H:%M"),
				len(objects),
				len(domain_objects),
				len(selected),
				len(rows),
			)
	out = pd.DataFrame(rows)
	if out.empty:
		return pd.DataFrame(columns=OUTPUT_COLUMNS)
	for column in OUTPUT_COLUMNS:
		if column not in out.columns:
			out[column] = np.nan
	extra = [column for column in out.columns if column not in OUTPUT_COLUMNS]
	return out[OUTPUT_COLUMNS + extra]


def main() -> None:
	args = parse_args()
	configure_logging(args)
	if args.write_default_params:
		write_v53_defaults(args.write_default_params)
		return
	if not args.month:
		raise SystemExit("month is required unless --write-default-params is used")
	yyyymm = month_id(args.month)
	params = load_params(args.params)
	out = detect_month(yyyymm, args, params)
	Path(args.out_dir).mkdir(parents=True, exist_ok=True)
	path = Path(args.out_dir) / f"candidates-{yyyymm}.csv"
	tmp = path.with_name(path.name + f".tmp-{os.getpid()}")
	out.to_csv(tmp, index=False)
	tmp.replace(path)
	LOGGER.info("Wrote %s rows=%d", path, len(out))


if __name__ == "__main__":
	main()
