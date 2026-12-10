#!/usr/bin/env python3
"""Recompute field diagnostics at final smoothed LPS centres."""

from __future__ import annotations

import argparse
import re
import time
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore", category=pd.errors.PerformanceWarning)

from lps52_common import (
	Aux3HConfig,
	DEFAULT_AUX3H_DIR,
	DEFAULT_PRECIP_DIR,
	DEFAULT_SFC_DIR,
	DEFAULT_STATE_SHAPEFILE,
	DEFAULT_VORT_DIR,
	GRADE_LABELS,
	PRECIP_NAMES,
	candidate_month_file,
	extract_hourly_arrays,
	get_time_index,
	get_var,
	imd_category,
	load_aux3h_arrays,
	load_params,
	local_diagnostics,
	month_id,
	month_start_end,
	open_dataset,
	open_hourly_inputs,
	precip_to_hourly_mm,
	smooth_xy,
	trailing_window_sum,
)
from lps53_static import load_static_surface_fields


def parse_args() -> argparse.Namespace:
	p = argparse.ArgumentParser(description="Recompute v5.2 diagnostics at smoothed lon/lat centres.")
	p.add_argument("tracks", help="Linked track CSV/parquet")
	p.add_argument("--out", required=True)
	p.add_argument("--params")
	p.add_argument("--vort-dir", default=DEFAULT_VORT_DIR)
	p.add_argument("--precip-dir", default=DEFAULT_PRECIP_DIR)
	p.add_argument("--sfc-dir", default=DEFAULT_SFC_DIR)
	p.add_argument("--aux-dir", default=DEFAULT_AUX3H_DIR)
	p.add_argument("--static-file", help="Fixed geopotential/land-sea-mask NetCDF on the detector grid")
	p.add_argument("--no-aux", action="store_true")
	p.add_argument("--aux-nonstrict", action="store_true")
	p.add_argument("--suffix", default="_smoothdiag")
	p.add_argument("--replace-main", action="store_true", help="Move detected-centre diagnostics to *_detected and replace main columns with smoothed-centre values")
	p.add_argument("--state-precip", action="store_true", help="Attach per-state mean 1h and trailing-24h precipitation columns")
	p.add_argument("--state-shapefile", default=DEFAULT_STATE_SHAPEFILE)
	p.add_argument("--state-name-field", help="State name attribute; auto-detected if omitted")
	p.add_argument("--month", help="Only recompute rows whose timestamp falls in this YYYYMM month")
	p.add_argument("--row-id-column", help="Add original input row number in this column before optional month filtering")
	p.add_argument("--quiet", action="store_true")
	return p.parse_args()


def read_table(path: str | Path) -> pd.DataFrame:
	path = Path(path)
	if path.suffix.lower() in (".parquet", ".pq"):
		return pd.read_parquet(path)
	return pd.read_csv(path)


def expand_aux_to_month_times(
	aux: dict[str, np.ndarray],
	aux_times: pd.DatetimeIndex,
	month_times: pd.DatetimeIndex,
) -> dict[str, np.ndarray]:
	"""Scatter aux arrays sampled at track times onto the full monthly time axis."""
	if aux_times.equals(month_times):
		return aux
	time_to_idx = {pd.Timestamp(t): i for i, t in enumerate(month_times)}
	out: dict[str, np.ndarray] = {}
	for name, arr in aux.items():
		full = np.full((len(month_times),) + arr.shape[1:], np.nan, dtype=arr.dtype)
		for src_idx, t in enumerate(aux_times):
			dst_idx = time_to_idx.get(pd.Timestamp(t))
			if dst_idx is not None:
				full[dst_idx] = arr[src_idx]
		out[name] = full
	return out


def previous_month_id(yyyymm: str) -> str:
	year = int(yyyymm[:4])
	month = int(yyyymm[4:]) - 1
	if month == 0:
		year -= 1
		month = 12
	return f"{year:04d}{month:02d}"


def prepend_precipitation_history(
	arrays: dict[str, np.ndarray],
	previous_precipitation: np.ndarray,
	*,
	window: int = 24,
) -> None:
	"""Rebuild trailing precipitation using the preceding calendar-month tail."""
	current = np.asarray(arrays["prcp_1h"], dtype=np.float32)
	previous = np.asarray(previous_precipitation, dtype=np.float32)
	history_hours = window - 1
	if previous.ndim != current.ndim or previous.shape[1:] != current.shape[1:]:
		raise ValueError("previous precipitation grid does not match the current month")
	if previous.shape[0] < history_hours:
		raise ValueError(
			f"need {history_hours} preceding precipitation hours, found {previous.shape[0]}"
		)
	combined = np.concatenate([previous[-history_hours:], current], axis=0)
	trailing, valid = trailing_window_sum(combined, window)
	arrays["prcp_24h"] = trailing[history_hours:]
	arrays["prcp_24h_count"] = valid[history_hours:]


def add_previous_month_precipitation_history(
	yyyymm: str,
	arrays: dict[str, np.ndarray],
	times: pd.DatetimeIndex,
	lats: np.ndarray,
	lons: np.ndarray,
	precip_dir: str | Path,
) -> bool:
	"""Add history only when a sliced source starts at the calendar boundary."""
	month_start, _month_end = month_start_end(yyyymm)
	if not len(times) or pd.Timestamp(times[0]) != month_start or yyyymm == "194001":
		return False
	previous_yyyymm = previous_month_id(yyyymm)
	path = candidate_month_file(precip_dir, previous_yyyymm)
	if path is None:
		raise FileNotFoundError(
			f"No previous-month precipitation file for {previous_yyyymm}; "
			f"cannot form complete 24-hour precipitation at {yyyymm} boundary"
		)
	dataset = open_dataset(path)
	try:
		if not np.allclose(dataset["latitude"].values, lats) or not np.allclose(dataset["longitude"].values, lons):
			raise ValueError(f"previous precipitation grid for {previous_yyyymm} does not match {yyyymm}")
		previous_times = get_time_index(dataset)
		expected_end = month_start - pd.Timedelta(hours=1)
		history_hours = 23
		if len(previous_times) < history_hours or pd.Timestamp(previous_times[-1]) != expected_end:
			raise ValueError(
				f"previous precipitation for {previous_yyyymm} ends at "
				f"{previous_times[-1] if len(previous_times) else None}, expected {expected_end}"
			)
		selection = get_var(dataset, PRECIP_NAMES).isel(time=slice(-history_hours, None))
		selected_times = pd.DatetimeIndex(pd.to_datetime(selection["time"].values))
		expected_times = pd.date_range(month_start - pd.Timedelta(hours=history_hours), expected_end, freq="h")
		if not selected_times.equals(expected_times):
			raise ValueError(f"previous precipitation tail for {previous_yyyymm} is not 23 contiguous hours")
		previous = precip_to_hourly_mm(selection)
		prepend_precipitation_history(arrays, previous, window=24)
	finally:
		dataset.close()
	return True


def prepare_month_arrays(
	yyyymm: str,
	args: argparse.Namespace,
	params: dict[str, Any],
	aux_ref_times: pd.DatetimeIndex | None = None,
) -> tuple[dict[str, np.ndarray], pd.DatetimeIndex, np.ndarray, np.ndarray]:
	t0 = time.monotonic()
	vds, pds, sds = open_hourly_inputs(yyyymm, args.vort_dir, args.precip_dir, args.sfc_dir)
	if not args.quiet:
		print(f"  opened hourly inputs in {time.monotonic() - t0:.1f}s", flush=True)
	if aux_ref_times is not None and len(aux_ref_times) and yyyymm != "194001":
		month_start, month_end = month_start_end(yyyymm)
		source_start = max(month_start, pd.Timestamp(aux_ref_times.min()) - pd.Timedelta(hours=23))
		source_end = min(month_end, pd.Timestamp(aux_ref_times.max()))
		vds = vds.sel(time=slice(source_start, source_end))
		pds = pds.sel(time=slice(source_start, source_end))
		sds = sds.sel(time=slice(source_start, source_end))
		if not args.quiet:
			print(f"  sliced hourly inputs to {source_start}..{source_end}", flush=True)
	t1 = time.monotonic()
	arrays, times, lats, lons = extract_hourly_arrays(vds, pds, sds)
	added_precipitation_history = add_previous_month_precipitation_history(
		yyyymm,
		arrays,
		times,
		lats,
		lons,
		args.precip_dir,
	)
	if not args.quiet:
		print(f"  extracted hourly arrays in {time.monotonic() - t1:.1f}s for {len(times)} source hours", flush=True)
		if added_precipitation_history:
			print(f"  prepended 23 precipitation hours from {previous_month_id(yyyymm)}", flush=True)
	t2 = time.monotonic()
	arrays["score_vort_smooth"] = smooth_xy(arrays["vort_core"], lats, lons, float(params["detect"]["inner_smooth_deg"]))
	if args.static_file:
		arrays.update(load_static_surface_fields(args.static_file, lats, lons))
	if not args.quiet:
		print(f"  smoothed vorticity in {time.monotonic() - t2:.1f}s", flush=True)
	if not args.no_aux:
		aux_times = pd.DatetimeIndex(aux_ref_times if aux_ref_times is not None else times).sort_values().unique()
		t3 = time.monotonic()
		aux = load_aux3h_arrays(yyyymm, aux_times, lats, lons, Aux3HConfig(aux_dir=args.aux_dir, strict_next_month=not args.aux_nonstrict))
		arrays.update(expand_aux_to_month_times(aux, aux_times, times))
		if not args.quiet:
			print(f"  loaded aux arrays in {time.monotonic() - t3:.1f}s for {len(aux_times)} target hours", flush=True)
	if not args.quiet:
		print(f"  prepared month arrays in {time.monotonic() - t0:.1f}s", flush=True)
	return arrays, times, lats, lons


def slugify_state_name(name: Any, used: set[str]) -> str:
	base = re.sub(r"[^0-9a-zA-Z]+", "_", str(name).strip().lower()).strip("_")
	base = base or "state"
	slug = base
	n = 2
	while slug in used:
		slug = f"{base}_{n}"
		n += 1
	used.add(slug)
	return slug


def choose_state_name_field(gdf: Any, requested: str | None) -> str:
	if requested:
		if requested not in gdf.columns:
			raise KeyError(f"State name field {requested!r} not found in {list(gdf.columns)}")
		return requested
	for name in ("NAME_1", "STATE", "STATE_NAME", "State_Name", "ST_NM", "NAME"):
		if name in gdf.columns:
			return name
	raise KeyError(f"Could not auto-detect state name field from {list(gdf.columns)}")


def build_state_masks(shapefile: str | Path, lats: np.ndarray, lons: np.ndarray, name_field: str | None) -> list[dict[str, Any]]:
	import geopandas as gpd
	from shapely import contains_xy

	gdf = gpd.read_file(shapefile)
	if gdf.crs is not None and str(gdf.crs).upper() not in ("EPSG:4326", "WGS84"):
		gdf = gdf.to_crs("EPSG:4326")
	field = choose_state_name_field(gdf, name_field)
	lon2, lat2 = np.meshgrid(lons, lats)
	used: set[str] = set()
	states: list[dict[str, Any]] = []
	for _idx, row in gdf.iterrows():
		geom = row.geometry
		if geom is None or geom.is_empty:
			continue
		name = row[field]
		slug = slugify_state_name(name, used)
		mask = np.asarray(contains_xy(geom, lon2, lat2), dtype=bool)
		states.append({"name": str(name), "slug": slug, "mask": mask, "n": int(mask.sum())})
	return states


def state_precip_timeseries(arrays: dict[str, np.ndarray], state_masks: list[dict[str, Any]]) -> dict[str, np.ndarray]:
	out: dict[str, np.ndarray] = {}
	for state in state_masks:
		mask = state["mask"]
		slug = state["slug"]
		for arr_name, prefix in (
			("prcp_1h", "state_precip_1hr_mean_mm"),
			("prcp_24h", "state_precip_24hr_mean_mm"),
		):
			col = f"{prefix}_{slug}"
			if int(state["n"]) == 0:
				out[col] = np.full(arrays[arr_name].shape[0], np.nan, dtype=np.float32)
			else:
				out[col] = np.nanmean(arrays[arr_name][:, mask], axis=1).astype(np.float32)
	return out


def recompute(df: pd.DataFrame, args: argparse.Namespace, params: dict[str, Any]) -> pd.DataFrame:
	out = df.copy()
	if "time" in out.columns:
		out["time"] = pd.to_datetime(out["time"])
	else:
		out["time"] = pd.to_datetime(out[["year", "month", "day", "hour"]])
	if "lon" not in out.columns or "lat" not in out.columns:
		raise KeyError("Track file needs final lon/lat columns")
	out["yyyymm"] = out["time"].dt.strftime("%Y%m")
	diag_rows: list[tuple[int, dict[str, Any]]] = []
	state_masks: list[dict[str, Any]] | None = None
	for yyyymm, sub in out.groupby("yyyymm", sort=True):
		if not args.quiet:
			print(f"Recomputing smoothed-centre diagnostics for {yyyymm} ({len(sub)} rows)", flush=True)
		needed_times = pd.DatetimeIndex(pd.to_datetime(sub["time"]).drop_duplicates()).sort_values()
		arrays, times, lats, lons = prepare_month_arrays(yyyymm, args, params, aux_ref_times=needed_times)
		time_to_idx = {pd.Timestamp(t): i for i, t in enumerate(times)}
		if args.state_precip:
			if state_masks is None:
				state_masks = build_state_masks(args.state_shapefile, lats, lons, args.state_name_field)
				if not args.quiet:
					nonempty = sum(1 for state in state_masks if int(state["n"]) > 0)
					print(f"Prepared {len(state_masks)} state masks ({nonempty} non-empty on detector grid)", flush=True)
			state_ts = state_precip_timeseries(arrays, state_masks)
			tidx_by_row = np.array([time_to_idx.get(pd.Timestamp(t), -1) for t in sub["time"]], dtype=int)
			valid_rows = tidx_by_row >= 0
			for col, vals in state_ts.items():
				out.loc[sub.index[valid_rows], col] = vals[tidx_by_row[valid_rows]]
		for idx, row in sub.iterrows():
			t = pd.Timestamp(row["time"])
			if t not in time_to_idx:
				continue
			tidx = time_to_idx[t]
			diag = local_diagnostics(float(row["lon"]), float(row["lat"]), tidx, arrays, lats, lons, params["detect"], prefix="")
			diag["precip_24hr_valid_hours"] = int(arrays["prcp_24h_count"][tidx])
			# Published rows (including posterior/stitch rows) are evaluated at the
			# final linked centre.  Keep an explicit QA flag so downstream plotting
			# can distinguish a genuinely sampled row from an unresolved gap.
			physics_fields = (
				"max_vort_smoothed", "precip_1hr", "precip_24hr", "max_wind",
				"pressure_deficit_hpa", "rh850_mean_pct", "rh700_mean_pct", "rh500_mean_pct",
			)
			if args.static_file:
				physics_fields += ("orography_m", "land_fraction")
			finite_count = sum(np.isfinite(diag.get(name, np.nan)) for name in physics_fields)
			diag["physics_fields_finite_count"] = int(finite_count)
			diag["physics_required_field_count"] = int(len(physics_fields))
			diag["physics_complete"] = bool(finite_count == len(physics_fields))
			diag["physics_source"] = "era5_resampled_at_published_centre"
			diag["imd_category_raw"] = imd_category(diag.get("max_wind", np.nan), diag.get("pressure_deficit_hpa", np.nan), -1)
			diag["imd_label_raw"] = GRADE_LABELS.get(int(diag["imd_category_raw"]), "unknown")
			diag_rows.append((idx, diag))
	for idx, diag in diag_rows:
		for col, val in diag.items():
			out.loc[idx, col + args.suffix] = val
	if args.replace_main:
		cols = [c for c in out.columns if c.endswith(args.suffix)]
		for scol in cols:
			base = scol[: -len(args.suffix)]
			if base not in ("lon", "lat", "time"):
				# Preserve a detector-centre value when it exists, then publish the
				# final-centre value under the unsuffixed catalogue name.  Newly
				# introduced QA/provenance fields have no detector precursor but must
				# still be promoted into the main schema.
				det_col = base + "_detectedcentre"
				if base in out.columns and det_col not in out.columns:
					out[det_col] = out[base]
				out[base] = out[scol]
		# Rebuild multi-level/structural derivatives from the published-centre
		# fields.  The candidate-enrichment versions describe only detected rows
		# and would otherwise remain null or stale on posterior positions.
		def row_mean(columns: list[str]) -> pd.Series:
			return out[columns].apply(pd.to_numeric, errors="coerce").mean(axis=1)

		out["rh_deep_mean_pct"] = row_mean(["rh850_mean_pct", "rh700_mean_pct", "rh500_mean_pct"])
		out["q_deep_mean_gkg"] = row_mean(["q850_mean_gkg", "q700_mean_gkg", "q500_mean_gkg"])
		out["mean_vort_deep"] = row_mean(["mean_vort_850", "mean_vort_700", "mean_vort_500"])
		out["t850_minus_t500_k"] = pd.to_numeric(out["t850_mean_k"], errors="coerce") - pd.to_numeric(out["t500_mean_k"], errors="coerce")
		out["t700_minus_t500_k"] = pd.to_numeric(out["t700_mean_k"], errors="coerce") - pd.to_numeric(out["t500_mean_k"], errors="coerce")
		out["t_inner_minus_annulus_deep_k"] = row_mean([
			"t850_inner_minus_annulus_k", "t700_inner_minus_annulus_k", "t500_inner_minus_annulus_k",
		])
		denominator = pd.to_numeric(out["mean_vort_850"], errors="coerce").replace(0.0, np.nan)
		out["vort500_to_850_ratio"] = pd.to_numeric(out["mean_vort_500"], errors="coerce") / denominator
	out = out.drop(columns=["yyyymm"])
	return out


def main() -> None:
	args = parse_args()
	params = load_params(args.params)
	df = read_table(args.tracks)
	if args.row_id_column:
		if args.row_id_column not in df.columns:
			df.insert(0, args.row_id_column, np.arange(len(df), dtype=np.int64))
	if args.month:
		yyyymm = month_id(args.month)
		if "time" in df.columns:
			times = pd.to_datetime(df["time"])
		else:
			times = pd.to_datetime(df[["year", "month", "day", "hour"]])
		df = df.loc[times.dt.strftime("%Y%m") == yyyymm].copy()
		if not args.quiet:
			print(f"Filtered input to {yyyymm}: rows={len(df)}", flush=True)
	out = recompute(df, args, params)
	Path(args.out).parent.mkdir(parents=True, exist_ok=True)
	if str(args.out).lower().endswith((".parquet", ".pq")):
		out.to_parquet(args.out, index=False)
	else:
		out.to_csv(args.out, index=False)
	if not args.quiet:
		print(f"Wrote {args.out} rows={len(out)}")


if __name__ == "__main__":
	main()
