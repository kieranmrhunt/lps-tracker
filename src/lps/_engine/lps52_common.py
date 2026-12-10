#!/usr/bin/env python3
"""Common utilities for the v5.2 South Asian LPS tracking suite."""

from __future__ import annotations

import calendar
import json
import math
import os
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter, maximum_filter

try:
	import xarray as xr
except ModuleNotFoundError:  # Keep lightweight CLI/help and pure-array QA usable.
	xr = None  # type: ignore[assignment]


DEFAULT_VORT_DIR = "hourly_vorts_SA"
DEFAULT_PRECIP_DIR = "hourly_precip_SA"
DEFAULT_SFC_DIR = "hourly_sfc_SA"
DEFAULT_AUX3H_DIR = "3hourly_pl_SA"
DEFAULT_STATE_SHAPEFILE = "gadm36_IND_1.shp"


def require_xarray() -> None:
	"""Fail clearly when an ERA5 I/O path is used without production extras."""
	if xr is None:
		raise ModuleNotFoundError(
			"xarray is required for ERA5/netCDF input. Install the production "
			"dependencies with `python -m pip install -r requirements-lps53.txt`."
		)

VORTICITY_NAMES = ("vo", "relative_vorticity", "vorticity", "atmosphere_relative_vorticity")
PRECIP_NAMES = ("mtpr", "avg_tprate", "mean_total_precipitation_rate", "tp", "total_precipitation")
MSL_NAMES = ("msl", "mean_sea_level_pressure", "msl_pressure")
U10_NAMES = ("u10", "10u", "10m_u_component_of_wind")
V10_NAMES = ("v10", "10v", "10m_v_component_of_wind")
U_NAMES = ("u", "u_component_of_wind", "eastward_wind", "ua")
V_NAMES = ("v", "v_component_of_wind", "northward_wind", "va")
T_NAMES = ("t", "temperature", "ta")
Q_NAMES = ("q", "specific_humidity", "hus")
R_NAMES = ("r", "relative_humidity", "rh", "hur")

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

CANDIDATE_COLUMNS = [
	"candidate_id",
	"time",
	"frame",
	"year",
	"month",
	"day",
	"hour",
	"lon",
	"lat",
	"centre_score",
	"lon_grid_peak",
	"lat_grid_peak",
	"subgrid_dx_gridpoints",
	"subgrid_dy_gridpoints",
	"centre_centroid_lon",
	"centre_centroid_lat",
	"near_sri_lanka",
	"max_vort",
	"mean_vort",
	"max_vort_smoothed",
	"mean_vort_850",
	"mean_vort_700",
	"mean_vort_500",
	"precip_1hr",
	"precip_24hr",
	"max_wind",
	"mean_wind",
	"min_mslp",
	"ring_mslp_p60",
	"pressure_deficit_hpa",
	"closed_isobars_2hpa_local",
	"q850_mean_gkg",
	"rh850_mean_pct",
	"t850_mean_k",
	"t850_inner_minus_annulus_k",
	"q700_mean_gkg",
	"rh700_mean_pct",
	"t700_mean_k",
	"t700_inner_minus_annulus_k",
	"q500_mean_gkg",
	"rh500_mean_pct",
	"t500_mean_k",
	"t500_inner_minus_annulus_k",
	"precip_24hr_valid_hours",
	"steering_u_ms",
	"steering_v_ms",
	"heat_low_score",
	"is_heat_low_like",
	"is_mature_detection",
	"is_seed_detection",
	"candidate_quality",
	"imd_category_raw",
	"imd_label_raw",
]

DEFAULT_PARAMS: dict[str, Any] = {
	"detect": {
		"inner_smooth_deg": 0.9,
		"outer_smooth_deg": 5.5,
		"seed_score_threshold": 0.55,
		"mature_score_threshold": 1.05,
		"mature_vort_threshold": 12.0,
		"mature_pressure_deficit_hpa": 10.0,
		"emit_min_quality": 9.0,
		"emit_min_vort_smoothed": 0.0,
		"emit_min_pressure_deficit_hpa": 0.0,
		"emit_require_not_heat_low": True,
		"min_peak_separation_deg": 1.3,
		"border_deg": 1.0,
		"max_candidates_per_time": 2,
		"duplicate_radius_km": 180.0,
		"dynamic_radius_km": 450.0,
		"wind_radius_km": 350.0,
		"precip_radius_km": 750.0,
		"pressure_inner_radius_km": 250.0,
		"pressure_annulus_inner_km": 500.0,
		"pressure_annulus_outer_km": 900.0,
		"centroid_radius_km": 350.0,
		"centroid_blend": 0.25,
		"vort_scale": 0.65,
		"pressure_scale": 1.8,
		"deep_scale": 0.9,
		"precip_scale_mm": 18.0,
		"q700_offset_gkg": 3.0,
		"q700_scale_gkg": 5.0,
		"rh700_offset_pct": 35.0,
		"rh700_scale_pct": 35.0,
		"weight_pressure": 0.30,
		"weight_deep": 0.18,
		"weight_moist": 0.16,
		"weight_precip": 0.08,
		"heat_low_score_threshold": 0.68,
		"heat_lon_min": 60.0,
		"heat_lon_max": 73.0,
		"heat_lat_min": 22.0,
		"heat_lat_max": 34.5,
		"sri_lon_min": 78.5,
		"sri_lon_max": 83.0,
		"sri_lat_min": 5.0,
		"sri_lat_max": 10.5,
	},
	"link": {
		"min_total_hours": 36,
		"min_mature_hours": 24,
		"memory_hours": 9,
		"bridge_max_gap_hours": 18,
		"max_seed_hours": 72,
		"category_persistence_hours": 6,
		"domain_lon_min": 65.0,
		"domain_lon_max": 100.0,
		"domain_lat_min": 0.0,
		"domain_lat_max": 32.0,
		"search_radius_1h_km": 135.0,
		"search_radius_growth_km_per_h": 38.0,
		"max_assignment_radius_km": 520.0,
		"max_assignment_cost": 1.85,
		"velocity_blend": 0.42,
		"steering_blend": 0.25,
		"max_prediction_speed_ms": 22.0,
		"birth_quality_threshold": 0.25,
		"bridge_max_radius_km": 620.0,
		"bridge_max_cost": 1.35,
		"heat_low_track_fraction": 0.45,
		"heat_low_max_score": 0.65,
		"dry_heat_low_track_fraction": 0.60,
		"dry_heat_low_max_precip24_mm": 4.0,
		"dry_heat_low_max_vort500": 0.5,
	},
	"smooth": {
		"accel_sigma_kmh2": 8.0,
		"obs_sigma_min_km": 12.0,
		"obs_sigma_max_km": 95.0,
		"obs_sigma_base_km": 42.0,
		"obs_heat_low_penalty_km": 15.0,
	},
	"recompute": {
		"replace_main_diagnostics": False,
		"suffix": "_smooth",
	},
}


def deep_update(base: dict[str, Any], extra: Mapping[str, Any]) -> dict[str, Any]:
	out = json.loads(json.dumps(base))
	for key, value in extra.items():
		if isinstance(value, Mapping) and isinstance(out.get(key), dict):
			out[key] = deep_update(out[key], value)
		else:
			out[key] = value
	return out


def load_params(path: str | None = None) -> dict[str, Any]:
	if not path:
		return json.loads(json.dumps(DEFAULT_PARAMS))
	with open(path) as f:
		user = json.load(f)
	return deep_update(DEFAULT_PARAMS, user)


def write_default_params(path: str | Path) -> None:
	Path(path).write_text(json.dumps(DEFAULT_PARAMS, indent=2, sort_keys=True) + "\n")


def month_id(value: str | os.PathLike[str]) -> str:
	stem = Path(value).stem.replace("-", "")
	for token in (stem, stem[-6:]):
		if len(token) == 6 and token.isdigit() and 1 <= int(token[4:]) <= 12:
			return token
	raise ValueError(f"Could not infer YYYYMM from {value!r}")


def next_month(yyyymm: str) -> str:
	year = int(yyyymm[:4])
	month = int(yyyymm[4:]) + 1
	if month == 13:
		year += 1
		month = 1
	return f"{year:04d}{month:02d}"


def month_start_end(yyyymm: str) -> tuple[pd.Timestamp, pd.Timestamp]:
	year = int(yyyymm[:4])
	month = int(yyyymm[4:])
	start = pd.Timestamp(year=year, month=month, day=1, hour=0)
	end = pd.Timestamp(year=year, month=month, day=calendar.monthrange(year, month)[1], hour=23)
	return start, end


def expected_hourly_month_index(yyyymm: str) -> pd.DatetimeIndex:
	"""Return the complete UTC-hour index for one requested calendar month."""
	yyyymm = month_id(yyyymm)
	start, end = month_start_end(yyyymm)
	return pd.date_range(start, end, freq="h")


def _utc_naive_index(values: Sequence[Any] | pd.DatetimeIndex, label: str) -> pd.DatetimeIndex:
	"""Normalise an input time axis without concealing ordering or duplicates."""
	try:
		index = pd.DatetimeIndex(pd.to_datetime(values, errors="coerce"))
	except Exception as exc:
		raise ValueError(f"{label} time axis could not be parsed") from exc
	if index.isna().any():
		raise ValueError(f"{label} time axis contains {int(index.isna().sum())} invalid timestamp(s)")
	if index.tz is not None:
		index = index.tz_convert("UTC").tz_localize(None)
	if not index.is_unique:
		duplicates = index[index.duplicated(keep=False)].unique()[:3]
		examples = ", ".join(pd.Timestamp(value).isoformat() for value in duplicates)
		raise ValueError(f"{label} time axis contains duplicate timestamp(s): {examples}")
	if not index.is_monotonic_increasing:
		raise ValueError(f"{label} time axis is not strictly increasing")
	return index


def validate_hourly_month_time_axis(
	values: Sequence[Any] | pd.DatetimeIndex,
	yyyymm: str,
	label: str,
	*,
	allow_known_194001_precip_gap: bool = False,
) -> pd.DatetimeIndex:
	"""Validate one monthly ERA5 time axis against every expected UTC hour.

	The only accepted incomplete current-month axis is the documented ERA5
	January 1940 precipitation file, which starts at 07 UTC.  That exception is
	enabled explicitly and is never applied to vorticity, surface fields, other
	months, or arbitrary missing hours.
	"""
	yyyymm = month_id(yyyymm)
	index = _utc_naive_index(values, label)
	expected = expected_hourly_month_index(yyyymm)
	if index.equals(expected):
		return index
	if (
		allow_known_194001_precip_gap
		and yyyymm == "194001"
		and index.equals(expected[7:])
	):
		return index

	missing = expected.difference(index)
	extra = index.difference(expected)
	parts = [
		f"{label} time axis does not provide complete hourly coverage for requested month {yyyymm}",
		f"expected {len(expected)} hours from {expected[0].isoformat()} to {expected[-1].isoformat()}, found {len(index)}",
	]
	if len(missing):
		examples = ", ".join(pd.Timestamp(value).isoformat() for value in missing[:3])
		parts.append(f"missing {len(missing)} hour(s), first: {examples}")
	if len(extra):
		examples = ", ".join(pd.Timestamp(value).isoformat() for value in extra[:3])
		parts.append(f"outside requested month: {len(extra)} hour(s), first: {examples}")
	if allow_known_194001_precip_gap and yyyymm == "194001":
		parts.append("the only permitted exception is the exact 1940-01-01 00--06 UTC precipitation gap")
	raise ValueError("; ".join(parts))


def validate_hourly_month_inputs(
	yyyymm: str,
	vorticity_times: Sequence[Any] | pd.DatetimeIndex,
	precipitation_times: Sequence[Any] | pd.DatetimeIndex,
	surface_times: Sequence[Any] | pd.DatetimeIndex,
) -> None:
	"""Validate the three mandatory current-month ERA5 time axes."""
	validate_hourly_month_time_axis(vorticity_times, yyyymm, "vorticity")
	validate_hourly_month_time_axis(surface_times, yyyymm, "surface")
	validate_hourly_month_time_axis(
		precipitation_times,
		yyyymm,
		"precipitation",
		allow_known_194001_precip_gap=True,
	)


def months_from_period(months: str | None = None, jjas: str | None = None) -> list[str]:
	out: list[str] = []
	if months:
		for token in months.split(","):
			token = token.strip()
			if not token:
				continue
			if ":" in token:
				start, end = [month_id(x) for x in token.split(":", 1)]
				y, m = int(start[:4]), int(start[4:])
				ye, me = int(end[:4]), int(end[4:])
				while (y, m) <= (ye, me):
					out.append(f"{y:04d}{m:02d}")
					m += 1
					if m == 13:
						y += 1
						m = 1
			else:
				out.append(month_id(token))
	if jjas:
		for token in jjas.split(","):
			token = token.strip()
			if not token:
				continue
			if ":" in token:
				y0, y1 = [int(x) for x in token.split(":", 1)]
			else:
				y0 = y1 = int(token)
			for year in range(y0, y1 + 1):
				for month in (6, 7, 8, 9):
					out.append(f"{year:04d}{month:02d}")
	return sorted(dict.fromkeys(out))


def _promote_1d_variable_coord(ds: xr.Dataset, name: str) -> xr.Dataset:
	if name not in ds.data_vars:
		return ds
	da = ds[name]
	if da.ndim != 1 or da.dims[0] not in ds.dims:
		return ds
	try:
		return ds.set_coords(name)
	except Exception:
		return ds


def _drop_alias_variable(ds: xr.Dataset, alias: str, target: str) -> xr.Dataset:
	if alias == target or alias in ds.dims:
		return ds
	if alias in ds.variables:
		try:
			return ds.drop_vars(alias)
		except Exception:
			return ds
	return ds


def _assign_coord_from_alias(ds: xr.Dataset, target: str, alias: str) -> xr.Dataset:
	da = ds[alias]
	dim = da.dims[0]
	ds = ds.assign_coords({target: (dim, da.values)})
	ds[target].attrs.update(da.attrs)
	return _drop_alias_variable(ds, alias, target)


def _normalise_coord_alias(ds: xr.Dataset, target: str, aliases: Sequence[str]) -> xr.Dataset:
	for name in aliases:
		ds = _promote_1d_variable_coord(ds, name)
	if target in ds.data_vars:
		ds = _promote_1d_variable_coord(ds, target)

	for alias in aliases:
		if alias == target or alias not in ds.variables:
			continue
		da = ds[alias]
		if da.ndim != 1 or da.dims[0] not in ds.dims:
			continue
		dim = da.dims[0]
		if target in ds.dims and dim == target:
			ds = _assign_coord_from_alias(ds, target, alias)
			continue
		if target not in ds.variables and target not in ds.dims:
			if alias in ds.dims:
				ds = ds.rename({alias: target})
			else:
				ds = _assign_coord_from_alias(ds, target, alias)
				if dim != target and dim in ds.dims:
					try:
						ds = ds.swap_dims({dim: target})
					except Exception:
						pass
			continue

	if target in ds.coords and ds[target].ndim == 1:
		dim = ds[target].dims[0]
		if dim != target and dim in ds.dims and target not in ds.dims:
			try:
				ds = ds.swap_dims({dim: target})
			except Exception:
				pass
	return ds


def promote_era5_coords(ds: xr.Dataset) -> xr.Dataset:
	"""Promote and normalise common CDS/ERA5 coordinate aliases."""
	for target, aliases in (
		("time", ("time", "valid_time")),
		("level", ("level", "pressure_level", "isobaricInhPa")),
		("latitude", ("latitude", "lat")),
		("longitude", ("longitude", "lon")),
	):
		ds = _normalise_coord_alias(ds, target, aliases)
	return ds


def era5_standardise(ds: xr.Dataset) -> xr.Dataset:
	ds = promote_era5_coords(ds)
	if "expver" in ds.dims:
		ds = ds.max("expver")
	if "number" in ds.dims and ds.sizes.get("number", 0) == 1:
		ds = ds.isel(number=0, drop=True)
	if "latitude" in ds.coords:
		lat = np.asarray(ds["latitude"].values)
		if len(lat) > 1 and lat[0] > lat[-1]:
			ds = ds.reindex(latitude=lat[::-1])
	if "longitude" in ds.coords:
		lon = np.asarray(ds["longitude"].values)
		if len(lon) > 1 and lon[0] > lon[-1]:
			ds = ds.reindex(longitude=lon[::-1])
	return ds


def open_dataset(path: str | Path) -> xr.Dataset:
	require_xarray()
	path = Path(path)
	if path.suffix.lower() == ".zarr" or path.is_dir():
		return era5_standardise(xr.open_zarr(path))
	if path.suffix.lower() in (".grib", ".grb", ".grb2"):
		return era5_standardise(xr.open_dataset(path, engine="cfgrib", backend_kwargs={"indexpath": ""}))
	return era5_standardise(xr.open_dataset(path))


def candidate_month_file(directory: str | Path, yyyymm: str) -> Path | None:
	d = Path(directory)
	cands = [
		d / f"{yyyymm}.nc",
		d / f"{yyyymm}.nc4",
		d / f"{yyyymm}.zarr",
		d / f"pl3h-{yyyymm}.nc",
		d / f"pl3h-{yyyymm}.nc4",
		d / f"pl3h-{yyyymm}.zarr",
	]
	for p in cands:
		if p.exists():
			return p
	return None


def get_time_index(ds: xr.Dataset) -> pd.DatetimeIndex:
	for name in ("time", "valid_time"):
		if name in ds.variables:
			return pd.DatetimeIndex(pd.to_datetime(ds[name].values))
	raise KeyError(f"Dataset has no time/valid_time coordinate after standardisation; dims={list(ds.dims)} coords={list(ds.coords)} vars={list(ds.data_vars)}")


def get_var(ds: xr.Dataset | None, aliases: Sequence[str], required: bool = True) -> xr.DataArray | None:
	if ds is None:
		if required:
			raise KeyError(f"Dataset is None; cannot find {aliases}")
		return None
	for name in aliases:
		if name in ds:
			return ds[name]
	if required:
		raise KeyError(f"None of {aliases} found in variables {list(ds.data_vars)}")
	return None


def select_level(da: xr.DataArray | None, level: int) -> xr.DataArray | None:
	if da is None:
		return None
	level_name = None
	for name in ("level", "pressure_level", "isobaricInhPa"):
		if name in da.coords or name in da.dims:
			level_name = name
			break
	if level_name is None:
		return da
	levels = np.asarray(da[level_name].values, dtype=float)
	idx = int(np.nanargmin(np.abs(levels - level)))
	if abs(levels[idx] - level) > 1.0:
		return None
	return da.sel({level_name: da[level_name].values[idx]})


def to_vorticity_1e5(da: xr.DataArray | None, level: int) -> np.ndarray | None:
	lev = select_level(da, level)
	if lev is None:
		return None
	arr = np.asarray(lev.values, dtype=np.float32)
	units = str(lev.attrs.get("units", "")).lower()
	if "s" in units and np.nanpercentile(np.abs(arr), 99) < 1.0:
		arr = arr * np.float32(1.0e5)
	elif np.nanpercentile(np.abs(arr), 99) < 0.1:
		warnings.warn(f"Vorticity units absent/unclear for {da.name}; multiplying by 1e5 based on value range")
		arr = arr * np.float32(1.0e5)
	return arr


def to_pressure_hpa(da: xr.DataArray) -> np.ndarray:
	arr = np.asarray(da.values, dtype=np.float32)
	units = str(da.attrs.get("units", "")).lower()
	if units in ("pa", "pascal", "pascals") or np.nanmedian(arr) > 2000:
		arr = arr / np.float32(100.0)
	return arr


def precip_to_hourly_mm(da: xr.DataArray) -> np.ndarray:
	name = (da.name or "").lower()
	units = str(da.attrs.get("units", "")).lower().replace(" ", "")
	arr = np.asarray(da.values, dtype=np.float32)
	if name in ("mtpr", "avg_tprate", "mean_total_precipitation_rate") or "s**-1" in units or "s-1" in units:
		return arr * np.float32(3600.0)
	if name in ("tp", "total_precipitation") or units in ("m", "metre", "meter"):
		return arr * np.float32(1000.0)
	warnings.warn(f"Unclear precipitation units for {da.name}; assuming rate and multiplying by 3600")
	return arr * np.float32(3600.0)


def first_precip_padding_hours(ref_times: pd.DatetimeIndex, precip_times: pd.DatetimeIndex) -> int:
	"""Return the known 1940-01 initial precip padding length, otherwise zero."""
	missing = len(ref_times) - len(precip_times)
	if missing != 7:
		return 0
	if len(ref_times) != 744 or len(precip_times) != 737:
		return 0
	if ref_times[0] != pd.Timestamp("1940-01-01 00:00") or ref_times[6] != pd.Timestamp("1940-01-01 06:00"):
		return 0
	if precip_times[0] != pd.Timestamp("1940-01-01 07:00") or precip_times[-1] != pd.Timestamp("1940-01-31 23:00"):
		return 0
	return missing if precip_times.equals(ref_times[missing:]) else 0


def to_q_gkg(da: xr.DataArray) -> np.ndarray:
	arr = np.asarray(da.values, dtype=np.float32)
	units = str(da.attrs.get("units", "")).lower().replace(" ", "")
	if "kgkg" in units or np.nanpercentile(arr, 99) < 0.2:
		arr = arr * np.float32(1000.0)
	return arr


def to_rh_percent(da: xr.DataArray) -> np.ndarray:
	arr = np.asarray(da.values, dtype=np.float32)
	if np.nanpercentile(arr, 99) <= 1.5:
		arr = arr * np.float32(100.0)
	return np.clip(arr, 0.0, 100.0).astype(np.float32)


def relative_humidity_percent_from_q_t(q_gkg: np.ndarray, t_k: np.ndarray, pressure_hpa: float) -> np.ndarray:
	"""Derive relative humidity from specific humidity and temperature.

	ERA5 pressure-level collections commonly provide ``q`` and ``t`` but omit
	``r``.  The vapour pressure follows the exact specific-humidity relation;
	saturation vapour pressure uses the Bolton water formulation.  Values are
	clipped to the physical reporting range used by the existing RH reader.
	"""
	q = np.asarray(q_gkg, dtype=np.float64) / 1000.0
	t = np.asarray(t_k, dtype=np.float64)
	with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
		e_hpa = q * float(pressure_hpa) / (0.622 + 0.378 * q)
		t_c = t - 273.15
		es_hpa = 6.112 * np.exp((17.67 * t_c) / (t_c + 243.5))
		rh = 100.0 * e_hpa / es_hpa
	valid = np.isfinite(q) & np.isfinite(t) & (q >= 0.0) & (t > 0.0)
	return np.where(valid, np.clip(rh, 0.0, 100.0), np.nan).astype(np.float32)


def trailing_window_sum(arr: np.ndarray, window: int) -> tuple[np.ndarray, np.ndarray]:
	out = np.empty_like(arr, dtype=np.float32)
	valid = np.empty(arr.shape[0], dtype=np.int16)
	csum = np.cumsum(np.nan_to_num(arr, nan=0.0), axis=0, dtype=np.float64)
	for i in range(arr.shape[0]):
		j0 = max(0, i - window + 1)
		out[i] = csum[i] if j0 == 0 else csum[i] - csum[j0 - 1]
		valid[i] = i - j0 + 1
	return out, valid


def smooth_xy(arr: np.ndarray, lats: np.ndarray, lons: np.ndarray, sigma_deg: float) -> np.ndarray:
	lat_res = float(np.nanmedian(np.abs(np.diff(lats))))
	lon_res = float(np.nanmedian(np.abs(np.diff(lons))))
	sy = max(sigma_deg / lat_res, 0.01)
	sx = max(sigma_deg / lon_res, 0.01)
	if arr.ndim == 3:
		return gaussian_filter(arr, sigma=(0.0, sy, sx), mode="nearest")
	return gaussian_filter(arr, sigma=(sy, sx), mode="nearest")


def haversine_km(lon1: Any, lat1: Any, lon2: Any, lat2: Any) -> Any:
	r = 6371.0
	lon1 = np.deg2rad(lon1)
	lat1 = np.deg2rad(lat1)
	lon2 = np.deg2rad(lon2)
	lat2 = np.deg2rad(lat2)
	dlon = lon2 - lon1
	dlat = lat2 - lat1
	a = np.sin(dlat / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2) ** 2
	return 2 * r * np.arcsin(np.minimum(1.0, np.sqrt(a)))


def local_xy_km(lon: np.ndarray | float, lat: np.ndarray | float, lon0: float, lat0: float) -> tuple[Any, Any]:
	x = (np.asarray(lon) - lon0) * 111.32 * math.cos(math.radians(lat0))
	y = (np.asarray(lat) - lat0) * 110.57
	return x, y


def radius_mask(lon_grid: np.ndarray, lat_grid: np.ndarray, lon0: float, lat0: float, radius_km: float) -> np.ndarray:
	return haversine_km(lon_grid, lat_grid, lon0, lat0) <= radius_km


def annulus_mask(lon_grid: np.ndarray, lat_grid: np.ndarray, lon0: float, lat0: float, inner_km: float, outer_km: float) -> np.ndarray:
	d = haversine_km(lon_grid, lat_grid, lon0, lat0)
	return (d >= inner_km) & (d <= outer_km)


def window_indices(lats: np.ndarray, lons: np.ndarray, lon0: float, lat0: float, radius_km: float) -> tuple[slice, slice]:
	dlat = radius_km / 110.57 + 1.0
	dlon = radius_km / (111.32 * max(0.2, math.cos(math.radians(lat0)))) + 1.0
	i0 = max(0, int(np.searchsorted(lats, lat0 - dlat) - 1))
	i1 = min(len(lats), int(np.searchsorted(lats, lat0 + dlat) + 2))
	j0 = max(0, int(np.searchsorted(lons, lon0 - dlon) - 1))
	j1 = min(len(lons), int(np.searchsorted(lons, lon0 + dlon) + 2))
	return slice(i0, i1), slice(j0, j1)


def parabolic_offset(v_minus: float, v0: float, v_plus: float) -> float:
	denom = v_minus - 2.0 * v0 + v_plus
	if not np.isfinite(denom) or abs(denom) < 1.0e-12:
		return 0.0
	return float(np.clip(0.5 * (v_minus - v_plus) / denom, -0.75, 0.75))


def subgrid_peak(field: np.ndarray, i: int, j: int, lats: np.ndarray, lons: np.ndarray) -> tuple[float, float, float, float]:
	ny, nx = field.shape
	if i <= 0 or j <= 0 or i >= ny - 1 or j >= nx - 1:
		return float(lons[j]), float(lats[i]), 0.0, 0.0
	dx = parabolic_offset(float(field[i, j - 1]), float(field[i, j]), float(field[i, j + 1]))
	dy = parabolic_offset(float(field[i - 1, j]), float(field[i, j]), float(field[i + 1, j]))
	lon = float(np.interp(j + dx, np.arange(nx), lons))
	lat = float(np.interp(i + dy, np.arange(ny), lats))
	return lon, lat, dx, dy


def weighted_centroid(field: np.ndarray, lats: np.ndarray, lons: np.ndarray, lon0: float, lat0: float, radius_km: float) -> tuple[float, float] | None:
	si, sj = window_indices(lats, lons, lon0, lat0, radius_km)
	sub = field[si, sj]
	lon2, lat2 = np.meshgrid(lons[sj], lats[si])
	mask = radius_mask(lon2, lat2, lon0, lat0, radius_km)
	vals = np.where(mask, sub, np.nan)
	if not np.any(np.isfinite(vals)):
		return None
	base = np.nanpercentile(vals, 40)
	w = np.maximum(vals - base, 0.0)
	if np.nansum(w) <= 0:
		return None
	return float(np.nansum(lon2 * w) / np.nansum(w)), float(np.nansum(lat2 * w) / np.nansum(w))


def local_diagnostics(
	lon: float,
	lat: float,
	tidx: int,
	arrays: Mapping[str, np.ndarray],
	lats: np.ndarray,
	lons: np.ndarray,
	params: Mapping[str, Any],
	prefix: str = "",
) -> dict[str, Any]:
	p = params
	max_r = max(float(p["dynamic_radius_km"]), float(p["wind_radius_km"]), float(p["precip_radius_km"]), float(p["pressure_annulus_outer_km"]))
	si, sj = window_indices(lats, lons, lon, lat, max_r)
	lon2, lat2 = np.meshgrid(lons[sj], lats[si])
	dyn = radius_mask(lon2, lat2, lon, lat, float(p["dynamic_radius_km"]))
	wind = radius_mask(lon2, lat2, lon, lat, float(p["wind_radius_km"]))
	precip = radius_mask(lon2, lat2, lon, lat, float(p["precip_radius_km"]))
	inner = radius_mask(lon2, lat2, lon, lat, float(p["pressure_inner_radius_km"]))
	ann = annulus_mask(lon2, lat2, lon, lat, float(p["pressure_annulus_inner_km"]), float(p["pressure_annulus_outer_km"]))

	def arr(name: str) -> np.ndarray | None:
		v = arrays.get(name)
		if v is None:
			return None
		if v.ndim == 3:
			return v[tidx, si, sj]
		return v[si, sj]

	def mean(name: str, mask: np.ndarray) -> float:
		a = arr(name)
		if a is None or not np.any(mask):
			return np.nan
		return float(np.nanmean(a[mask]))

	def vmax(name: str, mask: np.ndarray) -> float:
		a = arr(name)
		if a is None or not np.any(mask):
			return np.nan
		return float(np.nanmax(a[mask]))

	def vmin(name: str, mask: np.ndarray) -> float:
		a = arr(name)
		if a is None or not np.any(mask):
			return np.nan
		return float(np.nanmin(a[mask]))

	def extremum_location(
		name: str,
		mask: np.ndarray,
		*,
		maximum: bool,
	) -> tuple[float, float]:
		a = arr(name)
		if a is None or not np.any(mask & np.isfinite(a)):
			return np.nan, np.nan
		work = np.where(mask, a if maximum else -a, np.nan)
		local_i, local_j = np.unravel_index(np.nanargmax(work), work.shape)
		global_i = int(si.start or 0) + int(local_i)
		global_j = int(sj.start or 0) + int(local_j)
		full = arrays.get(name)
		if full is None:
			return np.nan, np.nan
		full_field = full[tidx] if np.asarray(full).ndim == 3 else full
		peak_field = np.asarray(full_field) if maximum else -np.asarray(full_field)
		peak_lon, peak_lat, _dx, _dy = subgrid_peak(
			peak_field,
			global_i,
			global_j,
			lats,
			lons,
		)
		return peak_lon, peak_lat

	def centre_value(name: str) -> float:
		a = arrays.get(name)
		if a is None:
			return np.nan
		i = int(np.argmin(np.abs(np.asarray(lats, dtype=float) - float(lat))))
		j = int(np.argmin(np.abs(np.asarray(lons, dtype=float) - float(lon))))
		value = a[tidx, i, j] if np.asarray(a).ndim == 3 else a[i, j]
		return float(value) if np.isfinite(value) else np.nan

	out: dict[str, Any] = {}
	out[prefix + "max_vort"] = vmax("vort_core", dyn)
	out[prefix + "mean_vort"] = mean("vort_core", dyn)
	out[prefix + "max_vort_smoothed"] = vmax("score_vort_smooth", dyn) if "score_vort_smooth" in arrays else out[prefix + "max_vort"]
	vort_location_name = "score_vort_smooth" if "score_vort_smooth" in arrays else "vort_core"
	vort_peak_lon, vort_peak_lat = extremum_location(
		vort_location_name,
		dyn,
		maximum=True,
	)
	out[prefix + "vort_peak_lon"] = vort_peak_lon
	out[prefix + "vort_peak_lat"] = vort_peak_lat
	out[prefix + "vort_peak_distance_km"] = (
		float(haversine_km(lon, lat, vort_peak_lon, vort_peak_lat))
		if np.isfinite(vort_peak_lon) and np.isfinite(vort_peak_lat) else np.nan
	)
	for lev in (850, 700, 500):
		out[prefix + f"mean_vort_{lev}"] = mean(f"vo{lev}", dyn)
	out[prefix + "precip_1hr"] = mean("prcp_1h", precip)
	out[prefix + "precip_24hr"] = mean("prcp_24h", precip)
	out[prefix + "max_wind"] = vmax("ws10", wind)
	out[prefix + "mean_wind"] = mean("ws10", wind)
	msl = arr("msl_hpa")
	if msl is not None:
		min_mslp = float(np.nanmin(msl[inner])) if np.any(inner) else np.nan
		ann_p = float(np.nanpercentile(msl[ann], 60)) if np.any(ann) and np.any(np.isfinite(msl[ann])) else np.nan
		mslp_min_lon, mslp_min_lat = extremum_location(
			"msl_hpa",
			inner,
			maximum=False,
		)
	else:
		min_mslp = ann_p = np.nan
		mslp_min_lon = mslp_min_lat = np.nan
	pdef = max(0.0, ann_p - min_mslp) if np.isfinite(ann_p) and np.isfinite(min_mslp) else np.nan
	out[prefix + "min_mslp"] = min_mslp
	out[prefix + "mslp_min_lon"] = mslp_min_lon
	out[prefix + "mslp_min_lat"] = mslp_min_lat
	out[prefix + "mslp_min_distance_km"] = (
		float(haversine_km(lon, lat, mslp_min_lon, mslp_min_lat))
		if np.isfinite(mslp_min_lon) and np.isfinite(mslp_min_lat) else np.nan
	)
	out[prefix + "vort_mslp_extrema_separation_km"] = (
		float(haversine_km(vort_peak_lon, vort_peak_lat, mslp_min_lon, mslp_min_lat))
		if (
			np.isfinite(vort_peak_lon)
			and np.isfinite(vort_peak_lat)
			and np.isfinite(mslp_min_lon)
			and np.isfinite(mslp_min_lat)
		)
		else np.nan
	)
	out[prefix + "ring_mslp_p60"] = ann_p
	out[prefix + "pressure_deficit_hpa"] = pdef
	out[prefix + "closed_isobars_2hpa_local"] = int(np.floor(pdef / 2.0)) if np.isfinite(pdef) else 0
	out[prefix + "orography_m"] = centre_value("orography_m")
	out[prefix + "land_fraction"] = centre_value("land_fraction")
	for lev in (850, 700, 500):
		out[prefix + f"q{lev}_mean_gkg"] = mean(f"q{lev}", dyn)
		out[prefix + f"rh{lev}_mean_pct"] = mean(f"rh{lev}", dyn)
		out[prefix + f"t{lev}_mean_k"] = mean(f"t{lev}", dyn)
		if f"t{lev}" in arrays:
			inside = mean(f"t{lev}", dyn)
			outside = mean(f"t{lev}", ann)
			out[prefix + f"t{lev}_inner_minus_annulus_k"] = inside - outside if np.isfinite(inside) and np.isfinite(outside) else np.nan
	return out


def wind_category(wind_ms: float) -> int:
	if not np.isfinite(wind_ms):
		return 0
	kt = wind_ms / 0.514444
	if kt < 17:
		return 1
	if kt < 28:
		return 2
	if kt < 34:
		return 3
	if kt < 48:
		return 4
	if kt < 64:
		return 5
	if kt < 120:
		return 6
	return 7


def pressure_category(deficit_hpa: float) -> int:
	if not np.isfinite(deficit_hpa) or deficit_hpa < 2:
		return 0
	if deficit_hpa < 4:
		return 1
	if deficit_hpa < 6:
		return 2
	if deficit_hpa < 8:
		return 3
	if deficit_hpa < 12:
		return 4
	if deficit_hpa < 16:
		return 5
	if deficit_hpa < 24:
		return 6
	return 7


def imd_category(wind_ms: float, pressure_deficit_hpa: float, over_land: int | float = -1) -> int:
	wc = wind_category(wind_ms)
	pc = pressure_category(pressure_deficit_hpa)
	if over_land == 1 and pc >= 4 and wind_category(wind_ms) < 3:
		pc = 3
	return int(max(wc, pc if over_land == 1 else 0))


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
	frame_array = (
		np.arange(len(raw_array), dtype=float)
		if frames is None
		else pd.to_numeric(pd.Series(frames), errors="coerce").to_numpy(float)
	)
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

@dataclass(frozen=True)
class Aux3HConfig:
	aux_dir: str = DEFAULT_AUX3H_DIR
	strict_next_month: bool = True
	interp_method: str = "linear"
	allow_horizontal_interp: bool = True
	max_native_gap_hours: float = 3.25


def open_aux3h_month_with_next(yyyymm: str, cfg: Aux3HConfig) -> xr.Dataset | None:
	cur_file = candidate_month_file(cfg.aux_dir, yyyymm)
	if cur_file is None:
		return None
	start, end = month_start_end(yyyymm)
	next_start = end + pd.Timedelta(hours=1)
	cur = open_dataset(cur_file).sel(time=slice(start, next_start))
	datasets = [cur]
	nxt_file = candidate_month_file(cfg.aux_dir, next_month(yyyymm))
	if nxt_file is None:
		if cfg.strict_next_month:
			raise FileNotFoundError(
				f"Need {next_month(yyyymm)} 00 UTC aux file to interpolate end of {yyyymm}, but it is missing in {cfg.aux_dir}."
			)
	else:
		nxt = open_dataset(nxt_file).sel(time=slice(next_start, next_start))
		if nxt.sizes.get("time", 0) > 0:
			datasets.append(nxt)
	if len(datasets) == 1:
		ds = datasets[0]
	else:
		ds = xr.concat(datasets, dim="time", data_vars="minimal", coords="minimal", compat="override")
	_, keep = np.unique(pd.to_datetime(ds["time"].values), return_index=True)
	ds = ds.isel(time=np.sort(keep)).sortby("time")
	times = get_time_index(ds)
	if len(times) > 1:
		gap = float(np.nanmax(np.diff(times.view("int64")) / 3.6e12))
		if gap > cfg.max_native_gap_hours:
			warnings.warn(f"Auxiliary file for {yyyymm}: max native time gap is {gap:.2f} h")
	return ds


def align_aux_grid(da: xr.DataArray, ref_lats: np.ndarray, ref_lons: np.ndarray, cfg: Aux3HConfig) -> xr.DataArray:
	if "latitude" not in da.coords or "longitude" not in da.coords:
		return da
	lat0 = np.asarray(da["latitude"].values, dtype=float)
	lon0 = np.asarray(da["longitude"].values, dtype=float)
	if len(lat0) == len(ref_lats) and len(lon0) == len(ref_lons) and np.allclose(lat0, ref_lats) and np.allclose(lon0, ref_lons):
		return da
	if not cfg.allow_horizontal_interp:
		raise ValueError("Auxiliary horizontal grid differs from detector grid and horizontal interpolation is disabled")
	lat_target = xr.DataArray(ref_lats, dims="latitude", coords={"latitude": ref_lats})
	lon_target = xr.DataArray(ref_lons, dims="longitude", coords={"longitude": ref_lons})
	# The user's CDS aux area is intentionally wider than the detector grid; if the
	# coordinates coincide this nearest selection is exact and cheaper than interp.
	near = da.sel(latitude=lat_target, longitude=lon_target, method="nearest")
	if np.allclose(near["latitude"].values, ref_lats, atol=1.0e-6) and np.allclose(near["longitude"].values, ref_lons, atol=1.0e-6):
		return near
	return da.interp(latitude=lat_target, longitude=lon_target, method="linear")


def interp_aux_time(da: xr.DataArray, ref_times: pd.DatetimeIndex, cfg: Aux3HConfig, label: str) -> xr.DataArray:
	if "time" not in da.coords and "time" not in da.dims:
		return da
	da = da.sortby("time")
	_, keep = np.unique(pd.to_datetime(da["time"].values), return_index=True)
	if len(keep) != da.sizes.get("time", len(keep)):
		da = da.isel(time=np.sort(keep))
	src = pd.DatetimeIndex(pd.to_datetime(da["time"].values))
	if ref_times.min() < src.min() or ref_times.max() > src.max():
		raise ValueError(f"{label}: refusing to extrapolate from {src.min()}..{src.max()} to {ref_times.min()}..{ref_times.max()}")
	ref = xr.DataArray(ref_times, dims="time", coords={"time": ref_times})
	if cfg.interp_method == "nearest":
		return da.reindex(time=ref_times, method="nearest", tolerance=pd.Timedelta(hours=1.51))
	if cfg.interp_method != "linear":
		return da.interp(time=ref, method=cfg.interp_method)

	# xarray.interp can trigger reads over the whole compressed monthly time axis.
	# For hourly detector/recompute times on native 3-hourly ERA5 aux files, loading
	# only the two bracketing native slices per requested time is much cheaper.
	other_dims = [d for d in da.dims if d != "time"]
	work = da.transpose("time", *other_dims)
	src_ns = src.view("int64")
	ref_ns = pd.DatetimeIndex(ref_times).view("int64")
	hi = np.searchsorted(src_ns, ref_ns, side="left")
	hi = np.clip(hi, 0, len(src_ns) - 1)
	exact = src_ns[hi] == ref_ns
	lo = np.where(exact, hi, hi - 1)
	lo = np.clip(lo, 0, len(src_ns) - 1)
	unique_idx = np.unique(np.concatenate([lo, hi]))
	pos = {int(src_idx): i for i, src_idx in enumerate(unique_idx)}
	vals = np.asarray(work.isel(time=unique_idx).values, dtype=np.float32)
	lo_vals = vals[[pos[int(i)] for i in lo]]
	hi_vals = vals[[pos[int(i)] for i in hi]]
	denom = (src_ns[hi] - src_ns[lo]).astype(np.float64)
	with np.errstate(divide="ignore", invalid="ignore"):
		w = np.where(denom == 0.0, 0.0, (ref_ns - src_ns[lo]).astype(np.float64) / denom)
	w = w.reshape((len(ref_times),) + (1,) * (vals.ndim - 1))
	data = (lo_vals * (1.0 - w) + hi_vals * w).astype(np.float32)
	coords: dict[str, Any] = {"time": ref_times}
	for dim in other_dims:
		if dim in work.coords:
			coords[dim] = work[dim].values
	out = xr.DataArray(data, dims=("time", *other_dims), coords=coords, attrs=da.attrs, name=da.name)
	return out


def load_aux3h_arrays(yyyymm: str, ref_times: pd.DatetimeIndex, ref_lats: np.ndarray, ref_lons: np.ndarray, cfg: Aux3HConfig) -> dict[str, np.ndarray]:
	ds = open_aux3h_month_with_next(yyyymm, cfg)
	if ds is None:
		warnings.warn(f"No 3-hourly auxiliary file found for {yyyymm} in {cfg.aux_dir}; continuing without u/v/t/q/r")
		return {}
	out: dict[str, np.ndarray] = {}
	var_map = {"u": U_NAMES, "v": V_NAMES, "t": T_NAMES, "q": Q_NAMES, "rh": R_NAMES}
	for short, aliases in var_map.items():
		v = get_var(ds, aliases, required=False)
		if v is None:
			continue
		for level in (850, 700, 500):
			lev = select_level(v, level)
			if lev is None:
				continue
			lev = align_aux_grid(lev, ref_lats, ref_lons, cfg)
			lev = interp_aux_time(lev, ref_times, cfg, f"{short}{level}")
			if short == "q":
				arr = to_q_gkg(lev)
			elif short == "rh":
				arr = to_rh_percent(lev)
			else:
				arr = np.asarray(lev.values, dtype=np.float32)
			out[f"{short}{level}"] = arr
	# The downloaded ERA5 auxiliary archive contains q and t but no r.  Derive
	# RH deterministically at the native pressure levels instead of silently
	# publishing an all-missing RH column.
	for level in (850, 700, 500):
		if f"rh{level}" not in out and f"q{level}" in out and f"t{level}" in out:
			out[f"rh{level}"] = relative_humidity_percent_from_q_t(
				out[f"q{level}"], out[f"t{level}"], float(level),
			)
	return out


def open_hourly_inputs(yyyymm: str, vort_dir: str = DEFAULT_VORT_DIR, precip_dir: str = DEFAULT_PRECIP_DIR, sfc_dir: str = DEFAULT_SFC_DIR) -> tuple[xr.Dataset, xr.Dataset, xr.Dataset]:
	paths = [candidate_month_file(vort_dir, yyyymm), candidate_month_file(precip_dir, yyyymm), candidate_month_file(sfc_dir, yyyymm)]
	labels = ["vorticity", "precipitation", "surface"]
	for p, label in zip(paths, labels):
		if p is None:
			raise FileNotFoundError(f"No {label} file found for {yyyymm}")
	datasets: list[xr.Dataset] = []
	try:
		for path in paths:
			datasets.append(open_dataset(path))  # type: ignore[arg-type]
		validate_hourly_month_inputs(
			yyyymm,
			get_time_index(datasets[0]),
			get_time_index(datasets[1]),
			get_time_index(datasets[2]),
		)
	except Exception:
		for dataset in datasets:
			dataset.close()
		raise
	return datasets[0], datasets[1], datasets[2]


def extract_hourly_arrays(vort_ds: xr.Dataset, pr_ds: xr.Dataset, sfc_ds: xr.Dataset) -> tuple[dict[str, np.ndarray], pd.DatetimeIndex, np.ndarray, np.ndarray]:
	times = get_time_index(vort_ds)
	precip_times = get_time_index(pr_ds)
	sfc_times = get_time_index(sfc_ds)
	lats = np.asarray(vort_ds["latitude"].values, dtype=float)
	lons = np.asarray(vort_ds["longitude"].values, dtype=float)
	for ds, label in ((pr_ds, "precipitation"), (sfc_ds, "surface")):
		if not np.allclose(ds["latitude"].values, lats) or not np.allclose(ds["longitude"].values, lons):
			raise ValueError(f"{label} grid does not match vorticity grid")
	if not np.array_equal(sfc_times.values, times.values):
		raise ValueError("surface time axis does not match hourly vorticity time axis")
	precip_pad_hours = 0
	if not np.array_equal(precip_times.values, times.values):
		precip_pad_hours = first_precip_padding_hours(times, precip_times)
		if precip_pad_hours == 0:
			raise ValueError("precipitation time axis does not match hourly vorticity time axis")
		warnings.warn("1940-01 precipitation starts at 07 UTC; padding the first seven hourly precipitation fields with zeros")
	vo = get_var(vort_ds, VORTICITY_NAMES)
	vo850 = to_vorticity_1e5(vo, 850)
	vo700 = to_vorticity_1e5(vo, 700)
	vo500 = to_vorticity_1e5(vo, 500)
	if vo850 is None or vo700 is None:
		raise KeyError("Need vorticity at 850 and 700 hPa")
	if vo500 is None:
		vo500 = np.full_like(vo850, np.nan, dtype=np.float32)
	pr = precip_to_hourly_mm(get_var(pr_ds, PRECIP_NAMES))
	if precip_pad_hours:
		pad = np.zeros((precip_pad_hours,) + pr.shape[1:], dtype=np.float32)
		pr = np.concatenate([pad, pr.astype(np.float32, copy=False)], axis=0)
		if pr.shape[0] != len(times):
			raise ValueError(f"padded 1940-01 precipitation has {pr.shape[0]} hours, expected {len(times)}")
	pr24, pr24n = trailing_window_sum(pr, 24)
	msl = to_pressure_hpa(get_var(sfc_ds, MSL_NAMES))
	u10 = np.asarray(get_var(sfc_ds, U10_NAMES).values, dtype=np.float32)
	v10 = np.asarray(get_var(sfc_ds, V10_NAMES).values, dtype=np.float32)
	ws10 = np.hypot(u10, v10).astype(np.float32)
	vort_core = 0.58 * vo850 + 0.42 * vo700
	arrays: dict[str, np.ndarray] = {
		"vo850": vo850,
		"vo700": vo700,
		"vo500": vo500,
		"vort_core": vort_core.astype(np.float32),
		"prcp_1h": pr,
		# v5.3 converts only detector-inserted compatibility padding back to
		# missing values. A future complete January 1940 source therefore keeps
		# its genuine first seven hours.
		"prcp_input_padding_hours": np.asarray(precip_pad_hours, dtype=np.int16),
		"prcp_24h": pr24,
		"prcp_24h_count": pr24n,
		"msl_hpa": msl,
		"ws10": ws10,
	}
	return arrays, times, lats, lons
