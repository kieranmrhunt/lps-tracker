#!/usr/bin/env python3
"""Load fixed ERA5 surface attributes and derive labelled terrain estimates."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import xarray as xr


STANDARD_GRAVITY_MS2 = 9.80665
STANDARD_LAPSE_PRESSURE_COEFFICIENT_M1 = 2.25577e-5
STANDARD_LAPSE_PRESSURE_EXPONENT = 5.25588


def _find_name(dataset: xr.Dataset, names: tuple[str, ...], *, coordinates: bool = False) -> str:
	available = dataset.variables if coordinates else dataset.data_vars
	for name in names:
		if name in available:
			return name
	raise KeyError(f"none of {names} found in {list(available)}")


def _two_dimensional(field: xr.DataArray, latitude: str, longitude: str) -> xr.DataArray:
	work = field
	for dimension in list(work.dims):
		if dimension not in (latitude, longitude):
			if int(work.sizes[dimension]) != 1:
				raise ValueError(
					f"fixed field {field.name} has non-singleton dimension "
					f"{dimension}={work.sizes[dimension]}"
				)
			work = work.isel({dimension: 0}, drop=True)
	return work.transpose(latitude, longitude)


def _coordinate_order(actual: np.ndarray, expected: np.ndarray, label: str, path: Path) -> np.ndarray:
	"""Return indices aligning an identical direct or reversed coordinate axis."""
	if actual.shape != expected.shape:
		raise ValueError(f"fixed surface {label} grid does not match hourly inputs: {path}")
	if np.allclose(actual, expected, rtol=0.0, atol=1.0e-6):
		return np.arange(actual.size)
	if np.allclose(actual[::-1], expected, rtol=0.0, atol=1.0e-6):
		return np.arange(actual.size - 1, -1, -1)
	raise ValueError(f"fixed surface {label} grid does not match hourly inputs: {path}")


def load_static_surface_fields(
	path: str | Path,
	latitudes: np.ndarray,
	longitudes: np.ndarray,
) -> dict[str, np.ndarray]:
	"""Load 2-D orography and land fraction after strict grid validation."""
	static_path = Path(path)
	if not static_path.is_file():
		raise FileNotFoundError(f"fixed surface input does not exist: {static_path}")
	with xr.open_dataset(static_path) as dataset:
		latitude = _find_name(dataset, ("latitude", "lat"), coordinates=True)
		longitude = _find_name(dataset, ("longitude", "lon"), coordinates=True)
		actual_latitudes = np.asarray(dataset[latitude].values, dtype=float)
		actual_longitudes = np.asarray(dataset[longitude].values, dtype=float)
		latitude_order = _coordinate_order(
			actual_latitudes,
			np.asarray(latitudes, dtype=float),
			"latitude",
			static_path,
		)
		longitude_order = _coordinate_order(
			actual_longitudes,
			np.asarray(longitudes, dtype=float),
			"longitude",
			static_path,
		)

		z_name = _find_name(dataset, ("z", "geopotential", "surface_geopotential", "orography", "elevation"))
		lsm_name = _find_name(dataset, ("lsm", "land_sea_mask", "land_fraction"))
		z = _two_dimensional(dataset[z_name], latitude, longitude)
		land_fraction_raw = np.asarray(_two_dimensional(dataset[lsm_name], latitude, longitude).values, dtype=np.float32)
		z_values_raw = np.asarray(z.values, dtype=np.float32)
		z_values = z_values_raw[np.ix_(latitude_order, longitude_order)]
		land_fraction = land_fraction_raw[np.ix_(latitude_order, longitude_order)]
		z_units = str(z.attrs.get("units", "")).lower().replace(" ", "")

	if not np.isfinite(z_values).all():
		raise ValueError(f"fixed surface geopotential contains non-finite values: {static_path}")
	if not np.isfinite(land_fraction).all():
		raise ValueError(f"fixed land-sea mask contains non-finite values: {static_path}")
	if float(land_fraction.min()) < -1.0e-5 or float(land_fraction.max()) > 1.00001:
		raise ValueError(f"fixed land-sea mask lies outside 0..1: {static_path}")

	if z_name in ("orography", "elevation") or z_units in ("m", "metre", "metres", "meter", "meters"):
		orography = z_values
	elif "m**2" in z_units or "m2s-2" in z_units or "m2s**-2" in z_units:
		orography = z_values / np.float32(STANDARD_GRAVITY_MS2)
	else:
		raise ValueError(f"cannot interpret fixed geopotential units {z.attrs.get('units')!r}: {static_path}")

	return {
		"orography_m": np.asarray(orography, dtype=np.float32),
		"land_fraction": np.clip(land_fraction, 0.0, 1.0).astype(np.float32),
	}


def estimate_surface_pressure_hpa(mslp_hpa: np.ndarray, orography_m: np.ndarray) -> np.ndarray:
	"""Estimate surface pressure from MSLP and elevation using standard atmosphere.

	This is only a terrain-validity approximation.  It must remain labelled as an
	estimate in detector output and must not set the observed-pressure flag.
	"""
	mslp = np.asarray(mslp_hpa, dtype=np.float32)
	orography = np.asarray(orography_m, dtype=np.float32)
	if mslp.ndim != 3:
		raise ValueError(f"MSLP must be time x latitude x longitude, got {mslp.shape}")
	if orography.ndim == 2:
		if orography.shape != mslp.shape[1:]:
			raise ValueError(f"orography grid {orography.shape} does not match MSLP grid {mslp.shape[1:]}")
		orography = np.broadcast_to(orography[None, :, :], mslp.shape)
	elif orography.shape != mslp.shape:
		raise ValueError(f"orography shape {orography.shape} does not match MSLP shape {mslp.shape}")
	base = 1.0 - np.float32(STANDARD_LAPSE_PRESSURE_COEFFICIENT_M1) * orography
	if np.any(base <= 0.0):
		raise ValueError("orography is outside the valid standard-atmosphere pressure range")
	estimate = mslp * np.power(base, np.float32(STANDARD_LAPSE_PRESSURE_EXPONENT))
	return np.asarray(estimate, dtype=np.float32)
