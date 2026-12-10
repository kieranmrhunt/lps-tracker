#!/usr/bin/env python3
"""Regression tests for fixed ERA5 surface attributes."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np
import xarray as xr

from lps._engine.lps53_static import estimate_surface_pressure_hpa, load_static_surface_fields


class StaticSurfaceTests(unittest.TestCase):
	def test_loads_geopotential_and_land_fraction_on_exact_grid(self) -> None:
		latitudes = np.asarray([1.0, 0.0], dtype=np.float32)
		longitudes = np.asarray([70.0, 70.25, 70.5], dtype=np.float32)
		with tempfile.TemporaryDirectory() as directory:
			path = Path(directory) / "fixed.nc"
			xr.Dataset(
				data_vars={
					"z": (("latitude", "longitude"), np.full((2, 3), 9806.65), {"units": "m**2 s**-2"}),
					"lsm": (("latitude", "longitude"), np.asarray([[0.0, 0.5, 1.0], [0.1, 0.6, 0.9]])),
				},
				coords={"latitude": latitudes, "longitude": longitudes},
			).to_netcdf(path)
			fields = load_static_surface_fields(path, latitudes, longitudes)
		self.assertTrue(np.allclose(fields["orography_m"], 1000.0, atol=1.0e-3))
		self.assertEqual(fields["land_fraction"].shape, (2, 3))
		self.assertAlmostEqual(float(fields["land_fraction"][0, 1]), 0.5)

	def test_grid_mismatch_is_rejected(self) -> None:
		latitudes = np.asarray([1.0, 0.0], dtype=np.float32)
		longitudes = np.asarray([70.0, 70.25], dtype=np.float32)
		with tempfile.TemporaryDirectory() as directory:
			path = Path(directory) / "fixed.nc"
			xr.Dataset(
				data_vars={
					"z": (("latitude", "longitude"), np.zeros((2, 2)), {"units": "m**2 s**-2"}),
					"lsm": (("latitude", "longitude"), np.zeros((2, 2))),
				},
				coords={"latitude": latitudes, "longitude": longitudes},
			).to_netcdf(path)
			with self.assertRaisesRegex(ValueError, "longitude grid does not match"):
				load_static_surface_fields(path, latitudes, longitudes + 1.0)

	def test_reversed_latitude_axis_is_aligned_by_coordinate(self) -> None:
		stored_latitudes = np.asarray([1.0, 0.0], dtype=np.float32)
		requested_latitudes = stored_latitudes[::-1]
		longitudes = np.asarray([70.0, 70.25], dtype=np.float32)
		with tempfile.TemporaryDirectory() as directory:
			path = Path(directory) / "fixed.nc"
			xr.Dataset(
				data_vars={
					"z": (("latitude", "longitude"), np.asarray([[9806.65, 9806.65], [0.0, 0.0]]), {"units": "m**2 s**-2"}),
					"lsm": (("latitude", "longitude"), np.asarray([[1.0, 1.0], [0.0, 0.0]])),
				},
				coords={"latitude": stored_latitudes, "longitude": longitudes},
			).to_netcdf(path)
			fields = load_static_surface_fields(path, requested_latitudes, longitudes)
		self.assertTrue(np.allclose(fields["orography_m"][:, 0], [0.0, 1000.0], atol=1.0e-3))
		self.assertEqual(fields["land_fraction"][:, 0].tolist(), [0.0, 1.0])

	def test_pressure_estimate_is_labelled_helper_not_observed_input(self) -> None:
		mslp = np.full((2, 1, 2), 1013.25, dtype=np.float32)
		orography = np.asarray([[0.0, 1500.0]], dtype=np.float32)
		estimate = estimate_surface_pressure_hpa(mslp, orography)
		self.assertEqual(estimate.shape, mslp.shape)
		self.assertAlmostEqual(float(estimate[0, 0, 0]), 1013.25, places=2)
		self.assertGreater(float(estimate[0, 0, 1]), 840.0)
		self.assertLess(float(estimate[0, 0, 1]), 850.0)

	def test_pressure_estimate_rejects_shape_mismatch(self) -> None:
		with self.assertRaisesRegex(ValueError, "does not match MSLP grid"):
			estimate_surface_pressure_hpa(np.ones((2, 3, 4)), np.ones((2, 4)))


if __name__ == "__main__":
	unittest.main()
