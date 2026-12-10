"""Small gridded fixtures exercise the public input boundary without any archives."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import pandas as pd
import xarray as xr

from lps import plan
from lps.inputs import inspect_inputs, prepare, resolve_files


def winds():
    coords = {
        "valid_time": pd.date_range("2025-09-01", periods=4, freq="6h"),
        "plev": ("plev", [100000, 50000, 70000, 85000], {"units": "Pa"}),
        "lat": [20, 19, 18],
        "lon": [75, 74, 73, 72],
    }
    values = np.arange(4 * 4 * 3 * 4, dtype="float32").reshape(4, 4, 3, 4)
    return xr.Dataset({
        "ua": (tuple(coords), values, {"units": "m s**-1"}),
        "va": (tuple(coords), values + 1, {"units": "m/s"}),
    }, coords=coords)


def forecast():
    data = winds()
    data["vo"] = (data.ua.dims, np.full(data.ua.shape, 2e-5), {"units": "s**-1"})
    shape = (4, 3, 4)
    for name, value, units in (("mslp", 100800, "Pa"), ("uas", 3.6, "km/h"),
                               ("vas", 1, "kt"), ("tp", 1, "mm")):
        data[name] = (("valid_time", "lat", "lon"), np.full(shape, value, dtype=float), {"units": units})
    return data


def rain(kind="interval", **settings):
    return {"variables": {"precip": {"kind": kind, **settings}}}


class TestInputs(unittest.TestCase):
    def test_select_and_crop_before_loading(self):
        ds = winds().expand_dims(realization=[2, 7]).copy(deep=True)
        ds.ua.values[0] = np.nan
        ds.va.values[1, 0] = np.nan
        ds.ua.loc[{"lon": 75}] = np.nan
        cfg = {"select": {"realization": 7},
               "time_range": ["2025-09-01T07:00+01:00", "2025-09-01T18:00Z"],
               "input_bounds": [72, 74.5, 18, 20]}
        report = plan(ds, cfg)
        self.assertTrue(report["ready"], report["errors"])
        self.assertEqual(report["time"]["start"], "2025-09-01T06:00:00")
        self.assertEqual(report["time"]["count"], 3)
        self.assertEqual(report["grid"]["longitude"]["max"], 74)
        for option in cfg:
            self.assertEqual(report["config"][option], cfg[option])
        out = prepare(ds, report["config"])
        xr.testing.assert_equal(out, prepare(winds().isel(valid_time=slice(1, None), lon=slice(1, None))))
        self.assertTrue(np.isfinite(out.u).all())

    def test_select_requires_exact_unique_coordinate_labels(self):
        ds = winds().expand_dims(realization=[2, 7])
        for selectors, pattern in [
                ({"unknown": 0}, "Unknown select dimension"),
                ({"realization": 1}, "label .*not found"),
                ({"realization": [2, 7]}, "one exact coordinate label"),
                ({"plev": 85000}, "required axis"),
                ({"lat": 20}, "required axis")]:
            with self.subTest(selectors=selectors):
                cfg = {"select": selectors}
                self.assertFalse(inspect_inputs(ds, cfg)["ready"])
                with self.assertRaisesRegex(ValueError, pattern):
                    prepare(ds, cfg)
        for invalid in (ds.drop_vars("realization"), ds.assign_coords(realization=[2, 2])):
            with self.assertRaisesRegex(ValueError, "unique labels"):
                prepare(invalid, {"select": {"realization": 2}})
        ds = ds.expand_dims(experiment=["analysis", "hindcast"])
        with self.assertRaisesRegex(ValueError, "unexpected dimensions"):
            prepare(ds, {"select": {"realization": 7}})
        xr.testing.assert_equal(prepare(ds, {"select": {"realization": 7, "experiment": "analysis"}}),
                                prepare(winds()))

    def test_select_initialization_on_two_dimensional_valid_time(self):
        ds = winds().rename({"valid_time": "step"}).expand_dims(
            initialization=pd.date_range("2025-09-01", periods=2))
        valid = np.stack([ds.step.values, ds.step.values + np.timedelta64(1, "D")])
        ds = ds.assign_coords(valid_time=(("initialization", "step"), valid))
        out = prepare(ds, {"select": {"initialization": "2025-09-02T00:00Z"}})
        np.testing.assert_array_equal(out.time, valid[1])
        with self.assertRaisesRegex(ValueError, "not found"):
            prepare(ds, {"select": {"initialization": "2025-09-02T01:00Z"}})

    def test_time_range_and_bounds_must_be_unambiguous(self):
        for config, pattern in [
                ({"time_range": ["2025-09-01", "2025-09-01T13:00"]}, "exact time_range"),
                ({"time_range": ["2025-09-02", "2025-09-03"]}, "no data"),
                ({"time_range": ["2025-09-02", "2025-09-01"]}, "increasing"),
                ({"time_range": ["2025-09-01T00:30", "2025-09-02"]}, "whole UTC"),
                ({"time_range": ["invalid", "2025-09-02"]}, "timestamp"),
                ({"input_bounds": [74, 72, 18, 20]}, "non-wrapping"),
                ({"input_bounds": [72, 73, 18, 20]}, "at least 3 longitude"),
                ({"input_bounds": [72, 75, 15, 17]}, "at least 3 latitude")]:
            with self.subTest(config=config):
                self.assertFalse(plan(winds(), config)["ready"])
                with self.assertRaisesRegex(ValueError, pattern):
                    prepare(winds(), config)

    def test_select_in_split_files_and_require_endpoints_for_each_variable(self):
        ds = winds().expand_dims(realization=[2, 7])
        with TemporaryDirectory() as directory:
            root = Path(directory)
            for name in ("ua", "va"):
                for i in range(4):
                    ds[[name]].isel(valid_time=i).to_netcdf(root / f"{name}-{i}.nc", engine="scipy")
            cfg = {"files": str(root / "*.nc"), "select": {"realization": 2},
                   "time_range": ["2025-09-01T06:00", "2025-09-01T12:00"],
                   "input_bounds": [73, 75, 18, 20]}
            report = plan(cfg)
            self.assertTrue(report["ready"], report["errors"])
            out = prepare(config=report["config"])
            xr.testing.assert_equal(out, prepare(winds().isel(valid_time=slice(1, 3), lon=slice(3))))
            (root / "va-2.nc").unlink()
            with self.assertRaisesRegex(ValueError, "variables.v .*exact time_range"):
                prepare(config=cfg)

    def test_selected_forecast_accumulates_only_the_requested_intervals(self):
        cfg = dict(rain(), time_range=["2025-09-01T06:00", "2025-09-01T18:00"])
        out = prepare(forecast(), cfg)
        np.testing.assert_array_equal(out.precip[:, 0, 0], [0, 1, 2])

    def test_inspection_and_canonical_dimensions(self):
        ds = winds().transpose("lat", "lon", "plev", "valid_time")
        report = inspect_inputs(ds)
        json.dumps(report, allow_nan=False)
        self.assertTrue(report["ready"], report["errors"])
        self.assertEqual(report["config"]["product"], "wind-only-candidates")
        self.assertEqual(report["config"]["coordinates"]["level"], "plev")
        self.assertEqual(report["config"]["variables"]["u"]["name"], "ua")
        self.assertEqual(report["time"]["native_step_hours"], 6)
        self.assertEqual(report["levels_hpa"], [1000, 850, 700, 500])
        out = prepare(ds, report["config"])
        self.assertEqual(out.u.dims, ("time", "level", "latitude", "longitude"))
        np.testing.assert_array_equal(out.level, [850, 700, 500])
        np.testing.assert_array_equal(out.latitude, [18, 19, 20])
        np.testing.assert_array_equal(out.longitude, [72, 73, 74, 75])
        np.testing.assert_array_equal(out.u, winds().ua.values[:, [3, 2, 1], ::-1, ::-1])
        self.assertEqual(out.u.dtype, np.dtype("float32"))
        self.assertEqual(ds.plev.attrs["units"], "Pa")

    def test_config_mapping_and_fallback_units(self):
        ds = winds().rename({"ua": "zonal", "va": "meridional", "lat": "y", "plev": "z"})
        ds.z.attrs.clear()
        ds.zonal.attrs.clear()
        config = {"coordinates": {"latitude": "y", "level": "z"}, "level_units": "Pa",
                  "variables": {"eastward_wind": {"name": "zonal", "units": "m/s"},
                                "northward_wind": "meridional"}}
        xr.testing.assert_equal(prepare(ds, config), prepare(winds()))

    def test_cf_standard_names_and_auxiliary_time(self):
        ds = winds().rename({"ua": "a", "va": "b", "lat": "y"})
        ds.a.attrs["standard_name"] = "eastward_wind"
        ds.b.attrs["standard_name"] = "northward_wind"
        ds.y.attrs["standard_name"] = "latitude"
        ds = ds.rename_dims({"valid_time": "step"}).assign_coords(time=np.datetime64("2025-09-01"))
        xr.testing.assert_equal(prepare(ds), prepare(winds()))

    def test_duplicate_and_missing_fields(self):
        ds = winds()
        ds["u"] = ds.ua
        with self.assertRaisesRegex(ValueError, "ambiguous"):
            prepare(ds)
        self.assertTrue(inspect_inputs(ds, {"variables": {"u": "ua"}})["ready"])
        report = inspect_inputs(ds.drop_vars("va"))
        self.assertFalse(report["ready"])
        self.assertTrue(any("variables.v" in err for err in report["errors"]))
        with self.assertRaisesRegex(ValueError, "variables.msl"):
            prepare(winds(), {"product": "forecast"})
        with self.assertRaisesRegex(ValueError, "both u and v"):
            prepare(winds(), {"variables": {"v": "ua"}})

    def test_explicit_missing_mapping_cannot_silently_change_the_product(self):
        for field, spec in (("msl", "renamed_pressure"), ("precip", {"kind": "interval"}),
                            ("u10", "missing"), ("v10", {"name": "missing"})):
            with self.subTest(field=field):
                config = {"variables": {field: spec}}
                report = plan(winds(), config)
                self.assertFalse(report["ready"])
                self.assertTrue(any(f"variables.{field}" in error for error in report["errors"]))
                with self.assertRaisesRegex(ValueError, f"variables.{field}"):
                    prepare(winds(), config)
                config["product"] = "wind-only-candidates"
                report = plan(winds(), config)
                self.assertTrue(report["ready"], report["errors"])
                self.assertTrue(any(f"variables.{field}" in msg for msg in report["warnings"]))

    def test_explicit_vorticity_opt_out_survives_configuration_round_trip(self):
        ds = forecast()
        cfg = rain()
        cfg["variables"]["vo"] = None
        report = inspect_inputs(ds, cfg)
        self.assertTrue(report["ready"], report["errors"])
        self.assertIsNone(report["config"]["variables"]["vo"])
        self.assertNotIn("vo", prepare(ds, report["config"]))

    def test_unlabelled_single_level_never_broadcasts(self):
        with self.assertRaisesRegex(ValueError, "level"):
            prepare(winds().isel(plev=1, drop=True))
        ds = winds()
        ds["ua"] = ds.ua.isel(plev=1, drop=True)
        with self.assertRaisesRegex(ValueError, "missing level coordinate"):
            prepare(ds)
        with self.assertRaisesRegex(ValueError, "850 hPa"):
            prepare(winds().isel(plev=slice(3)))
        with self.assertRaisesRegex(ValueError, "duplicate pressure"):
            prepare(winds().isel(plev=[1, 2, 3, 3]))

    def test_pressure_units_and_user_metadata_must_agree(self):
        ds = winds()
        with self.assertRaisesRegex(ValueError, "conflicting units"):
            prepare(ds, {"level_units": "hPa"})
        ds.plev.attrs.clear()
        with self.assertRaisesRegex(ValueError, "level_units"):
            prepare(ds)
        ds.plev.attrs["units"] = "sigma"
        with self.assertRaisesRegex(ValueError, "unsupported units"):
            prepare(ds)
        ds = winds()
        ds.ua.attrs.clear()
        with self.assertRaisesRegex(ValueError, "missing units"):
            prepare(ds)

    def test_unsupported_grid_and_extra_axes(self):
        ds = winds()
        with self.assertRaisesRegex(ValueError, "member"):
            prepare(ds.expand_dims(member=[1]))
        with self.assertRaisesRegex(ValueError, "duplicate"):
            prepare(ds.isel(lon=[0, 0, 1]))
        with self.assertRaisesRegex(ValueError, "rectilinear"):
            prepare(ds.assign_coords(lat=(("lat", "lon"), np.ones((3, 4)))))
        ds.lon.attrs["units"] = "radian"
        with self.assertRaisesRegex(ValueError, "degrees east"):
            prepare(ds)

    def test_clock(self):
        ds = winds()
        with self.assertRaisesRegex(ValueError, "duplicate valid"):
            prepare(ds.isel(valid_time=[0, 1, 1]))
        with self.assertRaisesRegex(ValueError, "missing"):
            prepare(ds.isel(valid_time=[0, 1, 3]))
        with self.assertRaisesRegex(ValueError, "missing"):
            prepare(ds.isel(valid_time=[0, 2]))
        with self.assertRaisesRegex(ValueError, "expected 3 h"):
            prepare(ds, {"native_step_hours": 3})
        with self.assertRaisesRegex(ValueError, "whole UTC hours"):
            prepare(ds.assign_coords(valid_time=ds.valid_time + np.timedelta64(30, "m")))
        with self.assertRaisesRegex(ValueError, "Gregorian"):
            prepare(ds.assign_coords(valid_time=[0, 6, 12, 18]))
        xr.testing.assert_equal(prepare(ds), prepare(ds.isel(valid_time=slice(None, None, -1))))

    def test_resolution_and_multifile_by_variable_level_and_time(self):
        ds = winds()
        with TemporaryDirectory() as directory:
            base = Path(directory)
            for name in ("ua", "va"):
                for i in range(2):
                    for j in range(1, 4):
                        part = ds[[name]].isel(valid_time=slice(i * 2, i * 2 + 2), plev=j)
                        part.to_netcdf(base / f"{name}-{1-i}-{j}.nc", engine="scipy")
            cfg = {"_base": base, "files": ["ua-*.nc", "va-*.nc"]}
            files = resolve_files(config=cfg)
            self.assertEqual(len(files), 12)
            self.assertEqual(resolve_files(files + [files[0]]), files)
            report = inspect_inputs(config=cfg)
            json.dumps(report)
            self.assertTrue(report["ready"], report["errors"])
            self.assertNotIn("_base", report["config"])
            xr.testing.assert_equal(prepare(config=report["config"]), prepare(ds))
            with self.assertRaisesRegex(FileNotFoundError, "missing"):
                resolve_files(["ua*.nc", "missing.nc"], cfg)
            files[0].unlink()
            with self.assertRaisesRegex(ValueError, "inconsistent valid times"):
                prepare(config=cfg)

    def test_grid_and_times_must_match_across_files(self):
        ds = winds()
        with TemporaryDirectory() as directory:
            path = Path(directory)
            ds[["ua"]].to_netcdf(path / "u.nc", engine="scipy")
            v = ds[["va"]]
            v.assign_coords(lat=[19, 20, 21]).to_netcdf(path / "v.nc", engine="scipy")
            with self.assertRaisesRegex(ValueError, "inconsistent latitude"):
                prepare(path / "*.nc")
            v.isel(valid_time=slice(1, None)).to_netcdf(path / "v.nc", engine="scipy")
            with self.assertRaisesRegex(ValueError, "valid times do not match"):
                prepare(path / "*.nc")

    def test_forecast_units_and_explicit_precipitation_semantics(self):
        ds = forecast()
        report = inspect_inputs(ds)
        self.assertFalse(report["ready"])
        self.assertEqual(report["config"]["product"], "forecast")
        with self.assertRaisesRegex(ValueError, "kind"):
            prepare(ds)
        out = prepare(ds, rain())
        np.testing.assert_allclose(out.msl, 1008)
        np.testing.assert_allclose(out.u10, 1)
        np.testing.assert_allclose(out.v10, 1852 / 3600)
        np.testing.assert_allclose(out.vo, 2)
        self.assertEqual(out.precip.attrs["units"], "mm")
        np.testing.assert_array_equal(out.precip.values[:, 0, 0], [0, 1, 2, 3])
        ds.tp.attrs["units"] = "m"
        ds.tp.values[:] /= 1000
        np.testing.assert_array_equal(prepare(ds, rain()).precip, out.precip)
        self.assertEqual(set(prepare(ds, {"product": "wind-only-candidates"}).data_vars), {"u", "v"})

    def test_rate_requires_rate_units_and_end_stamped_intervals(self):
        ds = forecast()
        with self.assertRaisesRegex(ValueError, "unsupported units"):
            prepare(ds, rain("rate"))
        ds.tp.attrs["units"] = "kg m**-2 s**-1"
        ds.tp.values[0] = np.nan
        ds.tp.values[1:] = 1 / 3600
        np.testing.assert_allclose(prepare(ds, rain("rate")).precip[:, 0, 0], [0, 6, 12, 18])
        ds.tp.values[2, 1, 1] = np.nan
        with self.assertRaisesRegex(ValueError, "missing or negative"):
            prepare(ds, rain("rate"))

    def test_cumulative_resets_are_never_interpreted_as_dry(self):
        ds = forecast()
        ds.tp.values[:] = np.arange(4)[:, None, None]
        with self.assertRaisesRegex(ValueError, "reset"):
            prepare(ds, rain("cumulative"))
        config = rain("cumulative", reset="never")
        np.testing.assert_array_equal(prepare(ds, config).precip[:, 0, 0], [0, 1, 2, 3])
        ds.tp.values[3] = 0
        self.assertTrue(inspect_inputs(ds, config)["ready"])  # Metadata only.
        with self.assertRaisesRegex(ValueError, "non-decreasing"):
            prepare(ds, config)

    def test_reject_entirely_missing_frame_but_keep_masks(self):
        ds = winds()
        ds.ua.values[1, 1, 1, 1] = np.nan
        self.assertEqual(int(prepare(ds).u.isnull().sum()), 1)
        ds.ua.values[1, 1] = np.nan
        self.assertTrue(inspect_inputs(ds)["ready"])
        with self.assertRaisesRegex(ValueError, "entirely missing"):
            prepare(ds)


if __name__ == "__main__":
    unittest.main()
