"""Forecast public API, historical regressions and opt-in private GRIB checks."""
from __future__ import annotations

import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import pandas as pd
import xarray as xr

from lps._forecast_tigge import GRID_LATS, GRID_LONS, _legacy_precip, _legacy_vorticity
from lps._forecast_v56 import (
    assign_systems,
    filter_unphysical_tracks,
    merge_persistent_same_member_coalescences,
    rolling_24h,
)
from lps.fields import relative_vorticity_x1e5
from lps.forecast import _hourly_mm, reproduce, track_member
from lps.inputs import prepare


def vortex():
    """A stationary cyclonic circulation with an unambiguous pressure minimum."""
    lat = np.arange(6, 32, dtype=np.float32)
    lon = np.arange(66, 101, dtype=np.float32)
    x, y = np.meshgrid(lon - 84, lat - 19)
    gaussian = np.exp(-0.5 * (x**2 + y**2) / 2**2)
    u, v = -y * 12 * gaussian, x * 12 * gaussian
    ds = xr.Dataset(coords={
        "time": pd.date_range("2025-03-01", periods=9, freq="6h"),
        "level": ("level", [850, 700, 500], {"units": "hPa"}),
        "latitude": lat, "longitude": lon,
    })
    for name, data in (("u", u), ("v", v)):
        ds[name] = (
            ("time", "level", "latitude", "longitude"),
            np.broadcast_to(data, (9, 3, *data.shape)), {"units": "m s-1"},
        )
    for name, data, units in (("msl", 1008 - 26 * gaussian, "hPa"), ("u10", u * 0.8, "m/s"),
                              ("v10", v * 0.8, "m/s"), ("precip", np.ones_like(u), "mm")):
        ds[name] = (
            ("time", "latitude", "longitude"), np.broadcast_to(data, (9, *data.shape)),
            {"units": units},
        )
    return ds


class TestForecast(unittest.TestCase):
    def test_prepared_vortex_through_publication(self):
        ds = prepare(vortex(), {"variables": {"precip": {"kind": "interval"}}})
        result = track_member(ds, member="p03", role="perturbed", expected_steps=list(range(0, 49, 6)))
        self.assertEqual(result.detector_candidates, 49)
        self.assertEqual(len(result.accepted), 49)
        self.assertEqual(len(result.tracks), 1)
        track = result.tracks[0]
        self.assertEqual(track["id"], "p03-T01")
        self.assertNotIn("system_id", track)
        self.assertEqual(track["publication_gate"], "forecast-window-edge")
        self.assertEqual([p[0] for p in track["points"]], list(range(49)))
        np.testing.assert_allclose([p[1:3] for p in track["points"]], [[84, 19]] * 49, atol=0.01)
        self.assertEqual(result.motion_rejections, [])
        json.dumps(result.tracks, allow_nan=False)

    def test_missing_precipitation_and_no_centres(self):
        ds = vortex().drop_vars("precip")
        for name in ("u", "v", "u10", "v10"):
            ds[name] = xr.zeros_like(ds[name])
        ds["msl"] = xr.full_like(ds.msl, 1008)
        result = track_member(ds)
        self.assertEqual(result.tracks, [])
        self.assertEqual(result.detector_candidates, 0)
        self.assertIn("time", result.candidates)
        self.assertIn("position_source", result.accepted)
        self.assertIn("reject_reason", result.rejected)

    def test_cannot_reuse_one_unlabelled_layer(self):
        ds = vortex()
        ds["u"] = ds.u.sel(level=850, drop=True)
        with self.assertRaisesRegex(ValueError, "pressure level"):
            track_member(ds)
        with self.assertRaisesRegex(ValueError, "850, 700 and 500"):
            track_member(vortex().sel(level=[850, 700]))
        with self.assertRaisesRegex(ValueError, "one member"):
            track_member(vortex().expand_dims(member=["c00", "p01"]))

    def test_reject_missing_leads_and_wrong_cycle(self):
        ds = vortex()
        with self.assertRaisesRegex(ValueError, "1–6 hours"):
            track_member(ds.isel(time=[0, 2]))
        with self.assertRaisesRegex(ValueError, "expected forecast leads"):
            track_member(ds.isel(time=[0, 1]), expected_steps=[0, 6, 12])
        with self.assertRaisesRegex(ValueError, "whole UTC hours"):
            track_member(ds, cycle="2025-03-01 00:01")
        with self.assertRaisesRegex(ValueError, "nonnegative"):
            track_member(ds, cycle="2025030106")

    def test_interval_amounts_and_resets(self):
        data = np.array([np.nan, 1.0, 2.0])[:, None, None]
        hourly = _hourly_mm(data, [0, 6, 12], "interval")
        self.assertTrue(np.isnan(hourly[0]).all())
        self.assertAlmostEqual(float(hourly[1:7].sum()), 1.0)
        self.assertAlmostEqual(float(hourly[7:].sum()), 2.0)
        with self.assertRaisesRegex(ValueError, "resetting"):
            _hourly_mm(np.array([0, 2, 1])[:, None, None], [0, 6, 12], "cumulative")

    def test_historical_gap_masks_two_intervals(self):
        field = np.ones((1, 1), dtype=np.float32)
        steps = list(range(0, 49, 6))
        data = {("p01", step, "tp", 0): field * step for step in steps if step not in {0, 12}}
        hourly, gaps = _legacy_precip(data, "p01", steps, np.zeros_like(field))
        self.assertEqual(gaps, [12])
        self.assertTrue(np.isnan(hourly[7:19]).all())
        np.testing.assert_allclose(hourly[19:], 1, atol=2e-6)
        totals, counts = rolling_24h(hourly)
        self.assertEqual(counts[41, 0, 0], 23)
        self.assertTrue(np.isnan(totals[41, 0, 0]))
        self.assertEqual(totals[42, 0, 0], 24)

    def test_legacy_and_new_wind_derivatives_are_distinct(self):
        u = np.full((len(GRID_LATS), len(GRID_LONS)), 20.0)
        v = np.zeros_like(u)
        modern = relative_vorticity_x1e5(u, v, latitudes=GRID_LATS, longitudes=GRID_LONS)
        self.assertAlmostEqual(float(modern[45, 0]), 0.181, places=3)
        np.testing.assert_array_equal(_legacy_vorticity(u, v), np.zeros_like(u))

    def test_merge_and_motion_filter(self):
        rows = [{
            "time": time, "track_id": member, "lon": lon, "lat": 20,
            "position_source": "observed", "score_v53": score,
        } for time in pd.date_range("2025-02-01", periods=6, freq="h")
            for member, lon, score in [("a", 80.0, 3), ("b", 80.1, 4)]]
        merged, audit = merge_persistent_same_member_coalescences(pd.DataFrame(rows))
        self.assertEqual(len(merged), 6)
        self.assertEqual(audit[0]["continuation_source_track_id"], "b")
        good = {"id": "a", "points": [[0, 80, 20], [1, 80.2, 20]]}
        bad = {"id": "b", "points": [[0, 80, 20], [1, 83, 20]]}
        kept, rejects = filter_unphysical_tracks([good, bad])
        self.assertEqual(kept, [good])
        self.assertEqual(len(rejects), 1)

    def test_grouping_requires_three_shared_leads(self):
        tracks = [{
            "id": member + "-T01", "member": member, "start_step": 0, "max_vorticity": 9,
            "points": [[i, 81 + i * 0.1, 20] for i in range(count)],
        } for member, count in [("p01", 3), ("c00", 3), ("p02", 2)]]
        systems = assign_systems(tracks)
        self.assertEqual([t["system_id"] for t in tracks], ["S01", "S01", "S02"])
        self.assertEqual(systems[0]["member_count"], 2)

    def test_archive_rejects_missing_lead_and_duplicate_members(self):
        from lps.parameters import parameter_sha256

        with TemporaryDirectory() as tmp:
            path = Path(tmp)
            archive = {
                "cycle": "2025071100", "model": {"id": "tigge-mf"}, "horizon_hours": 12,
                "members": {"ids": ["c00"], "available": 1}, "steps": [0, 12],
                "method": {"parameter_sha256": parameter_sha256()}, "tracks": [], "systems": [],
            }
            config = {"_base": path, "archive": "reference.json", "sha256": "0" * 64,
                      "grib": "unread.grib"}
            (path / "reference.json").write_text(json.dumps(archive))
            with self.assertRaisesRegex(ValueError, "six-hourly"):
                reproduce(config, path / "new")
            archive.update(steps=[0, 6, 12], members={"ids": ["c00", "c00"], "available": 2})
            (path / "reference.json").write_text(json.dumps(archive))
            with self.assertRaisesRegex(ValueError, "distinct archived"):
                reproduce(config, path / "new")
            self.assertFalse((path / "new").exists())

    def test_replay_checks_inputs_before_writing(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp)
            (path / "input.grib").write_bytes(b"unexpected data")
            config = {"_base": path, "fixture": "mf-2025071100-p02", "grib": "input.grib"}
            with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
                reproduce(config, path / "new")
            with self.assertRaisesRegex(ValueError, "Unknown TIGGE"):
                reproduce(dict(config, extra="unused"), path / "new")
            with self.assertRaisesRegex(ValueError, "exactly one"):
                reproduce(dict(config, retained_root="."), path / "new")
            with self.assertRaises(FileExistsError):
                reproduce(config, path)
            self.assertFalse((path / "new").exists())


@unittest.skipUnless(os.getenv("LPS_TEST_TIGGE_ROOT"), "optional retained TIGGE inputs")
class TestHistoricalForecast(unittest.TestCase):
    def check_case(self, fixture, members, tracks, points, systems):
        with TemporaryDirectory() as tmp:
            config = {"fixture": fixture, "retained_root": os.environ["LPS_TEST_TIGGE_ROOT"]}
            archive = os.getenv("LPS_TEST_TIGGE_ARCHIVE")
            if archive:
                model, cycle = fixture.split("-")[:2]
                config["archive"] = Path(archive) / f"tigge-{model}" / f"{cycle}.json.gz"
            output = Path(tmp, "replay")
            summary = reproduce(config, output)
            self.assertTrue(summary["verified"])
            self.assertEqual(len(summary["members"]), members)
            self.assertEqual(summary["points"], points)
            self.assertEqual(summary["tracks"], tracks)
            self.assertEqual(summary["systems"], systems)
            self.assertEqual((output / "systems.json").is_file(), systems is not None)
            self.assertEqual(len(json.loads((output / "tracks.json").read_text())), tracks)

    def test_mf_member(self):
        self.check_case("mf-2025071100-p02", 1, 1, 49, None)

    def test_ukmo_member(self):
        self.check_case("ukmo-2016062900-c00", 1, 1, 127, None)

    @unittest.skipUnless(os.getenv("LPS_TEST_TIGGE_ENSEMBLES"), "optional full ensemble replay")
    def test_complete_ensembles(self):
        self.check_case("mf-2025071100", 35, 1, 49, 1)
        self.check_case("ukmo-2016062900", 12, 31, 3272, 2)
