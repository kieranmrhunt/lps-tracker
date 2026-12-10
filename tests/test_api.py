"""Exercise user workflows from a wheel or a checkout without private data."""
import contextlib
from io import StringIO
import json
from pathlib import Path
import runpy
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import pandas as pd
import xarray as xr

from lps import plan, reproduce, track, verify
from lps.cli import main
from lps.fields import interpolate_hourly
from lps.trailblazer import reference
from test_forecast import vortex

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


class TestPublicInterface(unittest.TestCase):
    def setUp(self):
        self.temp = TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.output = self.root / "new"
        self.winds = runpy.run_path(str(EXAMPLES / "make_winds.py"))["example"]()

    def cli(self, *args, status=0):
        stdout, stderr = StringIO(), StringIO()
        with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
            code = main([str(a) for a in args])
        self.assertEqual(code, status, stderr.getvalue())
        return json.loads(stdout.getvalue()) if stdout.getvalue() else stderr.getvalue()

    def test_quickstart_and_reference_table(self):
        path = self.root / "winds.nc"
        self.winds.to_netcdf(path)
        cfg = self.root / "winds.yml"
        inspected = self.cli("inspect", path, "--write-config", cfg)
        self.assertTrue(inspected["ready"])
        self.cli("inspect", path, "--write-config", cfg, status=2)
        checked = self.cli("plan", cfg)
        self.assertEqual(checked["hourly_frames"], 49)
        self.assertEqual({cfg, path}, set(self.root.iterdir()))
        res = self.cli("track", cfg, "--output", self.output)
        self.assertEqual((res["tracks_24h"], res["track_hours"]), (1, 49))
        expected = pd.read_csv(EXAMPLES / "expected.tsv", sep="\t")
        actual = pd.read_csv(self.output / "tracks_native.csv")
        pd.testing.assert_frame_equal(expected, actual[list(expected)], atol=1e-5, rtol=0)
        self.assertTrue(actual["imd_category"].isna().all())
        self.assertTrue(self.cli("verify", self.output)["verified"])
        copy = self.root / "copy"
        self.cli("track", cfg, "--output", copy)
        self.cli("verify", copy, "--against", self.output)
        before = (self.output / "tracks.csv").read_bytes()
        self.cli("track", cfg, "--output", self.output, status=2)
        self.assertEqual(before, (self.output / "tracks.csv").read_bytes())
        (self.output / "tracks.csv").write_bytes(before[:-1])
        self.assertIn("tracks.csv", self.cli("verify", self.output, status=2))

    def test_memory_config_round_trip_and_zero_tracks(self):
        self.winds["ua"] = xr.zeros_like(self.winds.ua)
        self.winds["va"] = xr.zeros_like(self.winds.va)
        cfg = plan(self.winds)["config"]
        result = track(self.winds, cfg, output=self.output)
        self.assertTrue(result.tracks.empty)
        for name in ("tracks.csv", "tracks_native.csv", "rejected.csv.gz",
                     "linked_candidates.csv.gz", "candidates.csv.gz"):
            self.assertIn("time", pd.read_csv(self.output / name))
        verify(self.output)

    def test_malformed_and_incomplete(self):
        bad = self.root / "malformed.yml"
        bad.write_text("files: []\nfiles: []\n")
        self.assertIn("unique", self.cli("plan", bad, status=2))
        with self.assertRaisesRegex(ValueError, "Unknown tracking"):
            plan(self.winds, {"prodcut": "forecast"})
        with self.assertRaisesRegex(ValueError, "domain"):
            track(self.winds, {"domain": [-20, 10, 10, 30]}, output=self.output)
        self.assertFalse(self.output.exists())
        self.output.mkdir()
        with self.assertRaisesRegex(ValueError, "completed run"):
            verify(self.output)
        (self.output / "run.json").write_text(json.dumps(
            {"schema": 1, "recipe": "test", "status": "complete", "outputs": {"tracks.csv": None}}))
        with self.assertRaisesRegex(ValueError, "Invalid"):
            verify(self.output)

    def test_forecast_plan_and_compact_cycle(self):
        data = vortex()
        cfg = {"variables": {"precip": {"kind": "interval"}}}
        for bad in ({"cycle": "2030-01-01"}, {"cycle": 2025030100}, {"cycle": "no-date"},
                    {"member": ""}, {"role": "  "}, {"domain": [60, 90, 5, 25]}):
            self.assertFalse(plan(data, dict(cfg, **bad))["ready"])
        result = track(data, dict(cfg, cycle="2025030100"), output=self.output)
        self.assertEqual(len(result.tracks), 1)
        actual = pd.read_csv(self.output / "tracks.csv")
        self.assertEqual(len(actual), 49)
        self.assertEqual(pd.to_datetime(actual.valid_time.iloc[-1], utc=True),
                         pd.Timestamp("2025-03-03T00:00:00Z"))
        verify(self.output)

    def test_yaml_relative_to_file(self):
        self.winds.to_netcdf(self.root / "winds.nc")
        cfg = self.root / "config.yml"
        cfg.write_bytes((EXAMPLES / "winds.yml").read_bytes())
        self.assertEqual(plan(cfg)["files"], [str(self.root / "winds.nc")])
        self.assertFalse(plan(self.winds, {"product": "forecast"})["ready"])
        self.assertFalse(plan(self.winds, {"domain": [0, 20, 5, 15]})["ready"])
        self.assertTrue(plan(self.winds, {"domain": [60, 90, 10, 25]})["ready"])

    def test_historical_interpolation_is_explicit(self):
        values = np.array([2., np.nan, 6.])
        steps = np.array([3, 6, 9])
        self.assertEqual(interpolate_hourly(values, steps)[0], 2.)
        self.assertTrue(np.isnan(interpolate_hourly(values, steps, historical=True)[0]))
        np.testing.assert_array_equal(steps, [3, 6, 9])
        with self.assertRaises(ValueError):
            interpolate_hourly(values, [0, 1, 9])

    def test_recipe_mismatch_and_job_inventories(self):
        for case, count, selected in [("kerala-2018", 5, 8), ("asna-2024", 46, 1005),
                                     ("trailblazer-gulab-shaheen", 73, 566)]:
            self.assertEqual(len(reference(case)["jobs"]), count)
            self.assertEqual(reference(case)["match"]["rows"], selected)
        with self.assertRaisesRegex(ValueError, "disagree"):
            reproduce("kerala-2018", {"recipe": "asna-2024"}, output=self.output)
        with self.assertRaisesRegex(ValueError, "Unknown job"):
            reproduce("asna-2024", {"source": "../demo"}, output=self.output)
        self.assertFalse(self.output.exists())


if __name__ == "__main__":
    unittest.main()
