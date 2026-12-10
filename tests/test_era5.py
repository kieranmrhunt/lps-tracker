"""Public replay contracts and optional regressions against the private archive."""
from __future__ import annotations

import csv
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import pandas as pd

from lps import reproduce, verify
from lps._scratch import private_scratch
from lps import era5


class TestEra5(unittest.TestCase):
    def test_frozen_manifest_and_portable_sources(self):
        root = era5._RESOURCES
        references = json.loads(era5._verify(root / "references.json", era5._REFERENCE_SHA256).read_bytes())
        sources = json.loads(era5._verify(root / "sources.json", references["sources"]).read_bytes())
        era5._verify(root / "environment.json", references["environment"])
        era5._verify(root / "link_protocol.json", references["freeze"]["link_protocol.json"])
        self.assertEqual(tuple(references["months"]), era5._MONTHS)
        self.assertEqual(len(references["blocks"]), 86)
        self.assertEqual(len(references["contours"]), 1032)
        self.assertEqual(sum(r["rows"] for r in references["months"].values()), 9930839)
        self.assertNotEqual(sources["detection/lps52_common.py"]["original"],
                            sources["linking/lps52_common.py"]["original"])
        for relative, record in sources.items():
            path = era5._verify(root / relative, record["sha256"])
            if path.suffix == ".py":
                compile(path.read_bytes(), relative, "exec")
        self.assertEqual(sources["detection/lps53_detect.py"]["sha256"],
                         "3102bfc2e340a82c81d01e18eee3ce963ee2325ce2efdfe815907c960a184456")
        self.assertEqual(sources["linking/lps53_link.py"]["sha256"],
                         "35c73057ba092b275ff80fe5e7b3d3390954288805278ccec3b2c33ce60f4cd3")

    def test_relocated_data_keeps_both_month_halos(self):
        self.assertEqual(era5._annual_months("1940"), era5._MONTHS[:13])
        self.assertEqual(era5._annual_months("2025"), era5._MONTHS[-13:])
        dates = era5._annual_months("2000")
        self.assertEqual((dates[0], dates[-1], len(dates)), ("199912", "200101", 14))
        with self.assertRaises(ValueError):
            era5._annual_months("2026")

    def test_link_checks_ignore_only_the_source_directory(self):
        with TemporaryDirectory() as d:
            path = Path(d) / "tracks.csv"

            def fingerprint(name, lat):
                with path.open("w", newline="") as stream:
                    writer = csv.writer(stream)
                    writer.writerow(["source_file", "lat"])
                    writer.writerow([name, lat])
                    writer.writerow(["<posterior>", 12.1])
                return era5._track_digest(path)

            archived = fingerprint("raw/a.csv", 12.01)
            self.assertEqual(archived, fingerprint("new path, relocated/a.csv", 12.01))
            self.assertNotEqual(archived, fingerprint("raw/b.csv", 12.01))
            self.assertNotEqual(archived, fingerprint("raw/a.csv", 12.02))

    def test_rejects_empty_false_and_nonboolean_qa(self):
        with TemporaryDirectory() as d:
            qa = Path(d) / "qa.json"
            for checks in ({}, {"a": False}, {"a": 1}, {"a": "pass"}, []):
                qa.write_text(json.dumps({"checks": checks, "schema": "test", "status": "pass"}))
                with self.assertRaises(ValueError):
                    era5._checked_qa(qa, "test")

    def test_does_not_run_or_certify_if_qa_bytes_change(self):
        with TemporaryDirectory() as d, patch.object(era5, "_run") as launch:
            root = Path(d)
            (root / "qa.json").write_text('{"status": "pass", "checks": {"a": true}}')
            config = root / "paths.yml"
            config.write_text("qa: qa.json\n")
            out = root / "new"
            with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
                reproduce("era5-v5.6", config, output=out)
            self.assertFalse((out / "run.json").exists())
            self.assertFalse((out / "public-release").exists())
            launch.assert_not_called()

    def test_never_overwrites_or_executes_unknown_stages(self):
        with TemporaryDirectory() as d, patch.object(era5, "_run") as launch:
            root = Path(d)
            with self.assertRaises(FileExistsError):
                era5.reproduce({}, root)
            for config in ({"stage": "../run"}, {"stage": "release", "weather": "abc"},
                           {"stage": "detect", "month": "202513"}, {"stage": "link", "year": -1}):
                with self.assertRaises(ValueError):
                    era5.reproduce(config, root / str(len(list(root.iterdir()))))
            launch.assert_not_called()

    def test_full_dispatch_uses_nonempty_month_manifests_and_all_contour_months(self):
        # Check dispatch independently of the expensive weather and physics workers.
        with TemporaryDirectory() as d:
            root = Path(d)
            run = era5._Replay({}, root, root / "private")
            prod = run.root / "production/v5.6"
            (prod / "initial_monthly_core_manifest.csv").write_text("task_id\n0\n1\n")
            (prod / "monthly_core_manifest.csv").write_text("task_id\n0\n")
            with (patch.object(run, "checked"), patch.object(era5, "_bind"),
                  patch.object(run, "weather"), patch.object(run, "_collection"),
                  patch.object(run, "_link_all"), patch.object(run, "package") as package,
                  patch.object(era5, "_run") as worker):
                run.full(True)
            stages = [call.args[2:] for call in worker.call_args_list if call.args[1] == era5._STAGE]
            self.assertEqual([s[-1] for s in stages if s[0] == "physics_initial"], [0, 1])
            self.assertEqual([s[-1] for s in stages if s[0] == "physics"], [0])
            self.assertEqual([s[-1] for s in stages if s[0] == "wind"], [0])
            self.assertEqual([s[-1] for s in stages if s[0] == "closed_isobars"], list(range(1032)))
            self.assertEqual(stages[-1], ("allseason_qa",))
            package.assert_called_once()

    def test_recovered_linker_on_synthetic_moving_centre(self):
        with TemporaryDirectory() as d:
            root = Path(d)
            run = era5._Replay({}, root, root / "private")
            features = pd.DataFrame({
                "time": pd.date_range("2001-06-01", periods=48, freq="h"),
                "candidate_uid": [f"centre-{i}" for i in range(48)],
                "lat": 19.0, "lon": [86.0 - 0.1 * i for i in range(48)],
                "centre_score": 12.0, "max_vort_smoothed": 15.0,
                "pressure_deficit_hpa": 8.0, "max_wind": 13.0, "heat_low_score": 0.0,
                "steering_u_ms": -3.0, "steering_v_ms": 0.0,
            })
            features.to_csv(run.root / "input.csv", index=False)
            era5._run(run.root, "lps53_link.py", "--candidates-glob", "input.csv",
                      "--tuning-light", "--params", era5._PARAMS, "--out", "tracks.csv")
            tracks = pd.read_csv(run.root / "tracks.csv")
            self.assertEqual(tracks["track_id"].nunique(), 1)
            self.assertEqual(tracks["candidate_uid"].tolist(), features["candidate_uid"].tolist())


@unittest.skipUnless(os.getenv("LPS_ERA5_ARCHIVE"), "set LPS_ERA5_ARCHIVE for the production archive")
class TestEra5Archive(unittest.TestCase):
    def replay(self, stage, **kwargs):
        config = {"archive": os.environ["LPS_ERA5_ARCHIVE"], "stage": stage, **kwargs}
        with private_scratch(os.getenv("LPS_REPLAY_TMP")) as d:
            out = Path(d) / stage
            result = reproduce("era5-v5.6", config, output=out)
            self.assertTrue(verify(out)["verified"])
            return result

    def test_release(self):
        result = self.replay("release")
        self.assertEqual((result["events"], result["rows"], result["columns"]), (2115, 351810, 58))

    def test_validate(self):
        self.assertEqual(self.replay("validate")["qa_checks"], 25)

    def test_classify(self):
        self.assertEqual(len(self.replay("classify")["public_sha256"]), 2)

    @unittest.skipUnless(os.getenv("LPS_ERA5_WEATHER"), "set LPS_ERA5_WEATHER for NetCDF replay")
    def test_forty_eight_hours(self):
        answer = self.replay("sample", weather=os.environ["LPS_ERA5_WEATHER"])
        self.assertEqual((answer["candidate_rows"], answer["accepted_output_rows"]), (560, 324))
