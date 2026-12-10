"""September 2026 replay tests with synthetic tables and private worker copies."""

import csv
from pathlib import Path
import runpy
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, call, patch

from lps import _era5_extension as extension, era5


MONTHS = ("202412", *(f"2025{m:02d}" for m in range(1, 13)), *(f"2026{m:02d}" for m in range(1, 10)))
HEADER = b"track_id,time,lon\n"


class TestEra5Extension(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(self.enterContext(TemporaryDirectory()))
        self.bridge = self.tmp / "bridge.csv"
        self.whole = self.tmp / "whole.csv"

    def test_whole_parents_preserve_bytes_and_order(self):
        december = b"12,2025-12-31 16:00:00,88.01000000000000001\n"
        january = b"12,2026-01-01 00:00:00,8.801e+01\n"
        september = b"3,2026-09-30 23:00:00,77.000000\n"
        self.bridge.write_bytes(HEADER + december + b"1,2025-12-31 23:00:00,82.0\n" + january + september)
        extension._whole_parents(self.bridge, self.whole)
        self.assertEqual(self.whole.read_bytes(), HEADER + december + january + september)

    def test_invalid_or_empty_bridge_leaves_no_output(self):
        for data in (b"", b"time,track_id,lon\n", HEADER, HEADER + b"broken\n",
                     HEADER + b",2026-01-01 00:00:00,80\n", HEADER + b"1,,80\n2,2026-01-01 00:00:00,81\n",
                     HEADER + b"1,2025-12-31 23:00:00,80\n"):
            with self.subTest(data=data):
                self.bridge.write_bytes(data)
                with self.assertRaises(ValueError):
                    extension._whole_parents(self.bridge, self.whole)
                self.assertFalse(self.whole.exists())

    def test_private_workers_cover_december_to_september(self):
        root = era5._Replay({}, self.tmp / "out", self.tmp / "work").root
        source = era5._RESOURCES / "linking"
        names = (era5._STAGE, "production/v5.5/reclassify_calibrated_intensity.py", "enrich_lps531_catalogue.py")
        original = {name: (source / name).read_bytes() for name in names}
        extension._adapt_workers(root)
        for name, before in original.items():
            self.assertEqual((source / name).read_bytes(), before)
            self.assertNotEqual((root / name).read_bytes(), before)
        stage = runpy.run_path(str(root / era5._STAGE))["main"]
        launch = Mock()
        with patch.dict(stage.__globals__, run=launch):
            for task, month in enumerate(MONTHS[-10:]):
                with patch("sys.argv", ["worker", "closed_isobars", "--task-id", str(task)]):
                    stage()
                args = launch.call_args.args[0]
                self.assertEqual(args[args.index("--yyyymm") + 1], month)
            with patch("sys.argv", ["worker", "closed_isobars", "--task-id", "10"]), self.assertRaises(ValueError):
                stage()
        with self.assertRaisesRegex(ValueError, "Unexpected period definition"):
            extension._adapt_workers(root)

    def test_saved_candidates_shorten_only_the_weather_period(self):
        for config, weather in (({}, MONTHS), ({"candidates": "saved"}, MONTHS[-10:])):
            with self.subTest(config=config):
                root = self.tmp / str(len(weather))
                (root / "production/v5.6").mkdir(parents=True)
                (root / "tracks").mkdir()
                (root / "tracks/bridge.csv").write_bytes(HEADER + b"1,2026-01-01 00:00:00,80\n")
                replay = Mock(spec=era5._Replay, config=config, root=root)
                with (patch.object(extension, "_link_extension"), patch.object(extension, "_adapt_workers"),
                      patch.object(extension, "_write_increment")):
                    extension.reconstruct(replay, {"overlap_2025": {}}, self.tmp / "original.parquet")
                replay.weather.assert_called_once_with(weather)
                replay._collection.assert_called_once_with(not config, MONTHS)
                replay._merge_links.assert_called_once_with(historical=False)
                replay._classify.assert_called_once_with("tracks/whole-parents.csv", contour_months=10)

    def test_link_workers_receive_ordered_overlap_and_terminal_blocks(self):
        replay = era5._Replay({}, self.tmp / "out", self.tmp / "work")
        replay.add_2026_inputs()
        files = [{"month": m, "path": f"{m}.csv"} for m in reversed(MONTHS)]
        collection = era5._write(replay.root / "tracks/lps_v5.3.json", {"files": files})
        overlap = {"links": "2025-with-January"}
        with patch.object(era5, "_run") as run, patch.object(era5, "_check_links") as check:
            extension._link_extension(replay, collection, overlap)
        self.assertEqual(run.call_args_list, [call(replay.root, era5._LINK, "worker", "--task-id", i) for i in (0, 1)])
        tasks = replay.root / "production/v5.5/run"
        self.assertEqual(check.call_args_list, [call(tasks / "tasks/2025", overlap),
                                                call(tasks / "tasks/2026", replay.references["blocks"]["2026"])])
        with (tasks / "task_manifest.csv").open(newline="") as stream:
            rows = list(csv.DictReader(stream))
        self.assertEqual([r["core_year"] for r in rows], ["2025", "2026"])
        for row, months in zip(rows, (MONTHS[:14], MONTHS[-10:]), strict=True):
            path = Path(row["candidate_list"])
            self.assertEqual(path.read_text().splitlines(), [f"{m}.csv" for m in months])
            self.assertEqual(row["candidate_list_sha256"], era5._digest(path))
