"""Optional bounded checks using the caller's local case archives."""
import os
from pathlib import Path
import unittest

from lps import reproduce, verify
from lps._scratch import private_scratch


class TestCases(unittest.TestCase):
    def check(self, case, env, points, hours, **kwargs):
        with private_scratch(os.getenv("LPS_REPLAY_TMP")) as root:
            for stage, metric, expected in (("track", "track_hours", hours), ("match", "matched_positions", points)):
                config = {"stage": stage, "archive": os.environ[env]}
                if stage == "match":
                    config.update(kwargs)
                path = Path(root) / stage
                replay = reproduce(case, config, output=path)
                self.assertTrue(replay["verified"])
                self.assertEqual(replay[metric], expected)
                if os.name == "posix":
                    self.assertEqual(path.stat().st_mode & 0o077, 0)
                self.assertTrue(verify(path)["verified"])

    @unittest.skipUnless(os.getenv("LPS_KERALA"), "optional Kerala case")
    def test_kerala(self):
        self.check("kerala-2018", "LPS_KERALA", 8, 1143)

    @unittest.skipUnless(os.getenv("LPS_GULAB"), "optional Gulab–Shaheen case")
    def test_gulab(self):
        self.check("trailblazer-gulab-shaheen", "LPS_GULAB", 566, 3484)

    @unittest.skipUnless(os.getenv("LPS_ASNA") and os.getenv("LPS_IBTRACS_NI"), "optional Asna case")
    def test_asna(self):
        self.check("asna-2024", "LPS_ASNA", 1005, 1392, ibtracs=os.environ["LPS_IBTRACS_NI"])
