import unittest

import pandas as pd
import numpy as np

from lps import compare


class TestComparison(unittest.TestCase):
    def setUp(self):
        self.data = pd.DataFrame({"tid": [1, 1], "t": ["a", "b"], "lon": [1.0, 1.1],
                                  "pressure": [np.nan, 999.0], "flag": [False, True], "class": [1, 2]})

    def check(self, other, **kwargs):
        return compare(self.data, other, keys=["tid", "t"], **kwargs)

    def test_order_and_tolerance(self):
        self.assertTrue(self.check(self.data.iloc[::-1])["equal"])
        other = self.data.copy()
        other.loc[0, "lon"] += 1e-12
        report = self.check(other)
        self.assertFalse(report["equal"])
        self.assertEqual(report["differences"]["lon"]["first_key"], [1, "a"])
        self.assertGreater(report["max_absolute_error"]["lon"], 0)
        self.assertTrue(self.check(other, atol=1e-10)["equal"])
        other.loc[0, "class"] = 2
        other.loc[0, "flag"] = True
        other.loc[0, "pressure"] = 0
        self.assertEqual(set(self.check(other, atol=1000)["differences"]), {"flag", "class", "pressure"})

    def test_keys_and_missing_values(self):
        other = self.data.copy()
        other.loc[1, "t"] = "c"
        report = self.check(other.drop(columns="class"))
        self.assertEqual(report["missing_rows"], 1)
        self.assertEqual(report["unexpected_rows"], 1)
        self.assertEqual(report["missing_columns"], ["class"])
        with self.assertRaisesRegex(ValueError, "unique"):
            self.check(pd.concat([other, other]))
        with self.assertRaisesRegex(ValueError, "atol"):
            self.check(other, atol=-1)
