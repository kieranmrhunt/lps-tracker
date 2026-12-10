"""Association contract tests; no external data or atlas changes."""
import unittest

import numpy as np
import pandas as pd

from lps._gulab import choose_segments, distance, match_metrics, supported_prefix


def candidate(uid, first, last, lon=80., **changes):
    record = dict(track_uid=uid, first=first, last=last, passes_anchor=True,
                  anchor_median_km=100., start_lon=lon, end_lon=lon,
                  start_lat=20., end_lat=20.)
    record.update(changes)
    return record


class AssociationTests(unittest.TestCase):
    def test_long_native_gap_truncates_identity(self):
        g=pd.DataFrame({'valid_time':pd.to_datetime(['2021-09-24 00:00','2021-09-24 06:00',
                                                     '2021-09-24 18:00','2021-09-26 00:00'])})
        self.assertEqual(len(supported_prefix(g)),3)

    def test_distance(self):
        self.assertEqual(float(distance(80, 20, 80, 20)), 0)
        self.assertAlmostEqual(float(distance(0, 0, 90, 0)), np.pi*6371.0088/2)

    def test_late_divergence_does_not_reject(self):
        g = pd.DataFrame(dict(valid_time=pd.date_range('2021-09-24', periods=9, freq='6h'),
                              distance_to_era5_km=[100]*5+[2000]*4))
        self.assertTrue(match_metrics(g)['passes_anchor'])
        self.assertEqual(match_metrics(g)['anchor_points'], 5)

    def test_two_points_cannot_seed(self):
        g = pd.DataFrame(dict(valid_time=pd.date_range('2021-09-24', periods=2, freq='6h'),
                              distance_to_era5_km=[0, 0]))
        self.assertFalse(match_metrics(g)['passes_anchor'])

    def test_late_close_candidate_cannot_seed(self):
        m = pd.DataFrame([candidate('late','2021-09-27','2021-09-28')])
        self.assertEqual(choose_segments(m,pd.Timestamp('2021-09-24')), [])

    def test_overlap_not_selected_but_successor_retained(self):
        m = pd.DataFrame([candidate('first','2021-09-24','2021-09-25'),
                          candidate('competing','2021-09-24 06:00','2021-09-27',anchor_median_km=1),
                          candidate('successor','2021-09-25 06:00','2021-09-26')])
        self.assertEqual(choose_segments(m,pd.Timestamp('2021-09-24')), ['first','successor'])

    def test_long_gap_not_joined(self):
        m = pd.DataFrame([candidate('first','2021-09-24','2021-09-25'),
                          candidate('late','2021-09-27','2021-09-28')])
        self.assertEqual(choose_segments(m,pd.Timestamp('2021-09-24')), ['first'])

    def test_unphysical_transition_not_joined(self):
        m = pd.DataFrame([candidate('first','2021-09-24','2021-09-25'),
                          candidate('far','2021-09-25 06:00','2021-09-26',lon=100)])
        self.assertEqual(choose_segments(m,pd.Timestamp('2021-09-24')), ['first'])


if __name__ == '__main__':
    unittest.main()
