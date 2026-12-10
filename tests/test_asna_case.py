import unittest
import numpy as np
import pandas as pd
from lps._asna import BASE,select_member,select


def nodes(hours,lon=75.,lat=24.,uid='track-a',dist=50.):
    hours=np.asarray(hours)
    return pd.DataFrame(dict(lead_hours=hours,valid_time=pd.Timestamp('2024-08-24')+pd.to_timedelta(hours,unit='h'),
        lon=lon,lat=lat,track_uid=uid,reference_distance_km=dist))


class AsnaCaseTests(unittest.TestCase):
    def test_rejects_unrelated_system(self):
        self.assertTrue(select_member(nodes(np.arange(0,25,3),dist=700),BASE).empty)

    def test_does_not_connect_teleport(self):
        a=nodes(np.arange(0,25,3));b=nodes(np.arange(27,52,3),lon=90,uid='track-b')
        result=select_member(pd.concat([a,b],ignore_index=True),BASE)
        self.assertEqual(result.association_component.nunique(),1)
        self.assertEqual(len(result),9)
        self.assertEqual(result.lon.nunique(),1)

    def test_one_centre_per_time(self):
        a=nodes(np.arange(0,49,3));b=nodes(np.arange(0,49,3),lon=75.1,uid='track-b',dist=250)
        result=select_member(pd.concat([a,b],ignore_index=True),BASE)
        self.assertEqual(len(result),17)
        self.assertEqual(set(result.track_uid),{'track-a'})

    def test_keeps_original_coordinates(self):
        a=nodes(np.arange(0,25,3),lon=np.linspace(76,75,9),lat=24.2)
        result=select_member(a,BASE)
        np.testing.assert_array_equal(result.lon,a.lon)
        np.testing.assert_array_equal(result.lat,a.lat)

    def test_long_gap_is_not_reacquired(self):
        a=nodes(np.arange(0,25,3));b=nodes(np.arange(60,85,3))
        result=select_member(pd.concat([a,b],ignore_index=True),BASE)
        self.assertEqual(result.association_component.nunique(),1)
        self.assertEqual(len(result),9)

    def test_short_accidental_pass_is_excluded(self):
        self.assertTrue(select_member(nodes([0,3,6,9]),BASE).empty)

    def test_reference_join_preserves_forecast_leads(self):
        a=nodes(np.arange(0,25,3)).drop(columns='reference_distance_km')
        a=a.assign(member=0,source='mogreps-g-00',native_detection=True)
        ref=a[['valid_time','lead_hours']].assign(reference_lon=75.,reference_lat=24.)
        paired,result=select(a,ref,BASE)
        self.assertEqual(len(result),9)
        np.testing.assert_array_equal(result.lead_hours,a.lead_hours)
        self.assertFalse(result.duplicated(['member','valid_time']).any())


if __name__=='__main__': unittest.main()
