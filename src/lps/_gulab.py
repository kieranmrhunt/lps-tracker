"""Archived case selection rules. See docs/trailblazer.md for scientific scope."""
from __future__ import annotations

import numpy as np
import pandas as pd

SUITES = ['u-eb549', 'u-eb551', 'u-eb553', 'u-eb979']
REFERENCE_UID = 'era5:continuous:57'
START = pd.Timestamp('2021-09-23 18:00')
END = pd.Timestamp('2021-10-04 06:00')
CLOCK = pd.date_range(START, END, freq='6h')
FIELDS = ['source', 'cycle', 'track_uid', 'track_id', 'valid_time', 'lead_hours',
          'native_detection', 'position_source', 'lon', 'lat', 'max_vort_smoothed',
          'mean_vort_850', 'mean_vort_700', 'mean_vort_500']
CONFIG = dict(reference_uid=REFERENCE_UID, start=str(START), end=str(END),
              anchor_hours=24, minimum_anchor_points=3, minimum_anchor_span_hours=12,
              anchor_median_limit_km=300, anchor_p90_limit_km=500,
              initial_anchor_deadline_hours=24, continuation_max_gap_hours=24,
              stop_same_identity_after_native_gap_hours=24,
              continuation_max_speed_ms=20, native_detection_only=True,
              later_error_censoring=False)


def distance(lon1, lat1, lon2, lat2):
    a, b, c, d = [np.deg2rad(np.asarray(v, dtype=float)) for v in (lon1, lat1, lon2, lat2)]
    h = np.sin((d-b)/2)**2 + np.cos(b)*np.cos(d)*np.sin((c-a)/2)**2
    return 2*6371.0088*np.arcsin(np.sqrt(np.clip(h, 0, 1)))


def match_metrics(group, median_limit=300, p90_limit=500):
    g = group.sort_values('valid_time')
    a = g[g.valid_time <= g.valid_time.min() + pd.Timedelta(hours=24)]
    span = (a.valid_time.max()-a.valid_time.min()).total_seconds()/3600
    med, p90 = a.distance_to_era5_km.median(), a.distance_to_era5_km.quantile(.9)
    return dict(first=str(g.valid_time.min()), last=str(g.valid_time.max()),
                native_positions=len(g), anchor_points=len(a), anchor_span_hours=span,
                anchor_median_km=float(med), anchor_p90_km=float(p90),
                passes_anchor=bool(len(a) >= 3 and span >= 12 and med <= median_limit and p90 <= p90_limit))


def supported_prefix(group):
    """Do not carry a permissive identity through more than 24 h without detection."""
    g = group.sort_values('valid_time')
    gap = g.valid_time.diff().gt(pd.Timedelta(hours=24)).to_numpy()
    if gap.any():
        return g.iloc[:int(np.flatnonzero(gap)[0])].copy()
    return g.copy()


def choose_segments(candidates, overlap_start):
    """Seed near case/window start, then allow separate non-overlapping successors.

    Never rank by later forecast accuracy. Never join a line across candidate IDs.
    """
    m = candidates.copy()
    m['first'] = m['first'].map(pd.Timestamp)
    m['last'] = m['last'].map(pd.Timestamp)
    seed = m[m.passes_anchor & (m['first'] <= overlap_start+pd.Timedelta(hours=24))]
    if seed.empty:
        return []
    seed = seed.sort_values(['first', 'anchor_median_km', 'track_uid']).iloc[0]
    chosen = [seed.track_uid]
    while True:
        last = m.set_index('track_uid').loc[chosen[-1]]
        nexts = m[m.passes_anchor & (pd.to_datetime(m['first']) > pd.Timestamp(last['last']))].copy()
        if nexts.empty:
            break
        nexts['gap_hours'] = (pd.to_datetime(nexts['first'])-pd.Timestamp(last['last'])).dt.total_seconds()/3600
        nexts['speed_ms'] = distance(last.end_lon, last.end_lat, nexts.start_lon, nexts.start_lat)/nexts.gap_hours/3.6
        nexts = nexts[(nexts.gap_hours <= 24) & (nexts.speed_ms <= 20)]
        if nexts.empty:
            break
        chosen.append(nexts.sort_values(['first', 'anchor_median_km', 'track_uid']).iloc[0].track_uid)
    return chosen


def load_and_select(archive):
    d = pd.read_csv(archive/'all_tracks_6hourly.csv', usecols=FIELDS, parse_dates=['valid_time'])
    if not (not d.duplicated(['track_uid', 'valid_time']).any()):
        raise ValueError("Case validation failed: not d.duplicated(['track_uid', 'valid_time']).any()")
    d = d[d.native_detection & d.valid_time.between(START, END)].copy()
    ref = d[d.track_uid.eq(REFERENCE_UID)].sort_values('valid_time').copy()
    if not (pd.DatetimeIndex(ref.valid_time).equals(CLOCK)):
        raise ValueError('Incomplete ERA5 case reference')
    best = pd.read_csv(archive/'gulab_shaheen_ibtracs.csv', parse_dates=['time'])
    if not (best.time.min() == START and best.time.max() == END):
        raise ValueError('Case validation failed: best.time.min() == START and best.time.max() == END')
    check = ref.merge(best[['time','lon','lat']],left_on='valid_time',right_on='time',
                      suffixes=('','_best'),validate='one_to_one')
    distances = distance(check.lon,check.lat,check.lon_best,check.lat_best)
    if not (len(check) == 43 and np.median(distances) < 100 and (np.quantile(distances, 0.9) < 150)):
        raise ValueError('Case validation failed: len(check) == 43 and np.median(distances) < 100 and (np.quantile(distances, 0.9) < 150)')
    ref = ref.rename(columns={'lon': 'era5_lon', 'lat': 'era5_lat',
                              'max_vort_smoothed': 'era5_max_vort_smoothed'})
    model = d[d.source.isin(SUITES)].merge(
        ref[['valid_time', 'era5_lon', 'era5_lat', 'era5_max_vort_smoothed']],
        on='valid_time', validate='many_to_one')
    model['distance_to_era5_km'] = distance(model.lon, model.lat, model.era5_lon, model.era5_lat)
    audit, supported = [], []
    for uid, g in model.groupby('track_uid'):
        original_count=len(g)
        g = supported_prefix(g)
        supported.append(g)
        audit.append(dict(source=g.source.iloc[0], cycle=g.cycle.iloc[0], track_uid=uid,
                          start_lon=g.lon.iloc[0], start_lat=g.lat.iloc[0],
                          end_lon=g.lon.iloc[-1], end_lat=g.lat.iloc[-1],
                          positions_after_long_gap_excluded=original_count-len(g), **match_metrics(g)))
    model=pd.concat(supported,ignore_index=True)
    audit = pd.DataFrame(audit)
    audit['selected'] = False
    audit['selection_role'] = 'not_selected'
    runs = pd.read_csv(archive/'run_summary.csv')
    runs = runs[runs.source.isin(SUITES)].copy()
    availability, sensitivity = [], []
    for _, run in runs.iterrows():
        init = pd.to_datetime(run.cycle, format='%Y%m%dT%H%MZ')
        overlap = max(init, START) <= min(init+pd.Timedelta(days=15), END)
        subset = audit[audit.source.eq(run.source) & audit.cycle.eq(run.cycle)]
        selected = choose_segments(subset, max(init, START)) if len(subset) else []
        for i, uid in enumerate(selected):
            audit.loc[audit.track_uid.eq(uid), ['selected', 'selection_role']] = [True, 'initial' if i == 0 else 'continuation']
        availability.append(dict(source=run.source, cycle=run.cycle, temporal_overlap=overlap,
                                 matched=bool(selected), selected_segments=len(selected),
                                 status='matched' if selected else ('no_match' if overlap else 'no_temporal_overlap')))
        for med, p90 in [(200, 400), (300, 500), (400, 600)]:
            test = subset.copy()
            test['passes_anchor'] = ((test.anchor_points >= 3) & (test.anchor_span_hours >= 12)
                                     & (test.anchor_median_km <= med) & (test.anchor_p90_km <= p90))
            sel = choose_segments(test, max(init, START)) if len(test) else []
            sensitivity.append(dict(source=run.source, cycle=run.cycle, median_gate_km=med,
                                    p90_gate_km=p90, matched=bool(sel), track_uids=';'.join(sel)))
    selected = audit[audit.selected].copy()
    tracks = model[model.track_uid.isin(selected.track_uid)].copy()
    tracks = tracks.merge(selected[['track_uid', 'selection_role']], on='track_uid', validate='many_to_one')
    tracks['case_id'] = tracks.source + ':' + tracks.cycle + ':gulab-shaheen'
    tracks['reference_track_uid'] = REFERENCE_UID
    tracks = tracks.sort_values(['source', 'cycle', 'valid_time'])
    if not (not tracks.duplicated(['source', 'cycle', 'valid_time']).any()):
        raise ValueError("Case validation failed: not tracks.duplicated(['source', 'cycle', 'valid_time']).any()")
    if not (tracks.native_detection.all() and tracks.position_source.eq('observed').all()):
        raise ValueError("Case validation failed: tracks.native_detection.all() and tracks.position_source.eq('observed').all()")
    # Segment IDs additionally break at missing six-hourly detections; no gap interpolation.
    gap = tracks.groupby(['source', 'cycle']).valid_time.diff().ne(pd.Timedelta(hours=6))
    changed = tracks.track_uid.ne(tracks.groupby(['source', 'cycle']).track_uid.shift())
    tracks['plot_segment'] = (gap | changed).cumsum()
    references = d[d.source.isin(['era5', 'jra55', 'merra2']) & d.cycle.eq('continuous') &
                   d.track_uid.isin([REFERENCE_UID, 'jra55:continuous:68', 'merra2:continuous:82'])].copy()
    return tracks, ref, references, audit, pd.DataFrame(availability), pd.DataFrame(sensitivity)
