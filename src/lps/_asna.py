"""Archived case selection rules. See docs/trailblazer.md for scientific scope."""
from __future__ import annotations

import numpy as np
import pandas as pd

import hashlib

from ._gulab import distance

INIT = pd.Timestamp('2024-08-24')
CYCLE = '20240824T0000Z'
END = INIT + pd.Timedelta(hours=198)
SID = '2024238N25077'
BASE = dict(radius_km=500.,median_km=300.,max_gap_hours=6.,max_speed_ms=20.,
            minimum_points=5,minimum_span_hours=12.,switch_penalty=.35,
            distance_cost=.4,motion_cost=.2,gap_penalty=.35,maximum_components=1)

def original(out):
    path = out/'unfiltered'/'all_tracks_3hourly.csv'
    if not path.exists():
        path = out/'all_tracks_3hourly.csv'
    return path


def load_reference(out, p):
    raw = pd.read_csv(p,skiprows=[1],usecols=['SID','ISO_TIME','NEWDELHI_LAT','NEWDELHI_LON',
                    'NEWDELHI_GRADE','LAT','LON'],low_memory=False)
    r = raw[raw.SID.eq(SID)].copy()
    r['valid_time'] = pd.to_datetime(r.ISO_TIME)
    r['reference_lon'] = pd.to_numeric(r.NEWDELHI_LON,errors='coerce')
    r['reference_lat'] = pd.to_numeric(r.NEWDELHI_LAT,errors='coerce')
    r['reference_source'] = 'IMD_New_Delhi_via_IBTrACS_v04r01'
    r['reference_class'] = r.NEWDELHI_GRADE.str.strip()
    r = r[r.valid_time.between(INIT,END)]
    if r[['reference_lon','reference_lat']].isna().any().any():
        raise ValueError('Missing IMD coordinates; do not silently switch reference agencies')
    data = pd.read_csv(original(out),parse_dates=['valid_time'])
    era = data[data.track_uid.eq('era5:20240824T0000Z:8') & data.native_detection].copy()
    prefix = era[era.valid_time<r.valid_time.min()].rename(columns={'lon':'reference_lon','lat':'reference_lat'})
    prefix['reference_source'] = 'ERA5_independent_wind_tracker_precursor'
    prefix['reference_class'] = ''
    cols = ['valid_time','reference_lon','reference_lat','reference_source','reference_class']
    ref = pd.concat([prefix[cols],r[cols]],ignore_index=True).sort_values('valid_time')
    clock = pd.date_range(INIT,END,freq='3h')
    if not (pd.DatetimeIndex(ref.valid_time).equals(clock)):
        raise ValueError('Case validation failed: pd.DatetimeIndex(ref.valid_time).equals(clock)')
    ref['lead_hours'] = (ref.valid_time-INIT).dt.total_seconds()/3600
    paired = era.merge(r[['valid_time','reference_lon','reference_lat']],on='valid_time',validate='one_to_one')
    separation = distance(paired.lon,paired.lat,paired.reference_lon,paired.reference_lat)
    if not (np.quantile(separation, 0.9) < 150):
        raise ValueError('ERA5 precursor identity no longer agrees with IMD')
    return data,ref,era,dict(path=str(p),sha256=hashlib.sha256(p.read_bytes()).hexdigest(),sid=SID,
        source_url='https://www.ncei.noaa.gov/data/international-best-track-archive-for-climate-stewardship-ibtracs/v04r01/access/csv/ibtracs.NI.list.v04r01.csv',
        columns=['NEWDELHI_LAT','NEWDELHI_LON'],imd_start=str(r.valid_time.min()),
        era5_precursor_points=len(prefix),era5_imd_p90_km=float(np.quantile(separation,.9)))


def best_path(nodes,config):
    """Maximum-support path with distance, motion, missing-time and ID costs.

    Explicit physical edge gates prevent nearest-point switching between
    incompatible vortices. Score values are only optimisation weights, never
    probabilities or confidence estimates.
    """
    n = len(nodes)
    t = nodes.lead_hours.to_numpy(float)
    lon,lat = nodes.lon.to_numpy(float),nodes.lat.to_numpy(float)
    ids = nodes.track_uid.to_numpy()
    reward = 1-config['distance_cost']*(nodes.reference_distance_km.to_numpy()/config['radius_km'])**2
    scores = reward.copy()
    parents = np.full(n,-1,dtype=int)
    for i in range(n):
        previous = np.flatnonzero((t[:i]<t[i]) & (t[i]-t[:i]<=config['max_gap_hours']))
        if not len(previous):
            continue
        elapsed = t[i]-t[previous]
        speed = distance(lon[previous],lat[previous],lon[i],lat[i])/elapsed/3.6
        valid = speed<=config['max_speed_ms']
        previous,elapsed,speed = previous[valid],elapsed[valid],speed[valid]
        if not len(previous):
            continue
        cost = (config['motion_cost']*(speed/config['max_speed_ms'])**2
                +config['switch_penalty']*(ids[previous]!=ids[i])
                +config['gap_penalty']*(elapsed/3-1))
        candidate = scores[previous]+reward[i]-cost
        k = int(np.argmax(candidate))
        if candidate[k]>scores[i]:
            scores[i],parents[i] = candidate[k],previous[k]
    i = int(np.argmax(scores))
    indices = []
    while i>=0:
        indices.append(i)
        i = parents[i]
    return nodes.iloc[indices[::-1]].copy()


def select_member(group,config):
    nodes = group[group.reference_distance_km<=config['radius_km']].sort_values(
        ['lead_hours','track_uid'],kind='stable').copy()
    selected = []
    def visit(frame):
        if len(frame)<config['minimum_points'] or len(selected)>=config['maximum_components']:
            return
        path = best_path(frame,config)
        first,last = path.lead_hours.min(),path.lead_hours.max()
        qualifies = (len(path)>=config['minimum_points']
                     and last-first>=config['minimum_span_hours']
                     and path.reference_distance_km.median()<=config['median_km'])
        if qualifies:
            path['association_component'] = len(selected)
            selected.append(path)
            visit(frame[frame.lead_hours<first])
            visit(frame[frame.lead_hours>last])
        else:
            # Exclude this unsupported candidate path, not other contemporaneous options.
            visit(frame.drop(index=path.index))
    visit(nodes)
    if not selected:
        return group.iloc[:0].assign(association_component=pd.Series(dtype=int))
    result = pd.concat(selected).sort_values('valid_time')
    if not (not result.valid_time.duplicated().any()):
        raise ValueError('Case validation failed: not result.valid_time.duplicated().any()')
    return result


def select(data,ref,config):
    native = data[~data.source.eq('era5') & data.native_detection].copy()
    paired = native.merge(ref.drop(columns=['lead_hours'],errors='ignore'),on='valid_time',validate='many_to_one')
    paired['reference_distance_km'] = distance(paired.lon,paired.lat,paired.reference_lon,paired.reference_lat)
    frames = [select_member(g,config) for _,g in paired.groupby('member')]
    selected = pd.concat(frames,ignore_index=True).sort_values(['member','valid_time'])
    previous = selected.groupby('member')[['track_uid','valid_time','association_component']].shift()
    breaks = ((selected.valid_time-previous.valid_time).ne(pd.Timedelta(hours=3))
              |selected.track_uid.ne(previous.track_uid)
              |selected.association_component.ne(previous.association_component))
    selected['plot_segment'] = breaks.cumsum()
    selected['asna_match'] = True
    selected['association_method'] = 'IMD-reference-constrained-native-centres-v2'
    selected['case_id'] = selected.source+':20240824T0000Z:asna'
    if not (not selected.duplicated(['member', 'valid_time']).any()):
        raise ValueError("Case validation failed: not selected.duplicated(['member', 'valid_time']).any()")
    return paired,selected
