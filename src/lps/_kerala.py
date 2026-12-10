"""Archived case selection rules. See docs/trailblazer.md for scientific scope."""
from __future__ import annotations

import numpy as np
import pandas as pd

from ._gulab import distance

MODEL = 'incompass_1p5km'
CONTROLS = ['era5', 'jra55', 'merra2', 'erainterim']
LATS = np.arange(6., 35., dtype=np.float32)
LONS = np.arange(51., 100., dtype=np.float32)
LEVELS = [850, 700, 500]
TIMES = pd.date_range('2018-08-13 06:00', '2018-08-18 00:00', freq='6h')
CASE_TIMES = pd.date_range('2018-08-15 06:00', '2018-08-17 00:00', freq='6h')
METHOD = 'v56-wind-only-kerala-2018-single-run-v1'
IMD_URL = 'https://rsmcnewdelhi.imd.gov.in/uploads/report/26/26_2bfb44_d15-17aug.pdf'
# IMD/RSMC New Delhi, Report on Depression 15-17 Aug 2018, Table 1, UTC.
def _native_points(source, archive):
    path = archive / 'runs' / source / 'continuous' / 'linked_candidates.csv.gz'
    df = pd.read_csv(path, parse_dates=['valid_time'])
    if df.empty:
        return df
    return df[df.native_detection & df.position_source.eq('observed') &
              df.valid_time.isin(CASE_TIMES)].copy()


def evaluate_candidates(df, reference, reference_name):
    if df.empty:
        return pd.DataFrame(), pd.DataFrame()
    ref = reference[['valid_time','lon','lat']].rename(columns={'lon':'ref_lon','lat':'ref_lat'})
    overlap = df.merge(ref, on='valid_time', how='inner', validate='many_to_one')
    overlap['separation_km'] = distance(overlap.lon, overlap.lat, overlap.ref_lon, overlap.ref_lat)
    rows = []
    for tid, g in overlap.groupby('track_id'):
        g = g.sort_values('valid_time')
        span = (g.valid_time.max()-g.valid_time.min()).total_seconds()/3600
        anchor = g[g.valid_time <= g.valid_time.min()+pd.Timedelta(hours=24)]
        anchor_span = (anchor.valid_time.max()-anchor.valid_time.min()).total_seconds()/3600
        rows.append({'reference':reference_name, 'track_id':tid, 'native_overlap':len(g),
                     'overlap_span_h':span, 'first':g.valid_time.min(), 'last':g.valid_time.max(),
                     'median_separation_km':g.separation_km.median(),
                     'p90_separation_km':g.separation_km.quantile(.9),
                     'anchor_native_overlap':len(anchor), 'anchor_span_h':anchor_span,
                     'anchor_median_separation_km':anchor.separation_km.median(),
                     'anchor_p90_separation_km':anchor.separation_km.quantile(.9),
                     'passes':len(anchor)>=3 and anchor_span>=12
                              and anchor.separation_km.median()<=300
                              and anchor.separation_km.quantile(.9)<=500})
    audit = pd.DataFrame(rows).sort_values(['passes','native_overlap','anchor_median_separation_km'],
                                           ascending=[False,False,True])
    return overlap, audit


def select_case(archive, out, observation_file):
    def native_points(source):
        return _native_points(source, archive)
    observed = pd.read_csv(observation_file, parse_dates=['valid_time'], usecols=['valid_time','lat','lon'])
    observed['source'] = 'IMD/RSMC New Delhi Table 1'
    observed.to_csv(out/'imd_observed_track.csv', index=False)
    obs6 = observed[observed.valid_time.isin(CASE_TIMES)]
    era_overlap, era_audit = evaluate_candidates(native_points('era5'), obs6, 'imd')
    if era_audit.empty or not era_audit.passes.any():
        raise RuntimeError('No ERA5 wind-only track passes observed-depression association')
    era_id = era_audit.loc[era_audit.passes,'track_id'].iloc[0]
    era = native_points('era5')
    era = era[era.track_id.eq(era_id)].sort_values('valid_time').copy()
    era = era.merge(obs6[['valid_time','lon','lat']], on='valid_time', how='left',
                    suffixes=('','_imd'), validate='one_to_one')
    era['distance_to_imd_km'] = distance(era.lon,era.lat,era.lon_imd,era.lat_imd)
    era.to_csv(out/'era5_reference_6hourly.csv',index=False)
    audits = []
    selected = []
    model_overlap = None
    refs = [era.assign(source='era5')]
    for source in [MODEL,'jra55','merra2','erainterim']:
        overlap, audit = evaluate_candidates(native_points(source), era, 'era5')
        if source == MODEL:
            model_overlap = overlap
        if audit.empty:
            audit = pd.DataFrame([{'reference':'era5','track_id':np.nan,'native_overlap':0,
                       'overlap_span_h':0,'passes':False}])
        audit.insert(0,'source',source)
        audit['selected'] = False
        if audit.passes.any():
            ident = audit.loc[audit.passes,'track_id'].iloc[0]
            audit.loc[audit.track_id.eq(ident),'selected'] = True
            chosen = overlap[overlap.track_id.eq(ident)].sort_values('valid_time').copy()
            chosen['source'] = source
            chosen['reference_track_id'] = era_id
            chosen['distance_to_era5_km'] = chosen.separation_km
            chosen = chosen.merge(obs6[['valid_time','lon','lat']],on='valid_time',how='left',
                                  suffixes=('','_imd'),validate='one_to_one')
            chosen['distance_to_imd_km'] = distance(chosen.lon,chosen.lat,chosen.lon_imd,chosen.lat_imd)
            if source == MODEL:
                selected.append(chosen)
            else:
                refs.append(chosen)
        audits.append(audit)
    audit = pd.concat(audits, ignore_index=True)
    pd.concat(refs,ignore_index=True).to_csv(out/'reanalysis_references_6hourly.csv',index=False)
    if not selected:
        raise RuntimeError('No model track passes ERA5 depression association')
    strict = pd.concat(selected,ignore_index=True)
    # The archived case includes the close but separately linked native
    # fragment. Keep its early pair and late singleton as
    # separate pieces; do not admit the diverged intervening ID-7 positions.
    supplementary_times = pd.DatetimeIndex(['2018-08-15 06:00','2018-08-15 12:00',
                                            '2018-08-17 00:00'])
    supplement = model_overlap[model_overlap.track_id.eq(7) &
                               model_overlap.valid_time.isin(supplementary_times) &
                               model_overlap.separation_km.le(300)].copy()
    if not pd.DatetimeIndex(supplement.valid_time.sort_values()).equals(supplementary_times):
        raise ValueError('Requested supplementary native fragments changed or failed their 300-km gate')
    supplement['source'] = MODEL
    supplement['reference_track_id'] = era_id
    supplement['distance_to_era5_km'] = supplement.separation_km
    supplement = supplement.merge(obs6[['valid_time','lon','lat']],on='valid_time',how='left',
                                  suffixes=('','_imd'),validate='one_to_one')
    supplement['distance_to_imd_km'] = distance(supplement.lon,supplement.lat,
                                                supplement.lon_imd,supplement.lat_imd)
    model = pd.concat([strict,supplement],ignore_index=True).sort_values('valid_time')
    if not pd.DatetimeIndex(model.valid_time).equals(CASE_TIMES):
        raise ValueError('Branch-aware export must have exactly one native position per case time')
    model['segment_id'] = np.select([model.valid_time.lt(strict.valid_time.min()),
                                     model.valid_time.gt(strict.valid_time.max())],
                                    [1,3],default=2).astype(int)
    model['association_role'] = model.segment_id.map({1:'supplementary_early_pair',
                              2:'strict_anchor_match',3:'supplementary_terminal_singleton'})
    model['branch_change_before'] = model.segment_id.ne(model.segment_id.shift())
    model.loc[model.valid_time.eq(CASE_TIMES[0]),'branch_change_before'] = False
    audit['inclusion_role'] = 'not_exported'
    audit['included_case_positions'] = 0
    main_audit = audit.source.eq(MODEL) & audit.track_id.eq(strict.track_id.iloc[0])
    short_audit = audit.source.eq(MODEL) & audit.track_id.eq(7)
    audit.loc[main_audit,'inclusion_role'] = 'strict_anchor_match'
    audit.loc[main_audit,'included_case_positions'] = len(strict)
    audit.loc[short_audit,'selected'] = True
    audit.loc[short_audit,'inclusion_role'] = 'supplementary_early_pair_and_terminal_singleton'
    audit.loc[short_audit,'included_case_positions'] = len(supplement)
    audit.to_csv(out/'association_audit.csv',index=False)
    model['case_id'] = '2018-08-15_to_17_kerala_flood_depression'
    model['simulation'] = 'single_continuous_INCOMPASS_run_2018-08-13_to_18'
    model.to_csv(out/'matched_forecast_tracks_6hourly.csv',index=False)
    return model, era, observed, audit, pd.concat(refs,ignore_index=True)
