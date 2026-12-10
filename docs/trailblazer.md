# Reproduce the wind-only case studies

Use a case recipe to select the same storm as the original experiment.
Each recipe specifies the sources, times, pressure levels, grid and rules for matching tracks.
For a different domain or input sequence, use the [general tracking procedure](inputs.md).
The wind fields alone cannot identify the reference storm.

| Recipe | Default job for `track` | Jobs in the experiment | Positions after matching |
| --- | --- | ---: | ---: |
| `kerala-2018` | INCOMPASS continuous model run | 5 | 8 |
| `asna-2024` | MOGREPS-G member 00, 00 UTC on 24 August 2024 | 46 | 1,005 |
| `trailblazer-gulab-shaheen` | Suite u-eb549, 00 UTC on 23 September 2021 | 73 | 566 |

## Run one job

To reproduce the Kerala model run, save this configuration as `kerala.yml`.
Set `winds` to the file that contains the archived model winds on the 1° grid.

```yaml
stage: track
winds: /path/to/model_winds_1degree.nc
```

Run these commands with a new output directory.

```bash
lps reproduce kerala-2018 --inputs kerala.yml --output runs/kerala-model
lps verify runs/kerala-model
```

Expect 866 candidate centres and 1,143 hourly track positions.
The `match` and `full` stages select the eight positions for the case study.
See the [input guide](trail-inputs.md) for source IDs, cycles, dates, grids and file formats.
It covers reanalysis data, PP files and UM FieldsFiles.

## Select a stage

A native time is a time in the original wind data.
A native detection is a centre that the detector found at a native time.
An interpolated position cannot count as a native detection.

| Stage | Required inputs | Procedure |
| --- | --- | --- |
| `track` (default) | `winds` or the case `archive`. Optionally set `source` and `cycle`. | Prepare one job. Calculate spherical relative vorticity and interpolate the fields to hourly intervals. Detect and link centres. Check candidates and hourly tracks. |
| `match` | Case `archive` and reference files for the case | Select the event positions again from the saved tables. |
| `collect` | Case `archive` with each job's hourly tracks and the reference files | Check each hourly table. Rebuild the table of positions at native times. Select the event positions for Gulab–Shaheen or Asna. For Kerala, use `match`. |
| `full` | All wind inputs and reference files. Use `jobs` to change individual input paths. | Run and check each job in sequence. Combine the results and select the event positions. |

The tracker checks each result against the [reference inventory](../src/lps/resources/trailblazer.json).
The inventory comes from the historical files, independently of this tracker.
The check rejects missing or duplicate keys.
It sorts the rows by ID and UTC time and compares coordinates to eight decimal places.
If a check fails, the tracker stops before it writes `run.json`.

These checks exclude diagnostic columns, small differences in distances, plots and compression metadata.
Use [`lps compare`](outputs.md) to check other columns.

## Kerala

Set `archive` to the case directory. Supply the files for the stage you selected.

| File in `archive` | Use |
| --- | --- |
| `cache/model_winds_1degree.nc` | Default model winds for `track` and `full` |
| `imd_observed_track.csv` | Observed positions for `match` and `full`. Set `observations` to use another path. |
| `runs/<source>/continuous/linked_candidates.csv.gz` | Linked candidates from each of the five jobs for `match` |

The observation table needs the columns `valid_time`, `lat` and `lon`.
Use Table 1 of the IMD/RSMC New Delhi report on the depression of 15 to 17 August 2018.
The [full example](../examples/kerala-2018.yml) uses the model cache and four reanalysis controls.

The recipe first matches an ERA5 track to the IMD observations.
It then matches the model centres to ERA5 at native times.
Five positions meet the strict match criteria.
The archived experiment adds three positions from track 7.
Each must be within 300 km of the ERA5 centre.

| Segment | Positions | Time in August 2018 |
| --- | ---: | --- |
| Early pair from track 7 | 2 | 06 and 12 UTC on 15 August |
| Strict match | 5 | 18 UTC on 15 August to 18 UTC on 16 August |
| Last position from track 7 | 1 | 00 UTC on 17 August |

Keep the three segments separate when you plot the result.
The file `matched_forecast_tracks_6hourly.csv` records each segment's role and each change of branch.

## Asna

```yaml
stage: match
archive: /path/to/2024-asna
ibtracs: /path/to/ibtracs.NI.list.v04r01.csv
```

Use the original IBTrACS North Indian Ocean v04r01 file.
Keep the row that gives the units.
The reference uses the New Delhi positions for storm ID `2024238N25077`.
ERA5 wind-only track 8 supplies the positions before the first New Delhi observation.

The `match` stage first looks for `unfiltered/all_tracks_3hourly.csv` in the archive.
If that file is absent, it reads `all_tracks_3hourly.csv` at the archive root.
The [collect example](../examples/asna-2024.yml) uses `runs/<source>/20240824T0000Z/tracks.csv`.
The `full` stage reads `inputs/<source>.nc` by default.

ERA5 and members 00–17 cover 198 h.
Members 18–44 end after 9 h. They cannot meet the 24 h requirement for a supported track.

The recipe selects only native detections within 500 km of the reference.
It accounts for motion, gaps and changes of track ID.
The selected path must have at least five positions over at least 12 h.
The median separation must be 300 km or less.
Find the selected positions in `asna_tracks_3hourly.csv`.

## Gulab–Shaheen

```yaml
stage: collect
archive: /path/to/2021-gulab-shaheen
```

For `match`, supply `all_tracks_6hourly.csv`, `gulab_shaheen_ibtracs.csv` and `run_summary.csv` in the archive.
For `collect` or `full`, put `gulab_shaheen_ibtracs.csv` in the archive or set `best_track` to its path.

The reference is ERA5 continuous track 57.
The recipe checks the first 24 h of each candidate segment against that track.
At least three native detections must span 12 h or more.
The median separation must be at most 300 km.
The 90th percentile must be at most 500 km.
Separate rules limit gaps and determine whether another segment can follow.
The recipe writes the selected positions to `matched_forecast_tracks_6hourly.csv`.

The archive contains four model suites with ten cycles each.
Each of the three reanalysis controls has ten forecast periods and one continuous period.
For `full`, the default model cache path is `inputs/<suite>/<cycle>.nc`.
Supply the 33 reanalysis jobs in `jobs` or store their caches at `inputs/<source>/<cycle>.nc`.
Use the exact keys in the [job inventory](../src/lps/resources/trailblazer.json).

```yaml
stage: full
archive: /path/to/2021-gulab-shaheen
jobs:
  era5/continuous: [era5/202109.nc, era5/202110.nc]
  era5/20210902T0000Z: era5/202109.nc
  # Add the other controls. Include only months that overlap each period.
```

## Test results and limits

The three default jobs used cached winds.
The candidate centres and supported track positions matched the archives.
The Kerala test ran all five jobs and selected the eight model positions.
The Asna and Gulab–Shaheen tests rebuilt both collections from all 119 saved hourly tables.
Separate tests repeated `match` from the original tables for all three cases.

The tests did not regenerate all 119 jobs from winds or repeat all three experiments from raw model files.
The `full` stage runs one job at a time.
Allow time to read each complete PP file for its checksum.

To run the archive tests, set `LPS_KERALA`, `LPS_GULAB` and `LPS_ASNA` to the case directories.
Set `LPS_IBTRACS_NI` to the IBTrACS file.

```bash
python -m unittest discover -s tests -p test_archived_cases.py -v
```
