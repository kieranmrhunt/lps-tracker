# Reproduce the ERA5 v5.6 catalogue

The catalogue contains 351,810 hourly positions for 2,115 events.
It has 58 columns and covers 1,032 months from January 1940 to December 2025.

Use `era5-v5.6` with an archived checkpoint or the original ERA5 data.
The recipe requires the historical grid, times, selection rules and calibration.
It checks the input and output files against the archived checksums.
The package does not include the data archive.

For other weather data, start with [`lps inspect` and `lps track`](inputs.md).

## Rebuild the release from a checkpoint

The default stage, `release`, uses the saved catalogue and quality assurance (QA) records.
It checks 25 final QA results and 13 source coverage results.
It does not repeat storm detection or linking.

1. Install the ERA5 dependencies from the project directory.

   ```bash
   python -m pip install '.[era5]'
   ```

2. Copy the [example configuration](../examples/era5-v5.6.yml) to `paths.yml`.
3. Set `archive` to the directory that contains `production/`, `tracks/` and `inputs/`.

If you have only the three release inputs, use this configuration instead.
The files can have other names.
Relative paths start at the directory that contains `paths.yml`.

```yaml
stage: release
checkpoint: ../archive/release-candidate.parquet
qa: ../archive/final_release_qa.json
coverage: ../archive/source_month_coverage.json
```

Keep both JSON files unchanged, including the original paths.
The recipe checks the bytes of all three files.
It updates the checkpoint path in a private copy of the QA record.

Run these commands with a new output directory.

```bash
lps reproduce era5-v5.6 --inputs paths.yml --output runs/release
lps verify runs/release
```

A successful run writes `run.json` and two files in `public-release/`.
Both files must match the original release byte for byte.

| File extension | Expected SHA-256 |
| --- | --- |
| `.parquet` | `bcb447e313aa5cce36052e21755daaeb77b0c0f38c3bad631701387fb9585b04` |
| `.csv.gz` | `176332ebfe707c59fea7f2c774bffbca3736ef2a9dba924fa4fd11a7a91dff4c` |

## Select a stage

Use one stage per configuration and a new output directory for each run.
The `inputs` section of the [input manifest](../src/lps/resources/era5/references.json) lists the default paths under `archive`.
To change a path, set the corresponding key in the YAML file.

| Stage | Inputs | Procedure |
| --- | --- | --- |
| `release` (default) | `checkpoint`, `qa`, `coverage` | Check the saved QA results, source coverage and checkpoint. Rebuild and check both release files. |
| `validate` | All `release` inputs, `baseline`, `baseline_internal`, `parent_selection`, `physical_selection`, `imd_counts`, `ibtracs_ni`, `ibtracs_wp` | Repeat the checks on structure, event retention, IMD frequency and IBTrACS recall. Require exact agreement with the archived checks and statistics. Rebuild the release. |
| `classify` | `pre_intensity`, `contours`, `qa`, `coverage` | Apply the land-pressure intensity rule with all 1,032 closed-isobar files. Check the reconstructed 395-column checkpoint and both release files. |
| `sample` | Weather files and `static` | Detect and link centres for the first 48 h of January 1940. |
| `detect` | Weather files, `static` and `month` in `YYYYMM` format | Detect all candidates for one month. Check the CSV against the archived checksum. |
| `link` | `candidates` and `year` | Link one year with one extra month at each end where available. Check all accepted positions, link decisions and the summary. |
| `from_candidates` | `candidates` and all [reconstruction inputs](#reconstruct-the-catalogue) | Check each monthly CSV. Link all years, reconcile track IDs across years and build the release. |
| `full` | All [reconstruction inputs](#reconstruct-the-catalogue) | Detect candidates for all 1,032 months. Then run the same steps as `from_candidates`. |

### Monthly files

| Key | Default directory under `archive` | File for each month |
| --- | --- | --- |
| `candidates` | `parts_lps_v5.3.1_era5_1940_2025/` | `candidates-YYYYMM.csv` |
| `contours` | `production/v5.6/closed_isobars/` | `closed-isobars-YYYYMM.parquet` |

The linker removes the directory from `source_file` and keeps the filename.
It does this when it compares tracks and when it writes separate annual results.

Do not concatenate the annual CSV files.
They include the months that overlap adjacent years.
Concatenation would duplicate track identities.

## Run the first 48 hours

Use the following configuration for `paths.yml`.
Run the same commands as for `release`, with a new output directory.

```yaml
stage: sample
weather: /path/to/era5-incompass
static: /path/to/era5_invariants_0p25_SA.nc
```

Each subdirectory under `weather` contains files named `YYYYMM.nc`.
You can set the four directory paths separately with the keys in this table.

| Key | Subdirectory | Data |
| --- | --- | --- |
| `vorticity` | `hourly_vorts_SA` | Hourly relative vorticity at 850, 700 and 500 hPa |
| `surface` | `hourly_sfc_SA` | Hourly mean sea-level pressure and 10 m wind components |
| `precipitation` | `hourly_precip_SA` | Hourly precipitation. Include the preceding month for the accumulation period, except for January 1940. |
| `auxiliary` | `3hourly_pl_SA` | Pressure-level winds, temperature and humidity every 3 h. Include the next month for the boundary calculation. |

Supply all four January 1940 files and the February 1940 auxiliary file.
The recipe checks the complete files and time axes.
It limits the hourly calculations to 1 and 2 January.
The first seven hours of precipitation remain missing.

The sample produces 560 candidate rows with 149 columns.
These rows must match the start of the original January CSV byte for byte.
The linker produces 11 groups and 324 hourly positions.
The reference for this test comes from the original linker and the same rows of the archived CSV.
An annual run can make different link decisions at the ends of this period.

## Reconstruct the catalogue

The `full` and `from_candidates` stages run one task at a time.
Neither stage has a restart facility.
The tests covered the release checkpoints and the 48 h sample.
They did not run the complete reconstruction from weather files to the public release.

### Check memory and storage

The original plan allowed 48 GB of memory for each monthly detection task.
The weather archive occupies several terabytes.
Allow additional space for these files.

- The 16 GB candidate collection.
- Results for 86 annual periods, including the overlap months.
- Audit tables for links and for tracks that cross annual boundaries.
- Two passes of monthly physical diagnostics and the intermediate catalogues.

The command starts local processes. It does not submit jobs to a scheduler.
It creates a private temporary directory beside the output directory for working files and symbolic links to inputs.
The command removes that directory on exit.
If NFS delays removal, the command checks that only temporary placeholders or empty directories remain.
It reports the path so you can check it later.
A failed run has no completed `run.json`.

### Supply the inputs

Use the [weather directories](#run-the-first-48-hours) for all months.
Include the January 2026 auxiliary file.
Supply the fixed surface file with `static` or use its default path under `archive`.

Set `archive` to use the five reference files in their original locations.
For other locations, set each path separately.

| Reference data | Keys |
| --- | --- |
| Two v5.5.1 comparison catalogues | `baseline`, `baseline_internal` |
| India Meteorological Department (IMD) counts | `imd_counts` |
| Two IBTrACS files | `ibtracs_ni`, `ibtracs_wp` |

```yaml
stage: full
archive: /path/to/era5-production-archive
weather: /path/to/era5-incompass
```

For `from_candidates`, also supply the monthly candidate files.
Both stages generate the source coverage audit and the parent and physical selection tables.

### Processing after linking

The recipe selects parent tracks for all seasons and splits them according to their topology.
It adds candidate data and projects the track geometry.
It runs two passes of physical diagnostics and gap checks, with reconciliation between track families.
It then applies the calibrated event criteria, determines intensity and calculates closed isobars.
An independent QA step checks the release.
Both public file checksums must match the archived values.

## Source code and software versions

The detector and linker require different versions of their helper code.
The [source list](../src/lps/resources/era5/sources.json) records the original and packaged checksums.
The package uses local default paths in both helpers and two surface processing scripts.
It also includes a new script for the 48 h sample.

The [original link protocol](../src/lps/resources/era5/link_protocol.json) records the scientific settings and evidence from development.
For a complete reconstruction, the program creates a local protocol.
It records the verified candidate collection, parameters, linker, reconciliation code, fixed surface and original protocol checksum.
The run does not need the calibration files.

The [environment record](../src/lps/resources/era5/environment.json) lists the original detector software and the tested release writer versions.
The tests used CPython 3.11.15, NumPy 2.4.3, pandas 2.3.3, SciPy 1.17.1, xarray 2026.2.0, PyArrow 23.0.1 and zlib 1.3.2.
Different binary builds can change the output bytes, even with the same package versions.
This includes differences in compression libraries.

## Run the tests

The public tests run the original linker on a synthetic moving system.
For the archive tests, set `LPS_ERA5_ARCHIVE` to the production archive directory.
Set `LPS_ERA5_WEATHER` to the weather directory for the 48 h test.
To choose a temporary directory with sufficient space, set `LPS_REPLAY_TMP`.

```bash
python -m unittest discover -s tests -p test_era5.py -v
```
