# Read and compare a run

Use a new output directory for each run. The tracker rejects an existing directory, even if it is empty.
It writes `run.json` last, with an atomic rename.
A run without this file is incomplete, even if it has a summary.
If a run fails, check the available files for the cause. Start the next run in a new directory.

## Find the output files

The table lists the files that `lps track` writes. Historical recipes can write different files.

| File | Contents |
| --- | --- |
| `plan.json` | Input paths, field names, metadata checks, grid, times and warnings |
| `parameters.json` | Scientific parameters and any changes to the wind-only domain |
| `candidates.csv.gz` | Hourly centres before the linker connects them |
| `linked_candidates.csv.gz` | Linked positions before the final checks for wind-only or forecast tracks |
| `rejected.csv.gz` | Candidates that the linker rejected and the reasons for rejection |
| `tracks.csv` | Hourly positions that pass the checks for the selected product |
| `tracks_native.csv` | Wind-only positions at the original input times, including any positions that the linker interpolated |
| `forecast.json` | Forecast tracks, support counts and the publication rule that each track passed |
| `summary.json` | Counts, method settings and diagnostics |
| `run.json` | Completion status, environment, local configuration, input details and hashes for the package and outputs |

Wind-only data cannot supply pressure diagnostics or storm categories.
Some archived wind-only candidate tables contain placeholder categories. Do not use these values to classify a storm.

## Select wind-only detections at the original times

A native time is a timestamp in the input data. The linker can fill a gap at a native time.
Use `native_detection` to select only centres that the detector found at native times.
This excludes positions from the linker and detections in weather fields that the tracker interpolated between input times.

```python
import pandas as pd

data = pd.read_csv("runs/demo/tracks.csv", parse_dates=["valid_time"])
observed = data[data["native_detection"]]
print(observed.groupby("track_id")["valid_time"].agg(["min", "max", "count"]))
```

The first and last native detections must be at least 24 hours apart.
The minimum number of native detections is `1 + ceil(24 / native_step_hours)`.
This gives five detections for six-hour intervals and nine for three-hour intervals.
If no track passes these checks, the track table has only a header.

A wind-only `track_id` identifies a track within one run.
Keep the source, cycle and member with the ID when you combine runs.

For forecasts, `position_source` identifies a detector position or a position that the linker interpolated.
The detector can use weather fields that the tracker interpolated in time.
See the [forecast guide](forecast.md) for the forecast checks and output fields.

## Check the files in a run

```bash
lps verify runs/demo
lps verify runs/retry --against runs/demo
```

`lps verify` calculates fresh hashes for all output files except the manifest, `run.json`.
It checks the hashes against the manifest. It rejects missing, changed or extra files and symbolic links.
Keep your analysis files outside the run directory.

With `--against`, the command first checks each run against its own manifest.
It then checks that both runs have the same output file names and identical file contents.
A change to an input path in `plan.json` can cause this check to fail.

This check assumes you trust the manifest. It cannot authenticate a manifest that someone changed.
It does not reopen the source weather files or check your current Python installation.

## Compare table values

```bash
lps compare runs/demo/tracks.csv runs/retry/tracks.csv \
    --keys track_id valid_time --columns lon lat native_detection --atol 1e-10
```

The command reads CSV, compressed CSV (`.gz`) or Parquet data into memory.
For Parquet files, install a reader such as `pyarrow`. The command `python -m pip install '.[era5]'` includes `pyarrow`.
Choose one or more key columns that identify each row uniquely. The keys must have no missing values.

By default, `lps compare` checks all value columns for matching keys with zero tolerance.
Use `--columns` to restrict the comparison. The absolute tolerance `--atol` applies only to floating-point values.
Two missing values at the same position count as equal. Use `lps verify --against` for a byte comparison.

The report gives the number of missing and extra keys and the first example of each.
It also lists missing and extra columns.
For each column with different values, it gives the first key that differs.
For floating-point values, it also gives the maximum finite absolute error.

| Exit code | Meaning |
| --- | --- |
| 0 | The tables agree under the specified checks. |
| 1 | The tables differ. |
| 2 | The input is invalid. |

## Check the scope of a historical run

`lps reproduce` applies the checks for the selected recipe before it writes the completion manifest.
The manifest records the starting stage and the results of the checks.
For example, a match from saved linked tracks verifies only the association with the reference tracks.
See the experiment guides for checks that start at earlier stages.
