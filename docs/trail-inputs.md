# Prepare winds for a historical case study

Use this procedure for one job in a [historical case study](trailblazer.md).
A job covers one model run, one ensemble member or one period of reanalysis.
For other data, use the [general NetCDF interface](inputs.md).

Each recipe reads eastward and northward winds at 850, 700 and 500 hPa.
It first samples both components on a common 1° grid.
It then calculates relative vorticity on the sphere and interpolates the fields to hourly intervals.

## Select a job

1. Save the configuration below as `kerala.yml`.
2. Set `winds` to a file path, a filename pattern or a list of files.
   Relative paths start at the directory that contains `kerala.yml`.

   ```yaml
   stage: track
   source: incompass_1p5km
   cycle: continuous
   winds: "cache/model_winds_1degree.nc"
   ```

   For the original INCOMPASS files, use `winds: "model/201808*pf*.pp"`.

3. Run the command with a new output directory.

   ```bash
   lps reproduce kerala-2018 --inputs kerala.yml --output runs/kerala-model
   ```

For a reanalysis control, specify the source ID and the pressure-level NetCDF files.
This example uses ERA5 for Asna in August and September 2024.

```yaml
recipe: asna-2024
stage: track
source: era5
cycle: "20240824T0000Z"
winds: ["era5/202408.nc", "era5/202409.nc"]
```

### Sources and times

| Recipe | `source` | `cycle` |
| --- | --- | --- |
| `kerala-2018` | `incompass_1p5km`, `era5`, `jra55`, `merra2`, `erainterim` | `continuous` |
| `asna-2024` | `era5`, `mogreps-g-00` through `mogreps-g-44` | `20240824T0000Z` |
| `trailblazer-gulab-shaheen` | `u-eb549`, `u-eb551`, `u-eb553`, `u-eb979`, `era5`, `jra55`, `merra2` | Every third day from `20210902T0000Z` to `20210929T0000Z`. Reanalyses also accept `continuous`. |

Include both endpoints of each period.

| Case | Interval | Required times |
| --- | --- | --- |
| Kerala | 6 h | 20 times from 06 UTC on 13 August to 00 UTC on 18 August 2018 |
| Asna, ERA5 and members 00–17 | 3 h | 0 to 198 h after the start of the cycle |
| Asna, members 18–44 | 3 h | 0 to 9 h after the start of the cycle |
| Gulab–Shaheen, each forecast cycle | 6 h | 0 to 360 h after the start of the cycle |
| Gulab–Shaheen, continuous reanalysis | 6 h | 00 UTC on 2 September to 00 UTC on 14 October 2021 |

The short Asna runs cannot meet the 24 h requirement for a supported track.

## Select the file format

### NetCDF for all cases

Use the saved wind files or monthly reanalysis files.
Include only months that overlap the job.
Supply each required time exactly once across all files.

Each file must contain `u` and `v` in m/s.
Use indexed coordinates named `time`, `level`, `latitude` and `longitude`.
The reader also accepts the ERA5 names `valid_time` and `pressure_level`.
It assumes hPa if the file omits pressure units.

The files can contain other variables, pressure levels and times.
They must contain every grid point at integer degrees within these limits.

| Case | Longitude | Latitude |
| --- | --- | --- |
| Kerala | 51°E to 99°E | 6°N to 34°N |
| Asna and Gulab–Shaheen | 45°E to 120°E | 15°S to 45°N |

### Gulab–Shaheen PP files

Select one suite and one cycle.

```yaml
winds: "u-eb549/pressure_level_data/20210923T0000Z_umglaa_pb*.pp"
```

Supply all 30 files from `pb000.pp` to `pb348.pp` at 12 h intervals.
The files contain unpacked big-endian records.
The reader samples only the rows it needs from each wind grid.
The checksum calculation reads each complete file.
One cycle can exceed 100 GB.

### Asna PP files

Supply all WGDOS-packed files for one member.
This example selects member 18.

```yaml
winds: "asna/prods_op_mogreps-g_20240824_00_18_*.pp"
```

The last three digits before `.pp` give the forecast lead time in hours.
Each file must contain six instantaneous wind fields at the required pressure levels.
Install `mo_pack` with WGDOS support to decode these files.

### Kerala FieldsFiles

Supply all 20 INCOMPASS files for the continuous model run.
The daily filenames have the extension `.pp`, but the files use the UM FieldsFile format.
Each file supplies six wind fields.
Use SciTools Iris with `FF2PP` and `mo_pack` with WGDOS support.
NetCDF files do not need these decoders.

## Read the winds in Python

Use `prepare_winds` to read the data without running the tracker.
Supply the file paths explicitly.
The function loads an xarray `Dataset` into memory.
It leaves the input files unchanged and writes no cache.

```python
from pathlib import Path
from lps.trail_inputs import prepare_winds

winds = prepare_winds(
    "trailblazer-gulab-shaheen", "u-eb549", "20210923T0000Z",
    sorted(Path("u-eb549/pressure_level_data").glob("20210923T0000Z_umglaa_pb*.pp")),
)
print(winds.sizes, winds.attrs)
```

If you save a cache, use a new file.
Keep the source file list, checksums and software versions with the cache.

## Decoder tests

The original decoding environment used Iris 3.10.0 and `mo_pack` 0.3.0.
Other decoder versions or numerical libraries can change the results.

The PP tests compared one 850 hPa wind field per case with the Gulab–Shaheen and Asna archives.
Both fields matched. The tests did not cover all raw files.
The INCOMPASS reader tests used synthetic data.
A separate tracking test used the saved Kerala model winds.
