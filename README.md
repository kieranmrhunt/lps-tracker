# LPS Tracker

LPS Tracker finds low-pressure systems in gridded wind fields and follows their centres from hour to hour.
It writes the time, latitude and longitude of each centre to a CSV file.

For your own NetCDF files, [check which fields you have](#track-your-own-data).
To repeat an ERA5 analysis, a forecast or a Trailblazer experiment, [use the original method](#reproduce-an-archived-result).

![Map of the 2,115 ERA5 tracks from 1940 to 2025. Tracks are most frequent near the northern Bay of Bengal. July has the most starts, with 424.](docs/figures/era5.png)

The ERA5 v5.6 catalogue contains 351,810 hourly positions.
The map counts each track once per 1° square, even if the centre stays there for several hours.
The bars count each track once, in the month of its first position.

## Install the tracker

Use Python 3.11. On Linux or macOS, run these commands in a terminal.

```bash
git clone https://github.com/kieranmrhunt/lps-tracker.git
cd lps-tracker
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install .
```

## Run the example

The example makes a NetCDF file with a vortex that moves west.
It needs no weather archive.

```bash
python examples/make_winds.py winds.nc
lps inspect winds.nc --write-config winds.yml
lps plan winds.yml
lps track winds.yml --output runs/demo
lps verify runs/demo
```

Check that `runs/demo/tracks.csv` contains one track with 49 hourly positions.
The centre moves from 86°E to 82°E near 19°N in 48 hours.

![The arrows show the initial circulation at 850 hPa. The graph shows the longitude of the centre at nine input times and 40 intermediate hours.](docs/figures/winds.png)

The input fields are six hours apart. The tracker interpolates the winds between these times.
Compare `runs/demo/tracks_native.csv` with the [nine expected positions](examples/expected.tsv).
The reference table gives coordinates to five decimal places.

## Track your own data

Use a regular latitude and longitude grid. Supply fields at equal intervals of one to six hours.

| Fields in your files | Product | Result |
| --- | --- | --- |
| Eastward and northward winds at 850, 700 and 500 hPa | `wind-only-candidates` | Candidate tracks. Winds alone do not give an intensity category. |
| The same winds, mean sea level pressure, both 10 m wind components and precipitation | `forecast` | Provisional tracks and intensity categories for one forecast cycle and one member. |

1. Replace the file pattern with the path to your files. Keep the quotes around the pattern.

   ```bash
   lps inspect '/data/forecast/*.nc' --write-config my-data.yml
   ```

2. Open `my-data.yml`. Check the variable names, pressure levels, units and time interval.
   For a forecast, [specify how the file records precipitation](docs/inputs.md#describe-forecast-precipitation).
   If the metadata are incomplete, `inspect` can write a draft and return status 2.

3. Check the configuration. Relative input paths start in the directory that contains the YAML file.

   ```bash
   lps plan my-data.yml
   ```

4. When the report shows `"ready": true`, start the run. Use a new output directory for each run.

   ```bash
   lps track my-data.yml --output runs/first
   lps verify runs/first
   ```

The [input guide](docs/inputs.md) explains how to select a region, a time range or an ensemble member.
The [output guide](docs/outputs.md) explains how to identify interpolated positions and compare two runs.

### Region and memory

The default wind domain extends from 50°E to 115°E and from 0°N to 32°N.
For a smaller wind domain, set `domain: [65, 100, 5, 30]` in the YAML file.
The forecast domain is fixed at 65°E to 100°E and 0°N to 32°N.
Keep a margin of data around the domain.
The thresholds come from South Asian systems. Check their performance before use in other regions or at other resolutions.

The tracker loads the selected fields into memory.
The plan estimates the memory for nine hourly wind and vorticity arrays.
Allow more memory for the input fields, calculations and output tables.
For a batch job, see the [Slurm example](examples/track.slurm).

### Use Python

This example uses the configuration from the example run.

```python
from lps import plan, track, verify

summary = plan("winds.yml")
if not summary["ready"]:
    raise ValueError(summary["errors"])
result = track("winds.yml", output="runs/python-demo")
print(result.tracks[["track_id", "valid_time", "lon", "lat"]].head())
print(verify("runs/python-demo"))
```

You can also supply an xarray `Dataset` or a list of files with a configuration dictionary.
To keep the result in memory, omit `output`.
The wind result contains pandas tables. The [forecast result](docs/forecast.md) contains a list of track records.

## Reproduce an archived result

A recipe specifies the original method and the checks for its results.
The repository includes the code, parameters and reference checksums. Supply the archive files for the stage that you want to repeat.

| Method | Example configuration | Results of the archive tests |
| --- | --- | --- |
| [ERA5 v5.6](docs/era5.md) | [Release](examples/era5-v5.6.yml) | The Parquet and compressed CSV files matched byte for byte after a rebuild from the checkpoint. A separate test of the first 48 hours of 1940 reproduced all 560 candidate centres. |
| [TIGGE v5.6](docs/forecast.md) | [One member](examples/tigge-v5.6.yml) | The tracks and system assignments matched for two complete forecast cycles. The tests used 35 Météo-France members and 12 UK Met Office members. |
| [Kerala, 2018](docs/trailblazer.md) | [Five runs](examples/kerala-2018.yml) | The model winds and four reanalyses gave five positions for the initial match and three supplementary positions. |
| [Gulab and Shaheen, 2021](docs/trailblazer.md) | [One forecast](examples/trailblazer-gulab-shaheen.yml) | The test used saved tracks from 73 jobs and reproduced 566 selected positions. |
| [Asna, 2024](docs/trailblazer.md) | [All members](examples/asna-2024.yml) | The test used saved tracks from 46 jobs and reproduced 1,005 selected positions. |

![Gulab and Shaheen in September and October 2021. The ERA5 centre moves west across India. The selected forecasts diverge over the Arabian Sea.](docs/figures/gulab.png)

The green lines show the Trailblazer forecasts for Gulab and Shaheen.
Each line stops at a missing six-hourly position or a change of track ID.
The dark line shows the ERA5 reference track. [How to draw the figures](docs/figures.md)

The case studies compare track identities, times and coordinates to eight decimal places.
The tests cover one model run from saved winds for each of the two larger experiments.
They do not cover every member from the original model files or the full ERA5 period from raw weather fields.
See the [test limits and source revisions](docs/provenance.md).

### Rebuild the ERA5 release

1. Install the ERA5 dependencies.

   ```bash
   python -m pip install -c constraints-py311.txt '.[era5]'
   lps recipes
   cp examples/era5-v5.6.yml paths.yml
   ```

2. Set `archive` in `paths.yml` to the [ERA5 archive directory](docs/era5.md#rebuild-the-release-from-a-checkpoint).
3. Run the recipe.

   ```bash
   lps reproduce era5-v5.6 --inputs paths.yml --output runs/release
   lps verify runs/release
   ```

## Run the tests

```bash
python -m unittest discover -s tests -v
```

The [automated tests](.github/workflows/test.yml) use the installed package and synthetic data.
The archive tests run only when you set the environment variables in the applicable guide.
Keep local configurations, credentials and weather files outside Git.
