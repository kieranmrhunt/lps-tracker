# LPS Tracker

LPS Tracker follows low-pressure systems over South Asia using winds at 850, 700 and 500 hPa.
It writes hourly centre positions to CSV.

[Track your own NetCDF data](#track-your-own-data) or [reproduce an archived result](#reproduce-an-archived-result).

[![ERA5 tracks from 1940 to September 2026, including provisional data. Track density peaks near the northern Bay of Bengal. More systems formed in July (427) than in any other month.](https://raw.githubusercontent.com/kieranmrhunt/lps-tracker/refs/heads/main/docs/figures/era5.png)](docs/figures/era5.png)

## Install the tracker

Use Python 3.11 on Linux or macOS.

```bash
git clone https://github.com/kieranmrhunt/lps-tracker.git
cd lps-tracker
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install .
```

## Run the example

Generate six-hourly winds for a vortex that moves west.

```bash
python examples/make_winds.py winds.nc
lps inspect winds.nc --write-config winds.yml
lps plan winds.yml
lps track winds.yml --output runs/demo
lps verify runs/demo
```

Expect one track with 49 hourly positions in `runs/demo/tracks.csv`.
Compare `runs/demo/tracks_native.csv` with the [nine positions at the input times](examples/expected.tsv).

[![The vortex moves from 86°E to 82°E near 19°N in 48 hours. The tracker interpolates winds between the nine input times.](https://raw.githubusercontent.com/kieranmrhunt/lps-tracker/refs/heads/main/docs/figures/winds.png)](docs/figures/winds.png)

## Track your own data

Use a regular latitude and longitude grid with equal time intervals of one to six hours.

| Available fields | Product | Output |
| --- | --- | --- |
| Eastward and northward winds at 850, 700 and 500 hPa | `wind-only-candidates` | Candidate tracks without intensity categories |
| The same winds, mean sea level pressure, both 10 m wind components and precipitation | `forecast` | Tracks and provisional intensity categories for one cycle and one member |

1. Inspect your files. Keep the quotes around the file pattern.

   ```bash
   lps inspect '/data/forecast/*.nc' --write-config my-data.yml
   ```

2. Check the names, levels, units and time interval in `my-data.yml`.
   For a forecast, [specify the precipitation convention](docs/inputs.md#describe-forecast-precipitation).
   If `inspect` returns status 2, correct the draft before you continue.

3. Check the configuration. Relative input paths start in the directory that contains the YAML file.

   ```bash
   lps plan my-data.yml
   ```

4. When the report shows `"ready": true`, start the run in a new output directory.

   ```bash
   lps track my-data.yml --output runs/first
   lps verify runs/first
   ```

### Region and memory

The default wind domain is 50°E to 115°E and 0°N to 32°N.
To change it, set `domain` in the YAML file, for example `domain: [65, 100, 5, 30]`.
The forecast domain is fixed at 65°E to 100°E and 0°N to 32°N.
Keep a margin of data around the domain for derivatives and local statistics.

The tracker loads the selected fields into memory.
The estimate from `lps plan` covers only the nine hourly wind and vorticity arrays.
For large files, [select a region, period or member](docs/inputs.md#read-one-member-time-window-or-region) before you run the tracker.

### Use Python

```python
from lps import plan, track, verify

summary = plan("winds.yml")
if not summary["ready"]:
    raise ValueError(summary["errors"])
result = track("winds.yml", output="runs/python-demo")
print(result.tracks[["track_id", "valid_time", "lon", "lat"]].head())
print(verify("runs/python-demo"))
```

`track` also accepts an xarray `Dataset` or a list of files with a configuration dictionary.
Omit `output` to keep the result in memory.

[Input formats](docs/inputs.md) · [Output files and comparisons](docs/outputs.md) · [Slurm example](examples/track.slurm)

## Reproduce an archived result

Each recipe requires the original data or a saved intermediate result.

| Archive | Example configuration | Verified result |
| --- | --- | --- |
| [ERA5 v5.6, 1940–2025](docs/era5.md) | [Release checkpoint](examples/era5-v5.6.yml) | Matches the [Zenodo release](https://doi.org/10.5281/zenodo.22151110) |
| [ERA5 to September 2026 (provisional)](docs/era5.md#extend-the-catalogue-to-september-2026) | [Weather files](examples/era5-202609-weather.yml) or [saved tracks](examples/era5-202609.yml) | 18 additional tracks |
| [TIGGE v5.6](docs/forecast.md) | [One forecast member](examples/tigge-v5.6.yml) | Exact tracks and system assignments for two cycles with 35 Météo-France and 12 Met Office members |
| [Kerala, 2018](docs/trailblazer.md#kerala) | [1.5 km INCOMPASS simulation and four reanalyses](examples/kerala-2018.yml) | Five matched positions and three supplementary positions |
| [Gulab and Shaheen, 2021](docs/trailblazer.md#gulab-and-shaheen) | [One Met Office model forecast](examples/trailblazer-gulab-shaheen.yml) | 566 selected positions from 73 saved track tables |
| [Asna, 2024](docs/trailblazer.md#asna) | [MOGREPS-G ensemble and ERA5](examples/asna-2024.yml) | 1,005 selected positions from 46 saved track tables |

[![Gulab and Shaheen in 2021. The ERA5 centre crosses India towards Oman. Several forecasts turn north over India or the Arabian Sea.](https://raw.githubusercontent.com/kieranmrhunt/lps-tracker/refs/heads/main/docs/figures/gulab.png)](docs/figures/gulab.png)

The Gulab and Shaheen tracks come from four experiments with the Met Office Unified Model, version 13.7.
The tracker matched 17 forecasts from five September start dates to the ERA5 track.

[Experiment settings](docs/trailblazer.md#gulab-and-shaheen) · [Plotting instructions](docs/figures.md) · [Source revisions and archive tests](docs/provenance.md)

### Rebuild the ERA5 release

```bash
python -m pip install -c constraints-py311.txt '.[era5]'
lps recipes
cp examples/era5-v5.6.yml paths.yml
```

Set `archive` in `paths.yml` to the [ERA5 archive directory](docs/era5.md#rebuild-the-release-from-a-checkpoint).

```bash
lps reproduce era5-v5.6 --inputs paths.yml --output runs/release
lps verify runs/release
```

## Run the tests

```bash
python -m unittest discover -s tests -v
```

For the archive tests, set the environment variables in the relevant guide.
