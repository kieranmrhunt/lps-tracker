# Track a forecast or check an archived result

Use `forecast` for one cycle and one ensemble member from your own data.
Use `tigge-v5.6` to check an archived Monsoon Low Atlas result against its original TIGGE GRIB file.

Both methods use the same detector, linker and Atlas rules for forecast publication.
Forecast categories are provisional. The final ERA5 catalogue uses different criteria for track support.

## Track your own forecast

Use the [input guide](inputs.md) to identify the fields, map the coordinates and specify the precipitation units.
Set `product: forecast`. Supply these fields for each valid time.

* Eastward and northward winds at 850, 700 and 500 hPa
* Mean sea level pressure
* Eastward and northward winds at 10 m
* Precipitation

You can also supply relative vorticity at all three pressure levels.
Otherwise, the tracker calculates it on the input grid before hourly interpolation.

Keep a margin around the forecast publication domain, 65°E to 100°E and 0°N to 32°N.
A smaller grid can exclude nearby centres and limit the pressure calculations at the edges.

### Use a NetCDF file

Save this example as `member.yml`. It assumes that one file contains all the fields for member `p02`.
The reader must recognise the names and units of the fields that you omit from `variables`.

```yaml
files: [weather/p02.nc]
product: forecast
cycle: "2025-07-11T00:00:00Z"
member: p02
role: perturbed
native_step_hours: 6
variables:
  precip: {name: tp, units: mm, kind: cumulative, reset: never}
```

Set `cycle` to the forecast initialisation time if the first sample has a lead time greater than zero.
By default, the tracker uses the first valid time, member `c00` and role `control`.
The `member` setting labels the result. Use [`select`](inputs.md#select-a-cycle-and-a-member) if the file contains several members.

```bash
lps plan member.yml
lps track member.yml --output results/p02
lps verify results/p02
```

### Use an xarray Dataset

This example selects member 2 from an xarray `Dataset` named `ds`.
It checks all forecast leads from 0 to 48 hours at six-hour intervals.
The `prepare` function converts six-hour precipitation totals to cumulative millimetres.

```python
from lps.inputs import prepare
from lps.forecast import track_member

fields = prepare(ds.sel(member=2, drop=True), {
    "product": "forecast",
    "variables": {"precip": {"name": "tp", "kind": "interval", "units": "mm"}},
})
result = track_member(
    fields, cycle="2025-07-11T00:00:00Z", member="p02", role="perturbed",
    expected_steps=range(0, 49, 6),
)
print(result.detector_candidates, len(result.tracks))
```

Use the field names, units and ascending latitude and longitude axes that `prepare` returns.
Forecast leads must increase in steps of 1 to 6 whole hours.
Use `expected_steps` to check both end times and every intermediate lead.

The forecast file reader requires precipitation and its accumulation method.
If you prepare the fields yourself, `track_member` also accepts two other inputs.

* Omit `precip` to exclude precipitation from the score.
* Set `precipitation="interval"` for totals in millimetres at the end of each interval.

## Read the forecast results

| Python attribute | Contents |
| --- | --- |
| `result.candidates` | Hourly detector records |
| `result.accepted` | Linked positions after the tracker merges paths within one member and before it applies the publication rules |
| `result.rejected` | Candidates that the linker rejected |
| `result.tracks` | Member tracks that passed all publication checks |
| `result.motion_rejections` | Tracks that failed the speed check |

The command `lps track` writes the published tracks to `forecast.json` and `tracks.csv`.
Each point in the JSON file has eight values in this order.

| Position | Value | Unit or code |
| ---: | --- | --- |
| 1 | Forecast lead | h |
| 2 | Longitude | Degrees east |
| 3 | Latitude | Degrees north |
| 4 | Smoothed vorticity | 10⁻⁵ s⁻¹ |
| 5 | Pressure deficit | hPa |
| 6 | Minimum mean sea level pressure | hPa |
| 7 | Provisional category | Integer |
| 8 | Position source | `o` for a detector position, `i` for a position that the linker interpolated |

The detector can use weather fields that the tracker interpolated between input times.
An `o` does not guarantee that the input file contains that time.

### Check why a track appears in the results

The tracker merges paths in the same member if they stay within 75 km for six consecutive hourly positions.
It then applies the Atlas publication rules.

* Each track needs at least 18 hours of support. The count includes the first and last hours with a detection.
* At least three detections must pass the intensity and heat-low checks inside the publication domain.
* The usual rule requires at least 36 detections over at least 72 elapsed hours.
  The track must also pass the physical checks for 12 consecutive hours.
* A shorter track can qualify if the first detection occurs by forecast hour 6.
  It can also qualify if the last detection occurs within six hours of the forecast end.
  For these tracks, the required period of continuous physical support varies from 3 to 12 hours.
* If the speed between any two successive positions exceeds 200 km/h, the tracker rejects the entire member track.

The [Atlas rules](../src/lps/_forecast_v56.py) give the thresholds for vorticity, pressure, closed isobars and distances between centres.
An empty result does not rule out a system. Check the time range, domain and support counts.

## Replay a TIGGE archive cycle offline

1. Install the optional GRIB reader from the project root.

   ```bash
   python -m pip install '.[tigge]'
   ```

2. Locate the original ECMWF ECDS TIGGE file. The package includes reference hashes. It does not include or download the GRIB files.
3. Save these settings in `replay.yml`. Use a path relative to that file.

   ```yaml
   fixture: mf-2025071100-p02
   grib: weather/mf-2025071100.grib
   ```

4. Run the checks. Use a new output directory each time.

   ```bash
   lps reproduce tigge-v5.6 --inputs replay.yml --output results/mf-p02
   lps verify results/mf-p02
   ```

### Choose a reference case

Each `fixture` names a reference case. For a given cycle, the member and ensemble checks use the same complete GRIB file.
Only the ensemble checks assign systems.

| Fixture | Cycle (UTC) | Native leads | Members | Tracks | Hourly points | Systems |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| `mf-2025071100-p02` | 11 July 2025 00 UTC | 0 to 48 h | 1 | 1 | 49 | N/A |
| `ukmo-2016062900-c00` | 29 June 2016 00 UTC | 0 to 174 h | 1 | 1 | 127 | N/A |
| `mf-2025071100` | 11 July 2025 00 UTC | 0 to 48 h | 35 | 1 | 49 | 1 |
| `ukmo-2016062900` | 29 June 2016 00 UTC | 0 to 174 h | 12 | 31 | 3,272 | 2 |

If you use the original archive layout, replace `grib` with `retained_root: /data/tigge`.
The reader looks for `<retained_root>/<model>/<YYYYMMDDHH>/<sha256>.grib`.

| Model | Origin | Source GRIB SHA-256 |
| --- | --- | --- |
| `tigge-mf` | `lfpw` | `134ed5c5bc31e1cb85f5b9f8084536ea26741b271180e34c90e9bf63c002c338` |
| `tigge-ukmo` | `egrr` | `f17dd7d38c1900d575c7915b66d170adfd38cf7ee1037a880f88eacc2682587a` |

Both files contain control and perturbed members at six-hour intervals.
The grid extends from 15°S to 45°N and 45°E to 120°E at 1° intervals.
The files contain both wind components at 500, 700 and 850 hPa and surface parameters 151, 165, 166 and 228.

A new request for the same data can return different bytes.
The recipe rejects a file if its checksum differs from the reference.

### Check another TIGGE cycle

Omit `fixture`. Supply the GRIB file, its trusted SHA-256 checksum and the Atlas reference for that cycle.
Replace the example checksum with the checksum for your file.

```yaml
grib: weather/cycle.grib
sha256: "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef"
archive: references/cycle.json.gz
```

Use a single-cycle Atlas JSON or JSON.gz file.
It must contain the model, cycle, member list, forecast horizon, parameter hash, tracks and systems.
It must also list all forecast leads at six-hour intervals.

The recipe processes each member in the order in the archive.
If it cannot decode or track a required member, the replay fails.
The recipe compares the results with your reference.
Two empty results can agree even when the source files differ. Check the GRIB checksum independently.

### Check the historical outputs

| File | Checks |
| --- | --- |
| `tracks.json` | Member tracks after the speed check. Single-member cases check every track field except `system_id`. |
| `systems.json` | Full cycles only. The recipe checks all grouped tracks and systems, including system IDs. |
| `summary.json` | Source and parameter hashes, forecast settings, ecCodes version, member diagnostics and the SHA-256 of the result |

The reference cases also check the number of detector candidates.
Expect 819 for Météo-France member `p02` and 2,041 for UKMO member `c00`.

For full cycles, the tracker groups tracks from different members that share at least three hourly lead times.
Their median separation at the shared times must be 425 km or less.

The recipe sorts JSON object keys and uses compact separators before it calculates each result hash.
It keeps the array order. The single-member hash covers the list of tracks.
The ensemble hash covers an object with `tracks` and `systems`.

These checks cover published records. They exclude weather tiles, web manifests, analysis histories, verification overlays, generation times and compressed file bytes.
The recipe reads one ECDS TIGGE file per cycle. It does not retrieve operational forecasts or apply other ensemble rules.

### Account for differences in historical calculations

The historical recipe keeps the original Atlas calculations.

* It samples the nearest grid point and uses the original interpolation arithmetic.
* It omits the spherical metric term from the wind derivative.
* It uses the magnitude of precipitation to help identify the units. This can give incorrect results for small totals.
* A missing cumulative precipitation field after lead zero invalidates the intervals on either side. A missing total at lead zero defaults to zero.

For new forecasts, the tracker uses the full spherical wind derivative and the specified precipitation units.
Hourly interpolation keeps the original samples at the input times.

## Run the optional archive tests

Set `LPS_TEST_TIGGE_ROOT` to the directory that contains the original GRIB archive.
For checks against Atlas files, set `LPS_TEST_TIGGE_ARCHIVE` to the directory that contains the reference folders for each model.
Set `LPS_TEST_TIGGE_ENSEMBLES=1` to include both full cycles.

```bash
python -m unittest discover -s tests -p 'test_forecast.py' -v
```
