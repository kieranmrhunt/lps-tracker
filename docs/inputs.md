# Track your own data

## Identify the fields in your NetCDF files

1. Give `lps inspect` a file name or a file pattern. Put quotes around a pattern.

   ```bash
   lps inspect '/data/winds/*.nc' --write-config winds.yml
   ```

2. Open `winds.yml`. Check the file list, the variable and coordinate names, the units and the proposed product.
3. Check the grid, time range and warnings in the inspection report. Correct any errors in `winds.yml`.
4. Check the configuration.

   ```bash
   lps plan winds.yml
   ```

5. When the report shows `"ready": true`, start the run. Use a new output directory.

   ```bash
   lps track winds.yml --output runs/winds
   ```

| Available fields | Product | How the tracker uses the fields |
| --- | --- | --- |
| Eastward and northward winds at 850, 700 and 500 hPa | `wind-only-candidates` | The tracker calculates relative vorticity from the winds. It ignores surface fields and any vorticity in the files. |
| The same winds, mean sea level pressure, both 10 m wind components and precipitation | `forecast` | The tracker uses all six variables. It calculates relative vorticity if you do not supply it. Specify the [type of precipitation data](#describe-forecast-precipitation). |

Use one sequence of valid times for each run. The variable names alone cannot identify the method that produced an archived track.
To reproduce a historical result, use its recipe and the specified source files.

## Describe your files

This example uses separate files for each wind component. You can give file names or patterns in `files`.
Relative paths start in the directory that contains the YAML file.

```yaml
files: ["weather/ua-*.nc", "weather/va-*.nc"]
product: wind-only-candidates
coordinates: {time: valid_time, level: plev, latitude: lat, longitude: lon}
level_units: Pa
variables:
  u: {name: ua, units: "m s-1"}
  v: {name: va, units: "m s-1"}
levels_hpa: [850, 700, 500]
native_step_hours: 6
```

The reader recognises common wind names such as `u`, `ua`, `v` and `va`.
It recognises coordinate names such as `pressure_level`, `plev`, `isobaricInhPa`, `valid_time`, `latitude` and `lat`.
It also checks the Climate and Forecast (CF) standard names.

If the reader cannot identify a field, give its name in the YAML file.
For example, use `u: zonal_velocity` if the variable already has units.
You can use the keys `eastward_wind` and `northward_wind` in place of `u` and `v`.
Supply missing units in the configuration. The reader rejects units that conflict with the file metadata.

### Check the grid and pressure levels

* Use one regular latitude and longitude grid for all fields. Each axis must have at least three points.
* Use degrees north and degrees east. The reader sorts both axes in ascending order and keeps the longitude convention.
* Convert rotated, staggered or curvilinear grids to a regular latitude and longitude grid before tracking.
* Use consistent names and units for each field across files. You can split the files by variable, time or pressure level.
* Supply both wind components at all three pressure levels for every valid time. A file with one level can have a scalar pressure coordinate. A level in the file name alone is insufficient.
* Use m/s, km/h or knots for wind speed. Use Pa, hPa, kPa or millibars for pressure.
* Keep missing grid values. The reader rejects infinite values and fields with no valid grid points at a given time and level. Precipitation has [additional checks](#describe-forecast-precipitation).

### Check the times

Supply at least two valid times on whole UTC hours. Use decoded Gregorian dates and a regular interval of 1 to 6 hours.
The reader checks for gaps, overlaps and differences between fields.

Set `native_step_hours` to the interval between samples in the original data.
If every second sample is missing, the reader can infer twice the correct interval.
Check the interval and both end times against the data provider's schedule.

## Read one member, time window or region

Add any of these settings at the top level of the YAML file.
This example selects member 2 and two days of data, including both end times.
The region includes a margin around the default wind-only domain.

```yaml
select: {realization: 2}
time_range: ["2025-01-01T00:00Z", "2025-01-03T00:00Z"]
input_bounds: [45, 120, -5, 37]
```

### Select a cycle and a member

Use one cycle and one member per run. Set `select` for each extra dimension, even if it has only one value.
In Python, you can also use `ds.sel(member=2, drop=True)`.

Specify the exact coordinate label for each dimension. For labels 2 and 7, the value 2 selects the first member.
Match the coordinate type. Put quotes around string labels.

To select a cycle and a member together, use `select: {initialization: "2025-01-01T00:00Z", realization: 2}`.
The reader applies each selection to every field with that dimension.
It rejects unknown dimensions, missing or duplicate labels and extra dimensions without a selection.
Keep the time, pressure, latitude and longitude axes.

### Select a time range

Set `time_range` to two ISO 8601 timestamps. The reader interprets times without an offset as UTC.
Each field must include both end times and every sample between them.
The time range can extend across several files.

### Select a region

Set `input_bounds` to the west, east, south and north limits, in that order.
Use the longitude convention in the file. Both pairs of limits must increase without wraparound.
The reader includes points on the edges. Keep at least three grid points on each axis.

For wind-only tracks, use `domain` to set the limits for detection and linking.
The default is `[50, 115, 0, 32]`.
Keep a margin of input data around the domain.
The tracker uses nearby grid points to calculate derivatives and local statistics.

Run `lps plan winds.yml` to check the selected times and grid.
The reader applies these settings before it loads the weather data into memory.
A smaller region or shorter time range can change track duration, precipitation history and which tracks pass the checks.

## Describe forecast precipitation

1. Add the surface files to `files`.
2. Set `product: forecast`.
3. Add the applicable entries below to `variables`, alongside `u` and `v`.
4. Check the names, units and accumulation method against the provider's documentation.

```yaml
  msl: {name: psl, units: Pa}
  u10: {name: uas, units: "m s-1"}
  v10: {name: vas, units: "m s-1"}
  precip: {name: tp, units: m, kind: cumulative, reset: never}
  vo: {name: vo, units: "s-1"}
```

Check that the surface winds apply at 10 m and the pressure refers to mean sea level.
Omit `vo` if the files have no relative vorticity.
Set `vo: null` to calculate vorticity from the winds even when the files contain it.

| `kind` | Meaning of a value at the valid time | Example units |
| --- | --- | --- |
| `cumulative` | Total since a fixed start time. Set `reset: never`. Separate forecast cycles before tracking. | `mm`, `m`, `kg m-2` |
| `interval` | Total for the interval that ends at the valid time | `mm`, `m`, `kg m-2` |
| `rate` | Mean rate for the same interval | `kg m-2 s-1`, `mm/h`, `mm d-1` |

For example, assume a six-hour interval and a mean rate of 2 mm/h at 06 UTC.
The total from 00 to 06 UTC is 12 mm. An instantaneous rate cannot give this mean.

For `interval` and `rate`, the first timestamp marks the start of the calculation.
The reader excludes the interval that ends at that time.
It rejects missing or negative amounts in subsequent intervals.
Cumulative totals must be finite and non-negative. They must never decrease.
The reader does not infer precipitation units from the variable name or maximum value.

## Inspect and prepare data in Python

```python
from lps.inputs import inspect_inputs, prepare

report = inspect_inputs(["weather/ua-*.nc", "weather/va-*.nc"])
print(report["levels_hpa"], report["time"], report["grid"])
if report["errors"]:
    raise ValueError(report["errors"])
fields = prepare(config=report["config"])
```

Both functions also accept a single path or an xarray `Dataset` as the first argument.
For data in memory, pass the same `Dataset` to both functions.

`inspect_inputs` checks metadata and coordinates.
`prepare` loads the selected fields into memory and checks their values.
Select a region and time range that fit in memory. Allow space for hourly interpolation.

Pressure-level fields have dimensions `(time, level, latitude, longitude)`.
Surface fields omit `level`.
Times use UTC without a time zone label. The pressure levels occur in the order 850, 700 and 500 hPa.

| Field | Units after preparation |
| --- | --- |
| Wind components | m/s |
| Pressure | hPa |
| Relative vorticity | 10⁻⁵ s⁻¹ |
| Cumulative precipitation | mm |
