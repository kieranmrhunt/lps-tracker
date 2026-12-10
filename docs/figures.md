# Draw the README figures

Run these commands from the project directory.
The [plot script](../examples/plot_tracks.py) checks the files in each run before it reads them.
Save each figure outside the run directory. Extra files cause the integrity check to fail.

## Winds and hourly positions

Complete the [example run](../README.md#run-the-example).
Install the plotting dependencies.

```bash
python -m pip install '.[figures]'
python examples/plot_tracks.py demo runs/demo winds.png --winds winds.nc
```

The arrows show the 850 hPa winds at the first input time.
The shading shows the wind speed in metres per second.
The plot uses the longitude and the `native_detection` flag from `tracks.csv`.

## ERA5 catalogue

Complete the [ERA5 release procedure](era5.md#rebuild-the-release-from-a-checkpoint).
The script reads the Parquet file from `public-release/`.

```bash
python -m pip install -c constraints-py311.txt '.[era5,figures]'
python examples/plot_tracks.py era5 runs/release era5.png
```

The map uses all hourly positions, including positions that the linker supplied.
Each square includes its south and west edges.
The map counts a track once in each square that contains one or more of its positions.
The bars use the month of the first position in each track.

## Gulab and Shaheen

Use the [case study guide](trailblazer.md) to prepare a configuration for the `match`, `collect` or `full` stage.
Save the configuration as `gulab.yml`.

```bash
python -m pip install '.[figures]'
lps reproduce trailblazer-gulab-shaheen --inputs gulab.yml --output runs/gulab
python examples/plot_tracks.py gulab runs/gulab gulab.png
```

The forecasts come from `matched_forecast_tracks_6hourly.csv`.
The script draws a separate line for each source, cycle and `plot_segment`.
The reference positions come from `era5_reference_6hourly.csv`.
This experiment uses ERA5 wind fields and its own matching rules.
Its reference track ID applies only to this experiment.

Both maps use the [Natural Earth](https://www.naturalearthdata.com/) land and coastline data at 1:50 million scale.
Cartopy downloads these files on first use if they are absent from its data directory.
