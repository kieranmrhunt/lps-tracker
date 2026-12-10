# Draw the README figures

Save the figures outside the run directory. Extra files cause `lps verify` to fail.

## Winds and hourly positions

Use the [example run](../README.md#run-the-example).

```bash
python -m pip install '.[figures]'
python examples/plot_tracks.py demo runs/demo winds.png --winds winds.nc
```

The plot uses `lon` and `native_detection` from `tracks.csv`.

## ERA5 catalogue

Use the [September 2026 extension](era5.md#extend-the-catalogue-to-september-2026).
For the [1940–2025 release](era5.md#rebuild-the-release-from-a-checkpoint), replace `runs/september` with `runs/release`.

```bash
python -m pip install -c constraints-py311.txt '.[era5,figures]'
python examples/plot_tracks.py era5 runs/september era5.png
```

The map includes interpolated positions. Each 1° square includes its south and west edges.

## Gulab and Shaheen

Save the [case configuration](trailblazer.md#gulab-and-shaheen) as `gulab.yml`.
Use the `match`, `collect` or `full` stage.

```bash
python -m pip install '.[figures]'
lps reproduce trailblazer-gulab-shaheen --inputs gulab.yml --output runs/gulab
python examples/plot_tracks.py gulab runs/gulab gulab.png
```

The plot groups `matched_forecast_tracks_6hourly.csv` by source, cycle and `plot_segment`.
A missing six-hourly position or a change of track ID starts a new segment.
The reference is wind-only track 57 from `era5_reference_6hourly.csv`.

Both maps use the [Natural Earth](https://www.naturalearthdata.com/) land and coastline data at 1:50 million scale.
Cartopy downloads these files on first use if they are absent from its data directory.
