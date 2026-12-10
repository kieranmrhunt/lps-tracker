"""Draw the README figures from completed runs. See docs/figures.md."""
import argparse
import json
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.colors import BoundaryNorm, ListedColormap
from matplotlib.lines import Line2D
import matplotlib.patheffects as pe
import numpy as np
import pandas as pd
import xarray as xr

from lps import verify


INK = "#142f43"
SLATE = "#405d70"
SEA = "#e9f4f7"
TEAL = "#00786f"
RED = "#c34c24"
GRID = "#cedde2"
mpl.rcParams.update({
    "font.size": 10.5, "text.color": INK, "axes.titlecolor": "black",
    "axes.titleweight": "normal", "axes.titlesize": 13, "axes.edgecolor": GRID,
    "axes.labelcolor": SLATE, "xtick.color": SLATE, "ytick.color": SLATE,
    "xtick.major.size": 0, "ytick.major.size": 0, "xtick.major.pad": 6,
    "ytick.major.pad": 6, "legend.frameon": False, "axes.titlepad": 11,
})


def degrees(ax, x, y):
    ax.set_xticks(x, [f"{v}°E" for v in x])
    ax.set_yticks(y, [f"{abs(v)}°" + ("N" if v > 0 else "S" if v < 0 else "") for v in y])


def land_map(fig, rect, bounds, x, y):
    import cartopy.crs as ccrs
    import cartopy.feature as feature
    from cartopy.mpl.ticker import LatitudeFormatter, LongitudeFormatter

    ax = fig.add_axes(rect, projection=ccrs.PlateCarree(), facecolor=SEA)
    ax.set_extent(bounds, crs=ccrs.PlateCarree())
    ax.add_feature(feature.LAND.with_scale("50m"), facecolor="#f6f3ea", zorder=0)
    ax.coastlines(resolution="50m", color="white", linewidth=1.45, zorder=3)
    ax.coastlines(resolution="50m", color="#405668", linewidth=0.6, zorder=3)
    ax.set_xticks(x)
    ax.set_yticks(y)
    ax.xaxis.set_major_formatter(LongitudeFormatter())
    ax.yaxis.set_major_formatter(LatitudeFormatter())
    ax.grid(color=SLATE, alpha=0.16, linewidth=0.55)
    return ax


def catalogue(run):
    result = json.loads((run / "run.json").read_bytes())["result"]
    if result.get("recipe") != "era5-v5.6" or result.get("calendar_months") not in (1032, 1041):
        raise ValueError("Expected a complete ERA5 v5.6 catalogue")
    extended = result["calendar_months"] == 1041
    directory = "candidate-release" if extended else "public-release"
    path, = (run / directory).glob("*.parquet")
    data = pd.read_parquet(path, columns=["track_id", "time", "lon", "lat"])
    data = data.sort_values("time")
    starts = data.drop_duplicates("track_id")
    if len(starts) != result["events"] or len(data) != result["rows"]:
        raise ValueError("ERA5 counts differ from the run record")
    # A slow or returning event contributes at most once to each 1° square.
    cells = data.assign(x=np.floor(data.lon), y=np.floor(data.lat))
    cells = cells.drop_duplicates(["track_id", "x", "y"])
    z, x, y = np.histogram2d(cells.x, cells.y, bins=(np.arange(52, 109), np.arange(-5, 37)))
    if z.sum() != len(cells):
        raise ValueError("A catalogue position is outside the map")
    counts = pd.to_datetime(starts.time).dt.month.value_counts().sort_index()

    fig = plt.figure(figsize=(11, 5.8))
    ax = land_map(fig, [0.067, 0.177, 0.561, 0.75], [52, 108, -5, 36],
                  range(60, 101, 10), range(0, 31, 10))
    end = "September 2026 (provisional)" if extended else "2025"
    ax.set_title(f"ERA5 tracks, 1940 to {end}", loc="left")
    cmap = ListedColormap(["#c9e9e5", "#89d2ca", "#40b5b2", "#148e99",
                           "#116681", "#123e61", "#582f62", "#ac3754", "#e87332"])
    bounds = [1, 5, 10, 25, 50, 100, 150, 200, 300, 400]
    mesh = ax.pcolormesh(x, y, np.ma.masked_equal(z.T, 0), cmap=cmap,
                         norm=BoundaryNorm(bounds, cmap.N), zorder=2)
    bar = fig.colorbar(mesh, cax=fig.add_axes([0.067, 0.09, 0.561, 0.025]),
                       orientation="horizontal", ticks=bounds)
    bar.ax.tick_params(labelsize=9.5, pad=3)
    bar.outline.set_visible(False)
    bar.set_label("Distinct tracks per 1° square", labelpad=4)

    months = fig.add_axes([0.73, 0.177, 0.263, 0.75])
    months.set_title("Month of genesis", loc="left")
    months.barh(counts.index, counts, height=0.63, color=TEAL)
    months.set(ylim=(12.65, 0.35), xlim=(0, 505))
    months.set_yticks(counts.index, "Jan Feb Mar Apr May Jun Jul Aug Sep Oct Nov Dec".split())
    months.set_xticks([])
    months.spines[:].set_visible(False)
    for month, n in counts.items():
        months.text(n + 10, month, str(n), va="center", fontsize=10.5)
    months.text(0, -0.085, f"{len(starts):,} tracks in total", transform=months.transAxes, color=SLATE)
    return fig


def demo(run, winds):
    track = pd.read_csv(run / "tracks.csv", parse_dates=["valid_time"]).sort_values("valid_time")
    native = track.native_detection
    if len(track) != 49 or native.sum() != 9 or track.track_id.nunique() != 1:
        raise ValueError("Use the run from the synthetic example")
    with xr.open_dataset(winds) as ds:
        first = ds.sel(plev=85000, valid_time=track.valid_time.iloc[0],
                       lon=slice(80, 92), lat=slice(25, 13)).load()
    x, y, u, v = first.lon, first.lat, first.ua, first.va
    fig = plt.figure(figsize=(11, 4.5))
    ax = fig.add_axes([0.071, 0.175, 0.34, 0.70])
    ax.set_title("Initial winds at 850 hPa", loc="left")
    speed = np.hypot(u, v)
    fill = ax.contourf(x, y, speed, levels=np.arange(0, 17, 2),
                       cmap="BuGn", vmax=21)
    ax.quiver(x, y, u, v, scale=150, width=0.005, pivot="mid", color=INK,
              headlength=4, headaxislength=3.5, minlength=0.4)
    ax.scatter(track.lon.iloc[0], track.lat.iloc[0], s=58,
               edgecolors="white", linewidths=1.1, color=RED, zorder=3)
    degrees(ax, [82, 86, 90], [15, 19, 23])
    ax.set(xlim=(80.5, 91.5), ylim=(13.5, 24.5), aspect="equal")
    bar = fig.colorbar(fill, cax=fig.add_axes([0.098, 0.058, 0.235, 0.024]),
                       orientation="horizontal", ticks=[0, 4, 8, 12, 16])
    bar.ax.tick_params(pad=3, labelsize=9)
    bar.ax.text(1.07, 0.45, "m/s", va="center", transform=bar.ax.transAxes, color=SLATE)
    bar.outline.set_visible(False)

    ax = fig.add_axes([0.518, 0.175, 0.455, 0.70])
    ax.set_title("Longitude of the centre", loc="left")
    hours = (track.valid_time - track.valid_time.iloc[0]).dt.total_seconds() / 3600
    ax.set(xlim=(-1.3, 49.3), ylim=(81.7, 86.3), xlabel="Time from the first field (hours)")
    ax.xaxis.labelpad = 8
    ax.set_xticks(np.arange(0, 49, 6))
    ax.set_yticks(range(82, 87), [f"{v}°E" for v in range(82, 87)])
    ax.set_axisbelow(True)
    ax.grid(color=GRID, linewidth=0.7)
    ax.plot(hours, track.lon, color=TEAL, lw=1.2)
    for mask, size, colour, name in [(native, 60, RED, "Input times"),
                                     (~native, 14, TEAL, "Intermediate hours")]:
        ax.scatter(hours[mask], track.lon[mask], color=colour, s=size, edgecolor="white",
                   linewidth=0.65, label=name, zorder=3)
    ax.legend(loc="upper right", borderaxespad=0.9, handletextpad=0.4)
    return fig


def gulab(run):
    paths = pd.read_csv(run / "matched_forecast_tracks_6hourly.csv", parse_dates=["valid_time"])
    ref = pd.read_csv(run / "era5_reference_6hourly.csv", parse_dates=["valid_time"])
    ref = ref.sort_values("valid_time")
    if len(paths) != 566 or not ref.track_id.eq(57).all():
        raise ValueError("Expected the Gulab and Shaheen case with ERA5 track 57")
    fig = plt.figure(figsize=(11, 5.05))
    ax = land_map(fig, [0.072, 0.11, 0.91, 0.76], [51, 97, 14, 31.5],
                  range(55, 96, 5), [15, 20, 25, 30])
    ax.set_title("Gulab and Shaheen, 23 September to 4 October 2021", loc="left")
    # Keep separate pieces of each forecast separate at gaps and changes of identity.
    for _, group in paths.sort_values("valid_time").groupby(["source", "cycle", "plot_segment"]):
        ax.plot(group.lon, group.lat, color=TEAL, lw=1.15, alpha=0.63, zorder=4,
                marker=".", markersize=2.4)
    halo = [pe.withStroke(linewidth=4.3, foreground="white")]
    ax.plot(ref.era5_lon, ref.era5_lat, color=INK, lw=2.25, path_effects=halo, zorder=5)
    days = ref[ref.valid_time.dt.hour.eq(0)]
    ax.scatter(days.era5_lon, days.era5_lat, s=42, color=RED,
               edgecolors="white", linewidths=1, zorder=6)
    for day, label, offset in [(24, "24 Sep", (0, 20)), (27, "27 Sep", (0, -28)),
                               (30, "30 Sep", (0, -29)), (3, "3 Oct", (0, -28))]:
        p = days.loc[days.valid_time.dt.day.eq(day)].iloc[0]
        ax.annotate(label, (p.era5_lon, p.era5_lat), xytext=offset, textcoords="offset points",
                    va="center", ha="center", weight="bold", color=INK, zorder=8,
                    path_effects=[pe.withStroke(linewidth=3, foreground="white")],
                    arrowprops={"arrowstyle": "-", "color": INK, "shrinkB": 5})
    handles = [Line2D([], [], color=TEAL, lw=1.5, label="Forecast tracks"),
               Line2D([], [], color=INK, lw=2.25, label="ERA5 track"),
               Line2D([], [], color=RED, marker="o", linestyle="", label="ERA5 at 00 UTC")]
    ax.legend(handles=handles, loc="upper right", ncol=3, handlelength=1.8, columnspacing=1.5,
              frameon=True, facecolor="white", edgecolor="none", framealpha=0.94, borderpad=0.7)
    return fig


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("figure", choices=["demo", "era5", "gulab"])
    cli.add_argument("run", type=Path, help="Completed run directory")
    cli.add_argument("output", type=Path, help="Image path outside the run directory")
    cli.add_argument("--winds", type=Path, help="NetCDF input from make_winds.py for the demo")
    args = cli.parse_args()
    if args.output.resolve().is_relative_to(args.run.resolve()):
        cli.error("Save the figure outside the run directory")
    if args.figure == "demo" and not args.winds:
        cli.error("The demo needs --winds")
    verify(args.run)
    if args.figure == "demo":
        result = demo(args.run, args.winds)
    elif args.figure == "era5":
        result = catalogue(args.run)
    else:
        result = gulab(args.run)
    result.savefig(args.output, dpi=180, bbox_inches="tight", pad_inches=0.18)
    plt.close(result)
