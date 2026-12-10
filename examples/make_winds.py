"""Generate a small artificial westward-moving vortex. No weather archive needed."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr


def example():
    lat = np.arange(36, -5, -1, dtype=np.float32)
    lon = np.arange(55, 111, dtype=np.float32)
    # Label the levels in Pa and deliberately reverse their order.
    data = xr.Dataset(coords={
        "valid_time": pd.date_range("2000-07-01", periods=9, freq="6h"),
        "plev": ("plev", [50000, 70000, 85000], {"units": "Pa"}),
        "lat": ("lat", lat, {"units": "degrees_north"}),
        "lon": ("lon", lon, {"units": "degrees_east"}),
    })
    x = lon[None, None, :] - np.linspace(86, 82, 9)[:, None, None]
    y = lat[None, :, None] - 19
    amplitude = 12 * np.exp(-(x*x + y*y) / 8)
    for name, wind in (("ua", -y * amplitude), ("va", x * amplitude)):
        data[name] = (("valid_time", "plev", "lat", "lon"),
                      np.repeat(wind[:, None].astype("float32"), 3, axis=1), {"units": "m s-1"})
    return data


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    with args.output.open("xb") as stream:
        stream.write(bytes(example().to_netcdf(engine="scipy")))
