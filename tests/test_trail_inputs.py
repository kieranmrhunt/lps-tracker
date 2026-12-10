"""Case-study clocks, sparse PP sampling and exact NetCDF node selection."""
from io import BytesIO
from pathlib import Path
import struct
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
import xarray as xr

from lps.trail_inputs import _records, _sample, prepare_winds

GULAB = "trailblazer-gulab-shaheen"
INIT = "20210902T0000Z"
ASNA = "asna-2024"
CYCLE = "20240824T0000Z"
KERALA = "kerala-2018"
LEVELS = [850, 700, 500]


def pp_record(time, level=850, stash=15201, packed=False, missing=False):
    """An unpacked PP field with a known planar solution on a staggered grid."""
    h = [0] * 45
    h[:6] = [time.year, time.month, time.day, time.hour, time.minute, time.second]
    h[12], h[15], h[17], h[18] = 11, 1, 63, 78
    h[20], h[21], h[25], h[38], h[41] = int(packed), 3, 8, 1, stash
    r = [0.] * 19
    r[6], r[10], r[13], r[14], r[15], r[16], r[17] = level, 90, -17, 1, 43, 1, -999
    grid = np.arange(-16, 47)[:, None] + np.arange(44, 122)[None, :] / 2
    if missing:
        grid[2, 2] = -999
    data = grid.astype(">f4").tobytes()
    header = struct.pack(">45i19f", *h, *r)
    marker = struct.pack(">i", len(data))
    return struct.pack(">i", 256) + header + struct.pack(">i", 256) + marker + data + marker


def wind_fields(times, packed=False):
    return b"".join(pp_record(t, level, stash, packed) for t in times
                    for level in LEVELS for stash in (15201, 15202))


class TrailInputTest(unittest.TestCase):
    def test_exact_node_ignores_missing_neighbor(self):
        record = pp_record(pd.Timestamp("2021-09-02"), missing=True)
        stream = BytesIO(record * 2)
        for f in _records(stream):
            out = _sample(stream, f, [-15, -14.5], [45, 45.5], False)
            self.assertEqual(out[0, 0], 7.5)
            self.assertTrue(np.isnan(out[1, 1]))
            with self.assertRaisesRegex(ValueError, "packing"):
                _sample(stream, f, [-15], [45], True)
            with self.assertRaisesRegex(ValueError, "outside"):
                _sample(stream, f, [-20], [10], False)
        with self.assertRaisesRegex(ValueError, "Truncated"):
            list(_records(BytesIO(record[:-4])))
        with self.assertRaisesRegex(ValueError, "length"):
            list(_records(BytesIO(record[:266])))

    def test_complete_gulab_unpacked_pp_inventory(self):
        times = pd.date_range("2021-09-02", periods=61, freq="6h")
        with TemporaryDirectory() as directory:
            paths = []
            for i in range(30):
                path = Path(directory) / f"{INIT}_umglaa_pb{i*12:03d}.pp"
                path.write_bytes(wind_fields(times[0 if i == 0 else 2*i+1:2*i+3]))
                paths.append(path)
            ds = prepare_winds(GULAB, "u-eb549", INIT, paths[::-1])
            self.assertEqual(ds.u.shape, (61, 3, 61, 76))
            self.assertTrue(ds.indexes["time"].equals(times))
            np.testing.assert_allclose(ds.v[:, :, 0, 0], 7.5)
            self.assertEqual(ds.attrs["native_step_hours"], 6)
            with self.assertRaisesRegex(ValueError, "30 PP files"):
                prepare_winds(GULAB, "u-eb549", INIT, paths[:-1])
            paths[-1].write_bytes(wind_fields(times[59:60]))
            with self.assertRaisesRegex(ValueError, "Incomplete inventory"):
                prepare_winds(GULAB, "u-eb549", INIT, paths)

    def test_short_asna_member_and_header_mismatch(self):
        def decode(payload, ny, nx, missing):
            # Test decoder integration without an optional Fortran dependency.
            return np.frombuffer(payload, dtype=">f4").reshape(ny, nx)

        times = pd.date_range("2024-08-24", periods=4, freq="3h")
        with TemporaryDirectory() as directory, patch.dict(
                sys.modules, {"mo_pack": SimpleNamespace(decompress_wgdos=decode)}):
            paths = []
            for i, t in enumerate(times):
                path = Path(directory) / f"prods_op_mogreps-g_20240824_00_18_{3*i:03d}.pp"
                path.write_bytes(wind_fields([t], packed=True))
                paths.append(path)
            ds = prepare_winds(ASNA, "mogreps-g-18", CYCLE, paths)
            self.assertEqual(ds.u.shape, (4, 3, 61, 76))
            self.assertTrue(ds.indexes["time"].equals(times))
            with self.assertRaisesRegex(ValueError, "67 PP files"):
                prepare_winds(ASNA, "mogreps-g-01", CYCLE, paths)
            paths[-1].write_bytes(wind_fields([times[1]], packed=True))
            with self.assertRaisesRegex(ValueError, "Unexpected PP valid time"):
                prepare_winds(ASNA, "mogreps-g-18", CYCLE, paths)

    def test_kerala_fieldsfile_adapter(self):
        times = pd.date_range("2018-08-13 06:00", periods=20, freq="6h")

        def read(path, read_data):
            self.assertFalse(read_data)
            time = times[int(Path(path).stem)]
            for level in LEVELS:
                for stash in (30201, 30202):
                    yield SimpleNamespace(lbuser=[0, 0, 0, stash], blev=level, lbtim=11,
                                          t1=time, bdx=1., bdy=1., bzy=4., bzx=49.,
                                          lbrow=31, lbnpt=51, data=np.full((31, 51), level / 100))

        with TemporaryDirectory() as directory, patch.dict(
                sys.modules, {"iris.fileformats._ff": SimpleNamespace(FF2PP=read)}):
            paths = [Path(directory) / f"{i:02d}.pp" for i in range(20)]
            for path in paths:
                path.touch()
            ds = prepare_winds(KERALA, "incompass_1p5km", "continuous", paths)
            self.assertEqual(ds.v.shape, (20, 3, 29, 49))
            np.testing.assert_allclose(ds.v.sel(level=700), 7)

    def test_monthly_netcdf_exact_nodes_missing_times_and_masks(self):
        times = pd.date_range("2018-08-13", periods=42, freq="3h")
        coords = {"valid_time": times, "pressure_level": LEVELS, "latitude": np.arange(36, 4, -1),
                  "longitude": np.arange(50, 100, .5)}
        values = np.zeros((42, 3, 32, 100), dtype=np.float32)
        values[:] = np.arange(len(times))[:, None, None, None]
        values[2, 0, 30, 2] = np.nan
        ds = xr.Dataset({k: (tuple(coords), values, {"units": "m s-1"}) for k in ("u", "v")}, coords=coords)
        with TemporaryDirectory() as directory:
            paths = [Path(directory) / f"{i}.nc" for i in range(2)]
            for path, subset in zip(paths, (slice(None, 18), slice(18, None))):
                ds.isel(valid_time=subset).to_netcdf(path, engine="scipy")
            out = prepare_winds(KERALA, "merra2", "continuous", paths)
            self.assertEqual(out.u.shape, (20, 3, 29, 49))
            self.assertTrue(np.isnan(out.u[0, 0, 0, 0]))
            np.testing.assert_array_equal(out.u[:, 1, 0, 0], np.arange(2, 41, 2))
            with self.assertRaisesRegex(ValueError, "Incomplete"):
                prepare_winds(KERALA, "merra2", "continuous", paths[:1])
            with self.assertRaisesRegex(ValueError, "distinct files"):
                prepare_winds(KERALA, "merra2", "continuous", paths * 2)

    def test_unknown_jobs_fail_before_io(self):
        for args in ((KERALA, "era5", CYCLE), (ASNA, "mogreps-g-45", CYCLE),
                     (GULAB, "u-eb549", "continuous"), (GULAB, "era5", "20210802T0000Z")):
            with self.subTest(args=args), self.assertRaises(ValueError):
                prepare_winds(*args, [])


if __name__ == "__main__":
    unittest.main()
