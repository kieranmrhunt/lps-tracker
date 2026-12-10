"""Prepare historical one-degree winds for an individual case-study job.

Adapted from trailblazer_tracking d551dfa, particularly pp.py, run.py,
asna_extract.py and kerala_2018.py. No directory discovery or persistent cache.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
import struct

import numpy as np
import pandas as pd
import xarray as xr

from .inputs import LEVELS, WIND, prepare, _units, _SPEED, _PRESSURE

_GULAB = "trailblazer-gulab-shaheen"
_KERALA = "kerala-2018"
_ASNA = "asna-2024"
_SUITES = ("u-eb549", "u-eb551", "u-eb553", "u-eb979")
_CONTROLS = ("era5", "jra55", "merra2")
_CYCLES = pd.date_range("2021-09-02", "2021-09-29", freq="3D").strftime("%Y%m%dT%H%MZ")
_MEMBERS = [f"mogreps-g-{number:02d}" for number in range(45)]


@dataclass(frozen=True)
class _Job:
    case: str
    source: str
    cycle: str
    times: pd.DatetimeIndex
    lat: np.ndarray
    lon: np.ndarray

    @property
    def model(self):
        return self.source not in (*_CONTROLS, "erainterim")


def _job(case, source, cycle):
    """Authoritative expected time windows, including the short Asna members."""
    lat = np.arange(-15, 46, dtype=np.float32)
    lon = np.arange(45, 121, dtype=np.float32)
    if case == _KERALA:
        if source not in (*_CONTROLS, "erainterim", "incompass_1p5km") or cycle != "continuous":
            raise ValueError("Kerala needs a continuous INCOMPASS or reanalysis job")
        lat = np.arange(6, 35, dtype=np.float32)
        lon = np.arange(51, 100, dtype=np.float32)
        times = pd.date_range("2018-08-13 06:00", "2018-08-18 00:00", freq="6h")
    elif case == _ASNA:
        if source not in (*_MEMBERS, "era5") or cycle != "20240824T0000Z":
            raise ValueError("Asna needs era5 or mogreps-g-00 through mogreps-g-44 at 20240824T0000Z")
        count = 67 if source == "era5" or source in _MEMBERS[:18] else 4
        times = pd.date_range("2024-08-24", periods=count, freq="3h")
    elif case == _GULAB:
        if source in _CONTROLS and cycle == "continuous":
            times = pd.date_range("2021-09-02", "2021-10-14", freq="6h")
        elif source in (*_CONTROLS, *_SUITES) and cycle in _CYCLES:
            times = pd.date_range(datetime.strptime(cycle, "%Y%m%dT%H%MZ"), periods=61, freq="6h")
        else:
            raise ValueError("Unknown Gulab–Shaheen source or cycle, see docs/trail-inputs.md")
    else:
        raise ValueError(f"Unknown case {case!r}")
    return _Job(case, source, cycle, times, lat, lon)


def _netcdf(paths, job):
    """Take exact nodes, cropping monthly pressure-level archives before loading."""
    pieces = []
    for path in paths:
        with xr.open_dataset(path) as ds:
            if job.model and ds.attrs.get("source", job.source) != job.source:
                raise ValueError(f"Wrong model cache for {job.source} in {path}")
            rename = {a: b for a, b in (("valid_time", "time"), ("pressure_level", "level"))
                      if a in ds.dims}
            ds = ds.rename(rename)
            if not {"u", "v"}.issubset(ds.data_vars) or not {
                    "time", "level", "latitude", "longitude"}.issubset(ds.indexes):
                raise ValueError(f"Expected u/v and indexed pressure, time and geographic axes in {path}")
            # The historical JRA-55 and model caches omit units on their hPa axis.
            _units([ds.level], "hPa", _PRESSURE)
            for component in ("u", "v"):
                _units([ds[component]], "m/s", _SPEED)
            available = job.times.intersection(ds.indexes["time"])
            if available.empty:
                raise ValueError(f"No times in the case window in {path}")
            try:
                piece = ds[["u", "v"]].sel(time=available, level=list(LEVELS),
                                            latitude=job.lat, longitude=job.lon)
            except (KeyError, pd.errors.InvalidIndexError) as exc:
                raise ValueError(f"Missing or duplicate timestamps, pressure levels or grid nodes in {path}") from exc
            pieces.append(piece.reset_coords(drop=True).load())
    data = xr.concat(pieces, dim="time", join="exact").sortby("time")
    if not data.indexes["time"].equals(job.times):
        raise ValueError(f"Incomplete or overlapping time coverage, expected {len(job.times)} frames")
    return data


@dataclass(frozen=True)
class _Record:
    integers: tuple
    reals: tuple
    offset: int
    size: int


def _records(stream):
    """Seek past payloads, verifying the big-endian Fortran record markers."""
    while marker := stream.read(4):
        if marker != struct.pack(">i", 256):
            raise ValueError(f"Invalid PP header marker at byte {stream.tell() - len(marker)}")
        header = stream.read(256)
        if len(header) != 256 or stream.read(4) != marker:
            raise ValueError("Truncated PP header")
        length = stream.read(4)
        if len(length) != 4 or (size := struct.unpack(">i", length)[0]) <= 0:
            raise ValueError("Invalid PP data record length")
        offset = stream.tell()
        stream.seek(size, 1)
        if stream.read(4) != length:
            raise ValueError("Truncated PP data")
        end = stream.tell()
        yield _Record(struct.unpack(">45i", header[:180]), struct.unpack(">19f", header[180:]),
                      offset, size)
        # Sampling can reposition the stream while the iterator is suspended.
        stream.seek(end)


def _sample(stream, record, lat, lon, packed):
    """Sample each component on its native staggered grid, preserving exact nodes."""
    h, r = record.integers, record.reals
    ny, nx = h[17:19]
    if (h[20] != int(packed) or h[19] != 0 or h[21] != 3 or h[15] != 1
            or h[24] != 0 or h[25] != 8 or h[38] != 1 or h[12] != 11
            or not np.isclose(r[10], 90) or not np.isclose(r[11], 0)
            or r[14] <= 0 or r[16] <= 0 or (not packed and record.size != ny * nx * 4)):
        raise ValueError("Unsupported PP packing, grid or time convention")
    yf = (np.asarray(lat, dtype=float) - (r[13] + r[14])) / r[14]
    xf = (np.asarray(lon, dtype=float) - (r[15] + r[16])) / r[16]
    yi, xi = np.floor(yf).astype(int), np.floor(xf).astype(int)
    if np.any(yi < 0) or np.any(yi+1 >= ny) or np.any(xi < 0) or np.any(xi+1 >= nx):
        raise ValueError("Target outside PP interpolation support")
    if packed:
        try:
            import mo_pack
        except ImportError as exc:
            raise ImportError("Asna PP extraction needs mo_pack with WGDOS support") from exc
        stream.seek(record.offset)
        payload = stream.read(record.size)
        if len(payload) != record.size:
            raise ValueError("Truncated WGDOS payload")
        grid = mo_pack.decompress_wgdos(payload, ny, nx, r[17])
    wy, wx = yf - yi, xf - xi
    x0, x1 = int(xi.min()), int(xi.max() + 2)
    rows = {}
    for y in np.unique(np.r_[yi, yi + 1]):
        if packed:
            values = grid[y, x0:x1].astype(float)
        else:
            stream.seek(record.offset + (int(y) * nx + x0) * 4)
            raw = stream.read((x1 - x0) * 4)
            if len(raw) != (x1 - x0) * 4:
                raise ValueError("Truncated PP row")
            values = np.frombuffer(raw, dtype=">f4").astype(np.float32)
        values[(values == r[17]) | (np.abs(values) > 1e10)] = np.nan
        left, right = values[xi - x0], values[xi - x0 + 1]
        rows[int(y)] = np.where(wx == 0, left, left * (1 - wx) + right * wx)
    return np.asarray([rows[int(y)] if w == 0 else rows[int(y)] * (1 - w) + rows[int(y + 1)] * w
                       for y, w in zip(yi, wy)], dtype=np.float32)


def _serial_pp(paths, job):
    packed = job.case == _ASNA
    if packed:
        prefix = f"prods_op_mogreps-g_20240824_00_{job.source[-2:]}_"
        expected = {f"{prefix}{3*i:03d}.pp": time for i, time in enumerate(job.times)}
    else:
        expected = {f"{job.cycle}_umglaa_pb{lead:03d}.pp": None for lead in range(0, 360, 12)}
    if len(paths) != len(expected) or {p.name for p in paths} != set(expected):
        raise ValueError(f"Expected {len(expected)} PP files for {job.source} {job.cycle}, check names and leads")
    values = {}
    for path in paths:
        count = 0
        with path.open("rb") as stream:
            for record in _records(stream):
                stash, level = record.integers[41], record.reals[6]
                if stash not in (15201, 15202) or level not in LEVELS:
                    continue
                time = pd.Timestamp(datetime(*record.integers[:6]))
                if time not in job.times or (packed and time != expected[path.name]):
                    raise ValueError(f"Unexpected PP valid time {time} in {path}")
                key = time, int(level), "u" if stash == 15201 else "v"
                sample = _sample(stream, record, job.lat, job.lon, packed)
                if key in values and (packed or not np.array_equal(values[key], sample, equal_nan=True)):
                    raise ValueError(f"Duplicate or conflicting PP wind {key}")
                values[key] = sample
                count += 1
        if (packed and count != 6) or not count:
            raise ValueError(f"Unexpected wind field count {count} in {path}")
    return values


def _incompass(paths, job):
    """INCOMPASS .pp files are WGDOS-packed UM FieldsFiles, not serial PP."""
    if len(paths) != len(job.times):
        raise ValueError("Expected 20 six-hourly INCOMPASS pf chunks")
    try:
        from iris.fileformats._ff import FF2PP
    except ImportError as exc:
        raise ImportError("INCOMPASS FieldsFile extraction needs SciTools Iris with FF2PP and mo_pack") from exc
    from scipy.ndimage import map_coordinates

    values = {}
    for path in paths:
        count = 0
        for field in FF2PP(str(path), read_data=False):
            stash, level = field.lbuser[3], int(round(field.blev))
            if stash not in (30201, 30202) or level not in LEVELS or int(field.lbtim) != 11:
                continue
            t = field.t1
            time = pd.Timestamp(t.year, t.month, t.day, t.hour, t.minute, t.second)
            if time not in job.times:
                continue
            if field.bdx <= 0 or field.bdy <= 0:
                raise ValueError(f"Nonregular wind grid in {path}")
            yi = (job.lat - (field.bzy + field.bdy)) / field.bdy
            xi = (job.lon - (field.bzx + field.bdx)) / field.bdx
            if min(yi) < 0 or max(yi) >= field.lbrow - 1 or min(xi) < 0 or max(xi) >= field.lbnpt - 1:
                raise ValueError(f"Outside INCOMPASS grid support in {path}")
            data = np.ma.filled(np.ma.asarray(field.data), np.nan).astype(np.float32)
            if data.shape != (field.lbrow, field.lbnpt):
                raise ValueError(f"Unexpected decoded wind shape {data.shape}")
            key = time, level, "u" if stash == 30201 else "v"
            if key in values:
                raise ValueError(f"Duplicate wind field {key}")
            yy, xx = np.meshgrid(yi, xi, indexing="ij")
            values[key] = map_coordinates(data, [yy, xx], order=1, mode="nearest").astype(np.float32)
            count += 1
        if count != 6:
            raise ValueError(f"Expected six INCOMPASS wind fields in {path}, found {count}")
    return values


def _model_dataset(values, job):
    dims = ("time", "level", "latitude", "longitude")
    data = {}
    for component in ("u", "v"):
        try:
            winds = np.stack([[values[t, level, component] for level in LEVELS] for t in job.times])
        except KeyError as exc:
            raise ValueError(f"Incomplete inventory, missing wind {exc}") from exc
        data[component] = (dims, winds, {"units": "m s-1"})
    return xr.Dataset(data, coords=dict(zip(dims, (job.times, list(LEVELS), job.lat, job.lon))))


def prepare_winds(case: str, source: str, cycle: str, files: list[Path]) -> xr.Dataset:
    """Read one complete case-study job from specific files, with no cache writes."""
    job = _job(case, source, cycle)
    paths = sorted(Path(p) for p in files)
    if not paths or len({p.resolve() for p in paths}) != len(paths):
        raise ValueError("Supply distinct files for one complete job")
    for path in paths:
        if not path.is_file():
            raise FileNotFoundError(path)
    if all(path.suffix.lower() in (".nc", ".nc4", ".netcdf") for path in paths):
        data = _netcdf(paths, job)
        decoder = "exact NetCDF nodes"
    elif job.model and all(path.suffix.lower() == ".pp" for path in paths):
        read = _incompass if case == _KERALA else _serial_pp
        data = _model_dataset(read(paths, job), job)
        decoder = {_GULAB: "unpacked PP", _ASNA: "WGDOS PP", _KERALA: "Iris FF2PP"}[case]
    else:
        raise ValueError("Use NetCDF files or one complete set of model PP files")
    data = prepare(data, {"level_units": "hPa", "product": WIND})
    if case == _ASNA or (case == _KERALA and job.model):
        for name in ("u", "v"):
            values = data[name].values
            if not np.isfinite(values).all() or (job.model and np.max(np.abs(values)) > 150):
                raise ValueError(f"Invalid sampled {name} winds in {source}")
    data.attrs.update(source=source, cycle=cycle, case=case, decoder=decoder)
    return data
