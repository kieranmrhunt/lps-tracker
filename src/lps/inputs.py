"""Inspect and validate NetCDF fields before handing a single member to the tracker."""
from __future__ import annotations

import glob
import json
from collections.abc import Mapping
from contextlib import ExitStack
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

LEVELS = (850, 700, 500)
WIND = "wind-only-candidates"
FORECAST = "forecast"
_AXES = {
    "time": ("time", "valid_time", "validtime", "datetime"),
    "level": ("level", "lev", "plev", "pressure_level", "air_pressure",
              "isobaricinhpa", "isobaricinpa", "pressure"),
    "latitude": ("latitude", "lat"),
    "longitude": ("longitude", "lon"),
}
_NAMES = {
    "u": ("u", "ua", "uwnd", "u_component_of_wind", "eastward_wind"),
    "v": ("v", "va", "vwnd", "v_component_of_wind", "northward_wind"),
    "vo": ("vo", "vort", "vorticity", "relative_vorticity", "atmosphere_relative_vorticity"),
    "msl": ("msl", "mslp", "psl", "prmsl", "mean_sea_level_pressure", "air_pressure_at_mean_sea_level"),
    "u10": ("u10", "10u", "uas", "10m_u_component_of_wind", "u10m"),
    "v10": ("v10", "10v", "vas", "10m_v_component_of_wind", "v10m"),
    "precip": ("precip", "tp", "pr", "apcp", "precipitation", "total_precipitation",
               "precipitation_amount", "precipitation_flux", "lwe_thickness_of_precipitation_amount"),
}
_SURFACE = ("msl", "u10", "v10", "precip")
_STANDARD_UNITS = {"msl": "hPa", "vo": "10^-5 s^-1", "precip": "mm"}
_PRESSURE = {"pa": .01, "pascal": .01, "pascals": .01, "kpa": 10.,
             "hpa": 1., "hectopascal": 1., "hectopascals": 1.,
             "mb": 1., "mbar": 1., "millibar": 1., "millibars": 1.}
_SPEED = {"ms-1": 1., "m/s": 1., "msec-1": 1., "m.s-1": 1.,
          "km/h": 1 / 3.6, "kmh-1": 1 / 3.6, "kt": 1852 / 3600,
          "kts": 1852 / 3600, "knot": 1852 / 3600, "knots": 1852 / 3600}
_VORT = {"s-1": 1e5, "1/s": 1e5, "sec-1": 1e5, "10-5s-1": 1., "1e-5s-1": 1.}
_AMOUNT = {"m": 1000., "mm": 1., "kgm-2": 1., "kg/m2": 1.}
_RATE = {amount + suffix: factor * duration for amount, factor in _AMOUNT.items()
         for suffix, duration in {"/s": 3600, "s-1": 3600, "/h": 1, "h-1": 1,
                                  "/hr": 1, "hr-1": 1, "/day": 1 / 24, "d-1": 1 / 24}.items()}


def resolve_files(source=None, config=None) -> list[Path]:
    """Expand every path or pattern relative to the configuration directory."""
    if isinstance(source, xr.Dataset):
        return []
    config = config or {}
    if source is None:
        source = config.get("files")
    if isinstance(source, (str, Path)):
        source = [source]
    if not isinstance(source, (list, tuple)) or not source:
        raise ValueError("Supply a NetCDF path, glob, list of paths or xarray.Dataset")
    paths = set()
    for item in source:
        if not isinstance(item, (str, Path)) or not str(item).strip():
            raise ValueError("Each file entry must be a non-empty path or glob")
        pattern = Path(config.get("_base", ".")) / Path(item).expanduser()
        matches = [pattern] if pattern.is_file() else [
            Path(p) for p in glob.glob(str(pattern), recursive=True) if Path(p).is_file()
        ]
        if not matches:
            raise FileNotFoundError(f"No files matched {pattern}")
        paths.update(p.resolve() for p in matches)
    return sorted(paths)


def _unit_factor(units, factors):
    if not units:
        raise ValueError("missing units, supply units in the configuration")
    key = "".join(str(units).lower().split()).replace("**", "").replace("^", "").replace("−", "-")
    if key not in factors:
        raise ValueError(f"unsupported units {units!r}")
    return factors[key]


def _units(arrays, supplied, factors):
    """Don't allow combining different units or overriding contradictory metadata."""
    values = [a.attrs.get("units") for a in arrays]
    units = supplied or values[0]
    factor = _unit_factor(units, factors)
    for value in values:
        if _unit_factor(value or supplied, factors) != factor:
            raise ValueError(f"conflicting units {value!r} and {units!r}")
    return str(units), factor


def _identify(pool, aliases, preferred=None):
    if preferred is not None:
        if not isinstance(preferred, str) or preferred not in pool:
            raise ValueError(f"{preferred!r} was not found")
        return preferred
    names = [name for name in pool if name.lower() in aliases]
    if not names:
        names = [name for name, arrays in pool.items()
                 if str(arrays[0].attrs.get("standard_name", "")).lower() in aliases]
    if len(names) > 1:
        raise ValueError(f"ambiguous matches {sorted(names)}, specify a name in the configuration")
    return names[0] if names else None


def _grid_axis(coord, axis):
    if coord.ndim != 1 or coord.size < 3 or coord.dtype.kind not in "iuf":
        raise ValueError(f"{axis} needs a one-dimensional numeric coordinate with at least 3 points")
    suffix = "north" if axis == "latitude" else "east"
    units = str(coord.attrs.get("units", "")).lower().replace("_", "")
    if units and units not in {prefix + end for prefix in ("degree", "degrees")
                              for end in ("", suffix, suffix[0])}:
        raise ValueError(f"{axis} must be in degrees {suffix}, got {units!r}")
    values = coord.values
    ordered = np.sort(values)
    low, high = (-90, 90) if axis == "latitude" else (-180, 360)
    if not np.isfinite(ordered).all() or ordered[0] < low or ordered[-1] > high:
        raise ValueError(f"invalid {axis} values, expected finite degrees in [{low}, {high}]")
    spacing = np.diff(ordered.astype(float))
    if np.any(spacing == 0) or (axis == "longitude" and float(ordered[-1]) - float(ordered[0]) >= 360):
        raise ValueError(f"duplicate or overlapping {axis} coordinates")
    if not np.allclose(spacing, spacing[0], rtol=1e-3, atol=1e-6):
        raise ValueError(f"expected regular {axis} spacing, regrid before tracking")
    return ordered


def _timestamps(coord):
    index = coord.to_index() if coord.ndim else pd.Index(coord.values.reshape(1))
    if not isinstance(index, pd.DatetimeIndex):
        raise ValueError("use decoded Gregorian valid times in UTC, not numeric leads or model calendars")
    if index.tz is not None:
        index = index.tz_convert("UTC").tz_localize(None)
    if index.empty or index.hasnans or not index.equals(index.floor("h")):
        raise ValueError("valid times must be present and on whole UTC hours")
    return index.as_unit("ns").to_numpy()


def _utc(text, setting):
    """Parse a complete timestamp, avoiding pandas partial-string slicing."""
    if not isinstance(text, (str, date, np.datetime64)):
        raise ValueError(f"{setting} needs ISO timestamps in UTC")
    try:
        value = pd.to_datetime(text, format="ISO8601", utc=True)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"Invalid UTC timestamp {text!r} for {setting}") from exc
    if pd.isna(value):
        raise ValueError(f"Missing UTC timestamp for {setting}")
    return value.tz_localize(None)


def _selection(config, fields, variables, axes):
    """Validate selectors against the fields that contribute to this product."""
    labels = config.get("select", {})
    if not isinstance(labels, Mapping):
        raise ValueError("select must map each extra dimension to one coordinate label")
    for dim, value in labels.items():
        if not isinstance(dim, str) or not isinstance(value, (str, int, float, date, np.datetime64)):
            raise ValueError(f"select.{dim} needs one exact coordinate label")
        arrays = [a for spec in variables.values() if spec for a in fields[spec["name"]] if dim in a.dims]
        if not arrays:
            raise ValueError(f"Unknown select dimension {dim!r} on the selected variables")
        if dim in axes.values() or any(
                a.coords[key].dims == (dim,) for a in arrays for key in axes.values() if key in a.coords):
            raise ValueError(f"select cannot remove a required axis {dim!r}, choose an extra dimension")
    interval = None
    if "time_range" in config:
        dates = config["time_range"]
        if not isinstance(dates, (list, tuple)) or len(dates) != 2:
            raise ValueError("time_range needs [start, end] UTC timestamps")
        start, end = (_utc(value, "time_range") for value in dates)
        if start >= end or start.floor("h") != start or end.floor("h") != end:
            raise ValueError("time_range needs increasing endpoints on whole UTC hours")
        interval = start, end
    bounds = {}
    if "input_bounds" in config:
        box = config["input_bounds"]
        if not isinstance(box, (list, tuple)) or len(box) != 4:
            raise ValueError("input_bounds needs [west, east, south, north] in degrees")
        try:
            west, east, south, north = map(float, box)
        except (TypeError, ValueError) as exc:
            raise ValueError("input_bounds must be numeric") from exc
        if not (-180 <= west < east <= 360 and east - west <= 360 and -90 <= south < north <= 90):
            raise ValueError("input_bounds needs increasing, non-wrapping longitude and latitude limits")
        bounds = {"longitude": (west, east), "latitude": (south, north)}
    return labels, interval, bounds


def _choose(array, labels):
    for dim, label in labels.items():
        if dim not in array.dims:
            continue
        index = array.indexes.get(dim)
        if index is None or not index.is_unique:
            raise ValueError(f"select.{dim} requires a dimension coordinate with unique labels")
        if isinstance(index, pd.DatetimeIndex):
            label = _utc(label, f"select.{dim}")
            if index.tz is not None:
                label = label.tz_localize("UTC").tz_convert(index.tz)
        position = index.get_indexer([label])[0]
        if position == -1:
            raise ValueError(f"select.{dim} label {label!r} was not found")
        array = array.isel({dim: int(position)}, drop=True)
    return array


def _crop(array, coord, keep):
    """Use basic slices for contiguous ranges so NetCDF backends can read just the box."""
    if keep.all():
        return array
    positions = np.flatnonzero(keep)
    if len(positions) and positions[-1] - positions[0] + 1 == len(positions):
        positions = slice(int(positions[0]), int(positions[-1]) + 1)
    return array.isel({coord.dims[0]: positions})


def _part(array, axes, level_factor, grid, load, selection):
    """Select the required levels. During inspection read only the coordinate vectors."""
    labels, interval, bounds = selection
    array = _choose(array, labels)
    dims = list(axes)
    coords = {}
    source_dims = []
    for axis, name in axes.items():
        if name not in array.coords:
            raise ValueError(f"missing {axis} coordinate {name!r} on {array.name}")
        coord = array.coords[name]
        if coord.ndim > 1:
            raise ValueError(f"{axis} must be a one-dimensional rectilinear coordinate")
        source_dims.extend(coord.dims)
        if axis == "time":
            times = _timestamps(coord)
            if interval:
                keep = (times >= interval[0]) & (times <= interval[1])
                if not keep.any():
                    return None
                array = _crop(array, coord, keep)
                times = times[keep]
            coords[axis] = times
        elif axis == "level":
            if coord.dtype.kind not in "iuf":
                raise ValueError("pressure levels must be numeric")
            pressure = coord.values.astype(float).reshape(-1) * level_factor
            if not np.isfinite(pressure).all() or len(np.unique(pressure)) != pressure.size:
                raise ValueError("invalid or duplicate pressure levels")
            keep = np.isin(pressure, LEVELS)
            if not keep.any():
                return None
            array = _crop(array, coord, keep)
            coords[axis] = pressure[keep].astype(int)
        else:
            if axis in bounds:
                if coord.ndim != 1 or coord.dtype.kind not in "iuf":
                    raise ValueError(f"input_bounds requires a numeric, one-dimensional {axis} coordinate")
                low, high = bounds[axis]
                keep = (coord.values >= low) & (coord.values <= high)
                if keep.sum() < 3:
                    raise ValueError(f"input_bounds must retain at least 3 {axis} points")
                array = _crop(array, coord, keep)
                coord = array.coords[name]
            ordered = _grid_axis(coord, axis)
            if not np.array_equal(grid.setdefault(axis, ordered), ordered):
                raise ValueError(f"inconsistent {axis} grids across fields or files")
            coords[axis] = coord.values
    if len(set(source_dims)) != len(source_dims) or set(source_dims) != set(array.dims):
        extra = sorted(set(array.dims) - set(source_dims))
        raise ValueError(f"unexpected dimensions {extra} on {array.name}, select one member and cycle first")
    if array.dtype.kind not in "iuf":
        raise ValueError(f"{array.name} needs numeric values")
    if load:
        values = array.transpose(*source_dims).values.reshape(tuple(len(c) for c in coords.values()))
    else:
        dims = dims[:-2]
        coords = {key: coords[key] for key in dims}
        values = np.zeros(tuple(len(c) for c in coords.values()), dtype=np.int8)
    result = xr.DataArray(values, dims=dims, coords=coords)
    for axis in dims:
        if not result.indexes[axis].is_monotonic_increasing:
            result = result.sortby(axis)
    return result


def _assemble(parts, pressure_field):
    """Require every level at every time without xarray outer-join NaN padding."""
    frames = []
    for level in LEVELS if pressure_field else [None]:
        series = [part.sel(level=level, drop=True) if level is not None else part
                  for part in parts if level is None or level in part.level.values]
        if not series:
            raise ValueError(f"missing required pressure level {level} hPa")
        frame = xr.concat(series, dim="time", join="exact") if len(series) > 1 else series[0]
        if not frame.indexes["time"].is_unique:
            raise ValueError("duplicate valid times, check for overlapping files or cycles")
        if not frame.indexes["time"].is_monotonic_increasing:
            frame = frame.sortby("time")
        if frames and not frame.indexes["time"].equals(frames[0].indexes["time"]):
            raise ValueError(f"missing or inconsistent valid times at {level} hPa")
        frames.append(frame)
    if pressure_field:
        return xr.concat(frames, dim=pd.Index(LEVELS, name="level"), join="exact").transpose("time", "level", ...)
    return frames[0]


def _clock(index, expected):
    if len(index) < 2:
        raise ValueError("need at least two valid times to establish the native time step")
    hours = np.diff(index.to_numpy()).astype("timedelta64[h]").astype(int)
    step = int(hours[0]) if expected is None else expected
    if type(step) is not int or not 1 <= step <= 6:
        raise ValueError("native_step_hours must be an integer from 1 to 6, check for missing times")
    bad = np.flatnonzero(hours != step)
    if len(bad):
        i = bad[0]
        raise ValueError(f"missing or irregular valid times between {index[i]} and {index[i+1]}, expected {step} h")
    return step


def _precipitation(array, spec, step):
    """Convert end-stamped native intervals/rates to a running total in mm."""
    values = array.values
    if spec["kind"] == "cumulative":
        if not np.isfinite(values).all() or (values < 0).any() or (values[1:] < values[:-1]).any():
            raise ValueError("cumulative rain must be finite and non-decreasing without resets")
        return array
    if not np.isfinite(values[1:]).all() or (values[1:] < 0).any():
        raise ValueError("missing or negative precipitation interval, supply complete intervals")
    # The first interval ends at the start of our window and contributes no increment.
    increments = np.zeros_like(values, dtype=float)
    increments[1:] = values[1:] * (step if spec["kind"] == "rate" else 1)
    return array.copy(data=increments.cumsum(axis=0))


def _mappings(config):
    requested = config.get("coordinates", {})
    mapping = config.get("variables", {})
    if not isinstance(requested, Mapping) or not isinstance(mapping, Mapping):
        raise ValueError("coordinates and variables must be mappings")
    unknown = set(requested) - _AXES.keys()
    if unknown:
        raise ValueError(f"Unknown coordinates {sorted(unknown)}")
    mapping = dict(mapping)
    for alias, key in (("eastward_wind", "u"), ("northward_wind", "v")):
        if alias in mapping:
            if key in mapping:
                raise ValueError(f"Specify just one of {key} or {alias}")
            mapping[key] = mapping.pop(alias)
    unknown = set(mapping) - _NAMES.keys()
    if unknown:
        raise ValueError(f"Unknown variables {sorted(unknown)}")
    return requested, mapping


def _axes(coords, requested, errors):
    axes = {}
    for axis, aliases in _AXES.items():
        try:
            preferred = requested.get(axis)
            if axis == "time" and preferred is None and "valid_time" in coords and "time" in coords:
                if all(c.ndim == 0 for c in coords["time"]):
                    preferred = "valid_time"
            axes[axis] = _identify(coords, aliases, preferred)
            if not axes[axis]:
                errors.append(f"Missing {axis} coordinate, set coordinates.{axis} to its name")
        except ValueError as exc:
            errors.append(f"coordinates.{axis} {exc}")
    return axes


def _select(fields, mapping, product, errors, warnings):
    matches, issues = {}, {}
    for key, aliases in _NAMES.items():
        if key in mapping and mapping[key] is None:
            continue
        spec = mapping.get(key, {})
        if isinstance(spec, str):
            spec = {"name": spec}
        if not isinstance(spec, Mapping):
            raise ValueError(f"variables.{key} needs a name or a mapping")
        allowed = {"name", "units", "kind", "reset"} if key == "precip" else {"name", "units"}
        if extra := set(spec) - allowed:
            raise ValueError(f"Unknown settings for variables.{key} {sorted(extra)}")
        try:
            name = _identify(fields, aliases, spec.get("name"))
            if name:
                matches[key] = dict(spec, name=name)
            elif key in mapping:
                issues[key] = "is missing"
        except ValueError as exc:
            issues[key] = str(exc)
    automatic = product is None
    if product is None:
        product = FORECAST if all(k in matches or k in issues for k in _SURFACE) else WIND
    if product not in (WIND, FORECAST):
        errors.append(f"Unknown product {product!r}, use {WIND} or {FORECAST}")
    required = ["u", "v"]
    if product == FORECAST:
        required.extend(_SURFACE)
        if "vo" in matches or "vo" in issues:
            required.append("vo")
    elif product == WIND:
        for key in (*_SURFACE, "vo"):
            if key in mapping and key in issues:
                message = f"variables.{key} {issues[key]}"
                if automatic:
                    errors.append(message)
                else:
                    warnings.append(f"Ignored by wind-only tracking. {message}")
        if any(k in matches or k in issues for k in _SURFACE):
            warnings.append("Wind-only tracking ignores surface fields. Forecast also requires msl, u10, v10 and precip.")
    if "vo" not in required:
        warnings.append("Relative vorticity will be derived from the pressure-level winds.")
    variables, used = {}, {}
    for key in required:
        if key not in matches:
            errors.append(f"variables.{key} " + issues.get(key, "is missing"))
            continue
        name = matches[key]["name"]
        if name in used:
            errors.append(f"Cannot use {name!r} for both {used[name]} and {key}")
        used[name] = key
        variables[key] = matches[key]
    if product == FORECAST and "vo" not in required:
        variables["vo"] = None
    return product, variables


def _field_factor(key, arrays, spec):
    factors = {"msl": _PRESSURE, "vo": _VORT}.get(key, _SPEED)
    if key == "precip":
        spec.setdefault("units", str(arrays[0].attrs.get("units", "")))
        kind = spec.setdefault("kind", None)
        if kind not in ("interval", "rate", "cumulative"):
            raise ValueError("set kind to interval, rate or cumulative")
        if kind == "cumulative" and spec.setdefault("reset", None) != "never":
            raise ValueError("set reset: never for one uninterrupted accumulation, split resetting cycles first")
        factors = _RATE if kind == "rate" else _AMOUNT
    spec["units"], factor = _units(arrays, spec.get("units"), factors)
    return factor


def _check(datasets, paths, config, load):
    errors, warnings = [], []
    coords, fields = {}, {}
    for ds in datasets:
        for key in ds.coords:
            coords.setdefault(key, []).append(ds[key])
        for key in ds.data_vars:
            fields.setdefault(key, []).append(ds[key])
    inventory = {
        name: {"dimensions": list(arrays[0].dims), "units": str(arrays[0].attrs.get("units", "")),
               "standard_name": str(arrays[0].attrs.get("standard_name", "")), "files": len(arrays)}
        for name, arrays in fields.items()
    }
    requested, mapping = _mappings(config)
    axes = _axes(coords, requested, errors)
    product, variables = _select(fields, mapping, config.get("product"), errors, warnings)
    proposed = {key: value for key, value in config.items() if not key.startswith("_")}
    proposed.update(files=[str(p) for p in paths], coordinates=axes, variables=variables,
                    levels_hpa=list(LEVELS), product=product)
    if config.get("levels_hpa", list(LEVELS)) != list(LEVELS):
        errors.append(f"levels_hpa must be {list(LEVELS)}")
    level_factor, levels = None, []
    if axes.get("level"):
        name = axes["level"]
        hint = {"isobaricinhpa": "hPa", "isobaricinpa": "Pa"}.get(name.lower())
        try:
            proposed["level_units"], level_factor = _units(coords[name], config.get("level_units", hint), _PRESSURE)
            levels = sorted({float(v) * level_factor for c in coords[name] for v in c.values.flat
                             if np.isfinite(float(v))}, reverse=True)
        except (ValueError, TypeError) as exc:
            errors.append(f"level_units {exc}")
    grid, output, time = {}, {}, {}
    reference = None
    step = config.get("native_step_hours")
    try:
        selection = _selection(config, fields, variables, axes)
    except ValueError as exc:
        errors.append(str(exc))
        selection = None
    for key, spec in variables.items():
        if selection is None:
            break
        if spec is None:
            continue
        arrays = fields[spec["name"]]
        pressure_field = key not in _SURFACE
        try:
            factor = _field_factor(key, arrays, spec)
            selected = {axis: axes.get(axis) for axis in _AXES if pressure_field or axis != "level"}
            if not all(selected.values()) or (pressure_field and level_factor is None):
                continue
            parts = [_part(a, selected, level_factor, grid, load, selection) for a in arrays]
            parts = [p for p in parts if p is not None]
            interval = selection[1]
            if interval and not parts:
                raise ValueError("no data for the requested time_range")
            field = _assemble(parts, pressure_field)
            index = field.indexes["time"]
            if interval and (index[0], index[-1]) != interval:
                raise ValueError(f"missing exact time_range endpoints {interval[0]} and {interval[1]} UTC")
            if not time:
                time = {"start": index[0].isoformat(), "end": index[-1].isoformat(), "count": len(index)}
            step = _clock(index, step)
            proposed["native_step_hours"] = time["native_step_hours"] = step
            if reference is not None and not index.equals(reference):
                raise ValueError("valid times do not match the other fields")
            reference = index
            if load:
                if factor != 1.:
                    field = field * factor
                if key == "precip":
                    field = _precipitation(field, spec, step)
                elif np.isinf(field.values).any() or not np.isfinite(field.values).any(axis=(-2, -1)).all():
                    raise ValueError("infinite values or an entirely missing time/level frame")
            field.attrs["units"] = _STANDARD_UNITS.get(key, "m s-1")
            output[key] = field
        except ValueError as exc:
            errors.append(f"variables.{key} ({spec['name']}) {exc}")
    report = {"config": proposed, "files": proposed["files"], "variables": inventory,
              "coordinates": sorted(coords), "levels_hpa": levels, "time": time,
              "grid": {key: {"min": float(a[0]), "max": float(a[-1]), "count": len(a),
                             "step_degrees": float(a[1]) - float(a[0]), "output_order": "ascending"}
                       for key, a in grid.items()},
              "warnings": warnings, "errors": errors, "ready": not errors}
    if not load:
        return json.loads(json.dumps(report, default=str, allow_nan=False))
    if errors:
        raise ValueError("Invalid tracking inputs:\n- " + "\n- ".join(errors))
    result = xr.Dataset(output, attrs={"product": product, "native_step_hours": step})
    result.level.attrs["units"] = "hPa"
    result.latitude.attrs["units"] = "degrees_north"
    result.longitude.attrs["units"] = "degrees_east"
    return result


def _read(source, config, load):
    paths = resolve_files(source, config)
    with ExitStack() as stack:
        datasets = [stack.enter_context(xr.open_dataset(path)) for path in paths] or [source]
        return _check(datasets, paths, config or {}, load)


def inspect_inputs(source=None, config=None) -> dict:
    """Return a draft configuration and metadata checks without reading the weather arrays."""
    return _read(source, config, False)


def prepare(source=None, config=None) -> xr.Dataset:
    """Load one UTC sequence in canonical units, closing all files opened here."""
    return _read(source, config, True)
