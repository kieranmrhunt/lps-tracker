"""Public file and in-memory interfaces for one independent analysis or forecast."""
from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path

import pandas as pd
import xarray as xr
import yaml

from . import inputs
from .parameters import load_parameters
from .records import dataset_inventory, finish, inventory, save
from .wind import DEFAULT_DOMAIN, check_domain, track_winds

RECIPES = {
    "era5-v5.6": "ERA5 detection, linking, classification, 1940–2025 release and provisional September 2026 extension",
    "tigge-v5.6": "Retained TIGGE GRIB member or full cycle with archived forecast checks",
    "trailblazer-gulab-shaheen": "2021 Gulab–Shaheen, six-hourly winds and ERA5 association",
    "kerala-2018": "2018 Kerala, INCOMPASS and controls with branch-aware selection",
    "asna-2024": "2024 Asna, three-hourly MOGREPS-G and IMD/ERA5 association",
}
_INPUT_KEYS = {"files", "coordinates", "variables", "level_units", "levels_hpa", "native_step_hours",
               "product", "domain", "cycle", "member", "role", "select", "time_range", "input_bounds"}


class _Loader(yaml.SafeLoader):
    def construct_mapping(self, node, deep=False):
        names = [self.construct_object(key, deep=False) for key, _ in node.value]
        if not all(isinstance(key, str) for key in names) or len(names) != len(set(names)):
            raise ValueError("Configuration keys must be unique strings")
        return super().construct_mapping(node, deep)


def _read(config):
    base = Path.cwd()
    if isinstance(config, (str, Path)):
        file = Path(config).expanduser().resolve()
        base = file.parent
        config = yaml.load(file.read_text(encoding="utf-8"), Loader=_Loader)
    if not isinstance(config, Mapping) or any(not isinstance(k, str) or k.startswith("_") for k in config):
        raise ValueError("Supply a YAML/JSON mapping with named settings")
    return dict(config, _base=base)


def _resolve(source, config):
    if (isinstance(source, Mapping) and not isinstance(source, xr.Dataset)) or (
            isinstance(source, (str, Path)) and Path(source).suffix.lower() in {".yml", ".yaml", ".json"}):
        if config is not None:
            raise ValueError("Supply one configuration")
        config, source = source, None
    cfg = _read({} if config is None else config)
    extra = set(cfg) - _INPUT_KEYS - {"_base"}
    if extra:
        raise ValueError("Unknown tracking settings: " + ", ".join(sorted(extra)))
    if source is not None and cfg.get("files"):
        raise ValueError("Specify either source data or files in the configuration")
    return source, cfg


def _plan(source, cfg):
    report = inputs.inspect_inputs(source, cfg)
    forecast = report["config"]["product"] == inputs.FORECAST
    if forecast:
        for key in ("member", "role"):
            if key in cfg and (not isinstance(cfg[key], str) or not cfg[key].strip()):
                report["errors"].append(f"{key} must be a non-empty string")
        if "cycle" in cfg and report["time"].get("start"):
            try:
                from .forecast import _leads
                start = pd.Timestamp(report["time"]["start"])
                if isinstance(cfg["cycle"], (int, float)) or cfg["cycle"] is None:
                    raise ValueError("Quote the cycle as an ISO time or YYYYMMDDHH")
                _leads(xr.Dataset(coords={"time": pd.date_range(start, periods=2, freq="h")}), cfg["cycle"], None)
            except (TypeError, ValueError, OverflowError) as exc:
                report["errors"].append(f"Invalid forecast cycle. {exc}")
    if forecast and "domain" in cfg:
        report["errors"].append("The forecast release domain is fixed. Remove domain or use wind-only-candidates")
    if not forecast and any(k in cfg for k in ("member", "role", "cycle")):
        report["errors"].append("member, role and cycle apply to the forecast product only")
    domain = [65., 100., 0., 32.] if forecast else cfg.get("domain", DEFAULT_DOMAIN)
    w, e, s, n = check_domain(domain)
    grid = report["grid"]
    if {"longitude", "latitude"} <= grid.keys():
        lon, lat = grid["longitude"], grid["latitude"]
        if lon["max"] < w or lon["min"] > e or lat["max"] < s or lat["min"] > n:
            report["errors"].append(f"Grid misses {domain}. Check longitudes and the tracking domain")
        elif lon["min"] > w or lon["max"] < e or lat["min"] > s or lat["max"] < n:
            report["warnings"].append("Grid covers only part of the tracking domain. Interpret edges cautiously.")
        clock = report["time"]
        if clock.get("count") and clock.get("native_step_hours"):
            hours = (clock["count"] - 1) * clock["native_step_hours"] + 1
            report["hourly_frames"] = hours
            report["hourly_wind_and_vorticity_bytes"] = hours * lon["count"] * lat["count"] * 9 * 4
            if forecast and hours < 18:
                report["warnings"].append("Fewer than 18 hours. No forecast track can pass the support gate.")
            if hours < 25 and not forecast:
                report["warnings"].append("Fewer than 24 elapsed hours. No wind-only track can pass the support gate.")
    report["domain"] = list(domain)
    report["ready"] = not report["errors"]
    return report


def plan(source=None, config=None):
    """Read metadata and show the proposed mapping, domain, warnings and blocking errors."""
    return _plan(*_resolve(source, config))


inspect_inputs = plan


def write_tables(out, result):
    for name, frame in [("candidates", result.candidates), ("linked_candidates", result.accepted),
                        ("rejected", result.rejected)]:
        frame.to_csv(out / f"{name}.csv.gz", index=False, compression={"method": "gzip", "mtime": 0})


def write_winds(out, result, *, historical=False):
    write_tables(out, result)
    result.tracks.to_csv(out / "tracks.csv", index=False)
    native = result.tracks[result.tracks.native_output_time]
    step = result.summary["native_step_hours"]
    native.to_csv(out / (f"tracks_{step}hourly.csv" if historical else "tracks_native.csv"), index=False)
    save(out / "parameters.json", result.parameters)
    save(out / "summary.json", result.summary)


def _write_forecast(out, result, cfg, data):
    from .forecast import _leads
    write_tables(out, result)
    save(out / "forecast.json", result.tracks)
    save(out / "parameters.json", load_parameters())
    cycle, _ = _leads(data, cfg.get("cycle"), None)
    columns = ["track_id", "member", "role", "valid_time", "lead_hours", "lon", "lat",
               "max_vort_smoothed", "pressure_deficit_hpa", "min_mslp", "imd_category", "position_source"]
    rows = [[t["id"], t["member"], t["role"], cycle + pd.Timedelta(hours=point[0]),
             *point[:-1], "observed" if point[-1] == "o" else "interpolated"]
            for t in result.tracks for point in t["points"]]
    pd.DataFrame(rows, columns=columns).to_csv(out / "tracks.csv", index=False)
    summary = {"tracks": len(result.tracks), "track_hours": len(rows),
               "candidate_count": result.detector_candidates, "linker_summary": result.linker_summary,
               "cycle": cycle, "motion_rejections": result.motion_rejections}
    save(out / "summary.json", summary)
    return summary


def _destination(output):
    path = Path(output).expanduser().absolute()
    if path.exists() or path.is_symlink():
        raise FileExistsError(f"Output already exists: {path}. Choose a new run directory")
    return path


def track(source=None, config=None, *, output=None):
    """Track a dataset, file(s), mapping or YAML path. Optionally save an immutable run."""
    out = _destination(output) if output is not None else None
    source, cfg = _resolve(source, config)
    report = _plan(source, cfg)
    if report["errors"]:
        raise ValueError("Invalid tracking inputs:\n- " + "\n- ".join(report["errors"]))
    paths = [Path(p) for p in report["files"]]
    before = [(p.stat().st_size, p.stat().st_mtime_ns) for p in paths]
    data = inputs.prepare(paths or source, cfg)
    forecast = data.attrs["product"] == inputs.FORECAST
    if forecast:
        from .forecast import track_member
        result = track_member(data, **{k: cfg[k] for k in ("cycle", "member", "role") if k in cfg})
    else:
        result = track_winds(data, domain=cfg.get("domain"))
    if out is not None:
        evidence = inventory(paths) if paths else dataset_inventory(data)
        if [(p.stat().st_size, p.stat().st_mtime_ns) for p in paths] != before:
            raise RuntimeError("Input files changed during execution. Discarding the result")
        out.mkdir(mode=0o700, parents=True, exist_ok=False)
        save(out / "plan.json", report)
        if forecast:
            summary = _write_forecast(out, result, cfg, data)
        else:
            write_winds(out, result)
            summary = result.summary
        finish(out, data.attrs["product"], dict(report["config"], _base=cfg["_base"]),
               {"inputs": evidence, "in_memory": not paths, "summary": summary})
    return result


def reproduce(recipe, inputs, *, output):
    """Replay a pinned historical recipe. Configuration paths are relative to the YAML file."""
    if recipe not in RECIPES:
        raise ValueError(f"Unknown recipe {recipe!r}. Use lps recipes")
    cfg = _read(inputs)
    if cfg.get("recipe", recipe) != recipe:
        raise ValueError("Configured recipe and requested recipe disagree")
    cfg["recipe"] = recipe
    out = _destination(output)
    if recipe == "era5-v5.6":
        from .era5 import reproduce as replay
    elif recipe == "tigge-v5.6":
        from .forecast import reproduce as replay
    else:
        from .trailblazer import reproduce as replay
    result = replay(cfg, out)
    return finish(out, recipe, cfg, result)
