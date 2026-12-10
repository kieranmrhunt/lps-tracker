"""Frozen wind-only experiments. New datasets should use the general tracking interface."""
from __future__ import annotations

from importlib.resources import files
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from . import _asna, _gulab, _kerala
from .api import write_winds
from ._fingerprints import CANDIDATE_KEY, TRACK_KEY, positions
from .inputs import resolve_files
from .parameters import parameter_sha256
from .records import inventory, save
from .wind import KERALA_METHOD, METHOD, track_winds

KERALA, ASNA, GULAB = "kerala-2018", "asna-2024", "trailblazer-gulab-shaheen"
_DEFAULT = {KERALA: ("incompass_1p5km", "continuous"), ASNA: ("mogreps-g-00", _asna.CYCLE),
            GULAB: ("u-eb549", "20210923T0000Z")}


def reference(case):
    raw = files("lps").joinpath("resources/trailblazer.json").read_bytes()
    if hashlib.sha256(raw).hexdigest() != "05d7ada71d92fb3a20df91cce979eadb4c5d4e804921b01b8867bc476458cf70":
        raise ValueError("The case reference inventory differs from the archived fingerprint")
    if parameter_sha256() != "361bd54413215a674fbf77c7701f6ddff3dd3ba321d66b0d0de5dbc8a809cb8d":
        raise ValueError("The case parameters differ from the archived method")
    return json.loads(raw)[case]


def _path(cfg, key):
    if not cfg.get(key):
        raise ValueError(f"Set {key} to the local input path")
    return (cfg["_base"] / Path(cfg[key]).expanduser()).resolve()


def _cached(archive, case, source, cycle):
    if case == KERALA and source == _kerala.MODEL:
        return archive / "cache" / "model_winds_1degree.nc"
    if case == ASNA:
        return archive / "inputs" / f"{source}.nc"
    return archive / "inputs" / source / f"{cycle}.nc"


def _check(actual, expected, description):
    if actual != expected:
        raise ValueError(f"Archived {description} mismatch. Expected {expected}, got {actual}")


def _job(case, name, cfg, out, inputs, expected):
    source, cycle = name.split("/")
    if inputs is None:
        inputs = _cached(_path(cfg, "archive"), case, source, cycle)
    paths = resolve_files(inputs, cfg)
    from .trail_inputs import prepare_winds
    ds = prepare_winds(case, source, cycle, paths)
    result = track_winds(ds, source=source, cycle=cycle, historical=True,
                         method=KERALA_METHOD if case == KERALA else METHOD,
                         partition_precision="float64" if case == KERALA else "float32")
    actual = {"candidates": positions(result.candidates, CANDIDATE_KEY),
              "tracks": positions(result.tracks, TRACK_KEY)}
    _check(actual, expected, f"candidate and hourly centres for {name}")
    out.mkdir(mode=0o700, parents=True, exist_ok=False)
    write_winds(out, result, historical=True)
    return {"job": name, "inputs": inventory(paths), "positions": actual,
            "candidates": len(result.candidates), "track_hours": len(result.tracks)}


def _match(case, archive, out, cfg, ref):
    if case == KERALA:
        obs = _path(cfg, "observations") if "observations" in cfg else archive / "imd_observed_track.csv"
        paths = [obs, *(archive / "runs" / name / "linked_candidates.csv.gz" for name in ref["jobs"])]
        chosen, *_ = _kerala.select_case(archive, out, obs)
    elif case == GULAB:
        paths = [archive / p for p in ("all_tracks_6hourly.csv", "gulab_shaheen_ibtracs.csv", "run_summary.csv")]
        chosen, era, references, audit, availability, sensitivity = _gulab.load_and_select(archive)
        for name, table in [("matched_forecast_tracks_6hourly", chosen), ("era5_reference_6hourly", era),
                            ("reanalysis_references_6hourly", references), ("association_audit", audit),
                            ("availability", availability), ("threshold_sensitivity", sensitivity)]:
            table.to_csv(out / f"{name}.csv", index=False)
        save(out / "association.json", _gulab.CONFIG)
    else:
        ibtracs = _path(cfg, "ibtracs")
        paths = [_asna.original(archive), ibtracs]
        data, reference_data, era, provenance = _asna.load_reference(archive, ibtracs)
        paired, chosen = _asna.select(data, reference_data, _asna.BASE)
        chosen = chosen.drop(columns=["step_speed_ms", "step_exceeds_20ms"], errors="ignore")
        chosen["member"] = chosen.member.astype(int)
        chosen.to_csv(out / "asna_tracks_3hourly.csv", index=False)
        reference_data.to_csv(out / "asna_reference_3hourly.csv", index=False)
        era.to_csv(out / "asna_era5_reference_3hourly.csv", index=False)
        keys = ["track_uid", "valid_time"]
        paired["selected"] = pd.MultiIndex.from_frame(paired[keys]).isin(pd.MultiIndex.from_frame(chosen[keys]))
        paired.to_csv(out / "native_candidate_audit.csv", index=False)
        save(out / "association.json", {"rules": _asna.BASE, "reference": provenance})
    fingerprint = positions(chosen, ref["match_keys"])
    _check(fingerprint, ref["match"], "selected case identities, times and centres")
    return {"matched_positions": len(chosen), "positions": fingerprint, "inputs": inventory(paths)}


def _collect(case, archive, out, cfg, ref):
    """Verify individual job files before rebuilding the native-position table."""
    if case == KERALA:
        return
    frames, jobs, paths = [], [], []
    for name in ref["jobs"]:
        source, cycle = name.split("/")
        jobs.append({"source": source, "cycle": cycle})
        step = 3 if case == ASNA else 6
        path = archive / "runs" / name / "tracks.csv"
        paths.append(path)
        try:
            frame = pd.read_csv(path, float_precision="round_trip", low_memory=False)
        except pd.errors.EmptyDataError:
            # Original runs used a single blank line for zero-track jobs.
            frame = pd.DataFrame()
        _check(positions(frame, TRACK_KEY), ref["jobs"][name]["tracks"], f"hourly centres for {name}")
        if not frame.empty:
            frame = frame.loc[frame.native_output_time].copy()
        if frame.empty:
            continue
        frame["track_uid"] = name.replace("/", ":") + ":" + frame.track_id.astype(str)
        if case == ASNA:
            frame["member"] = np.nan if source == "era5" else int(source[-2:])
        else:
            frame["cycle"] = cycle
        frames.append(frame)
    data = pd.concat(frames, ignore_index=True).sort_values(["source", "track_uid", "valid_time"])
    data.to_csv(out / f"all_tracks_{step}hourly.csv", index=False)
    if case == GULAB:
        pd.DataFrame(jobs).to_csv(out / "run_summary.csv", index=False)
        source_path = _path(cfg, "best_track") if "best_track" in cfg else _path(cfg, "archive") / "gulab_shaheen_ibtracs.csv"
        (out / "gulab_shaheen_ibtracs.csv").write_bytes(source_path.read_bytes())
        paths.append(source_path)
    return inventory(paths)


def reproduce(cfg, output):
    case = cfg["recipe"]
    stage = cfg.get("stage", "track")
    if stage not in ("track", "match", "collect", "full"):
        raise ValueError("Choose stage track, match, collect or full")
    if case == KERALA and stage == "collect":
        raise ValueError("Use stage match to read the five individual Kerala jobs")
    extra = set(cfg) - {"_base", "archive", "stage", "recipe"}
    if stage == "track":
        extra -= {"source", "cycle", "winds"}
    elif case == KERALA:
        extra.discard("observations")
    elif case == ASNA:
        extra.discard("ibtracs")
    elif stage in ("collect", "full"):
        extra.discard("best_track")
    if stage == "full":
        extra.discard("jobs")
    if extra:
        raise ValueError(f"Unknown inputs for {case} {stage}: {sorted(extra)}")
    ref = reference(case)
    if stage == "track":
        source, cycle = _DEFAULT[case]
        name = f"{cfg.get('source', source)}/{cfg.get('cycle', cycle)}"
        if name not in ref["jobs"]:
            raise ValueError(f"Unknown job {name} for {case}")
        result = _job(case, name, cfg, output, cfg.get("winds"), ref["jobs"][name])
    else:
        output.mkdir(mode=0o700, parents=True, exist_ok=False)
        if stage == "match":
            result = _match(case, _path(cfg, "archive"), output, cfg, ref)
        elif stage == "collect":
            sources = _collect(case, _path(cfg, "archive"), output, cfg, ref)
            result = dict(_match(case, output, output, cfg, ref), run_inputs=sources)
        else:
            overrides = cfg.get("jobs", {})
            if not isinstance(overrides, dict) or not set(overrides) <= set(ref["jobs"]):
                raise ValueError("jobs must map known source/cycle names to local input files")
            jobs = {}
            for name, expected in ref["jobs"].items():
                jobs[name] = _job(case, name, cfg, output / "runs" / name, overrides.get(name), expected)
            _collect(case, output, output, cfg, ref)
            if case == KERALA and "observations" not in cfg:
                cfg = dict(cfg, observations=_path(cfg, "archive") / "imd_observed_track.csv")
            result = dict(_match(case, output, output, cfg, ref), jobs=jobs)
    result.update(recipe=case, stage=stage, verified=True, comparison="identities, times and centres at 8 decimals")
    save(output / "comparison.json", result)
    return result
