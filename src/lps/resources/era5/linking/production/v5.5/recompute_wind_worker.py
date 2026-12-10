#!/usr/bin/env python3
"""Recompute the frozen v5.5 circulation-attributed wind metric for one month."""

from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr


SURFACE_DIR = Path("weather/hourly_sfc_SA")
EARTH_RADIUS_KM = 6371.0088
METRIC_RADIUS_KM = 125.0
BACKGROUND_INNER_KM = 300.0
BACKGROUND_OUTER_KM = 500.0


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def distance_grid(
    lon: np.ndarray,
    lat: np.ndarray,
    centre_lon: float,
    centre_lat: float,
) -> np.ndarray:
    phi1 = np.deg2rad(centre_lat)
    phi2 = np.deg2rad(lat)
    dphi = phi2 - phi1
    dlon = np.deg2rad(lon - centre_lon)
    a = np.sin(dphi / 2.0) ** 2 + np.cos(phi1) * np.cos(phi2) * np.sin(dlon / 2.0) ** 2
    return EARTH_RADIUS_KM * 2.0 * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))


def compute(source: Path, surface: Path) -> pd.DataFrame:
    rows = pd.read_parquet(
        source, columns=["row_id", "track_id", "time", "lon", "lat"]
    )
    rows["time"] = pd.to_datetime(rows["time"])
    records: list[dict[str, object]] = []
    with xr.open_dataset(surface) as dataset:
        time_name = "valid_time" if "valid_time" in dataset.coords else "time"
        north = min(45.0, float(rows["lat"].max()) + 5.0)
        south = max(-10.0, float(rows["lat"].min()) - 5.0)
        west = max(40.0, float(rows["lon"].min()) - 6.0)
        east = min(115.0, float(rows["lon"].max()) + 6.0)
        local = dataset[["u10", "v10"]].sel(
            latitude=slice(north, south), longitude=slice(west, east)
        ).load()
        latitude = local["latitude"].values.astype(float)
        longitude = local["longitude"].values.astype(float)
        times = pd.DatetimeIndex(local[time_name].values)
        u_all = local["u10"].values.astype(float)
        v_all = local["v10"].values.astype(float)
        for valid_time, at_time in rows.groupby("time", sort=True):
            time_index = int(times.get_indexer([valid_time])[0])
            if time_index < 0:
                raise KeyError(f"{valid_time} absent from {surface}")
            u10 = u_all[time_index]
            v10 = v_all[time_index]
            for item in at_time.itertuples(index=False):
                lat_pad = 4.7
                lon_pad = 4.7 / max(np.cos(np.deg2rad(float(item.lat))), 0.35)
                lat_index = np.flatnonzero(np.abs(latitude - float(item.lat)) <= lat_pad)
                lon_index = np.flatnonzero(np.abs(longitude - float(item.lon)) <= lon_pad)
                lon_grid, lat_grid = np.meshgrid(
                    longitude[lon_index], latitude[lat_index]
                )
                distance = distance_grid(
                    lon_grid, lat_grid, float(item.lon), float(item.lat)
                )
                local_u = u10[np.ix_(lat_index, lon_index)]
                local_v = v10[np.ix_(lat_index, lon_index)]
                background = (
                    (distance >= BACKGROUND_INNER_KM)
                    & (distance <= BACKGROUND_OUTER_KM)
                    & np.isfinite(local_u)
                    & np.isfinite(local_v)
                )
                if int(background.sum()) < 4:
                    raise RuntimeError(
                        f"insufficient background points for row_id={item.row_id}"
                    )
                background_u = float(np.mean(local_u[background]))
                background_v = float(np.mean(local_v[background]))
                anomaly = np.hypot(local_u - background_u, local_v - background_v)
                core = (distance <= METRIC_RADIUS_KM) & np.isfinite(anomaly)
                values = anomaly[core]
                if len(values) < 4:
                    raise RuntimeError(
                        f"insufficient core points for row_id={item.row_id}"
                    )
                records.append({
                    "row_id": item.row_id,
                    "track_id_wind_audit": int(item.track_id),
                    "time_wind_audit": valid_time,
                    "p95_anomaly_wind_125km_ms": float(np.percentile(values, 95)),
                    "background_u_300_500km_ms": background_u,
                    "background_v_300_500km_ms": background_v,
                    "wind_metric_core_finite_points": int(len(values)),
                    "wind_metric_background_finite_points": int(background.sum()),
                    "wind_metric_source": "era5_10m_background_removed_at_published_centre_v55",
                })
    result = pd.DataFrame(records).sort_values("row_id").reset_index(drop=True)
    if len(result) != len(rows) or result["row_id"].duplicated().any():
        raise RuntimeError("wind metric output does not have one row per input row_id")
    return result


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--task-id", type=int, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--surface-dir", type=Path, default=SURFACE_DIR)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    manifest = pd.read_csv(args.manifest, dtype={"yyyymm": str})
    if args.task_id >= len(manifest):
        print(f"task {args.task_id}: no non-empty core month")
        return
    item = manifest.iloc[args.task_id]
    source = Path(item["path"])
    if sha256(source) != item["sha256"]:
        raise RuntimeError(f"monthly input changed: {source}")
    yyyymm = str(item["yyyymm"])
    surface = args.surface_dir / f"{yyyymm}.nc"
    if not surface.is_file():
        raise FileNotFoundError(surface)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    output = args.out_dir / f"wind-{yyyymm}.parquet"
    status = args.out_dir / f"wind-{yyyymm}.status.json"
    if output.is_file() and status.is_file():
        existing = json.loads(status.read_text(encoding="utf-8"))
        if (
            existing.get("status") == "complete"
            and existing.get("input_sha256") == item["sha256"]
            and existing.get("output_sha256") == sha256(output)
        ):
            print(f"task {args.task_id}: {yyyymm} already complete")
            return
    status.write_text(json.dumps({
        "status": "running",
        "yyyymm": yyyymm,
        "input": str(source.resolve()),
        "input_sha256": item["sha256"],
        "surface": str(surface.resolve()),
        "started_at_utc": datetime.now(timezone.utc).isoformat(),
    }, indent=2) + "\n", encoding="utf-8")
    try:
        result = compute(source, surface)
        result.to_parquet(output, index=False, compression="zstd")
    except Exception as exc:
        status.write_text(json.dumps({
            "status": "failed", "yyyymm": yyyymm, "error": repr(exc),
        }, indent=2) + "\n", encoding="utf-8")
        raise
    record = {
        "status": "complete",
        "yyyymm": yyyymm,
        "rows": int(len(result)),
        "input": str(source.resolve()),
        "input_sha256": item["sha256"],
        "surface": str(surface.resolve()),
        "output": str(output.resolve()),
        "output_sha256": sha256(output),
        "completed_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    status.write_text(json.dumps(record, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(record, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
