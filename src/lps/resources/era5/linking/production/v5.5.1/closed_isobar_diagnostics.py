#!/usr/bin/env python3
"""Diagnose geometrically closed 2-hPa MSLP contours around v5.5 centres.

The legacy ``closed_isobars_2hpa_local`` field is only ``floor(pdef / 2)``.
This module instead labels the low-pressure component enclosed by each
standard 2-hPa contour and rejects a contour when that component reaches the
edge of a deliberately large analysis window.  It diagnoses every published
hour by default because final-centre pressure fields are available on both
observed and interpolated trajectory rows.
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr
from scipy.ndimage import label


SURFACE_DIR = Path("weather/hourly_sfc_SA")
INTERVAL_HPA = 2.0
WINDOW_LAT_DEG = 10.0
MAX_CONTOURS = 8
CONNECTIVITY = np.ones((3, 3), dtype=np.int8)


def next_standard_level(minimum_hpa: float, interval_hpa: float = INTERVAL_HPA) -> float:
    """Return the first standard contour strictly above a pressure minimum."""

    return float((np.floor(float(minimum_hpa) / interval_hpa) + 1.0) * interval_hpa)


def count_closed_isobars(
    pressure_hpa: np.ndarray,
    minimum_i: int,
    minimum_j: int,
    *,
    interval_hpa: float = INTERVAL_HPA,
    maximum_contours: int = MAX_CONTOURS,
) -> tuple[int, float, int]:
    """Count successive closed standard isobars enclosing a supplied minimum.

    Returns ``(count, outermost_level_hpa, outermost_component_gridcells)``.
    A low-pressure component is closed only when it does not touch any edge of
    the analysis window.  Counting stops at the first open contour.
    """

    field = np.asarray(pressure_hpa, dtype=float)
    if field.ndim != 2:
        raise ValueError("pressure_hpa must be two-dimensional")
    if not (0 <= minimum_i < field.shape[0] and 0 <= minimum_j < field.shape[1]):
        raise IndexError("minimum index lies outside pressure field")
    minimum = float(field[minimum_i, minimum_j])
    if not np.isfinite(minimum):
        return 0, np.nan, 0

    first = next_standard_level(minimum, interval_hpa)
    count = 0
    outermost_level = np.nan
    outermost_size = 0
    for level_hpa in first + interval_hpa * np.arange(maximum_contours):
        components, _ = label(
            np.isfinite(field) & (field <= level_hpa),
            structure=CONNECTIVITY,
        )
        component = int(components[minimum_i, minimum_j])
        if component == 0:
            break
        points = np.argwhere(components == component)
        touches_edge = bool(
            np.any(
                (points[:, 0] == 0)
                | (points[:, 0] == field.shape[0] - 1)
                | (points[:, 1] == 0)
                | (points[:, 1] == field.shape[1] - 1)
            )
        )
        if touches_edge:
            break
        count += 1
        outermost_level = float(level_hpa)
        outermost_size = int(len(points))
    return count, outermost_level, outermost_size


def diagnose_month(
    catalogue: Path,
    surface_file: Path,
    yyyymm: str,
    *,
    observed_only: bool = False,
) -> pd.DataFrame:
    columns = [
        "row_id",
        "track_id",
        "time",
        "lon",
        "lat",
        "position_source",
        "mslp_min_lon",
        "mslp_min_lat",
    ]
    rows = pd.read_parquet(catalogue, columns=columns)
    rows["time"] = pd.to_datetime(rows["time"], errors="raise")
    rows = rows[rows["time"].dt.strftime("%Y%m").eq(str(yyyymm))]
    if observed_only:
        rows = rows[
            rows["position_source"].astype(str).str.lower().eq("observed")
        ]
    rows = rows.sort_values(["time", "track_id"])
    if rows.empty:
        return pd.DataFrame(columns=[
            "row_id", "track_id_contour_audit", "time_contour_audit",
            "position_source_contour_audit",
            "closed_isobars_2hpa_actual", "closed_isobar_outermost_level_hpa",
            "closed_isobar_outermost_component_gridcells",
            "closed_isobar_local_minimum_hpa", "closed_isobar_analysis_window_lat_deg",
            "closed_isobar_method",
        ])

    with xr.open_dataset(surface_file) as dataset:
        time_name = "valid_time" if "valid_time" in dataset.coords else "time"
        times = pd.DatetimeIndex(dataset[time_name].values)
        latitude = dataset["latitude"].values.astype(float)
        longitude = dataset["longitude"].values.astype(float)
        north = min(float(latitude.max()), float(rows["mslp_min_lat"].max()) + WINDOW_LAT_DEG)
        south = max(float(latitude.min()), float(rows["mslp_min_lat"].min()) - WINDOW_LAT_DEG)
        maximum_abs_lat = max(abs(north), abs(south))
        longitude_pad = WINDOW_LAT_DEG / max(np.cos(np.deg2rad(maximum_abs_lat)), 0.35)
        west = max(float(longitude.min()), float(rows["mslp_min_lon"].min()) - longitude_pad)
        east = min(float(longitude.max()), float(rows["mslp_min_lon"].max()) + longitude_pad)
        local = dataset[["msl"]].sel(
            latitude=slice(north, south), longitude=slice(west, east)
        ).load()
        local_latitude = local["latitude"].values.astype(float)
        local_longitude = local["longitude"].values.astype(float)
        local_times = pd.DatetimeIndex(local[time_name].values)
        pressure = local["msl"].values.astype(float) / 100.0

    records: list[dict[str, object]] = []
    for row in rows.itertuples(index=False):
        time_index = int(local_times.get_indexer([row.time])[0])
        if time_index < 0:
            raise KeyError(f"{row.time} absent from {surface_file}")
        centre_i = int(np.argmin(np.abs(local_latitude - float(row.mslp_min_lat))))
        centre_j = int(np.argmin(np.abs(local_longitude - float(row.mslp_min_lon))))
        latitude_pad = WINDOW_LAT_DEG
        longitude_pad = latitude_pad / max(
            np.cos(np.deg2rad(float(local_latitude[centre_i]))), 0.35
        )
        latitude_index = np.flatnonzero(
            np.abs(local_latitude - float(local_latitude[centre_i])) <= latitude_pad
        )
        longitude_index = np.flatnonzero(
            np.abs(local_longitude - float(local_longitude[centre_j])) <= longitude_pad
        )
        field = pressure[time_index][np.ix_(latitude_index, longitude_index)]
        minimum_i = int(np.flatnonzero(latitude_index == centre_i)[0])
        minimum_j = int(np.flatnonzero(longitude_index == centre_j)[0])
        count, outer_level, outer_size = count_closed_isobars(
            field, minimum_i, minimum_j
        )
        records.append({
            "row_id": row.row_id,
            "track_id_contour_audit": int(row.track_id),
            "time_contour_audit": row.time,
            "position_source_contour_audit": str(row.position_source),
            "closed_isobars_2hpa_actual": int(count),
            "closed_isobar_outermost_level_hpa": outer_level,
            "closed_isobar_outermost_component_gridcells": int(outer_size),
            "closed_isobar_local_minimum_hpa": float(field[minimum_i, minimum_j]),
            "closed_isobar_analysis_window_lat_deg": WINDOW_LAT_DEG,
            "closed_isobar_method": "v551_standard_2hpa_connected_component_v1",
        })
    return pd.DataFrame(records).sort_values("row_id").reset_index(drop=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--catalogue", type=Path, required=True)
    parser.add_argument("--yyyymm", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--surface-dir", type=Path, default=SURFACE_DIR)
    parser.add_argument(
        "--observed-only",
        action="store_true",
        help="Diagnose only detector-observed rows (audit mode; default is all hours)",
    )
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    surface_file = args.surface_dir / f"{args.yyyymm}.nc"
    if not surface_file.is_file():
        raise FileNotFoundError(surface_file)
    result = diagnose_month(
        args.catalogue,
        surface_file,
        str(args.yyyymm),
        observed_only=args.observed_only,
    )
    result.to_parquet(args.output, index=False, compression="zstd")
    status = {
        "status": "complete",
        "completed_at_utc": datetime.now(timezone.utc).isoformat(),
        "yyyymm": str(args.yyyymm),
        "rows": int(len(result)),
        "events": int(result["track_id_contour_audit"].nunique()) if len(result) else 0,
        "position_scope": "observed_only" if args.observed_only else "all_published_hours",
        "output": str(args.output.resolve()),
    }
    args.output.with_suffix(".json").write_text(
        json.dumps(status, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(status, indent=2))


if __name__ == "__main__":
    main()
