#!/usr/bin/env python3
"""Reconcile uniquely paired cross-parent one-hour lobe switches before projection."""

from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq


EARTH_RADIUS_KM = 6371.0088
GAP_HOURS = 1.0
MAX_PATH_SPEED_MS = 20.0
MAX_ENDPOINT_RECENTRING_KM = 125.0
# The downstream convex geometry projection deliberately keeps small planar
# headroom (0.99 for speed and 0.995 for observed-centre residuals) so its
# final haversine QA remains within the advertised caps.  Reconciliation must
# use the same effective limits; otherwise a theoretically just-feasible join
# can be impossible for the publication projector.
PROJECTION_SPEED_FACTOR = 0.99
PROJECTION_RECENTRING_FACTOR = 0.995
MIN_ENDPOINT_VORTICITY = 5.0
MIN_ENDPOINT_PRESSURE_DEFICIT_HPA = 4.0
PARENT_IDENTITY_COLUMNS = (
    "association_family_id",
    "pre_physics_gap_track_id",
    "continuity_parent_track_id",
)


class UnionFind:
    def __init__(self, values: list[int]) -> None:
        self.parent = {value: value for value in values}

    def find(self, value: int) -> int:
        parent = self.parent[value]
        if parent != value:
            self.parent[value] = self.find(parent)
        return self.parent[value]

    def union(self, left: int, right: int) -> None:
        a, b = self.find(left), self.find(right)
        if a != b:
            self.parent[max(a, b)] = min(a, b)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read(path: Path, columns: list[str] | None = None) -> pd.DataFrame:
    if path.suffix.lower() == ".parquet":
        return pd.read_parquet(path, columns=columns)
    return pd.read_csv(path, usecols=columns, low_memory=False)


def write(frame: pd.DataFrame, path: Path) -> None:
    if path.suffix.lower() == ".parquet":
        frame.to_parquet(path, index=False, compression="zstd")
    else:
        frame.to_csv(path, index=False)


def available_columns(path: Path) -> list[str]:
    if path.suffix.lower() == ".parquet":
        return pq.ParquetFile(path).schema_arrow.names
    return list(pd.read_csv(path, nrows=0).columns)


def parent_identity_column(frame_or_columns: pd.DataFrame | list[str]) -> str:
    columns = (
        set(frame_or_columns.columns)
        if isinstance(frame_or_columns, pd.DataFrame)
        else set(frame_or_columns)
    )
    for name in PARENT_IDENTITY_COLUMNS:
        if name in columns:
            return name
    raise KeyError(
        "no pre-reconciliation parent identity found; expected one of "
        + ", ".join(PARENT_IDENTITY_COLUMNS)
    )


def haversine_km(lon1: float, lat1: float, lon2: float, lat2: float) -> float:
    phi1, phi2 = np.deg2rad([lat1, lat2])
    dphi = phi2 - phi1
    dlon = np.deg2rad(lon2 - lon1)
    a = np.sin(dphi / 2.0) ** 2 + np.cos(phi1) * np.cos(phi2) * np.sin(dlon / 2.0) ** 2
    return float(2.0 * EARTH_RADIUS_KM * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0))))


def robust_motion(group: pd.DataFrame, *, tail: bool) -> tuple[float, float]:
    ordered = group.sort_values("time")
    selected = ordered.tail(7) if tail else ordered.head(7)
    if len(selected) < 2:
        return np.nan, np.nan
    clock = selected["time"].astype("int64").to_numpy(float) / 3.6e12
    lon = selected["lon_detected"].to_numpy(float)
    lat = selected["lat_detected"].to_numpy(float)
    dt = np.diff(clock)
    valid = np.isfinite(dt) & (dt > 0) & (dt <= 1.5)
    if not valid.any():
        return np.nan, np.nan
    mean_lat = np.deg2rad((lat[:-1] + lat[1:]) / 2.0)
    east_km = EARTH_RADIUS_KM * np.cos(mean_lat) * np.deg2rad(np.diff(lon))
    north_km = EARTH_RADIUS_KM * np.deg2rad(np.diff(lat))
    return (
        float(np.median(east_km[valid] / dt[valid]) / 3.6),
        float(np.median(north_km[valid] / dt[valid]) / 3.6),
    )


def shifted(lon: float, lat: float, u_ms: float, v_ms: float, hours: float) -> tuple[float, float]:
    out_lat = lat + np.rad2deg(v_ms * 3.6 * hours / EARTH_RADIUS_KM)
    cosine = max(float(np.cos(np.deg2rad(lat))), 0.25)
    out_lon = lon + np.rad2deg(u_ms * 3.6 * hours / (EARTH_RADIUS_KM * cosine))
    return float(out_lon), float(out_lat)


def endpoints(frame: pd.DataFrame, parent_column: str | None = None) -> pd.DataFrame:
    parent_column = parent_column or parent_identity_column(frame)
    rows: list[dict[str, object]] = []
    for track_id, full in frame.groupby("track_id", sort=True):
        full = full.sort_values("time")
        observed = full[
            full["position_source"].astype(str).str.lower().eq("observed")
        ]
        if observed.empty:
            continue
        first, last = observed.iloc[0], observed.iloc[-1]
        start_u, start_v = robust_motion(observed, tail=False)
        end_u, end_v = robust_motion(observed, tail=True)
        parent_ids = pd.to_numeric(full[parent_column], errors="raise").astype(int).unique()
        if len(parent_ids) != 1:
            raise ValueError(
                f"track {track_id} has {len(parent_ids)} continuity parents"
            )
        rows.append({
            "track_id": int(track_id),
            "parent_track_id": int(parent_ids[0]),
            "full_start_time": full["time"].iloc[0],
            "full_end_time": full["time"].iloc[-1],
            "observed_start_time": first["time"],
            "observed_end_time": last["time"],
            "start_lon": float(first["lon_detected"]),
            "start_lat": float(first["lat_detected"]),
            "end_lon": float(last["lon_detected"]),
            "end_lat": float(last["lat_detected"]),
            "start_motion_u_ms": start_u,
            "start_motion_v_ms": start_v,
            "end_motion_u_ms": end_u,
            "end_motion_v_ms": end_v,
            "start_vorticity": float(first["max_vort_smoothed"]),
            "end_vorticity": float(last["max_vort_smoothed"]),
            "start_pressure_deficit_hpa": float(first["pressure_deficit_hpa"]),
            "end_pressure_deficit_hpa": float(last["pressure_deficit_hpa"]),
        })
    return pd.DataFrame(rows).sort_values("track_id").reset_index(drop=True)


def candidate_edges(points: pd.DataFrame) -> pd.DataFrame:
    starts = points.sort_values("full_start_time").reset_index(drop=True)
    start_ns = starts["full_start_time"].astype("int64").to_numpy()
    maximum_connectable = (
        MAX_PATH_SPEED_MS * PROJECTION_SPEED_FACTOR * 3.6 * GAP_HOURS
        + 2.0 * MAX_ENDPOINT_RECENTRING_KM * PROJECTION_RECENTRING_FACTOR
    )
    rows: list[dict[str, object]] = []
    for source in points.itertuples(index=False):
        target_time = source.full_end_time + pd.Timedelta(hours=GAP_HOURS)
        left = np.searchsorted(start_ns, target_time.value, side="left")
        right = np.searchsorted(start_ns, target_time.value, side="right")
        for target in starts.iloc[left:right].itertuples(index=False):
            if source.parent_track_id == target.parent_track_id:
                continue
            # The complete hourly rows—not only the observed anchors—must be
            # exactly adjacent, so reconciliation never invents or drops rows.
            if target.full_start_time != target_time:
                continue
            distance = haversine_km(
                source.end_lon, source.end_lat, target.start_lon, target.start_lat
            )
            if distance > maximum_connectable:
                continue
            forward_lon, forward_lat = shifted(
                source.end_lon, source.end_lat,
                source.end_motion_u_ms, source.end_motion_v_ms, GAP_HOURS,
            )
            backward_lon, backward_lat = shifted(
                target.start_lon, target.start_lat,
                target.start_motion_u_ms, target.start_motion_v_ms, -GAP_HOURS,
            )
            forward = haversine_km(
                forward_lon, forward_lat, target.start_lon, target.start_lat
            ) if np.isfinite(forward_lon + forward_lat) else np.nan
            backward = haversine_km(
                source.end_lon, source.end_lat, backward_lon, backward_lat
            ) if np.isfinite(backward_lon + backward_lat) else np.nan
            motion_residuals = np.asarray([forward, backward], dtype=float)
            finite_motion_residuals = motion_residuals[np.isfinite(motion_residuals)]
            mean_motion_residual = (
                float(np.mean(finite_motion_residuals))
                if len(finite_motion_residuals)
                else np.nan
            )
            rows.append({
                "source_track_id": source.track_id,
                "target_track_id": target.track_id,
                "source_parent_track_id": source.parent_track_id,
                "target_parent_track_id": target.parent_track_id,
                "source_end_time": source.full_end_time,
                "target_start_time": target.full_start_time,
                "gap_hours": GAP_HOURS,
                "endpoint_distance_km": distance,
                "maximum_connectable_distance_km": maximum_connectable,
                "projection_margin_km": maximum_connectable - distance,
                "forward_motion_residual_km": forward,
                "backward_motion_residual_km": backward,
                "mean_motion_residual_km": mean_motion_residual,
                "source_end_vorticity": source.end_vorticity,
                "target_start_vorticity": target.start_vorticity,
                "source_end_pressure_deficit_hpa": source.end_pressure_deficit_hpa,
                "target_start_pressure_deficit_hpa": target.start_pressure_deficit_hpa,
            })
    edges = pd.DataFrame(rows)
    if edges.empty:
        return edges
    edges["source_candidate_count"] = edges.groupby("source_track_id")["target_track_id"].transform("size")
    edges["target_candidate_count"] = edges.groupby("target_track_id")["source_track_id"].transform("size")
    source_best = edges.groupby("source_track_id")["mean_motion_residual_km"].transform("min")
    target_best = edges.groupby("target_track_id")["mean_motion_residual_km"].transform("min")
    edges["mutual_motion_nearest"] = (
        np.isclose(edges["mean_motion_residual_km"], source_best)
        & np.isclose(edges["mean_motion_residual_km"], target_best)
    )
    edges["selected"] = (
        edges["source_candidate_count"].eq(1)
        & edges["target_candidate_count"].eq(1)
        & edges["mutual_motion_nearest"]
        & edges["source_end_vorticity"].ge(MIN_ENDPOINT_VORTICITY)
        & edges["target_start_vorticity"].ge(MIN_ENDPOINT_VORTICITY)
        & edges["source_end_pressure_deficit_hpa"].ge(MIN_ENDPOINT_PRESSURE_DEFICIT_HPA)
        & edges["target_start_pressure_deficit_hpa"].ge(MIN_ENDPOINT_PRESSURE_DEFICIT_HPA)
    )
    return edges.sort_values(
        ["selected", "source_end_time", "mean_motion_residual_km"],
        ascending=[False, True, True],
    ).reset_index(drop=True)


def joined_members(edges: pd.DataFrame, track_ids: list[int]) -> tuple[dict[int, int], dict[int, list[int]]]:
    union = UnionFind(track_ids)
    for edge in edges[edges["selected"]].itertuples(index=False):
        union.union(int(edge.source_track_id), int(edge.target_track_id))
    mapping = {track_id: union.find(track_id) for track_id in track_ids}
    members: dict[int, list[int]] = {}
    for track_id, event_id in mapping.items():
        members.setdefault(event_id, []).append(track_id)
    return mapping, members


def recompute_metrics(frame: pd.DataFrame) -> pd.DataFrame:
    parts: list[pd.DataFrame] = []
    for track_id, group in frame.groupby("track_id", sort=False):
        group = group.sort_values("time").copy()
        observed = group["position_source"].astype(str).str.lower().eq("observed")
        observed_time = group.loc[observed, "time"]
        span = (group["time"].iloc[-1] - group["time"].iloc[0]).total_seconds() / 3600.0
        if len(observed_time) > 1:
            max_gap = float(observed_time.diff().dt.total_seconds().div(3600.0).dropna().max())
        else:
            max_gap = 1.0
        values = {
            "track_duration_hours": float(span + 1.0),
            "track_observed_support_hours": float(observed.sum()),
            "track_occupancy_fraction": float(observed.mean()),
            "track_n_observations": int(observed.sum()),
            "track_elapsed_span_hours": float(span),
            "track_max_gap_hours": max_gap,
            "track_max_missing_run_hours": max(0.0, max_gap - 1.0),
        }
        for column, value in values.items():
            if column in group.columns:
                group[column] = value
        parts.append(group)
    return pd.concat(parts, ignore_index=True, sort=False)


def materialize(frame: pd.DataFrame, edges: pd.DataFrame) -> pd.DataFrame:
    track_ids = sorted(frame["track_id"].astype(int).unique())
    mapping, members = joined_members(edges, track_ids)
    parent_column = parent_identity_column(frame)
    parent_members = (
        frame.groupby("track_id")[parent_column].first().astype(int).to_dict()
    )
    output = frame.copy()
    output["pre_v55_reconciliation_track_id"] = output["track_id"].astype(int)
    output["pre_v55_reconciliation_parent_id"] = output[parent_column].astype(int)
    output["track_id"] = output["pre_v55_reconciliation_track_id"].map(mapping).astype(int)
    for identity in ("event_id", "continuity_parent_track_id"):
        if identity in output.columns:
            output[identity] = output["track_id"]
    output["v55_reconciliation_member_track_ids"] = output["track_id"].map(
        lambda value: ";".join(map(str, sorted(members[int(value)])))
    )
    output["v55_reconciliation_member_parent_track_ids"] = output["track_id"].map(
        lambda value: ";".join(map(str, sorted({
            parent_members[member] for member in members[int(value)]
        })))
    )
    output["v55_endpoint_reconciliation_count"] = output["track_id"].map(
        lambda value: len(members[int(value)]) - 1
    ).astype(int)
    output = output.sort_values(["track_id", "time"]).reset_index(drop=True)
    if output.duplicated(["track_id", "time"]).any():
        raise ValueError("reconciliation created duplicate event/time rows")
    expected = (
        output.groupby("track_id")["time"]
        .agg(lambda values: int(round((values.max() - values.min()).total_seconds() / 3600.0)) + 1)
    )
    actual = output.groupby("track_id").size()
    if not expected.equals(actual):
        bad = expected[expected.ne(actual)]
        raise ValueError(f"reconciled events are not hourly complete: {bad.to_dict()}")
    return recompute_metrics(output)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--edges", type=Path, required=True)
    parser.add_argument("--summary", type=Path, required=True)
    parser.add_argument("--audit-only", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not args.audit_only and args.output is None:
        raise ValueError("--output is required unless --audit-only is used")
    targets = [args.edges, args.summary]
    if args.output is not None:
        targets.append(args.output)
    for path in targets:
        if path.exists():
            raise FileExistsError(path)
        path.parent.mkdir(parents=True, exist_ok=True)

    input_columns = available_columns(args.input)
    selected_parent_column = parent_identity_column(input_columns)
    columns = [
        "track_id", selected_parent_column, "time", "position_source",
        "lon_detected", "lat_detected", "max_vort_smoothed", "pressure_deficit_hpa",
    ]
    frame = read(args.input, columns)
    frame["time"] = pd.to_datetime(frame["time"], errors="raise")
    points = endpoints(frame, selected_parent_column)
    edges = candidate_edges(points)
    edges.to_csv(args.edges, index=False)
    selected = edges[edges["selected"]] if len(edges) else edges
    output_stats = None
    if not args.audit_only:
        full = read(args.input)
        full["time"] = pd.to_datetime(full["time"], errors="raise")
        output = materialize(full, edges)
        write(output, args.output)
        output_stats = {
            "path": str(args.output.resolve()),
            "sha256": sha256(args.output),
            "rows": int(len(output)),
            "events": int(output["track_id"].nunique()),
        }
    summary = {
        "schema": "lps-v5.5-cross-parent-endpoint-reconciliation-v1",
        "status": "pass",
        "completed_at_utc": datetime.now(timezone.utc).isoformat(),
        "audit_only": args.audit_only,
        "contract": {
            "complete_row_gap_hours": GAP_HOURS,
            "maximum_path_speed_ms": MAX_PATH_SPEED_MS,
            "maximum_endpoint_recentring_km_each": MAX_ENDPOINT_RECENTRING_KM,
            "projection_speed_factor": PROJECTION_SPEED_FACTOR,
            "projection_recentring_factor": PROJECTION_RECENTRING_FACTOR,
            "effective_maximum_connectable_distance_km": (
                MAX_PATH_SPEED_MS * PROJECTION_SPEED_FACTOR * 3.6 * GAP_HOURS
                + 2.0 * MAX_ENDPOINT_RECENTRING_KM * PROJECTION_RECENTRING_FACTOR
            ),
            "minimum_endpoint_vorticity": MIN_ENDPOINT_VORTICITY,
            "minimum_endpoint_pressure_deficit_hpa": MIN_ENDPOINT_PRESSURE_DEFICIT_HPA,
            "unique_feasible_partner_required_both_directions": True,
            "mutual_motion_nearest_required": True,
            "distinct_continuity_parent_required": True,
            "parent_identity_column": selected_parent_column,
        },
        "input": {
            "path": str(args.input.resolve()),
            "sha256": sha256(args.input),
            "rows": int(len(frame)),
            "events": int(len(points)),
        },
        "feasible_edges": int(len(edges)),
        "selected_edges": int(len(selected)),
        "selected_source_events": int(selected["source_track_id"].nunique()) if len(selected) else 0,
        "selected_target_events": int(selected["target_track_id"].nunique()) if len(selected) else 0,
        "output": output_stats,
        "edges": {"path": str(args.edges.resolve()), "sha256": sha256(args.edges)},
    }
    args.summary.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
