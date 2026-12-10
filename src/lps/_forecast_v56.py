"""Atlas v5.6 forecast publication rules and in-memory detector adapter.

Derived from monsoon-low-atlas b3aef8c, forecast_pipeline/v56_tracking.py and
forecast_core.py. The independent lightweight QA tracker and web publishing
code do not contribute to published tracks and are intentionally omitted.
"""

from __future__ import annotations

import math
import warnings
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

from ._engine.detection import candidate_frame
from ._engine.lps53_detect import apply_pressure_level_validity, compute_score_v53, with_v53_defaults
from ._engine.lps53_link import (
    EMPTY_ACCEPTED_COLUMNS,
    EMPTY_REJECTED_COLUMNS,
    link_candidate_dataframe,
)
from .fields import interpolate_hourly
from .parameters import load_parameters

EARTH_RADIUS_KM = 6371.0088
MAX_PUBLISHED_TRACK_SPEED_KMH = 200.0
FORECAST_MINIMUM_SUPPORT_HOURS = 18
RETROSPECTIVE_MINIMUM_PHYSICAL_HOURS = 12
RETROSPECTIVE_MINIMUM_CONTIGUOUS_PHYSICAL_HOURS = 12
RETROSPECTIVE_MINIMUM_OBSERVED_SPAN_HOURS = 72
RETROSPECTIVE_MINIMUM_OBSERVED_POSITIONS = 36
MINIMUM_RELEASE_DOMAIN_POSITIONS = 3
FORECAST_COALESCENCE_DISTANCE_KM = 75.0
FORECAST_COALESCENCE_MINIMUM_HOURS = 6


def haversine_km(first: Sequence[float], second: Sequence[float]) -> float:
    lat1, lon1 = math.radians(float(first[0])), math.radians(float(first[1]))
    lat2, lon2 = math.radians(float(second[0])), math.radians(float(second[1]))
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    value = math.sin(dlat / 2) ** 2 + math.cos(lat1) * math.cos(lat2) * math.sin(dlon / 2) ** 2
    return EARTH_RADIUS_KM * 2 * math.atan2(math.sqrt(value), math.sqrt(max(0.0, 1.0 - value)))


def filter_unphysical_tracks(
    tracks: Sequence[dict[str, Any]],
    maximum_speed_kmh: float = MAX_PUBLISHED_TRACK_SPEED_KMH,
) -> tuple[list[dict[str, Any]], list[str]]:
    """Remove whole forecast tracks containing an impossible centre jump.

    The frozen linker normally prevents these associations. A small number of
    sparse historical ensemble members nevertheless join two nearby candidates
    across consecutive interpolated hours. Publishing either the jump or two
    post-gate fragments is misleading, so reject that member track while
    retaining the other independently tracked members and the weather mean.
    """

    retained: list[dict[str, Any]] = []
    rejected: list[str] = []
    for track in tracks:
        maximum = 0.0
        offending_steps: tuple[int, int] | None = None
        points = track.get("points", [])
        for previous, current in zip(points, points[1:]):
            elapsed = int(current[0]) - int(previous[0])
            if elapsed <= 0:
                continue
            speed = haversine_km(
                (float(previous[2]), float(previous[1])),
                (float(current[2]), float(current[1])),
            ) / elapsed
            if speed > maximum:
                maximum = speed
                offending_steps = (int(previous[0]), int(current[0]))
        if maximum > maximum_speed_kmh:
            start, end = offending_steps or (0, 0)
            rejected.append(
                f"{track.get('id')} ({maximum:.1f} km h-1 at +{start} to +{end} h)"
            )
        else:
            retained.append(track)
    return retained, rejected


def _track_overlap(first: dict[str, Any], second: dict[str, Any]) -> tuple[int, float]:
    first_points = {int(point[0]): point for point in first["points"]}
    second_points = {int(point[0]): point for point in second["points"]}
    common = sorted(set(first_points) & set(second_points))
    if not common:
        return 0, math.inf
    distances = [
        haversine_km(
            (first_points[step][2], first_points[step][1]),
            (second_points[step][2], second_points[step][1]),
        )
        for step in common
    ]
    return len(common), float(np.median(distances))


def assign_systems(tracks: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Cluster member tracks into map-selectable forecast systems."""

    count = len(tracks)
    parent = list(range(count))

    def find(index: int) -> int:
        while parent[index] != index:
            parent[index] = parent[parent[index]]
            index = parent[index]
        return index

    def union(first: int, second: int) -> None:
        root_a, root_b = find(first), find(second)
        if root_a != root_b:
            parent[root_b] = root_a

    for first in range(count):
        for second in range(first + 1, count):
            if tracks[first]["member"] == tracks[second]["member"]:
                continue
            overlap, median = _track_overlap(tracks[first], tracks[second])
            if overlap >= 3 and median <= 425.0:
                union(first, second)

    groups: dict[int, list[int]] = {}
    for index in range(count):
        groups.setdefault(find(index), []).append(index)
    ranked = sorted(
        groups.values(),
        key=lambda indexes: (
            -len({tracks[index]["member"] for index in indexes}),
            min(tracks[index]["start_step"] for index in indexes),
            -max(tracks[index]["max_vorticity"] for index in indexes),
        ),
    )
    systems: list[dict[str, Any]] = []
    for system_number, indexes in enumerate(ranked, 1):
        system_id = f"S{system_number:02d}"
        members = sorted({tracks[index]["member"] for index in indexes})
        for index in indexes:
            tracks[index]["system_id"] = system_id
        all_points = [point for index in indexes for point in tracks[index]["points"]]
        systems.append({
            "id": system_id,
            "label": f"Forecast system {system_number}",
            "track_ids": [tracks[index]["id"] for index in indexes],
            "members": members,
            "member_count": len(members),
            "start_step": min(point[0] for point in all_points),
            "end_step": max(point[0] for point in all_points),
            "mean_start_longitude": round(float(np.mean([point[1] for point in all_points if point[0] == min(p[0] for p in all_points)])), 2),
            "mean_start_latitude": round(float(np.mean([point[2] for point in all_points if point[0] == min(p[0] for p in all_points)])), 2),
        })
    return systems


def rolling_24h(increments: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    source = np.asarray(increments, dtype=np.float32)
    valid = np.isfinite(source)
    values = np.where(valid, source, 0.0).astype(np.float64)
    sums = np.concatenate(
        [np.zeros((1,) + source.shape[1:], dtype=np.float64), np.cumsum(values, axis=0)],
        axis=0,
    )
    counts = np.concatenate(
        [np.zeros((1,) + source.shape[1:], dtype=np.int32), np.cumsum(valid, axis=0, dtype=np.int32)],
        axis=0,
    )
    output = np.full_like(source, np.nan, dtype=np.float32)
    valid_count = np.zeros_like(source, dtype=np.uint8)
    for index in range(source.shape[0]):
        end = index + 1
        start = max(0, end - 24)
        total = sums[end] - sums[start]
        count = counts[end] - counts[start]
        output[index] = np.where(count >= 24, total, np.nan).astype(np.float32)
        valid_count[index] = np.minimum(count, 255).astype(np.uint8)
    return output, valid_count


@dataclass(frozen=True)
class ForecastTrackingResult:
    """Member results. Only ``tracks`` has passed both forecast publication gates."""

    tracks: list[dict[str, Any]]
    candidates: pd.DataFrame
    accepted: pd.DataFrame
    rejected: pd.DataFrame
    linker_summary: dict[str, Any]
    motion_rejections: list[str]

    @property
    def detector_candidates(self) -> int:
        return len(self.candidates)


def _finite(value: Any, default: float = 0.0) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return default
    return number if np.isfinite(number) else default


def _numeric(frame: pd.DataFrame, name: str) -> pd.Series:
    if name not in frame:
        return pd.Series(np.nan, index=frame.index, dtype=float)
    return pd.to_numeric(frame[name], errors="coerce")


def _longest_true_run(mask: np.ndarray, steps: np.ndarray) -> int:
    """Return inclusive hours in the longest hourly physical-support run."""

    best = current = 0
    previous: int | None = None
    for value, step in zip(mask.astype(bool), steps.astype(int), strict=True):
        if value:
            current = current + 1 if previous is not None and step - previous <= 1 else 1
            best = max(best, current)
            previous = int(step)
        else:
            current = 0
            previous = None
    return best


def _forecast_haversine_km(
    first_lon: np.ndarray,
    first_lat: np.ndarray,
    second_lon: np.ndarray,
    second_lat: np.ndarray,
) -> np.ndarray:
    """Vectorised great-circle separation for forecast-track QA."""

    first_lat_rad = np.radians(np.asarray(first_lat, dtype=float))
    second_lat_rad = np.radians(np.asarray(second_lat, dtype=float))
    delta_lat = second_lat_rad - first_lat_rad
    delta_lon = np.radians(np.asarray(second_lon, dtype=float) - np.asarray(first_lon, dtype=float))
    value = (
        np.sin(delta_lat / 2.0) ** 2
        + np.cos(first_lat_rad) * np.cos(second_lat_rad) * np.sin(delta_lon / 2.0) ** 2
    )
    return 12_742.0 * np.arcsin(np.sqrt(np.clip(value, 0.0, 1.0)))


def _sustained_coalescence(
    first: pd.DataFrame,
    second: pd.DataFrame,
) -> tuple[pd.Timestamp, int] | None:
    """Return the first sustained same-member coalescence.

    Two features can be physically distinct for much of a forecast and then
    merge. At the one-degree tracking resolution, two centres from the same
    model member that remain within 75 km for six consecutive hourly analyses
    are not independently resolvable. The first identity is therefore kept
    after that sustained encounter. One-off crossings remain distinct.
    """

    first_positions = first[["time", "lon", "lat"]].copy()
    second_positions = second[["time", "lon", "lat"]].copy()
    first_positions["time"] = pd.to_datetime(first_positions["time"], utc=True)
    second_positions["time"] = pd.to_datetime(second_positions["time"], utc=True)
    common = first_positions.merge(
        second_positions,
        on="time",
        how="inner",
        suffixes=("_first", "_second"),
    ).sort_values("time")
    if common.empty:
        return None
    distance = _forecast_haversine_km(
        common["lon_first"].to_numpy(),
        common["lat_first"].to_numpy(),
        common["lon_second"].to_numpy(),
        common["lat_second"].to_numpy(),
    )
    close = distance <= FORECAST_COALESCENCE_DISTANCE_KM
    times = pd.DatetimeIndex(common["time"])
    run_start: int | None = None
    for index, is_close in enumerate(close):
        contiguous = (
            index == 0
            or math.isclose(
                (times[index] - times[index - 1]).total_seconds() / 3600.0,
                1.0,
            )
        )
        if not is_close:
            run_start = None
            continue
        if run_start is None or not contiguous:
            run_start = index
        duration_hours = int(
            round((times[index] - times[run_start]).total_seconds() / 3600.0)
        ) + 1
        if duration_hours >= FORECAST_COALESCENCE_MINIMUM_HOURS:
            return pd.Timestamp(times[run_start]), duration_hours
    return None


def merge_persistent_same_member_coalescences(
    accepted: pd.DataFrame,
) -> tuple[pd.DataFrame, list[dict[str, Any]]]:
    """Collapse duplicate paths after same-member forecast features merge.

    The earlier identity is retained. One continuation branch is selected over
    the qualifying close encounter and then followed consistently. Selecting
    the strongest row independently at every later hour can make a track jump
    between two lobes if those features subsequently diverge.
    """

    if accepted.empty or "track_id" not in accepted:
        return accepted.copy(), []
    frame = accepted.copy()
    original_columns = list(frame.columns)
    audit: list[dict[str, Any]] = []
    while True:
        groups = {
            track_id: group.sort_values("time").copy()
            for track_id, group in frame.groupby("track_id", sort=False)
        }
        match: tuple[Any, Any, pd.Timestamp, int] | None = None
        identifiers = list(groups)
        for first_index, first_id in enumerate(identifiers):
            for second_id in identifiers[first_index + 1:]:
                result = _sustained_coalescence(groups[first_id], groups[second_id])
                if result is not None:
                    match = (first_id, second_id, result[0], result[1])
                    break
            if match is not None:
                break
        if match is None:
            break
        first_id, second_id, merge_time, close_hours = match
        first_group, second_group = groups[first_id], groups[second_id]

        def identity_rank(track_id: Any, group: pd.DataFrame) -> tuple[pd.Timestamp, int, str]:
            observed = group.get("position_source", pd.Series("observed", index=group.index))
            return (
                pd.to_datetime(group["time"], utc=True).min(),
                -int(observed.astype(str).str.lower().eq("observed").sum()),
                str(track_id),
            )

        if identity_rank(first_id, first_group) <= identity_rank(second_id, second_group):
            keeper, terminated = first_id, second_id
        else:
            keeper, terminated = second_id, first_id
        normalized_time = pd.to_datetime(frame["time"], utc=True)
        tail_mask = frame["track_id"].isin([keeper, terminated]) & normalized_time.ge(merge_time)
        close_end = merge_time + pd.Timedelta(hours=max(0, close_hours - 1))
        score_column = next(
            (name for name in ("score_v53", "score", "max_vort_smoothed") if name in frame),
            None,
        )

        def continuation_rank(track_id: Any, group: pd.DataFrame) -> tuple[int, float, int, str]:
            times = pd.to_datetime(group["time"], utc=True)
            encounter = group.loc[times.between(merge_time, close_end)]
            observed = encounter.get(
                "position_source", pd.Series("observed", index=encounter.index)
            ).astype(str).str.lower().eq("observed").sum()
            score = (
                pd.to_numeric(encounter[score_column], errors="coerce").median()
                if score_column is not None and not encounter.empty
                else -math.inf
            )
            return (-int(observed), -_finite(score, -math.inf), int(track_id != keeper), str(track_id))

        continuation = min(
            (keeper, terminated),
            key=lambda track_id: continuation_rank(track_id, groups[track_id]),
        )
        continuation_mask = frame["track_id"].eq(continuation) & normalized_time.ge(merge_time)
        tail = frame.loc[continuation_mask].copy()
        position_source = tail.get("position_source", pd.Series("observed", index=tail.index))
        tail["_observed_priority"] = position_source.astype(str).str.lower().eq("observed").astype(int)
        tail["_score_priority"] = (
            pd.to_numeric(tail[score_column], errors="coerce").fillna(-math.inf)
            if score_column is not None
            else 0.0
        )
        tail["_keeper_priority"] = tail["track_id"].eq(keeper).astype(int)
        tail["_normalized_time"] = pd.to_datetime(tail["time"], utc=True)
        tail = (
            tail.sort_values(
                ["_normalized_time", "_observed_priority", "_score_priority", "_keeper_priority"],
                ascending=[True, False, False, False],
                kind="stable",
            )
            .drop_duplicates("_normalized_time", keep="first")
        )
        tail["track_id"] = keeper
        frame = pd.concat(
            [frame.loc[~tail_mask, original_columns], tail.loc[:, original_columns]],
            ignore_index=True,
        ).sort_values(["track_id", "time"], kind="stable")
        audit.append({
            "kept_track_id": str(keeper),
            "terminated_track_id": str(terminated),
            "continuation_source_track_id": str(continuation),
            "merge_time_utc": merge_time.isoformat().replace("+00:00", "Z"),
            "qualifying_close_run_hours": int(close_hours),
            "distance_threshold_km": FORECAST_COALESCENCE_DISTANCE_KM,
        })
    return frame.reset_index(drop=True), audit


def _published_tracks(
    accepted: pd.DataFrame,
    cycle: datetime,
    member: str,
    role: str,
    forecast_horizon: int,
) -> list[dict[str, Any]]:
    output: list[dict[str, Any]] = []
    cycle_naive = pd.Timestamp(cycle.astimezone(UTC).replace(tzinfo=None))
    if accepted.empty:
        return output
    for unused_track_id, group in accepted.groupby("track_id", sort=False):
        group = group.sort_values("time").copy()
        times = pd.to_datetime(group["time"], utc=True).dt.tz_convert(None)
        steps = np.rint((times - cycle_naive).dt.total_seconds().to_numpy() / 3600.0).astype(int)
        keep = (steps >= 0)
        group = group.loc[keep].copy()
        steps = steps[keep]
        if group.empty:
            continue
        observed = group["position_source"].astype(str).str.lower().eq("observed").to_numpy()
        observed_steps = steps[observed]
        support = int(observed_steps[-1] - observed_steps[0] + 1) if len(observed_steps) else 0
        if support < FORECAST_MINIMUM_SUPPORT_HOURS:
            continue
        observed_frame = group.loc[observed]
        observed_vorticity = _numeric(observed_frame, "max_vort_smoothed")
        observed_pressure = _numeric(observed_frame, "pressure_deficit_hpa")
        observed_category = _numeric(observed_frame, "imd_category")
        if observed_category.isna().all():
            observed_category = _numeric(observed_frame, "imd_category_raw")
        physical = (
            observed_vorticity.ge(5.0)
            & observed_pressure.ge(2.0)
            & _numeric(observed_frame, "closed_isobars_2hpa_local").ge(1.0)
            & _numeric(observed_frame, "vort_peak_distance_km").le(225.0)
            & _numeric(observed_frame, "mslp_min_distance_km").le(250.0)
            & _numeric(observed_frame, "vort_mslp_extrema_separation_km").le(300.0)
        ).fillna(False)
        release_domain = (
            _numeric(observed_frame, "lon").between(65.0, 100.0)
            & _numeric(observed_frame, "lat").between(0.0, 32.0)
            & observed_category.ge(1.0)
            & observed_vorticity.ge(7.036606)
            & observed_pressure.ge(3.495224)
            & _numeric(observed_frame, "heat_low_score").le(0.544212)
        ).fillna(False)
        observed_span = int(observed_steps[-1] - observed_steps[0])
        physical_hours = int(physical.sum())
        contiguous_physical = _longest_true_run(physical.to_numpy(bool), observed_steps)
        release_positions = int(release_domain.sum())
        retrospective_gate = (
            physical_hours >= RETROSPECTIVE_MINIMUM_PHYSICAL_HOURS
            and contiguous_physical >= RETROSPECTIVE_MINIMUM_CONTIGUOUS_PHYSICAL_HOURS
            and observed_span >= RETROSPECTIVE_MINIMUM_OBSERVED_SPAN_HOURS
            and len(observed_steps) >= RETROSPECTIVE_MINIMUM_OBSERVED_POSITIONS
            and release_positions >= MINIMUM_RELEASE_DOMAIN_POSITIONS
        )
        touches_window_edge = bool(
            observed_steps[0] <= 6 or observed_steps[-1] >= forecast_horizon - 6
        )
        scaled_physical = max(
            3,
            min(
                RETROSPECTIVE_MINIMUM_PHYSICAL_HOURS,
                math.ceil(RETROSPECTIVE_MINIMUM_PHYSICAL_HOURS * support / 72.0),
            ),
        )
        forecast_edge_gate = (
            touches_window_edge
            and support >= FORECAST_MINIMUM_SUPPORT_HOURS
            and physical_hours >= scaled_physical
            and contiguous_physical >= scaled_physical
            and release_positions >= MINIMUM_RELEASE_DOMAIN_POSITIONS
        )
        if not (retrospective_gate or forecast_edge_gate):
            continue
        points: list[list[Any]] = []
        for step, (_, row) in zip(steps, group.iterrows(), strict=True):
            points.append([
                int(step),
                round(_finite(row.get("lon")), 3),
                round(_finite(row.get("lat")), 3),
                round(_finite(row.get("max_vort_smoothed")), 2),
                round(_finite(row.get("pressure_deficit_hpa")), 2),
                round(_finite(row.get("min_mslp"), 9999.0), 1),
                int(_finite(row.get("imd_category"), _finite(row.get("imd_category_raw")))),
                "o" if str(row.get("position_source", "observed")).lower() == "observed" else "i",
            ])
        if not points:
            continue
        output.append({
            "member": member,
            "role": role,
            "points": points,
            "start_step": int(points[0][0]),
            "end_step": int(points[-1][0]),
            "observed_support_hours": support,
            "physical_support_positions": physical_hours,
            "contiguous_physical_support_hours": contiguous_physical,
            "release_domain_support_positions": release_positions,
            "publication_gate": "retrospective-equivalent" if retrospective_gate else "forecast-window-edge",
            "max_vorticity": round(max(point[3] for point in points), 2),
            "max_pressure_deficit": round(max(point[4] for point in points), 2),
            "minimum_mslp": round(min(point[5] for point in points), 1),
            "maximum_provisional_category": max(point[6] for point in points),
        })
    output.sort(key=lambda item: (-item["observed_support_hours"], -item["max_vorticity"], item["start_step"]))
    for number, item in enumerate(output, start=1):
        item["id"] = f"{member}-T{number:02d}"
    return output


def track_fields(
    *,
    cycle: datetime,
    steps: Sequence[int],
    member: str,
    role: str,
    latitudes: np.ndarray,
    longitudes: np.ndarray,
    mslp_hpa: np.ndarray,
    vorticity_by_level: Mapping[int, np.ndarray],
    wind_by_level: Mapping[int, tuple[np.ndarray, np.ndarray]],
    wind_10m: tuple[np.ndarray, np.ndarray],
    precip_1h: np.ndarray,
    historical: bool,
) -> ForecastTrackingResult:
    """Run Atlas detection, linking, coalescence, publication and motion checks."""

    def hourly(values: np.ndarray) -> np.ndarray:
        return interpolate_hourly(values, steps, historical=historical)

    times = pd.date_range(
        pd.Timestamp((cycle + timedelta(hours=int(steps[0]))).astimezone(UTC).replace(tzinfo=None)),
        periods=int(steps[-1] - steps[0]) + 1,
        freq="h",
    )
    precip_24h, precip_counts = rolling_24h(precip_1h)
    arrays = {
        "msl_hpa": hourly(mslp_hpa),
        "ws10": np.hypot(hourly(wind_10m[0]), hourly(wind_10m[1])).astype(np.float32),
        "prcp_1h": precip_1h,
        "prcp_24h": precip_24h,
        "prcp_24h_count_grid": precip_counts,
        "prcp_24h_count": np.min(precip_counts.reshape((len(times), -1)), axis=1).astype(np.int16),
    }
    for level in (850, 700, 500):
        arrays[f"vo{level}"] = hourly(vorticity_by_level[level])
        arrays[f"u{level}"] = hourly(wind_by_level[level][0])
        arrays[f"v{level}"] = hourly(wind_by_level[level][1])

    # The detector reconstructs vort_core from the valid levels.
    parameters = load_parameters()
    detector_parameters = with_v53_defaults(parameters["detect"])
    if not historical:
        detector_parameters["partition_precision"] = "float32"
    apply_pressure_level_validity(arrays, detector_parameters)
    score = compute_score_v53(arrays, latitudes, longitudes, detector_parameters)
    with warnings.catch_warnings():
        # Local diagnostic rings at the grid edge may be empty.
        warnings.filterwarnings("ignore", message="Mean of empty slice", category=RuntimeWarning)
        candidates = candidate_frame(arrays, score, times, detector_parameters, latitudes, longitudes)
    if candidates.empty:
        return ForecastTrackingResult(
            [], candidates, pd.DataFrame(columns=EMPTY_ACCEPTED_COLUMNS),
            pd.DataFrame(columns=EMPTY_REJECTED_COLUMNS),
            {"accepted_tracks": 0, "forecast_published_tracks": 0}, [],
        )

    linked = link_candidate_dataframe(candidates, parameters)
    accepted, coalescence_audit = merge_persistent_same_member_coalescences(linked.accepted)
    eligible = _published_tracks(accepted, cycle, member, role, int(steps[-1]))
    tracks, rejections = filter_unphysical_tracks(eligible)
    summary = dict(linked.summary)
    summary["forecast_coalesced_track_tails"] = len(coalescence_audit)
    if coalescence_audit:
        summary["forecast_coalescence_audit"] = coalescence_audit
    summary["forecast_eligible_tracks"] = len(eligible)
    summary["forecast_published_tracks"] = len(tracks)
    summary["forecast_motion_rejections"] = rejections
    return ForecastTrackingResult(tracks, candidates, accepted, linked.rejected, summary, rejections)
