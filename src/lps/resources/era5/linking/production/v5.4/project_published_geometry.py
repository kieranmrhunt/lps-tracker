#!/usr/bin/env python3
"""Minimally project v5.4 published centres onto physical geometry constraints.

This is a post-link publication operation: it cannot add, remove, or reassign a
candidate.  It finds the least-squares adjustment to the existing globally
smoothed trajectory subject to two convex constraints in a local map plane:

* translation speed does not exceed the publication cap; and
* an observed published centre remains within a generous radius of the actual
  detected vorticity/pressure centre.

Posterior rows remain part of the optimization and can therefore absorb a larger
share of a correction than they would under a whole-track blend.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from pyproj import CRS, Transformer


EARTH_RADIUS_KM = 6371.0
METHOD = "minimum_l2_speed_and_detection_residual_projection_v1"


def json_default(value):
	if isinstance(value, np.generic):
		return value.item()
	if isinstance(value, Path):
		return str(value)
	raise TypeError(f"cannot JSON-encode {type(value).__name__}")


def sha256(path: Path) -> str:
	digest = hashlib.sha256()
	with path.open("rb") as stream:
		for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
			digest.update(chunk)
	return digest.hexdigest()


def distance_km(lon1, lat1, lon2, lat2):
	lon1 = np.radians(np.asarray(lon1, dtype=float))
	lon2 = np.radians(np.asarray(lon2, dtype=float))
	lat1 = np.radians(np.asarray(lat1, dtype=float))
	lat2 = np.radians(np.asarray(lat2, dtype=float))
	a = np.sin((lat2 - lat1) / 2.0) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2.0) ** 2
	return EARTH_RADIUS_KM * 2.0 * np.arcsin(np.minimum(1.0, np.sqrt(a)))


def step_speeds_ms(lon: np.ndarray, lat: np.ndarray, hours: np.ndarray) -> np.ndarray:
	if len(lon) < 2:
		return np.empty(0, dtype=float)
	dt = np.diff(hours)
	if np.any(dt <= 0):
		raise ValueError("track timestamps must be strictly increasing")
	return distance_km(lon[:-1], lat[:-1], lon[1:], lat[1:]) / dt * 1000.0 / 3600.0


def acceleration_kmh_per_h(
	lon: np.ndarray,
	lat: np.ndarray,
	hours: np.ndarray,
) -> np.ndarray:
	"""Velocity-change magnitude on the local tangent plane."""
	if len(lon) < 3:
		return np.empty(0, dtype=float)
	dt = np.diff(hours)
	if np.any(dt <= 0):
		raise ValueError("track timestamps must be strictly increasing")
	mean_lat = 0.5 * (lat[1:] + lat[:-1])
	dx = np.diff(lon) * 111.32 * np.cos(np.radians(mean_lat))
	dy = np.diff(lat) * 110.57
	u = dx / dt
	v = dy / dt
	acceleration_dt = 0.5 * (dt[1:] + dt[:-1])
	return np.hypot(np.diff(u), np.diff(v)) / acceleration_dt


def project_chain(
	qx: np.ndarray,
	qy: np.ndarray,
	hours: np.ndarray,
	anchor_indices: np.ndarray,
	anchor_x: np.ndarray,
	anchor_y: np.ndarray,
	max_speed_ms: float,
	max_anchor_residual_km: float,
	*,
	max_acceleration_kmh_per_h: float | None = None,
	max_iterations: int = 20_000,
	tolerance_km: float = 1.0e-7,
) -> tuple[np.ndarray, np.ndarray, int]:
	"""Dykstra projection onto speed, acceleration, and anchor balls."""
	x = np.asarray(qx, dtype=float).copy()
	y = np.asarray(qy, dtype=float).copy()
	n = len(x)
	if n != len(y) or n != len(hours):
		raise ValueError("coordinate/time arrays differ in length")
	if n == 0:
		return x, y, 0
	dt = np.diff(hours)
	if np.any(dt <= 0):
		raise ValueError("track timestamps must be strictly increasing")
	maximum_step_km = max_speed_ms * 3.6 * dt
	speed_correction = np.zeros((n - 1, 4), dtype=float)
	acceleration_correction = np.zeros((max(0, n - 2), 6), dtype=float)
	anchor_correction = np.zeros((len(anchor_indices), 2), dtype=float)

	for iteration in range(1, max_iterations + 1):
		for i, limit in enumerate(maximum_step_km):
			y1 = np.array([x[i], y[i]]) + speed_correction[i, :2]
			y2 = np.array([x[i + 1], y[i + 1]]) + speed_correction[i, 2:]
			delta = y2 - y1
			distance = float(np.hypot(delta[0], delta[1]))
			if distance > limit:
				midpoint = 0.5 * (y1 + y2)
				half = 0.5 * limit * delta / distance
				z1, z2 = midpoint - half, midpoint + half
			else:
				z1, z2 = y1, y2
			speed_correction[i, :2] = y1 - z1
			speed_correction[i, 2:] = y2 - z2
			x[i], y[i] = z1
			x[i + 1], y[i + 1] = z2

		if max_acceleration_kmh_per_h is not None:
			for i in range(n - 2):
				left_dt = float(dt[i])
				right_dt = float(dt[i + 1])
				acceleration_dt = 0.5 * (left_dt + right_dt)
				coefficients = np.array([
					1.0 / (left_dt * acceleration_dt),
					-(1.0 / left_dt + 1.0 / right_dt) / acceleration_dt,
					1.0 / (right_dt * acceleration_dt),
				])
				points = np.array([
					[x[i], y[i]],
					[x[i + 1], y[i + 1]],
					[x[i + 2], y[i + 2]],
				])
				points += acceleration_correction[i].reshape(3, 2)
				value = (coefficients[:, None] * points).sum(axis=0)
				magnitude = float(np.hypot(value[0], value[1]))
				if magnitude > max_acceleration_kmh_per_h:
					target = value * (max_acceleration_kmh_per_h / magnitude)
					excess = value - target
					denominator = float(np.sum(coefficients ** 2))
					projected = (
						points
						- coefficients[:, None] * excess[None, :] / denominator
					)
				else:
					projected = points
				acceleration_correction[i] = (points - projected).reshape(6)
				x[i:i + 3] = projected[:, 0]
				y[i:i + 3] = projected[:, 1]

		for j, index in enumerate(anchor_indices):
			point = np.array([x[index], y[index]]) + anchor_correction[j]
			anchor = np.array([anchor_x[j], anchor_y[j]])
			delta = point - anchor
			distance = float(np.hypot(delta[0], delta[1]))
			if distance > max_anchor_residual_km:
				projected = anchor + delta * (max_anchor_residual_km / distance)
			else:
				projected = point
			anchor_correction[j] = point - projected
			x[index], y[index] = projected

		if iteration % 10 == 0 or iteration == 1:
			step = np.hypot(np.diff(x), np.diff(y))
			anchor_distance = np.hypot(x[anchor_indices] - anchor_x, y[anchor_indices] - anchor_y)
			violations = [
				float(np.max(step - maximum_step_km, initial=0.0)),
				float(np.max(anchor_distance - max_anchor_residual_km, initial=0.0)),
			]
			if max_acceleration_kmh_per_h is not None and n >= 3:
				velocity_x = np.diff(x) / dt
				velocity_y = np.diff(y) / dt
				acceleration_dt = 0.5 * (dt[1:] + dt[:-1])
				acceleration = np.hypot(
					np.diff(velocity_x),
					np.diff(velocity_y),
				) / acceleration_dt
				violations.append(
					float(
						np.max(
							acceleration - max_acceleration_kmh_per_h,
							initial=0.0,
						)
					)
				)
			violation = max(violations)
			if violation <= tolerance_km:
				return x, y, iteration
	raise RuntimeError(f"geometry projection failed to converge after {max_iterations} iterations")


def velocity_ms(lon: np.ndarray, lat: np.ndarray, hours: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
	n = len(lon)
	u = np.full(n, np.nan, dtype=float)
	v = np.full(n, np.nan, dtype=float)
	if n < 2:
		return u, v
	left = np.maximum(np.arange(n) - 1, 0)
	right = np.minimum(np.arange(n) + 1, n - 1)
	dt = hours[right] - hours[left]
	mean_lat = 0.5 * (lat[right] + lat[left])
	dx = (lon[right] - lon[left]) * 111.32 * np.cos(np.radians(mean_lat))
	dy = (lat[right] - lat[left]) * 110.57
	valid = dt > 0
	u[valid] = dx[valid] / dt[valid] / 3.6
	v[valid] = dy[valid] / dt[valid] / 3.6
	return u, v


def main() -> None:
	parser = argparse.ArgumentParser()
	parser.add_argument("--input", type=Path, required=True)
	parser.add_argument("--out", type=Path, required=True)
	parser.add_argument("--summary", type=Path, required=True)
	parser.add_argument("--speed-cap-ms", type=float, default=29.5)
	parser.add_argument(
		"--maximum-acceleration-kmh-per-h",
		type=float,
		help="Optional convex cap on hourly velocity-vector change.",
	)
	parser.add_argument("--maximum-observed-residual-km", type=float, default=125.0)
	args = parser.parse_args()
	for path in (args.out, args.summary):
		if path.exists():
			raise FileExistsError(path)
		path.parent.mkdir(parents=True, exist_ok=True)

	frame = pd.read_parquet(args.input)
	required = {
		"track_id", "time", "lon", "lat", "lon_detected", "lat_detected", "lon_smooth", "lat_smooth",
		"position_source", "candidate_uid",
	}
	missing = sorted(required - set(frame.columns))
	if missing:
		raise KeyError(f"input is missing columns: {missing}")
	frame["_time"] = pd.to_datetime(frame["time"], utc=True)
	frame.sort_values(["track_id", "_time"], inplace=True)
	frame.reset_index(drop=True, inplace=True)
	if frame.duplicated(["track_id", "_time"]).any():
		raise ValueError("input contains duplicate track/time rows")

	n = len(frame)
	input_tracks = int(frame.track_id.nunique())
	input_identity_time = frame[["track_id", "time"]].copy()
	input_candidate_uids = frame["candidate_uid"].copy()
	old_lon = frame["lon"].to_numpy(float).copy()
	old_lat = frame["lat"].to_numpy(float).copy()
	final_lon = old_lon.copy()
	final_lat = old_lat.copy()
	track_u = np.full(n, np.nan, dtype=float)
	track_v = np.full(n, np.nan, dtype=float)
	adjusted = np.zeros(n, dtype=bool)
	iterations = np.zeros(n, dtype=np.int32)
	track_records: list[dict[str, float | int | bool]] = []

	# A small planar margin absorbs the sub-percent difference between the local
	# map projection used by the convex solver and the final haversine QA.
	# A local azimuthal-equidistant plane is not exactly distance preserving
	# away from its centre.  One percent headroom keeps the final authoritative
	# haversine speed below the requested cap even for long regional tracks.
	planar_speed_cap = args.speed_cap_ms * 0.99
	planar_acceleration_cap = (
		args.maximum_acceleration_kmh_per_h * 0.99
		if args.maximum_acceleration_kmh_per_h is not None else None
	)
	planar_residual_cap = args.maximum_observed_residual_km * 0.995
	for track_id, group in frame.groupby("track_id", sort=False):
		idx = group.index.to_numpy()
		time = group["_time"].to_numpy(dtype="datetime64[ns]")
		hours = (time - time[0]).astype("timedelta64[ns]").astype(np.int64) / 3.6e12
		lon = group["lon"].to_numpy(float)
		lat = group["lat"].to_numpy(float)
		observed = group["position_source"].astype(str).str.lower().eq("observed").to_numpy()
		obs_local = np.flatnonzero(observed)
		if not len(obs_local):
			raise ValueError(f"track {track_id} has no observed positions")
		detected_lon = group.loc[observed, "lon_detected"].to_numpy(float)
		detected_lat = group.loc[observed, "lat_detected"].to_numpy(float)
		before_speed = float(np.max(step_speeds_ms(lon, lat, hours), initial=0.0))
		before_acceleration = float(
			np.max(acceleration_kmh_per_h(lon, lat, hours), initial=0.0)
		)
		before_residual = float(np.max(distance_km(lon[obs_local], lat[obs_local], detected_lon, detected_lat), initial=0.0))
		needs_projection = (
			before_speed > args.speed_cap_ms
			or before_residual > args.maximum_observed_residual_km
			or (
				args.maximum_acceleration_kmh_per_h is not None
				and before_acceleration > args.maximum_acceleration_kmh_per_h
			)
		)
		used_iterations = 0
		if needs_projection:
			lat0 = float(np.mean(lat))
			lon0 = float(np.mean(lon))
			local_crs = CRS.from_proj4(
				f"+proj=aeqd +lat_0={lat0:.10f} +lon_0={lon0:.10f} +datum=WGS84 +units=m +no_defs"
			)
			forward = Transformer.from_crs("EPSG:4326", local_crs, always_xy=True)
			inverse = Transformer.from_crs(local_crs, "EPSG:4326", always_xy=True)
			x, y = forward.transform(lon, lat)
			anchor_x, anchor_y = forward.transform(detected_lon, detected_lat)
			try:
				x, y, used_iterations = project_chain(
					np.asarray(x) / 1000.0, np.asarray(y) / 1000.0, hours, obs_local,
					np.asarray(anchor_x) / 1000.0, np.asarray(anchor_y) / 1000.0,
					planar_speed_cap, planar_residual_cap,
					max_acceleration_kmh_per_h=planar_acceleration_cap,
				)
			except RuntimeError as exc:
				raise RuntimeError(f"track {track_id}: {exc}") from exc
			lon, lat = inverse.transform(x * 1000.0, y * 1000.0)
			lon = np.asarray(lon, dtype=float)
			lat = np.asarray(lat, dtype=float)
			final_lon[idx] = lon
			final_lat[idx] = lat
			moved = distance_km(old_lon[idx], old_lat[idx], lon, lat) > 1.0e-6
			adjusted[idx] = moved
			iterations[idx] = used_iterations
		u, v = velocity_ms(lon, lat, hours)
		track_u[idx], track_v[idx] = u, v
		after_speed = float(np.max(step_speeds_ms(lon, lat, hours), initial=0.0))
		after_acceleration = float(
			np.max(acceleration_kmh_per_h(lon, lat, hours), initial=0.0)
		)
		after_residual = float(np.max(distance_km(lon[obs_local], lat[obs_local], detected_lon, detected_lat), initial=0.0))
		track_records.append({
			"track_id": int(track_id), "rows": int(len(group)), "projected": bool(needs_projection),
			"iterations": int(used_iterations), "before_max_speed_ms": before_speed,
			"after_max_speed_ms": after_speed, "before_max_observed_residual_km": before_residual,
			"after_max_observed_residual_km": after_residual,
			"before_max_acceleration_kmh_per_h": before_acceleration,
			"after_max_acceleration_kmh_per_h": after_acceleration,
		})

	frame["lon_smooth_global_v54"] = frame["lon_smooth"].to_numpy(float)
	frame["lat_smooth_global_v54"] = frame["lat_smooth"].to_numpy(float)
	frame["lon_smooth"] = final_lon
	frame["lat_smooth"] = final_lat
	frame["lon"] = final_lon
	frame["lat"] = final_lat
	frame["track_u_ms"] = track_u
	frame["track_v_ms"] = track_v
	frame["geometry_method"] = METHOD
	frame["geometry_speed_cap_ms"] = float(args.speed_cap_ms)
	frame["geometry_acceleration_cap_kmh_per_h"] = (
		float(args.maximum_acceleration_kmh_per_h)
		if args.maximum_acceleration_kmh_per_h is not None else np.nan
	)
	frame["geometry_maximum_observed_residual_km"] = float(args.maximum_observed_residual_km)
	frame["geometry_projection_adjusted"] = adjusted
	frame["geometry_projection_iterations"] = iterations
	observed = frame["position_source"].astype(str).str.lower().eq("observed").to_numpy()
	residual = np.full(n, np.nan, dtype=float)
	residual[observed] = distance_km(
		frame.loc[observed, "lon_detected"], frame.loc[observed, "lat_detected"],
		final_lon[observed], final_lat[observed],
	)
	frame["centre_residual_km"] = residual
	frame.drop(columns="_time", inplace=True)
	frame.to_parquet(args.out, index=False, compression="zstd")

	track = pd.DataFrame(track_records)
	move = distance_km(old_lon, old_lat, final_lon, final_lat)
	new_max_speed = float(track.after_max_speed_ms.max())
	new_max_acceleration = float(track.after_max_acceleration_kmh_per_h.max())
	new_max_residual = float(track.after_max_observed_residual_km.max())
	checks = {
		"row_count_unchanged": len(frame) == n,
		"track_count_unchanged": frame.track_id.nunique() == input_tracks,
		"identity_times_unchanged": frame[["track_id", "time"]].equals(input_identity_time),
		"candidate_uids_unchanged": frame["candidate_uid"].equals(input_candidate_uids),
		"observed_candidate_uids_present": frame.loc[observed, "candidate_uid"].notna().all(),
		"one_row_per_track_time": not frame.duplicated(["track_id", "time"]).any(),
		"maximum_speed_within_cap": new_max_speed <= args.speed_cap_ms + 1.0e-6,
		"maximum_observed_residual_within_cap": new_max_residual <= args.maximum_observed_residual_km + 1.0e-6,
	}
	if args.maximum_acceleration_kmh_per_h is not None:
		checks["maximum_acceleration_within_cap"] = (
			new_max_acceleration
			<= args.maximum_acceleration_kmh_per_h + 1.0e-4
		)
	summary = {
		"schema": "lps-v5.4-publication-geometry-v1", "status": "pass" if all(checks.values()) else "fail",
		"completed_at_utc": datetime.now(timezone.utc).isoformat(), "method": METHOD,
		"speed_cap_ms": args.speed_cap_ms, "maximum_observed_residual_km": args.maximum_observed_residual_km,
		"maximum_acceleration_kmh_per_h": args.maximum_acceleration_kmh_per_h,
		"checks": checks,
		"input": {"path": str(args.input.resolve()), "sha256": sha256(args.input)},
		"output": {"path": str(args.out.resolve()), "sha256": sha256(args.out), "rows": n, "tracks": input_tracks},
		"statistics": {
			"tracks_projected": int(track.projected.sum()), "rows_adjusted": int(adjusted.sum()),
			"maximum_projection_iterations": int(track.iterations.max()),
			"maximum_published_speed_ms": new_max_speed,
			"maximum_published_acceleration_kmh_per_h": new_max_acceleration,
			"maximum_observed_residual_km": new_max_residual,
			"median_adjustment_km_all_rows": float(np.median(move)),
			"p99_adjustment_km_all_rows": float(np.quantile(move, 0.99)),
			"maximum_adjustment_km": float(np.max(move)),
			"observed_median_residual_from_detection_km": float(np.median(residual[observed])),
			"observed_p99_residual_from_detection_km": float(np.quantile(residual[observed], 0.99)),
		},
	}
	args.summary.write_text(json.dumps(summary, indent=2, sort_keys=True, default=json_default) + "\n")
	print(json.dumps(summary, indent=2, sort_keys=True, default=json_default))
	if summary["status"] != "pass":
		raise SystemExit(1)


if __name__ == "__main__":
	main()
