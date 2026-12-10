"""Gridded wind operations shared by the tracking workflows."""
from __future__ import annotations

import numpy as np

EARTH_RADIUS_M = 6_371_008.8


def relative_vorticity_x1e5(
    u: np.ndarray,
    v: np.ndarray,
    *,
    latitudes: np.ndarray,
    longitudes: np.ndarray,
) -> np.ndarray:
    """Return spherical relative vorticity in 10^-5 s^-1.

    The final two axes of ``u`` and ``v`` must be latitude and longitude.
    This uses the full spherical
    expression, including the metric term in ``d(u cos(phi))/dphi``.
    """

    eastward = np.asarray(u, dtype=np.float64)
    northward = np.asarray(v, dtype=np.float64)
    if eastward.shape != northward.shape or eastward.ndim < 2:
        raise ValueError("u and v must have the same shape with latitude/longitude last")
    latitudes = np.asarray(latitudes, dtype=np.float64)
    longitudes = np.asarray(longitudes, dtype=np.float64)
    if eastward.shape[-2:] != (len(latitudes), len(longitudes)):
        raise ValueError("wind array does not match the supplied latitude/longitude axes")
    phi = np.deg2rad(latitudes)
    lam = np.deg2rad(longitudes)
    cos_phi = np.cos(phi)
    metric_shape = (1,) * (eastward.ndim - 2) + (len(phi), 1)
    cos_grid = cos_phi.reshape(metric_shape)
    dv_dlambda = np.gradient(northward, lam, axis=-1, edge_order=2)
    ducos_dphi = np.gradient(eastward * cos_grid, phi, axis=-2, edge_order=2)
    with np.errstate(invalid="ignore", divide="ignore"):
        vorticity = (dv_dlambda - ducos_dphi) / (EARTH_RADIUS_M * cos_grid)
    return (vorticity * 1.0e5).astype(np.float32)


def interpolate_hourly(values, steps, *, historical=False):
    """Interpolate between native frames, keeping missing values explicit.

    Historical wind-only and TIGGE workflows include the original 0 * NaN
    arithmetic at a native frame. New runs always copy native frames directly.
    """
    source = np.asarray(values, dtype=np.float32)
    times = np.asarray(steps)
    if (times.ndim != 1 or not times.size or source.ndim < 1
            or len(source) != len(times) or not np.isfinite(times).all()
            or (times != np.floor(times)).any()):
        raise ValueError("Expected a time-first array with one integer lead per frame")
    times = times.astype(np.int64)
    gaps = np.diff(times)
    if times[0] < 0 or (gaps < 1).any() or (gaps > 6).any():
        raise ValueError("Lead hours must increase in steps of 1–6 hours from a non-negative lead")
    times -= times[0]
    result = np.empty((int(times[-1]) + 1,) + source.shape[1:], dtype=np.float32)
    for i, width in enumerate(gaps):
        for h in range(int(width)):
            if not historical and not h:
                result[times[i]] = source[i]
            else:
                weight = np.float32(h / width)
                result[times[i] + h] = source[i] * (1.0 - weight) + source[i + 1] * weight
    result[-1] = source[-1]
    return result
