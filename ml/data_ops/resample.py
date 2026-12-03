"""Exact 100 ms (10 Hz) timestamp-grid resampling without integer frame-stepping (`FR-01`).

Metrica feeds arrive at 25 Hz (40 ms step; 2.5x ratio to 10 Hz). Resampling linearly
interpolates positions and pre-computed native-rate derivatives onto exact integer
multiples of 100 ms, refusing to bridge NaN gaps or extrapolate beyond source bounds.
"""

from __future__ import annotations

import math

import numpy as np


def build_10hz_grid_ms(
    t_ms_start: int | float, t_ms_end: int | float, step_ms: int = 100
) -> np.ndarray:
    """Build exact integer-millisecond 10 Hz grid ``[ceil(t0/100)*100, ..., floor(t1/100)*100]``."""
    start = int(math.ceil(float(t_ms_start) / step_ms)) * step_ms
    end = int(math.floor(float(t_ms_end) / step_ms)) * step_ms
    if end < start:
        return np.empty(0, dtype=np.int64)
    return np.arange(start, end + 1, step_ms, dtype=np.int64)


def resample_to_grid(
    t_ms_src: np.ndarray,
    values: np.ndarray,
    t_ms_grid: np.ndarray,
    max_src_step_ms: float = 45.0,
) -> np.ndarray:
    """Linearly interpolate ``values`` onto ``t_ms_grid`` without bridging gaps.

    A grid timestamp ``g`` is assigned an interpolated value only if its left and right
    bracketing source timestamps satisfy ``t_right - t_left <= max_src_step_ms`` and both
    bracketing values are finite (or ``g`` matches a finite source timestamp exactly).

    Args:
        t_ms_src: Strictly ascending source timestamps in milliseconds, shape ``(M,)``.
        values: Source float array, shape ``(M,)``.
        t_ms_grid: Target 100 ms grid in milliseconds, shape ``(K,)``.
        max_src_step_ms: Maximum allowable spacing between adjacent source frames
            (default ``45.0`` ms for 25 Hz / 40 ms native Metrica data).

    Returns:
        Float64 array of shape ``(K,)`` on ``t_ms_grid``.
    """
    src_t = np.asarray(t_ms_src, dtype=np.float64)
    src_v = np.asarray(values, dtype=np.float64)
    grid = np.asarray(t_ms_grid, dtype=np.float64)
    out = np.full(len(grid), np.nan, dtype=np.float64)
    if len(src_t) == 0 or len(grid) == 0:
        return out

    idx_right = np.searchsorted(src_t, grid, side="left")

    # Exact timestamp hits
    in_range = idx_right < len(src_t)
    exact = np.zeros(len(grid), dtype=bool)
    exact[in_range] = np.abs(src_t[idx_right[in_range]] - grid[in_range]) <= 1e-6
    if exact.any():
        out[exact] = src_v[idx_right[exact]]

    # Strictly interior interpolation
    interior = (~exact) & (idx_right > 0) & (idx_right < len(src_t))
    if interior.any():
        r_idx = idx_right[interior]
        l_idx = r_idx - 1
        t_l = src_t[l_idx]
        t_r = src_t[r_idx]
        v_l = src_v[l_idx]
        v_r = src_v[r_idx]
        span = t_r - t_l
        valid = (span > 0.0) & (span <= max_src_step_ms) & np.isfinite(v_l) & np.isfinite(v_r)
        if valid.any():
            alpha = (grid[interior][valid] - t_l[valid]) / span[valid]
            vals = v_l[valid] + alpha * (v_r[valid] - v_l[valid])
            interior_positions = np.flatnonzero(interior)
            out[interior_positions[valid]] = vals

    return out


def resample_bool_to_grid(
    t_ms_src: np.ndarray,
    flags: np.ndarray,
    t_ms_grid: np.ndarray,
    max_src_step_ms: float = 45.0,
) -> np.ndarray:
    """Resample boolean flags onto ``t_ms_grid`` (True if either bracketing source sample is True)."""
    src_t = np.asarray(t_ms_src, dtype=np.float64)
    src_f = np.asarray(flags, dtype=bool)
    grid = np.asarray(t_ms_grid, dtype=np.float64)
    out = np.zeros(len(grid), dtype=bool)
    if len(src_t) == 0 or len(grid) == 0:
        return out

    idx_right = np.searchsorted(src_t, grid, side="left")
    in_range = idx_right < len(src_t)
    exact = np.zeros(len(grid), dtype=bool)
    exact[in_range] = np.abs(src_t[idx_right[in_range]] - grid[in_range]) <= 1e-6
    if exact.any():
        out[exact] = src_f[idx_right[exact]]

    interior = (~exact) & (idx_right > 0) & (idx_right < len(src_t))
    if interior.any():
        r_idx = idx_right[interior]
        l_idx = r_idx - 1
        span = src_t[r_idx] - src_t[l_idx]
        valid = (span > 0.0) & (span <= max_src_step_ms)
        if valid.any():
            interior_positions = np.flatnonzero(interior)
            out[interior_positions[valid]] = src_f[l_idx[valid]] | src_f[r_idx[valid]]

    return out


def reindex_10hz_series(
    t_ms_src: np.ndarray,
    values: np.ndarray,
    t_ms_grid: np.ndarray,
    tolerance_ms: int = 20,
) -> np.ndarray:
    """Reindex an already-10 Hz series onto the full 100 ms grid, leaving missing steps as NaN."""
    src_t = np.asarray(t_ms_src, dtype=np.int64)
    src_v = np.asarray(values, dtype=np.float64)
    grid = np.asarray(t_ms_grid, dtype=np.int64)
    out = np.full(len(grid), np.nan, dtype=np.float64)
    if len(src_t) == 0 or len(grid) == 0:
        return out

    # Map each source timestamp to nearest 100 ms bin
    snapped = np.rint(src_t / 100.0).astype(np.int64) * 100
    pos = np.searchsorted(grid, snapped)
    in_bounds = (pos >= 0) & (pos < len(grid))
    matched = np.zeros(len(src_t), dtype=bool)
    matched[in_bounds] = (grid[pos[in_bounds]] == snapped[in_bounds]) & (
        np.abs(src_t[in_bounds] - snapped[in_bounds]) <= tolerance_ms
    )
    out[pos[matched]] = src_v[matched]
    return out
