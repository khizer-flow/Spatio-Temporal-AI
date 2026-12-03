"""Native-rate glitch filtering, short-gap interpolation, Savitzky-Golay kinematics, and clamping.

All kinematic functions operate in SI units (meters, seconds, m/s, m/s^2) on a single
entity within a single match period so derivatives never cross period boundaries.
"""

from __future__ import annotations

import numpy as np
from scipy.signal import savgol_filter

from ml.data_ops.config import DataOpsSettings


def remove_glitches(
    t_s: np.ndarray,
    x: np.ndarray,
    y: np.ndarray,
    max_speed: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Replace physically impossible teleportation jumps with ``NaN``.

    Uses an anchor-based sequential check so a single-frame spike is removed without
    falsely rejecting the valid sample immediately following it.

    Args:
        t_s: Monotonic timestamps in seconds, shape ``(N,)``.
        x: X coordinates in meters, shape ``(N,)``.
        y: Y coordinates in meters, shape ``(N,)``.
        max_speed: Glitch threshold in m/s.

    Returns:
        Tuple ``(x_clean, y_clean, glitch_mask)``.
    """
    x_out = np.asarray(x, dtype=np.float64).copy()
    y_out = np.asarray(y, dtype=np.float64).copy()
    t_arr = np.asarray(t_s, dtype=np.float64)
    n = len(t_arr)
    glitch_mask = np.zeros(n, dtype=bool)

    last_valid = -1
    for i in range(n):
        if not (np.isfinite(x_out[i]) and np.isfinite(y_out[i])):
            continue
        if last_valid >= 0:
            dt = t_arr[i] - t_arr[last_valid]
            if dt > 0.0:
                dist = float(np.hypot(x_out[i] - x_out[last_valid], y_out[i] - y_out[last_valid]))
                if dist / dt > max_speed:
                    x_out[i] = np.nan
                    y_out[i] = np.nan
                    glitch_mask[i] = True
                    continue
        last_valid = i

    return x_out, y_out, glitch_mask


def interpolate_short_gaps(
    t_s: np.ndarray,
    values: np.ndarray,
    max_gap_s: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Linearly interpolate interior ``NaN`` gaps whose span is at most ``max_gap_s``.

    Never extrapolates leading/trailing NaNs and leaves gaps exceeding ``max_gap_s`` as ``NaN``.

    Args:
        t_s: Monotonic timestamps in seconds, shape ``(N,)``.
        values: 1-D coordinate series in meters, shape ``(N,)``.
        max_gap_s: Maximum bridgeable gap duration in seconds.

    Returns:
        Tuple ``(filled_values, interpolated_mask)``.
    """
    t_arr = np.asarray(t_s, dtype=np.float64)
    out = np.asarray(values, dtype=np.float64).copy()
    n = len(out)
    interp_mask = np.zeros(n, dtype=bool)
    if n == 0:
        return out, interp_mask

    finite = np.isfinite(out)
    if finite.all() or not finite.any():
        return out, interp_mask

    valid_idx = np.flatnonzero(finite)
    for k in range(len(valid_idx) - 1):
        left = int(valid_idx[k])
        right = int(valid_idx[k + 1])
        if right - left <= 1:
            continue
        gap_s = float(t_arr[right] - t_arr[left])
        if gap_s <= max_gap_s + 1e-9:
            sl = slice(left + 1, right)
            out[sl] = np.interp(t_arr[sl], [t_arr[left], t_arr[right]], [out[left], out[right]])
            interp_mask[sl] = True

    return out, interp_mask


def _odd_window_frames(window_s: float, hz: float, polyorder: int) -> int:
    """Compute the nearest odd window length >= ``polyorder + 2`` for ``window_s * hz``."""
    raw = max(int(round(window_s * hz)), polyorder + 2)
    if raw % 2 == 0:
        raw += 1
    return max(raw, polyorder + 2 + ((polyorder + 2) % 2 == 0))


def _contiguous_segments(mask: np.ndarray) -> list[tuple[int, int]]:
    """Return ``(start, end_exclusive)`` index pairs for contiguous ``True`` runs."""
    if len(mask) == 0:
        return []
    padded = np.concatenate(([False], mask, [False]))
    diffs = np.diff(padded.astype(np.int8))
    starts = np.flatnonzero(diffs == 1)
    ends = np.flatnonzero(diffs == -1)
    return [(int(s), int(e)) for s, e in zip(starts, ends, strict=True)]


def savgol_kinematics(
    t_s: np.ndarray,
    x: np.ndarray,
    y: np.ndarray,
    window_s: float,
    polyorder: int = 2,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute smoothed positions, velocities, and accelerations on contiguous valid segments.

    Args:
        t_s: Uniformly spaced timestamps in seconds (native rate), shape ``(N,)``.
        x: X positions in meters, shape ``(N,)``.
        y: Y positions in meters, shape ``(N,)``.
        window_s: Savitzky-Golay window duration in seconds.
        polyorder: Polynomial order (default ``2``).

    Returns:
        Tuple ``(x_smooth, y_smooth, vx, vy, ax, ay)`` in SI units.
    """
    t_arr = np.asarray(t_s, dtype=np.float64)
    x_arr = np.asarray(x, dtype=np.float64)
    y_arr = np.asarray(y, dtype=np.float64)
    n = len(t_arr)

    x_s = np.full(n, np.nan, dtype=np.float64)
    y_s = np.full(n, np.nan, dtype=np.float64)
    vx = np.full(n, np.nan, dtype=np.float64)
    vy = np.full(n, np.nan, dtype=np.float64)
    ax = np.full(n, np.nan, dtype=np.float64)
    ay = np.full(n, np.nan, dtype=np.float64)

    if n == 0:
        return x_s, y_s, vx, vy, ax, ay

    diffs = np.diff(t_arr)
    pos_diffs = diffs[diffs > 0]
    dt = float(np.median(pos_diffs)) if len(pos_diffs) > 0 else 0.1
    hz = 1.0 / dt
    win = _odd_window_frames(window_s, hz, polyorder)

    valid = np.isfinite(x_arr) & np.isfinite(y_arr)
    for start, end in _contiguous_segments(valid):
        seg_len = end - start
        xs = x_arr[start:end]
        ys = y_arr[start:end]
        ts = t_arr[start:end]

        if seg_len >= win:
            x_s[start:end] = savgol_filter(xs, win, polyorder, deriv=0, delta=dt)
            y_s[start:end] = savgol_filter(ys, win, polyorder, deriv=0, delta=dt)
            vx[start:end] = savgol_filter(xs, win, polyorder, deriv=1, delta=dt)
            vy[start:end] = savgol_filter(ys, win, polyorder, deriv=1, delta=dt)
            ax[start:end] = savgol_filter(xs, win, polyorder, deriv=2, delta=dt)
            ay[start:end] = savgol_filter(ys, win, polyorder, deriv=2, delta=dt)
        elif seg_len >= 3:
            x_s[start:end] = xs
            y_s[start:end] = ys
            vx_seg = np.gradient(xs, ts)
            vy_seg = np.gradient(ys, ts)
            vx[start:end] = vx_seg
            vy[start:end] = vy_seg
            ax[start:end] = np.gradient(vx_seg, ts)
            ay[start:end] = np.gradient(vy_seg, ts)
        else:
            x_s[start:end] = xs
            y_s[start:end] = ys

    return x_s, y_s, vx, vy, ax, ay


def clamp_magnitude(
    vx: np.ndarray,
    vy: np.ndarray,
    vmax: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Clamp 2-D vector magnitudes to ``vmax`` while preserving direction."""
    vx_out = np.asarray(vx, dtype=np.float64).copy()
    vy_out = np.asarray(vy, dtype=np.float64).copy()
    mag = np.hypot(vx_out, vy_out)
    clamped = np.isfinite(mag) & (mag > vmax)
    if clamped.any():
        scale = vmax / mag[clamped]
        vx_out[clamped] *= scale
        vy_out[clamped] *= scale
    return vx_out, vy_out, clamped


def compute_entity_kinematics(
    t_s: np.ndarray,
    x: np.ndarray,
    y: np.ndarray,
    is_ball: bool,
    settings: DataOpsSettings,
) -> dict[str, np.ndarray]:
    """Run full glitch -> short-gap interpolation -> Savitzky-Golay -> clamp pipeline for one entity."""
    glitch_limit = settings.ball_glitch_speed if is_ball else settings.player_glitch_speed
    max_gap = settings.max_gap_s_ball if is_ball else settings.max_gap_s_player
    window_s = settings.savgol_window_s_ball if is_ball else settings.savgol_window_s_player

    x_g, y_g, glitch_mask = remove_glitches(t_s, x, y, max_speed=glitch_limit)
    x_i, ix_mask = interpolate_short_gaps(t_s, x_g, max_gap_s=max_gap)
    y_i, iy_mask = interpolate_short_gaps(t_s, y_g, max_gap_s=max_gap)
    interp_mask = ix_mask | iy_mask

    x_s, y_s, vx, vy, ax, ay = savgol_kinematics(
        t_s, x_i, y_i, window_s=window_s, polyorder=settings.savgol_polyorder
    )

    vmax = settings.ball_vmax if is_ball else settings.player_vmax
    vx, vy, v_clamped = clamp_magnitude(vx, vy, vmax=vmax)

    if is_ball:
        # Ball kicks are near-impulses; do not clamp ball acceleration.
        a_clamped = np.zeros_like(v_clamped, dtype=bool)
    else:
        ax, ay, a_clamped = clamp_magnitude(ax, ay, vmax=settings.player_amax)

    speed = np.hypot(vx, vy)
    return {
        "x": x_s,
        "y": y_s,
        "vx": vx,
        "vy": vy,
        "ax": ax,
        "ay": ay,
        "speed": speed,
        "glitch_mask": glitch_mask,
        "was_interpolated": interp_mask,
        "was_clamped": v_clamped | a_clamped,
    }
