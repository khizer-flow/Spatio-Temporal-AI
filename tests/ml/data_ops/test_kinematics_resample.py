"""Unit tests for ``ml.data_ops.kinematics`` and ``ml.data_ops.resample``."""

from __future__ import annotations

import numpy as np

from ml.data_ops.config import DataOpsSettings
from ml.data_ops.kinematics import (
    clamp_magnitude,
    compute_entity_kinematics,
    interpolate_short_gaps,
    remove_glitches,
    savgol_kinematics,
)
from ml.data_ops.resample import (
    build_10hz_grid_ms,
    reindex_10hz_series,
    resample_bool_to_grid,
    resample_to_grid,
)


def test_interpolate_short_and_long_gaps_no_edge_extrapolation() -> None:
    t = np.arange(0, 20, dtype=np.float64) * 0.1
    vals = t * 2.0
    vals[0] = np.nan  # leading edge -> must stay NaN
    vals[-1] = np.nan  # trailing edge -> must stay NaN
    vals[4:6] = np.nan  # 0.3s span (3->6) <= 0.5s -> filled
    vals[10:17] = np.nan  # 0.8s span (9->17) > 0.5s -> stays NaN

    filled, mask = interpolate_short_gaps(t, vals, max_gap_s=0.5)
    assert np.isnan(filled[0]) and np.isnan(filled[-1])
    assert mask[4] and mask[5]
    np.testing.assert_allclose(filled[4:6], [0.8, 1.0])
    assert np.all(np.isnan(filled[10:17]))
    assert not mask[10:17].any()


def test_remove_glitches_removes_spike_only() -> None:
    t = np.arange(0, 10, dtype=np.float64) * 0.1
    x = t * 5.0
    y = np.zeros_like(t)
    x[4] = 50.0  # teleport spike

    xc, yc, gmask = remove_glitches(t, x, y, max_speed=14.0)
    assert gmask[4]
    assert int(gmask.sum()) == 1
    assert np.isnan(xc[4]) and np.isnan(yc[4])
    assert np.isfinite(xc[5])


def test_savgol_constant_velocity_and_constant_acceleration() -> None:
    t = np.arange(0, 50, dtype=np.float64) * 0.04  # 25 Hz
    # Constant velocity: v = (4.0, -3.0), a = (0, 0)
    x = 4.0 * t + 1.0
    y = -3.0 * t + 2.0
    _, _, vx, vy, ax, ay = savgol_kinematics(t, x, y, window_s=0.5, polyorder=2)
    np.testing.assert_allclose(vx[5:-5], 4.0, atol=1e-5)
    np.testing.assert_allclose(vy[5:-5], -3.0, atol=1e-5)
    np.testing.assert_allclose(ax[5:-5], 0.0, atol=1e-4)
    np.testing.assert_allclose(ay[5:-5], 0.0, atol=1e-4)

    # Constant acceleration: x = 0.5 * 3.0 * t^2 -> ax = 3.0
    x_acc = 0.5 * 3.0 * t**2
    y_acc = -0.5 * 2.0 * t**2
    _, _, vx2, vy2, ax2, ay2 = savgol_kinematics(t, x_acc, y_acc, window_s=0.5, polyorder=2)
    np.testing.assert_allclose(vx2[5:-5], 3.0 * t[5:-5], atol=1e-4)
    np.testing.assert_allclose(ax2[5:-5], 3.0, atol=1e-3)
    np.testing.assert_allclose(ay2[5:-5], -2.0, atol=1e-3)


def test_short_segment_fallbacks() -> None:
    t = np.arange(0, 10, dtype=np.float64) * 0.1
    x = np.array([0.0, 1.0, 2.0, 3.0, np.nan, 0.0, 1.0, np.nan, np.nan, np.nan])
    y = np.zeros_like(x)
    _, _, vx, _, _, _ = savgol_kinematics(t, x, y, window_s=0.5, polyorder=2)
    # 4-sample segment uses np.gradient -> vx == 10.0
    np.testing.assert_allclose(vx[:4], 10.0, atol=1e-6)
    # 2-sample segment -> NaN derivatives
    assert np.all(np.isnan(vx[5:7]))


def test_clamp_player_vs_ball_acceleration() -> None:
    settings = DataOpsSettings()
    t = np.arange(0, 30, dtype=np.float64) * 0.1
    # High acceleration curve: 0.5 * 12 * t^2 -> reaches >12 m/s and 12 m/s^2
    # Keep step speed < player_glitch_speed (14) by starting slow
    x = 0.5 * 10.0 * (t * 0.4) ** 2
    y = np.zeros_like(t)

    # Direct clamp_magnitude test
    vx_c, vy_c, cmask = clamp_magnitude(np.array([15.0, 3.0]), np.array([0.0, 4.0]), vmax=12.0)
    np.testing.assert_allclose(np.hypot(vx_c, vy_c), [12.0, 5.0])
    np.testing.assert_array_equal(cmask, [True, False])

    # Ball kick: huge acceleration, speed under 40 m/s -> ball accel NOT clamped
    t_ball = np.arange(0, 20, dtype=np.float64) * 0.1
    x_ball = np.where(t_ball < 1.0, 0.0, (t_ball - 1.0) * 20.0)
    y_ball = np.zeros_like(t_ball)
    ball_res = compute_entity_kinematics(t_ball, x_ball, y_ball, is_ball=True, settings=settings)
    assert np.nanmax(np.abs(ball_res["ax"])) > settings.player_amax
    assert np.nanmax(ball_res["speed"]) <= settings.ball_vmax + 1e-6

    # Player clamped to player_vmax and player_amax
    p_res = compute_entity_kinematics(t, x, y, is_ball=False, settings=settings)
    assert np.nanmax(p_res["speed"]) <= settings.player_vmax + 1e-6
    assert np.nanmax(np.hypot(p_res["ax"], p_res["ay"])) <= settings.player_amax + 1e-6


def test_resample_25hz_to_exact_100ms_grid_linear_and_sine_and_gaps() -> None:
    # 25 Hz (40 ms step) from 40 ms to 2000 ms
    t_src = np.arange(40, 2001, 40, dtype=np.int64)
    grid = build_10hz_grid_ms(int(t_src[0]), int(t_src[-1]), step_ms=100)
    assert np.all(grid % 100 == 0)
    assert np.all(np.diff(grid) == 100)

    # Exact linear reproduction
    v_lin = 3.5 * (t_src / 1000.0) - 10.0
    out_lin = resample_to_grid(t_src, v_lin, grid, max_src_step_ms=45.0)
    np.testing.assert_allclose(out_lin, 3.5 * (grid / 1000.0) - 10.0, atol=1e-12)

    # 2 Hz sinusoid keeps amplitude within 2% on the 100 ms grid
    v_cos = np.cos(2.0 * np.pi * 2.0 * (t_src / 1000.0))
    out_cos = resample_to_grid(t_src, v_cos, grid, max_src_step_ms=45.0)
    amp = float(np.nanmax(np.abs(out_cos)))
    assert abs(amp - 1.0) <= 0.02
    # Analytical worst-case linear midpoint error for 2 Hz at 25 Hz is 1 - cos(0.08*pi) ~= 0.0314
    expected_cos = np.cos(2.0 * np.pi * 2.0 * (grid / 1000.0))
    assert float(np.nanmax(np.abs(out_cos - expected_cos))) <= 0.035

    # NaN gaps are NOT bridged
    v_gap = v_lin.copy()
    v_gap[10:20] = np.nan
    out_gap = resample_to_grid(t_src, v_gap, grid, max_src_step_ms=45.0)
    assert np.isnan(out_gap[5])

    # Boolean resampling & 10 Hz reindex
    flags = np.zeros(len(t_src), dtype=bool)
    flags[2] = True
    out_flags = resample_bool_to_grid(t_src, flags, grid, max_src_step_ms=45.0)
    assert out_flags.any()

    t10 = np.array([100, 200, 400], dtype=np.int64)
    v10 = np.array([1.0, 2.0, 4.0])
    reindexed = reindex_10hz_series(t10, v10, np.array([100, 200, 300, 400], dtype=np.int64))
    np.testing.assert_allclose(reindexed[[0, 1, 3]], [1.0, 2.0, 4.0])
    assert np.isnan(reindexed[2])
