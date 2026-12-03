"""Unit tests for ``ml.data_ops.transforms`` (zero mocking)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from ml.data_ops.transforms import (
    canonical_to_metrica,
    canonical_to_skillcorner,
    canonical_to_statsbomb,
    detect_home_direction,
    flag_out_of_bounds,
    metrica_to_canonical,
    skillcorner_to_canonical,
    statsbomb_to_canonical,
    to_possession_relative,
    to_static_home_away,
    validate_direction_agreement,
)


def test_metrica_corners_center_and_y_flip() -> None:
    u = np.array([0.0, 0.5, 1.0, 0.0, 1.0])
    v = np.array([0.0, 0.5, 1.0, 1.0, 0.0])
    x, y = metrica_to_canonical(u, v)
    np.testing.assert_allclose(x, [-52.5, 0.0, 52.5, -52.5, 52.5])
    # v=0 (top) -> y=+34, v=1 (bottom) -> y=-34
    np.testing.assert_allclose(y, [34.0, 0.0, -34.0, -34.0, 34.0])

    u2, v2 = canonical_to_metrica(x, y)
    np.testing.assert_allclose(u2, u)
    np.testing.assert_allclose(v2, v)


def test_skillcorner_scaling_104x68_and_inverse() -> None:
    x_in = np.array([-52.0, 0.0, 52.0])
    y_in = np.array([-34.0, 0.0, 34.0])
    x, y = skillcorner_to_canonical(x_in, y_in, native_length=104.0, native_width=68.0)
    np.testing.assert_allclose(x, [-52.5, 0.0, 52.5])
    np.testing.assert_allclose(y, [-34.0, 0.0, 34.0])

    x2, y2 = canonical_to_skillcorner(x, y, native_length=104.0, native_width=68.0)
    np.testing.assert_allclose(x2, x_in)
    np.testing.assert_allclose(y2, y_in)


def test_statsbomb_corners_and_inverse() -> None:
    xs = np.array([0.0, 60.0, 120.0])
    ys = np.array([0.0, 40.0, 80.0])
    x, y = statsbomb_to_canonical(xs, ys)
    np.testing.assert_allclose(x, [-52.5, 0.0, 52.5])
    np.testing.assert_allclose(y, [34.0, 0.0, -34.0])

    xs2, ys2 = canonical_to_statsbomb(x, y)
    np.testing.assert_allclose(xs2, xs)
    np.testing.assert_allclose(ys2, ys)


def test_to_static_home_away_180_degree_rotation() -> None:
    df = pd.DataFrame(
        {
            "period": [1, 2],
            "x": [10.0, 10.0],
            "y": [5.0, 5.0],
            "vx": [2.0, 2.0],
            "vy": [-1.0, -1.0],
        }
    )
    out = to_static_home_away(df, {1: True, 2: False})
    assert out.loc[0, "x"] == 10.0 and out.loc[0, "y"] == 5.0
    # 180-degree rotation flips BOTH x and y (and vx, vy), NOT x-only mirror
    assert out.loc[1, "x"] == -10.0 and out.loc[1, "y"] == -5.0
    assert out.loc[1, "vx"] == -2.0 and out.loc[1, "vy"] == 1.0


def test_to_possession_relative() -> None:
    df = pd.DataFrame({"x": [12.0, 12.0], "y": [-4.0, -4.0]})
    out = to_possession_relative(df, np.array([False, True]))
    assert out.loc[0, "x"] == 12.0 and out.loc[0, "y"] == -4.0
    assert out.loc[1, "x"] == -12.0 and out.loc[1, "y"] == 4.0


def test_detect_home_direction_and_validation() -> None:
    df = pd.DataFrame(
        {
            "period": [1, 1, 1, 1, 2, 2, 2, 2],
            "team": ["home", "home", "away", "away", "home", "home", "away", "away"],
            "is_gk": [True, False, True, False, True, False, True, False],
            "x": [-48.0, -10.0, 48.0, 10.0, 48.0, 10.0, -48.0, -10.0],
        }
    )
    assert detect_home_direction(df, period=1) is True
    assert detect_home_direction(df, period=2) is False
    assert validate_direction_agreement({1: True, 2: False}, {1: True, 2: False}) is True

    with pytest.raises(ValueError, match="Attacking direction mismatch"):
        validate_direction_agreement({1: True, 2: True}, {1: True, 2: False})


def test_flag_out_of_bounds() -> None:
    x = np.array([0.0, 52.5, 54.4, 54.6, np.nan])
    y = np.array([0.0, 34.0, 35.9, 0.0, 0.0])
    flags = flag_out_of_bounds(x, y, margin=2.0)
    np.testing.assert_array_equal(flags, [False, False, False, True, False])
