"""Unit tests for ``ml.data_ops.ball_state`` and ``ml.data_ops.voronoi``."""

from __future__ import annotations

import numpy as np
import pandas as pd

from ml.data_ops.ball_state import (
    compute_alive_mask,
    derive_metrica_dead_intervals,
    derive_metrica_possession,
)
from ml.data_ops.voronoi import voronoi_areas


def test_compute_alive_mask_all_rules() -> None:
    periods = np.array([1, 1, 1, 1, 3, 2, 2])
    n_players = np.array([22, 17, 22, 22, 22, 22, 22])
    bx = np.array([0.0, 0.0, np.nan, 54.0, 0.0, 10.0, 10.0])
    by = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    t_ms = np.array([100, 200, 300, 400, 500, 600, 700], dtype=np.int64)
    dead_intervals = {2: [(550, 650)]}
    provider_state = np.array(["alive", "alive", "alive", "alive", "alive", "alive", "dead"])

    alive = compute_alive_mask(
        periods=periods,
        n_players_valid=n_players,
        ball_x=bx,
        ball_y=by,
        dead_intervals=dead_intervals,
        t_ms=t_ms,
        provider_ball_state=provider_state,
    )
    # Only frame 0 passes all 6 rules
    np.testing.assert_array_equal(alive, [True, False, False, False, False, False, False])


def test_metrica_dead_intervals_and_possession() -> None:
    events_df = pd.DataFrame(
        {
            "period": [1, 1, 1, 1],
            "t_ms": [200, 500, 700, 1000],
            "t_end_ms": [200, 500, 720, 1000],
            "team": ["home", "away", "away", "home"],
            "type": ["set_piece", "recovery", "ball_out", "set_piece"],
            "raw_type": ["SET PIECE", "RECOVERY", "BALL OUT", "SET PIECE"],
        }
    )
    dead = derive_metrica_dead_intervals(events_df)
    assert dead == {1: [(720, 1000)]}

    frames_df = pd.DataFrame(
        {
            "period": [1, 1, 1, 1, 1],
            "t_ms": [100, 300, 600, 800, 1100],
        }
    )
    poss = derive_metrica_possession(frames_df, events_df, dead_intervals=dead)
    assert list(poss) == [None, "home", "away", None, "home"]


def test_voronoi_mirrored_two_players_and_random_and_edge_cases() -> None:
    # Two mirrored players split the 7140 m^2 pitch evenly
    pts2 = np.array([[-10.0, 0.0], [10.0, 0.0]])
    a2 = voronoi_areas(pts2)
    np.testing.assert_allclose(a2, [3570.0, 3570.0], atol=1e-3)

    # Random 22-player and <22-player configurations sum to 7140.0 m^2
    rng = np.random.default_rng(42)
    for n_players in (15, 22):
        pts = np.column_stack(
            (rng.uniform(-52.5, 52.5, n_players), rng.uniform(-34.0, 34.0, n_players))
        )
        areas = voronoi_areas(pts)
        assert len(areas) == n_players
        assert np.all(areas > 0.0)
        np.testing.assert_allclose(areas.sum(), 7140.0, atol=1e-2)

    # Duplicate coordinates handled without crash
    pts_dup = np.array([[0.0, 0.0], [0.0, 0.0], [20.0, 10.0]])
    a_dup = voronoi_areas(pts_dup)
    np.testing.assert_allclose(a_dup.sum(), 7140.0, atol=1e-2)

    # N=1 and N=0
    np.testing.assert_allclose(voronoi_areas(np.array([[0.0, 0.0]])), [7140.0])
    assert len(voronoi_areas(np.empty((0, 2)))) == 0
