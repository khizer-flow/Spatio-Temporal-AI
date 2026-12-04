"""Unit tests for ``ml.graphs.targets`` (xT supervision targets & train-only Markov surface)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from ml.data_ops.config import REPO_ROOT, DataOpsSettings
from ml.graphs.targets import (
    MarkovTransitionXT,
    TargetConfig,
    build_frame_targets,
    rotate_vector_possession_relative,
    summarize_split_distribution,
    to_possession_relative_coords,
)


def test_possession_relative_rotation_180_symmetry() -> None:
    """Away possession must apply a 180-degree rotation (x, y) -> (-x, -y), never x-only mirror."""
    x = np.array([10.0, -25.0, 5.0])
    y = np.array([8.0, -12.0, 3.0])
    teams = np.array(["home", "away", None], dtype=object)

    xr, yr = to_possession_relative_coords(x, y, teams)
    assert xr[0] == pytest.approx(10.0)
    assert yr[0] == pytest.approx(8.0)
    assert xr[1] == pytest.approx(25.0)
    assert yr[1] == pytest.approx(12.0)  # y MUST also flip sign
    assert np.isnan(xr[2]) and np.isnan(yr[2])

    vxr, vyr = rotate_vector_possession_relative(
        np.array([2.0, -3.0]), np.array([1.5, 4.0]), np.array(["home", "away"], dtype=object)
    )
    np.testing.assert_allclose(vxr, [2.0, 3.0])
    np.testing.assert_allclose(vyr, [1.5, -4.0])


def test_build_frame_targets_no_cross_period_leakage() -> None:
    """A shot early in Period 2 must never label Period 1 frames."""
    frames = pd.DataFrame(
        {
            "frame_idx": [0, 1, 2, 3, 4],
            "period": [1, 1, 1, 2, 2],
            "t_ms": [200, 400, 2700000, 200, 500],
            "alive": [True, True, True, True, True],
            "possession_team": ["home", "home", "home", "home", "home"],
            "possession_player_id": ["P1", "P1", "P1", "P1", "P1"],
        }
    )
    tracking = pd.DataFrame(
        {
            "frame_idx": [0, 1, 2, 3, 4],
            "team": ["ball"] * 5,
            "x": [10.0, 12.0, 15.0, 35.0, 40.0],
            "y": [0.0, 1.0, 2.0, -2.0, 0.0],
        }
    )
    events = pd.DataFrame(
        {
            "period": [2],
            "t_ms": [500],
            "team": ["home"],
            "type": ["shot"],
            "is_goal": [True],
        }
    )
    out = build_frame_targets(frames, tracking, events, config=TargetConfig(horizon_s=10.0))
    p1 = out[out["period"] == 1]
    p2 = out[out["period"] == 2]
    assert (p1["y_shot_10s"] == 0.0).all()
    assert (p1["y_goal_10s"] == 0.0).all()
    assert (p2["y_shot_10s"] == 1.0).all()
    assert (p2["y_goal_10s"] == 1.0).all()
    assert set(p1["possession_id"]).isdisjoint(set(p2["possession_id"]))


def test_build_frame_targets_breaks_on_turnover_and_dead_ball() -> None:
    """Opponent turnover or dead-ball stoppage breaks possession chain before a later shot."""
    frames = pd.DataFrame(
        {
            "frame_idx": [0, 1, 2, 3, 4, 5],
            "period": [1] * 6,
            "t_ms": [1000, 1500, 2000, 5000, 5500, 6000],
            "alive": [True, True, True, True, True, True],
            "possession_team": ["home", "home", "away", "home", "home", "home"],
            "possession_player_id": ["H1", "H1", "A1", "H2", "H2", "H2"],
        }
    )
    tracking = pd.DataFrame(
        {
            "frame_idx": [0, 1, 2, 3, 4, 5],
            "team": ["ball"] * 6,
            "x": [0.0, 5.0, 8.0, 30.0, 35.0, 42.0],
            "y": [0.0, 0.0, 0.0, 5.0, 4.0, 2.0],
        }
    )
    events = pd.DataFrame(
        {
            "period": [1],
            "t_ms": [6000],
            "team": ["home"],
            "type": ["shot"],
            "is_goal": [False],
        }
    )
    out = build_frame_targets(frames, tracking, events, config=TargetConfig(horizon_s=10.0))
    by_f = out.set_index("frame_idx")
    # Even though t=1000 is within 10s of t=6000, away had possession at t=2000
    assert by_f.loc[0, "y_shot_10s"] == 0.0
    assert by_f.loc[1, "y_shot_10s"] == 0.0
    assert by_f.loc[2, "y_shot_10s"] == 0.0
    assert by_f.loc[3, "y_shot_10s"] == 1.0
    assert by_f.loc[4, "y_shot_10s"] == 1.0
    assert by_f.loc[5, "y_shot_10s"] == 1.0
    assert by_f.loc[0, "possession_id"] != by_f.loc[3, "possession_id"]


def _synthetic_train_events() -> dict[str, pd.DataFrame]:
    """Generate contiguous cell-to-cell passes, shots, and losses for both home and away teams."""
    rows: list[dict[str, object]] = []
    xc = np.linspace(-52.5 + 105.0 / 24.0, 52.5 - 105.0 / 24.0, 12)
    y_lane = 4.25

    # Contiguous forward passes across all 12 x-bins for both home (+x) and away (-x)
    for i in range(11):
        x0 = float(xc[i])
        x1 = float(xc[i + 1])
        for _ in range(15):
            rows.append(
                {
                    "provider": "metrica",
                    "team": "home",
                    "type": "pass",
                    "raw_type": "PASS",
                    "is_goal": False,
                    "x_start": x0,
                    "y_start": y_lane,
                    "x_end": x1,
                    "y_end": y_lane,
                }
            )
            rows.append(
                {
                    "provider": "metrica",
                    "team": "away",
                    "type": "pass",
                    "raw_type": "PASS",
                    "is_goal": False,
                    "x_start": -x0,
                    "y_start": -y_lane,
                    "x_end": -x1,
                    "y_end": -y_lane,
                }
            )
        for _ in range(5):
            rows.append(
                {
                    "provider": "metrica",
                    "team": "home",
                    "type": "other",
                    "raw_type": "BALL LOST",
                    "is_goal": False,
                    "x_start": x0,
                    "y_start": y_lane,
                    "x_end": np.nan,
                    "y_end": np.nan,
                }
            )
    # Shots in opponent box (bin 11) for home (+x) and away (-x)
    for i in range(12):
        rows.append(
            {
                "provider": "metrica",
                "team": "home",
                "type": "shot",
                "raw_type": "SHOT",
                "is_goal": i < 4,
                "x_start": float(xc[11]),
                "y_start": y_lane,
                "x_end": 52.5,
                "y_end": 0.0,
            }
        )
        rows.append(
            {
                "provider": "metrica",
                "team": "away",
                "type": "shot",
                "raw_type": "SHOT",
                "is_goal": i < 4,
                "x_start": -float(xc[11]),
                "y_start": -y_lane,
                "x_end": -52.5,
                "y_end": 0.0,
            }
        )
    # Long-range non-goal shots from bin 7 so LogisticRegression goal prior sees both classes
    for _ in range(6):
        rows.append(
            {
                "provider": "metrica",
                "team": "home",
                "type": "shot",
                "raw_type": "SHOT",
                "is_goal": False,
                "x_start": float(xc[7]),
                "y_start": y_lane,
                "x_end": 52.5,
                "y_end": 0.0,
            }
        )
    return {"train_match_1": pd.DataFrame(rows)}


def test_markov_xt_leakage_guardrail() -> None:
    """MarkovTransitionXT.fit must reject any match_id outside allowed_train_ids."""
    ev_map = _synthetic_train_events()
    ev_map["val_match_leak"] = ev_map["train_match_1"]
    model = MarkovTransitionXT()
    with pytest.raises(ValueError, match="Data leakage blocked"):
        model.fit(ev_map, allowed_train_ids={"train_match_1"})


def test_markov_xt_convergence_monotonicity_and_symmetry() -> None:
    """Markov xT must converge in <=20 iters, increase toward +x goal, and obey 180-deg symmetry."""
    ev_map = _synthetic_train_events()
    model = MarkovTransitionXT(TargetConfig(markov_max_iter=20)).fit(
        ev_map, allowed_train_ids={"train_match_1"}
    )
    assert 1 <= model.n_iter_shot_ <= 20
    assert 1 <= model.n_iter_goal_ <= 20

    xs = np.array([-40.0, 0.0, 46.0])
    ys = np.array([4.25, 4.25, 4.25])
    for mode in ("shot", "goal"):
        for interp in (False, True):
            vals = model.predict(xs, ys, mode=mode, interpolate=interp)
            assert np.all((vals >= 0.0) & (vals <= 1.0))
            assert vals[2] > vals[1] > vals[0]

    # 180-degree symmetry: home at (+42, -6) == away at (-42, +6) after possession-relative rotation
    hx, hy = to_possession_relative_coords(42.0, -6.0, "home")
    ax, ay = to_possession_relative_coords(-42.0, 6.0, "away")
    assert float(model.predict(hx, hy, mode="shot")[0]) == pytest.approx(
        float(model.predict(ax, ay, mode="shot")[0])
    )


def test_split_distribution_precheck() -> None:
    """Verify split_v1.json reports 15/4/4 with 1/1/1 Metrica and 14/3/3 SkillCorner."""
    split_path = REPO_ROOT / "configs" / "splits" / "split_v1.json"
    manifest_path = DataOpsSettings().processed_dir / "manifest.json"
    if not split_path.exists() or not manifest_path.exists():
        pytest.skip("split_v1.json or processed manifest.json not present")

    dist = summarize_split_distribution(split_path, manifest_path)
    assert dist["splits"]["train"]["n_matches"] == 15
    assert dist["splits"]["val"]["n_matches"] == 4
    assert dist["splits"]["test"]["n_matches"] == 4
    assert dist["splits"]["train"]["by_provider"] == {"metrica": 1, "skillcorner": 14}
    assert dist["splits"]["val"]["by_provider"] == {"metrica": 1, "skillcorner": 3}
    assert dist["splits"]["test"]["by_provider"] == {"metrica": 1, "skillcorner": 3}
