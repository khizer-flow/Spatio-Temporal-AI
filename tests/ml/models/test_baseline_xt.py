"""Unit tests for ``ml.models.baseline_xt`` (features, calibration leakage, reproducibility)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from ml.graphs.targets import TargetConfig, to_possession_relative_coords
from ml.models.baseline_xt import (
    TABULAR_FEATURE_DIM,
    TABULAR_FEATURE_NAMES,
    CalibratedMarkovXTBaseline,
    ConstantBaseRateModel,
    TabularHGBBaseline,
    TabularMLPBaseline,
    extract_tabular_features,
)


def _synthetic_match_tables(
    *,
    n_frames: int = 80,
    seed: int = 42,
    rotate_180_swap: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Generate deterministic synthetic tracking, targets, and event tables."""
    rng = np.random.default_rng(seed)
    sign = -1.0 if rotate_180_swap else 1.0

    poss_teams = np.array(["home" if i < n_frames // 2 else "away" for i in range(n_frames)])
    if rotate_180_swap:
        poss_teams = np.where(poss_teams == "home", "away", "home")

    t_rows: list[dict[str, object]] = []
    trk_rows: list[dict[str, object]] = []

    for f in range(n_frames):
        bx_rel_base = float(-40.0 + (82.0 * f / max(n_frames - 1, 1)))
        by_rel_base = float(1.0 * np.sin(f / 7.0))
        poss_sign_orig = 1.0 if f < n_frames // 2 else -1.0
        bx = bx_rel_base * poss_sign_orig
        by = by_rel_base * poss_sign_orig
        bvx, bvy = 2.0 * poss_sign_orig, -0.5 * poss_sign_orig

        bx_r, by_r = to_possession_relative_coords(bx * sign, by * sign, poss_teams[f])
        t_rows.append(
            {
                "frame_idx": f,
                "period": 1 if f < n_frames // 2 else 2,
                "t_ms": f * 100,
                "possession_team": str(poss_teams[f]),
                "possession_player_id": None,
                "possession_id": 0 if f < n_frames // 2 else 1,
                "ball_x_rel": float(bx_r),
                "ball_y_rel": float(by_r),
                "y_shot_10s": 1.0 if bx_r > 32.0 else 0.0,
                "y_goal_10s": 0.0,
            }
        )

        trk_rows.append(
            {
                "frame_idx": f,
                "entity_id": "ball",
                "team": "ball",
                "x": bx * sign,
                "y": by * sign,
                "vx": bvx * sign,
                "vy": bvy * sign,
                "voronoi_area_m2": np.nan,
            }
        )
        for side in ("home", "away"):
            out_side = ("away" if side == "home" else "home") if rotate_180_swap else side
            for p in range(11):
                px = float(rng.uniform(-48.0, 48.0))
                py = float(rng.uniform(-30.0, 30.0))
                trk_rows.append(
                    {
                        "frame_idx": f,
                        "entity_id": f"{side}_{p}",
                        "team": out_side,
                        "x": px * sign,
                        "y": py * sign,
                        "vx": float(rng.uniform(-4.0, 4.0)) * sign,
                        "vy": float(rng.uniform(-4.0, 4.0)) * sign,
                        "voronoi_area_m2": float(rng.uniform(200.0, 450.0)),
                    }
                )

    events = pd.DataFrame(
        {
            "period": [1, 1, 1, 1, 1, 2, 2, 2],
            "t_ms": [100, 200, 300, 400, 450, 500, 550, 600],
            "provider": ["skillcorner"] * 8,
            "team": ["home", "home", "home", "home", "away", "away", "away", "away"],
            "type": ["pass", "pass", "shot", "shot", "pass", "pass", "shot", "possession"],
            "raw_type": [
                "pass",
                "pass",
                "shot",
                "shot",
                "pass",
                "pass",
                "shot",
                "player_possession",
            ],
            "is_goal": [False, False, True, False, False, False, False, False],
            "x_start": [-10.0, 22.0, 38.0, 42.0, 10.0, -24.0, -40.0, 30.0],
            "y_start": [0.0, 1.0, 0.5, -0.5, 0.0, -0.5, 0.0, 5.0],
            "x_end": [22.0, 38.0, 52.5, 52.5, -24.0, -40.0, -52.5, np.nan],
            "y_end": [1.0, 0.5, 0.0, 0.0, -0.5, 0.0, 0.0, np.nan],
        }
    )
    return pd.DataFrame(t_rows), pd.DataFrame(trk_rows), events


def test_tabular_features_180_rotational_invariance() -> None:
    """Rotating all coords/velocities 180 deg and swapping home<->away produces identical features."""
    tgt1, trk1, _ = _synthetic_match_tables(n_frames=30, seed=42, rotate_180_swap=False)
    tgt2, trk2, _ = _synthetic_match_tables(n_frames=30, seed=42, rotate_180_swap=True)

    f1 = extract_tabular_features(tgt1, trk1)
    f2 = extract_tabular_features(tgt2, trk2)

    assert f1.shape == (30, TABULAR_FEATURE_DIM)
    assert len(TABULAR_FEATURE_NAMES) == TABULAR_FEATURE_DIM == 24
    assert np.isfinite(f1).all()
    np.testing.assert_allclose(f1, f2, atol=1e-5, rtol=1e-5)


def test_calibrated_markov_leakage_guardrail_and_monotonicity() -> None:
    """CalibratedMarkovXTBaseline blocks non-train IDs and maintains positive spatial slope."""
    tgt, _, ev = _synthetic_match_tables(n_frames=80, seed=7)
    model = CalibratedMarkovXTBaseline(target_config=TargetConfig(), seed=42)

    with pytest.raises(ValueError, match="Data leakage blocked"):
        model.fit(
            events_by_match={"VAL_MATCH": ev},
            allowed_train_ids={"TRAIN_1"},
            train_ball_x_rel=tgt["ball_x_rel"].to_numpy(),
            train_ball_y_rel=tgt["ball_y_rel"].to_numpy(),
            train_y=tgt["y_shot_10s"].to_numpy(),
        )

    model.fit(
        events_by_match={"TRAIN_1": ev},
        allowed_train_ids={"TRAIN_1"},
        train_ball_x_rel=tgt["ball_x_rel"].to_numpy(),
        train_ball_y_rel=tgt["ball_y_rel"].to_numpy(),
        train_y=tgt["y_shot_10s"].to_numpy(),
    )
    assert model.calibrator.coef_[0, 0] > 0.0
    p_def = model.predict_proba(np.array([-40.0]), np.array([0.0]))[0]
    p_box = model.predict_proba(np.array([44.0]), np.array([0.0]))[0]
    assert 0.0 < p_def < p_box < 1.0


def test_baseline_models_deterministic_reproducibility_and_scaler_fit() -> None:
    """Constant, HGB, and MLP baselines are deterministic and fit scalers strictly on train."""
    tgt, trk, _ = _synthetic_match_tables(n_frames=120, seed=11)
    X = extract_tabular_features(tgt, trk)
    y = tgt["y_shot_10s"].to_numpy(dtype=np.float64)

    X_train, y_train = X[:80], y[:80]
    X_test = X[80:]

    c = ConstantBaseRateModel().fit(y_train)
    assert c.predict_proba(5)[0] == pytest.approx(float(np.mean(y_train)))

    hgb1 = TabularHGBBaseline(max_iter=20, min_samples_leaf=5, seed=42).fit(X_train, y_train)
    hgb2 = TabularHGBBaseline(max_iter=20, min_samples_leaf=5, seed=42).fit(X_train, y_train)
    np.testing.assert_allclose(hgb1.predict_proba(X_test), hgb2.predict_proba(X_test))

    mlp1 = TabularMLPBaseline(hidden_layer_sizes=(16,), max_iter=20, batch_size=32, seed=42).fit(
        X_train, y_train
    )
    mlp2 = TabularMLPBaseline(hidden_layer_sizes=(16,), max_iter=20, batch_size=32, seed=42).fit(
        X_train, y_train
    )
    # Scaler mean must match train mean (never touched X_test)
    scaler_mean = mlp1.pipeline.named_steps["scaler"].mean_
    np.testing.assert_allclose(scaler_mean, np.mean(X_train, axis=0), atol=1e-5)
    np.testing.assert_allclose(mlp1.predict_proba(X_test), mlp2.predict_proba(X_test))
