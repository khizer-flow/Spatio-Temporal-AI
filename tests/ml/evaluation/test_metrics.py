"""Unit tests for ``ml.evaluation.metrics`` (BSS, PR-AUC, ECE, vendor splits, eval contract)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from ml.evaluation.metrics import (
    EvalFrameContract,
    compute_binary_metrics,
    compute_spatial_monotonicity,
    evaluate_predictions,
    filter_eval_frames,
)


def test_compute_binary_metrics_bss_and_ece() -> None:
    """Constant predictor gives BSS=0; informative calibrated predictor gives BSS>0 and ECE~0."""
    y_true = np.array([0, 0, 0, 1, 0, 0, 1, 0, 0, 0], dtype=np.float64)
    base_rate = float(np.mean(y_true))  # 0.2

    const_m = compute_binary_metrics(
        y_true, np.full_like(y_true, base_rate), train_base_rate=base_rate
    )
    assert const_m["bss"] == pytest.approx(0.0, abs=1e-12)
    assert const_m["roc_auc"] == pytest.approx(0.5, abs=1e-12)
    assert const_m["ece"] == pytest.approx(0.0, abs=1e-12)

    # Informative predictions
    y_pred = np.array([0.05, 0.05, 0.05, 0.85, 0.05, 0.05, 0.75, 0.05, 0.05, 0.05])
    info_m = compute_binary_metrics(y_true, y_pred, train_base_rate=base_rate)
    assert info_m["bss"] > 0.5
    assert info_m["roc_auc"] == pytest.approx(1.0)
    assert info_m["pr_auc"] == pytest.approx(1.0)
    assert info_m["log_loss"] < const_m["log_loss"]
    assert info_m["mse"] == pytest.approx(info_m["brier"])
    assert info_m["mae"] > 0.0


def test_filter_eval_frames_and_vendor_breakdown() -> None:
    """Eval contract filters invalid rows, strides per period, and breaks down by provider."""
    df = pd.DataFrame(
        {
            "match_id": ["M1"] * 4 + ["M2"] * 4,
            "provider": ["metrica"] * 4 + ["skillcorner"] * 4,
            "period": [1, 1, 1, 1, 1, 1, 1, 1],
            "frame_idx": [0, 1, 2, 3, 0, 1, 2, 3],
            "t_ms": [0, 100, 200, 300, 0, 100, 200, 300],
            "possession_team": ["home", "home", None, "away", "home", "home", "home", "home"],
            "ball_x_rel": [-30.0, 0.0, 10.0, 40.0, -25.0, 5.0, 25.0, 42.0],
            "ball_y_rel": [0.0, 2.0, 0.0, 5.0, -3.0, 1.0, 0.0, 4.0],
            "y_shot_10s": [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 1.0],
            "y_goal_10s": [0.0] * 8,
        }
    )
    filtered = filter_eval_frames(df, EvalFrameContract(stride=1))
    assert len(filtered) == 7  # invalid possession_team=None dropped

    strided = filter_eval_frames(df, EvalFrameContract(stride=2))
    assert len(strided) == 4  # 2 from M1 + 2 from M2

    preds = np.array([0.02, 0.08, 0.30, 0.03, 0.10, 0.25, 0.45])
    res = evaluate_predictions(filtered, preds, train_base_rate=0.2)
    assert set(res["by_provider"].keys()) == {"metrica", "skillcorner"}
    assert res["spatial_monotonicity"]["is_monotonic"] is True


def test_spatial_monotonicity_check() -> None:
    """Monotonic threat across pitch thirds + opponent box sets is_monotonic=True."""
    bx = np.array([-30.0, 0.0, 25.0, 42.0])
    by = np.array([0.0, 0.0, 0.0, 5.0])
    yt = np.array([0.0, 0.0, 0.0, 1.0])
    yp = np.array([0.01, 0.03, 0.09, 0.22])
    mono = compute_spatial_monotonicity(bx, by, yt, yp)
    assert mono["is_monotonic"] is True
    mono_bad = compute_spatial_monotonicity(bx, by, yt, np.array([0.2, 0.1, 0.05, 0.01]))
    assert mono_bad["is_monotonic"] is False
