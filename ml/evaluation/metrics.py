"""Reusable xT evaluation contract, calibration metrics, and vendor breakdowns (`WP-03`).

Standardizes the exact frame-level evaluation filter and metric suite shared between
Phase 2 baselines (`ml/models/baseline_xt.py`) and Phase 3 ST-GNN models so every
model is benchmarked on identical ``val`` and frozen ``test`` rows.
"""

from __future__ import annotations

from typing import Any, Literal

import numpy as np
import pandas as pd
from pydantic import BaseModel, Field
from sklearn.metrics import average_precision_score, roc_auc_score

EVAL_ID_COLUMNS: tuple[str, ...] = (
    "match_id",
    "provider",
    "period",
    "frame_idx",
    "t_ms",
    "possession_team",
    "ball_x_rel",
    "ball_y_rel",
    "y_shot_10s",
    "y_goal_10s",
)


class EvalFrameContract(BaseModel):
    """Canonical evaluation filter & metric configuration shared across Phase 2 & 3."""

    target_col: Literal["y_shot_10s", "y_goal_10s"] = Field(default="y_shot_10s")
    stride: int = Field(default=1, ge=1)
    ece_bins: int = Field(default=15, ge=2)
    eps: float = Field(default=1e-6, gt=0.0, lt=0.1)


def filter_eval_frames(
    targets_df: pd.DataFrame,
    contract: EvalFrameContract | None = None,
) -> pd.DataFrame:
    """Filter and canonically order evaluation frames according to ``EvalFrameContract``.

    Ensures finite possession-relative ball coordinates, valid ``possession_team``,
    finite target label, deterministic sorting, and optional per-``(match_id, period)``
    stride subsampling.
    """
    cfg = contract or EvalFrameContract()
    if targets_df.empty:
        return targets_df.copy()

    bx = pd.to_numeric(targets_df["ball_x_rel"], errors="coerce").to_numpy(dtype=np.float64)
    by = pd.to_numeric(targets_df["ball_y_rel"], errors="coerce").to_numpy(dtype=np.float64)
    yt = pd.to_numeric(targets_df[cfg.target_col], errors="coerce").to_numpy(dtype=np.float64)
    poss_ok = targets_df["possession_team"].isin(["home", "away"]).to_numpy(dtype=bool)
    mask = np.isfinite(bx) & np.isfinite(by) & np.isfinite(yt) & poss_ok

    filtered = targets_df.loc[mask].copy()
    if filtered.empty:
        return filtered.reset_index(drop=True)

    sort_cols = ["period", "t_ms", "frame_idx"]
    group_cols = ["period"]
    if "match_id" in filtered.columns:
        sort_cols = ["match_id", *sort_cols]
        group_cols = ["match_id", *group_cols]

    filtered = filtered.sort_values(sort_cols, kind="mergesort").reset_index(drop=True)
    if cfg.stride > 1:
        parts = [grp.iloc[:: cfg.stride] for _, grp in filtered.groupby(group_cols, sort=False)]
        filtered = pd.concat(parts, ignore_index=True)
    return filtered


def compute_binary_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    train_base_rate: float,
    *,
    ece_bins: int = 15,
    eps: float = 1e-6,
) -> dict[str, Any]:
    """Compute Brier, Brier Skill Score (BSS), Log Loss, ROC-AUC, PR-AUC, MSE, MAE, and ECE."""
    yt = np.asarray(y_true, dtype=np.float64).ravel()
    yp = np.asarray(y_pred, dtype=np.float64).ravel()
    if yt.shape != yp.shape:
        raise ValueError(f"y_true shape {yt.shape} != y_pred shape {yp.shape}.")
    n = len(yt)
    if n == 0:
        raise ValueError("Cannot compute binary metrics on 0 samples.")

    yp_clip = np.clip(yp, eps, 1.0 - eps)
    sq_err = (yp - yt) ** 2
    brier = float(np.mean(sq_err))
    brier_base = float(np.mean((float(train_base_rate) - yt) ** 2))
    bss = float(1.0 - (brier / brier_base)) if brier_base > 0.0 else 0.0

    log_loss = float(-np.mean(yt * np.log(yp_clip) + (1.0 - yt) * np.log(1.0 - yp_clip)))
    mse = brier
    mae = float(np.mean(np.abs(yp - yt)))

    n_pos = int(np.sum(yt > 0.5))
    roc_auc = float(roc_auc_score(yt, yp)) if 0 < n_pos < n else float("nan")
    pr_auc = float(average_precision_score(yt, yp)) if n_pos > 0 else float("nan")

    # Expected Calibration Error (ECE) over uniform bins in [0, 1]
    yp_01 = np.clip(yp, 0.0, 1.0)
    bin_idx = np.clip((yp_01 * ece_bins).astype(np.int64), 0, ece_bins - 1)
    ece = 0.0
    for b in range(ece_bins):
        b_mask = bin_idx == b
        cnt = int(np.sum(b_mask))
        if cnt > 0:
            conf = float(np.mean(yp_01[b_mask]))
            acc = float(np.mean(yt[b_mask]))
            ece += (cnt / n) * abs(conf - acc)

    return {
        "n_samples": n,
        "n_positives": n_pos,
        "base_rate": float(np.mean(yt)),
        "brier": brier,
        "brier_base": brier_base,
        "bss": bss,
        "log_loss": log_loss,
        "roc_auc": roc_auc,
        "pr_auc": pr_auc,
        "mse": mse,
        "mae": mae,
        "ece": float(ece),
    }


def compute_spatial_monotonicity(
    ball_x_rel: np.ndarray,
    ball_y_rel: np.ndarray,
    y_true: np.ndarray,
    y_pred: np.ndarray,
) -> dict[str, Any]:
    """Check whether predicted threat increases monotonically toward the opponent goal."""
    bx = np.asarray(ball_x_rel, dtype=np.float64).ravel()
    by = np.asarray(ball_y_rel, dtype=np.float64).ravel()
    yt = np.asarray(y_true, dtype=np.float64).ravel()
    yp = np.asarray(y_pred, dtype=np.float64).ravel()

    zone_defs: list[tuple[str, np.ndarray]] = [
        ("defensive_third", bx < -17.5),
        ("middle_third", (bx >= -17.5) & (bx <= 17.5)),
        ("attacking_third", bx > 17.5),
        ("opponent_box", (bx > 36.0) & (np.abs(by) < 20.16)),
    ]
    zones: dict[str, dict[str, float | int]] = {}
    means: list[float] = []
    for name, mask in zone_defs:
        cnt = int(np.sum(mask))
        if cnt > 0:
            emp = float(np.mean(yt[mask]))
            pred = float(np.mean(yp[mask]))
            means.append(pred)
        else:
            emp = float("nan")
            pred = float("nan")
        zones[name] = {
            "n_frames": cnt,
            "empirical_rate": emp,
            "mean_pred": pred,
        }

    is_monotonic = (
        len(means) == 4 and all(np.isfinite(means)) and (means[0] < means[1] < means[2] < means[3])
    )
    return {"zones": zones, "is_monotonic": bool(is_monotonic)}


def evaluate_predictions(
    eval_df: pd.DataFrame,
    y_pred: np.ndarray,
    train_base_rate: float,
    contract: EvalFrameContract | None = None,
) -> dict[str, Any]:
    """Compute overall, per-vendor (SkillCorner vs. Metrica), and spatial monotonicity metrics."""
    cfg = contract or EvalFrameContract()
    yt = eval_df[cfg.target_col].to_numpy(dtype=np.float64)
    yp = np.asarray(y_pred, dtype=np.float64).ravel()
    if len(eval_df) != len(yp):
        raise ValueError(f"eval_df length {len(eval_df)} != y_pred length {len(yp)}.")

    overall = compute_binary_metrics(
        yt, yp, train_base_rate=train_base_rate, ece_bins=cfg.ece_bins, eps=cfg.eps
    )
    by_provider: dict[str, dict[str, Any]] = {}
    if "provider" in eval_df.columns:
        prov_arr = eval_df["provider"].astype(str).to_numpy()
        for prov in sorted(set(prov_arr)):
            pmask = prov_arr == prov
            by_provider[prov] = compute_binary_metrics(
                yt[pmask],
                yp[pmask],
                train_base_rate=train_base_rate,
                ece_bins=cfg.ece_bins,
                eps=cfg.eps,
            )

    spatial = compute_spatial_monotonicity(
        ball_x_rel=eval_df["ball_x_rel"].to_numpy(dtype=np.float64),
        ball_y_rel=eval_df["ball_y_rel"].to_numpy(dtype=np.float64),
        y_true=yt,
        y_pred=yp,
    )
    return {
        "overall": overall,
        "by_provider": by_provider,
        "spatial_monotonicity": spatial,
    }
