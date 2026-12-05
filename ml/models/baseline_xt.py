"""Interpretable Expected Threat (xT) baseline models and val-tuned CLI (`WP-03`).

Baseline Ladder:
    * Model 0 (`ConstantBaseRateModel`): Train-set positive base rate (BSS = 0 reference).
    * Model 1 (`CalibratedMarkovXTBaseline`): Train-only 12x8 ``MarkovTransitionXT``
      with raw event-chain predictions and train-fitted monotonic Platt scaling onto the
      10 Hz ``y_shot_10s`` probability scale.
    * Model 2 (`TabularHGBBaseline`): ``HistGradientBoostingClassifier`` over 24
      possession-relative ball, Voronoi, pressure, and numerical-superiority features.
    * Model 3 (`TabularMLPBaseline`): ``StandardScaler`` + ``MLPClassifier`` pipeline
      over the same 24 tabular features (scaler fit strictly on ``train``).
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from pydantic import BaseModel, Field
from scipy.special import logit
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from ml.data_ops.config import REPO_ROOT, DataOpsSettings
from ml.evaluation.metrics import (
    EVAL_ID_COLUMNS,
    EvalFrameContract,
    evaluate_predictions,
    filter_eval_frames,
)
from ml.evaluation.splits import assert_no_leakage
from ml.graphs.targets import (
    MarkovTransitionXT,
    TargetConfig,
    build_frame_targets,
    rotate_vector_possession_relative,
    to_possession_relative_coords,
)

TABULAR_FEATURE_NAMES: tuple[str, ...] = (
    # Ball geometry & kinematics (9)
    "ball_x_rel",
    "ball_y_rel",
    "ball_abs_y_rel",
    "ball_vx_rel",
    "ball_vy_rel",
    "ball_speed",
    "ball_dist_to_goal",
    "ball_angle_to_goal",
    "ball_in_box",
    # Voronoi pitch control (5)
    "att_voronoi_total_norm",
    "def_voronoi_total_norm",
    "voronoi_dominance_ratio",
    "att_voronoi_att_third_norm",
    "carrier_voronoi_norm",
    # Pressure & numerical superiority (10)
    "nearest_def_dist_to_ball",
    "second_def_dist_to_ball",
    "nearest_att_dist_to_ball",
    "n_def_within_5m",
    "n_def_within_10m",
    "n_att_within_10m",
    "def_between_ball_and_goal",
    "att_ahead_of_ball",
    "def_line_x_rel",
    "att_centroid_x_rel",
)
TABULAR_FEATURE_DIM: int = len(TABULAR_FEATURE_NAMES)
GOAL_HALF_WIDTH_M: float = 3.66


class BaselineConfig(BaseModel):
    """Typed configuration for baseline xT training, val tuning, and evaluation."""

    seed: int = Field(default=42)
    train_stride: int = Field(default=5, ge=1)
    eval_stride: int = Field(default=1, ge=1)
    target_col: str = Field(default="y_shot_10s")
    pitch_length: float = Field(default=105.0, gt=0.0)
    pitch_width: float = Field(default=68.0, gt=0.0)


def _scatter_side_features(
    row_idx: np.ndarray,
    x_val: np.ndarray,
    vor_val: np.ndarray,
    dist_ball: np.ndarray,
    eid_val: np.ndarray,
    n_frames: int,
    fill_x: float = -np.inf,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Scatter variable-length per-frame side arrays into dense ``(n_frames, K_max)`` tensors."""
    if len(row_idx) == 0:
        return (
            np.empty((n_frames, 0), dtype=np.float64),
            np.empty((n_frames, 0), dtype=np.float64),
            np.empty((n_frames, 0), dtype=np.float64),
            np.empty((n_frames, 0), dtype=object),
        )

    order = np.argsort(row_idx, kind="mergesort")
    r_s = row_idx[order]
    x_s = x_val[order]
    v_s = vor_val[order]
    d_s = dist_ball[order]
    e_s = eid_val[order]

    uniq_r, starts, counts = np.unique(r_s, return_index=True, return_counts=True)
    k_max = int(counts.max())
    slot = np.arange(len(r_s), dtype=np.int64) - np.repeat(starts, counts)

    out_x = np.full((n_frames, k_max), fill_x, dtype=np.float64)
    out_v = np.zeros((n_frames, k_max), dtype=np.float64)
    out_d = np.full((n_frames, k_max), np.inf, dtype=np.float64)
    out_e = np.full((n_frames, k_max), "", dtype=object)

    out_x[r_s, slot] = x_s
    out_v[r_s, slot] = v_s
    out_d[r_s, slot] = d_s
    out_e[r_s, slot] = e_s
    _ = uniq_r
    return out_x, out_v, out_d, out_e


def extract_tabular_features(
    targets_df: pd.DataFrame,
    tracking_df: pd.DataFrame,
    pitch_length: float = 105.0,
    pitch_width: float = 68.0,
) -> np.ndarray:
    """Extract 24 possession-relative spatial/Voronoi features for one match's target frames.

    All coordinates and velocities are rotated 180 degrees when ``possession_team == "away"``
    before computing features, preserving exact 180-degree rotational invariance.
    """
    n_frames = len(targets_df)
    if n_frames == 0:
        return np.empty((0, TABULAR_FEATURE_DIM), dtype=np.float32)

    fids = targets_df["frame_idx"].to_numpy(dtype=np.int64)
    if len(np.unique(fids)) != n_frames:
        raise ValueError("targets_df must have unique frame_idx values per match.")

    sort_order = np.argsort(fids)
    fids_sorted = fids[sort_order]

    poss_team = targets_df["possession_team"].astype(str).to_numpy()
    poss_pid = np.where(
        targets_df["possession_player_id"].notna(),
        targets_df["possession_player_id"].astype(str),
        "",
    )

    trk_fids = tracking_df["frame_idx"].to_numpy(dtype=np.int64)
    pos = np.searchsorted(fids_sorted, trk_fids)
    in_bounds = pos < n_frames
    safe_pos = np.where(in_bounds, pos, 0)
    matched = in_bounds & (fids_sorted[safe_pos] == trk_fids)

    trk_sub = tracking_df.iloc[np.flatnonzero(matched)]
    row_idx = sort_order[safe_pos[matched]]

    tx_raw = trk_sub["x"].to_numpy(dtype=np.float64)
    ty_raw = trk_sub["y"].to_numpy(dtype=np.float64)
    tvx_raw = np.nan_to_num(trk_sub["vx"].to_numpy(dtype=np.float64), nan=0.0)
    tvy_raw = np.nan_to_num(trk_sub["vy"].to_numpy(dtype=np.float64), nan=0.0)
    tvor = np.nan_to_num(trk_sub["voronoi_area_m2"].to_numpy(dtype=np.float64), nan=0.0)
    tteam = trk_sub["team"].astype(str).to_numpy()
    teid = trk_sub["entity_id"].astype(str).to_numpy()

    row_poss = poss_team[row_idx]
    tx_rel, ty_rel = to_possession_relative_coords(tx_raw, ty_raw, row_poss)
    tvx_rel, tvy_rel = rotate_vector_possession_relative(tvx_raw, tvy_raw, row_poss)

    # 1. Ball kinematics (fallback to targets_df ball_x_rel / ball_y_rel if missing)
    bx = targets_df["ball_x_rel"].to_numpy(dtype=np.float64).copy()
    by = targets_df["ball_y_rel"].to_numpy(dtype=np.float64).copy()
    bvx = np.zeros(n_frames, dtype=np.float64)
    bvy = np.zeros(n_frames, dtype=np.float64)

    ball_mask = tteam == "ball"
    if ball_mask.any():
        b_rows = row_idx[ball_mask]
        bx[b_rows] = tx_rel[ball_mask]
        by[b_rows] = ty_rel[ball_mask]
        bvx[b_rows] = tvx_rel[ball_mask]
        bvy[b_rows] = tvy_rel[ball_mask]

    bx = np.nan_to_num(bx, nan=0.0)
    by = np.nan_to_num(by, nan=0.0)
    b_speed = np.hypot(bvx, bvy)

    half_l = pitch_length / 2.0
    pitch_area = pitch_length * pitch_width
    dx_goal = half_l - bx
    b_dist_goal = np.hypot(dx_goal, by)
    dx_safe = np.maximum(dx_goal, 0.01)
    b_angle_goal = np.abs(
        np.arctan2(GOAL_HALF_WIDTH_M - by, dx_safe) - np.arctan2(-GOAL_HALF_WIDTH_M - by, dx_safe)
    )
    b_in_box = ((bx > 36.0) & (np.abs(by) < 20.16)).astype(np.float64)

    # 2. Player-relative geometry & Voronoi
    player_mask = tteam != "ball"
    p_rows = row_idx[player_mask]
    px = tx_rel[player_mask]
    py = ty_rel[player_mask]
    pvor = tvor[player_mask]
    pteam = tteam[player_mask]
    peid = teid[player_mask]
    p_poss = row_poss[player_mask]

    p_dist_ball = np.hypot(px - bx[p_rows], py - by[p_rows])
    is_att = pteam == p_poss
    is_def = ~is_att

    att_x, att_v, att_d, att_e = _scatter_side_features(
        p_rows[is_att], px[is_att], pvor[is_att], p_dist_ball[is_att], peid[is_att], n_frames
    )
    def_x, def_v, def_d, _ = _scatter_side_features(
        p_rows[is_def], px[is_def], pvor[is_def], p_dist_ball[is_def], peid[is_def], n_frames
    )

    att_vor_sum = np.sum(att_v, axis=1)
    def_vor_sum = np.sum(def_v, axis=1)
    tot_vor = np.maximum(att_vor_sum + def_vor_sum, 1.0)
    vor_dom_ratio = att_vor_sum / tot_vor
    att_vor_third = np.sum(np.where(att_x > 17.5, att_v, 0.0), axis=1) / pitch_area

    if att_e.shape[1] > 0:
        pid_match = (att_e == poss_pid[:, None]) & (poss_pid[:, None] != "")
        has_pid_match = np.any(pid_match, axis=1)
        pid_slot = np.argmax(pid_match, axis=1)
        nearest_att_slot = np.argmin(att_d, axis=1)
        chosen_slot = np.where(has_pid_match, pid_slot, nearest_att_slot)
        carrier_vor = att_v[np.arange(n_frames), chosen_slot] / pitch_area
    else:
        carrier_vor = np.zeros(n_frames, dtype=np.float64)

    # 3. Defender & attacker spatial pressure
    if def_d.shape[1] > 0:
        def_d_sorted = np.sort(def_d, axis=1)
        nearest_def_d = np.where(np.isfinite(def_d_sorted[:, 0]), def_d_sorted[:, 0], pitch_length)
        if def_d.shape[1] > 1:
            second_def_d = np.where(
                np.isfinite(def_d_sorted[:, 1]), def_d_sorted[:, 1], nearest_def_d
            )
        else:
            second_def_d = nearest_def_d
        n_def_5m = np.sum(def_d <= 5.0, axis=1).astype(np.float64)
        n_def_10m = np.sum(def_d <= 10.0, axis=1).astype(np.float64)
        def_between = np.sum(def_x > bx[:, None], axis=1).astype(np.float64)

        def_x_desc = -np.sort(-def_x, axis=1)
        line_col = 1 if def_x_desc.shape[1] > 1 else 0
        raw_line = def_x_desc[:, line_col]
        fallback_line = np.where(np.isfinite(def_x_desc[:, 0]), def_x_desc[:, 0], 0.0)
        def_line_x = np.where(np.isfinite(raw_line), raw_line, fallback_line)
    else:
        nearest_def_d = np.full(n_frames, pitch_length, dtype=np.float64)
        second_def_d = np.full(n_frames, pitch_length, dtype=np.float64)
        n_def_5m = np.zeros(n_frames, dtype=np.float64)
        n_def_10m = np.zeros(n_frames, dtype=np.float64)
        def_between = np.zeros(n_frames, dtype=np.float64)
        def_line_x = np.zeros(n_frames, dtype=np.float64)

    if att_d.shape[1] > 0:
        nearest_att_d = np.min(att_d, axis=1)
        nearest_att_d = np.where(np.isfinite(nearest_att_d), nearest_att_d, pitch_length)
        n_att_10m = np.sum(att_d <= 10.0, axis=1).astype(np.float64)
        att_ahead = np.sum(att_x > bx[:, None], axis=1).astype(np.float64)
        att_x_finite = np.where(np.isfinite(att_x), att_x, np.nan)
        with np.errstate(invalid="ignore"):
            att_centroid_x = np.nan_to_num(np.nanmean(att_x_finite, axis=1), nan=0.0)
    else:
        nearest_att_d = np.full(n_frames, pitch_length, dtype=np.float64)
        n_att_10m = np.zeros(n_frames, dtype=np.float64)
        att_ahead = np.zeros(n_frames, dtype=np.float64)
        att_centroid_x = np.zeros(n_frames, dtype=np.float64)

    feats = np.column_stack(
        [
            bx,
            by,
            np.abs(by),
            bvx,
            bvy,
            b_speed,
            b_dist_goal,
            b_angle_goal,
            b_in_box,
            att_vor_sum / pitch_area,
            def_vor_sum / pitch_area,
            vor_dom_ratio,
            att_vor_third,
            carrier_vor,
            nearest_def_d,
            second_def_d,
            nearest_att_d,
            n_def_5m,
            n_def_10m,
            n_att_10m,
            def_between,
            att_ahead,
            def_line_x,
            att_centroid_x,
        ]
    )
    return np.nan_to_num(feats, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)


class ConstantBaseRateModel:
    """Model 0: Constant train-base-rate predictor establishing the BSS = 0 floor."""

    def __init__(self) -> None:
        self.base_rate_: float | None = None

    def fit(self, y_train: np.ndarray) -> ConstantBaseRateModel:
        """Store mean positive target rate on ``train``."""
        arr = np.asarray(y_train, dtype=np.float64)
        if arr.size == 0:
            raise ValueError("y_train must be non-empty.")
        self.base_rate_ = float(np.mean(arr))
        return self

    def predict_proba(self, n_samples: int) -> np.ndarray:
        """Predict constant ``base_rate_`` for ``n_samples`` frames."""
        if self.base_rate_ is None:
            raise RuntimeError("ConstantBaseRateModel must be fit before predict_proba().")
        return np.full(int(n_samples), self.base_rate_, dtype=np.float64)


class CalibratedMarkovXTBaseline:
    """Model 1: Train-only 12x8 Markov xT with train-fitted monotonic Platt calibration."""

    def __init__(
        self,
        target_config: TargetConfig | None = None,
        seed: int = 42,
    ) -> None:
        self.target_config = target_config or TargetConfig()
        self.seed = int(seed)
        self.markov = MarkovTransitionXT(config=self.target_config)
        self.calibrator = LogisticRegression(C=1.0, random_state=self.seed)
        self.is_calibrated_: bool = False

    def fit(
        self,
        events_by_match: dict[str, pd.DataFrame],
        allowed_train_ids: set[str] | frozenset[str],
        train_ball_x_rel: np.ndarray,
        train_ball_y_rel: np.ndarray,
        train_y: np.ndarray,
    ) -> CalibratedMarkovXTBaseline:
        """Fit Markov surface on train events and Platt calibrator strictly on train frames."""
        self.markov.fit(events_by_match, allowed_train_ids=allowed_train_ids)
        raw = self.predict_raw(train_ball_x_rel, train_ball_y_rel)
        yt = np.asarray(train_y, dtype=np.int64).ravel()
        if len(np.unique(yt)) < 2:
            raise ValueError("train_y must contain both 0 and 1 classes for Platt calibration.")
        x_logit = logit(np.clip(raw, 1e-4, 1.0 - 1e-4)).reshape(-1, 1)
        self.calibrator.fit(x_logit, yt)
        if float(self.calibrator.coef_[0, 0]) <= 0.0:
            raise RuntimeError(
                f"Expected positive calibration slope, got {self.calibrator.coef_[0, 0]}."
            )
        self.is_calibrated_ = True
        return self

    def predict_raw(self, ball_x_rel: np.ndarray, ball_y_rel: np.ndarray) -> np.ndarray:
        """Predict raw event-chain Markov xT (shot mode)."""
        return self.markov.predict(ball_x_rel, ball_y_rel, mode="shot", interpolate=True)

    def predict_proba(self, ball_x_rel: np.ndarray, ball_y_rel: np.ndarray) -> np.ndarray:
        """Predict frame-level 10-second calibrated shot probability."""
        if not self.is_calibrated_:
            raise RuntimeError("CalibratedMarkovXTBaseline must be fit before predict_proba().")
        raw = self.predict_raw(ball_x_rel, ball_y_rel)
        x_logit = logit(np.clip(raw, 1e-4, 1.0 - 1e-4)).reshape(-1, 1)
        return self.calibrator.predict_proba(x_logit)[:, 1]


class TabularHGBBaseline:
    """Model 2: Histogram Gradient Boosted Trees over 24 spatial/Voronoi features."""

    def __init__(
        self,
        *,
        max_iter: int = 250,
        max_depth: int = 4,
        learning_rate: float = 0.05,
        min_samples_leaf: int = 100,
        l2_regularization: float = 1.0,
        seed: int = 42,
    ) -> None:
        self.params = {
            "max_iter": int(max_iter),
            "max_depth": int(max_depth),
            "learning_rate": float(learning_rate),
            "min_samples_leaf": int(min_samples_leaf),
            "l2_regularization": float(l2_regularization),
            "random_state": int(seed),
        }
        self.model = HistGradientBoostingClassifier(
            early_stopping=True,
            n_iter_no_change=15,
            validation_fraction=0.1,
            **self.params,
        )

    def fit(self, X_train: np.ndarray, y_train: np.ndarray) -> TabularHGBBaseline:
        """Fit HGB classifier on standardized train feature matrix."""
        self.model.fit(X_train, np.asarray(y_train, dtype=np.int64))
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Predict calibrated binary probability."""
        return self.model.predict_proba(X)[:, 1]


class TabularMLPBaseline:
    """Model 3: Train-fitted ``StandardScaler`` + ``MLPClassifier`` tabular baseline."""

    def __init__(
        self,
        *,
        hidden_layer_sizes: tuple[int, ...] = (64, 32),
        alpha: float = 1e-2,
        max_iter: int = 120,
        batch_size: int = 512,
        seed: int = 42,
    ) -> None:
        self.params = {
            "hidden_layer_sizes": tuple(hidden_layer_sizes),
            "alpha": float(alpha),
            "max_iter": int(max_iter),
            "batch_size": int(batch_size),
            "random_state": int(seed),
        }
        self.pipeline = Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "mlp",
                    MLPClassifier(
                        hidden_layer_sizes=self.params["hidden_layer_sizes"],
                        alpha=self.params["alpha"],
                        max_iter=self.params["max_iter"],
                        batch_size=self.params["batch_size"],
                        early_stopping=True,
                        n_iter_no_change=10,
                        validation_fraction=0.1,
                        random_state=self.params["random_state"],
                    ),
                ),
            ]
        )

    def fit(self, X_train: np.ndarray, y_train: np.ndarray) -> TabularMLPBaseline:
        """Fit scaler and MLP strictly on train samples."""
        self.pipeline.fit(X_train, np.asarray(y_train, dtype=np.int64))
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Predict shot probability using train-fitted scaler + MLP."""
        return self.pipeline.predict_proba(X)[:, 1]


def _load_split_data(
    match_ids: list[str],
    prov_by_id: dict[str, str],
    processed_dir: Path,
    contract: EvalFrameContract,
    target_cfg: TargetConfig,
    stride: int = 1,
    load_events: bool = False,
) -> tuple[pd.DataFrame, np.ndarray, dict[str, pd.DataFrame]]:
    """Load target frames and extract tabular features match-by-match to bound RAM."""
    sub_contract = contract.model_copy(update={"stride": stride})
    dfs: list[pd.DataFrame] = []
    feats: list[np.ndarray] = []
    events_map: dict[str, pd.DataFrame] = {}

    for mid in sorted(match_ids):
        prov = prov_by_id[mid]
        mdir = processed_dir / prov / mid
        fr = pd.read_parquet(mdir / "frames.parquet")
        tr = pd.read_parquet(
            mdir / "tracking.parquet",
            columns=["frame_idx", "entity_id", "team", "x", "y", "vx", "vy", "voronoi_area_m2"],
        )
        ev = pd.read_parquet(mdir / "events.parquet")
        if load_events:
            events_map[mid] = ev

        tgt = build_frame_targets(fr, tr, ev, config=target_cfg)
        tgt["match_id"] = mid
        tgt["provider"] = prov
        tgt = filter_eval_frames(tgt, contract=sub_contract)

        x_match = extract_tabular_features(tgt, tr)
        dfs.append(tgt[list(EVAL_ID_COLUMNS)])
        feats.append(x_match)

    full_df = pd.concat(dfs, ignore_index=True)
    full_x = np.vstack(feats)
    return full_df, full_x, events_map


def _format_scoreboard(split_name: str, results: dict[str, Any]) -> str:
    """Format a concise console summary table for ``val`` or ``test``."""
    lines = [f"\n=== {split_name.upper()} Scoreboard ==="]
    header = (
        f"{'Model':20s} | {'Brier':>7s} | {'BSS':>7s} | {'LogLoss':>7s} | "
        f"{'ROC-AUC':>7s} | {'PR-AUC':>7s} | {'ECE':>7s} | {'Mono':>4s}"
    )
    lines.append(header)
    lines.append("-" * len(header))
    for name, res in results.items():
        ov = res["overall"]
        mono = "PASS" if res["spatial_monotonicity"]["is_monotonic"] else "FAIL"
        lines.append(
            f"{name:20s} | {ov['brier']:.5f} | {ov['bss']:+7.4f} | {ov['log_loss']:.5f} | "
            f"{ov['roc_auc']:.5f} | {ov['pr_auc']:.5f} | {ov['ece']:.5f} | {mono:>4s}"
        )
        for prov, pm in sorted(res["by_provider"].items()):
            lines.append(
                f"  [{prov:15s}] | {pm['brier']:.5f} | {pm['bss']:+7.4f} | {pm['log_loss']:.5f} | "
                f"{pm['roc_auc']:.5f} | {pm['pr_auc']:.5f} | {pm['ece']:.5f} |   -"
            )
    return "\n".join(lines)


def run_baseline_pipeline(config: BaselineConfig | None = None) -> dict[str, Any]:
    """Train baselines on ``train``, tune strictly on ``val``, then evaluate once on ``test``."""
    cfg = config or BaselineConfig()
    random.seed(cfg.seed)
    np.random.seed(cfg.seed)

    settings = DataOpsSettings()
    split_path = REPO_ROOT / "configs" / "splits" / "split_v1.json"
    manifest_path = settings.processed_dir / "manifest.json"
    split = json.loads(split_path.read_text(encoding="utf-8"))
    assert_no_leakage(split)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    prov_by_id = {str(m["match_id"]): str(m["provider"]) for m in manifest["matches"]}

    target_cfg = TargetConfig()
    eval_contract = EvalFrameContract(target_col=cfg.target_col, stride=cfg.eval_stride)

    t0 = time.perf_counter()
    print("[1/4] Loading train (stride=5 fit, stride=1 cal/base) and val (stride=1)...")
    train_ids = [str(m) for m in split["train"]]
    val_ids = [str(m) for m in split["val"]]
    test_ids = [str(m) for m in split["test"]]

    # Full train targets for base rate & Markov Platt calibration; strided train features for HGB/MLP
    train_full_df, _, train_events = _load_split_data(
        train_ids,
        prov_by_id,
        settings.processed_dir,
        eval_contract,
        target_cfg,
        stride=1,
        load_events=True,
    )
    train_fit_df, X_train_fit, _ = _load_split_data(
        train_ids,
        prov_by_id,
        settings.processed_dir,
        eval_contract,
        target_cfg,
        stride=cfg.train_stride,
        load_events=False,
    )
    val_df, X_val, _ = _load_split_data(
        val_ids,
        prov_by_id,
        settings.processed_dir,
        eval_contract,
        target_cfg,
        stride=cfg.eval_stride,
        load_events=False,
    )

    y_train_full = train_full_df[cfg.target_col].to_numpy(dtype=np.float64)
    y_train_fit = train_fit_df[cfg.target_col].to_numpy(dtype=np.float64)
    train_base_rate = float(np.mean(y_train_full))

    print(
        f"  Loaded train_full={len(train_full_df):,}, train_fit={len(train_fit_df):,} "
        f"(base_rate={train_base_rate:.4%}), val={len(val_df):,} in {time.perf_counter() - t0:.1f}s"
    )

    # Fit Model 0 & Model 1
    print("[2/4] Fitting ConstantBaseRateModel & CalibratedMarkovXTBaseline (train only)...")
    m_const = ConstantBaseRateModel().fit(y_train_full)
    m_markov = CalibratedMarkovXTBaseline(target_config=target_cfg, seed=cfg.seed).fit(
        events_by_match=train_events,
        allowed_train_ids=set(train_ids),
        train_ball_x_rel=train_full_df["ball_x_rel"].to_numpy(dtype=np.float64),
        train_ball_y_rel=train_full_df["ball_y_rel"].to_numpy(dtype=np.float64),
        train_y=y_train_full,
    )

    # Tune Model 2 (HGB) strictly on val
    print("[3/4] Tuning TabularHGBBaseline & TabularMLPBaseline strictly on val...")
    best_hgb: TabularHGBBaseline | None = None
    best_hgb_loss = float("inf")
    hgb_grid = [
        {"max_depth": d, "learning_rate": lr, "min_samples_leaf": msl, "l2_regularization": l2}
        for d in (4, 6)
        for lr in (0.03, 0.05)
        for msl in (50, 150)
        for l2 in (0.1, 1.0)
    ]
    for hp in hgb_grid:
        cand = TabularHGBBaseline(**hp, max_iter=250, seed=cfg.seed).fit(X_train_fit, y_train_fit)
        p_v = cand.predict_proba(X_val)
        metrics_v = evaluate_predictions(val_df, p_v, train_base_rate, contract=eval_contract)
        loss_v = float(metrics_v["overall"]["log_loss"])
        if loss_v < best_hgb_loss:
            best_hgb_loss = loss_v
            best_hgb = cand
    assert best_hgb is not None
    print(f"  Best HGB params (val log_loss={best_hgb_loss:.5f}): {best_hgb.params}")

    # Tune Model 3 (MLP) strictly on val
    best_mlp: TabularMLPBaseline | None = None
    best_mlp_loss = float("inf")
    mlp_grid = [
        {"hidden_layer_sizes": hls, "alpha": alpha}
        for hls in ((64, 32), (128, 64))
        for alpha in (1e-3, 1e-2)
    ]
    for mp in mlp_grid:
        cand_m = TabularMLPBaseline(**mp, max_iter=120, seed=cfg.seed).fit(X_train_fit, y_train_fit)
        p_vm = cand_m.predict_proba(X_val)
        metrics_vm = evaluate_predictions(val_df, p_vm, train_base_rate, contract=eval_contract)
        loss_vm = float(metrics_vm["overall"]["log_loss"])
        if loss_vm < best_mlp_loss:
            best_mlp_loss = loss_vm
            best_mlp = cand_m
    assert best_mlp is not None
    print(f"  Best MLP params (val log_loss={best_mlp_loss:.5f}): {best_mlp.params}")

    def _predict_all(df_split: pd.DataFrame, x_split: np.ndarray) -> dict[str, np.ndarray]:
        bx_s = df_split["ball_x_rel"].to_numpy(dtype=np.float64)
        by_s = df_split["ball_y_rel"].to_numpy(dtype=np.float64)
        return {
            "constant": m_const.predict_proba(len(df_split)),
            "markov_raw": m_markov.predict_raw(bx_s, by_s),
            "markov_cal": m_markov.predict_proba(bx_s, by_s),
            "hgb": best_hgb.predict_proba(x_split),
            "mlp": best_mlp.predict_proba(x_split),
        }

    val_preds = _predict_all(val_df, X_val)
    val_results = {
        name: evaluate_predictions(val_df, preds, train_base_rate, contract=eval_contract)
        for name, preds in val_preds.items()
    }
    print(_format_scoreboard("val", val_results))

    # ONE locked evaluation pass on frozen test split
    print("\n[4/4] Running ONE locked evaluation pass on frozen test split (4 matches)...")
    test_df, X_test, _ = _load_split_data(
        test_ids,
        prov_by_id,
        settings.processed_dir,
        eval_contract,
        target_cfg,
        stride=cfg.eval_stride,
        load_events=False,
    )
    test_preds = _predict_all(test_df, X_test)
    test_results = {
        name: evaluate_predictions(test_df, preds, train_base_rate, contract=eval_contract)
        for name, preds in test_preds.items()
    }
    print(_format_scoreboard("test (locked)", test_results))

    # Persist artifacts under data/artifacts/baselines/
    out_dir = settings.artifacts_dir / "baselines"
    out_dir.mkdir(parents=True, exist_ok=True)

    joblib.dump(
        {
            "config": cfg.model_dump(),
            "feature_names": list(TABULAR_FEATURE_NAMES),
            "train_base_rate": train_base_rate,
            "constant": m_const,
            "markov": m_markov,
            "hgb": best_hgb,
            "mlp": best_mlp,
        },
        out_dir / "baseline_models.joblib",
        compress=3,
    )

    for split_tag, df_s, preds_s in (
        ("val", val_df, val_preds),
        ("test", test_df, test_preds),
    ):
        pred_df = df_s.copy()
        for model_name, arr in preds_s.items():
            pred_df[f"pred_{model_name}"] = arr.astype(np.float32)
        pred_df.to_parquet(out_dir / f"{split_tag}_predictions.parquet", index=False)

    summary_payload = {
        "split_version": split.get("split_version"),
        "config_hash": split.get("config_hash"),
        "manifest_hash": split.get("manifest_hash"),
        "baseline_config": cfg.model_dump(),
        "eval_contract": eval_contract.model_dump(),
        "train_base_rate": train_base_rate,
        "n_train_full": int(len(train_full_df)),
        "n_train_fit": int(len(train_fit_df)),
        "n_val": int(len(val_df)),
        "n_test": int(len(test_df)),
        "markov_calibrator": {
            "coef": float(m_markov.calibrator.coef_[0, 0]),
            "intercept": float(m_markov.calibrator.intercept_[0]),
        },
        "best_hgb_params": best_hgb.params,
        "best_mlp_params": best_mlp.params,
        "val": val_results,
        "test": test_results,
    }
    (out_dir / "baseline_metrics.json").write_text(
        json.dumps(summary_payload, indent=2) + "\n", encoding="utf-8"
    )
    print(f"\nSaved baseline artifacts to {out_dir}")
    return summary_payload


def main() -> int:
    """CLI entrypoint for Phase 2 Chunk 2C baseline training and locked evaluation."""
    parser = argparse.ArgumentParser(description="Train and evaluate Tactical-AI xT baselines.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--train-stride", type=int, default=5)
    parser.add_argument("--eval-stride", type=int, default=1)
    args = parser.parse_args()
    run_baseline_pipeline(
        BaselineConfig(
            seed=args.seed,
            train_stride=args.train_stride,
            eval_stride=args.eval_stride,
        )
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
