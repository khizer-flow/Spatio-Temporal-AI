"""Expected Threat (xT) supervision targets and train-only Markov transition surface (`WP-03`).

Canonical conventions (`AGENTS.md` §4 & `DOCUMENTATION.md` §4.2):
    * Pitch domain: ``105.0 m x 68.0 m``, center origin ``(0.0, 0.0)``,
      ``x in [-52.5, +52.5]``, ``y in [-34.0, +34.0]``.
    * Possession-relative orientation: 180-degree rotation ``(x, y) -> (-x, -y)``
      whenever ``possession_team == "away"`` (never an x-only mirror).
    * Zero boundary leakage: possession chains and horizon targets never cross
      match or period (half-time) boundaries, and ``MarkovTransitionXT`` enforces
      a strict ``allowed_train_ids`` guardrail so ``val``/``test`` matches can
      never enter ``.fit()``.
"""

from __future__ import annotations

import json
import sys
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pandas as pd
from pydantic import BaseModel, Field
from scipy.interpolate import RegularGridInterpolator
from sklearn.linear_model import LogisticRegression

from ml.data_ops.config import REPO_ROOT, DataOpsSettings
from ml.evaluation.splits import assert_no_leakage

XTMode = Literal["shot", "goal"]

TARGET_COLUMNS: tuple[str, ...] = (
    "frame_idx",
    "period",
    "t_ms",
    "possession_team",
    "possession_player_id",
    "possession_id",
    "ball_x_rel",
    "ball_y_rel",
    "y_shot_10s",
    "y_goal_10s",
)


class TargetConfig(BaseModel):
    """Configuration for frame-level horizon targets and the 12x8 Markov xT surface."""

    horizon_s: float = Field(default=10.0, gt=0.0)
    max_dead_gap_s: float = Field(default=2.0, ge=0.0)
    grid_x_bins: int = Field(default=12, ge=2)
    grid_y_bins: int = Field(default=8, ge=2)
    pitch_length: float = Field(default=105.0, gt=0.0)
    pitch_width: float = Field(default=68.0, gt=0.0)
    markov_max_iter: int = Field(default=20, ge=1)
    markov_tol: float = Field(default=1e-6, gt=0.0)
    laplace_alpha: float = Field(default=1.0, gt=0.0)
    goal_prior_strength: float = Field(default=5.0, ge=0.0)


def _possession_sign(possession_team: str | np.ndarray | pd.Series) -> np.ndarray:
    """Return ``+1.0`` for ``home``, ``-1.0`` for ``away``, and ``NaN`` otherwise."""
    arr = np.asarray(possession_team, dtype=object)
    out = np.full(arr.shape, np.nan, dtype=np.float64)
    out[arr == "home"] = 1.0
    out[arr == "away"] = -1.0
    return out


def to_possession_relative_coords(
    x: np.ndarray | pd.Series | float,
    y: np.ndarray | pd.Series | float,
    possession_team: str | np.ndarray | pd.Series,
) -> tuple[np.ndarray, np.ndarray]:
    """Rotate canonical ``STATIC_HOME_AWAY`` coordinates into possession-relative view.

    Applies a 180-degree rotation ``(x, y) -> (-x, -y)`` whenever
    ``possession_team == "away"`` so the possessing team always attacks ``+x``.
    """
    x_arr = np.asarray(x, dtype=np.float64)
    y_arr = np.asarray(y, dtype=np.float64)
    sign = _possession_sign(possession_team)
    return x_arr * sign, y_arr * sign


def rotate_vector_possession_relative(
    vx: np.ndarray | pd.Series | float,
    vy: np.ndarray | pd.Series | float,
    possession_team: str | np.ndarray | pd.Series,
) -> tuple[np.ndarray, np.ndarray]:
    """Rotate velocity or acceleration vectors by 180 degrees when away is in possession."""
    return to_possession_relative_coords(vx, vy, possession_team)


def summarize_split_distribution(
    split_path: Path,
    manifest_path: Path,
) -> dict[str, Any]:
    """Summarize provider and frame counts across ``train``/``val``/``test`` without touching test data.

    Raises:
        ValueError: If ``assert_no_leakage`` detects overlap or a split match is missing from manifest.
    """
    split = json.loads(split_path.read_text(encoding="utf-8"))
    assert_no_leakage(split)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    by_id = {str(m["match_id"]): m for m in manifest.get("matches", [])}

    summary: dict[str, Any] = {
        "split_version": split.get("split_version"),
        "config_hash": split.get("config_hash"),
        "manifest_hash": split.get("manifest_hash"),
        "splits": {},
    }
    for part in ("train", "val", "test"):
        mids = [str(m) for m in split[part]]
        providers: dict[str, int] = {}
        total_frames = 0
        alive_frames = 0
        for mid in mids:
            if mid not in by_id:
                raise ValueError(f"Match '{mid}' from split '{part}' not found in manifest.")
            entry = by_id[mid]
            prov = str(entry["provider"])
            providers[prov] = providers.get(prov, 0) + 1
            total_frames += int(entry.get("total_10hz_frames", 0))
            alive_frames += int(entry.get("alive_frames", 0))
        summary["splits"][part] = {
            "n_matches": len(mids),
            "by_provider": dict(sorted(providers.items())),
            "total_10hz_frames": total_frames,
            "alive_frames": alive_frames,
            "match_ids": mids,
        }
    return summary


def build_frame_targets(
    frames_df: pd.DataFrame,
    tracking_df: pd.DataFrame,
    events_df: pd.DataFrame,
    config: TargetConfig | None = None,
) -> pd.DataFrame:
    """Build per-frame unbroken-possession horizon targets for a single match.

    Each period is processed strictly independently so labels never cross half-time
    or match boundaries. A frame at ``t_ms`` owned by ``team`` receives
    ``y_shot_10s = 1.0`` iff ``team`` executes a ``shot`` event in the same period
    at ``t_shot in [t_ms, min(t_ms + horizon_ms, chain_end_ms)]`` with zero
    intervening opponent possession or dead-ball stoppage exceeding ``max_dead_gap_s``.
    """
    cfg = config or TargetConfig()
    if frames_df.empty:
        return pd.DataFrame(columns=list(TARGET_COLUMNS))

    horizon_ms = int(round(cfg.horizon_s * 1000.0))
    max_gap_ms = int(round(cfg.max_dead_gap_s * 1000.0))

    blocks: list[pd.DataFrame] = []
    next_poss_id = 0

    for period_raw, f_grp in frames_df.groupby("period", sort=True):
        period = int(period_raw)
        f_p = f_grp.sort_values(["t_ms", "frame_idx"]).reset_index(drop=True)
        t_all = f_p["t_ms"].to_numpy(dtype=np.int64)
        alive_all = f_p["alive"].fillna(False).to_numpy(dtype=bool)
        poss_all = f_p["possession_team"].astype(object).to_numpy()
        valid_mask = alive_all & np.isin(poss_all, ["home", "away"])

        active_pos = np.flatnonzero(valid_mask)
        if len(active_pos) == 0:
            continue

        ev_p = (
            events_df[events_df["period"] == period]
            if not events_df.empty
            else pd.DataFrame(columns=["t_ms", "team", "type", "is_goal"])
        )
        break_ev_t = np.sort(
            ev_p[ev_p["type"].isin(["shot", "set_piece"])]["t_ms"].to_numpy(dtype=np.int64)
        )
        shot_ev = ev_p[ev_p["type"] == "shot"]
        shots_by_team: dict[str, np.ndarray] = {}
        goals_by_team: dict[str, np.ndarray] = {}
        for side in ("home", "away"):
            side_shots = shot_ev[shot_ev["team"] == side]
            shots_by_team[side] = np.sort(side_shots["t_ms"].to_numpy(dtype=np.int64))
            goals_by_team[side] = np.sort(
                side_shots[side_shots["is_goal"].fillna(False).astype(bool)]["t_ms"].to_numpy(
                    dtype=np.int64
                )
            )

        # Segment active frames into unbroken possession chains within this period
        n_act = len(active_pos)
        poss_ids = np.empty(n_act, dtype=np.int64)
        chain_starts: list[int] = [0]

        for k in range(1, n_act):
            prev_idx = int(active_pos[k - 1])
            curr_idx = int(active_pos[k])
            prev_team = poss_all[prev_idx]
            curr_team = poss_all[curr_idx]
            prev_t = int(t_all[prev_idx])
            curr_t = int(t_all[curr_idx])

            broken = False
            if curr_team != prev_team or (curr_t - prev_t) > max_gap_ms:
                broken = True
            elif curr_idx > prev_idx + 1:
                opp_team = "away" if prev_team == "home" else "home"
                if np.any(poss_all[prev_idx + 1 : curr_idx] == opp_team):
                    broken = True

            if not broken and len(break_ev_t) > 0:
                # A shot or set-piece at [prev_t, curr_t) concludes the prior chain
                pos_b = int(np.searchsorted(break_ev_t, prev_t, side="left"))
                if pos_b < len(break_ev_t) and int(break_ev_t[pos_b]) < curr_t:
                    broken = True

            if broken:
                chain_starts.append(k)

        chain_starts.append(n_act)
        y_shot = np.zeros(n_act, dtype=np.float32)
        y_goal = np.zeros(n_act, dtype=np.float32)

        for c_idx in range(len(chain_starts) - 1):
            lo = chain_starts[c_idx]
            hi = chain_starts[c_idx + 1]
            poss_ids[lo:hi] = next_poss_id
            next_poss_id += 1

            last_pos = int(active_pos[hi - 1])
            team = str(poss_all[last_pos])
            t_last = int(t_all[last_pos])

            # Cap chain_end_ms before next chain or opponent possession, allowing up to max_gap_ms
            # for a shot timestamp right as the ball goes dead / enters the goal.
            chain_end_ms = t_last + min(1000, max_gap_ms)
            if hi < n_act:
                next_act_t = int(t_all[int(active_pos[hi])])
                chain_end_ms = min(chain_end_ms, next_act_t - 1)
            if last_pos + 1 < len(t_all):
                opp_team = "away" if team == "home" else "home"
                tail_opp = np.flatnonzero(poss_all[last_pos + 1 :] == opp_team)
                if len(tail_opp) > 0:
                    opp_t = int(t_all[last_pos + 1 + int(tail_opp[0])])
                    chain_end_ms = min(chain_end_ms, opp_t - 1)

            chain_t = t_all[active_pos[lo:hi]]
            upper_t = np.minimum(chain_t + horizon_ms, chain_end_ms)

            s_arr = shots_by_team[team]
            if len(s_arr) > 0:
                s_idx = np.searchsorted(s_arr, chain_t, side="left")
                in_bounds = s_idx < len(s_arr)
                safe_idx = np.clip(s_idx, 0, len(s_arr) - 1)
                has_shot = in_bounds & (s_arr[safe_idx] <= upper_t)
                y_shot[lo:hi] = has_shot.astype(np.float32)

            g_arr = goals_by_team[team]
            if len(g_arr) > 0:
                g_idx = np.searchsorted(g_arr, chain_t, side="left")
                in_bounds = g_idx < len(g_arr)
                safe_idx = np.clip(g_idx, 0, len(g_arr) - 1)
                has_goal = in_bounds & (g_arr[safe_idx] <= upper_t)
                y_goal[lo:hi] = has_goal.astype(np.float32)

        act_df = f_p.iloc[active_pos][
            ["frame_idx", "period", "t_ms", "possession_team", "possession_player_id"]
        ].copy()
        act_df["possession_id"] = poss_ids
        act_df["y_shot_10s"] = y_shot
        act_df["y_goal_10s"] = y_goal
        blocks.append(act_df)

    if not blocks:
        return pd.DataFrame(columns=list(TARGET_COLUMNS))

    out = pd.concat(blocks, ignore_index=True)

    # Attach possession-relative ball coordinates
    if not tracking_df.empty:
        ball_trk = (
            tracking_df[tracking_df["team"] == "ball"][["frame_idx", "x", "y"]]
            .drop_duplicates(subset=["frame_idx"], keep="first")
            .rename(columns={"x": "_ball_x", "y": "_ball_y"})
        )
        out = out.merge(ball_trk, on="frame_idx", how="left")
        bx_rel, by_rel = to_possession_relative_coords(
            out["_ball_x"].to_numpy(dtype=np.float64),
            out["_ball_y"].to_numpy(dtype=np.float64),
            out["possession_team"].to_numpy(dtype=object),
        )
        out["ball_x_rel"] = bx_rel.astype(np.float32)
        out["ball_y_rel"] = by_rel.astype(np.float32)
        out = out.drop(columns=["_ball_x", "_ball_y"])
    else:
        out["ball_x_rel"] = np.float32(np.nan)
        out["ball_y_rel"] = np.float32(np.nan)

    return out[list(TARGET_COLUMNS)]


class MarkovTransitionXT:
    """12x8 Markov transition Expected Threat (xT) surface fit strictly on ``train`` matches.

    Solves the Bellman / Markov value iteration equation on a canonical
    ``105.0 m x 68.0 m`` possession-relative pitch (attacking ``+x``):

        V^{(k+1)}(z) = p_shot(z) * r(z) + p_move(z) * sum_{z'} T(z -> z') V^{(k)}(z')

    Supports two reward modes:
        * ``mode="shot"``: ``r(z) = 1.0`` (Markov probability a possession reaches a shot).
        * ``mode="goal"``: ``r(z) = g_shrunk(z)`` (Bayesian-shrunk zone xG conversion rate
          combining empirical cell goals with a distance/angle logistic prior fit strictly
          on ``train`` shots).
    """

    def __init__(self, config: TargetConfig | None = None) -> None:
        self.config = config or TargetConfig()
        self.grid_shot_xt_: np.ndarray | None = None
        self.grid_goal_xt_: np.ndarray | None = None
        self.p_shot_: np.ndarray | None = None
        self.p_move_: np.ndarray | None = None
        self.goal_rate_: np.ndarray | None = None
        self.n_iter_shot_: int = 0
        self.n_iter_goal_: int = 0
        self.train_match_ids_: list[str] = []
        self.fit_stats_: dict[str, int] = {}
        self._interp_shot: RegularGridInterpolator | None = None
        self._interp_goal: RegularGridInterpolator | None = None

    def _cell_centers(self) -> tuple[np.ndarray, np.ndarray]:
        half_l = self.config.pitch_length / 2.0
        half_w = self.config.pitch_width / 2.0
        x_edges = np.linspace(-half_l, half_l, self.config.grid_x_bins + 1)
        y_edges = np.linspace(-half_w, half_w, self.config.grid_y_bins + 1)
        return 0.5 * (x_edges[:-1] + x_edges[1:]), 0.5 * (y_edges[:-1] + y_edges[1:])

    def _coords_to_bins(
        self, x_rel: np.ndarray, y_rel: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        half_l = self.config.pitch_length / 2.0
        half_w = self.config.pitch_width / 2.0
        nx = self.config.grid_x_bins
        ny = self.config.grid_y_bins

        ix = np.floor((x_rel + half_l) / self.config.pitch_length * nx).astype(np.int64)
        iy = np.floor((y_rel + half_w) / self.config.pitch_width * ny).astype(np.int64)
        return np.clip(ix, 0, nx - 1), np.clip(iy, 0, ny - 1)

    def _shot_geometry(self, x_rel: np.ndarray, y_rel: np.ndarray) -> np.ndarray:
        """Compute ``[distance_to_goal_m, abs_angle_to_goal_rad]`` for goal at ``(+L/2, 0)``."""
        goal_x = self.config.pitch_length / 2.0
        dx = np.maximum(goal_x - x_rel, 0.25)
        dy = y_rel
        dist = np.hypot(dx, dy)
        angle = np.abs(np.arctan2(dy, dx))
        return np.column_stack([dist, angle])

    def _fit_goal_prior(
        self,
        shot_x: np.ndarray,
        shot_y: np.ndarray,
        shot_is_goal: np.ndarray,
    ) -> np.ndarray:
        """Fit a smooth distance/angle xG prior strictly on ``train`` shots and evaluate on grid."""
        xc, yc = self._cell_centers()
        gx, gy = np.meshgrid(xc, yc, indexing="ij")
        grid_feats = self._shot_geometry(gx.ravel(), gy.ravel())

        n_shots = len(shot_is_goal)
        n_goals = int(shot_is_goal.sum())
        if n_shots >= 5 and 0 < n_goals < n_shots:
            clf = LogisticRegression(C=1.0, random_state=42)
            clf.fit(self._shot_geometry(shot_x, shot_y), shot_is_goal.astype(int))
            prior = clf.predict_proba(grid_feats)[:, 1]
        else:
            base = (n_goals + 0.5) / (n_shots + 5.0)
            # Monotonic distance decay fallback when shots have 0 or 100% goals in tiny synthetic tests
            prior = np.clip(base * np.exp(-grid_feats[:, 0] / 35.0), 1e-4, 0.99)
        return prior.reshape(self.config.grid_x_bins, self.config.grid_y_bins)

    def _solve_bellman(
        self,
        p_shot: np.ndarray,
        p_move: np.ndarray,
        reward: np.ndarray,
        transition: np.ndarray,
    ) -> tuple[np.ndarray, int]:
        """Run Markov value iteration until convergence."""
        n_cells = p_shot.size
        v = np.zeros(n_cells, dtype=np.float64)
        immediate = (p_shot * reward).ravel()
        pm = p_move.ravel()

        n_iter = 0
        for step in range(1, self.config.markov_max_iter + 1):
            n_iter = step
            v_next = immediate + pm * (transition @ v)
            diff = float(np.max(np.abs(v_next - v)))
            v = v_next
            if diff < self.config.markov_tol:
                break
        return np.clip(v, 0.0, 1.0).reshape(p_shot.shape), n_iter

    def fit(
        self,
        events_by_match: Mapping[str, pd.DataFrame],
        allowed_train_ids: set[str] | frozenset[str],
    ) -> MarkovTransitionXT:
        """Fit the 12x8 Markov transition matrices strictly on ``allowed_train_ids``."""
        allowed = {str(m) for m in allowed_train_ids}
        if not allowed:
            raise ValueError("allowed_train_ids must be non-empty.")

        provided = {str(m) for m in events_by_match}
        if not provided:
            raise ValueError("events_by_match must contain at least one training match.")

        disallowed = provided - allowed
        if disallowed:
            raise ValueError(
                f"Data leakage blocked: non-train match_ids passed to MarkovTransitionXT.fit: "
                f"{sorted(disallowed)}"
            )

        nx = self.config.grid_x_bins
        ny = self.config.grid_y_bins
        n_cells = nx * ny

        shots = np.zeros((nx, ny), dtype=np.float64)
        goals = np.zeros((nx, ny), dtype=np.float64)
        moves = np.zeros((nx, ny), dtype=np.float64)
        losses = np.zeros((nx, ny), dtype=np.float64)
        trans_counts = np.zeros((n_cells, n_cells), dtype=np.float64)

        all_shot_x: list[np.ndarray] = []
        all_shot_y: list[np.ndarray] = []
        all_shot_g: list[np.ndarray] = []

        for mid in sorted(provided):
            ev = events_by_match[mid]
            if ev.empty:
                continue
            valid = ev[
                ev["team"].isin(["home", "away"]) & ev["x_start"].notna() & ev["y_start"].notna()
            ]
            if valid.empty:
                continue

            xs_rel, ys_rel = to_possession_relative_coords(
                valid["x_start"].to_numpy(dtype=np.float64),
                valid["y_start"].to_numpy(dtype=np.float64),
                valid["team"].to_numpy(dtype=object),
            )
            xe_rel, ye_rel = to_possession_relative_coords(
                valid["x_end"].to_numpy(dtype=np.float64),
                valid["y_end"].to_numpy(dtype=np.float64),
                valid["team"].to_numpy(dtype=object),
            )

            ev_type = valid["type"].astype(str).to_numpy()
            raw_type = valid["raw_type"].astype(str).to_numpy()
            prov = valid["provider"].astype(str).to_numpy()
            is_goal_arr = valid["is_goal"].fillna(False).to_numpy(dtype=bool)

            ix_s, iy_s = self._coords_to_bins(xs_rel, ys_rel)
            src_flat = ix_s * ny + iy_s

            # 1. Shots
            shot_mask = ev_type == "shot"
            if shot_mask.any():
                np.add.at(shots, (ix_s[shot_mask], iy_s[shot_mask]), 1.0)
                g_mask = shot_mask & is_goal_arr
                if g_mask.any():
                    np.add.at(goals, (ix_s[g_mask], iy_s[g_mask]), 1.0)
                all_shot_x.append(xs_rel[shot_mask])
                all_shot_y.append(ys_rel[shot_mask])
                all_shot_g.append(is_goal_arr[shot_mask])

            # 2. Successful ball progressions (passes with finite endpoints)
            move_mask = (ev_type == "pass") & np.isfinite(xe_rel) & np.isfinite(ye_rel)
            if move_mask.any():
                ix_e, iy_e = self._coords_to_bins(xe_rel[move_mask], ye_rel[move_mask])
                dst_flat = ix_e * ny + iy_e
                np.add.at(moves, (ix_s[move_mask], iy_s[move_mask]), 1.0)
                np.add.at(trans_counts, (src_flat[move_mask], dst_flat), 1.0)

            # 3. Possession-ending losses / turnovers across both providers
            raw_upper = np.char.upper(raw_type.astype(str))
            sc_loss = (
                (prov == "skillcorner")
                & (raw_type == "player_possession")
                & (ev_type == "possession")
            )
            met_loss = (prov == "metrica") & np.isin(
                raw_upper, ["BALL LOST", "BALL OUT", "BALL_OUT"]
            )
            loss_mask = sc_loss | met_loss
            if loss_mask.any():
                np.add.at(losses, (ix_s[loss_mask], iy_s[loss_mask]), 1.0)

        # Ensure strict contraction (p_shot + p_move < 1) via Laplace turnover prior
        denom = shots + moves + losses + self.config.laplace_alpha
        p_shot = shots / denom
        p_move = moves / denom

        # Guarantee at least 5% dissipation per move step so Markov iteration is always well-conditioned
        total_active = p_shot + p_move
        scale = np.where(total_active > 0.95, 0.95 / np.maximum(total_active, 1e-12), 1.0)
        p_shot = p_shot * scale
        p_move = p_move * scale

        row_sums = trans_counts.sum(axis=1, keepdims=True)
        transition = np.divide(
            trans_counts,
            row_sums,
            out=np.zeros_like(trans_counts),
            where=row_sums > 0.0,
        )

        shot_x_cat = np.concatenate(all_shot_x) if all_shot_x else np.array([], dtype=np.float64)
        shot_y_cat = np.concatenate(all_shot_y) if all_shot_y else np.array([], dtype=np.float64)
        shot_g_cat = np.concatenate(all_shot_g) if all_shot_g else np.array([], dtype=bool)
        g_prior = self._fit_goal_prior(shot_x_cat, shot_y_cat, shot_g_cat)
        m = self.config.goal_prior_strength
        goal_rate = (goals + m * g_prior) / (shots + m)

        self.p_shot_ = p_shot
        self.p_move_ = p_move
        self.goal_rate_ = goal_rate
        self.grid_shot_xt_, self.n_iter_shot_ = self._solve_bellman(
            p_shot, p_move, np.ones_like(p_shot), transition
        )
        self.grid_goal_xt_, self.n_iter_goal_ = self._solve_bellman(
            p_shot, p_move, goal_rate, transition
        )

        xc, yc = self._cell_centers()
        self._interp_shot = RegularGridInterpolator(
            (xc, yc), self.grid_shot_xt_, method="linear", bounds_error=False, fill_value=None
        )
        self._interp_goal = RegularGridInterpolator(
            (xc, yc), self.grid_goal_xt_, method="linear", bounds_error=False, fill_value=None
        )
        self.train_match_ids_ = sorted(provided)
        self.fit_stats_ = {
            "n_matches": len(provided),
            "n_shots": int(shots.sum()),
            "n_goals": int(goals.sum()),
            "n_moves": int(moves.sum()),
            "n_losses": int(losses.sum()),
        }
        return self

    def predict(
        self,
        x_rel: np.ndarray | pd.Series | float,
        y_rel: np.ndarray | pd.Series | float,
        mode: XTMode = "shot",
        interpolate: bool = True,
    ) -> np.ndarray:
        """Predict Markov xT values at possession-relative ``(x_rel, y_rel)`` coordinates."""
        if self.grid_shot_xt_ is None or self.grid_goal_xt_ is None:
            raise RuntimeError("MarkovTransitionXT must be fit before calling predict().")

        x_arr = np.asarray(x_rel, dtype=np.float64)
        y_arr = np.asarray(y_rel, dtype=np.float64)
        scalar = x_arr.ndim == 0 and y_arr.ndim == 0
        x_flat = np.atleast_1d(x_arr).ravel()
        y_flat = np.atleast_1d(y_arr).ravel()

        half_l = self.config.pitch_length / 2.0
        half_w = self.config.pitch_width / 2.0
        finite = np.isfinite(x_flat) & np.isfinite(y_flat)
        out = np.full(x_flat.shape, np.nan, dtype=np.float64)

        if finite.any():
            xc_in = np.clip(x_flat[finite], -half_l, half_l)
            yc_in = np.clip(y_flat[finite], -half_w, half_w)
            if interpolate:
                interp = self._interp_shot if mode == "shot" else self._interp_goal
                assert interp is not None
                xc, yc = self._cell_centers()
                pts = np.column_stack(
                    [np.clip(xc_in, xc[0], xc[-1]), np.clip(yc_in, yc[0], yc[-1])]
                )
                vals = interp(pts)
            else:
                grid = self.grid_shot_xt_ if mode == "shot" else self.grid_goal_xt_
                ix, iy = self._coords_to_bins(xc_in, yc_in)
                vals = grid[ix, iy]
            out[finite] = np.clip(vals, 0.0, 1.0)

        if scalar:
            return out[0:1]
        return out.reshape(np.broadcast_shapes(x_arr.shape, y_arr.shape))


def main() -> int:
    """Print split_v1 vendor breakdown and fit/audit train-only xT targets (test remains frozen)."""
    settings = DataOpsSettings()
    split_path = REPO_ROOT / "configs" / "splits" / "split_v1.json"
    manifest_path = settings.processed_dir / "manifest.json"
    if not split_path.exists() or not manifest_path.exists():
        print("[FAIL] Missing split_v1.json or processed manifest.json.", flush=True)
        return 1

    dist = summarize_split_distribution(split_path, manifest_path)
    print("=" * 72)
    print("Tactical-AI Phase 2 (Chunk 2A) — Split Distribution & Train-Only xT Audit")
    print("=" * 72)
    print(
        f"split={dist['split_version']} | config_hash={dist['config_hash']} | "
        f"manifest_hash={dist['manifest_hash']}"
    )
    for part in ("train", "val", "test"):
        info = dist["splits"][part]
        print(
            f"  {part:5s}: {info['n_matches']:2d} matches | providers={info['by_provider']} | "
            f"alive={info['alive_frames']:,} / {info['total_10hz_frames']:,} 10 Hz frames"
        )

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    prov_by_id = {str(m["match_id"]): str(m["provider"]) for m in manifest["matches"]}
    train_ids = set(dist["splits"]["train"]["match_ids"])

    cfg = TargetConfig()
    events_by_match: dict[str, pd.DataFrame] = {}
    target_frames: list[pd.DataFrame] = []

    for mid in sorted(train_ids):
        mdir = settings.processed_dir / prov_by_id[mid] / mid
        fr = pd.read_parquet(mdir / "frames.parquet")
        tr = pd.read_parquet(mdir / "tracking.parquet", columns=["frame_idx", "team", "x", "y"])
        ev = pd.read_parquet(mdir / "events.parquet")
        events_by_match[mid] = ev
        target_frames.append(build_frame_targets(fr, tr, ev, config=cfg))

    train_targets = pd.concat(target_frames, ignore_index=True)
    markov = MarkovTransitionXT(config=cfg).fit(events_by_match, allowed_train_ids=train_ids)

    n_fr = len(train_targets)
    shot_pos = int(train_targets["y_shot_10s"].sum())
    goal_pos = int(train_targets["y_goal_10s"].sum())
    print("\n--- Train-Only Horizon Targets (15 train matches; test untouched) ---")
    print(f"  Active possession frames : {n_fr:,}")
    print(f"  y_shot_10s positives     : {shot_pos:,} ({100.0 * shot_pos / max(n_fr, 1):.2f}%)")
    print(f"  y_goal_10s positives     : {goal_pos:,} ({100.0 * goal_pos / max(n_fr, 1):.3f}%)")

    print("\n--- Train-Only 12x8 Markov Transition xT Surface ---")
    print(
        f"  Events used: shots={markov.fit_stats_['n_shots']:,}, "
        f"goals={markov.fit_stats_['n_goals']:,}, "
        f"moves={markov.fit_stats_['n_moves']:,}, "
        f"losses={markov.fit_stats_['n_losses']:,}"
    )
    print(
        f"  Convergence: shot_iters={markov.n_iter_shot_}, goal_iters={markov.n_iter_goal_} "
        f"(tol={cfg.markov_tol})"
    )

    bx = train_targets["ball_x_rel"].to_numpy(dtype=np.float64)
    by = train_targets["ball_y_rel"].to_numpy(dtype=np.float64)
    pred_shot = markov.predict(bx, by, mode="shot", interpolate=True)
    pred_goal = markov.predict(bx, by, mode="goal", interpolate=True)
    y_s = train_targets["y_shot_10s"].to_numpy(dtype=np.float64)

    zones = [
        ("Defensive Third (x < -17.5)", bx < -17.5),
        ("Middle Third (|x| <= 17.5)", (bx >= -17.5) & (bx <= 17.5)),
        ("Attacking Third (x > 17.5)", bx > 17.5),
        ("Opponent Box (x > 36, |y| < 20.16)", (bx > 36.0) & (np.abs(by) < 20.16)),
    ]
    print("\n--- Train Spatial Monotonicity Check (Possession-Relative +x) ---")
    for name, mask in zones:
        if mask.any():
            print(
                f"  {name:36s}: n={int(mask.sum()):7,d} | "
                f"emp_y_shot_10s={y_s[mask].mean():.4f} | "
                f"markov_shot_xt={np.nanmean(pred_shot[mask]):.4f} | "
                f"markov_goal_xt={np.nanmean(pred_goal[mask]):.4f}"
            )
    return 0


if __name__ == "__main__":
    sys.exit(main())
