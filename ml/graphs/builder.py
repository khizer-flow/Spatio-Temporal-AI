"""Variable-node dynamic pitch graph builder and lazy temporal window dataset (`WP-03`).

Canonical conventions (`AGENTS.md` §4 & `DOCUMENTATION.md` §4.1):
    * Pitch domain: ``105.0 m x 68.0 m``, center origin ``(0.0, 0.0)``.
    * Possession-relative orientation: 180-degree rotation ``(x, y) -> (-x, -y)``
      (and identically for velocities/accelerations) whenever ``possession_team == "away"``
      so the possessing team always attacks ``+x``.
    * Node roles are encoded strictly as possession-relative flags
      (``is_attacking_team``, ``is_defending_team``, ``is_ball``, ``is_goalkeeper``,
      ``is_ball_carrier``, ``is_detected``, ``was_interpolated``) — never raw
      ``is_home`` / ``is_away`` — preserving exact 180-degree rotational symmetry.
    * Native variable ``N_t`` active nodes with zero padding at ``(0, 0)``.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pandas as pd
import torch
from pydantic import BaseModel, Field
from scipy.spatial import Delaunay, QhullError
from torch.utils.data import Dataset
from torch_geometric.data import Batch, Data

from ml.data_ops.voronoi import voronoi_areas
from ml.graphs.targets import TargetConfig, build_frame_targets

NODE_FEATURE_NAMES: tuple[str, ...] = (
    "x_norm",
    "y_norm",
    "vx_norm",
    "vy_norm",
    "speed_norm",
    "ax_norm",
    "ay_norm",
    "is_attacking_team",
    "is_defending_team",
    "is_ball",
    "is_goalkeeper",
    "is_ball_carrier",
    "is_detected",
    "was_interpolated",
    "dist_to_opp_goal_norm",
    "sin_angle_to_opp_goal",
    "cos_angle_to_opp_goal",
    "dist_to_ball_norm",
    "sin_angle_to_ball",
    "cos_angle_to_ball",
    "voronoi_area_norm",
    "heading_to_goal_cos",
)
NODE_FEATURE_DIM: int = len(NODE_FEATURE_NAMES)

EDGE_FEATURE_NAMES: tuple[str, ...] = (
    "distance_norm",
    "dx_norm",
    "dy_norm",
    "rel_vx_norm",
    "rel_vy_norm",
    "closing_speed_norm",
    "same_team",
    "is_ball_edge",
    "passing_lane_sin",
    "passing_lane_cos",
    "corridor_clearance_norm",
)
EDGE_FEATURE_DIM: int = len(EDGE_FEATURE_NAMES)

_VMAX_NORM: float = 12.0
_AMAX_NORM: float = 8.0

_TEAM_HOME: int = 0
_TEAM_AWAY: int = 1
_TEAM_BALL: int = 2


class GraphBuilderConfig(BaseModel):
    """Typed configuration for variable-node pitch graph construction."""

    pitch_length: float = Field(default=105.0, gt=0.0)
    pitch_width: float = Field(default=68.0, gt=0.0)
    use_delaunay: bool = Field(default=True)
    k_nearest_players: int = Field(default=3, ge=0)
    k_pressure_defenders: int = Field(default=3, ge=0)
    include_ball_edges: bool = Field(default=True)
    recompute_voronoi: bool = Field(default=False)
    eps: float = Field(default=1e-6, gt=0.0)


def _encode_team_codes(team: np.ndarray) -> np.ndarray:
    """Map string/object team labels (``home``, ``away``, ``ball``) to int8 codes."""
    arr = np.asarray(team)
    if np.issubdtype(arr.dtype, np.integer):
        return arr.astype(np.int8, copy=False)
    codes = np.full(arr.shape[0], -1, dtype=np.int8)
    str_arr = arr.astype(str)
    codes[str_arr == "home"] = _TEAM_HOME
    codes[str_arr == "away"] = _TEAM_AWAY
    codes[str_arr == "ball"] = _TEAM_BALL
    return codes


def _build_sparse_edges(
    pos_r: np.ndarray,
    player_idx: np.ndarray,
    def_idx: np.ndarray,
    ball_idx: np.ndarray,
    carrier_idx: int | None,
    cfg: GraphBuilderConfig,
) -> tuple[np.ndarray, np.ndarray]:
    """Construct deduplicated, canonically sorted directed sparse edges ``(src, dst)``."""
    n_players = len(player_idx)
    src_parts: list[np.ndarray] = []
    dst_parts: list[np.ndarray] = []

    if n_players >= 2:
        p_coords = pos_r[player_idx]
        # 1. Delaunay triangulation over active players
        if cfg.use_delaunay and n_players >= 4:
            try:
                tri = Delaunay(p_coords)
                simplices = tri.simplices
                u = np.concatenate([simplices[:, 0], simplices[:, 1], simplices[:, 2]])
                v = np.concatenate([simplices[:, 1], simplices[:, 2], simplices[:, 0]])
                p_u = player_idx[u]
                p_v = player_idx[v]
                src_parts.extend([p_u, p_v])
                dst_parts.extend([p_v, p_u])
            except QhullError:
                pass

        # 2. k-NN player-to-player edges (or complete graph when < 4 players)
        diff = p_coords[:, None, :] - p_coords[None, :, :]
        dist_mat = np.hypot(diff[:, :, 0], diff[:, :, 1])
        np.fill_diagonal(dist_mat, np.inf)

        if n_players < 4 or cfg.k_nearest_players >= n_players - 1:
            ii, jj = np.where(~np.eye(n_players, dtype=bool))
            src_parts.append(player_idx[ii])
            dst_parts.append(player_idx[jj])
        elif cfg.k_nearest_players > 0:
            k = min(cfg.k_nearest_players, n_players - 1)
            nn_cols = np.argsort(dist_mat, axis=1, kind="stable")[:, :k]
            ii = np.repeat(np.arange(n_players, dtype=np.int64), k)
            jj = nn_cols.ravel()
            p_u = player_idx[ii]
            p_v = player_idx[jj]
            src_parts.extend([p_u, p_v])
            dst_parts.extend([p_v, p_u])

    # 3. Ball-to-all-players bidirectional edges
    if cfg.include_ball_edges and len(ball_idx) > 0 and n_players > 0:
        b_i = int(ball_idx[0])
        b_rep = np.full(n_players, b_i, dtype=np.int64)
        src_parts.extend([b_rep, player_idx])
        dst_parts.extend([player_idx, b_rep])

    # 4. Nearest defending players to ball carrier pressure edges
    if cfg.k_pressure_defenders > 0 and carrier_idx is not None and len(def_idx) > 0:
        c_pos = pos_r[carrier_idx]
        d_pos = pos_r[def_idx]
        d_dist = np.hypot(d_pos[:, 0] - c_pos[0], d_pos[:, 1] - c_pos[1])
        k_press = min(cfg.k_pressure_defenders, len(def_idx))
        nearest_def = def_idx[np.argsort(d_dist, kind="stable")[:k_press]]
        c_rep = np.full(k_press, carrier_idx, dtype=np.int64)
        src_parts.extend([nearest_def, c_rep])
        dst_parts.extend([c_rep, nearest_def])

    if not src_parts:
        return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64)

    src_all = np.concatenate(src_parts).astype(np.int64, copy=False)
    dst_all = np.concatenate(dst_parts).astype(np.int64, copy=False)
    non_self = src_all != dst_all
    src_all = src_all[non_self]
    dst_all = dst_all[non_self]

    if len(src_all) == 0:
        return src_all, dst_all

    # Deduplicate and sort canonically by (src, dst) via bit-packed int64 keys
    packed = (src_all << 32) | (dst_all & 0xFFFFFFFF)
    unique_packed = np.unique(packed)
    src_out = (unique_packed >> 32).astype(np.int64)
    dst_out = (unique_packed & 0xFFFFFFFF).astype(np.int64)
    return src_out, dst_out


def build_frame_graph_from_arrays(
    *,
    x: np.ndarray,
    y: np.ndarray,
    vx: np.ndarray,
    vy: np.ndarray,
    ax: np.ndarray,
    ay: np.ndarray,
    team: np.ndarray,
    is_gk: np.ndarray,
    is_detected: np.ndarray,
    was_interpolated: np.ndarray,
    voronoi_area_m2: np.ndarray,
    entity_id: np.ndarray | None = None,
    possession_team: str,
    possession_player_id: str | None = None,
    target_y: float | None = None,
    config: GraphBuilderConfig | None = None,
    frame_idx: int | None = None,
    period: int | None = None,
    t_ms: int | None = None,
    match_id: str | None = None,
) -> Data:
    """Build a single-frame PyG ``Data`` graph directly from 1-D numpy arrays.

    This is a pure, disk-free, ``< 5 ms`` function designed for both training/eval
    batches and Phase 4 interactive counterfactual player ghosting.
    """
    if possession_team not in ("home", "away"):
        raise ValueError(f"possession_team must be 'home' or 'away', got {possession_team!r}.")
    cfg = config or GraphBuilderConfig()

    x_arr = np.asarray(x, dtype=np.float64)
    y_arr = np.asarray(y, dtype=np.float64)
    n_nodes = len(x_arr)
    if n_nodes == 0:
        raise ValueError("Cannot build a pitch graph from 0 active nodes.")

    vx_arr = np.nan_to_num(np.asarray(vx, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    vy_arr = np.nan_to_num(np.asarray(vy, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    ax_arr = np.nan_to_num(np.asarray(ax, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    ay_arr = np.nan_to_num(np.asarray(ay, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    vor_arr = np.nan_to_num(
        np.asarray(voronoi_area_m2, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0
    )

    team_codes = _encode_team_codes(np.asarray(team))
    gk_bool = np.asarray(is_gk, dtype=bool)
    det_bool = np.asarray(is_detected, dtype=bool)
    interp_bool = np.asarray(was_interpolated, dtype=bool)

    # 1. Apply 180-degree possession-relative rotation FIRST so all downstream geometry is invariant
    sign = 1.0 if possession_team == "home" else -1.0
    xr = x_arr * sign
    yr = y_arr * sign
    vxr = vx_arr * sign
    vyr = vy_arr * sign
    axr = ax_arr * sign
    ayr = ay_arr * sign

    att_code = _TEAM_HOME if possession_team == "home" else _TEAM_AWAY
    def_code = _TEAM_AWAY if possession_team == "home" else _TEAM_HOME
    is_ball = team_codes == _TEAM_BALL
    is_att = team_codes == att_code
    is_def = team_codes == def_code
    is_gk_clean = gk_bool & (~is_ball)

    player_idx = np.flatnonzero(~is_ball)
    att_idx = np.flatnonzero(is_att)
    def_idx = np.flatnonzero(is_def)
    ball_idx = np.flatnonzero(is_ball)

    pos_r = np.column_stack([xr, yr])

    # Optional in-memory Voronoi recomputation (used during counterfactual ghosting)
    if cfg.recompute_voronoi and len(player_idx) > 0:
        vor_arr = vor_arr.copy()
        vor_arr[player_idx] = voronoi_areas(
            pos_r[player_idx], pitch_length=cfg.pitch_length, pitch_width=cfg.pitch_width
        )
        vor_arr[is_ball] = 0.0
    else:
        vor_arr = np.where(is_ball, 0.0, vor_arr)

    # Identify ball carrier: exact ID match on attacking team, else nearest attacking player to ball
    has_ball = len(ball_idx) > 0
    if has_ball:
        bx_r = float(xr[ball_idx[0]])
        by_r = float(yr[ball_idx[0]])
    else:
        bx_r = 0.0
        by_r = 0.0

    is_carrier = np.zeros(n_nodes, dtype=bool)
    carrier_idx: int | None = None
    if len(att_idx) > 0:
        if (
            possession_player_id is not None
            and str(possession_player_id).strip() != ""
            and str(possession_player_id).lower() not in ("none", "nan")
            and entity_id is not None
        ):
            target_pid = str(possession_player_id)
            ent_att = np.asarray(entity_id[att_idx], dtype=str)
            matches = np.flatnonzero(ent_att == target_pid)
            if len(matches) > 0:
                carrier_idx = int(att_idx[matches[0]])
        if carrier_idx is None and has_ball:
            d_att_ball = np.hypot(xr[att_idx] - bx_r, yr[att_idx] - by_r)
            carrier_idx = int(att_idx[int(np.argmin(d_att_ball))])
        if carrier_idx is not None:
            is_carrier[carrier_idx] = True

    # 2. Compute node features strictly AFTER 180-degree rotation
    half_l = cfg.pitch_length / 2.0
    half_w = cfg.pitch_width / 2.0
    pitch_area = cfg.pitch_length * cfg.pitch_width

    speed = np.hypot(vxr, vyr)
    dx_goal = half_l - xr
    dy_goal = -yr
    dist_goal = np.hypot(dx_goal, dy_goal)
    safe_dg = np.maximum(dist_goal, cfg.eps)
    sin_goal = np.where(dist_goal > cfg.eps, dy_goal / safe_dg, 0.0)
    cos_goal = np.where(dist_goal > cfg.eps, dx_goal / safe_dg, 0.0)

    if has_ball:
        dx_ball = bx_r - xr
        dy_ball = by_r - yr
        dist_ball = np.hypot(dx_ball, dy_ball)
        safe_db = np.maximum(dist_ball, cfg.eps)
        valid_ball_vec = (~is_ball) & (dist_ball > cfg.eps)
        dist_ball_feat = np.where(is_ball, 0.0, dist_ball / cfg.pitch_length)
        sin_ball = np.where(valid_ball_vec, dy_ball / safe_db, 0.0)
        cos_ball = np.where(valid_ball_vec, dx_ball / safe_db, 0.0)
    else:
        dist_ball_feat = np.zeros(n_nodes, dtype=np.float64)
        sin_ball = np.zeros(n_nodes, dtype=np.float64)
        cos_ball = np.zeros(n_nodes, dtype=np.float64)

    valid_heading = (speed > 1e-3) & (dist_goal > cfg.eps)
    heading_dot = vxr * dx_goal + vyr * dy_goal
    heading_cos = np.where(
        valid_heading,
        heading_dot / np.maximum(speed * dist_goal, cfg.eps),
        0.0,
    )

    x_feat = np.column_stack(
        [
            xr / half_l,
            yr / half_w,
            vxr / _VMAX_NORM,
            vyr / _VMAX_NORM,
            speed / _VMAX_NORM,
            axr / _AMAX_NORM,
            ayr / _AMAX_NORM,
            is_att.astype(np.float64),
            is_def.astype(np.float64),
            is_ball.astype(np.float64),
            is_gk_clean.astype(np.float64),
            is_carrier.astype(np.float64),
            det_bool.astype(np.float64),
            interp_bool.astype(np.float64),
            dist_goal / cfg.pitch_length,
            sin_goal,
            cos_goal,
            dist_ball_feat,
            sin_ball,
            cos_ball,
            vor_arr / pitch_area,
            heading_cos,
        ]
    ).astype(np.float32)

    # 3. Sparse edges & post-rotation edge features
    src, dst = _build_sparse_edges(
        pos_r=pos_r,
        player_idx=player_idx,
        def_idx=def_idx,
        ball_idx=ball_idx,
        carrier_idx=carrier_idx,
        cfg=cfg,
    )
    n_edges = len(src)
    if n_edges == 0:
        edge_index_np = np.empty((2, 0), dtype=np.int64)
        edge_attr_np = np.empty((0, EDGE_FEATURE_DIM), dtype=np.float32)
    else:
        edge_index_np = np.vstack([src, dst])
        dx_e = xr[dst] - xr[src]
        dy_e = yr[dst] - yr[src]
        dist_e = np.hypot(dx_e, dy_e)
        safe_de = np.maximum(dist_e, cfg.eps)

        rel_vx = vxr[dst] - vxr[src]
        rel_vy = vyr[dst] - vyr[src]
        closing_speed = (rel_vx * dx_e + rel_vy * dy_e) / (safe_de * _VMAX_NORM)

        is_ball_edge = (is_ball[src] | is_ball[dst]).astype(np.float64)
        same_team = (
            (~is_ball[src]) & (~is_ball[dst]) & (team_codes[src] == team_codes[dst])
        ).astype(np.float64)
        lane_sin = np.where(dist_e > cfg.eps, dy_e / safe_de, 0.0)
        lane_cos = np.where(dist_e > cfg.eps, dx_e / safe_de, 0.0)

        # Vectorized defender corridor clearance to line segment [p_src, p_dst]
        if len(def_idx) > 0:
            p_def = pos_r[def_idx]  # (D, 2)
            a_pts = pos_r[src]  # (E, 2)
            b_pts = pos_r[dst]  # (E, 2)
            ab = b_pts - a_pts
            ab_sq = np.sum(ab * ab, axis=1, keepdims=True)  # (E, 1)
            ap = p_def[None, :, :] - a_pts[:, None, :]  # (E, D, 2)
            t_proj = np.where(
                ab_sq > cfg.eps,
                np.sum(ap * ab[:, None, :], axis=2) / np.maximum(ab_sq, cfg.eps),
                0.0,
            )
            t_proj = np.clip(t_proj, 0.0, 1.0)
            closest = a_pts[:, None, :] + t_proj[:, :, None] * ab[:, None, :]
            seg_dists = np.linalg.norm(p_def[None, :, :] - closest, axis=2)  # (E, D)
            self_def = (src[:, None] == def_idx[None, :]) | (dst[:, None] == def_idx[None, :])
            seg_dists[self_def] = np.inf
            min_seg_dist = np.min(seg_dists, axis=1)
            clearance = np.where(np.isfinite(min_seg_dist), min_seg_dist / cfg.pitch_width, 1.0)
        else:
            clearance = np.ones(n_edges, dtype=np.float64)

        edge_attr_np = np.column_stack(
            [
                dist_e / cfg.pitch_length,
                dx_e / cfg.pitch_length,
                dy_e / cfg.pitch_width,
                rel_vx / _VMAX_NORM,
                rel_vy / _VMAX_NORM,
                closing_speed,
                same_team,
                is_ball_edge,
                lane_sin,
                lane_cos,
                clearance,
            ]
        ).astype(np.float32)

    data_kwargs: dict[str, Any] = {
        "x": torch.from_numpy(x_feat),
        "edge_index": torch.from_numpy(edge_index_np),
        "edge_attr": torch.from_numpy(edge_attr_np),
        "pos": torch.from_numpy(pos_r.astype(np.float32)),
        "ball_mask": torch.from_numpy(is_ball),
        "attacking_mask": torch.from_numpy(is_att),
        "carrier_mask": torch.from_numpy(is_carrier),
        "num_nodes": int(n_nodes),
    }
    if target_y is not None:
        data_kwargs["y"] = torch.tensor([float(target_y)], dtype=torch.float32)
    if frame_idx is not None:
        data_kwargs["frame_idx"] = int(frame_idx)
    if period is not None:
        data_kwargs["period"] = int(period)
    if t_ms is not None:
        data_kwargs["t_ms"] = int(t_ms)
    if match_id is not None:
        data_kwargs["match_id"] = str(match_id)

    return Data(**data_kwargs)


def build_frame_graph(
    frame_df: pd.DataFrame,
    possession_team: str,
    possession_player_id: str | None = None,
    target_y: float | None = None,
    config: GraphBuilderConfig | None = None,
    frame_idx: int | None = None,
    period: int | None = None,
    t_ms: int | None = None,
    match_id: str | None = None,
) -> Data:
    """Build a variable-node PyG ``Data`` graph from a single-frame tracking DataFrame."""
    if frame_df.empty:
        raise ValueError("frame_df must contain at least one active entity row.")

    inferred_fidx = frame_idx
    if inferred_fidx is None and "frame_idx" in frame_df.columns:
        inferred_fidx = int(frame_df["frame_idx"].iloc[0])

    n = len(frame_df)
    entity_col = frame_df["entity_id"].to_numpy() if "entity_id" in frame_df.columns else None
    is_gk = (
        frame_df["is_gk"].to_numpy(dtype=bool)
        if "is_gk" in frame_df.columns
        else np.zeros(n, dtype=bool)
    )
    is_det = (
        frame_df["is_detected"].to_numpy(dtype=bool)
        if "is_detected" in frame_df.columns
        else np.ones(n, dtype=bool)
    )
    was_interp = (
        frame_df["was_interpolated"].to_numpy(dtype=bool)
        if "was_interpolated" in frame_df.columns
        else np.zeros(n, dtype=bool)
    )
    vor = (
        frame_df["voronoi_area_m2"].to_numpy(dtype=np.float64)
        if "voronoi_area_m2" in frame_df.columns
        else np.zeros(n, dtype=np.float64)
    )

    return build_frame_graph_from_arrays(
        x=frame_df["x"].to_numpy(dtype=np.float64),
        y=frame_df["y"].to_numpy(dtype=np.float64),
        vx=frame_df["vx"].to_numpy(dtype=np.float64),
        vy=frame_df["vy"].to_numpy(dtype=np.float64),
        ax=frame_df["ax"].to_numpy(dtype=np.float64),
        ay=frame_df["ay"].to_numpy(dtype=np.float64),
        team=frame_df["team"].to_numpy(),
        is_gk=is_gk,
        is_detected=is_det,
        was_interpolated=was_interp,
        voronoi_area_m2=vor,
        entity_id=entity_col,
        possession_team=possession_team,
        possession_player_id=possession_player_id,
        target_y=target_y,
        config=config,
        frame_idx=inferred_fidx,
        period=period,
        t_ms=t_ms,
        match_id=match_id,
    )


@dataclass(frozen=True)
class _WindowIndexEntry:
    """Lightweight lazy index entry pointing into a ``MatchFrameStore``."""

    store_idx: int
    frame_indices: tuple[int, ...]
    anchor_possession_team: str
    y_shot: float
    y_goal: float
    match_id: str
    period: int
    anchor_frame_idx: int
    anchor_t_ms: int


class MatchFrameStore:
    """Compact, pandas-free in-memory CSR-like store for one standardized match."""

    def __init__(
        self,
        *,
        match_id: str,
        x: np.ndarray,
        y: np.ndarray,
        vx: np.ndarray,
        vy: np.ndarray,
        ax: np.ndarray,
        ay: np.ndarray,
        team_code: np.ndarray,
        is_gk: np.ndarray,
        is_detected: np.ndarray,
        was_interpolated: np.ndarray,
        voronoi_area_m2: np.ndarray,
        entity_id: np.ndarray,
        frame_bounds: dict[int, tuple[int, int]],
        frame_meta: pd.DataFrame,
        targets_df: pd.DataFrame,
    ) -> None:
        self.match_id = match_id
        self.x = x
        self.y = y
        self.vx = vx
        self.vy = vy
        self.ax = ax
        self.ay = ay
        self.team_code = team_code
        self.is_gk = is_gk
        self.is_detected = is_detected
        self.was_interpolated = was_interpolated
        self.voronoi_area_m2 = voronoi_area_m2
        self.entity_id = entity_id
        self.frame_bounds = frame_bounds
        self.frame_meta = frame_meta
        self.targets_df = targets_df

    @classmethod
    def from_dataframes(
        cls,
        match_id: str,
        frames_df: pd.DataFrame,
        tracking_df: pd.DataFrame,
        events_df: pd.DataFrame,
        target_config: TargetConfig | None = None,
    ) -> MatchFrameStore:
        """Build an indexed ``MatchFrameStore`` from in-memory DataFrames."""
        trk = tracking_df.sort_values("frame_idx", kind="mergesort").reset_index(drop=True)
        fidx_col = trk["frame_idx"].to_numpy(dtype=np.int64)
        uniq_fidx, start_pos, counts = np.unique(fidx_col, return_index=True, return_counts=True)
        frame_bounds: dict[int, tuple[int, int]] = {
            int(fi): (int(st), int(st + cnt))
            for fi, st, cnt in zip(uniq_fidx, start_pos, counts, strict=True)
        }

        targets_df = build_frame_targets(
            frames_df=frames_df,
            tracking_df=trk,
            events_df=events_df,
            config=target_config,
        )
        frame_meta = frames_df.sort_values(["period", "t_ms", "frame_idx"]).reset_index(drop=True)

        return cls(
            match_id=str(match_id),
            x=trk["x"].to_numpy(dtype=np.float32),
            y=trk["y"].to_numpy(dtype=np.float32),
            vx=np.nan_to_num(trk["vx"].to_numpy(dtype=np.float32), nan=0.0),
            vy=np.nan_to_num(trk["vy"].to_numpy(dtype=np.float32), nan=0.0),
            ax=np.nan_to_num(trk["ax"].to_numpy(dtype=np.float32), nan=0.0),
            ay=np.nan_to_num(trk["ay"].to_numpy(dtype=np.float32), nan=0.0),
            team_code=_encode_team_codes(trk["team"].to_numpy()),
            is_gk=trk["is_gk"].to_numpy(dtype=bool),
            is_detected=trk["is_detected"].to_numpy(dtype=bool),
            was_interpolated=trk["was_interpolated"].to_numpy(dtype=bool),
            voronoi_area_m2=np.nan_to_num(
                trk["voronoi_area_m2"].to_numpy(dtype=np.float32), nan=0.0
            ),
            entity_id=trk["entity_id"].astype(str).to_numpy(),
            frame_bounds=frame_bounds,
            frame_meta=frame_meta,
            targets_df=targets_df,
        )

    @classmethod
    def from_match_dir(
        cls,
        match_dir: Path,
        match_id: str | None = None,
        target_config: TargetConfig | None = None,
    ) -> MatchFrameStore:
        """Load one standardized match directory into a ``MatchFrameStore``."""
        mid = match_id or match_dir.name
        frames_df = pd.read_parquet(match_dir / "frames.parquet")
        tracking_df = pd.read_parquet(match_dir / "tracking.parquet")
        events_df = pd.read_parquet(match_dir / "events.parquet")
        return cls.from_dataframes(
            match_id=mid,
            frames_df=frames_df,
            tracking_df=tracking_df,
            events_df=events_df,
            target_config=target_config,
        )

    def build_graph_for_frame(
        self,
        frame_idx: int,
        *,
        possession_team: str,
        possession_player_id: str | None = None,
        target_y: float | None = None,
        config: GraphBuilderConfig | None = None,
        period: int | None = None,
        t_ms: int | None = None,
    ) -> Data:
        """Construct a PyG ``Data`` graph for ``frame_idx`` directly from contiguous arrays."""
        lo, hi = self.frame_bounds[int(frame_idx)]
        return build_frame_graph_from_arrays(
            x=self.x[lo:hi],
            y=self.y[lo:hi],
            vx=self.vx[lo:hi],
            vy=self.vy[lo:hi],
            ax=self.ax[lo:hi],
            ay=self.ay[lo:hi],
            team=self.team_code[lo:hi],
            is_gk=self.is_gk[lo:hi],
            is_detected=self.is_detected[lo:hi],
            was_interpolated=self.was_interpolated[lo:hi],
            voronoi_area_m2=self.voronoi_area_m2[lo:hi],
            entity_id=self.entity_id[lo:hi],
            possession_team=possession_team,
            possession_player_id=possession_player_id,
            target_y=target_y,
            config=config,
            frame_idx=int(frame_idx),
            period=period,
            t_ms=t_ms,
            match_id=self.match_id,
        )


class TemporalWindowDataset(Dataset[Any]):
    """Lazy-indexed sliding temporal window dataset strictly respecting match & period boundaries.

    Never materializes overlapping 10 Hz graph windows to disk. Stores only lightweight
    frame-index tuples subsampled by ``stride`` and builds PyG ``Data`` graphs on demand.
    """

    def __init__(
        self,
        stores: Sequence[MatchFrameStore],
        *,
        window_length: int = 20,
        stride: int = 5,
        config: GraphBuilderConfig | None = None,
        max_step_gap_ms: int = 100,
        require_all_alive: bool = True,
        window_rotation_mode: Literal["anchor", "per_frame"] = "anchor",
        target_key: Literal["y_shot_10s", "y_goal_10s"] = "y_shot_10s",
        squeeze_single_frame: bool = False,
    ) -> None:
        if window_length < 1:
            raise ValueError(f"window_length must be >= 1, got {window_length}.")
        if stride < 1:
            raise ValueError(f"stride must be >= 1, got {stride}.")
        if window_rotation_mode not in ("anchor", "per_frame"):
            raise ValueError(
                f"window_rotation_mode must be 'anchor' or 'per_frame', got {window_rotation_mode!r}."
            )
        if target_key not in ("y_shot_10s", "y_goal_10s"):
            raise ValueError(
                f"target_key must be 'y_shot_10s' or 'y_goal_10s', got {target_key!r}."
            )

        self.stores = list(stores)
        self.window_length = int(window_length)
        self.stride = int(stride)
        self.config = config or GraphBuilderConfig()
        self.max_step_gap_ms = int(max_step_gap_ms)
        self.require_all_alive = bool(require_all_alive)
        self.window_rotation_mode = window_rotation_mode
        self.target_key = target_key
        self.squeeze_single_frame = bool(squeeze_single_frame)

        self.windows: list[_WindowIndexEntry] = []
        self._frame_lookup: list[dict[int, tuple[int, int, str, str | None]]] = []

        for store_idx, store in enumerate(self.stores):
            self._index_store(store_idx, store)

    def _index_store(self, store_idx: int, store: MatchFrameStore) -> None:
        meta = store.frame_meta
        t_df = store.targets_df

        meta_lookup: dict[int, tuple[int, int, str, str | None]] = {}
        if not meta.empty:
            for row in meta.itertuples(index=False):
                fidx = int(row.frame_idx)
                poss_t = str(row.possession_team) if pd.notna(row.possession_team) else ""
                poss_pid = (
                    str(row.possession_player_id) if pd.notna(row.possession_player_id) else None
                )
                meta_lookup[fidx] = (int(row.period), int(row.t_ms), poss_t, poss_pid)
        self._frame_lookup.append(meta_lookup)

        if meta.empty or t_df.empty:
            return

        target_by_fidx: dict[int, tuple[float, float, str]] = {}
        for row in t_df.itertuples(index=False):
            target_by_fidx[int(row.frame_idx)] = (
                float(row.y_shot_10s),
                float(row.y_goal_10s),
                str(row.possession_team),
            )

        t_len = self.window_length
        for period_raw, p_df in meta.groupby("period", sort=True):
            period = int(period_raw)
            p_sorted = p_df.sort_values(["t_ms", "frame_idx"]).reset_index(drop=True)
            fidx_arr = p_sorted["frame_idx"].to_numpy(dtype=np.int64)
            t_arr = p_sorted["t_ms"].to_numpy(dtype=np.int64)
            alive_arr = p_sorted["alive"].fillna(False).to_numpy(dtype=bool)
            poss_arr = p_sorted["possession_team"].astype(object).to_numpy()
            has_nodes_arr = np.array([int(f) in store.frame_bounds for f in fidx_arr], dtype=bool)

            n_p = len(fidx_arr)
            if n_p < t_len:
                continue

            # Precompute contiguous step validity within this single period
            if t_len > 1:
                dt = np.diff(t_arr)
                step_ok = (dt > 0) & (dt <= self.max_step_gap_ms)
            else:
                step_ok = np.empty(0, dtype=bool)

            valid_step_frame = has_nodes_arr.copy()
            if self.require_all_alive:
                valid_step_frame &= alive_arr
            if self.window_rotation_mode == "per_frame":
                valid_step_frame &= np.isin(poss_arr, ["home", "away"])

            valid_anchors: list[_WindowIndexEntry] = []
            # Walk through period in linear time tracking contiguous valid run lengths
            run_steps = 0
            for i in range(n_p):
                if not valid_step_frame[i]:
                    run_steps = 0
                    continue
                if i == 0 or not step_ok[i - 1]:
                    run_steps = 1
                else:
                    run_steps += 1

                if run_steps < t_len:
                    continue

                anchor_fidx = int(fidx_arr[i])
                tgt = target_by_fidx.get(anchor_fidx)
                if tgt is None:
                    continue
                y_shot, y_goal, anchor_poss = tgt
                lo_i = i - t_len + 1
                win_fidx = tuple(int(f) for f in fidx_arr[lo_i : i + 1])
                valid_anchors.append(
                    _WindowIndexEntry(
                        store_idx=store_idx,
                        frame_indices=win_fidx,
                        anchor_possession_team=anchor_poss,
                        y_shot=y_shot,
                        y_goal=y_goal,
                        match_id=store.match_id,
                        period=period,
                        anchor_frame_idx=anchor_fidx,
                        anchor_t_ms=int(t_arr[i]),
                    )
                )

            if valid_anchors:
                self.windows.extend(valid_anchors[:: self.stride])

    def __len__(self) -> int:
        return len(self.windows)

    def __getitem__(self, idx: int) -> Any:
        entry = self.windows[idx]
        store = self.stores[entry.store_idx]
        lookup = self._frame_lookup[entry.store_idx]
        target_val = entry.y_shot if self.target_key == "y_shot_10s" else entry.y_goal

        if self.window_length == 1 and self.squeeze_single_frame:
            fidx = entry.frame_indices[0]
            per, t_ms, _, poss_pid = lookup[fidx]
            return store.build_graph_for_frame(
                fidx,
                possession_team=entry.anchor_possession_team,
                possession_player_id=poss_pid,
                target_y=target_val,
                config=self.config,
                period=per,
                t_ms=t_ms,
            )

        graphs: list[Data] = []
        for step_idx, fidx in enumerate(entry.frame_indices):
            per, t_ms, frame_poss, poss_pid = lookup[fidx]
            rot_team = (
                entry.anchor_possession_team
                if self.window_rotation_mode == "anchor"
                else frame_poss
            )
            step_target = target_val if step_idx == len(entry.frame_indices) - 1 else None
            graphs.append(
                store.build_graph_for_frame(
                    fidx,
                    possession_team=rot_team,
                    possession_player_id=poss_pid,
                    target_y=step_target,
                    config=self.config,
                    period=per,
                    t_ms=t_ms,
                )
            )

        return {
            "graphs": graphs,
            "y_shot": entry.y_shot,
            "y_goal": entry.y_goal,
            "match_id": entry.match_id,
            "period": entry.period,
            "anchor_frame_idx": entry.anchor_frame_idx,
            "anchor_t_ms": entry.anchor_t_ms,
        }


def collate_temporal_windows(batch: list[dict[str, Any]]) -> dict[str, Any]:
    """Collate a list of ``TemporalWindowDataset`` samples into ``T`` PyG ``Batch`` steps."""
    if not batch:
        raise ValueError("Cannot collate an empty batch of temporal windows.")
    t_len = len(batch[0]["graphs"])
    batches: list[Batch] = [
        Batch.from_data_list([sample["graphs"][t] for sample in batch]) for t in range(t_len)
    ]
    return {
        "batches": batches,
        "y_shot": torch.tensor([float(s["y_shot"]) for s in batch], dtype=torch.float32),
        "y_goal": torch.tensor([float(s["y_goal"]) for s in batch], dtype=torch.float32),
        "match_id": [str(s["match_id"]) for s in batch],
        "period": torch.tensor([int(s["period"]) for s in batch], dtype=torch.long),
        "anchor_frame_idx": torch.tensor(
            [int(s["anchor_frame_idx"]) for s in batch], dtype=torch.long
        ),
        "anchor_t_ms": torch.tensor([int(s["anchor_t_ms"]) for s in batch], dtype=torch.long),
    }
