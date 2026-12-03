"""Active-play (``alive``) classification and Metrica possession-team derivation (`FR-01`)."""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np
import pandas as pd

METRICA_POSSESSION_TYPES = frozenset({"SET PIECE", "PASS", "RECOVERY", "SHOT", "CARRY"})


def derive_metrica_dead_intervals(events_df: pd.DataFrame) -> dict[int, list[tuple[int, int]]]:
    """Derive dead-ball ``(start_ms, end_ms)`` intervals per period from Metrica events.

    A dead interval runs from each ``BALL OUT`` event's end timestamp to the next
    ``SET PIECE`` event's start timestamp within the same period.
    """
    intervals: dict[int, list[tuple[int, int]]] = {}
    if events_df.empty:
        return intervals

    for period, grp in events_df.groupby("period"):
        p_int = int(period)
        grp_sorted = grp.sort_values("t_ms")
        ball_outs = grp_sorted[grp_sorted["raw_type"].str.upper().isin({"BALL OUT", "BALL_OUT"})]
        set_pieces = grp_sorted[grp_sorted["type"] == "set_piece"]
        sp_starts = set_pieces["t_ms"].to_numpy(dtype=np.int64)

        period_intervals: list[tuple[int, int]] = []
        for _, row in ball_outs.iterrows():
            end_ms = int(row.get("t_end_ms", row["t_ms"]))
            idx = int(np.searchsorted(sp_starts, end_ms, side="left"))
            if idx < len(sp_starts):
                next_sp = int(sp_starts[idx])
                if next_sp > end_ms:
                    period_intervals.append((end_ms, next_sp))
        intervals[p_int] = period_intervals
    return intervals


def _in_dead_intervals(
    periods: np.ndarray,
    t_ms: np.ndarray,
    dead_intervals: Mapping[int, list[tuple[int, int]]] | None,
) -> np.ndarray:
    """Return boolean mask of frames falling strictly inside any dead-ball interval."""
    mask = np.zeros(len(t_ms), dtype=bool)
    if not dead_intervals:
        return mask

    for period, ivals in dead_intervals.items():
        if not ivals:
            continue
        p_mask = periods == period
        if not p_mask.any():
            continue
        p_t = t_ms[p_mask]
        p_dead = np.zeros(len(p_t), dtype=bool)
        for start_ms, end_ms in ivals:
            p_dead |= (p_t >= start_ms) & (p_t < end_ms)
        mask[p_mask] = p_dead
    return mask


def compute_alive_mask(
    periods: np.ndarray,
    n_players_valid: np.ndarray,
    ball_x: np.ndarray,
    ball_y: np.ndarray,
    pitch_length: float = 105.0,
    pitch_width: float = 68.0,
    ball_margin_m: float = 0.5,
    dead_intervals: Mapping[int, list[tuple[int, int]]] | None = None,
    t_ms: np.ndarray | None = None,
    provider_ball_state: np.ndarray | None = None,
) -> np.ndarray:
    """Compute canonical ``alive`` frame mask.

    A frame is ``alive`` iff ALL of the following hold:
        1. ``period in {1, 2}``
        2. ``n_players_valid >= 18``
        3. Ball ``(x, y)`` is finite after short-gap interpolation
        4. Ball lies within pitch boundaries + ``ball_margin_m`` (default ``0.5 m``)
        5. Outside event-derived dead intervals (when ``dead_intervals`` is provided)
        6. ``provider_ball_state == 'alive'`` (when ``provider_ball_state`` is provided, e.g. SkillCorner)
    """
    p_arr = np.asarray(periods)
    n_arr = np.asarray(n_players_valid, dtype=np.int64)
    bx = np.asarray(ball_x, dtype=np.float64)
    by = np.asarray(ball_y, dtype=np.float64)

    half_l = pitch_length / 2.0 + ball_margin_m
    half_w = pitch_width / 2.0 + ball_margin_m

    alive = (
        np.isin(p_arr, [1, 2])
        & (n_arr >= 18)
        & np.isfinite(bx)
        & np.isfinite(by)
        & (np.abs(bx) <= half_l)
        & (np.abs(by) <= half_w)
    )

    if dead_intervals is not None and t_ms is not None:
        alive &= ~_in_dead_intervals(p_arr, np.asarray(t_ms, dtype=np.int64), dead_intervals)

    if provider_ball_state is not None:
        state_arr = np.asarray(provider_ball_state, dtype=object)
        alive &= state_arr == "alive"

    return alive


def derive_metrica_possession(
    frames_df: pd.DataFrame,
    events_df: pd.DataFrame,
    dead_intervals: Mapping[int, list[tuple[int, int]]] | None = None,
) -> pd.Series:
    """Derive Metrica frame-level ``possession_team`` (``'home'``, ``'away'``, or ``None``).

    Forward-fills the team of the latest qualifying event (``SET PIECE``, ``PASS``,
    ``RECOVERY``, ``SHOT``, ``CARRY``) within each period, and resets to ``None`` inside
    dead intervals and before the first qualifying event in each period.
    """
    result = pd.Series([None] * len(frames_df), index=frames_df.index, dtype=object)
    if frames_df.empty or events_df.empty:
        return result

    qual = events_df[
        events_df["raw_type"].str.upper().isin(METRICA_POSSESSION_TYPES)
        | events_df["type"].isin({"set_piece", "pass", "recovery", "shot"})
    ]

    for period, f_grp in frames_df.groupby("period"):
        p_int = int(period)
        ev_p = qual[qual["period"] == p_int].sort_values("t_ms")
        if ev_p.empty:
            continue
        ev_t = ev_p["t_ms"].to_numpy(dtype=np.int64)
        ev_teams = ev_p["team"].to_numpy(dtype=object)

        f_t = f_grp["t_ms"].to_numpy(dtype=np.int64)
        idx = np.searchsorted(ev_t, f_t, side="right") - 1
        assigned = np.where(idx >= 0, ev_teams[np.clip(idx, 0, len(ev_teams) - 1)], None)
        result.loc[f_grp.index] = assigned

    if dead_intervals:
        dead_mask = _in_dead_intervals(
            frames_df["period"].to_numpy(),
            frames_df["t_ms"].to_numpy(dtype=np.int64),
            dead_intervals,
        )
        result.loc[dead_mask] = None

    return result
