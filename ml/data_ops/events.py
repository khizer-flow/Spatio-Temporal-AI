"""Event normalization into canonical ``STATIC_HOME_AWAY`` coordinates and alignment auditing."""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np
import pandas as pd

from ml.data_ops.schemas import EVENTS_COLUMNS
from ml.data_ops.transforms import (
    metrica_to_canonical,
    skillcorner_to_canonical,
    to_static_home_away,
)


def _map_metrica_type(raw_type: str) -> str:
    key = raw_type.strip().upper()
    if key == "PASS":
        return "pass"
    if key == "SHOT":
        return "shot"
    if key == "RECOVERY":
        return "recovery"
    if key in {"BALL OUT", "BALL_OUT"}:
        return "ball_out"
    if key == "SET PIECE":
        return "set_piece"
    if key == "CARRY":
        return "possession"
    return "other"


def _map_skillcorner_type(event_type: str, end_type: str | None) -> str:
    et = str(event_type).strip().lower()
    end = str(end_type).strip().lower() if pd.notna(end_type) else ""
    if et == "player_possession":
        if end == "shot":
            return "shot"
        if end == "pass":
            return "pass"
        return "possession"
    if et == "on_ball_engagement":
        return "recovery"
    return "other"


def _attach_frame_idx(events_df: pd.DataFrame, frames_df: pd.DataFrame) -> pd.Series:
    """Map each event ``(period, t_ms)`` to the nearest standardized ``frame_idx``."""
    out = pd.Series(np.full(len(events_df), -1, dtype=np.int64), index=events_df.index)
    if events_df.empty or frames_df.empty:
        return out

    for period, ev_grp in events_df.groupby("period"):
        f_p = frames_df[frames_df["period"] == int(period)].sort_values("t_ms")
        if f_p.empty:
            continue
        f_t = f_p["t_ms"].to_numpy(dtype=np.int64)
        f_idx = f_p["frame_idx"].to_numpy(dtype=np.int64)

        ev_t = ev_grp["t_ms"].to_numpy(dtype=np.int64)
        pos = np.searchsorted(f_t, ev_t, side="left")
        pos_l = np.clip(pos - 1, 0, len(f_t) - 1)
        pos_r = np.clip(pos, 0, len(f_t) - 1)
        choose_r = np.abs(f_t[pos_r] - ev_t) < np.abs(f_t[pos_l] - ev_t)
        nearest = np.where(choose_r, f_idx[pos_r], f_idx[pos_l])
        out.loc[ev_grp.index] = nearest
    return out


def _resolve_metrica_csv_tms(
    raw_df: pd.DataFrame,
    frames_df: pd.DataFrame,
    frame_col: str,
    time_col: str,
    fallback_frame_col: str | None = None,
    fallback_time_col: str | None = None,
) -> np.ndarray:
    """Resolve Metrica CSV event timestamps onto ``frames_df``'s period-relative ``t_ms`` grid.

    Real Metrica CSV files store cumulative match time in ``Start Time [s]`` / ``End Time [s]``
    for Period 2 while ``kloppy`` resets tracking timestamps at the start of Period 2. Mapping
    ``Start Frame`` / ``End Frame`` directly against each period's ``(source_frame, t_ms)``
    relationship yields exact period-relative milliseconds for both cumulative and period-relative
    Metrica CSV inputs.
    """
    sec = pd.to_numeric(raw_df[time_col], errors="coerce")
    if fallback_time_col is not None and fallback_time_col in raw_df.columns:
        sec = sec.fillna(pd.to_numeric(raw_df[fallback_time_col], errors="coerce"))
    out = np.rint(sec.fillna(0.0).to_numpy(dtype=np.float64) * 1000.0).astype(np.int64)

    if (
        frame_col not in raw_df.columns
        or frames_df.empty
        or "source_frame" not in frames_df.columns
        or "Period" not in raw_df.columns
    ):
        return out

    ev_frames = pd.to_numeric(raw_df[frame_col], errors="coerce")
    if fallback_frame_col is not None and fallback_frame_col in raw_df.columns:
        ev_frames = ev_frames.fillna(pd.to_numeric(raw_df[fallback_frame_col], errors="coerce"))
    ev_frames_arr = ev_frames.to_numpy(dtype=np.float64)
    periods_arr = pd.to_numeric(raw_df["Period"], errors="coerce").fillna(-1).to_numpy(dtype=int)

    for period in np.unique(periods_arr):
        if period < 0:
            continue
        f_p = (
            frames_df[(frames_df["period"] == int(period)) & (frames_df["source_frame"] >= 0)]
            .sort_values("source_frame")
            .drop_duplicates(subset=["source_frame"])
        )
        if len(f_p) < 2:
            continue
        sf = f_p["source_frame"].to_numpy(dtype=np.float64)
        ft = f_p["t_ms"].to_numpy(dtype=np.float64)
        dt_ms = (ft[-1] - ft[0]) / max(sf[-1] - sf[0], 1.0)

        mask = (periods_arr == period) & np.isfinite(ev_frames_arr)
        if not mask.any():
            continue
        ev_f = ev_frames_arr[mask]
        interp = np.interp(ev_f, sf, ft)
        below = ev_f < sf[0]
        above = ev_f > sf[-1]
        resolved = np.where(
            below,
            ft[0] + (ev_f - sf[0]) * dt_ms,
            np.where(above, ft[-1] + (ev_f - sf[-1]) * dt_ms, interp),
        )
        out[mask] = np.maximum(0, np.rint(resolved).astype(np.int64))
    return out


def normalize_metrica_csv_events(
    raw_df: pd.DataFrame,
    match_id: str,
    frames_df: pd.DataFrame,
    home_attacks_pos_x_by_period: Mapping[int, bool],
    pitch_length: float = 105.0,
    pitch_width: float = 68.0,
) -> pd.DataFrame:
    """Normalize Metrica Sample_Game_1/2 CSV events into ``STATIC_HOME_AWAY`` canonical schema."""
    if raw_df.empty:
        return pd.DataFrame(columns=list(EVENTS_COLUMNS))

    df = raw_df.copy()
    xs, ys = metrica_to_canonical(
        pd.to_numeric(df["Start X"], errors="coerce").to_numpy(),
        pd.to_numeric(df["Start Y"], errors="coerce").to_numpy(),
        pitch_length=pitch_length,
        pitch_width=pitch_width,
    )
    xe, ye = metrica_to_canonical(
        pd.to_numeric(df["End X"], errors="coerce").to_numpy(),
        pd.to_numeric(df["End Y"], errors="coerce").to_numpy(),
        pitch_length=pitch_length,
        pitch_width=pitch_width,
    )

    raw_type = df["Type"].fillna("").astype(str)
    raw_sub = df["Subtype"].fillna("").astype(str)
    team = df["Team"].fillna("").astype(str).str.strip().str.lower()
    team = team.where(team.isin(["home", "away"]), None)

    is_goal = (raw_type.str.upper() == "SHOT") & raw_sub.str.upper().str.contains("GOAL", na=False)
    t_ms = _resolve_metrica_csv_tms(
        df,
        frames_df,
        frame_col="Start Frame",
        time_col="Start Time [s]",
    )
    t_end_ms = _resolve_metrica_csv_tms(
        df,
        frames_df,
        frame_col="End Frame",
        time_col="End Time [s]",
        fallback_frame_col="Start Frame",
        fallback_time_col="Start Time [s]",
    )

    norm = pd.DataFrame(
        {
            "match_id": match_id,
            "provider": "metrica",
            "event_id": [f"{match_id}_ev_{i}" for i in range(len(df))],
            "period": df["Period"].astype(int),
            "t_ms": t_ms,
            "t_end_ms": t_end_ms,
            "frame_idx": -1,
            "team": team,
            "player_id": df["From"].where(df["From"].notna(), None),
            "type": [_map_metrica_type(rt) for rt in raw_type],
            "is_goal": is_goal.to_numpy(dtype=bool),
            "raw_type": raw_type,
            "raw_subtype": raw_sub,
            "x_start": xs,
            "y_start": ys,
            "x_end": xe,
            "y_end": ye,
            "lead_to_shot": False,
            "lead_to_goal": is_goal.to_numpy(dtype=bool),
            "provider_xthreat": np.nan,
        }
    )

    norm = to_static_home_away(norm, home_attacks_pos_x_by_period)
    norm["frame_idx"] = _attach_frame_idx(norm, frames_df)
    return norm


def normalize_metrica_json_events(
    raw_df: pd.DataFrame,
    match_id: str,
    home_team_id: str,
    frames_df: pd.DataFrame,
    home_attacks_pos_x_by_period: Mapping[int, bool],
    pitch_length: float = 105.0,
    pitch_width: float = 68.0,
) -> pd.DataFrame:
    """Normalize kloppy Metrica Sample_Game_3 JSON events into ``STATIC_HOME_AWAY`` schema."""
    if raw_df.empty:
        return pd.DataFrame(columns=list(EVENTS_COLUMNS))

    df = raw_df.copy()
    xs, ys = metrica_to_canonical(
        pd.to_numeric(df["coordinates_x"], errors="coerce").to_numpy(),
        pd.to_numeric(df["coordinates_y"], errors="coerce").to_numpy(),
        pitch_length=pitch_length,
        pitch_width=pitch_width,
    )
    xe, ye = metrica_to_canonical(
        pd.to_numeric(df["end_coordinates_x"], errors="coerce").to_numpy(),
        pd.to_numeric(df["end_coordinates_y"], errors="coerce").to_numpy(),
        pitch_length=pitch_length,
        pitch_width=pitch_width,
    )

    raw_type = df["event_type"].fillna("").astype(str)
    set_piece = (
        df["set_piece_type"].fillna("").astype(str) if "set_piece_type" in df.columns else ""
    )
    result_col = df["result"].fillna("").astype(str) if "result" in df.columns else ""
    raw_sub = np.where(set_piece != "", set_piece, result_col)

    team_ids = df["team_id"].astype(str)
    team = np.where(team_ids == str(home_team_id), "home", "away")

    ev_types = [
        "set_piece" if sp != "" else _map_metrica_type(rt)
        for rt, sp in zip(raw_type, set_piece, strict=True)
    ]
    is_goal = (raw_type.str.upper() == "SHOT") & (result_col.str.upper() == "GOAL")

    t_ms = np.rint(df["timestamp"].dt.total_seconds().fillna(0.0) * 1000.0).astype(np.int64)
    if "end_timestamp" in df.columns:
        end_sec = df["end_timestamp"].dt.total_seconds().fillna(df["timestamp"].dt.total_seconds())
    else:
        end_sec = df["timestamp"].dt.total_seconds()
    t_end_ms = np.rint(end_sec.fillna(0.0) * 1000.0).astype(np.int64)

    norm = pd.DataFrame(
        {
            "match_id": match_id,
            "provider": "metrica",
            "event_id": df["event_id"].astype(str),
            "period": df["period_id"].astype(int),
            "t_ms": t_ms,
            "t_end_ms": t_end_ms,
            "frame_idx": -1,
            "team": team,
            "player_id": df["player_id"].where(df["player_id"].notna(), None),
            "type": ev_types,
            "is_goal": is_goal.to_numpy(dtype=bool),
            "raw_type": raw_type,
            "raw_subtype": pd.Series(raw_sub, dtype=str),
            "x_start": xs,
            "y_start": ys,
            "x_end": xe,
            "y_end": ye,
            "lead_to_shot": False,
            "lead_to_goal": is_goal.to_numpy(dtype=bool),
            "provider_xthreat": np.nan,
        }
    )

    norm = to_static_home_away(norm, home_attacks_pos_x_by_period)
    norm["frame_idx"] = _attach_frame_idx(norm, frames_df)
    return norm


def event_alignment_error(
    events_df: pd.DataFrame,
    tracking_df: pd.DataFrame,
    provider: str,
) -> float:
    """Compute median Euclidean distance (m) between event start and tracked entity at event frame.

    - Metrica: compares event ``(x_start, y_start)`` to tracked ``ball`` at ``frame_idx``.
    - SkillCorner: compares ``player_possession`` event ``(x_start, y_start)`` to the tracked
      ``player_id`` at ``frame_idx`` (falling back to tracked ``ball`` if player rows absent).
    """
    if events_df.empty or tracking_df.empty:
        return float("nan")

    ev = events_df[
        (events_df["frame_idx"] >= 0) & events_df["x_start"].notna() & events_df["y_start"].notna()
    ]
    if ev.empty:
        return float("nan")

    if provider == "skillcorner":
        poss_ev = ev[ev["raw_type"] == "player_possession"]
        if not poss_ev.empty:
            ev = poss_ev
        players_trk = tracking_df[tracking_df["team"] != "ball"][
            ["frame_idx", "entity_id", "x", "y"]
        ].copy()
        players_trk["entity_id"] = players_trk["entity_id"].astype(str)
        ev_copy = ev[["frame_idx", "player_id", "x_start", "y_start"]].copy()
        ev_copy["player_id"] = ev_copy["player_id"].astype(str)
        merged = ev_copy.merge(
            players_trk,
            left_on=["frame_idx", "player_id"],
            right_on=["frame_idx", "entity_id"],
            how="inner",
        )
        if not merged.empty:
            dists = np.hypot(merged["x_start"] - merged["x"], merged["y_start"] - merged["y"])
            finite = dists[np.isfinite(dists)]
            if len(finite) > 0:
                return float(np.median(finite))

    ball_trk = tracking_df[tracking_df["team"] == "ball"][["frame_idx", "x", "y"]]
    merged = ev[["frame_idx", "x_start", "y_start"]].merge(ball_trk, on="frame_idx", how="inner")
    if merged.empty:
        return float("nan")
    dists = np.hypot(merged["x_start"] - merged["x"], merged["y_start"] - merged["y"])
    finite = dists[np.isfinite(dists)]
    return float(np.median(finite)) if len(finite) > 0 else float("nan")


def normalize_skillcorner_events(
    raw_df: pd.DataFrame,
    match_id: str,
    home_team_id: str,
    frames_df: pd.DataFrame,
    tracking_df: pd.DataFrame,
    home_attacks_pos_x_by_period: Mapping[int, bool],
    native_pitch_length: float = 105.0,
    native_pitch_width: float = 68.0,
    pitch_length: float = 105.0,
    pitch_width: float = 68.0,
) -> tuple[pd.DataFrame, str, float]:
    """Normalize SkillCorner dynamic events and empirically select the aligned coordinate mode.

    Evaluates both ``"absolute"`` (match-orientation rotated by period) and
    ``"attack_normalized"`` (team-in-possession oriented toward +x) interpretations against
    the standardized tracking coordinates, selecting whichever achieves the lower median
    alignment error.

    Returns:
        Tuple ``(events_df, chosen_mode, alignment_median_m)``.
    """
    if raw_df.empty:
        return pd.DataFrame(columns=list(EVENTS_COLUMNS)), "empty", float("nan")

    df = raw_df.copy()
    xs, ys = skillcorner_to_canonical(
        pd.to_numeric(df["x_start"], errors="coerce").to_numpy(),
        pd.to_numeric(df["y_start"], errors="coerce").to_numpy(),
        native_length=native_pitch_length,
        native_width=native_pitch_width,
        pitch_length=pitch_length,
        pitch_width=pitch_width,
    )
    xe, ye = skillcorner_to_canonical(
        pd.to_numeric(df["x_end"], errors="coerce").to_numpy(),
        pd.to_numeric(df["y_end"], errors="coerce").to_numpy(),
        native_length=native_pitch_length,
        native_width=native_pitch_width,
        pitch_length=pitch_length,
        pitch_width=pitch_width,
    )

    # Map source frame_start -> standardized (frame_idx, t_ms)
    src_map = frames_df[frames_df["source_frame"] >= 0][
        ["source_frame", "frame_idx", "t_ms"]
    ].dropna(subset=["source_frame"])
    src_to_idx = dict(
        zip(
            src_map["source_frame"].astype(int).to_numpy(),
            src_map["frame_idx"].astype(int).to_numpy(),
            strict=True,
        )
    )
    src_to_tms = dict(
        zip(
            src_map["source_frame"].astype(int).to_numpy(),
            src_map["t_ms"].astype(np.int64).to_numpy(),
            strict=True,
        )
    )

    f_starts = pd.to_numeric(df["frame_start"], errors="coerce").fillna(-1).astype(int).to_numpy()
    frame_idx = np.array([src_to_idx.get(int(f), -1) for f in f_starts], dtype=np.int64)
    t_ms = np.array([src_to_tms.get(int(f), -1) for f in f_starts], dtype=np.int64)

    team_ids = df["team_id"].astype(str)
    team = np.where(team_ids == str(home_team_id), "home", "away")

    raw_type = df["event_type"].astype("object").fillna("").astype(str)
    raw_sub = df["event_subtype"].astype("object").fillna("").astype(str)
    end_type = df["end_type"] if "end_type" in df.columns else pd.Series([None] * len(df))

    lead_shot = (
        df["lead_to_shot"].fillna(False).astype(bool).to_numpy()
        if "lead_to_shot" in df.columns
        else np.zeros(len(df), dtype=bool)
    )
    lead_goal = (
        df["lead_to_goal"].fillna(False).astype(bool).to_numpy()
        if "lead_to_goal" in df.columns
        else np.zeros(len(df), dtype=bool)
    )
    is_goal = (end_type.fillna("").astype(str).str.lower() == "shot").to_numpy() & lead_goal
    xthreat = (
        pd.to_numeric(df["xthreat"], errors="coerce").to_numpy(dtype=np.float64)
        if "xthreat" in df.columns
        else np.full(len(df), np.nan)
    )
    player_ids = df["player_id"].apply(lambda v: str(int(v)) if pd.notna(v) else None)

    base = pd.DataFrame(
        {
            "match_id": match_id,
            "provider": "skillcorner",
            "event_id": df["event_id"].astype(str),
            "period": df["period"].astype(int),
            "t_ms": t_ms,
            "frame_idx": frame_idx,
            "team": team,
            "player_id": player_ids,
            "type": [
                _map_skillcorner_type(rt, et) for rt, et in zip(raw_type, end_type, strict=True)
            ],
            "is_goal": is_goal,
            "raw_type": raw_type,
            "raw_subtype": raw_sub,
            "x_start": xs,
            "y_start": ys,
            "x_end": xe,
            "y_end": ye,
            "lead_to_shot": lead_shot,
            "lead_to_goal": lead_goal,
            "provider_xthreat": xthreat,
        }
    )

    # Candidate 1: raw coordinates are in match orientation -> rotate by period
    cand_abs = to_static_home_away(base, home_attacks_pos_x_by_period)
    err_abs = event_alignment_error(cand_abs, tracking_df, provider="skillcorner")

    # Candidate 2: raw coordinates are attack-normalized (+x for event's team) -> flip away events 180 deg
    cand_att = base.copy()
    away_mask = cand_att["team"] == "away"
    for col in ("x_start", "y_start", "x_end", "y_end"):
        cand_att.loc[away_mask, col] = -cand_att.loc[away_mask, col]
    err_att = event_alignment_error(cand_att, tracking_df, provider="skillcorner")

    # Candidate 3: raw coordinates already in STATIC_HOME_AWAY
    err_raw = event_alignment_error(base, tracking_df, provider="skillcorner")

    candidates = [
        ("absolute", err_abs, cand_abs),
        ("attack_normalized", err_att, cand_att),
        ("already_static", err_raw, base),
    ]
    valid_cands = [c for c in candidates if np.isfinite(c[1])]
    if not valid_cands:
        return cand_abs[list(EVENTS_COLUMNS)], "absolute", float("nan")

    best_mode, best_err, best_df = min(valid_cands, key=lambda c: c[1])
    return best_df[list(EVENTS_COLUMNS)], best_mode, best_err
