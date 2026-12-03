"""Thin kloppy ingestion wrappers for Metrica (CSV/EPTS) and SkillCorner tracking & events.

All loaders return native-coordinate long-format tracking DataFrames plus raw match
metadata so coordinate transforms, kinematics, and resampling remain pure and testable.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
from kloppy import metrica, skillcorner

from ml.data_ops.schemas import PlayerInfo, ProviderName


@dataclass
class RawMatchData:
    """Native-coordinate tracking and frame metadata loaded for a single match."""

    provider: ProviderName
    match_id: str
    native_hz: float
    native_pitch_length: float
    native_pitch_width: float
    home_team_id: str
    away_team_id: str
    players: list[PlayerInfo]
    frames_df: pd.DataFrame
    tracking_df: pd.DataFrame
    metadata_home_attacks_pos_x: dict[int, bool] = field(default_factory=dict)


def _kloppy_wide_to_long(
    wide_df: pd.DataFrame,
    player_team_map: dict[str, str],
    gk_ids: set[str],
    player_detected_by_frame: dict[int, set[str]] | None = None,
    ball_detected_by_frame: dict[int, bool] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Vectorized conversion of kloppy ``to_df()`` wide tracking table to long format."""
    df = wide_df[wide_df["period_id"].notna()].copy()
    df["period"] = df["period_id"].astype(int)
    df["source_frame"] = df["frame_id"].astype(int)
    df["t_ms"] = np.rint(df["timestamp"].dt.total_seconds() * 1000.0).astype(np.int64)
    df = df.sort_values(["period", "t_ms", "source_frame"]).drop_duplicates(
        subset=["period", "t_ms"], keep="first"
    )
    df = df.reset_index(drop=True)

    n_frames = len(df)
    periods = df["period"].to_numpy(dtype=np.int64)
    t_ms = df["t_ms"].to_numpy(dtype=np.int64)
    src_frames = df["source_frame"].to_numpy(dtype=np.int64)

    ball_x = pd.to_numeric(df["ball_x"], errors="coerce").to_numpy(dtype=np.float64)
    ball_y = pd.to_numeric(df["ball_y"], errors="coerce").to_numpy(dtype=np.float64)

    if ball_detected_by_frame is not None:
        ball_det = np.array(
            [ball_detected_by_frame.get(int(f), False) for f in src_frames], dtype=bool
        )
    else:
        ball_det = np.isfinite(ball_x) & np.isfinite(ball_y)

    frames_df = pd.DataFrame(
        {
            "source_frame": src_frames,
            "period": periods,
            "t_ms": t_ms,
            "provider_ball_state": df["ball_state"].astype(object).to_numpy()
            if "ball_state" in df.columns
            else np.array([None] * n_frames, dtype=object),
            "ball_is_detected": ball_det,
        }
    )

    chunks: list[pd.DataFrame] = []
    # Ball chunk
    chunks.append(
        pd.DataFrame(
            {
                "source_frame": src_frames,
                "period": periods,
                "t_ms": t_ms,
                "entity_id": "ball",
                "team": "ball",
                "is_gk": False,
                "x": ball_x,
                "y": ball_y,
                "is_detected": ball_det,
            }
        )
    )

    # Player chunks
    cols = set(df.columns)
    for pid, team_side in player_team_map.items():
        x_col = f"{pid}_x"
        y_col = f"{pid}_y"
        if x_col not in cols or y_col not in cols:
            continue
        px = pd.to_numeric(df[x_col], errors="coerce").to_numpy(dtype=np.float64)
        py = pd.to_numeric(df[y_col], errors="coerce").to_numpy(dtype=np.float64)
        finite = np.isfinite(px) & np.isfinite(py)
        if not finite.any():
            continue
        if player_detected_by_frame is not None:
            p_det = np.array(
                [pid in player_detected_by_frame.get(int(f), set()) for f in src_frames],
                dtype=bool,
            )
        else:
            p_det = finite
        chunks.append(
            pd.DataFrame(
                {
                    "source_frame": src_frames,
                    "period": periods,
                    "t_ms": t_ms,
                    "entity_id": pid,
                    "team": team_side,
                    "is_gk": pid in gk_ids,
                    "x": px,
                    "y": py,
                    "is_detected": p_det,
                }
            )
        )

    tracking_df = pd.concat(chunks, ignore_index=True)
    return frames_df, tracking_df


def _infer_metrica_gks(tracking_df: pd.DataFrame) -> set[str]:
    """Infer one goalkeeper per team from most extreme median x in period 1 (native [0, 1])."""
    p1 = tracking_df[(tracking_df["period"] == 1) & (tracking_df["team"].isin(["home", "away"]))]
    if p1.empty:
        p1 = tracking_df[tracking_df["team"].isin(["home", "away"])]
    gks: set[str] = set()
    for team_side in ("home", "away"):
        sub = p1[p1["team"] == team_side]
        if sub.empty:
            continue
        counts = sub.groupby("entity_id")["x"].apply(lambda s: int(s.notna().sum()))
        max_count = int(counts.max()) if not counts.empty else 0
        eligible = counts[counts >= max(1, int(0.2 * max_count))].index
        meds = sub[sub["entity_id"].isin(eligible)].groupby("entity_id")["x"].median().dropna()
        if not meds.empty:
            gk_id = str((meds - 0.5).abs().idxmax())
            gks.add(gk_id)
    return gks


def _extract_kloppy_teams(dataset: object) -> tuple[str, str, dict[str, str], list[PlayerInfo]]:
    """Extract home/away team IDs and player-to-side mappings from kloppy dataset metadata."""
    home_id = "home"
    away_id = "away"
    player_team_map: dict[str, str] = {}
    players: list[PlayerInfo] = []

    for team in dataset.metadata.teams:  # type: ignore[attr-defined]
        side = str(team.ground).lower()
        side = "home" if side == "home" else "away"
        if side == "home":
            home_id = str(team.team_id)
        else:
            away_id = str(team.team_id)
        for p in team.players:
            pid = str(p.player_id)
            player_team_map[pid] = side
            jersey = int(p.jersey_no) if p.jersey_no is not None else None
            players.append(PlayerInfo(id=pid, team=side, jersey=jersey, is_gk=False))
    return home_id, away_id, player_team_map, players


def load_metrica_csv(game_dir: Path, limit: int | None = None) -> RawMatchData:
    """Load a Metrica CSV match (Sample_Game_1 or Sample_Game_2) via kloppy."""
    game_id = game_dir.name
    home_csv = game_dir / f"{game_id}_RawTrackingData_Home_Team.csv"
    away_csv = game_dir / f"{game_id}_RawTrackingData_Away_Team.csv"

    ds = metrica.load_tracking_csv(
        home_data=home_csv,
        away_data=away_csv,
        coordinates="metrica",
        limit=limit,
    )
    home_id, away_id, player_team_map, players = _extract_kloppy_teams(ds)
    frames_df, tracking_df = _kloppy_wide_to_long(ds.to_df(), player_team_map, gk_ids=set())
    # kloppy's MetricaCSVTrackingDataDeserializer flips y -> 1 - y internally while still
    # tagging the dataset as top-left MetricaCoordinateSystem; undo that flip so CSV tracking
    # matches native Metrica [0, 1] top-left coordinates (and EPTS / RawEventsData.csv).
    tracking_df["y"] = 1.0 - tracking_df["y"]

    gk_ids = _infer_metrica_gks(tracking_df)
    tracking_df["is_gk"] = tracking_df["entity_id"].isin(gk_ids)
    for p in players:
        p.is_gk = p.id in gk_ids

    frames_df["possession_team"] = None
    frames_df["possession_player_id"] = None

    return RawMatchData(
        provider="metrica",
        match_id=game_id,
        native_hz=float(ds.metadata.frame_rate or 25.0),
        native_pitch_length=float(ds.metadata.pitch_dimensions.pitch_length or 105.0),
        native_pitch_width=float(ds.metadata.pitch_dimensions.pitch_width or 68.0),
        home_team_id=home_id,
        away_team_id=away_id,
        players=players,
        frames_df=frames_df,
        tracking_df=tracking_df,
        metadata_home_attacks_pos_x={},
    )


def load_metrica_epts(game_dir: Path, limit: int | None = None) -> RawMatchData:
    """Load a Metrica FIFA EPTS match (Sample_Game_3) via kloppy."""
    game_id = game_dir.name
    meta_xml = game_dir / f"{game_id}_metadata.xml"
    raw_txt = game_dir / f"{game_id}_tracking.txt"

    ds = metrica.load_tracking_epts(
        meta_data=meta_xml,
        raw_data=raw_txt,
        coordinates="metrica",
        limit=limit,
    )
    home_id, away_id, player_team_map, players = _extract_kloppy_teams(ds)
    frames_df, tracking_df = _kloppy_wide_to_long(ds.to_df(), player_team_map, gk_ids=set())

    gk_ids = _infer_metrica_gks(tracking_df)
    tracking_df["is_gk"] = tracking_df["entity_id"].isin(gk_ids)
    for p in players:
        p.is_gk = p.id in gk_ids

    frames_df["possession_team"] = None
    frames_df["possession_player_id"] = None

    return RawMatchData(
        provider="metrica",
        match_id=game_id,
        native_hz=float(ds.metadata.frame_rate or 25.0),
        native_pitch_length=float(ds.metadata.pitch_dimensions.pitch_length or 105.0),
        native_pitch_width=float(ds.metadata.pitch_dimensions.pitch_width or 68.0),
        home_team_id=home_id,
        away_team_id=away_id,
        players=players,
        frames_df=frames_df,
        tracking_df=tracking_df,
        metadata_home_attacks_pos_x={},
    )


def load_skillcorner(match_dir: Path, limit: int | None = None) -> RawMatchData:
    """Load a SkillCorner Open Data match via kloppy and attach JSONL detection/possession fields."""
    match_id = match_dir.name
    meta_path = match_dir / f"{match_id}_match.json"
    raw_path = match_dir / f"{match_id}_tracking_extrapolated.jsonl"

    meta_raw = json.loads(meta_path.read_text(encoding="utf-8"))
    home_team_id = str(meta_raw["home_team"]["id"])
    away_team_id = str(meta_raw["away_team"]["id"])
    pitch_length = float(meta_raw.get("pitch_length") or 105.0)
    pitch_width = float(meta_raw.get("pitch_width") or 68.0)

    home_sides = meta_raw.get("home_team_side") or []
    meta_dir: dict[int, bool] = {}
    for idx, side_str in enumerate(home_sides, start=1):
        if side_str in ("left_to_right", "right_to_left"):
            meta_dir[idx] = side_str == "left_to_right"

    gk_ids: set[str] = set()
    players: list[PlayerInfo] = []
    player_team_map: dict[str, str] = {}
    for p in meta_raw.get("players", []):
        pid = str(p["id"])
        tid = str(p["team_id"])
        side = "home" if tid == home_team_id else "away"
        role = p.get("player_role") or {}
        is_gk = str(role.get("acronym", "")).upper() == "GK"
        if is_gk:
            gk_ids.add(pid)
        player_team_map[pid] = side
        jersey = int(p["number"]) if p.get("number") is not None else None
        players.append(PlayerInfo(id=pid, team=side, jersey=jersey, is_gk=is_gk))

    # Stream JSONL once for detection flags and raw possession group/player_id
    ball_detected: dict[int, bool] = {}
    player_detected: dict[int, set[str]] = {}
    poss_team_map: dict[int, str | None] = {}
    poss_player_map: dict[int, str | None] = {}

    with raw_path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            rec = json.loads(line)
            if not rec.get("player_data"):
                continue
            fid = int(rec["frame"])
            bdata = rec.get("ball_data") or {}
            ball_detected[fid] = bool(bdata.get("is_detected", False))
            player_detected[fid] = {
                str(pd_item["player_id"])
                for pd_item in rec["player_data"]
                if pd_item.get("is_detected", False)
            }
            poss = rec.get("possession") or {}
            grp = poss.get("group")
            if grp == "home team":
                poss_team_map[fid] = "home"
            elif grp == "away team":
                poss_team_map[fid] = "away"
            else:
                poss_team_map[fid] = None
            ppid = poss.get("player_id")
            poss_player_map[fid] = str(ppid) if ppid is not None else None

    ds = skillcorner.load(
        meta_data=meta_path,
        raw_data=raw_path,
        coordinates="skillcorner",
        include_empty_frames=False,
        limit=limit,
    )
    frames_df, tracking_df = _kloppy_wide_to_long(
        ds.to_df(),
        player_team_map=player_team_map,
        gk_ids=gk_ids,
        player_detected_by_frame=player_detected,
        ball_detected_by_frame=ball_detected,
    )

    src_frames = frames_df["source_frame"].to_numpy(dtype=np.int64)
    frames_df["possession_team"] = pd.Series(
        [poss_team_map.get(int(f)) for f in src_frames], dtype=object
    )
    frames_df["possession_player_id"] = pd.Series(
        [poss_player_map.get(int(f)) for f in src_frames], dtype=object
    )

    return RawMatchData(
        provider="skillcorner",
        match_id=match_id,
        native_hz=float(ds.metadata.frame_rate or 10.0),
        native_pitch_length=pitch_length,
        native_pitch_width=pitch_width,
        home_team_id=home_team_id,
        away_team_id=away_team_id,
        players=players,
        frames_df=frames_df,
        tracking_df=tracking_df,
        metadata_home_attacks_pos_x=meta_dir,
    )


def load_metrica_events_csv(events_csv_path: Path) -> pd.DataFrame:
    """Load Metrica Sample_Game_1/2 CSV event stream via pandas."""
    return pd.read_csv(events_csv_path)


def load_metrica_events_json(events_json_path: Path, meta_xml_path: Path) -> pd.DataFrame:
    """Load Metrica Sample_Game_3 JSON event stream via kloppy in native Metrica coordinates."""
    ds = metrica.load_event(
        event_data=events_json_path,
        meta_data=meta_xml_path,
        coordinates="metrica",
    )
    return ds.to_df()


def load_skillcorner_events(dynamic_events_csv_path: Path) -> pd.DataFrame:
    """Load SkillCorner ``_dynamic_events.csv`` via pandas."""
    return pd.read_csv(dynamic_events_csv_path, low_memory=False)
