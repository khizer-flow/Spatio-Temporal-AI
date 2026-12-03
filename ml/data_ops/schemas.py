"""Pydantic v2 metadata schemas and canonical Parquet column definitions for Phase 1 DataOps."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

ProviderName = Literal["metrica", "skillcorner", "statsbomb"]
TeamSide = Literal["home", "away"]
DirectionSource = Literal["metadata", "empirical"]

TRACKING_COLUMNS: tuple[str, ...] = (
    "frame_idx",
    "entity_id",
    "team",
    "is_gk",
    "x",
    "y",
    "vx",
    "vy",
    "ax",
    "ay",
    "speed",
    "is_detected",
    "was_interpolated",
    "was_clamped",
    "out_of_bounds",
    "voronoi_area_m2",
)

FRAMES_COLUMNS: tuple[str, ...] = (
    "frame_idx",
    "period",
    "t_ms",
    "source_frame",
    "alive",
    "possession_team",
    "possession_player_id",
    "ball_is_detected",
    "n_players_valid",
)

EVENTS_COLUMNS: tuple[str, ...] = (
    "match_id",
    "provider",
    "event_id",
    "period",
    "t_ms",
    "frame_idx",
    "team",
    "player_id",
    "type",
    "is_goal",
    "raw_type",
    "raw_subtype",
    "x_start",
    "y_start",
    "x_end",
    "y_end",
    "lead_to_shot",
    "lead_to_goal",
    "provider_xthreat",
)


class PlayerInfo(BaseModel):
    """Per-player metadata entry stored inside ``meta.json``."""

    id: str
    team: TeamSide
    jersey: int | None = None
    is_gk: bool = False


class MatchMeta(BaseModel):
    """Validated per-match metadata persisted alongside standardized Parquet outputs."""

    provider: ProviderName
    match_id: str
    native_hz: float
    native_pitch_length: float = 105.0
    native_pitch_width: float = 68.0
    home_team_id: str
    away_team_id: str
    players: list[PlayerInfo] = Field(default_factory=list)
    home_attacks_positive_x_by_period: dict[int, bool]
    direction_source: DirectionSource
    direction_agreement: bool = True
    event_coord_mode: str | None = None
    event_alignment_median_m: float | None = None
