"""Pydantic v2 configuration for Tactical-AI DataOps (`FR-01` / `OBJ-01`).

All coordinate invariants use meters on the canonical ``105.0 m x 68.0 m`` center-origin
pitch (``x in [-52.5, +52.5]``, ``y in [-34.0, +34.0]``) at ``10 Hz`` (``dt = 0.1 s``).
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

REPO_ROOT = Path(__file__).resolve().parents[2]


class DataOpsSettings(BaseSettings):
    """Typed configuration for ingestion, kinematics, resampling, and Parquet export."""

    model_config = SettingsConfigDict(
        env_prefix="TACTICAL_",
        env_file=str(REPO_ROOT / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # Storage paths
    data_dir: Path = Field(default=Path("./data"))
    processed_dir_override: Path | None = Field(default=None, alias="TACTICAL_PROCESSED_DIR")
    artifacts_dir_override: Path | None = Field(default=None, alias="TACTICAL_ARTIFACTS_DIR")

    # Canonical pitch & temporal grid
    pitch_length: float = 105.0
    pitch_width: float = 68.0
    target_hz: int = 10
    random_seed: int = 42
    pipeline_version: str = "v1"

    # Physical speed (m/s) & acceleration (m/s^2) bounds
    player_glitch_speed: float = 14.0
    player_vmax: float = 12.0
    player_amax: float = 8.0
    ball_glitch_speed: float = 45.0
    ball_vmax: float = 40.0

    # Savitzky-Golay smoothing windows (seconds) & polynomial order
    savgol_window_s_player: float = 0.5
    savgol_window_s_ball: float = 0.3
    savgol_polyorder: int = 2

    # Short-gap linear interpolation ceilings (seconds)
    max_gap_s_player: float = 1.0
    max_gap_s_ball: float = 0.5

    # Out-of-bounds flagging margin beyond pitch lines (meters)
    boundary_margin_m: float = 2.0

    def resolved_data_dir(self, repo_root: Path = REPO_ROOT) -> Path:
        """Return absolute data root directory."""
        p = self.data_dir
        return p.resolve() if p.is_absolute() else (repo_root / p).resolve()

    @property
    def raw_dir(self) -> Path:
        """Return ``<data_dir>/raw``."""
        return self.resolved_data_dir() / "raw"

    @property
    def processed_dir(self) -> Path:
        """Return ``TACTICAL_PROCESSED_DIR`` if set, else ``<data_dir>/processed/<pipeline_version>``."""
        if self.processed_dir_override is not None:
            p = self.processed_dir_override
            return p.resolve() if p.is_absolute() else (REPO_ROOT / p).resolve()
        return self.resolved_data_dir() / "processed" / self.pipeline_version

    @property
    def artifacts_dir(self) -> Path:
        """Return ``TACTICAL_ARTIFACTS_DIR`` if set, else ``<data_dir>/artifacts``."""
        if self.artifacts_dir_override is not None:
            p = self.artifacts_dir_override
            return p.resolve() if p.is_absolute() else (REPO_ROOT / p).resolve()
        return self.resolved_data_dir() / "artifacts"

    def physics_config_dict(self) -> dict[str, Any]:
        """Return path-independent physics and pipeline fields for reproducible hashing."""
        return {
            "pitch_length": self.pitch_length,
            "pitch_width": self.pitch_width,
            "target_hz": self.target_hz,
            "random_seed": self.random_seed,
            "pipeline_version": self.pipeline_version,
            "player_glitch_speed": self.player_glitch_speed,
            "player_vmax": self.player_vmax,
            "player_amax": self.player_amax,
            "ball_glitch_speed": self.ball_glitch_speed,
            "ball_vmax": self.ball_vmax,
            "savgol_window_s_player": self.savgol_window_s_player,
            "savgol_window_s_ball": self.savgol_window_s_ball,
            "savgol_polyorder": self.savgol_polyorder,
            "max_gap_s_player": self.max_gap_s_player,
            "max_gap_s_ball": self.max_gap_s_ball,
            "boundary_margin_m": self.boundary_margin_m,
        }

    def config_hash(self) -> str:
        """Return deterministic SHA-256 hash of all non-path physics/pipeline parameters."""
        canonical = json.dumps(self.physics_config_dict(), sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:16]
