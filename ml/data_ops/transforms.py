"""Canonical coordinate transforms, orientation checks, and boundary flags (`FR-01`).

Canonical coordinate system:
    - Units: meters (m)
    - Pitch dimensions: ``105.0 m x 68.0 m``
    - Origin ``(0.0, 0.0)`` at the exact center spot:
      ``x in [-52.5, +52.5]``, ``y in [-34.0, +34.0]``
    - Stored orientation (``STATIC_HOME_AWAY``): Home team attacks ``+x`` in every period.
      Periods where Home attacks ``-x`` are rotated 180 degrees ``(x, y) -> (-x, -y)``
      (never an x-only mirror).
"""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np
import pandas as pd


def metrica_to_canonical(
    u: np.ndarray | float,
    v: np.ndarray | float,
    pitch_length: float = 105.0,
    pitch_width: float = 68.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Map Metrica normalized ``[0, 1]`` top-left (y-down) coordinates to canonical meters."""
    u_arr = np.asarray(u, dtype=np.float64)
    v_arr = np.asarray(v, dtype=np.float64)
    x = (u_arr - 0.5) * pitch_length
    y = (0.5 - v_arr) * pitch_width
    return x, y


def canonical_to_metrica(
    x: np.ndarray | float,
    y: np.ndarray | float,
    pitch_length: float = 105.0,
    pitch_width: float = 68.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Inverse of :func:`metrica_to_canonical`."""
    x_arr = np.asarray(x, dtype=np.float64)
    y_arr = np.asarray(y, dtype=np.float64)
    u = x_arr / pitch_length + 0.5
    v = 0.5 - y_arr / pitch_width
    return u, v


def skillcorner_to_canonical(
    x: np.ndarray | float,
    y: np.ndarray | float,
    native_length: float = 105.0,
    native_width: float = 68.0,
    pitch_length: float = 105.0,
    pitch_width: float = 68.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Scale SkillCorner center-origin (y-up) meters to canonical ``105 m x 68 m``."""
    x_arr = np.asarray(x, dtype=np.float64)
    y_arr = np.asarray(y, dtype=np.float64)
    return x_arr * (pitch_length / native_length), y_arr * (pitch_width / native_width)


def canonical_to_skillcorner(
    x: np.ndarray | float,
    y: np.ndarray | float,
    native_length: float = 105.0,
    native_width: float = 68.0,
    pitch_length: float = 105.0,
    pitch_width: float = 68.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Inverse of :func:`skillcorner_to_canonical`."""
    x_arr = np.asarray(x, dtype=np.float64)
    y_arr = np.asarray(y, dtype=np.float64)
    return x_arr * (native_length / pitch_length), y_arr * (native_width / pitch_width)


def statsbomb_to_canonical(
    x: np.ndarray | float,
    y: np.ndarray | float,
    pitch_length: float = 105.0,
    pitch_width: float = 68.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Map StatsBomb ``[0, 120] x [0, 80]`` top-left (y-down) yards to canonical meters."""
    x_arr = np.asarray(x, dtype=np.float64)
    y_arr = np.asarray(y, dtype=np.float64)
    return (x_arr / 120.0 - 0.5) * pitch_length, (0.5 - y_arr / 80.0) * pitch_width


def canonical_to_statsbomb(
    x: np.ndarray | float,
    y: np.ndarray | float,
    pitch_length: float = 105.0,
    pitch_width: float = 68.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Inverse of :func:`statsbomb_to_canonical`."""
    x_arr = np.asarray(x, dtype=np.float64)
    y_arr = np.asarray(y, dtype=np.float64)
    return (x_arr / pitch_length + 0.5) * 120.0, (0.5 - y_arr / pitch_width) * 80.0


def detect_home_direction(df: pd.DataFrame, period: int) -> bool:
    """Infer whether Home attacks ``+x`` in ``period`` from player x-centroids and GK positions.

    Args:
        df: Long-format tracking DataFrame containing ``period``, ``team``, ``x``,
            and optionally ``is_gk`` and ``alive``.
        period: Period integer (e.g. ``1`` or ``2``).

    Returns:
        ``True`` if Home attacks ``+x`` (Home defends ``-x``), ``False`` otherwise.

    Raises:
        ValueError: If insufficient valid home/away samples exist in ``period``.
    """
    sub = df[df["period"] == period]
    if "alive" in sub.columns:
        alive_sub = sub[sub["alive"].fillna(False)]
        if len(alive_sub) > 0:
            sub = alive_sub

    home_x = sub.loc[sub["team"] == "home", "x"].dropna()
    away_x = sub.loc[sub["team"] == "away", "x"].dropna()
    if home_x.empty or away_x.empty:
        raise ValueError(f"Cannot detect home attacking direction for period {period}: no samples.")

    # When Home attacks +x, Away defends +x -> away_centroid_x > home_centroid_x
    centroid_pos_x = bool(float(away_x.median()) > float(home_x.median()))

    if "is_gk" in sub.columns:
        home_gk = sub.loc[(sub["team"] == "home") & (sub["is_gk"]), "x"].dropna()
        away_gk = sub.loc[(sub["team"] == "away") & (sub["is_gk"]), "x"].dropna()
        if not home_gk.empty and not away_gk.empty:
            gk_pos_x = bool(float(away_gk.median()) > float(home_gk.median()))
            if gk_pos_x != centroid_pos_x:
                # GK median x is far more reliable than outfield centroid in lopsided games
                return gk_pos_x

    return centroid_pos_x


def validate_direction_agreement(
    metadata_dir: Mapping[int, bool],
    empirical_dir: Mapping[int, bool],
) -> bool:
    """Compare metadata attacking direction against empirical detection for every period.

    Raises:
        ValueError: If any period present in both mappings disagrees.
    """
    mismatches: list[str] = []
    for period, meta_val in metadata_dir.items():
        if period in empirical_dir and empirical_dir[period] != meta_val:
            mismatches.append(
                f"period {period}: metadata={meta_val} vs empirical={empirical_dir[period]}"
            )
    if mismatches:
        raise ValueError("Attacking direction mismatch: " + "; ".join(mismatches))
    return True


def to_static_home_away(
    df: pd.DataFrame,
    home_attacks_pos_x_by_period: Mapping[int, bool],
) -> pd.DataFrame:
    """Orient all periods to ``STATIC_HOME_AWAY`` via 180-degree rotation ``(x, y) -> (-x, -y)``.

    Any velocity (``vx, vy``) and acceleration (``ax, ay``) columns present are rotated
    identically so kinematic derivatives remain physically consistent.
    """
    out = df.copy()
    flip_periods = [p for p, attacks_pos in home_attacks_pos_x_by_period.items() if not attacks_pos]
    if not flip_periods:
        return out

    mask = out["period"].isin(flip_periods)
    for col in ("x", "y", "vx", "vy", "ax", "ay", "x_start", "y_start", "x_end", "y_end"):
        if col in out.columns:
            out.loc[mask, col] = -out.loc[mask, col]
    return out


def to_possession_relative(
    df: pd.DataFrame,
    away_in_possession: np.ndarray | pd.Series,
) -> pd.DataFrame:
    """Apply 180-degree rotation ``(x, y) -> (-x, -y)`` for frames where Away is in possession."""
    out = df.copy()
    mask = np.asarray(away_in_possession, dtype=bool)
    for col in ("x", "y", "vx", "vy", "ax", "ay"):
        if col in out.columns:
            out.loc[mask, col] = -out.loc[mask, col]
    return out


def flag_out_of_bounds(
    x: np.ndarray | float,
    y: np.ndarray | float,
    pitch_length: float = 105.0,
    pitch_width: float = 68.0,
    margin: float = 2.0,
) -> np.ndarray:
    """Return boolean mask flagging finite positions outside ``[-L/2 - m, L/2 + m] x [-W/2 - m, W/2 + m]``.

    Positions are flagged rather than clipped so raw physical trajectories stay intact in storage.
    """
    x_arr = np.asarray(x, dtype=np.float64)
    y_arr = np.asarray(y, dtype=np.float64)
    half_l = pitch_length / 2.0 + margin
    half_w = pitch_width / 2.0 + margin
    finite = np.isfinite(x_arr) & np.isfinite(y_arr)
    return finite & ((np.abs(x_arr) > half_l) | (np.abs(y_arr) > half_w))
