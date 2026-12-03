"""End-to-end Phase 1 DataOps Parquet exporter, manifest builder, and quality auditor (`FR-01`).

CLI usage:
    python -m ml.data_ops.export [--providers metrica skillcorner] [--matches ...]
                                 [--workers 4] [--overwrite]
"""

from __future__ import annotations

import argparse
import gc
import json
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ml.common.integrity import write_checksums
from ml.data_ops.ball_state import (
    compute_alive_mask,
    derive_metrica_dead_intervals,
    derive_metrica_possession,
)
from ml.data_ops.config import DataOpsSettings
from ml.data_ops.events import (
    event_alignment_error,
    normalize_metrica_csv_events,
    normalize_metrica_json_events,
    normalize_skillcorner_events,
)
from ml.data_ops.ingest import (
    RawMatchData,
    load_metrica_csv,
    load_metrica_epts,
    load_metrica_events_csv,
    load_metrica_events_json,
    load_skillcorner,
    load_skillcorner_events,
)
from ml.data_ops.kinematics import compute_entity_kinematics
from ml.data_ops.resample import (
    build_10hz_grid_ms,
    reindex_10hz_series,
    resample_bool_to_grid,
    resample_to_grid,
)
from ml.data_ops.schemas import EVENTS_COLUMNS, FRAMES_COLUMNS, TRACKING_COLUMNS, MatchMeta
from ml.data_ops.transforms import (
    detect_home_direction,
    flag_out_of_bounds,
    metrica_to_canonical,
    skillcorner_to_canonical,
    to_static_home_away,
    validate_direction_agreement,
)
from ml.data_ops.voronoi import voronoi_areas


def _git_commit_short() -> str:
    try:
        proc = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            return proc.stdout.strip()
    except Exception:  # noqa: BLE001
        pass
    return "unknown"


def process_match(
    raw_match: RawMatchData,
    settings: DataOpsSettings,
    events_raw_df: pd.DataFrame | None = None,
    metrica_events_format: str = "csv",
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, MatchMeta, dict[str, Any]]:
    """Run full Phase 1 standardization on a single ingested match in memory.

    Pipeline order:
        canonical transform -> direction check & 180-deg STATIC_HOME_AWAY ->
        native-rate glitches -> short-gap interpolation -> Savitzky-Golay -> clamp ->
        exact 100 ms grid resample/reindex -> events -> alive/possession -> Voronoi.
    """
    trk = raw_match.tracking_df.copy()
    frames_in = raw_match.frames_df.copy()

    # 1. Provider -> canonical 105 m x 68 m center-origin meters
    if raw_match.provider == "metrica":
        cx, cy = metrica_to_canonical(
            trk["x"].to_numpy(),
            trk["y"].to_numpy(),
            pitch_length=settings.pitch_length,
            pitch_width=settings.pitch_width,
        )
    elif raw_match.provider == "skillcorner":
        cx, cy = skillcorner_to_canonical(
            trk["x"].to_numpy(),
            trk["y"].to_numpy(),
            native_length=raw_match.native_pitch_length,
            native_width=raw_match.native_pitch_width,
            pitch_length=settings.pitch_length,
            pitch_width=settings.pitch_width,
        )
    else:
        raise ValueError(f"Unsupported provider for tracking export: {raw_match.provider}")

    trk["x"] = cx
    trk["y"] = cy

    # 2. Detect & validate home attacking direction per period
    periods = sorted(int(p) for p in trk["period"].dropna().unique() if int(p) in (1, 2))
    empirical_dir: dict[int, bool] = {}
    for p in periods:
        empirical_dir[p] = detect_home_direction(trk, period=p)

    if raw_match.metadata_home_attacks_pos_x:
        agreement = validate_direction_agreement(
            raw_match.metadata_home_attacks_pos_x, empirical_dir
        )
        chosen_dir = {
            p: raw_match.metadata_home_attacks_pos_x.get(p, empirical_dir[p]) for p in periods
        }
        dir_source = "metadata"
    else:
        agreement = True
        chosen_dir = empirical_dir
        dir_source = "empirical"

    # 3. Rotate inverted periods 180 degrees to STATIC_HOME_AWAY
    trk = to_static_home_away(trk, chosen_dir)

    # 4. Native-rate kinematics + exact 100 ms grid resampling/reindexing per period
    is_metrica = raw_match.provider == "metrica"
    max_src_step_ms = (1000.0 / raw_match.native_hz) * 1.25  # ~50 ms for 25 Hz

    frame_blocks: list[pd.DataFrame] = []
    trk_blocks: list[pd.DataFrame] = []
    total_glitches = 0
    frame_offset = 0

    for period in periods:
        f_p = frames_in[frames_in["period"] == period].sort_values("t_ms").reset_index(drop=True)
        if f_p.empty:
            continue

        src_t_ms = f_p["t_ms"].to_numpy(dtype=np.int64)
        grid_t_ms = build_10hz_grid_ms(int(src_t_ms[0]), int(src_t_ms[-1]), step_ms=100)
        if len(grid_t_ms) == 0:
            continue

        k_frames = len(grid_t_ms)
        frame_indices = np.arange(frame_offset, frame_offset + k_frames, dtype=np.int64)
        frame_offset += k_frames

        # Map frame-level metadata onto the 100 ms grid
        if is_metrica:
            # Map nearest native source_frame for traceability
            pos = np.clip(np.searchsorted(src_t_ms, grid_t_ms, side="left"), 0, len(src_t_ms) - 1)
            grid_src_frame = f_p["source_frame"].to_numpy(dtype=np.int64)[pos]
            grid_ball_det = resample_bool_to_grid(
                src_t_ms,
                f_p["ball_is_detected"].to_numpy(dtype=bool),
                grid_t_ms,
                max_src_step_ms=max_src_step_ms,
            )
            grid_state = np.array([None] * k_frames, dtype=object)
            grid_poss_team = np.array([None] * k_frames, dtype=object)
            grid_poss_player = np.array([None] * k_frames, dtype=object)
        else:
            snapped = np.rint(src_t_ms / 100.0).astype(np.int64) * 100
            pos = np.searchsorted(grid_t_ms, snapped)
            valid_map = (pos >= 0) & (pos < k_frames)
            matched = np.zeros(len(src_t_ms), dtype=bool)
            matched[valid_map] = (grid_t_ms[pos[valid_map]] == snapped[valid_map]) & (
                np.abs(src_t_ms[valid_map] - snapped[valid_map]) <= 20
            )
            grid_src_frame = np.full(k_frames, -1, dtype=np.int64)
            grid_ball_det = np.zeros(k_frames, dtype=bool)
            grid_state = np.array([None] * k_frames, dtype=object)
            grid_poss_team = np.array([None] * k_frames, dtype=object)
            grid_poss_player = np.array([None] * k_frames, dtype=object)

            m_pos = pos[matched]
            grid_src_frame[m_pos] = f_p["source_frame"].to_numpy(dtype=np.int64)[matched]
            grid_ball_det[m_pos] = f_p["ball_is_detected"].to_numpy(dtype=bool)[matched]
            grid_state[m_pos] = f_p["provider_ball_state"].to_numpy(dtype=object)[matched]
            grid_poss_team[m_pos] = f_p["possession_team"].to_numpy(dtype=object)[matched]
            grid_poss_player[m_pos] = f_p["possession_player_id"].to_numpy(dtype=object)[matched]

        frame_blocks.append(
            pd.DataFrame(
                {
                    "frame_idx": frame_indices,
                    "period": np.full(k_frames, period, dtype=np.int16),
                    "t_ms": grid_t_ms,
                    "source_frame": grid_src_frame,
                    "provider_ball_state": grid_state,
                    "possession_team": grid_poss_team,
                    "possession_player_id": grid_poss_player,
                    "ball_is_detected": grid_ball_det,
                }
            )
        )

        # Process each entity within this period
        trk_p = trk[trk["period"] == period]
        full_src_t_s = src_t_ms.astype(np.float64) / 1000.0
        src_index = pd.Index(src_t_ms)

        for entity_id, ent_df in trk_p.groupby("entity_id", sort=False):
            ent_sorted = ent_df.sort_values("t_ms").drop_duplicates(subset=["t_ms"], keep="first")
            team_val = str(ent_sorted["team"].iloc[0])
            is_gk_val = bool(ent_sorted["is_gk"].iloc[0])
            is_ball = team_val == "ball"

            # Align entity onto period's native timestamp array (with NaNs where absent)
            ent_indexed = ent_sorted.set_index("t_ms")
            aligned_x = ent_indexed["x"].reindex(src_index).to_numpy(dtype=np.float64)
            aligned_y = ent_indexed["y"].reindex(src_index).to_numpy(dtype=np.float64)
            aligned_det = (
                ent_indexed["is_detected"].reindex(src_index).fillna(False).to_numpy(dtype=bool)
            )

            kin = compute_entity_kinematics(
                full_src_t_s, aligned_x, aligned_y, is_ball=is_ball, settings=settings
            )
            total_glitches += int(kin["glitch_mask"].sum())

            if is_metrica:
                gx = resample_to_grid(src_t_ms, kin["x"], grid_t_ms, max_src_step_ms)
                gy = resample_to_grid(src_t_ms, kin["y"], grid_t_ms, max_src_step_ms)
                gvx = resample_to_grid(src_t_ms, kin["vx"], grid_t_ms, max_src_step_ms)
                gvy = resample_to_grid(src_t_ms, kin["vy"], grid_t_ms, max_src_step_ms)
                gax = resample_to_grid(src_t_ms, kin["ax"], grid_t_ms, max_src_step_ms)
                gay = resample_to_grid(src_t_ms, kin["ay"], grid_t_ms, max_src_step_ms)
                gspeed = np.hypot(gvx, gvy)
                gdet = resample_bool_to_grid(src_t_ms, aligned_det, grid_t_ms, max_src_step_ms)
                ginterp = resample_bool_to_grid(
                    src_t_ms, kin["was_interpolated"], grid_t_ms, max_src_step_ms
                )
                gclamp = resample_bool_to_grid(
                    src_t_ms, kin["was_clamped"], grid_t_ms, max_src_step_ms
                )
            else:
                gx = reindex_10hz_series(src_t_ms, kin["x"], grid_t_ms)
                gy = reindex_10hz_series(src_t_ms, kin["y"], grid_t_ms)
                gvx = reindex_10hz_series(src_t_ms, kin["vx"], grid_t_ms)
                gvy = reindex_10hz_series(src_t_ms, kin["vy"], grid_t_ms)
                gax = reindex_10hz_series(src_t_ms, kin["ax"], grid_t_ms)
                gay = reindex_10hz_series(src_t_ms, kin["ay"], grid_t_ms)
                gspeed = reindex_10hz_series(src_t_ms, kin["speed"], grid_t_ms)
                gdet = (
                    reindex_10hz_series(src_t_ms, aligned_det.astype(np.float64), grid_t_ms) > 0.5
                )
                ginterp = (
                    reindex_10hz_series(
                        src_t_ms, kin["was_interpolated"].astype(np.float64), grid_t_ms
                    )
                    > 0.5
                )
                gclamp = (
                    reindex_10hz_series(src_t_ms, kin["was_clamped"].astype(np.float64), grid_t_ms)
                    > 0.5
                )

            keep = np.isfinite(gx) & np.isfinite(gy)
            if not keep.any():
                continue

            oob = flag_out_of_bounds(
                gx[keep],
                gy[keep],
                pitch_length=settings.pitch_length,
                pitch_width=settings.pitch_width,
                margin=settings.boundary_margin_m,
            )

            trk_blocks.append(
                pd.DataFrame(
                    {
                        "frame_idx": frame_indices[keep],
                        "entity_id": str(entity_id),
                        "team": team_val,
                        "is_gk": is_gk_val,
                        "x": gx[keep].astype(np.float32),
                        "y": gy[keep].astype(np.float32),
                        "vx": gvx[keep].astype(np.float32),
                        "vy": gvy[keep].astype(np.float32),
                        "ax": gax[keep].astype(np.float32),
                        "ay": gay[keep].astype(np.float32),
                        "speed": gspeed[keep].astype(np.float32),
                        "is_detected": gdet[keep],
                        "was_interpolated": ginterp[keep],
                        "was_clamped": gclamp[keep],
                        "out_of_bounds": oob,
                        "voronoi_area_m2": np.full(int(keep.sum()), np.nan, dtype=np.float32),
                    }
                )
            )

    frames_out = pd.concat(frame_blocks, ignore_index=True)
    tracking_out = pd.concat(trk_blocks, ignore_index=True)

    # 5. Normalize events & compute alignment error
    event_coord_mode: str | None = None
    event_align_err: float | None = None
    dead_intervals: dict[int, list[tuple[int, int]]] | None = None

    if events_raw_df is not None and not events_raw_df.empty:
        if raw_match.provider == "metrica":
            if metrica_events_format == "json":
                events_full = normalize_metrica_json_events(
                    events_raw_df,
                    match_id=raw_match.match_id,
                    home_team_id=raw_match.home_team_id,
                    frames_df=frames_out,
                    home_attacks_pos_x_by_period=chosen_dir,
                    pitch_length=settings.pitch_length,
                    pitch_width=settings.pitch_width,
                )
            else:
                events_full = normalize_metrica_csv_events(
                    events_raw_df,
                    match_id=raw_match.match_id,
                    frames_df=frames_out,
                    home_attacks_pos_x_by_period=chosen_dir,
                    pitch_length=settings.pitch_length,
                    pitch_width=settings.pitch_width,
                )
            dead_intervals = derive_metrica_dead_intervals(events_full)
            frames_out["possession_team"] = derive_metrica_possession(
                frames_out, events_full, dead_intervals=dead_intervals
            )
            event_coord_mode = "metrica_canonical"
            err_val = event_alignment_error(events_full, tracking_out, provider="metrica")
            event_align_err = round(err_val, 3) if np.isfinite(err_val) else None
            events_out = events_full[list(EVENTS_COLUMNS)].copy()
        else:
            events_out, event_coord_mode, err_val = normalize_skillcorner_events(
                events_raw_df,
                match_id=raw_match.match_id,
                home_team_id=raw_match.home_team_id,
                frames_df=frames_out,
                tracking_df=tracking_out,
                home_attacks_pos_x_by_period=chosen_dir,
                native_pitch_length=raw_match.native_pitch_length,
                native_pitch_width=raw_match.native_pitch_width,
                pitch_length=settings.pitch_length,
                pitch_width=settings.pitch_width,
            )
            event_align_err = round(err_val, 3) if np.isfinite(err_val) else None
    else:
        events_out = pd.DataFrame(columns=list(EVENTS_COLUMNS))

    # 6. Compute n_players_valid & alive mask
    players_only = tracking_out[tracking_out["team"] != "ball"]
    player_counts = players_only.groupby("frame_idx").size()
    frames_out["n_players_valid"] = (
        frames_out["frame_idx"].map(player_counts).fillna(0).astype(np.int16)
    )

    ball_only = tracking_out[tracking_out["team"] == "ball"].set_index("frame_idx")
    ball_x_arr = frames_out["frame_idx"].map(ball_only["x"]).to_numpy(dtype=np.float64)
    ball_y_arr = frames_out["frame_idx"].map(ball_only["y"]).to_numpy(dtype=np.float64)

    provider_state_arr = (
        frames_out["provider_ball_state"].to_numpy(dtype=object)
        if raw_match.provider == "skillcorner"
        else None
    )
    frames_out["alive"] = compute_alive_mask(
        periods=frames_out["period"].to_numpy(),
        n_players_valid=frames_out["n_players_valid"].to_numpy(),
        ball_x=ball_x_arr,
        ball_y=ball_y_arr,
        pitch_length=settings.pitch_length,
        pitch_width=settings.pitch_width,
        ball_margin_m=0.5,
        dead_intervals=dead_intervals,
        t_ms=frames_out["t_ms"].to_numpy(dtype=np.int64),
        provider_ball_state=provider_state_arr,
    )

    # 7. Bounded Voronoi areas on all alive frames (players only)
    alive_set = set(frames_out.loc[frames_out["alive"], "frame_idx"].to_numpy(dtype=np.int64))
    vor_values = tracking_out["voronoi_area_m2"].to_numpy(dtype=np.float32, copy=True)
    player_mask = (tracking_out["team"] != "ball") & tracking_out["frame_idx"].isin(alive_set)
    player_indices = np.flatnonzero(player_mask.to_numpy(dtype=bool))
    if len(player_indices) > 0:
        f_arr = tracking_out["frame_idx"].to_numpy(dtype=np.int64)[player_indices]
        x_arr = tracking_out["x"].to_numpy(dtype=np.float64)[player_indices]
        y_arr = tracking_out["y"].to_numpy(dtype=np.float64)[player_indices]
        order = np.argsort(f_arr, kind="mergesort")
        player_indices = player_indices[order]
        f_sorted = f_arr[order]
        xy_sorted = np.column_stack((x_arr[order], y_arr[order]))
        splits = np.flatnonzero(np.diff(f_sorted)) + 1
        starts = np.concatenate(([0], splits))
        ends = np.concatenate((splits, [len(f_sorted)]))
        for s_idx, e_idx in zip(starts, ends, strict=True):
            areas = voronoi_areas(
                xy_sorted[s_idx:e_idx],
                pitch_length=settings.pitch_length,
                pitch_width=settings.pitch_width,
            )
            vor_values[player_indices[s_idx:e_idx]] = areas.astype(np.float32)
    tracking_out["voronoi_area_m2"] = vor_values

    # Compact dtypes
    tracking_out["team"] = tracking_out["team"].astype("category")
    tracking_out = tracking_out[list(TRACKING_COLUMNS)]
    frames_out = frames_out[list(FRAMES_COLUMNS)]

    # 8. Quality metrics & validated MatchMeta
    alive_player_rows = tracking_out[player_mask]
    oob_pct = (
        round(float(alive_player_rows["out_of_bounds"].mean()) * 100.0, 4)
        if len(alive_player_rows) > 0
        else 0.0
    )
    interp_pct = (
        round(float(tracking_out["was_interpolated"].mean()) * 100.0, 4)
        if len(tracking_out) > 0
        else 0.0
    )
    clamped_pct = (
        round(float(tracking_out["was_clamped"].mean()) * 100.0, 4)
        if len(tracking_out) > 0
        else 0.0
    )

    meta = MatchMeta(
        provider=raw_match.provider,
        match_id=raw_match.match_id,
        native_hz=raw_match.native_hz,
        native_pitch_length=raw_match.native_pitch_length,
        native_pitch_width=raw_match.native_pitch_width,
        home_team_id=raw_match.home_team_id,
        away_team_id=raw_match.away_team_id,
        players=raw_match.players,
        home_attacks_positive_x_by_period=chosen_dir,
        direction_source=dir_source,
        direction_agreement=agreement,
        event_coord_mode=event_coord_mode,
        event_alignment_median_m=event_align_err,
    )

    quality = {
        "provider": raw_match.provider,
        "match_id": raw_match.match_id,
        "total_10hz_frames": int(len(frames_out)),
        "alive_frames": int(frames_out["alive"].sum()),
        "tracking_rows": int(len(tracking_out)),
        "event_rows": int(len(events_out)),
        "out_of_bounds_alive_pct": oob_pct,
        "glitches_removed": int(total_glitches),
        "interpolated_pct": interp_pct,
        "clamped_pct": clamped_pct,
        "direction_agreement": bool(agreement),
        "event_coord_mode": event_coord_mode,
        "event_alignment_median_m": event_align_err,
    }
    return tracking_out, frames_out, events_out, meta, quality


def _export_single_match(task: tuple[str, str, str, str, bool]) -> dict[str, Any]:
    """Worker entrypoint to export one match to Parquet + meta.json."""
    provider, match_id, raw_dir_str, processed_dir_str, overwrite = task
    settings = DataOpsSettings()
    raw_dir = Path(raw_dir_str)
    out_dir = Path(processed_dir_str) / provider / match_id

    if not overwrite and (out_dir / "meta.json").exists() and (out_dir / "frames.parquet").exists():
        meta = json.loads((out_dir / "meta.json").read_text(encoding="utf-8"))
        frames_df = pd.read_parquet(out_dir / "frames.parquet", columns=["frame_idx", "alive"])
        trk_df = pd.read_parquet(
            out_dir / "tracking.parquet",
            columns=["frame_idx", "team", "out_of_bounds", "was_interpolated", "was_clamped"],
        )
        ev_rows = len(pd.read_parquet(out_dir / "events.parquet", columns=["event_id"]))
        alive_ids = set(frames_df.loc[frames_df["alive"], "frame_idx"].to_numpy(dtype=np.int64))
        alive_players = trk_df[(trk_df["team"] != "ball") & trk_df["frame_idx"].isin(alive_ids)]
        oob_pct = (
            round(float(alive_players["out_of_bounds"].mean()) * 100.0, 4)
            if len(alive_players) > 0
            else 0.0
        )
        interp_pct = (
            round(float(trk_df["was_interpolated"].mean()) * 100.0, 4) if len(trk_df) > 0 else 0.0
        )
        clamped_pct = (
            round(float(trk_df["was_clamped"].mean()) * 100.0, 4) if len(trk_df) > 0 else 0.0
        )
        return {
            "provider": provider,
            "match_id": match_id,
            "total_10hz_frames": int(len(frames_df)),
            "alive_frames": int(frames_df["alive"].sum()),
            "tracking_rows": int(len(trk_df)),
            "event_rows": int(ev_rows),
            "out_of_bounds_alive_pct": oob_pct,
            "interpolated_pct": interp_pct,
            "clamped_pct": clamped_pct,
            "skipped": True,
            "direction_agreement": bool(meta.get("direction_agreement", True)),
            "event_coord_mode": meta.get("event_coord_mode"),
            "event_alignment_median_m": meta.get("event_alignment_median_m"),
        }

    if provider == "metrica":
        game_dir = raw_dir / "metrica" / match_id
        if match_id == "Sample_Game_3":
            raw_match = load_metrica_epts(game_dir)
            ev_df = load_metrica_events_json(
                game_dir / "Sample_Game_3_events.json",
                game_dir / "Sample_Game_3_metadata.xml",
            )
            ev_fmt = "json"
        else:
            raw_match = load_metrica_csv(game_dir)
            ev_df = load_metrica_events_csv(game_dir / f"{match_id}_RawEventsData.csv")
            ev_fmt = "csv"
    elif provider == "skillcorner":
        match_dir = raw_dir / "skillcorner" / "matches" / match_id
        raw_match = load_skillcorner(match_dir)
        ev_path = match_dir / f"{match_id}_dynamic_events.csv"
        ev_df = load_skillcorner_events(ev_path) if ev_path.exists() else None
        ev_fmt = "csv"
    else:
        raise ValueError(f"Unknown provider: {provider}")

    tracking_out, frames_out, events_out, meta, quality = process_match(
        raw_match, settings=settings, events_raw_df=ev_df, metrica_events_format=ev_fmt
    )

    out_dir.mkdir(parents=True, exist_ok=True)
    tracking_out.to_parquet(out_dir / "tracking.parquet", index=False)
    frames_out.to_parquet(out_dir / "frames.parquet", index=False)
    events_out.to_parquet(out_dir / "events.parquet", index=False)
    (out_dir / "meta.json").write_text(meta.model_dump_json(indent=2), encoding="utf-8")
    del raw_match, ev_df, tracking_out, frames_out, events_out
    gc.collect()
    return quality


def discover_matches(raw_dir: Path, providers: list[str]) -> list[tuple[str, str]]:
    """Discover available raw tracking matches on disk for the requested providers."""
    found: list[tuple[str, str]] = []
    if "metrica" in providers:
        m_root = raw_dir / "metrica"
        for gid in ("Sample_Game_1", "Sample_Game_2", "Sample_Game_3"):
            if (m_root / gid).is_dir():
                found.append(("metrica", gid))
    if "skillcorner" in providers:
        sc_root = raw_dir / "skillcorner" / "matches"
        if sc_root.is_dir():
            for mdir in sorted(sc_root.iterdir()):
                if not mdir.is_dir():
                    continue
                mid = mdir.name
                trk = mdir / f"{mid}_tracking_extrapolated.jsonl"
                meta = mdir / f"{mid}_match.json"
                if trk.exists() and meta.exists() and trk.stat().st_size > 1024:
                    found.append(("skillcorner", mid))
    return found


def run_export(
    settings: DataOpsSettings,
    providers: list[str] | None = None,
    match_filter: set[str] | None = None,
    workers: int = 2,
    overwrite: bool = False,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Export all selected matches and write ``manifest.json``, ``quality_report.json``, and ``checksums.sha256``."""
    selected_providers = providers or ["metrica", "skillcorner"]
    raw_dir = settings.raw_dir
    processed_dir = settings.processed_dir
    processed_dir.mkdir(parents=True, exist_ok=True)

    matches = discover_matches(raw_dir, selected_providers)
    if match_filter:
        matches = [(p, m) for p, m in matches if m in match_filter]

    tasks = [(p, m, str(raw_dir), str(processed_dir), overwrite) for p, m in matches]
    results: list[dict[str, Any]] = []

    if workers <= 1 or len(tasks) <= 1:
        for task in tasks:
            res = _export_single_match(task)
            print(
                f"  [OK] {res['provider']}/{res['match_id']}: "
                f"alive={res['alive_frames']:,}/{res['total_10hz_frames']:,}, "
                f"align={res.get('event_alignment_median_m')} m",
                flush=True,
            )
            results.append(res)
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            futs = {pool.submit(_export_single_match, t): t for t in tasks}
            for fut in as_completed(futs):
                res = fut.result()
                print(
                    f"  [OK] {res['provider']}/{res['match_id']}: "
                    f"alive={res['alive_frames']:,}/{res['total_10hz_frames']:,}, "
                    f"align={res.get('event_alignment_median_m')} m",
                    flush=True,
                )
                results.append(res)

    results.sort(key=lambda r: (r["provider"], r["match_id"]))

    total_frames = sum(r["total_10hz_frames"] for r in results)
    total_alive = sum(r["alive_frames"] for r in results)

    manifest = {
        "pipeline_version": settings.pipeline_version,
        "config_hash": settings.config_hash(),
        "git_commit": _git_commit_short(),
        "physics_config": settings.physics_config_dict(),
        "total_matches": len(results),
        "total_10hz_frames": total_frames,
        "total_alive_frames": total_alive,
        "matches": [
            {
                "provider": r["provider"],
                "match_id": r["match_id"],
                "total_10hz_frames": r["total_10hz_frames"],
                "alive_frames": r["alive_frames"],
                "tracking_rows": r["tracking_rows"],
                "event_rows": r["event_rows"],
            }
            for r in results
        ],
    }

    quality_report = {
        "pipeline_version": settings.pipeline_version,
        "config_hash": settings.config_hash(),
        "total_matches": len(results),
        "total_alive_frames": total_alive,
        "matches": results,
    }

    (processed_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    (processed_dir / "quality_report.json").write_text(
        json.dumps(quality_report, indent=2), encoding="utf-8"
    )
    write_checksums(processed_dir)
    return manifest, quality_report


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Export standardized 10 Hz Parquet tracking data.")
    parser.add_argument(
        "--providers",
        nargs="+",
        default=["metrica", "skillcorner"],
        choices=["metrica", "skillcorner"],
    )
    parser.add_argument("--matches", nargs="+", default=None, help="Optional match ID allowlist.")
    parser.add_argument("--workers", type=int, default=2, help="Parallel worker processes.")
    parser.add_argument(
        "--overwrite", action="store_true", help="Overwrite existing Parquet files."
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    settings = DataOpsSettings()
    print(
        f"Exporting Phase 1 DataOps ({settings.pipeline_version}, "
        f"config_hash={settings.config_hash()}) -> {settings.processed_dir}",
        flush=True,
    )
    manifest, _ = run_export(
        settings=settings,
        providers=args.providers,
        match_filter=set(args.matches) if args.matches else None,
        workers=args.workers,
        overwrite=args.overwrite,
    )
    print(
        f"\n[DONE] Exported {manifest['total_matches']} matches | "
        f"alive_frames={manifest['total_alive_frames']:,} / "
        f"{manifest['total_10hz_frames']:,} total 10 Hz frames.",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
