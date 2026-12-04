"""End-to-end tests for ``ingest``, ``events``, and ``export`` using real kloppy fixtures."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from ml.common.integrity import verify_checksums
from ml.data_ops.config import DataOpsSettings
from ml.data_ops.events import (
    event_alignment_error,
    normalize_metrica_csv_events,
    normalize_metrica_json_events,
    normalize_skillcorner_events,
)
from ml.data_ops.export import process_match, run_export
from ml.data_ops.ingest import (
    load_metrica_csv,
    load_metrica_events_csv,
    load_skillcorner,
    load_skillcorner_events,
)


def test_end_to_end_synthetic_metrica_and_skillcorner_export(
    synthetic_metrica_dir: Path,
    synthetic_skillcorner_dir: Path,
    tmp_path: Path,
) -> None:
    settings = DataOpsSettings(data_dir=tmp_path)
    manifest, quality = run_export(
        settings=settings,
        providers=["metrica", "skillcorner"],
        workers=1,
        overwrite=True,
    )

    assert manifest["total_matches"] == 2
    assert manifest["total_alive_frames"] > 0
    assert verify_checksums(settings.processed_dir) == []

    for m_report in quality["matches"]:
        assert m_report["direction_agreement"] is True
        assert m_report["out_of_bounds_alive_pct"] == 0.0
        if m_report["event_alignment_median_m"] is not None:
            assert m_report["event_alignment_median_m"] < 5.0

    # Check Parquet tables & exact 100 ms grid spacing
    for provider, mid in (("metrica", "Sample_Game_1"), ("skillcorner", "999001")):
        mdir = settings.processed_dir / provider / mid
        frames = pd.read_parquet(mdir / "frames.parquet")
        trk = pd.read_parquet(mdir / "tracking.parquet")
        events = pd.read_parquet(mdir / "events.parquet")
        meta = json.loads((mdir / "meta.json").read_text(encoding="utf-8"))

        assert meta["direction_agreement"] is True
        assert len(events) > 0
        for _, p_grp in frames.groupby("period"):
            diffs = np.diff(p_grp["t_ms"].to_numpy())
            if len(diffs) > 0:
                assert np.all(diffs == 100)

        # Voronoi areas on alive frames sum to 7140 m^2
        alive_f = set(frames.loc[frames["alive"], "frame_idx"].to_numpy())
        assert len(alive_f) > 0
        alive_players = trk[(trk["team"] != "ball") & trk["frame_idx"].isin(alive_f)]
        per_frame_sum = alive_players.groupby("frame_idx")["voronoi_area_m2"].sum()
        np.testing.assert_allclose(per_frame_sum.to_numpy(), 7140.0, atol=1.0)

    # Re-running without overwrite exercises the fast skip path
    manifest2, _ = run_export(
        settings=settings,
        providers=["metrica", "skillcorner"],
        workers=1,
        overwrite=False,
    )
    assert manifest2["total_matches"] == 2


def test_direct_load_and_process_synthetic(
    synthetic_metrica_dir: Path,
    synthetic_skillcorner_dir: Path,
) -> None:
    settings = DataOpsSettings()
    m_raw = load_metrica_csv(synthetic_metrica_dir)
    m_ev = load_metrica_events_csv(synthetic_metrica_dir / "Sample_Game_1_RawEventsData.csv")
    _, m_frames, m_events, m_meta, _ = process_match(m_raw, settings, events_raw_df=m_ev)
    assert m_meta.home_attacks_positive_x_by_period == {1: True, 2: False}
    assert m_events["is_goal"].sum() == 1
    assert m_frames["possession_team"].notna().any()

    sc_raw = load_skillcorner(synthetic_skillcorner_dir)
    sc_ev = load_skillcorner_events(synthetic_skillcorner_dir / "999001_dynamic_events.csv")
    _, _, sc_events, sc_meta, _ = process_match(sc_raw, settings, events_raw_df=sc_ev)
    assert sc_meta.direction_agreement is True
    assert sc_events["is_goal"].sum() == 1


def test_normalize_metrica_json_events_schema() -> None:
    raw_ev = pd.DataFrame(
        {
            "event_id": ["e1", "e2", "e3"],
            "event_type": ["PASS", "SHOT", "BALL_OUT"],
            "period_id": [1, 1, 2],
            "timestamp": pd.to_timedelta([0.2, 0.5, 0.3], unit="s"),
            "end_timestamp": pd.to_timedelta([0.3, 0.6, 0.3], unit="s"),
            "team_id": ["FIFATMA", "FIFATMA", "FIFATMB"],
            "player_id": ["P1", "P2", "P3"],
            "coordinates_x": [0.5, 0.9, 0.4],
            "coordinates_y": [0.5, 0.5, 0.99],
            "end_coordinates_x": [0.6, 1.0, 0.4],
            "end_coordinates_y": [0.5, 0.5, 1.0],
            "set_piece_type": ["", "", ""],
            "result": ["COMPLETE", "GOAL", ""],
        }
    )
    frames = pd.DataFrame(
        {
            "frame_idx": [0, 1, 2, 3],
            "period": [1, 1, 2, 2],
            "t_ms": [200, 500, 300, 400],
        }
    )
    out = normalize_metrica_json_events(
        raw_ev,
        match_id="Sample_Game_3",
        home_team_id="FIFATMA",
        frames_df=frames,
        home_attacks_pos_x_by_period={1: True, 2: False},
    )
    assert list(out["type"]) == ["pass", "shot", "ball_out"]
    assert list(out["is_goal"]) == [False, True, False]
    assert list(out["team"]) == ["home", "home", "away"]
    assert list(out["frame_idx"]) == [0, 1, 2]


def test_normalize_skillcorner_events_missing_frame_start_not_mapped_to_sentinel() -> None:
    frames = pd.DataFrame(
        {
            "frame_idx": [0, 1, 2],
            "period": [1, 1, 1],
            "t_ms": [0, 100, 200],
            "source_frame": [100, -1, 102],
        }
    )
    tracking = pd.DataFrame(
        {
            "frame_idx": [0, 2],
            "entity_id": ["105", "105"],
            "team": ["home", "home"],
            "x": [-24.5, -24.0],
            "y": [-20.0, -20.0],
        }
    )
    raw_ev = pd.DataFrame(
        {
            "event_id": ["e1", "e_missing"],
            "period": [1, 1],
            "frame_start": [100, np.nan],
            "team_id": [1, 1],
            "player_id": [105, 105],
            "event_type": ["player_possession", "player_possession"],
            "event_subtype": ["", ""],
            "end_type": ["pass", "pass"],
            "x_start": [-24.5, -24.0],
            "y_start": [-20.0, -20.0],
            "x_end": [-20.0, -20.0],
            "y_end": [-15.0, -15.0],
            "lead_to_shot": [False, False],
            "lead_to_goal": [False, False],
            "xthreat": [0.02, 0.01],
        }
    )
    out, _, _ = normalize_skillcorner_events(
        raw_ev,
        match_id="999001",
        home_team_id="1",
        frames_df=frames,
        tracking_df=tracking,
        home_attacks_pos_x_by_period={1: True},
    )
    assert list(out["frame_idx"]) == [0, -1]
    assert list(out["t_ms"]) == [0, -1]


def test_normalize_metrica_csv_cumulative_period2_timestamps() -> None:
    """Cumulative Period 2 Start Time [s] must resolve via Start Frame onto period-relative t_ms."""
    frames = pd.DataFrame(
        {
            "frame_idx": [0, 1, 2, 3, 4],
            "period": [1, 1, 2, 2, 2],
            "t_ms": [100, 2850700, 100, 34660, 2949500],
            "source_frame": [3, 71268, 71271, 72135, 145006],
        }
    )
    raw_ev = pd.DataFrame(
        {
            "Team": ["Home", "Away"],
            "Type": ["PASS", "PASS"],
            "Subtype": ["", ""],
            "Period": [1, 2],
            "Start Frame": [3, 72135],
            "Start Time [s]": [0.12, 2885.40],
            "End Frame": [5, 72150],
            "End Time [s]": [0.20, 2886.00],
            "From": ["Player5", "Player12"],
            "To": ["Player6", "Player13"],
            "Start X": [0.50, 0.40],
            "Start Y": [0.50, 0.50],
            "End X": [0.55, 0.35],
            "End Y": [0.50, 0.50],
        }
    )
    out = normalize_metrica_csv_events(
        raw_ev,
        match_id="Sample_Game_1",
        frames_df=frames,
        home_attacks_pos_x_by_period={1: True, 2: False},
    )
    assert int(out.loc[0, "frame_idx"]) == 0
    assert int(out.loc[1, "frame_idx"]) == 3
    assert abs(int(out.loc[1, "t_ms"]) - 34660) <= 50

    # Ball at frame 3 (period 2, rotated 180 deg from x=-10.5 -> +10.5, y=0.0)
    tracking = pd.DataFrame(
        {
            "frame_idx": [0, 3],
            "entity_id": ["ball", "ball"],
            "team": ["ball", "ball"],
            "x": [0.0, 10.5],
            "y": [0.0, 0.0],
        }
    )
    assert event_alignment_error(out[out["period"] == 1], tracking, provider="metrica") < 1.0
    assert event_alignment_error(out[out["period"] == 2], tracking, provider="metrica") < 1.0


@pytest.mark.data
def test_real_metrica_limited_smoke() -> None:
    settings = DataOpsSettings()
    m1_dir = settings.raw_dir / "metrica" / "Sample_Game_1"
    if not m1_dir.exists():
        pytest.skip("Raw Metrica Sample_Game_1 not present in TACTICAL_DATA_DIR")
    raw = load_metrica_csv(m1_dir, limit=250)
    ev = load_metrica_events_csv(m1_dir / "Sample_Game_1_RawEventsData.csv")
    trk, frames, _, meta, qual = process_match(raw, settings, events_raw_df=ev)
    assert meta.direction_agreement is True
    assert len(frames) > 0 and len(trk) > 0
    assert qual["out_of_bounds_alive_pct"] < 5.0
