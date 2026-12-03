"""Pytest fixtures producing minimal real-format Metrica and SkillCorner files in ``tmp_path``."""

from __future__ import annotations

import json
from pathlib import Path

import pytest


@pytest.fixture()
def synthetic_metrica_dir(tmp_path: Path) -> Path:
    """Create a tiny valid Metrica CSV match (2 periods, 50 frames @ 25 Hz, 22 players + ball)."""
    game_dir = tmp_path / "raw" / "metrica" / "Sample_Game_1"
    game_dir.mkdir(parents=True)

    home_nums = list(range(1, 12))
    away_nums = list(range(12, 23))

    def _build_csv(side: str, nums: list[int], is_home: bool) -> str:
        row0 = ["", "", ""]
        row1 = ["", "", ""]
        row2 = ["Period", "Frame", "Time [s]"]
        for num in nums:
            row0.extend([side, ""])
            row1.extend([str(num), ""])
            row2.extend([f"Player{num}", ""])
        row0.extend(["", ""])
        row1.extend(["", ""])
        row2.extend(["Ball", ""])

        lines = [",".join(row0), ",".join(row1), ",".join(row2)]
        frame_counter = 1
        for period in (1, 2):
            # Period 1: home on left (attacks +x); Period 2: home on right (attacks -x)
            home_left = period == 1
            for step in range(25):
                t_s = round((step + 1) * 0.04, 2)
                vals = [str(period), str(frame_counter), f"{t_s:.2f}"]
                for idx, _ in enumerate(nums):
                    if is_home:
                        base_u = 0.05 + idx * 0.035 if home_left else 0.95 - idx * 0.035
                    else:
                        base_u = 0.95 - idx * 0.035 if home_left else 0.05 + idx * 0.035
                    u = base_u + (0.001 * step if home_left else -0.001 * step)
                    v = 0.15 + (idx % 5) * 0.16
                    vals.extend([f"{u:.5f}", f"{v:.5f}"])
                bu = 0.50 + 0.002 * step
                bv = 0.35
                vals.extend([f"{bu:.5f}", f"{bv:.5f}"])
                lines.append(",".join(vals))
                frame_counter += 1
        return "\n".join(lines) + "\n"

    (game_dir / "Sample_Game_1_RawTrackingData_Home_Team.csv").write_text(
        _build_csv("Home", home_nums, is_home=True), encoding="utf-8"
    )
    (game_dir / "Sample_Game_1_RawTrackingData_Away_Team.csv").write_text(
        _build_csv("Away", away_nums, is_home=False), encoding="utf-8"
    )

    events_lines = [
        "Team,Type,Subtype,Period,Start Frame,Start Time [s],End Frame,End Time [s],From,To,Start X,Start Y,End X,End Y",
        "Home,SET PIECE,KICK OFF,1,5,0.20,5,0.20,Player5,,0.51,0.35,0.51,0.35",
        "Home,PASS,,1,10,0.40,12,0.48,Player5,Player6,0.52,0.35,0.55,0.33",
        "Home,SHOT,ON TARGET-GOAL,1,15,0.60,16,0.64,Player6,,0.53,0.35,0.99,0.35",
        "Away,BALL OUT,,1,18,0.72,19,0.76,Player12,,0.54,0.35,0.54,0.99",
        "Away,SET PIECE,THROW IN,1,22,0.88,22,0.88,Player12,,0.54,0.35,0.54,0.35",
        "Away,PASS,,2,35,0.40,37,0.48,Player12,Player13,0.52,0.35,0.48,0.35",
    ]
    (game_dir / "Sample_Game_1_RawEventsData.csv").write_text(
        "\n".join(events_lines) + "\n", encoding="utf-8"
    )
    return game_dir


@pytest.fixture()
def synthetic_skillcorner_dir(tmp_path: Path) -> Path:
    """Create a tiny valid SkillCorner match (2 periods, 50 frames @ 10 Hz, 22 players + ball)."""
    match_id = "999001"
    match_dir = tmp_path / "raw" / "skillcorner" / "matches" / match_id
    match_dir.mkdir(parents=True)

    players = []
    for i in range(11):
        players.append(
            {
                "id": 100 + i,
                "team_id": 1,
                "number": i + 1,
                "first_name": f"H{i}",
                "last_name": "Home",
                "short_name": f"H. Home{i}",
                "trackable_object": 1000 + i,
                "start_time": "00:00:00",
                "end_time": None,
                "player_role": {
                    "id": 0 if i == 0 else 10,
                    "acronym": "GK" if i == 0 else "CM",
                    "name": "Goalkeeper" if i == 0 else "Midfielder",
                    "position_group": "Goalkeeper" if i == 0 else "Midfield",
                },
            }
        )
    for i in range(11):
        players.append(
            {
                "id": 200 + i,
                "team_id": 2,
                "number": i + 1,
                "first_name": f"A{i}",
                "last_name": "Away",
                "short_name": f"A. Away{i}",
                "trackable_object": 2000 + i,
                "start_time": "00:00:00",
                "end_time": None,
                "player_role": {
                    "id": 0 if i == 0 else 10,
                    "acronym": "GK" if i == 0 else "CM",
                    "name": "Goalkeeper" if i == 0 else "Midfielder",
                    "position_group": "Goalkeeper" if i == 0 else "Midfield",
                },
            }
        )

    match_meta = {
        "id": int(match_id),
        "date_time": "2025-01-01T00:00:00Z",
        "home_team_score": 1,
        "away_team_score": 1,
        "stadium": {"id": 1, "name": "Test Stadium"},
        "pitch_length": 105,
        "pitch_width": 68,
        "home_team": {"id": 1, "name": "Home FC", "short_name": "HOM"},
        "away_team": {"id": 2, "name": "Away FC", "short_name": "AWY"},
        "home_team_coach": {"id": 10, "first_name": "H", "last_name": "Coach"},
        "away_team_coach": {"id": 20, "first_name": "A", "last_name": "Coach"},
        "home_team_side": ["left_to_right", "right_to_left"],
        "match_periods": [
            {"period": 1, "start_frame": 100, "end_frame": 124},
            {"period": 2, "start_frame": 200, "end_frame": 224},
        ],
        "referees": [],
        "ball": {"trackable_object": 55},
        "players": players,
    }
    (match_dir / f"{match_id}_match.json").write_text(
        json.dumps(match_meta, indent=2), encoding="utf-8"
    )

    jsonl_lines: list[str] = []
    for period, start_frame in ((1, 100), (2, 200)):
        home_left = period == 1
        for step in range(25):
            fid = start_frame + step
            sec = step * 0.1
            ts = f"00:00:{sec:05.2f}" if period == 1 else f"00:45:{sec:05.2f}"
            pdata = []
            for i in range(11):
                hx = (-45.0 + i * 4.0) if home_left else (45.0 - i * 4.0)
                hy = -20.0 + (i % 5) * 10.0
                pdata.append(
                    {"player_id": 100 + i, "x": hx + 0.1 * step, "y": hy, "is_detected": True}
                )
            for i in range(11):
                ax = (45.0 - i * 4.0) if home_left else (-45.0 + i * 4.0)
                ay = -20.0 + (i % 5) * 10.0
                pdata.append(
                    {"player_id": 200 + i, "x": ax - 0.1 * step, "y": ay, "is_detected": True}
                )
            rec = {
                "frame": fid,
                "timestamp": ts,
                "period": period,
                "ball_data": {"x": 0.1 * step, "y": 0.0, "z": 0.1, "is_detected": True},
                "possession": {
                    "player_id": 105 if period == 1 else 205,
                    "group": "home team" if period == 1 else "away team",
                },
                "player_data": pdata,
            }
            jsonl_lines.append(json.dumps(rec))

    (match_dir / f"{match_id}_tracking_extrapolated.jsonl").write_text(
        "\n".join(jsonl_lines) + "\n", encoding="utf-8"
    )

    # Dynamic events CSV with coordinates matching tracked player 105 (period 1) and 205 (period 2)
    ev_lines = [
        "event_id,period,frame_start,frame_end,team_id,player_id,event_type,event_subtype,end_type,x_start,y_start,x_end,y_end,lead_to_shot,lead_to_goal,xthreat",
        "e1,1,105,108,1,105,player_possession,,pass,-24.5,-20.0,-20.0,-15.0,True,False,0.02",
        "e2,2,205,208,2,205,player_possession,,shot,-25.5,-20.0,-40.0,0.0,True,True,0.18",
    ]
    (match_dir / f"{match_id}_dynamic_events.csv").write_text(
        "\n".join(ev_lines) + "\n", encoding="utf-8"
    )
    return match_dir
