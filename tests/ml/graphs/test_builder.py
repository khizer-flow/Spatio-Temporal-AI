"""Unit tests for ``ml.graphs.builder`` (variable-node dynamic pitch graphs & lazy windows)."""

from __future__ import annotations

import time

import numpy as np
import pandas as pd
import pytest
import torch
from torch_geometric.loader import DataLoader

from ml.data_ops.config import DataOpsSettings
from ml.graphs.builder import (
    EDGE_FEATURE_DIM,
    EDGE_FEATURE_NAMES,
    NODE_FEATURE_DIM,
    NODE_FEATURE_NAMES,
    GraphBuilderConfig,
    MatchFrameStore,
    TemporalWindowDataset,
    build_frame_graph,
    build_frame_graph_from_arrays,
    collate_temporal_windows,
)


def _make_synthetic_frame_df(
    n_home: int = 11,
    n_away: int = 11,
    include_ball: bool = True,
    seed: int = 42,
    frame_idx: int = 0,
    collinear: bool = False,
) -> pd.DataFrame:
    """Create a realistic synthetic tracking frame without zero-padding."""
    rng = np.random.default_rng(seed)
    rows: list[dict[str, object]] = []

    if include_ball:
        rows.append(
            {
                "frame_idx": frame_idx,
                "entity_id": "ball",
                "team": "ball",
                "is_gk": False,
                "x": 12.0 if not collinear else 0.0,
                "y": -4.0 if not collinear else 0.0,
                "vx": 3.5,
                "vy": 1.2,
                "ax": 0.5,
                "ay": -0.3,
                "is_detected": True,
                "was_interpolated": False,
                "voronoi_area_m2": np.nan,  # matches Parquet schema where ball Voronoi is NaN
            }
        )

    for side, count in (("home", n_home), ("away", n_away)):
        for i in range(count):
            if collinear:
                px = -40.0 + 3.5 * (i + (0 if side == "home" else n_home))
                py = 0.0
            else:
                px = float(rng.uniform(-48.0, 48.0))
                py = float(rng.uniform(-30.0, 30.0))
            rows.append(
                {
                    "frame_idx": frame_idx,
                    "entity_id": f"{side}_{i}",
                    "team": side,
                    "is_gk": i == 0,
                    "x": px,
                    "y": py,
                    "vx": float(rng.uniform(-6.0, 6.0)),
                    "vy": float(rng.uniform(-4.0, 4.0)),
                    "ax": float(rng.uniform(-2.0, 2.0)),
                    "ay": float(rng.uniform(-2.0, 2.0)),
                    "is_detected": (i % 5 != 0),
                    "was_interpolated": (i % 5 == 0),
                    "voronoi_area_m2": float(rng.uniform(150.0, 500.0)),
                }
            )
    return pd.DataFrame(rows)


def test_feature_schema_has_no_home_away_flags() -> None:
    """Node features must use canonical possession-relative roles, never raw is_home/is_away."""
    assert "is_home" not in NODE_FEATURE_NAMES
    assert "is_away" not in NODE_FEATURE_NAMES
    for required in (
        "is_attacking_team",
        "is_defending_team",
        "is_ball",
        "is_goalkeeper",
        "is_ball_carrier",
        "is_detected",
        "was_interpolated",
    ):
        assert required in NODE_FEATURE_NAMES
    assert len(NODE_FEATURE_NAMES) == NODE_FEATURE_DIM == 22
    assert len(EDGE_FEATURE_NAMES) == EDGE_FEATURE_DIM == 11


@pytest.mark.parametrize(
    ("n_home", "n_away", "include_ball", "collinear"),
    [
        (11, 11, True, False),
        (8, 7, True, False),
        (2, 1, False, False),
        (11, 11, False, False),
        (6, 6, True, True),
    ],
)
def test_variable_node_counts_and_edge_fallbacks(
    n_home: int, n_away: int, include_ball: bool, collinear: bool
) -> None:
    """Native variable N_t active nodes without zero-padding, including <4 and collinear Qhull fallback."""
    df = _make_synthetic_frame_df(
        n_home=n_home, n_away=n_away, include_ball=include_ball, collinear=collinear
    )
    expected_n = n_home + n_away + (1 if include_ball else 0)
    g = build_frame_graph(df, possession_team="home", target_y=1.0)

    assert g.num_nodes == expected_n
    assert g.x.shape == (expected_n, NODE_FEATURE_DIM)
    assert g.edge_index.ndim == 2 and g.edge_index.shape[0] == 2
    assert g.edge_attr.shape == (g.edge_index.shape[1], EDGE_FEATURE_DIM)
    assert g.edge_index.shape[1] > 0
    assert torch.isfinite(g.x).all()
    assert torch.isfinite(g.edge_attr).all()
    assert int(g.ball_mask.sum()) == (1 if include_ball else 0)
    assert int(g.attacking_mask.sum()) == n_home
    assert int(g.carrier_mask.sum()) == (1 if include_ball and n_home > 0 else 0)
    assert g.y.shape == (1,) and float(g.y[0]) == pytest.approx(1.0)


def test_exact_180_degree_rotational_invariance() -> None:
    """Rotating (x, y, vx, vy, ax, ay) by 180 deg and swapping home<->away yields identical features."""
    df_home = _make_synthetic_frame_df(n_home=11, n_away=11, include_ball=True, seed=123)
    df_away = df_home.copy()
    for col in ("x", "y", "vx", "vy", "ax", "ay"):
        df_away[col] = -df_away[col]
    df_away["team"] = df_home["team"].map({"home": "away", "away": "home", "ball": "ball"})

    g_home = build_frame_graph(df_home, possession_team="home", possession_player_id="home_4")
    g_away = build_frame_graph(df_away, possession_team="away", possession_player_id="home_4")

    assert torch.equal(g_home.edge_index, g_away.edge_index)
    torch.testing.assert_close(g_home.x, g_away.x, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(g_home.edge_attr, g_away.edge_attr, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(g_home.pos, g_away.pos, atol=1e-5, rtol=1e-5)


def test_counterfactual_perturbation_and_voronoi_recompute() -> None:
    """Perturbing a defender smoothly updates post-rotation edge features & Voronoi in memory."""
    df = _make_synthetic_frame_df(n_home=11, n_away=11, include_ball=True, seed=7)
    cfg = GraphBuilderConfig(recompute_voronoi=True)

    g_orig = build_frame_graph(
        df, possession_team="home", possession_player_id="home_2", config=cfg
    )

    df_pert = df.copy()
    away_idx = df_pert[df_pert["team"] == "away"].index[2]
    df_pert.loc[away_idx, "x"] = float(df_pert.loc[away_idx, "x"]) + 2.0
    df_pert.loc[away_idx, "y"] = float(df_pert.loc[away_idx, "y"]) - 1.5
    g_pert = build_frame_graph(
        df_pert, possession_team="home", possession_player_id="home_2", config=cfg
    )

    vor_col = NODE_FEATURE_NAMES.index("voronoi_area_norm")
    assert not torch.allclose(g_orig.x[:, vor_col], g_pert.x[:, vor_col])
    # Sum of player Voronoi normalized areas equals 1.0 (7140 / 7140)
    player_mask = ~g_pert.ball_mask
    assert float(g_pert.x[player_mask, vor_col].sum()) == pytest.approx(1.0, abs=1e-3)


def _make_synthetic_match_store(match_id: str, seed: int) -> MatchFrameStore:
    """Create a 2-period synthetic match with a dead-ball gap in Period 1."""
    # Period 1: frames 0..9 (100ms), gap, 10..19 (100ms) -> 20 frames
    # Period 2: frames 20..31 (100ms) -> 12 frames
    p1_t = list(range(0, 1000, 100)) + list(range(5000, 6000, 100))
    p2_t = list(range(0, 1200, 100))
    n_tot = len(p1_t) + len(p2_t)
    periods = [1] * len(p1_t) + [2] * len(p2_t)
    t_ms = p1_t + p2_t

    frames_df = pd.DataFrame(
        {
            "frame_idx": np.arange(n_tot, dtype=np.int64),
            "period": periods,
            "t_ms": t_ms,
            "source_frame": np.arange(n_tot, dtype=np.int64),
            "alive": [True] * n_tot,
            "possession_team": ["home"] * 10 + ["away"] * 10 + ["home"] * len(p2_t),
            "possession_player_id": ["home_1"] * 10 + ["away_1"] * 10 + ["home_2"] * len(p2_t),
            "ball_is_detected": [True] * n_tot,
            "n_players_valid": [22] * n_tot,
        }
    )
    trk_list = [
        _make_synthetic_frame_df(
            n_home=11, n_away=11, include_ball=True, seed=seed + f, frame_idx=f
        )
        for f in range(n_tot)
    ]
    tracking_df = pd.concat(trk_list, ignore_index=True)
    events_df = pd.DataFrame(
        {
            "period": [1, 2],
            "t_ms": [5800, 1000],
            "team": ["away", "home"],
            "type": ["shot", "shot"],
            "is_goal": [False, True],
            "raw_type": ["shot", "shot"],
            "provider": ["skillcorner", "skillcorner"],
            "x_start": [40.0, 42.0],
            "y_start": [2.0, -1.0],
            "x_end": [52.5, 52.5],
            "y_end": [0.0, 0.0],
        }
    )
    return MatchFrameStore.from_dataframes(match_id, frames_df, tracking_df, events_df)


def test_lazy_temporal_window_dataset_and_collaton() -> None:
    """Windows must never cross period, match, or temporal gap boundaries and must honor stride."""
    s1 = _make_synthetic_match_store("M1", seed=10)
    s2 = _make_synthetic_match_store("M2", seed=99)

    ds = TemporalWindowDataset(
        [s1, s2],
        window_length=5,
        stride=3,
        max_step_gap_ms=100,
        window_rotation_mode="anchor",
    )
    # Per store:
    # P1 seg1 (10 frames) -> 6 valid anchors -> stride 3 => 2 windows
    # P1 seg2 (10 frames) -> 6 valid anchors -> stride 3 => 2 windows
    # P2 (12 frames)      -> 8 valid anchors -> stride 3 => 3 windows
    # Total per store = 7 => 14 across 2 stores
    assert len(ds) == 14

    for idx in range(len(ds)):
        entry = ds.windows[idx]
        f_list = entry.frame_indices
        assert len(f_list) == 5
        # Strictly consecutive 100ms frames within same period
        assert list(f_list) == list(range(f_list[0], f_list[0] + 5))
        sample = ds[idx]
        assert len(sample["graphs"]) == 5
        assert all(g.period == entry.period for g in sample["graphs"])
        assert all(g.match_id == entry.match_id for g in sample["graphs"])
        # Anchor-mode rotation: attacking mask is identical across all steps in window
        att0 = sample["graphs"][0].attacking_mask
        assert all(torch.equal(g.attacking_mask, att0) for g in sample["graphs"])

    batch = collate_temporal_windows([ds[0], ds[1], ds[7]])
    assert len(batch["batches"]) == 5
    assert batch["y_shot"].shape == (3,)
    assert batch["y_goal"].shape == (3,)
    assert batch["batches"][0].num_graphs == 3
    assert batch["batches"][0].x.shape[1] == NODE_FEATURE_DIM
    assert batch["batches"][0].edge_attr.shape[1] == EDGE_FEATURE_DIM


def test_pyg_dataloader_variable_node_batching() -> None:
    """PyG DataLoader batches variable-N_t graphs cleanly."""
    g1 = build_frame_graph(
        _make_synthetic_frame_df(n_home=6, n_away=5, include_ball=True, seed=1),
        possession_team="home",
        target_y=0.0,
        frame_idx=1,
        period=1,
        t_ms=100,
        match_id="m1",
    )
    g2 = build_frame_graph(
        _make_synthetic_frame_df(n_home=9, n_away=8, include_ball=True, seed=2),
        possession_team="away",
        target_y=1.0,
        frame_idx=2,
        period=1,
        t_ms=200,
        match_id="m1",
    )
    g3 = build_frame_graph(
        _make_synthetic_frame_df(n_home=11, n_away=11, include_ball=True, seed=3),
        possession_team="home",
        target_y=0.0,
        frame_idx=3,
        period=2,
        t_ms=300,
        match_id="m2",
    )

    loader = DataLoader([g1, g2, g3], batch_size=3, shuffle=False)
    batch = next(iter(loader))
    assert batch.num_graphs == 3
    assert batch.x.shape == (12 + 18 + 23, NODE_FEATURE_DIM)
    assert batch.edge_attr.shape[1] == EDGE_FEATURE_DIM
    assert int(batch.edge_index.max()) < batch.x.shape[0]
    assert batch.y.shape == (3,)


def test_single_frame_latency_under_5ms() -> None:
    """Pure array and DataFrame frame graph builds must run in < 5.0 ms median."""
    df = _make_synthetic_frame_df(n_home=11, n_away=11, include_ball=True, seed=42)
    x = df["x"].to_numpy(dtype=np.float64)
    y = df["y"].to_numpy(dtype=np.float64)
    vx = df["vx"].to_numpy(dtype=np.float64)
    vy = df["vy"].to_numpy(dtype=np.float64)
    ax = df["ax"].to_numpy(dtype=np.float64)
    ay = df["ay"].to_numpy(dtype=np.float64)
    team = df["team"].to_numpy()
    is_gk = df["is_gk"].to_numpy(dtype=bool)
    is_det = df["is_detected"].to_numpy(dtype=bool)
    was_interp = df["was_interpolated"].to_numpy(dtype=bool)
    vor = df["voronoi_area_m2"].to_numpy(dtype=np.float64)
    eid = df["entity_id"].to_numpy()

    for _ in range(10):
        build_frame_graph_from_arrays(
            x=x,
            y=y,
            vx=vx,
            vy=vy,
            ax=ax,
            ay=ay,
            team=team,
            is_gk=is_gk,
            is_detected=is_det,
            was_interpolated=was_interp,
            voronoi_area_m2=vor,
            entity_id=eid,
            possession_team="home",
        )
        build_frame_graph(df, possession_team="home")

    arr_times_ms: list[float] = []
    df_times_ms: list[float] = []
    for _ in range(100):
        t0 = time.perf_counter()
        build_frame_graph_from_arrays(
            x=x,
            y=y,
            vx=vx,
            vy=vy,
            ax=ax,
            ay=ay,
            team=team,
            is_gk=is_gk,
            is_detected=is_det,
            was_interpolated=was_interp,
            voronoi_area_m2=vor,
            entity_id=eid,
            possession_team="home",
        )
        arr_times_ms.append((time.perf_counter() - t0) * 1000.0)

        t1 = time.perf_counter()
        build_frame_graph(df, possession_team="home")
        df_times_ms.append((time.perf_counter() - t1) * 1000.0)

    assert float(np.median(arr_times_ms)) < 5.0
    assert float(np.median(df_times_ms)) < 5.0


@pytest.mark.data
def test_real_processed_parquet_smoke_metrica_and_skillcorner() -> None:
    """Smoke test graph building & lazy windows on real Metrica + SkillCorner Parquet shards."""
    settings = DataOpsSettings()
    metrica_dir = settings.processed_dir / "metrica" / "Sample_Game_1"
    sc_dir = settings.processed_dir / "skillcorner" / "2017461"
    if not (metrica_dir.exists() and sc_dir.exists()):
        pytest.skip("Processed v1 Parquet files not present locally.")

    for mdir in (metrica_dir, sc_dir):
        store = MatchFrameStore.from_match_dir(mdir)
        ds = TemporalWindowDataset([store], window_length=10, stride=50)
        assert len(ds) > 0
        sample = ds[0]
        g_anchor = sample["graphs"][-1]
        assert g_anchor.x.shape[1] == NODE_FEATURE_DIM
        assert g_anchor.edge_attr.shape[1] == EDGE_FEATURE_DIM
        assert torch.isfinite(g_anchor.x).all()
        assert torch.isfinite(g_anchor.edge_attr).all()
        # Both Metrica (empty possession_player_id) and SkillCorner must resolve 1 ball carrier
        assert int(g_anchor.carrier_mask.sum()) == 1
