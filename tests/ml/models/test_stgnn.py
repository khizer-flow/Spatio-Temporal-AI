"""CPU unit tests for ``ml.models.stgnn``, ``dataset_cache``, and ``train`` (Chunk 3A)."""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
from torch_geometric.data import Batch

from ml.graphs.builder import build_frame_graph
from ml.graphs.targets import to_possession_relative_coords
from ml.models.dataset_cache import (
    CachedGraphDataset,
    build_match_graph_cache,
    collate_cached_graphs,
)
from ml.models.stgnn import (
    SpatialGNN,
    SpatioTemporalGNN,
    STGNNConfig,
    load_checkpoint,
    predict_xt,
    save_checkpoint,
)
from ml.models.train import TrainConfig, train_and_evaluate
from tests.ml.graphs.test_builder import _make_synthetic_frame_df


def _make_cached_synthetic_match(
    tmp_path: Path,
    match_id: str,
    provider: str = "skillcorner",
    seed: int = 42,
) -> Path:
    """Build and cache a compact 2-period synthetic match with a dead-ball gap and poss switch."""
    # P1: frames 0..7 (home, 100ms), gap, 8..15 (away, 100ms) -> 16 frames
    # P2: frames 16..23 (home, 100ms) -> 8 frames
    p1_t = list(range(0, 800, 100)) + list(range(5000, 5800, 100))
    p2_t = list(range(0, 800, 100))
    t_ms = p1_t + p2_t
    n_tot = len(t_ms)
    periods = [1] * len(p1_t) + [2] * len(p2_t)
    poss = ["home"] * 8 + ["away"] * 8 + ["home"] * 8

    frames_df = pd.DataFrame(
        {
            "frame_idx": np.arange(n_tot, dtype=np.int64),
            "period": periods,
            "t_ms": t_ms,
            "source_frame": np.arange(n_tot, dtype=np.int64),
            "alive": [True] * n_tot,
            "possession_team": poss,
            "possession_player_id": ["home_1"] * 8 + ["away_1"] * 8 + ["home_2"] * 8,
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
            "t_ms": [5600, 600],
            "team": ["away", "home"],
            "type": ["shot", "shot"],
            "is_goal": [False, True],
            "raw_type": ["shot", "shot"],
            "provider": [provider, provider],
            "x_start": [-38.0, 40.0],
            "y_start": [0.0, 1.0],
            "x_end": [-52.5, 52.5],
            "y_end": [0.0, 0.0],
        }
    )
    out_path = tmp_path / f"{match_id}.pt"
    return build_match_graph_cache(
        match_id=match_id,
        provider=provider,
        frames_df=frames_df,
        tracking_df=tracking_df,
        events_df=events_df,
        out_path=out_path,
    )


@pytest.mark.parametrize("conv_type", ["gatv2", "gine"])
def test_variable_node_forward_spatial_and_stgnn(conv_type: str) -> None:
    """Both SpatialGNN (gatv2 & gine) and SpatioTemporalGNN handle variable N_t & missing ball."""
    cfg = STGNNConfig(hidden_dim=32, num_gnn_layers=2, num_heads=4, conv_type=conv_type)
    spatial = SpatialGNN(cfg).eval()
    stgnn = SpatioTemporalGNN(cfg).eval()

    g1 = build_frame_graph(
        _make_synthetic_frame_df(n_home=11, n_away=11, include_ball=True, seed=1),
        possession_team="home",
    )
    g2 = build_frame_graph(
        _make_synthetic_frame_df(n_home=7, n_away=6, include_ball=False, seed=2),
        possession_team="away",
    )
    g3 = build_frame_graph(
        _make_synthetic_frame_df(n_home=2, n_away=1, include_ball=True, seed=3),
        possession_team="home",
    )

    batch = Batch.from_data_list([g1, g2, g3])
    with torch.no_grad():
        out_sp = spatial(batch)
        out_st = stgnn([batch, batch, batch])
        out_single = stgnn(g1)

    assert out_sp.shape == (3,) and torch.isfinite(out_sp).all()
    assert out_st.shape == (3,) and torch.isfinite(out_st).all()
    assert out_single.shape == (1,) and torch.isfinite(out_single).all()


def test_180_degree_rotational_invariance_of_model_outputs() -> None:
    """Rotating coordinates/velocities 180 deg & swapping teams yields identical model outputs."""
    cfg = STGNNConfig(hidden_dim=32, num_gnn_layers=2, conv_type="gatv2")
    spatial = SpatialGNN(cfg).eval()
    stgnn = SpatioTemporalGNN(cfg).eval()

    df_home = _make_synthetic_frame_df(n_home=11, n_away=11, include_ball=True, seed=55)
    df_away = df_home.copy()
    for col in ("x", "y", "vx", "vy", "ax", "ay"):
        df_away[col] = -df_away[col]
    df_away["team"] = df_home["team"].map({"home": "away", "away": "home", "ball": "ball"})

    g_home = build_frame_graph(df_home, possession_team="home", possession_player_id="home_3")
    g_away = build_frame_graph(df_away, possession_team="away", possession_player_id="home_3")

    p_sp_home = predict_xt(spatial, g_home)
    p_sp_away = predict_xt(spatial, g_away)
    assert p_sp_home == pytest.approx(p_sp_away, abs=1e-5)

    p_st_home = predict_xt(stgnn, [g_home, g_home, g_home])
    p_st_away = predict_xt(stgnn, [g_away, g_away, g_away])
    assert p_st_home == pytest.approx(p_st_away, abs=1e-5)


def test_coordinate_gradient_flow_for_counterfactuals() -> None:
    """Node feature gradients must flow cleanly back to input node features (Phase 4 readiness)."""
    cfg = STGNNConfig(hidden_dim=32, num_gnn_layers=2, conv_type="gatv2")
    model = SpatioTemporalGNN(cfg).eval()

    g = build_frame_graph(
        _make_synthetic_frame_df(n_home=11, n_away=11, include_ball=True, seed=9),
        possession_team="home",
    )
    g_t1 = g.clone()
    g_t2 = g.clone()
    g_t2.x = g_t2.x.clone().detach().requires_grad_(True)

    logit = model([g_t1, g_t2])
    logit.backward()

    assert g_t2.x.grad is not None
    assert torch.isfinite(g_t2.x.grad).all()
    assert float(g_t2.x.grad[:, :2].abs().sum()) > 0.0


def test_graph_cache_dataset_and_boundary_safety(tmp_path: Path) -> None:
    """CachedGraphDataset preserves eval row parity and never leaks across period/gap/poss."""
    s1 = _make_cached_synthetic_match(tmp_path, "M1", provider="metrica", seed=10)
    s2 = _make_cached_synthetic_match(tmp_path, "M2", provider="skillcorner", seed=40)

    ds = CachedGraphDataset([s1, s2], window_length=5, step_gap=2, stride=1)
    assert len(ds) == 48  # 24 + 24 exact EvalFrameContract parity
    eval_df = ds.eval_dataframe()
    assert len(eval_df) == 48
    assert list(eval_df["match_id"].unique()) == ["M1", "M2"]

    # Verify zero cross-period, cross-gap, or cross-possession contamination in sample indices
    for s_idx, seq, _ in ds.samples:
        shard = ds.shards[s_idx]
        periods = shard["period"].numpy()
        poss = shard["poss_code"].numpy()
        t_ms = shard["t_ms"].numpy()
        assert len({int(periods[p]) for p in seq}) == 1
        assert len({int(poss[p]) for p in seq}) == 1
        for a, b in zip(seq[:-1], seq[1:], strict=True):
            assert 0 <= int(t_ms[b] - t_ms[a]) <= 250

    seq_batch, y_batch = collate_cached_graphs([ds[0], ds[10], ds[30]])
    assert isinstance(seq_batch, list) and len(seq_batch) == 5
    assert seq_batch[0].num_graphs == 3
    assert y_batch.shape == (3,)


def test_cpu_train_smoke_checkpoint_roundtrip_and_test_lock(tmp_path: Path) -> None:
    """1-epoch CPU smoke train, checkpoint reload parity, and strict test-lock verification."""
    tr_shard = _make_cached_synthetic_match(tmp_path, "TR1", provider="skillcorner", seed=1)
    va_shard = _make_cached_synthetic_match(tmp_path, "VA1", provider="metrica", seed=2)
    te_shard = _make_cached_synthetic_match(tmp_path, "TE1", provider="skillcorner", seed=3)

    tr_ds = CachedGraphDataset([tr_shard], window_length=4, step_gap=2, stride=2)
    va_ds = CachedGraphDataset([va_shard], window_length=4, step_gap=2, stride=1)
    te_ds = CachedGraphDataset([te_shard], window_length=4, step_gap=2, stride=1)

    out_dir = tmp_path / "artifacts"
    t_cfg = TrainConfig(
        model_type="stgnn",
        window_length=4,
        step_gap=2,
        batch_size=8,
        epochs=1,
        device="cpu",
        use_amp=False,
        eval_test=False,
    )
    m_cfg = STGNNConfig(hidden_dim=16, num_gnn_layers=2, num_heads=4, temporal_hidden_dim=16)

    summary = train_and_evaluate(tr_ds, va_ds, t_cfg, m_cfg, out_dir, test_ds=te_ds)
    assert summary["test"] is None
    assert not (out_dir / "test_predictions_stgnn.parquet").exists()
    assert (out_dir / "val_predictions_stgnn.parquet").exists()

    ckpt_path = Path(summary["checkpoint_path"])
    assert ckpt_path.exists()
    reloaded, _, _ = load_checkpoint(ckpt_path, device="cpu")
    seq0, _ = va_ds[0]
    p1 = predict_xt(reloaded, seq0, device="cpu")
    # Save/reload again via explicit save_checkpoint helper
    ckpt2 = save_checkpoint(tmp_path / "copy.pt", reloaded, m_cfg, "stgnn")
    reloaded2, _, _ = load_checkpoint(ckpt2, device="cpu")
    p2 = predict_xt(reloaded2, seq0, device="cpu")
    assert p1 == pytest.approx(p2, abs=1e-7)
    # Keep to_possession_relative_coords import exercised
    rx, ry = to_possession_relative_coords(10.0, -5.0, "away")
    assert float(rx) == pytest.approx(-10.0) and float(ry) == pytest.approx(5.0)


def test_single_query_cpu_inference_latency_under_50ms() -> None:
    """Single-query CPU inference for SpatialGNN (T=1) and ST-GNN (T=10) must be < 50 ms."""
    cfg = STGNNConfig(hidden_dim=64, num_gnn_layers=3, num_heads=4, temporal_hidden_dim=64)
    spatial = SpatialGNN(cfg).eval()
    stgnn = SpatioTemporalGNN(cfg).eval()

    g = build_frame_graph(
        _make_synthetic_frame_df(n_home=11, n_away=11, include_ball=True, seed=77),
        possession_team="home",
    )
    seq = [g.clone() for _ in range(10)]

    for _ in range(5):
        predict_xt(spatial, g, device="cpu")
        predict_xt(stgnn, seq, device="cpu")

    sp_ms: list[float] = []
    st_ms: list[float] = []
    for _ in range(30):
        t0 = time.perf_counter()
        predict_xt(spatial, g, device="cpu")
        sp_ms.append((time.perf_counter() - t0) * 1000.0)

        t1 = time.perf_counter()
        predict_xt(stgnn, seq, device="cpu")
        st_ms.append((time.perf_counter() - t1) * 1000.0)

    assert float(np.median(sp_ms)) < 50.0
    assert float(np.median(st_ms)) < 50.0
