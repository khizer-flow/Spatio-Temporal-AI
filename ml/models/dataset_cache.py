"""Compact CSR graph shard pre-caching and dataset loader for ST-GNN training (`WP-04`).

Pre-computes variable-node pitch graphs (including SciPy Delaunay edges and Voronoi
geometry) once per match into compact ``.pt`` CSR shards (``float16`` features,
``int16`` edge indices) so cloud GPUs never bottleneck on CPU triangulation per epoch.
"""

from __future__ import annotations

from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset
from torch_geometric.data import Batch, Data

from ml.evaluation.metrics import EVAL_ID_COLUMNS, EvalFrameContract, filter_eval_frames
from ml.graphs.builder import (
    EDGE_FEATURE_DIM,
    NODE_FEATURE_DIM,
    GraphBuilderConfig,
    MatchFrameStore,
)
from ml.graphs.targets import TargetConfig


def build_match_graph_cache(
    *,
    match_id: str,
    provider: str,
    frames_df: pd.DataFrame,
    tracking_df: pd.DataFrame,
    events_df: pd.DataFrame,
    out_path: Path,
    graph_config: GraphBuilderConfig | None = None,
    target_config: TargetConfig | None = None,
    contract: EvalFrameContract | None = None,
) -> Path:
    """Pre-compute and save one match's canonical active graphs into a CSR ``.pt`` shard."""
    g_cfg = graph_config or GraphBuilderConfig()
    t_cfg = target_config or TargetConfig()
    e_cfg = contract or EvalFrameContract(stride=1)

    store = MatchFrameStore.from_dataframes(
        match_id=match_id,
        frames_df=frames_df,
        tracking_df=tracking_df,
        events_df=events_df,
        target_config=t_cfg,
    )
    tgt = store.targets_df.copy()
    tgt["match_id"] = str(match_id)
    tgt["provider"] = str(provider)
    eval_df = filter_eval_frames(tgt, contract=e_cfg.model_copy(update={"stride": 1}))

    if eval_df.empty:
        raise ValueError(f"Match {match_id!r} produced 0 valid evaluation frames.")

    pid_lookup: dict[int, str | None] = {}
    for row in store.frame_meta.itertuples(index=False):
        pid_lookup[int(row.frame_idx)] = (
            str(row.possession_player_id) if pd.notna(row.possession_player_id) else None
        )

    x_parts: list[torch.Tensor] = []
    ei_parts: list[torch.Tensor] = []
    ea_parts: list[torch.Tensor] = []
    bm_parts: list[torch.Tensor] = []
    cm_parts: list[torch.Tensor] = []

    n_frames = len(eval_df)
    node_ptr = np.zeros(n_frames + 1, dtype=np.int64)
    edge_ptr = np.zeros(n_frames + 1, dtype=np.int64)

    for idx, row in enumerate(eval_df.itertuples(index=False)):
        fidx = int(row.frame_idx)
        g = store.build_graph_for_frame(
            fidx,
            possession_team=str(row.possession_team),
            possession_player_id=pid_lookup.get(fidx),
            config=g_cfg,
            period=int(row.period),
            t_ms=int(row.t_ms),
        )
        x_parts.append(g.x.to(torch.float16))
        ei_parts.append(g.edge_index.to(torch.int16))
        ea_parts.append(g.edge_attr.to(torch.float16))
        bm_parts.append(g.ball_mask.to(torch.bool))
        cm_parts.append(g.carrier_mask.to(torch.bool))
        node_ptr[idx + 1] = node_ptr[idx] + int(g.num_nodes)
        edge_ptr[idx + 1] = edge_ptr[idx] + int(g.edge_index.size(1))

    poss_code = np.where(eval_df["possession_team"].astype(str).to_numpy() == "home", 0, 1).astype(
        np.int8
    )

    payload: dict[str, Any] = {
        "match_id": str(match_id),
        "provider": str(provider),
        "x": torch.cat(x_parts, dim=0)
        if x_parts
        else torch.empty((0, NODE_FEATURE_DIM), dtype=torch.float16),
        "edge_index": torch.cat(ei_parts, dim=1)
        if ei_parts
        else torch.empty((2, 0), dtype=torch.int16),
        "edge_attr": torch.cat(ea_parts, dim=0)
        if ea_parts
        else torch.empty((0, EDGE_FEATURE_DIM), dtype=torch.float16),
        "ball_mask": torch.cat(bm_parts, dim=0) if bm_parts else torch.empty(0, dtype=torch.bool),
        "carrier_mask": torch.cat(cm_parts, dim=0)
        if cm_parts
        else torch.empty(0, dtype=torch.bool),
        "node_ptr": torch.from_numpy(node_ptr),
        "edge_ptr": torch.from_numpy(edge_ptr),
        "period": torch.from_numpy(eval_df["period"].to_numpy(dtype=np.int32, copy=True)),
        "frame_idx": torch.from_numpy(eval_df["frame_idx"].to_numpy(dtype=np.int64, copy=True)),
        "t_ms": torch.from_numpy(eval_df["t_ms"].to_numpy(dtype=np.int64, copy=True)),
        "poss_code": torch.from_numpy(poss_code.copy()),
        "ball_x_rel": torch.from_numpy(eval_df["ball_x_rel"].to_numpy(dtype=np.float32, copy=True)),
        "ball_y_rel": torch.from_numpy(eval_df["ball_y_rel"].to_numpy(dtype=np.float32, copy=True)),
        "y_shot_10s": torch.from_numpy(eval_df["y_shot_10s"].to_numpy(dtype=np.float32, copy=True)),
        "y_goal_10s": torch.from_numpy(eval_df["y_goal_10s"].to_numpy(dtype=np.float32, copy=True)),
    }

    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, out_path)
    return out_path


def _cache_one_match_task(task: tuple[str, str, Path, Path]) -> Path:
    mid, prov, mdir, out_path = task
    frames_df = pd.read_parquet(mdir / "frames.parquet")
    tracking_df = pd.read_parquet(mdir / "tracking.parquet")
    events_df = pd.read_parquet(mdir / "events.parquet")
    return build_match_graph_cache(
        match_id=mid,
        provider=prov,
        frames_df=frames_df,
        tracking_df=tracking_df,
        events_df=events_df,
        out_path=out_path,
    )


def build_split_cache(
    match_ids: Sequence[str],
    prov_by_id: dict[str, str],
    processed_dir: Path,
    cache_dir: Path,
    *,
    workers: int = 1,
    overwrite: bool = False,
) -> list[Path]:
    """Pre-compute CSR ``.pt`` graph shards for a list of matches (skips existing by default)."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    out_paths: list[Path] = []
    tasks: list[tuple[str, str, Path, Path]] = []

    for mid in sorted(str(m) for m in match_ids):
        prov = prov_by_id[mid]
        out_path = cache_dir / f"{mid}.pt"
        out_paths.append(out_path)
        if overwrite or not out_path.exists():
            tasks.append((mid, prov, processed_dir / prov / mid, out_path))

    if tasks:
        if workers > 1 and len(tasks) > 1:
            with ProcessPoolExecutor(max_workers=workers) as pool:
                list(pool.map(_cache_one_match_task, tasks))
        else:
            for t in tasks:
                _cache_one_match_task(t)

    return out_paths


class CachedGraphDataset(Dataset[Any]):
    """In-memory CSR graph dataset supporting ``T=1`` and strided ``T>1`` temporal windows.

    All anchor indices match ``EvalFrameContract`` exactly; temporal history steps look
    strictly backwards within the same ``(match_id, period)`` contiguous possession
    segment and left-pad at boundaries without ever crossing period or match limits.
    """

    def __init__(
        self,
        shard_paths: Sequence[Path],
        *,
        window_length: int = 1,
        step_gap: int = 2,
        stride: int = 1,
        target_col: Literal["y_shot_10s", "y_goal_10s"] = "y_shot_10s",
        max_step_gap_ms: int | None = None,
    ) -> None:
        if window_length < 1:
            raise ValueError(f"window_length must be >= 1, got {window_length}.")
        if step_gap < 1:
            raise ValueError(f"step_gap must be >= 1, got {step_gap}.")
        if stride < 1:
            raise ValueError(f"stride must be >= 1, got {stride}.")

        self.window_length = int(window_length)
        self.step_gap = int(step_gap)
        self.stride = int(stride)
        self.target_col = target_col
        self.max_step_dt_ms = (
            int(max_step_gap_ms) if max_step_gap_ms is not None else int(step_gap * 100 + 50)
        )

        self.shards: list[dict[str, Any]] = []
        self.samples: list[tuple[int, tuple[int, ...], float]] = []
        meta_rows: list[pd.DataFrame] = []

        for s_idx, path in enumerate(sorted(shard_paths, key=lambda p: p.stem)):
            shard = torch.load(path, map_location="cpu", weights_only=True)
            self.shards.append(shard)

            periods = shard["period"].numpy()
            t_ms = shard["t_ms"].numpy()
            poss = shard["poss_code"].numpy()
            targets = shard[target_col].numpy()
            n_f = len(periods)

            anchor_indices: list[int] = []
            # Walk each period block separately so no window or stride crosses periods
            p_start = 0
            while p_start < n_f:
                cur_p = periods[p_start]
                p_end = p_start + 1
                while p_end < n_f and periods[p_end] == cur_p:
                    p_end += 1

                for anchor in range(p_start, p_end, self.stride):
                    anchor_indices.append(anchor)
                    if self.window_length == 1:
                        self.samples.append((s_idx, (anchor,), float(targets[anchor])))
                    else:
                        seq_rev = [anchor]
                        cur = anchor
                        anchor_poss = poss[anchor]
                        for _ in range(1, self.window_length):
                            cand = cur - self.step_gap
                            if (
                                cand >= p_start
                                and poss[cand] == anchor_poss
                                and 0 < int(t_ms[cur] - t_ms[cand]) <= self.max_step_dt_ms
                            ):
                                cur = cand
                            seq_rev.append(cur)
                        seq = tuple(reversed(seq_rev))
                        self.samples.append((s_idx, seq, float(targets[anchor])))

                p_start = p_end

            idx_arr = np.asarray(anchor_indices, dtype=np.int64)
            poss_str = np.where(poss[idx_arr] == 0, "home", "away")
            meta_rows.append(
                pd.DataFrame(
                    {
                        "match_id": [str(shard["match_id"])] * len(idx_arr),
                        "provider": [str(shard["provider"])] * len(idx_arr),
                        "period": periods[idx_arr].astype(np.int64),
                        "frame_idx": shard["frame_idx"].numpy()[idx_arr],
                        "t_ms": t_ms[idx_arr],
                        "possession_team": poss_str,
                        "ball_x_rel": shard["ball_x_rel"].numpy()[idx_arr],
                        "ball_y_rel": shard["ball_y_rel"].numpy()[idx_arr],
                        "y_shot_10s": shard["y_shot_10s"].numpy()[idx_arr],
                        "y_goal_10s": shard["y_goal_10s"].numpy()[idx_arr],
                    }
                )
            )

        self._eval_df = (
            pd.concat(meta_rows, ignore_index=True)[list(EVAL_ID_COLUMNS)]
            if meta_rows
            else pd.DataFrame(columns=list(EVAL_ID_COLUMNS))
        )

    def eval_dataframe(self) -> pd.DataFrame:
        """Return ``EVAL_ID_COLUMNS`` DataFrame aligned 1-to-1 with dataset sample order."""
        return self._eval_df.copy()

    def _slice_data(self, shard: dict[str, Any], f_pos: int) -> Data:
        n0 = int(shard["node_ptr"][f_pos])
        n1 = int(shard["node_ptr"][f_pos + 1])
        e0 = int(shard["edge_ptr"][f_pos])
        e1 = int(shard["edge_ptr"][f_pos + 1])
        return Data(
            x=shard["x"][n0:n1].float(),
            edge_index=shard["edge_index"][:, e0:e1].long(),
            edge_attr=shard["edge_attr"][e0:e1].float(),
            ball_mask=shard["ball_mask"][n0:n1],
            carrier_mask=shard["carrier_mask"][n0:n1],
            num_nodes=n1 - n0,
        )

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> tuple[Data | list[Data], float]:
        s_idx, seq, y_val = self.samples[idx]
        shard = self.shards[s_idx]
        if self.window_length == 1:
            return self._slice_data(shard, seq[0]), y_val
        return [self._slice_data(shard, pos) for pos in seq], y_val


def collate_cached_graphs(
    batch: list[tuple[Data | list[Data], float]],
) -> tuple[Batch | list[Batch], torch.Tensor]:
    """Collate ``CachedGraphDataset`` items into ``(Batch | list[Batch], y_tensor)``."""
    if not batch:
        raise ValueError("Cannot collate an empty batch.")
    first = batch[0][0]
    y_tensor = torch.tensor([item[1] for item in batch], dtype=torch.float32)
    if isinstance(first, Data):
        return Batch.from_data_list([item[0] for item in batch]), y_tensor
    t_len = len(first)
    batches = [Batch.from_data_list([item[0][t] for item in batch]) for t in range(t_len)]
    return batches, y_tensor
