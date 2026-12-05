"""Device-agnostic PyG Spatial & Spatio-Temporal GNN architectures for continuous xT (`WP-04`).

Models:
    * ``SpatialGNN`` (T=1 ablation): edge-aware ``GATv2Conv`` / ``GINEConv`` stack over
      variable-node pitch graphs with ball-centric + attention + mean readout.
    * ``SpatioTemporalGNN`` (Full ST-GNN): shared ``SpatialFrameEncoder`` over ``T``
      frames followed by a regularized ``GRU`` temporal head + final-frame skip.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Literal

import torch
import torch.nn as nn
from pydantic import BaseModel, Field, model_validator
from torch_geometric.data import Batch, Data
from torch_geometric.nn import GATv2Conv, GINEConv, global_mean_pool
from torch_geometric.utils import softmax

from ml.common.device import resolve_device
from ml.graphs.builder import EDGE_FEATURE_DIM, NODE_FEATURE_DIM

ModelType = Literal["spatial", "stgnn"]
ConvType = Literal["gatv2", "gine"]


class STGNNConfig(BaseModel):
    """Typed configuration for ``SpatialGNN`` and ``SpatioTemporalGNN``."""

    node_in_dim: int = Field(default=NODE_FEATURE_DIM, ge=1)
    edge_in_dim: int = Field(default=EDGE_FEATURE_DIM, ge=1)
    hidden_dim: int = Field(default=64, ge=8)
    num_gnn_layers: int = Field(default=3, ge=1, le=6)
    num_heads: int = Field(default=4, ge=1)
    conv_type: ConvType = Field(default="gatv2")
    dropout: float = Field(default=0.25, ge=0.0, lt=0.9)
    temporal_hidden_dim: int = Field(default=64, ge=8)
    temporal_layers: int = Field(default=1, ge=1, le=3)
    temporal_dropout: float = Field(default=0.2, ge=0.0, lt=0.9)
    prior_prob: float = Field(default=0.0365, gt=1e-5, lt=1.0 - 1e-5)

    @model_validator(mode="after")
    def _check_heads_divisible(self) -> STGNNConfig:
        if self.conv_type == "gatv2" and self.hidden_dim % self.num_heads != 0:
            raise ValueError(
                f"hidden_dim ({self.hidden_dim}) must be divisible by num_heads ({self.num_heads}) "
                "for GATv2Conv."
            )
        return self


def _init_prior_bias(linear: nn.Linear, prior_prob: float) -> None:
    """Initialize output bias to ``log(p / (1 - p))`` for calibrated start."""
    if linear.bias is not None:
        logit_p = math.log(prior_prob / (1.0 - prior_prob))
        nn.init.constant_(linear.bias, logit_p)


class SpatialFrameEncoder(nn.Module):
    """Edge-aware GNN encoder mapping a variable-node pitch graph to ``[B, H]``."""

    def __init__(self, config: STGNNConfig) -> None:
        super().__init__()
        self.config = config
        h = config.hidden_dim
        self.hidden_dim = h

        self.node_proj = nn.Sequential(
            nn.Linear(config.node_in_dim, h),
            nn.LayerNorm(h),
            nn.GELU(),
            nn.Dropout(config.dropout),
        )
        self.edge_proj = nn.Sequential(
            nn.Linear(config.edge_in_dim, h),
            nn.LayerNorm(h),
            nn.GELU(),
        )

        self.convs = nn.ModuleList()
        self.norms = nn.ModuleList()
        self.drops = nn.ModuleList()
        for _ in range(config.num_gnn_layers):
            if config.conv_type == "gatv2":
                conv: nn.Module = GATv2Conv(
                    in_channels=h,
                    out_channels=h // config.num_heads,
                    heads=config.num_heads,
                    edge_dim=h,
                    add_self_loops=True,
                    dropout=config.dropout,
                )
            else:
                mlp_gin = nn.Sequential(
                    nn.Linear(h, h),
                    nn.LayerNorm(h),
                    nn.GELU(),
                    nn.Linear(h, h),
                )
                conv = GINEConv(nn=mlp_gin, edge_dim=h, train_eps=True)
            self.convs.append(conv)
            self.norms.append(nn.LayerNorm(h))
            self.drops.append(nn.Dropout(config.dropout))

        self.act = nn.GELU()
        self.attn_gate = nn.Linear(h, 1)
        self.readout_proj = nn.Sequential(
            nn.Linear(4 * h, h),
            nn.LayerNorm(h),
            nn.GELU(),
            nn.Dropout(config.dropout),
        )

    def forward(self, data: Data | Batch) -> torch.Tensor:
        """Encode a single PyG ``Data`` or collated ``Batch`` into shape ``[B, H]``."""
        x = data.x.float()
        edge_index = data.edge_index.long()
        edge_attr = data.edge_attr.float()
        batch = getattr(data, "batch", None)
        if batch is None:
            batch = x.new_zeros(x.size(0), dtype=torch.long)
            num_graphs = 1
        else:
            num_graphs = int(batch.max().item()) + 1 if batch.numel() > 0 else 1

        h = self.node_proj(x)
        e = self.edge_proj(edge_attr)

        for conv, norm, drop in zip(self.convs, self.norms, self.drops, strict=True):
            h_res = conv(h, edge_index, edge_attr=e)
            h = h + drop(self.act(norm(h_res)))

        ball_mask = getattr(data, "ball_mask", None)
        carrier_mask = getattr(data, "carrier_mask", None)

        h_ball = h.new_zeros((num_graphs, self.hidden_dim))
        if ball_mask is not None and bool(ball_mask.any()):
            h_ball.index_add_(0, batch[ball_mask], h[ball_mask])

        h_carrier = h.new_zeros((num_graphs, self.hidden_dim))
        if carrier_mask is not None and bool(carrier_mask.any()):
            h_carrier.index_add_(0, batch[carrier_mask], h[carrier_mask])

        attn_scores = self.attn_gate(h)
        attn_weights = softmax(attn_scores, batch, num_nodes=num_graphs)
        h_attn = h.new_zeros((num_graphs, self.hidden_dim))
        h_attn.index_add_(0, batch, h * attn_weights)

        h_mean = global_mean_pool(h, batch, size=num_graphs)
        pooled = torch.cat([h_ball, h_carrier, h_attn, h_mean], dim=-1)
        return self.readout_proj(pooled)


class SpatialGNN(nn.Module):
    """Single-frame Spatial GNN (``T=1`` ablation) predicting continuous xT logits."""

    def __init__(self, config: STGNNConfig | None = None) -> None:
        super().__init__()
        self.config = config or STGNNConfig()
        h = self.config.hidden_dim
        self.encoder = SpatialFrameEncoder(self.config)
        self.head_fc = nn.Sequential(
            nn.Linear(h, h // 2),
            nn.LayerNorm(h // 2),
            nn.GELU(),
            nn.Dropout(self.config.dropout),
        )
        self.head_out = nn.Linear(h // 2, 1)
        _init_prior_bias(self.head_out, self.config.prior_prob)

    def forward(self, data: Data | Batch) -> torch.Tensor:
        """Return xT logits of shape ``[B]``."""
        z = self.encoder(data)
        return self.head_out(self.head_fc(z)).squeeze(-1)


class SpatioTemporalGNN(nn.Module):
    """Spatio-Temporal GNN combining shared ``SpatialFrameEncoder`` + ``GRU`` temporal head."""

    def __init__(self, config: STGNNConfig | None = None) -> None:
        super().__init__()
        self.config = config or STGNNConfig()
        h = self.config.hidden_dim
        ht = self.config.temporal_hidden_dim

        self.encoder = SpatialFrameEncoder(self.config)
        gru_drop = self.config.temporal_dropout if self.config.temporal_layers > 1 else 0.0
        self.gru = nn.GRU(
            input_size=h,
            hidden_size=ht,
            num_layers=self.config.temporal_layers,
            batch_first=True,
            dropout=gru_drop,
        )
        self.temporal_norm = nn.LayerNorm(ht)
        self.head_fc = nn.Sequential(
            nn.Linear(ht + h, h),
            nn.LayerNorm(h),
            nn.GELU(),
            nn.Dropout(self.config.dropout),
        )
        self.head_out = nn.Linear(h, 1)
        _init_prior_bias(self.head_out, self.config.prior_prob)

    def forward(self, sequence: Sequence[Data | Batch] | Data | Batch) -> torch.Tensor:
        """Encode a sequence of ``T`` frame batches (or single ``Data``/``Batch``) -> ``[B]`` logits."""
        frames = [sequence] if isinstance(sequence, (Data, Batch)) else list(sequence)
        if not frames:
            raise ValueError("SpatioTemporalGNN requires at least 1 frame in sequence.")

        z_steps = [self.encoder(frame_batch) for frame_batch in frames]
        seq_tensor = torch.stack(z_steps, dim=1)  # [B, T, H]
        gru_out, _ = self.gru(seq_tensor)
        h_last = self.temporal_norm(gru_out[:, -1, :])
        z_last = z_steps[-1]
        combined = torch.cat([h_last, z_last], dim=-1)
        return self.head_out(self.head_fc(combined)).squeeze(-1)


def build_model(model_type: ModelType, config: STGNNConfig | None = None) -> nn.Module:
    """Instantiate ``SpatialGNN`` or ``SpatioTemporalGNN`` from ``model_type``."""
    cfg = config or STGNNConfig()
    if model_type == "spatial":
        return SpatialGNN(cfg)
    if model_type == "stgnn":
        return SpatioTemporalGNN(cfg)
    raise ValueError(f"Unsupported model_type {model_type!r}; expected 'spatial' or 'stgnn'.")


def save_checkpoint(
    path: Path,
    model: nn.Module,
    config: STGNNConfig,
    model_type: ModelType,
    metadata: dict[str, Any] | None = None,
) -> Path:
    """Persist a portable ``state_dict`` checkpoint compatible with ``weights_only=True``."""
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "model_type": str(model_type),
        "config": config.model_dump(),
        "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
        "metadata": metadata or {},
    }
    torch.save(payload, path)
    return path


def load_checkpoint(
    path: Path,
    device: str | None = None,
) -> tuple[nn.Module, STGNNConfig, dict[str, Any]]:
    """Load a checkpoint safely onto CPU first (``weights_only=True``), then move to device."""
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    model_type: ModelType = ckpt["model_type"]
    cfg = STGNNConfig(**ckpt["config"])
    model = build_model(model_type, cfg)
    model.load_state_dict(ckpt["state_dict"])
    target_device = resolve_device(device)
    model.to(target_device)
    model.eval()
    return model, cfg, dict(ckpt.get("metadata", {}))


def _move_graph_to_device(graph: Data | Batch, device: torch.device) -> Data | Batch:
    """Move graph tensors onto ``device`` without mutating caller tensors in-place."""
    return graph.clone().to(device)


@torch.inference_mode()
def predict_xt(
    model: nn.Module,
    graph_or_sequence: Data | Batch | Sequence[Data | Batch],
    device: str | None = None,
) -> float:
    """Run fast single-query inference returning continuous xT probability in ``(0, 1)``."""
    target_device = (
        resolve_device(device) if device is not None else next(model.parameters()).device
    )
    was_training = model.training
    model.eval()
    try:
        if isinstance(graph_or_sequence, (Data, Batch)):
            inp: Any = _move_graph_to_device(graph_or_sequence, target_device)
        else:
            inp = [_move_graph_to_device(g, target_device) for g in graph_or_sequence]
        logits = model(inp)
        prob = torch.sigmoid(logits).reshape(-1)[0]
        return float(prob.item())
    finally:
        if was_training:
            model.train()
