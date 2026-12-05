"""Device-agnostic ST-GNN training, calibration-safe evaluation, and CLI (`WP-04`).

Uses unweighted ``BCEWithLogitsLoss`` + ``AdamW`` + cosine LR + early stopping on
``val`` Log Loss to preserve Brier/ECE calibration. Evaluates ``test`` ONLY when
``--eval-test`` / ``eval_test=True`` is explicitly enabled after tuning freezes.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from pydantic import BaseModel, Field
from torch.utils.data import DataLoader

from ml.common.device import resolve_device
from ml.common.runtime import default_paths
from ml.data_ops.config import REPO_ROOT
from ml.evaluation.metrics import EvalFrameContract, evaluate_predictions
from ml.evaluation.splits import assert_no_leakage
from ml.models.dataset_cache import CachedGraphDataset, build_split_cache, collate_cached_graphs
from ml.models.stgnn import (
    ConvType,
    ModelType,
    STGNNConfig,
    build_model,
    load_checkpoint,
    save_checkpoint,
)


class TrainConfig(BaseModel):
    """Typed training, optimization, and test-lock configuration."""

    model_type: ModelType = Field(default="spatial")
    seed: int = Field(default=42)
    train_stride: int = Field(default=5, ge=1)
    eval_stride: int = Field(default=1, ge=1)
    window_length: int = Field(default=10, ge=1)
    step_gap: int = Field(default=2, ge=1)
    batch_size: int = Field(default=128, ge=1)
    epochs: int = Field(default=20, ge=1)
    lr: float = Field(default=1e-3, gt=0.0)
    weight_decay: float = Field(default=1e-2, ge=0.0)
    grad_clip: float = Field(default=1.0, gt=0.0)
    patience: int = Field(default=5, ge=1)
    device: str = Field(default="auto")
    use_amp: bool = Field(default=True)
    num_workers: int = Field(default=0, ge=0)
    max_train_batches: int | None = Field(default=None, ge=1)
    max_val_batches: int | None = Field(default=None, ge=1)
    eval_test: bool = Field(default=False)


def set_deterministic_seed(seed: int) -> None:
    """Seed Python, NumPy, and PyTorch (CPU + CUDA) deterministically."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _move_inputs(inputs: Any, device: torch.device) -> Any:
    if isinstance(inputs, list):
        return [b.to(device, non_blocking=(device.type == "cuda")) for b in inputs]
    return inputs.to(device, non_blocking=(device.type == "cuda"))


@torch.inference_mode()
def _predict_dataset(
    model: nn.Module,
    loader: DataLoader[Any],
    device: torch.device,
    amp_enabled: bool,
    max_batches: int | None = None,
) -> np.ndarray:
    model.eval()
    preds: list[np.ndarray] = []
    for b_idx, (inputs, _) in enumerate(loader):
        if max_batches is not None and b_idx >= max_batches:
            break
        inp = _move_inputs(inputs, device)
        with torch.amp.autocast(device_type="cuda", enabled=amp_enabled):
            logits = model(inp)
            probs = torch.sigmoid(logits)
        preds.append(probs.detach().cpu().numpy().astype(np.float64))
    if not preds:
        return np.empty(0, dtype=np.float64)
    return np.concatenate(preds, axis=0)


def train_and_evaluate(
    train_ds: CachedGraphDataset,
    val_ds: CachedGraphDataset,
    train_cfg: TrainConfig,
    model_cfg: STGNNConfig,
    out_dir: Path,
    *,
    test_ds: CachedGraphDataset | None = None,
) -> dict[str, Any]:
    """Train ``SpatialGNN`` or ``SpatioTemporalGNN`` on ``train_ds`` and evaluate on ``val_ds``."""
    set_deterministic_seed(train_cfg.seed)
    device = resolve_device(train_cfg.device)
    amp_enabled = bool(train_cfg.use_amp and device.type == "cuda")
    pin_mem = device.type == "cuda"

    out_dir.mkdir(parents=True, exist_ok=True)

    train_loader = DataLoader(
        train_ds,
        batch_size=train_cfg.batch_size,
        shuffle=True,
        collate_fn=collate_cached_graphs,
        num_workers=train_cfg.num_workers,
        pin_memory=pin_mem,
        persistent_workers=(train_cfg.num_workers > 0),
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=train_cfg.batch_size,
        shuffle=False,
        collate_fn=collate_cached_graphs,
        num_workers=train_cfg.num_workers,
        pin_memory=pin_mem,
        persistent_workers=(train_cfg.num_workers > 0),
    )

    train_eval_df = train_ds.eval_dataframe()
    train_base_rate = float(train_eval_df["y_shot_10s"].mean())
    val_eval_df_full = val_ds.eval_dataframe()
    eval_contract = EvalFrameContract(target_col="y_shot_10s", stride=train_cfg.eval_stride)

    eff_model_cfg = model_cfg.model_copy(
        update={"prior_prob": float(np.clip(train_base_rate, 1e-4, 0.9999))}
    )
    model = build_model(train_cfg.model_type, eff_model_cfg).to(device)

    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=train_cfg.lr, weight_decay=train_cfg.weight_decay
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(train_cfg.epochs, 1), eta_min=train_cfg.lr * 0.05
    )
    scaler = torch.amp.GradScaler("cuda", enabled=amp_enabled)

    best_val_loss = float("inf")
    best_epoch = 0
    epochs_no_improve = 0
    best_ckpt_path = out_dir / f"best_{train_cfg.model_type}.pt"
    history: list[dict[str, Any]] = []

    for epoch in range(1, train_cfg.epochs + 1):
        t_ep = time.perf_counter()
        model.train()
        running_loss = 0.0
        n_seen = 0

        for b_idx, (inputs, y_batch) in enumerate(train_loader):
            if train_cfg.max_train_batches is not None and b_idx >= train_cfg.max_train_batches:
                break
            inp = _move_inputs(inputs, device)
            yt = y_batch.to(device, non_blocking=pin_mem)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type="cuda", enabled=amp_enabled):
                logits = model(inp)
                loss = criterion(logits, yt)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), train_cfg.grad_clip)
            scaler.step(optimizer)
            scaler.update()

            bs = int(yt.numel())
            running_loss += float(loss.item()) * bs
            n_seen += bs

        scheduler.step()
        train_loss = running_loss / max(n_seen, 1)

        val_preds = _predict_dataset(
            model, val_loader, device, amp_enabled, max_batches=train_cfg.max_val_batches
        )
        val_df_slice = val_eval_df_full.iloc[: len(val_preds)].reset_index(drop=True)
        val_metrics = evaluate_predictions(
            val_df_slice, val_preds, train_base_rate=train_base_rate, contract=eval_contract
        )
        val_ov = val_metrics["overall"]
        val_loss = float(val_ov["log_loss"])
        ep_time = time.perf_counter() - t_ep

        ep_record = {
            "epoch": epoch,
            "train_loss": train_loss,
            "val_log_loss": val_loss,
            "val_brier": float(val_ov["brier"]),
            "val_bss": float(val_ov["bss"]),
            "val_roc_auc": float(val_ov["roc_auc"]),
            "val_pr_auc": float(val_ov["pr_auc"]),
            "val_ece": float(val_ov["ece"]),
            "lr": float(optimizer.param_groups[0]["lr"]),
            "elapsed_s": round(ep_time, 2),
        }
        history.append(ep_record)
        print(
            f"[{train_cfg.model_type}] epoch {epoch:02d}/{train_cfg.epochs:02d} | "
            f"train_loss={train_loss:.5f} | val_loss={val_loss:.5f} | "
            f"bss={val_ov['bss']:+.4f} | auc={val_ov['roc_auc']:.5f} | "
            f"pr_auc={val_ov['pr_auc']:.5f} | {ep_time:.1f}s",
            flush=True,
        )

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_epoch = epoch
            epochs_no_improve = 0
            save_checkpoint(
                best_ckpt_path,
                model,
                eff_model_cfg,
                train_cfg.model_type,
                metadata={
                    "best_epoch": best_epoch,
                    "best_val_log_loss": best_val_loss,
                    "train_base_rate": train_base_rate,
                    "window_length": train_cfg.window_length
                    if train_cfg.model_type == "stgnn"
                    else 1,
                    "step_gap": train_cfg.step_gap if train_cfg.model_type == "stgnn" else 1,
                },
            )
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= train_cfg.patience:
                print(
                    f"Early stopping at epoch {epoch} (best epoch={best_epoch}, "
                    f"val_loss={best_val_loss:.5f}).",
                    flush=True,
                )
                break

    # Final evaluation using best checkpoint loaded safely via CPU
    best_model, _, _ = load_checkpoint(best_ckpt_path, device=train_cfg.device)
    best_val_preds = _predict_dataset(
        best_model, val_loader, device, amp_enabled, max_batches=train_cfg.max_val_batches
    )
    val_df_final = val_eval_df_full.iloc[: len(best_val_preds)].reset_index(drop=True)
    val_final_metrics = evaluate_predictions(
        val_df_final, best_val_preds, train_base_rate=train_base_rate, contract=eval_contract
    )
    val_pred_out = val_df_final.copy()
    val_pred_out[f"pred_{train_cfg.model_type}"] = best_val_preds.astype(np.float32)
    val_pred_out.to_parquet(
        out_dir / f"val_predictions_{train_cfg.model_type}.parquet", index=False
    )

    test_final_metrics: dict[str, Any] | None = None
    if train_cfg.eval_test and test_ds is not None:
        test_loader = DataLoader(
            test_ds,
            batch_size=train_cfg.batch_size,
            shuffle=False,
            collate_fn=collate_cached_graphs,
            num_workers=train_cfg.num_workers,
            pin_memory=pin_mem,
            persistent_workers=(train_cfg.num_workers > 0),
        )
        test_preds = _predict_dataset(best_model, test_loader, device, amp_enabled)
        test_df_final = test_ds.eval_dataframe()
        test_final_metrics = evaluate_predictions(
            test_df_final, test_preds, train_base_rate=train_base_rate, contract=eval_contract
        )
        test_pred_out = test_df_final.copy()
        test_pred_out[f"pred_{train_cfg.model_type}"] = test_preds.astype(np.float32)
        test_pred_out.to_parquet(
            out_dir / f"test_predictions_{train_cfg.model_type}.parquet", index=False
        )

    summary = {
        "model_type": train_cfg.model_type,
        "device": str(device),
        "best_epoch": best_epoch,
        "train_base_rate": train_base_rate,
        "n_train": len(train_ds),
        "n_val": len(val_df_final),
        "n_test": len(test_ds) if (train_cfg.eval_test and test_ds is not None) else None,
        "train_config": train_cfg.model_dump(),
        "model_config": eff_model_cfg.model_dump(),
        "checkpoint_path": str(best_ckpt_path),
        "history": history,
        "val": val_final_metrics,
        "test": test_final_metrics,
    }
    (out_dir / f"history_{train_cfg.model_type}.json").write_text(
        json.dumps(history, indent=2) + "\n", encoding="utf-8"
    )
    (out_dir / f"metrics_{train_cfg.model_type}.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    return summary


def main() -> int:
    """CLI entrypoint for training ``SpatialGNN`` or ``SpatioTemporalGNN`` from cached shards."""
    parser = argparse.ArgumentParser(description="Train Tactical-AI SpatialGNN or ST-GNN.")
    parser.add_argument("--model-type", choices=("spatial", "stgnn"), default="spatial")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--window-length", type=int, default=10)
    parser.add_argument("--step-gap", type=int, default=2)
    parser.add_argument("--train-stride", type=int, default=5)
    parser.add_argument("--hidden-dim", type=int, default=64)
    parser.add_argument("--num-gnn-layers", type=int, default=3)
    parser.add_argument("--conv-type", choices=("gatv2", "gine"), default="gatv2")
    parser.add_argument("--dropout", type=float, default=0.25)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--cache-workers", type=int, default=2)
    parser.add_argument("--cache-dir", type=Path, default=None)
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--eval-test", action="store_true")
    args = parser.parse_args()

    paths = default_paths()
    processed_dir = paths["processed_dir"]
    artifacts_dir = paths["artifacts_dir"]
    cache_dir = args.cache_dir or (paths["data_dir"] / "cache" / "graphs_v1")
    out_dir = args.out_dir or (artifacts_dir / "stgnn")

    split_path = REPO_ROOT / "configs" / "splits" / "split_v1.json"
    manifest_path = processed_dir / "manifest.json"
    split = json.loads(split_path.read_text(encoding="utf-8"))
    assert_no_leakage(split)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    prov_by_id = {str(m["match_id"]): str(m["provider"]) for m in manifest["matches"]}

    train_shards = build_split_cache(
        split["train"], prov_by_id, processed_dir, cache_dir / "train", workers=args.cache_workers
    )
    val_shards = build_split_cache(
        split["val"], prov_by_id, processed_dir, cache_dir / "val", workers=args.cache_workers
    )

    eff_w = 1 if args.model_type == "spatial" else args.window_length
    train_ds = CachedGraphDataset(
        train_shards, window_length=eff_w, step_gap=args.step_gap, stride=args.train_stride
    )
    val_ds = CachedGraphDataset(val_shards, window_length=eff_w, step_gap=args.step_gap, stride=1)

    test_ds: CachedGraphDataset | None = None
    if args.eval_test:
        test_shards = build_split_cache(
            split["test"], prov_by_id, processed_dir, cache_dir / "test", workers=args.cache_workers
        )
        test_ds = CachedGraphDataset(
            test_shards, window_length=eff_w, step_gap=args.step_gap, stride=1
        )

    conv_t: ConvType = args.conv_type
    model_t: ModelType = args.model_type
    train_cfg = TrainConfig(
        model_type=model_t,
        seed=args.seed,
        train_stride=args.train_stride,
        eval_stride=1,
        window_length=eff_w,
        step_gap=args.step_gap,
        batch_size=args.batch_size,
        epochs=args.epochs,
        lr=args.lr,
        patience=args.patience,
        device=args.device,
        num_workers=args.num_workers,
        eval_test=args.eval_test,
    )
    model_cfg = STGNNConfig(
        hidden_dim=args.hidden_dim,
        num_gnn_layers=args.num_gnn_layers,
        conv_type=conv_t,
        dropout=args.dropout,
    )
    train_and_evaluate(train_ds, val_ds, train_cfg, model_cfg, out_dir, test_ds=test_ds)
    return 0


if __name__ == "__main__":
    sys.exit(main())
