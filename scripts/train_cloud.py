"""Turnkey Cloud GPU runner for Phase 3 (`SpatialGNN` + `SpatioTemporalGNN`).

Auto-detects Kaggle (recommended) or Google Colab runtime paths, verifies SHA-256
processed data integrity, pre-caches CSR graph shards, trains both models on CUDA
with AMP, compares ``val`` against the Phase 2 ``hgb`` benchmark, and exports
``cloud_run_summary.json`` + checkpoints under ``<artifacts_dir>/stgnn/``.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from ml.common.device import resolve_device  # noqa: E402
from ml.common.integrity import verify_checksums  # noqa: E402
from ml.common.runtime import default_paths, detect_runtime  # noqa: E402
from ml.evaluation.splits import assert_no_leakage  # noqa: E402
from ml.models.dataset_cache import CachedGraphDataset, build_split_cache  # noqa: E402
from ml.models.stgnn import ConvType, STGNNConfig  # noqa: E402
from ml.models.train import TrainConfig, train_and_evaluate  # noqa: E402

PHASE2_HGB_VAL_BENCHMARK: dict[str, float] = {
    "brier": 0.03419,
    "bss": 0.0954,
    "log_loss": 0.13325,
    "roc_auc": 0.84360,
    "pr_auc": 0.19461,
    "ece": 0.00584,
}


def _resolve_processed_dir(processed_dir: Path, runtime: str) -> Path:
    """Resolve the directory containing processed/v1 ``manifest.json``, searching Kaggle inputs."""
    if (processed_dir / "manifest.json").exists():
        return processed_dir
    kaggle_input_root = Path("/kaggle/input")
    if runtime == "kaggle" and kaggle_input_root.exists():
        matches = sorted(kaggle_input_root.rglob("manifest.json"))
        if matches:
            return matches[0].parent
    raise FileNotFoundError(
        f"Processed dataset manifest.json not found at {processed_dir} "
        "or under /kaggle/input. Please attach the 'tactical-ai-processed-v1' dataset."
    )


def _default_cache_dir(runtime: str, data_dir: Path, override: Path | None) -> Path:
    """Resolve CSR graph cache directory, keeping Kaggle caches in ephemeral /kaggle/temp."""
    if override is not None:
        return override
    if runtime == "kaggle":
        return Path("/kaggle/temp/tactical-ai/graphs_v1")
    return data_dir / "cache" / "graphs_v1"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI options for the cloud GPU training runner."""
    parser = argparse.ArgumentParser(description="Cloud GPU runner for Phase 3 ST-GNN training.")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--window-length", type=int, default=10)
    parser.add_argument("--step-gap", type=int, default=2)
    parser.add_argument("--train-stride", type=int, default=5)
    parser.add_argument("--hidden-dim", type=int, default=64)
    parser.add_argument("--conv-type", choices=("gatv2", "gine"), default="gatv2")
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--cache-workers", type=int, default=2)
    parser.add_argument("--cache-dir", type=Path, default=None)
    parser.add_argument("--skip-checksum", action="store_true")
    parser.add_argument("--skip-spatial", action="store_true")
    parser.add_argument("--eval-test", action="store_true")
    return parser.parse_args(argv)


def main() -> int:
    """Verify data integrity, build caches, train SpatialGNN + ST-GNN, and log summary."""
    args = parse_args()
    runtime = detect_runtime()
    paths = default_paths(runtime=runtime, repo_root=REPO_ROOT)
    processed_dir = _resolve_processed_dir(paths["processed_dir"], runtime)
    artifacts_dir = paths["artifacts_dir"]
    cache_dir = _default_cache_dir(runtime, paths["data_dir"], args.cache_dir)
    out_dir = artifacts_dir / "stgnn"
    device = resolve_device("auto")

    print("=" * 72, flush=True)
    print(f"Tactical-AI Phase 3 Cloud Runner | runtime={runtime} | device={device}", flush=True)
    print(f"  processed_dir={processed_dir}", flush=True)
    print(f"  cache_dir={cache_dir}", flush=True)
    print(f"  out_dir={out_dir}", flush=True)
    print("=" * 72, flush=True)

    checksum_path = processed_dir / "checksums.sha256"
    if not args.skip_checksum and checksum_path.exists():
        print("[1/4] Verifying processed/v1 SHA-256 integrity...", flush=True)
        errs = verify_checksums(processed_dir)
        if errs:
            raise RuntimeError(f"Checksum mismatch in {processed_dir}: {errs[:3]}")
        print("  SHA-256 verification passed (0 errors).", flush=True)

    split = json.loads((REPO_ROOT / "configs" / "splits" / "split_v1.json").read_text("utf-8"))
    assert_no_leakage(split)
    manifest = json.loads((processed_dir / "manifest.json").read_text("utf-8"))
    prov_by_id = {str(m["match_id"]): str(m["provider"]) for m in manifest["matches"]}

    print("[2/4] Pre-caching CSR graph shards (Delaunay + Voronoi)...", flush=True)
    train_shards = build_split_cache(
        split["train"], prov_by_id, processed_dir, cache_dir / "train", workers=args.cache_workers
    )
    val_shards = build_split_cache(
        split["val"], prov_by_id, processed_dir, cache_dir / "val", workers=args.cache_workers
    )
    test_shards = (
        build_split_cache(
            split["test"],
            prov_by_id,
            processed_dir,
            cache_dir / "test",
            workers=args.cache_workers,
        )
        if args.eval_test
        else []
    )

    conv_t: ConvType = args.conv_type
    model_cfg = STGNNConfig(hidden_dim=args.hidden_dim, conv_type=conv_t)
    results: dict[str, Any] = {"phase2_hgb_val": PHASE2_HGB_VAL_BENCHMARK, "models": {}}

    if not args.skip_spatial:
        print("\n[3/4] Training Model A: SpatialGNN (T=1 ablation)...", flush=True)
        train_sp = CachedGraphDataset(train_shards, window_length=1, stride=args.train_stride)
        val_sp = CachedGraphDataset(val_shards, window_length=1, stride=1)
        test_sp = (
            CachedGraphDataset(test_shards, window_length=1, stride=1) if args.eval_test else None
        )
        sp_cfg = TrainConfig(
            model_type="spatial",
            window_length=1,
            train_stride=args.train_stride,
            batch_size=args.batch_size,
            epochs=args.epochs,
            lr=args.lr,
            patience=args.patience,
            num_workers=args.num_workers,
            eval_test=args.eval_test,
        )
        results["models"]["spatial"] = train_and_evaluate(
            train_sp, val_sp, sp_cfg, model_cfg, out_dir, test_ds=test_sp
        )

    print(
        f"\n[4/4] Training Model B: SpatioTemporalGNN (T={args.window_length}, gap={args.step_gap})...",
        flush=True,
    )
    train_st = CachedGraphDataset(
        train_shards,
        window_length=args.window_length,
        step_gap=args.step_gap,
        stride=args.train_stride,
    )
    val_st = CachedGraphDataset(
        val_shards, window_length=args.window_length, step_gap=args.step_gap, stride=1
    )
    test_st = (
        CachedGraphDataset(
            test_shards, window_length=args.window_length, step_gap=args.step_gap, stride=1
        )
        if args.eval_test
        else None
    )
    st_cfg = TrainConfig(
        model_type="stgnn",
        window_length=args.window_length,
        step_gap=args.step_gap,
        train_stride=args.train_stride,
        batch_size=args.batch_size,
        epochs=args.epochs,
        lr=args.lr,
        patience=args.patience,
        num_workers=args.num_workers,
        eval_test=args.eval_test,
    )
    results["models"]["stgnn"] = train_and_evaluate(
        train_st, val_st, st_cfg, model_cfg, out_dir, test_ds=test_st
    )

    print("\n=== VAL Comparison vs. Phase 2 HGB Benchmark ===", flush=True)
    print(
        f"  Phase 2 HGB : loss={PHASE2_HGB_VAL_BENCHMARK['log_loss']:.5f} | "
        f"bss={PHASE2_HGB_VAL_BENCHMARK['bss']:+.4f} | "
        f"auc={PHASE2_HGB_VAL_BENCHMARK['roc_auc']:.5f} | "
        f"pr_auc={PHASE2_HGB_VAL_BENCHMARK['pr_auc']:.5f}"
    )
    for name, res in results["models"].items():
        ov = res["val"]["overall"]
        print(
            f"  {name:11s} : loss={ov['log_loss']:.5f} | bss={ov['bss']:+.4f} | "
            f"auc={ov['roc_auc']:.5f} | pr_auc={ov['pr_auc']:.5f} | ece={ov['ece']:.5f}"
        )

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "cloud_run_summary.json").write_text(
        json.dumps(results, indent=2) + "\n", encoding="utf-8"
    )
    print(f"\nSaved summary and checkpoints to {out_dir}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
