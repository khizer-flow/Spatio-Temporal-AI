"""Unit tests for ``scripts/train_cloud.py`` Kaggle pre-flight helpers."""

from __future__ import annotations

from pathlib import Path

from ml.common.integrity import verify_checksums, write_checksums
from scripts.train_cloud import _default_cache_dir, parse_args


def test_default_cache_dir_kaggle_vs_local(tmp_path: Path) -> None:
    """Kaggle runtime caches CSR shards in /kaggle/temp; local uses data/cache."""
    assert _default_cache_dir("kaggle", Path("/kaggle/working/tactical-data"), None) == Path(
        "/kaggle/temp/tactical-ai/graphs_v1"
    )
    assert _default_cache_dir("local", tmp_path, None) == tmp_path / "cache" / "graphs_v1"
    override = tmp_path / "custom_cache"
    assert _default_cache_dir("kaggle", Path("/kaggle/working/tactical-data"), override) == override


def test_parse_args_eval_test_disabled_by_default() -> None:
    """--eval-test must remain False unless explicitly requested."""
    args = parse_args([])
    assert args.eval_test is False
    assert args.cache_dir is None


def test_verify_checksums_roundtrip_regression(tmp_path: Path) -> None:
    """Regression test: verify_checksums accepts processed_dir only and validates files."""
    manifest = tmp_path / "manifest.json"
    manifest.write_text('{"matches": []}\n', encoding="utf-8")
    write_checksums(tmp_path)
    assert verify_checksums(tmp_path) == []
