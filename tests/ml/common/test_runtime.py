"""Unit tests for ``ml.common.runtime``."""

from __future__ import annotations

from pathlib import Path

import pytest

from ml.common.runtime import default_paths, detect_runtime


def test_detect_runtime_local(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("KAGGLE_KERNEL_RUN_TYPE", raising=False)
    monkeypatch.delenv("COLAB_RELEASE_TAG", raising=False)
    assert detect_runtime() == "local"


def test_detect_runtime_kaggle(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("KAGGLE_KERNEL_RUN_TYPE", "Interactive")
    assert detect_runtime() == "kaggle"


def test_detect_runtime_colab(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("KAGGLE_KERNEL_RUN_TYPE", raising=False)
    monkeypatch.setenv("COLAB_RELEASE_TAG", "release-colab-2026")
    assert detect_runtime() == "colab"


def test_default_paths_env_override_wins(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    custom_data = tmp_path / "custom_data"
    custom_proc = tmp_path / "ro_proc"
    custom_art = tmp_path / "art"
    monkeypatch.setenv("TACTICAL_DATA_DIR", str(custom_data))
    monkeypatch.setenv("TACTICAL_PROCESSED_DIR", str(custom_proc))
    monkeypatch.setenv("TACTICAL_ARTIFACTS_DIR", str(custom_art))

    paths = default_paths(runtime="kaggle", repo_root=tmp_path)
    assert paths["data_dir"] == custom_data
    assert paths["processed_dir"] == custom_proc
    assert paths["artifacts_dir"] == custom_art


def test_default_paths_kaggle_and_colab(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    for var in ("TACTICAL_DATA_DIR", "TACTICAL_PROCESSED_DIR", "TACTICAL_ARTIFACTS_DIR"):
        monkeypatch.delenv(var, raising=False)

    k_paths = default_paths(runtime="kaggle", repo_root=tmp_path)
    assert k_paths["data_dir"] == Path("/kaggle/working/tactical-data")
    assert k_paths["artifacts_dir"] == Path("/kaggle/working/artifacts")

    c_paths = default_paths(runtime="colab", repo_root=tmp_path)
    assert c_paths["data_dir"] == Path("/content/tactical-data")
    assert c_paths["artifacts_dir"] == Path("/content/artifacts")
