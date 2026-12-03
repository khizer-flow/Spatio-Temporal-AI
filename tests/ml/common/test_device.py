"""Unit tests for ``ml.common.device``."""

from __future__ import annotations

import pytest
import torch

from ml.common.device import resolve_device


def test_resolve_device_cpu() -> None:
    dev = resolve_device("cpu")
    assert dev == torch.device("cpu")


def test_resolve_device_auto_from_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("TACTICAL_DEVICE", "auto")
    dev = resolve_device()
    expected = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    assert dev == expected


def test_resolve_device_invalid_raises() -> None:
    with pytest.raises(RuntimeError, match="Unsupported TACTICAL_DEVICE"):
        resolve_device("tpu")


def test_resolve_device_directml_unavailable_raises() -> None:
    with pytest.raises(RuntimeError, match="torch-directml"):
        resolve_device("directml")


def test_resolve_device_cuda_unavailable_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(RuntimeError, match="torch.cuda.is_available"):
        resolve_device("cuda")
