"""Device resolution helpers for CPU, CUDA/ROCm, and optional AMD DirectML.

Checkpoint loading note:
    When targeting DirectML (``TACTICAL_DEVICE=directml``), always deserialize
    checkpoints onto CPU first via ``torch.load(path, map_location="cpu", weights_only=True)``
    and then move the model/tensors with ``.to(device)`` to avoid DirectML
    deserialization errors.
"""

from __future__ import annotations

import importlib
import os

import torch

VALID_PREFERENCES = frozenset({"auto", "cpu", "cuda", "directml"})


def resolve_device(preference: str | None = None) -> torch.device:
    """Resolve the PyTorch compute device from an explicit preference or ``TACTICAL_DEVICE``.

    Args:
        preference: One of ``"auto"``, ``"cpu"``, ``"cuda"``, ``"directml"``, or ``None``
            (in which case ``TACTICAL_DEVICE`` from the environment is used, defaulting
            to ``"auto"``).

    Returns:
        A ``torch.device`` instance. Under ``"auto"``, returns ``cuda`` whenever
        ``torch.cuda.is_available()`` (which covers both NVIDIA CUDA and Linux ROCm
        builds), otherwise ``cpu``. DirectML is only selected when explicitly requested.

    Raises:
        RuntimeError: If an unknown preference is supplied or an explicitly requested
            accelerator (``cuda`` or ``directml``) is unavailable.
    """
    raw_pref = preference if preference is not None else os.getenv("TACTICAL_DEVICE", "auto")
    pref = raw_pref.strip().lower()

    if pref not in VALID_PREFERENCES:
        raise RuntimeError(
            f"Unsupported TACTICAL_DEVICE={raw_pref!r}. "
            f"Expected one of: {', '.join(sorted(VALID_PREFERENCES))}."
        )

    if pref == "cpu":
        return torch.device("cpu")

    if pref == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if pref == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError(
                "TACTICAL_DEVICE='cuda' was requested, but torch.cuda.is_available() is False. "
                "Install a CUDA (or Linux ROCm) PyTorch build, use Google Colab/Kaggle for GPU "
                "training, or set TACTICAL_DEVICE=cpu."
            )
        return torch.device("cuda")

    # pref == "directml"
    try:
        dml = importlib.import_module("torch_directml")
    except ImportError as exc:
        raise RuntimeError(
            "TACTICAL_DEVICE='directml' was requested, but 'torch-directml' is not installed. "
            "On Windows with an AMD RX 6600 XT, install 'torch-directml' (experimental; note "
            "PyG scatter ops may fall back to CPU) or use TACTICAL_DEVICE=cpu locally and "
            "Colab/Kaggle CUDA for Phase 3 ST-GNN training."
        ) from exc

    return dml.device()
