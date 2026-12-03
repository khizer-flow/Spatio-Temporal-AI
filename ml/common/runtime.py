"""Runtime environment detection and path defaults for Kaggle, Colab, and local machines."""

from __future__ import annotations

import importlib.util
import os
from pathlib import Path
from typing import Literal

RuntimeKind = Literal["kaggle", "colab", "local"]


def detect_runtime() -> RuntimeKind:
    """Detect whether code is running on Kaggle, Google Colab, or a local machine.

    Returns:
        ``"kaggle"`` if ``KAGGLE_KERNEL_RUN_TYPE`` is set, ``"colab"`` if
        ``COLAB_RELEASE_TAG`` is set or ``google.colab`` is importable, else ``"local"``.
    """
    if os.getenv("KAGGLE_KERNEL_RUN_TYPE"):
        return "kaggle"
    if os.getenv("COLAB_RELEASE_TAG") or (
        importlib.util.find_spec("google") is not None
        and importlib.util.find_spec("google.colab") is not None
    ):
        return "colab"
    return "local"


def default_paths(
    runtime: RuntimeKind | None = None,
    repo_root: Path | None = None,
    pipeline_version: str = "v1",
) -> dict[str, Path]:
    """Return resolved ``data_dir``, ``processed_dir``, and ``artifacts_dir`` for a runtime.

    Explicit ``TACTICAL_DATA_DIR``, ``TACTICAL_PROCESSED_DIR``, and
    ``TACTICAL_ARTIFACTS_DIR`` environment variables always take precedence over
    runtime defaults.

    Args:
        runtime: Runtime kind override, or ``None`` to auto-detect via :func:`detect_runtime`.
        repo_root: Repository root used to resolve relative local paths.
        pipeline_version: Standardized data pipeline version subdirectory (e.g. ``"v1"``).

    Returns:
        Dictionary with keys ``"data_dir"``, ``"processed_dir"``, and ``"artifacts_dir"``.
    """
    rt = runtime or detect_runtime()
    root = (repo_root or Path(__file__).resolve().parents[2]).resolve()

    if rt == "kaggle":
        base_data = Path("/kaggle/working/tactical-data")
        kaggle_input = Path(f"/kaggle/input/tactical-ai-processed-{pipeline_version}")
        base_processed = (
            kaggle_input if kaggle_input.exists() else base_data / "processed" / pipeline_version
        )
        base_artifacts = Path("/kaggle/working/artifacts")
    elif rt == "colab":
        base_data = Path("/content/tactical-data")
        base_processed = base_data / "processed" / pipeline_version
        drive_root = Path("/content/drive")
        base_artifacts = (
            drive_root / "MyDrive" / "tactical-ai" / "artifacts"
            if drive_root.exists()
            else Path("/content/artifacts")
        )
    else:
        base_data = (root / "data").resolve()
        base_processed = base_data / "processed" / pipeline_version
        base_artifacts = base_data / "artifacts"

    def _resolve_env(var_name: str, fallback: Path) -> Path:
        raw = os.getenv(var_name)
        if not raw:
            return fallback
        p = Path(raw)
        return p if p.is_absolute() else (root / p).resolve()

    data_dir = _resolve_env("TACTICAL_DATA_DIR", base_data)
    processed_fallback = (
        base_processed
        if os.getenv("TACTICAL_DATA_DIR") is None
        else data_dir / "processed" / pipeline_version
    )
    artifacts_fallback = (
        base_artifacts if os.getenv("TACTICAL_DATA_DIR") is None else data_dir / "artifacts"
    )
    processed_dir = _resolve_env("TACTICAL_PROCESSED_DIR", processed_fallback)
    artifacts_dir = _resolve_env("TACTICAL_ARTIFACTS_DIR", artifacts_fallback)

    return {
        "data_dir": data_dir,
        "processed_dir": processed_dir,
        "artifacts_dir": artifacts_dir,
    }
