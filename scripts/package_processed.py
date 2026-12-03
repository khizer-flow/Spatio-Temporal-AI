"""Package processed Phase 1 Parquet data into a private Kaggle dataset bundle (Option B).

Copies ``${TACTICAL_DATA_DIR}/processed/v1`` into
``${TACTICAL_DATA_DIR}/cloud_bundle/tactical-ai-processed-v1/``, verifies SHA-256
checksums, writes Kaggle ``dataset-metadata.json``, and prints the upload command
without executing it.
"""

from __future__ import annotations

import json
import os
import shutil
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from ml.common.integrity import verify_checksums, write_checksums  # noqa: E402
from ml.data_ops.config import DataOpsSettings  # noqa: E402


def build_bundle(settings: DataOpsSettings | None = None) -> Path:
    """Create the Kaggle-ready private processed dataset bundle under ``data/cloud_bundle/``."""
    cfg = settings or DataOpsSettings()
    src_dir = cfg.processed_dir
    if not (src_dir / "manifest.json").exists():
        raise FileNotFoundError(
            f"Processed dataset manifest not found at {src_dir / 'manifest.json'}. "
            "Run `python -m ml.data_ops.export` first."
        )

    bundle_name = f"tactical-ai-processed-{cfg.pipeline_version}"
    bundle_dir = cfg.resolved_data_dir() / "cloud_bundle" / bundle_name
    if bundle_dir.exists():
        shutil.rmtree(bundle_dir)
    shutil.copytree(src_dir, bundle_dir)

    write_checksums(bundle_dir)
    errs = verify_checksums(bundle_dir)
    if errs:
        raise RuntimeError(f"Bundle checksum verification failed: {errs[:5]}")

    kaggle_user = os.getenv("KAGGLE_USERNAME", "<KAGGLE_USERNAME>")
    metadata = {
        "title": bundle_name,
        "id": f"{kaggle_user}/{bundle_name}",
        "isPrivate": True,
        "licenses": [{"name": "other"}],
        "description": (
            "Tactical-AI Phase 1 standardized 10 Hz (105m x 68m STATIC_HOME_AWAY) "
            "Parquet dataset built from open-source Metrica Sports Sample Data, "
            "SkillCorner Open Data, and StatsBomb Open Data for academic research."
        ),
    }
    (bundle_dir / "dataset-metadata.json").write_text(
        json.dumps(metadata, indent=2) + "\n", encoding="utf-8"
    )
    return bundle_dir


def main() -> int:
    bundle_dir = build_bundle()
    print(f"[PASS] Packaged verified bundle at: {bundle_dir}", flush=True)
    print("\nTo upload as a private Kaggle dataset (run manually after configuring kaggle CLI):")
    print(f'  kaggle datasets create -p "{bundle_dir}" --dir-mode zip')
    return 0


if __name__ == "__main__":
    sys.exit(main())
