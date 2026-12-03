"""Free Cloud GPU bootstrapper for Kaggle (primary) and Google Colab (secondary).

Uses Python stdlib + subprocess only until dependencies are installed, pinning the
preinstalled cloud CUDA ``torch`` version in a constraints file so ``pip install``
never overwrites CUDA PyTorch with a CPU wheel.

Usage (inside a cloned repo):
    python scripts/cloud_bootstrap.py --build-data
    python scripts/cloud_bootstrap.py --skip-install --check-only
"""

from __future__ import annotations

import argparse
import importlib.util
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path


def _detect_runtime_stdlib() -> str:
    if os.getenv("KAGGLE_KERNEL_RUN_TYPE"):
        return "kaggle"
    if os.getenv("COLAB_RELEASE_TAG") or (
        importlib.util.find_spec("google") is not None
        and importlib.util.find_spec("google.colab") is not None
    ):
        return "colab"
    return "local"


def _print_gpu_info() -> None:
    exe = shutil.which("nvidia-smi")
    if not exe:
        print("  nvidia-smi : not detected", flush=True)
        return
    proc = subprocess.run(
        [exe, "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"],
        capture_output=True,
        text=True,
        timeout=15,
        check=False,
    )
    if proc.returncode == 0 and proc.stdout.strip():
        print(f"  nvidia-smi : {proc.stdout.strip()}", flush=True)
    else:
        print("  nvidia-smi : unavailable", flush=True)


def _install_with_pinned_torch(repo_root: Path) -> None:
    """Install requirements.txt while pinning any preinstalled torch build."""
    req_path = repo_root / "requirements.txt"
    preinstalled_torch: str | None = None
    try:
        proc = subprocess.run(
            [sys.executable, "-c", "import torch; print(torch.__version__)"],
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            preinstalled_torch = proc.stdout.strip().splitlines()[-1]
    except Exception:  # noqa: BLE001
        preinstalled_torch = None

    cmd = [sys.executable, "-m", "pip", "install", "-r", str(req_path)]
    with tempfile.TemporaryDirectory() as tmp_dir:
        if preinstalled_torch:
            base_ver = preinstalled_torch.split("+")[0]
            constraints = Path(tmp_dir) / "constraints.txt"
            constraints.write_text(f"torch=={base_ver}\n", encoding="utf-8")
            print(
                f"  Pinning preinstalled torch ({preinstalled_torch}) via constraints.txt",
                flush=True,
            )
            cmd.extend(["-c", str(constraints)])
        subprocess.run(cmd, check=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Bootstrap Tactical-AI on Kaggle/Colab or local.")
    parser.add_argument(
        "--build-data",
        action="store_true",
        help="Pull raw datasets and run Phase 1 export when processed input is absent.",
    )
    parser.add_argument(
        "--skip-install",
        action="store_true",
        help="Skip pip install step.",
    )
    parser.add_argument(
        "--check-only",
        action="store_true",
        help="Print runtime/paths and run verify_env without downloading or exporting.",
    )
    parser.add_argument("--workers", type=int, default=2, help="Export worker processes.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    repo_root = Path(__file__).resolve().parent.parent
    if str(repo_root) not in sys.path:
        sys.path.insert(0, str(repo_root))

    runtime = _detect_runtime_stdlib()
    print("=" * 72, flush=True)
    print(f"Tactical-AI Cloud Bootstrap | runtime={runtime}", flush=True)
    print("=" * 72, flush=True)
    _print_gpu_info()

    if not args.skip_install:
        print("\n[1/4] Installing dependencies (preserving preinstalled CUDA torch)...", flush=True)
        _install_with_pinned_torch(repo_root)
    else:
        print("\n[1/4] Skipping pip install (--skip-install).", flush=True)

    from ml.common.integrity import verify_checksums
    from ml.common.runtime import default_paths

    paths = default_paths(runtime=runtime, repo_root=repo_root)
    env = os.environ.copy()
    env.setdefault("TACTICAL_DATA_DIR", str(paths["data_dir"]))
    env.setdefault("TACTICAL_PROCESSED_DIR", str(paths["processed_dir"]))
    env.setdefault("TACTICAL_ARTIFACTS_DIR", str(paths["artifacts_dir"]))

    print("\n[2/4] Resolved Runtime Paths:", flush=True)
    print(f"  TACTICAL_DATA_DIR      : {env['TACTICAL_DATA_DIR']}", flush=True)
    print(f"  TACTICAL_PROCESSED_DIR : {env['TACTICAL_PROCESSED_DIR']}", flush=True)
    print(f"  TACTICAL_ARTIFACTS_DIR : {env['TACTICAL_ARTIFACTS_DIR']}", flush=True)

    processed_dir = Path(env["TACTICAL_PROCESSED_DIR"])
    has_processed = (processed_dir / "manifest.json").exists()

    if args.check_only:
        print("\n[3/4] Check-only mode: skipping dataset download/export.", flush=True)
        if has_processed:
            errs = verify_checksums(processed_dir)
            print(
                f"  Checksum verification: {'PASS' if not errs else f'FAIL ({len(errs)} errors)'}",
                flush=True,
            )
    elif args.build_data or not has_processed:
        print("\n[3/4] Building standardized dataset inside runtime...", flush=True)
        subprocess.run(
            [sys.executable, str(repo_root / "scripts" / "pull_datasets.py")], env=env, check=True
        )
        subprocess.run(
            [
                sys.executable,
                "-m",
                "ml.data_ops.export",
                "--workers",
                str(args.workers),
            ],
            cwd=str(repo_root),
            env=env,
            check=True,
        )
    else:
        print("\n[3/4] Existing processed dataset detected; verifying checksums...", flush=True)
        errs = verify_checksums(processed_dir)
        if errs:
            print("[FAIL] Checksum errors detected:", flush=True)
            for err in errs[:10]:
                print(f"  - {err}", flush=True)
            return 1
        print("  [PASS] All processed file checksums verified.", flush=True)

    print("\n[4/4] Running scripts/verify_env.py...", flush=True)
    proc = subprocess.run(
        [sys.executable, str(repo_root / "scripts" / "verify_env.py")],
        cwd=str(repo_root),
        env=env,
        check=False,
    )
    return int(proc.returncode)


if __name__ == "__main__":
    raise SystemExit(main())
