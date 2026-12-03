"""Environment verification utility for Tactical-AI.

Checks Python version, core ML/API package imports, CPU/CUDA hardware status
(including NVIDIA GPU mismatch detection), PyTorch Geometric message-passing
execution, `TACTICAL_DATA_DIR` configuration, disk space, and Node.js tooling.
"""

from __future__ import annotations

import importlib
import os
import shutil
import subprocess
import sys
from pathlib import Path

from dotenv import load_dotenv

REQUIRED_PACKAGES: list[tuple[str, str]] = [
    ("torch", "torch"),
    ("torch_geometric", "torch_geometric"),
    ("kloppy", "kloppy"),
    ("numpy", "numpy"),
    ("pandas", "pandas"),
    ("scipy", "scipy"),
    ("scikit-learn", "sklearn"),
    ("fastapi", "fastapi"),
    ("uvicorn", "uvicorn"),
    ("pydantic", "pydantic"),
    ("pydantic-settings", "pydantic_settings"),
    ("pyarrow", "pyarrow"),
    ("python-dotenv", "dotenv"),
    ("httpx", "httpx"),
    ("tqdm", "tqdm"),
    ("pytest", "pytest"),
    ("ruff", "ruff"),
]


def _get_pkg_version(import_name: str) -> str:
    """Import a module and return its version string or an error marker."""
    try:
        mod = importlib.import_module(import_name)
    except Exception as exc:  # noqa: BLE001
        return f"MISSING ({exc})"

    if import_name == "dotenv":
        from importlib.metadata import version

        return version("python-dotenv")
    if hasattr(mod, "__version__"):
        return str(mod.__version__)
    try:
        from importlib.metadata import version

        return version(import_name)
    except Exception:  # noqa: BLE001
        return "installed (version unknown)"


def _check_nvidia_smi() -> str | None:
    """Return GPU info from nvidia-smi if available, else None."""
    exe = shutil.which("nvidia-smi")
    if not exe:
        return None
    try:
        proc = subprocess.run(
            [exe, "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            return proc.stdout.strip()
    except Exception:  # noqa: BLE001
        return None
    return None


def _check_directml() -> str:
    """Probe optional torch_directml availability."""
    try:
        dml = importlib.import_module("torch_directml")
        return f"available ({dml.device()})"
    except ImportError:
        return "not installed (optional)"


def _run_pyg_smoke_test(repo_root: Path) -> tuple[bool, str]:
    """Run a device-agnostic 23-node PyTorch Geometric pitch graph smoke test."""
    if str(repo_root) not in sys.path:
        sys.path.insert(0, str(repo_root))

    import torch
    from torch_geometric.data import Data
    from torch_geometric.nn import SAGEConv

    from ml.common.device import resolve_device

    device = resolve_device()
    num_nodes = 23  # 22 players + 1 ball
    x = torch.randn((num_nodes, 8), dtype=torch.float32, device=device)

    # Complete directed graph excluding self-loops (23 * 22 = 506 edges)
    src = []
    dst = []
    for i in range(num_nodes):
        for j in range(num_nodes):
            if i != j:
                src.append(i)
                dst.append(j)
    edge_index = torch.tensor([src, dst], dtype=torch.long, device=device)
    graph = Data(x=x, edge_index=edge_index)

    conv = SAGEConv(in_channels=8, out_channels=4).to(device)
    with torch.no_grad():
        out = conv(graph.x, graph.edge_index)

    ok = out.shape == (num_nodes, 4) and out.device.type == device.type
    detail = f"device={device}, nodes={graph.num_nodes}, edges={graph.num_edges}, out_shape={tuple(out.shape)}"
    return ok, detail


def _check_cli_tool(tool_name: str, args: list[str]) -> str:
    """Check availability and version string for an external CLI tool."""
    exe = shutil.which(tool_name)
    if not exe:
        return "MISSING"
    try:
        proc = subprocess.run([exe, *args], capture_output=True, text=True, timeout=10, check=False)
        if proc.returncode == 0:
            return proc.stdout.strip().splitlines()[0]
        return f"ERROR (exit {proc.returncode})"
    except Exception as exc:  # noqa: BLE001
        return f"ERROR ({exc})"


def main() -> int:
    """Verify Python packages, PyTorch/PyG device execution, storage, and Node.js."""
    repo_root = Path(__file__).resolve().parent.parent
    load_dotenv(repo_root / ".env")

    print("=" * 72)
    print("Tactical-AI Environment Verification")
    print("=" * 72)
    print(f"Repo Root      : {repo_root}")
    print(f"Python Exec    : {sys.executable}")
    print(f"Python Version : {sys.version.split()[0]}")

    if sys.version_info < (3, 10) or sys.version_info >= (3, 13):
        print("[WARN] Recommended Python version is 3.10 or 3.11 for PyG Windows wheels.")

    print("\n--- Core Python Dependencies ---")
    missing_count = 0
    for pkg_label, import_name in REQUIRED_PACKAGES:
        ver = _get_pkg_version(import_name)
        status = "OK" if not ver.startswith("MISSING") else "FAIL"
        if status == "FAIL":
            missing_count += 1
        print(f"  [{status:4s}] {pkg_label:<20s} {ver}")

    if missing_count > 0:
        print(f"\n[FAIL] {missing_count} required Python package(s) missing.")
        return 1

    import torch

    print("\n--- Hardware & Accelerator Status ---")
    nvidia_info = _check_nvidia_smi()
    cuda_available = torch.cuda.is_available()
    dml_status = _check_directml()
    print(f"  nvidia-smi GPU : {nvidia_info or 'Not detected'}")
    print(f"  torch.cuda     : {cuda_available} (torch={torch.__version__})")
    print(f"  torch_directml : {dml_status}")

    if cuda_available:
        gpu_name = torch.cuda.get_device_name(0)
        vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
        print(
            f"  Active GPU     : {gpu_name} ({vram_gb:.2f} GB VRAM, CUDA/ROCm {torch.version.cuda})"
        )
        print("  Compute Profile: GPU-Training Ready (AMP enabled)")
    elif nvidia_info:
        print(
            "  [WARN] NVIDIA GPU detected by nvidia-smi, but CPU-only PyTorch is installed!\n"
            "         Reinstall CUDA PyTorch with:\n"
            "         pip install --force-reinstall torch --index-url "
            "https://download.pytorch.org/whl/cu124"
        )
    else:
        print("  Compute Profile: CPU-Dev Mode (device=cpu; code stays CUDA-portable)")

    print(
        "  AMD GPU Guide  : Use CPU locally (Phase 1-2 & baselines) and Colab/Kaggle CUDA for\n"
        "                   Phase 3 ST-GNN training; DirectML (Windows, experimental) or bare-metal\n"
        "                   Linux ROCm (HSA_OVERRIDE_GFX_VERSION=10.3.0) are optional for RX 6600 XT\n"
        "                   (RX 580 gfx803 is unsupported by current ROCm)."
    )

    ok_pyg, pyg_detail = _run_pyg_smoke_test(repo_root)
    print(f"  PyG Smoke Test : {'PASS' if ok_pyg else 'FAIL'} ({pyg_detail})")
    if not ok_pyg:
        return 1

    print("\n--- Storage & Data Directory ---")
    raw_env_dir = os.getenv("TACTICAL_DATA_DIR", "./data")
    data_dir = Path(raw_env_dir)
    if not data_dir.is_absolute():
        data_dir = (repo_root / data_dir).resolve()
    print(f"  TACTICAL_DATA_DIR : {raw_env_dir} -> {data_dir}")
    print(f"  raw/ exists       : {(data_dir / 'raw').exists()}")
    print(f"  processed/ exists : {(data_dir / 'processed').exists()}")

    for drive in ("C:\\", "D:\\"):
        if Path(drive).exists():
            usage = shutil.disk_usage(drive)
            free_gb = usage.free / (1024**3)
            total_gb = usage.total / (1024**3)
            warn = " [LOW SPACE]" if free_gb < 3.0 else ""
            print(
                f"  Drive {drive}          : {free_gb:.2f} GB free / {total_gb:.1f} GB total{warn}"
            )

    print("\n--- Frontend & VCS Tooling ---")
    node_ver = _check_cli_tool("node", ["--version"])
    npm_ver = _check_cli_tool("npm", ["--version"])
    git_ver = _check_cli_tool("git", ["--version"])
    print(f"  Node.js        : {node_ver}")
    print(f"  npm            : {npm_ver}")
    print(f"  git            : {git_ver}")

    if node_ver.startswith(("MISSING", "ERROR")) or npm_ver.startswith(("MISSING", "ERROR")):
        print("[FAIL] Node.js / npm is required for the Next.js frontend.")
        return 1

    print("\n[PASS] Tactical-AI environment verification succeeded.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
