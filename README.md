# Tactical-AI (`Spatio-Temporal-AI`)

> **Tactical-AI: A Continuous Spatio-Temporal Graph Neural Framework for Counterfactual Match Simulation, Broadcast Synchronization, and Objective Tactical Auditing**  
> COMSATS University Islamabad, Abbottabad Campus · BSCS Senior Capstone (`FYP-26F-0143` · Group `FA23-G082`)  
> **Team:** Khizer Jahangir Khan (`FA23-BCS-040`) · Danial Talat (`FA23-BCS-014`) · Taha Amir Hashmi (`FA23-BCS-056`)  
> **Supervisor:** Prof. Dr. Fiaz Gul Khan

---

## Overview

Traditional football analytics rely on discrete on-ball event logs, leaving ~95% of off-ball spatial movement unmeasured. **Tactical-AI** models the entire 22-player + ball system as a continuous spatio-temporal graph at 10 Hz on a canonical $105\text{m} \times 68\text{m}$ pitch:

1. **DataOps & Kinematic Engine (`FR-01`):** Standardizes Metrica (25 Hz), SkillCorner (10 Hz), and StatsBomb 360 feeds via `kloppy`, computing smoothed velocities, accelerations, and clipped `scipy` Voronoi pitch control.
2. **ST-GNN Threat Core (`FR-02`):** Predicts continuous Expected Threat ($\text{xT}$) from dynamic spatial graphs $G_t = (V_t, E_t)$ in PyTorch Geometric.
3. **Counterfactual Ghosting & MTV Error Audit (`FR-03`):** Drag-and-drop player perturbation to quantify $\Delta\text{xT}$, Voronoi $\Delta\text{m}^2$, and confounder-adjusted **Marginal Tactical Value (MTV)** error trails in `<200 ms`.
4. **Automated Tactical Recommender (`FR-04`):** Heuristic/beam search evaluating formation adjustments and bench substitutions to surface Top-3 interventions.
5. **Broadcast Video Synchronization (`FR-05`):** OpenCV + Tesseract OCR scoreboard clock parser aligning broadcast video with tracking frames within `±0.5 s`.
6. **Interactive Tactical Dashboard (`FR-06`):** FastAPI + Uvicorn backend paired with a Next.js 14 + React-Konva 60 FPS web interface.

---

## Repository Structure

```text
Spatio-Temporal-AI/
├── AGENTS.md               # Operating manual for AI coding agents & team standards
├── DOCUMENTATION.md        # Architecture, math formulations, API contracts, GPU setup
├── TRACKING.md             # Sprint tracker mapped to WP-01..WP-10 & 30%/60%/100% defenses
├── RESULTS.md              # Verified dataset audit & reproducible experiment ledger
├── docs/                   # Official COMSATS FYP Proposal & Scope PDFs
├── scripts/
│   ├── pull_datasets.py    # Automated Metrica, SkillCorner & StatsBomb 360 downloader + audit
│   └── verify_env.py       # Python, PyTorch/PyG (CPU/CUDA), kloppy, storage & Node checks
├── data/                   # Gitignored raw/ & processed/ (resolved via TACTICAL_DATA_DIR)
├── ml/                     # DataOps, pitch graphs, ST-GNN models, counterfactuals, video sync
├── backend/                # FastAPI async inference & telemetry server
└── frontend/               # Next.js 14 + TailwindCSS + React-Konva 60 FPS tactical dashboard
```

---

## Quickstart & Cross-Machine Setup (Local CPU / AMD Desktop $\leftrightarrow$ Cloud CUDA)

All ML code is strictly device-agnostic via `ml.common.device.resolve_device()`. Local machines (Intel CPU laptop and Windows Desktop with i7-10700K / 32 GB RAM / AMD RX 580 or RX 6600 XT) run Phase 1–2 DataOps, baselines, and FastAPI on **CPU**; heavy Phase 3 ST-GNN training runs on **Google Colab / Kaggle CUDA GPUs**.

### Option A: Local Windows Desktop / Laptop (CPU-Dev Mode)

```bash
git clone https://github.com/khizer-flow/Spatio-Temporal-AI.git
cd Spatio-Temporal-AI
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1

# 1. Install CPU PyTorch FIRST, then accelerator-neutral dependencies
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt

# 2. Configure environment & verify Python, PyG, kloppy, and Node
copy .env.example .env
python scripts/verify_env.py

# 3. Pull all open datasets (Metrica + all 20 SkillCorner + StatsBomb 360)
python scripts/pull_datasets.py
```

> **AMD GPU Notes:** RX 580 (`gfx803`) has no current ROCm support. On an RX 6600 XT (`gfx1032`), `torch-directml` on Windows (experimental; PyG scatter ops may fall back to CPU) or native ROCm on bare-metal Linux (`HSA_OVERRIDE_GFX_VERSION=10.3.0`) are optional, while Colab/Kaggle CUDA remains the primary path for ST-GNN training.

### Option B: Cloud CUDA Training (Google Colab / Kaggle)

```bash
pip install torch --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements.txt
python scripts/verify_env.py
```

---

## Governance & Documentation

* Read [AGENTS.md](AGENTS.md) before modifying code or training models.
* See [DOCUMENTATION.md](DOCUMENTATION.md) for the mathematical specification and API contracts.
* Track sprint progress in [TRACKING.md](TRACKING.md) and benchmark numbers in [RESULTS.md](RESULTS.md).
