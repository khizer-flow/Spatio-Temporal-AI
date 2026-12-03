# Tactical-AI — Project Bootstrap & Planning Specification

## 1. Project Identity & Current State

* **Repository:** `https://github.com/khizer-flow/Spatio-Temporal-AI.git`
* **Project Name:** Tactical-AI — Counterfactual Spatio-Temporal Graph Neural Network (ST-GNN) Framework for Football Expected Threat (xT) & Player Ghosting
* **Academic Context:** Senior Capstone (FYP), BSCS — COMSATS University Islamabad, Abbottabad Campus
* **Team Members:** Khizer Jahangir Khan (`FA23-BCS-040`), Danial Talat (`FA23-BCS-014`), Taha Amir (`FA23-BCS-056`)
* **Supervisor:** Dr. Fiaz Gul Khan
* **Current State:** Fresh repository. Zero code written, no environment configured, and no datasets downloaded yet.
* **Authoritative Reference Files:** The repository root contains the team's official FYP Scope/Proposal **PDF** and **DOCX** files. **Read both files completely before finalizing any documentation or roadmap.** If anything in this brief conflicts with the official FYP PDF/DOCX, the official FYP documents take precedence.

---

## 2. Target System Architecture & Tech Stack

### 2.1 Core Machine Learning & Graph Engine (`ml/`)

* **Ingestion & Standardization:** `kloppy`, `pandas`, `numpy`, `scipy` to normalize heterogeneous multi-agent tracking feeds (Metrica Sports 25Hz, SkillCorner 10Hz) into a unified pitch coordinate system ($105\text{m} \times 68\text{m}$) and frame rate.
* **Dynamic Pitch Graph Representation:** Construct frame-level spatial graphs $G_t = (V_t, E_t)$ where nodes $V_t$ represent all active players and the ball (position, velocity, acceleration, team affiliation, role/possession flags) and edges $E_t$ encode spatial proximity, passing lanes, and defensive pressure vectors.
* **Model Architecture:** Spatio-Temporal Graph Neural Network (ST-GNN) implemented in **PyTorch** and **PyTorch Geometric (PyG)** to predict continuous Expected Threat (xT) / spatial control.
* **Counterfactual "Player Ghosting" Engine:** Perturbs selected defender/attacker node coordinates $(x, y)$, recomputes affected graph edges, and runs forward inference to quantify $\Delta\text{xT}$ (tactical impact of alternative positioning).
* **Serialization:** Persist trained weights as PyTorch `.pt` (`state_dict`) and TorchScript (`torch.jit.script`) artifacts for low-latency inference.

### 2.2 Backend Architecture (`backend/`)

* **Framework & Runtime:** **FastAPI** + **Uvicorn** (async ASGI) + **Pydantic** strict schema validation.
* **DataOps Strategy:** No traditional RDBMS (MySQL/PostgreSQL) for frame-level telemetry. Store preprocessed match frames in RAM-cached flat files (`.parquet` / `.npz` / `.jsonl`) and load the trained `.pt` ST-GNN directly into memory at server startup.
* **Performance Target:** Sub-200ms end-to-end API latency for counterfactual perturbation queries.

### 2.3 Frontend Architecture (`frontend/`)

* **Framework:** **Next.js** (App Router, TypeScript, Tailwind CSS).
* **Visualization:** 2D HTML5 Canvas pitch rendering 22 players + ball at 60 FPS, interactive drag-and-drop player ghosting controls, real-time xT heatmaps/delta overlays, and synchronized match playback.

### 2.4 Hardware & Storage Constraints

* **Compute Portability:** Local development runs on Windows (Intel Core i7-10700K, 32 GB RAM, AMD Radeon RX 580 — **no local NVIDIA CUDA GPU**). Install CPU-compatible PyTorch + PyG locally for fast development, testing, and debugging, while keeping all ML code strictly device-agnostic (`device = torch.device("cuda" if torch.cuda.is_available() else "cpu")`) so heavy training notebooks/scripts run seamlessly on Google Colab, Kaggle, or cloud CUDA GPUs.
* **Disk Management:** Support an environment variable `TACTICAL_DATA_DIR` (defaulting to `./data`) so multi-gigabyte raw tracking/video files can be stored on a secondary drive (e.g., `D:\tactical-ai-data`) without filling up a 256 GB primary SSD.

---

## 3. Target Monorepo Directory Structure

Create the following clean repository layout during Phase 0:

```text
Spatio-Temporal-AI/
├── AGENTS.md                   # Operating manual for AI coding agents (agy / Codex)
├── DOCUMENTATION.md            # System architecture, math specs, API contracts, setup guide
├── TRACKING.md                 # Project phases, task board, team ownership, blockers
├── RESULTS.md                  # Experiment ledger, baseline & ST-GNN metrics, latency logs
├── README.md                   # Clean public-facing project overview & quickstart
├── .gitignore                  # Strictly blocks data/, *.pt, *.mp4, .env, caches
├── .env.example                # TACTICAL_DATA_DIR, API ports, device config template
├── requirements.txt            # Core Python ML + Backend dependencies (pinned/clean)
├── pyproject.toml              # Project metadata, ruff/pytest configuration
├── docs/                       # Reference FYP PDF/DOCX & diagrams
├── scripts/
│   ├── pull_datasets.py        # Automated download for Metrica & SkillCorner open data
│   └── verify_env.py           # Verifies Python, PyTorch, PyG, kloppy, FastAPI, Node
├── data/                       # Gitignored (except data/README.md)
│   ├── README.md               # Dataset licensing, directory layout, env var instructions
│   ├── raw/                    # Untouched Metrica & SkillCorner downloads
│   └── processed/              # Standardized Parquet/NPZ frames & PyG graph caches
├── ml/
│   ├── data_ops/               # Kloppy loaders, resampling, velocity/pitch normalization
│   ├── graphs/                 # Dynamic graph builder G_t = (V_t, E_t)
│   ├── models/                 # Baseline xT models & ST-GNN architectures
│   ├── counterfactual/         # Player ghosting perturbation engine
│   └── evaluation/             # Match-level splitters, metrics, calibration checks
├── backend/
│   ├── app/
│   │   ├── main.py             # FastAPI entry point & RAM preloading lifespan
│   │   ├── schemas.py          # Pydantic request/response contracts
│   │   └── routers/            # Match telemetry & counterfactual endpoints
│   └── tests/                  # Pytest API & latency verification tests
└── frontend/                   # Next.js (TypeScript + Tailwind) tactical dashboard
```

---

## 4. Phase 0 Execution Plan (Strict Step-by-Step Instructions for `agy`)

Execute **only Phase 0** right now. Do **not** build the ST-GNN model, FastAPI endpoints, or Next.js UI yet.

### Step 1: Ingest Reference Specifications

1. Locate and extract all text from the FYP **PDF** and **DOCX** files in the repository.
2. Identify every required module, evaluation rubric, functional/non-functional requirement, target metric, and deadline from those official documents.
3. Move or reference those docs cleanly under `docs/` (confirm whether they should stay tracked in git or remain local).

### Step 2: Repository Skeleton & Environment Setup

1. Create the directory structure above and a strict `.gitignore` covering:
   * `data/raw/`, `data/processed/`, `*.mp4`, `*.avi`, `*.csv` (inside `data/`), `*.parquet`, `*.npz`, `*.pt`, `*.pth`, `.venv/`, `node_modules/`, `.next/`, `.env`, `__pycache__/`.
2. Create a Python virtual environment (`.venv`) using Python 3.10 or 3.11 (avoid bleeding-edge versions that lack prebuilt PyTorch Geometric wheels on Windows).
3. Install core dependencies (`torch`, `torch_geometric`, `kloppy`, `numpy`, `pandas`, `scipy`, `scikit-learn`, `fastapi`, `uvicorn`, `pydantic`, `pyarrow`, `pytest`, `ruff`) and freeze clean top-level dependencies into `requirements.txt`.
4. Write and run `scripts/verify_env.py` to confirm all libraries import cleanly, report versions, print CPU/CUDA status, and verify Node.js/npm availability for the future Next.js frontend.

### Step 3: Author the 4 Mandatory Governance & Living Documents

Populate each file thoroughly using both this brief and the extracted FYP PDF/DOCX specs (no empty stubs or generic placeholders):

1. **`AGENTS.md` (AI Agent Operating Manual):**
   * **Purpose:** Persistent context loaded by `agy`, Codex CLI, or any coding agent in future sessions.
   * **Must Include:**
     * Repo layout & module ownership map.
     * Strict coding standards (type hints, Pydantic schemas, docstrings, `ruff` formatting, `pytest` requirements).
     * **ML Integrity Rules:** Strict match-level train/val/test splitting (never split random frames from the same match across train and test — zero data leakage), deterministic seeds, always benchmark against a simple baseline before optimizing complex GNNs.
     * **Data & Licensing Guardrails:** Never commit raw tracking data, videos, or proprietary/competition datasets to git. Always resolve data paths via `TACTICAL_DATA_DIR`.
     * **Hardware Guardrails:** Keep PyTorch code device-agnostic (`cpu`/`cuda`), batch/stream large tracking files instead of blowing past 32 GB RAM.
     * **Documentation Sync Rule:** Every completed task or experiment **must** update `TRACKING.md` and `RESULTS.md` before finishing a commit.
     * Standard CLI commands for running tests, linting, dataset pulls, backend server, and evaluation.

2. **`DOCUMENTATION.md` (Master Technical Specification):**
   * **Must Include:**
     * System overview & end-to-end data flow diagram (ASCII/Mermaid): Raw Tracking $\rightarrow$ `kloppy` Standardization $\rightarrow$ Pitch Graph $G_t=(V_t, E_t)$ $\rightarrow$ ST-GNN / Counterfactual Engine $\rightarrow$ FastAPI (RAM-cached) $\rightarrow$ Next.js 60 FPS Canvas.
     * Exact alignment with every module and requirement extracted from the FYP PDF/DOCX.
     * Mathematical specification of node features $V_t$, edge features $E_t$, target Expected Threat (xT) formulation, and counterfactual perturbation $\Delta \text{xT}$.
     * Draft REST API contract (`GET /health`, `GET /matches`, `GET /matches/{id}/frames`, `POST /counterfactual/simulate`) with Pydantic payload outlines.
     * Local setup & multi-machine git sync workflow (Windows desktop + laptop).

3. **`TRACKING.md` (Living Roadmap & Sprint Tracker):**
   * **Must Include:**
     * Phase-by-phase breakdown aligned with FYP defense milestones (Phase 0: Bootstrap & Data Pull, Phase 1: DataOps & `kloppy` Standardization, Phase 2: Graph Builder & Baseline xT Model, Phase 3: ST-GNN Training & Validation, Phase 4: Counterfactual Ghosting Engine, Phase 5: FastAPI Backend & Next.js Dashboard, Phase 6: Evaluation, Benchmarking & Final Thesis Polish).
     * Granular checkboxes (`[ ]`, `[/]`, `[x]`), assigned owner slots (`Khizer`, `Danial`, `Taha`), dependencies, and a "Current Active Sprint / Blockers / Changelog" section at the top.

4. **`RESULTS.md` (Experiment & Benchmark Ledger):**
   * **Must Include:**
     * Standardized tables ready to log every experiment reproducibly (Experiment ID, Date, Git Commit, Dataset Split, Model/Config, Metrics, Notes).
     * Dedicated sections for:
       1. **Data Inventory & Ingestion Audit** (matches pulled, frame counts, sampling rate, missing-ball %, coordinate validation).
       2. **xT Baseline vs. ST-GNN Model Benchmarks** (Brier score, ROC-AUC, Log Loss, MSE/MAE on strictly held-out test matches).
       3. **Counterfactual Plausibility & Ablation Tests** (sanity checks verifying moving a defender closer to a passing lane reduces xT).
       4. **System Performance & Latency Benchmarks** (RAM footprint, `.pt` vs. TorchScript inference time in ms, FastAPI p50/p95 latency vs. the `<200ms` target).

### Step 4: Pull & Verify Open-Source Datasets

1. Write `scripts/pull_datasets.py` to download legal, public football tracking datasets into `${TACTICAL_DATA_DIR}/raw/` (never tracked in git):
   * **Metrica Sports Open Data** (`https://github.com/metrica-sports/sample-data` — 3 full matches at 25Hz).
   * **SkillCorner Open Data** (`https://github.com/SkillCorner/opendata` — broadcast tracking matches at 10Hz).
2. Run a quick read-only ingestion smoke test using `kloppy` on 1 Metrica match and 1 SkillCorner match to confirm coordinate loading works cleanly.
3. Log the exact dataset inventory (match count, frame counts, fps, disk size) into `RESULTS.md` Section 1.

### Step 5: Verify, Commit & Stop for Review

1. Run `git status` and double-check that **zero raw dataset files** are staged.
2. Commit the Phase 0 setup cleanly to `main` (do not push until the user reviews or unless explicitly instructed).
3. Present a concise Phase 0 completion report summarizing:
   * Environment verification results.
   * Key requirements extracted from the FYP PDF/DOCX.
   * Dataset inventory pulled and verified.
   * Proposed **Phase 1 Plan** awaiting approval.

---

## How to Launch This in `agy`

Drop your FYP **PDF**, **DOCX**, and the **`INITIAL_BRIEF.md`** file above into the root of `Spatio-Temporal-AI`, then paste this prompt into `agy`:

```text
Read `INITIAL_BRIEF.md` along with the FYP PDF and DOCX files in this repository.
Execute ONLY Phase 0 (Steps 1 through 5) strictly in order:
1. Extract all technical requirements and milestones from the PDF and DOCX.
2. Scaffold the repo structure, strict `.gitignore`, Python `.venv`, and `scripts/verify_env.py`.
3. Generate comprehensive, high-signal versions of `AGENTS.md`, `DOCUMENTATION.md`, `TRACKING.md`, and `RESULTS.md` grounded in both `INITIAL_BRIEF.md` and our FYP documents.
4. Build and run `scripts/pull_datasets.py` to pull Metrica Sports Open Data and SkillCorner Open Data into the gitignored `data/raw/` folder, verify 1 match from each with `kloppy`, and log the dataset stats in `RESULTS.md`.
5. Stop after Phase 0—do NOT write ML models, FastAPI endpoints, or Next.js code yet. Report the verification results and propose our Phase 1 execution plan for review.
```

Once `agy` finishes Phase 0 and gives you the verification report, paste it here if you want to audit the generated `AGENTS.md` and `DOCUMENTATION.md` before kicking off Phase 1.
