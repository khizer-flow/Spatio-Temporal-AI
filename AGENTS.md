# AGENTS.md — Operating Manual for AI Coding Agents & Contributors

> **Authoritative Context:** This file is loaded at the start of every AI coding session (`agy`, Codex CLI, Claude Code, etc.) and governs all engineering work in **Tactical-AI (`Spatio-Temporal-AI`)**. Where informal notes conflict with the official COMSATS FYP Proposal & Scope documents in `docs/`, **the official FYP documents take precedence**.

---

## 1. Project Identity & Academic Governance

* **Project Title:** *Tactical-AI: A Continuous Spatio-Temporal Graph Neural Framework for Counterfactual Match Simulation, Broadcast Synchronization, and Objective Tactical Auditing*
* **FYP Reference / Group:** `FYP-26F-0143` · Group `FA23-G082` · BSCS Senior Capstone, COMSATS University Islamabad, Abbottabad Campus
* **Supervisor:** Prof. Dr. Fiaz Gul Khan
* **Repository:** `https://github.com/khizer-flow/Spatio-Temporal-AI.git`

### Team & Module Ownership Map

| Member | Reg. No. | Role | Owned Modules & Work Packages |
| :--- | :--- | :--- | :--- |
| **Khizer Jahangir Khan** | `CIIT/FA23-BCS-040/ATD` | Group Leader | `ml/data_ops/` (`WP-02`), `ml/graphs/` & SciPy Voronoi (`WP-03`), `ml/models/` ST-GNN Core & `ml/evaluation/` (`WP-04`) |
| **Danial Talat** | `CIIT/FA23-BCS-014/ATD` | Member | `frontend/` Next.js 14 + TailwindCSS + **React-Konva** 60 FPS Pitch, Counterfactual Drag-and-Drop UI, Tactical HUD, MTV Error Audit UI (`WP-06`), Video Sync UI Integration (`WP-07`) |
| **Taha Amir Hashmi** | `CIIT/FA23-BCS-056/ATD` | Member | `backend/` FastAPI + Pydantic + JWT (`WP-05`), `ml/sync/` OpenCV + Tesseract OCR Adapter (`WP-07`), `ml/counterfactual/` Heuristic Tactical Recommender (`WP-08`) |

---

## 2. Monorepo Directory Map

```text
Spatio-Temporal-AI/
├── AGENTS.md                   # This operating manual
├── DOCUMENTATION.md            # Architecture, math specs, API contracts, GPU desktop setup
├── TRACKING.md                 # Living sprint board, WP-01..WP-10 & 30%/60%/100% milestones
├── RESULTS.md                  # Data audit & reproducible experiment/latency ledger
├── README.md                   # Public overview & 5-minute cross-machine setup
├── INITIAL_BRIEF.md            # Original bootstrap specification
├── .env.example                # Environment template (copy to gitignored .env)
├── .gitignore                  # Blocks data/, weights, videos, .venv/, .env, caches
├── pyproject.toml              # Project metadata, ruff & pytest configuration
├── requirements.txt            # Accelerator-neutral Python dependencies
├── docs/                       # Official FYP PDFs (v2.0 Scope + Portal Proposal)
├── scripts/
│   ├── pull_datasets.py        # Downloads & kloppy-verifies Metrica, SkillCorner, StatsBomb
│   └── verify_env.py           # Verifies Python, PyTorch, PyG, CUDA/CPU, kloppy, Node
├── data/                       # Gitignored except data/README.md and .gitkeep
│   ├── raw/                    # Untouched open-source tracking & event feeds
│   └── processed/              # Standardized 105m x 68m @ 10 Hz Parquet/NPZ & PyG caches
├── ml/
│   ├── data_ops/               # FR-01: Kloppy loaders, 10 Hz resampling, kinematics, Voronoi
│   ├── graphs/                 # FR-02: Dynamic spatial graph builder G_t = (V_t, E_t)
│   ├── models/                 # FR-02: Baseline xT models & PyG ST-GNN architectures
│   ├── counterfactual/         # FR-03/04: Player Ghosting ΔxT, MTV error audit, Heuristic Search
│   ├── sync/                   # FR-05: OpenCV + Tesseract OCR broadcast clock sync adapter
│   └── evaluation/             # Match-level splitters, calibration, directional sanity tests
├── backend/
│   ├── app/                    # FR-06: FastAPI lifespan, JWT auth, Pydantic schemas, routers
│   └── tests/                  # Pytest API, schema, and <200ms latency tests
└── frontend/                   # FR-06: Next.js 14 + TailwindCSS + React-Konva 60 FPS UI
```

---

## 3. Strict Coding & Testing Standards

1. **Python Version & Environment:** Target Python **3.11** (`>=3.10,<3.13`). Never upgrade to 3.13+ locally if PyG wheels are unavailable for that version.
2. **Type Annotations & Validation:**
   * All new Python functions, methods, and dataclasses must carry complete PEP 484 / `from __future__ import annotations` type hints.
   * All API request/response payloads and configuration objects must use strict **Pydantic v2** models (`pydantic>=2.0`, `pydantic-settings`).
3. **Docstrings & Comments:** Every public module, class, and function requires a concise docstring stating inputs, outputs, coordinate units, and invariants. Comment the *why*, not the *what*.
4. **Formatting & Linting (`ruff`):**
   * Run `ruff check .` and `ruff format --check .` before every commit. Line length = `100`.
5. **Testing & Coverage (`pytest`):**
   * Per Official NFR (`Reliability / maintainability`), DataOps coordinate normalization and kinematic transforms in `ml/data_ops/` **must maintain $\ge 85\%$ unit test coverage** with explicit zero-boundary-violation checks on the $105\text{m} \times 68\text{m}$ domain.
   * Never mock away coordinate transformations or schema validators when testing DataOps/API contracts.

---

## 4. ML, Spatial & Causal Integrity Rules (Non-Negotiable)

1. **Zero Data Leakage (Strict Match-Level Splitting):**
   * Tracking frames are temporally autocorrelated at 10 Hz. **NEVER** randomly split frames or possession sequences from the same match across `train`, `val`, and `test`.
   * Every split in `ml/evaluation/` must group strictly by `match_id` (and verify zero `match_id` overlap with an automated assertion).
2. **Canonical Coordinate & Temporal Invariant:**
   * **Pitch Dimensions:** $105.0\text{ m} \times 68.0\text{ m}$.
   * **Origin:** `(0.0, 0.0)` at the **exact center spot** ($x \in [-52.5, +52.5]$, $y \in [-34.0, +34.0]$).
   * **Attacking Direction:** Team in possession normalized to attack toward **$+x$** (right goal at $x = +52.5$) or explicitly encoded via direction-invariant relative features—document whichever convention each tensor uses and verify zero coordinate inversion errors across all $>750,000$ frames (`OBJ-01`).
   * **Sampling Rate:** Standardized **10 Hz** ($\Delta t = 0.1\text{ s}$). Metrica 25 Hz feeds must be cleanly resampled/anti-aliased to 10 Hz without introducing NaN velocity spikes.
3. **Deterministic Reproducibility:**
   * Seed Python `random`, `numpy`, and `torch` (CPU + CUDA) with `RANDOM_SEED` (`42` by default) in every training and evaluation script.
4. **Baseline-First Discipline:**
   * Never jump straight to a deep ST-GNN without first training and logging a fast, interpretable baseline (e.g., Logistic Regression / LightGBM / MLP over spatial + Voronoi features, or discrete grid xT) on the exact same match-level split in `RESULTS.md`.
5. **Causal & Counterfactual Sanity Checks:**
   * All counterfactual models (`ΔxT`, `MTV`, Auto-Optimize) must pass directional plausibility tests (e.g., moving a defender closer to an active passing lane or ball carrier reduces $\text{xT}$; clearing the lane increases $\text{xT}$) and explicitly log confounder controls (scoreline, match minute/fatigue, possession state) via `DoWhy` / `EconML` when estimating substitution/tactical effects.

---

## 5. Data, Licensing & Storage Guardrails

1. **Path Resolution:** NEVER hardcode `C:\...` or `D:\...` paths in `ml/`, `backend/`, or `scripts/`. Always read `TACTICAL_DATA_DIR` from environment / `.env` (defaulting to `./data`).
2. **Low Primary SSD Protection:** On machines with constrained `C:\` space, keep `.venv`, `.cache/`, and `data/` on `D:\` (or secondary storage) via `TACTICAL_DATA_DIR`.
3. **Git Hygiene:**
   * NEVER commit `data/raw/`, `data/processed/`, `.pt`, `.pth`, `.onnx`, `.parquet`, `.npz`, `.mp4`, or `.env`.
   * Before every commit, run `git status` and confirm no data or weight files appear in staged/untracked lists.
4. **Academic Licensing:** Use only officially released open-source repositories (Metrica Sports Sample Data, SkillCorner Open Data, StatsBomb Open Data). Do not scrape commercial feeds or commit proprietary club data.

---

## 6. Cross-Machine Hardware Guardrails (CPU Laptop $\leftrightarrow$ NVIDIA GPU Desktop)

This repository is developed across **CPU-only laptops** (for coding, DataOps, FastAPI, Next.js, and unit tests) and a **CUDA-enabled NVIDIA GPU Desktop PC** (for ST-GNN training and latency benchmarking). Every contributor and agent **must** obey:

1. **Accelerator-Neutral `requirements.txt`:** Never write `+cpu` local version tags or `--index-url https://download.pytorch.org/whl/cpu` into `requirements.txt`, so GPU Desktop installs never accidentally overwrite CUDA PyTorch.
2. **Device-Agnostic PyTorch Code:**
   * Always resolve device dynamically:
     ```python
     device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
     ```
   * Never call `.cuda()` directly; always use `.to(device)`.
3. **Portable Checkpoint Serialization & Loading:**
   * Always load checkpoints with:
     ```python
     state = torch.load(ckpt_path, map_location=device, weights_only=True)
     ```
     so weights trained on the GPU Desktop load seamlessly on CPU laptops for FastAPI inference and evaluation.
   * Export production inference weights as both `.pt` (`state_dict`) and TorchScript (`torch.jit.script` / `trace`) for sub-200 ms CPU/GPU serving.
4. **Memory & VRAM Efficiency:**
   * Never load all 13+ full-match tracking feeds into RAM simultaneously. Stream match-by-match and store compact `.parquet` / `.npz` shards.
   * When training ST-GNNs on GPU, parameterize `batch_size` and temporal window length ($20\text{–}50$ frames, per FYP Risk Mitigation table), enable `pin_memory=torch.cuda.is_available()`, and guard AMP via `torch.amp.autocast(device_type=device.type, enabled=(device.type == "cuda"))`.

---

## 7. Documentation Sync Rule

Before concluding **any** task, PR, or experiment:
1. Update **`TRACKING.md`** (check off completed items, add any blockers, update Changelog).
2. If you ran data audits, model training, ablations, or latency benchmarks, log exact reproducible metrics, git commit hash, split ID, and hardware device into **`RESULTS.md`**.
3. If you changed schemas, endpoints, or architecture, update **`DOCUMENTATION.md`**.

---

## 8. Standard CLI Playbook

```bash
# 1. Verify Python, PyTorch/PyG (CPU or CUDA), kloppy, Node, and disk space
python scripts/verify_env.py

# 2. Download & verify Metrica + SkillCorner + StatsBomb 360 datasets
python scripts/pull_datasets.py
python scripts/pull_datasets.py --verify-only   # Re-run kloppy & inventory checks only

# 3. Lint & format check (must pass before commit)
ruff check .
ruff format --check .

# 4. Run unit & integration tests (Phase 1+)
pytest

# 5. Start FastAPI backend locally (Phase 5+)
uvicorn backend.app.main:app --host 127.0.0.1 --port 8000 --reload
```
