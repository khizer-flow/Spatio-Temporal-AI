# TRACKING.md — Tactical-AI Living Roadmap & Sprint Board

> **FYP Reference:** `FYP-26F-0143` · Group `FA23-G082` · COMSATS University Islamabad, Abbottabad Campus  
> **Supervisor:** Prof. Dr. Fiaz Gul Khan  
> **Team:** Khizer Jahangir Khan (`FA23-BCS-040`, Group Leader), Danial Talat (`FA23-BCS-014`), Taha Amir Hashmi (`FA23-BCS-056`)

---

## Active Sprint Status & Blockers

* **Current Phase:** Phase 1 Complete — Ready for Phase 2 (`Dynamic Pitch Graph Builder & Baseline xT` on Desktop PC / Cloud)
* **Immediate Evaluation Target:** **30% FYP Defense** (Phase 1 DataOps complete across `1.35M` 10 Hz frames; next: Phase 2 PyG pitch graph builder + baseline xT, early Phase 3 ST-GNN loss curves, preliminary FastAPI skeleton)
* **Hardware / Storage Note:**
  * Local development runs on CPU (Intel 11th-gen laptop ~16 GB RAM; Desktop i7-10700K / 32 GB RAM with AMD RX 580 upgrading to RX 6600 XT — no local NVIDIA CUDA).
  * Heavy Phase 3 ST-GNN training runs on **Google Colab / Kaggle CUDA GPUs** (optional RX 6600 XT experimental DirectML or bare-metal Linux ROCm).
  * Canonical local working copy is **`D:\Spatio-Temporal-AI`** (`450+ GB` free on `D:\`) to protect constrained `C:\` SSD space.
* **Open Blockers:** None (all 3 open-source datasets downloaded and verified with `kloppy`).

### Changelog

* **2026-12-03 (Phase 1):** Implemented full `ml/data_ops/` pipeline (`config.py`, `schemas.py`, `ingest.py`, `transforms.py`, `kinematics.py`, `resample.py`, `ball_state.py`, `events.py`, `voronoi.py`, `export.py`), shared `ml/common/` utilities (`device.py`, `integrity.py`, `runtime.py`), `ml/evaluation/splits.py`, cloud bootstrap/packaging (`scripts/cloud_bootstrap.py`, `scripts/package_processed.py`, `notebooks/cloud_quickstart.ipynb`), and 36 pytest tests (**91.6%** coverage on `ml/data_ops/`). Fixed `kloppy==3.19.1` Metrica CSV Y-axis flip (reducing event-to-ball alignment error from `~35 m` to `0.47–0.52 m`). Exported all **23** continuous tracking matches (`3` Metrica + `20` SkillCorner = `1,352,639` standardized 10 Hz frames, `728,166` strict `alive` frames, `0` direction mismatches, `0` checksum errors), generated `configs/splits/split_v1.json` (`15/4/4`), and pushed to `origin/main` for Desktop PC handoff.
* **2026-12-03 (Phase 0):** Initialized repository, organized official FYP PDFs into `docs/`, configured `D:\Spatio-Temporal-AI` Python 3.11 environment + CUDA-portable `requirements.txt`, authored `AGENTS.md` / `DOCUMENTATION.md` / `TRACKING.md` / `RESULTS.md`, and pulled + verified Metrica (3 matches), SkillCorner (11/20 matches; `20` via `--skillcorner-all`), and StatsBomb 360 (5 matches) totaling `879,358` 10 Hz equivalent frames.

---

## Milestone Alignment Matrix (COMSATS Rubric $\leftrightarrow$ Work Packages)

| COMSATS Milestone | Official Planned Deliverables | Mapped Roadmap Phases & Work Packages |
| :--- | :--- | :--- |
| **10% – Proposal & Feasibility** | Scope & Feasibility doc v2.0, 6-module architecture, dataset archival proof, supervisor recommendation | **Completed** (`docs/`) |
| **30% – First Iteration *(Next)*** | Standardized Kloppy DataOps pipeline, kinematic/Voronoi features, baseline & initial ST-GNN PyG training scripts + loss curves, preliminary FastAPI skeleton | **Phase 0** (`WP-01`), **Phase 1** (`WP-02`), **Phase 2** (`WP-03`), early **Phase 3** (`WP-04`) & **Phase 5** (`WP-05`) |
| **60% – Development** | Converged ST-GNN threat engine, counterfactual `ΔxT` simulator, working Next.js + React-Konva 2D canvas, OpenCV/Tesseract OCR video sync | **Phase 3** (`WP-04`), **Phase 4** (`WP-08`), **Phase 5** (`WP-05`, `WP-06`, `WP-07`) |
| **100% – Final Defense** | Full integrated Tactical-AI platform, MTV error audit logs, Top-3 Heuristic Recommender, stress tests (`<200ms`, `60 FPS`, `>=85%` coverage), Final Thesis | **Phase 6** (`WP-09`, `WP-10`) |

---

## Phase 0: Repository Bootstrap & Dataset Pull (`WP-01`)

* [x] Extract all objectives, functional/non-functional requirements, and milestones from official FYP PDFs (`All`)
* [x] Organize official FYP PDFs under `docs/` and initialize git on `main` (`Khizer`)
* [x] Scaffold monorepo directories (`ml/`, `backend/`, `frontend/`, `scripts/`, `data/`) and strict `.gitignore` (`Khizer`)
* [x] Provision Python 3.11 `.venv` on `D:\Spatio-Temporal-AI`, create cross-machine `requirements.txt`, and pass `scripts/verify_env.py` (`Khizer`)
* [x] Author governance & architecture docs (`AGENTS.md`, `DOCUMENTATION.md`, `TRACKING.md`, `RESULTS.md`, `README.md`) (`All`)
* [x] Write and execute `scripts/pull_datasets.py` for Metrica (3), SkillCorner (11/20), and StatsBomb 360 (5); run `kloppy` smoke tests and log audit in `RESULTS.md` (`Khizer`)
* [x] Push Phase 0 + Phase 1 commits to `origin/main` for Desktop PC handoff (`Khizer`)

---

## Phase 1: DataOps & `kloppy` Standardization (`WP-02` · `FR-01` / `OBJ-01`)

*Target: 30% Defense Core Deliverable · Owner: **Khizer***

* [x] Implement `ml/data_ops/config.py` & `schemas.py` (Pydantic v2 settings resolving `TACTICAL_DATA_DIR`, `105m x 68m`, `10 Hz`, seed `42`, deterministic `config_hash`) (`Khizer`)
* [x] Implement `ml/data_ops/ingest.py` (`kloppy` loaders for Metrica CSV + Y-flip fix, Metrica EPTS, SkillCorner JSONL, and event feeds) (`Khizer`)
* [x] Implement `ml/data_ops/transforms.py`, `resample.py`, `ball_state.py`, & `events.py`: exact 100 ms 25 Hz $\rightarrow$ 10 Hz grid, center-origin `(0,0)` `105m x 68m`, 180° `STATIC_HOME_AWAY` orientation validation, alive/possession masks, and event alignment auditing (`Khizer`)
* [x] Implement `ml/data_ops/kinematics.py`: native-rate glitch removal, short-gap linear interpolation, Savitzky-Golay velocity/acceleration vectors with physical speed/accel clamping (`Khizer`)
* [x] Implement `ml/data_ops/voronoi.py`: 4-wall mirrored `scipy.spatial.Voronoi` bounded player pitch control (`7,140 m²` exact sum) (`Khizer`)
* [x] Export standardized `.parquet` match tables (`v1`) + `manifest.json`, `quality_report.json`, and `checksums.sha256` into `${TACTICAL_DATA_DIR}/processed/v1/` across all **23** continuous tracking matches (`1,352,639` 10 Hz frames, `728,166` alive frames) (`Khizer`)
* [x] Achieve `>= 85%` pytest coverage on `ml/data_ops/` (**91.6%** achieved across 36 tests) with strict `[-52.5, 52.5] x [-34.0, 34.0]` zero-inversion boundary & alignment checks (`Khizer`)

---

## Phase 2: Dynamic Pitch Graph Builder & Baseline xT Model (`WP-03` · `FR-01` / `FR-02`)

*Target: 30% Defense Core Deliverable · Owner: **Khizer***

* [x] Implement `ml/evaluation/splits.py` and generate `configs/splits/split_v1.json`: strict deterministic match-level `train/val/test` splitter (`15/4/4`) with zero `match_id` overlap assertions (`Khizer`)
* [ ] Implement `ml/graphs/builder.py`: construct PyG `Data` / temporal window graphs $G_t = (V_t, E_t)$ with 23 nodes (22 players + ball) and proximity/passing/pressure edge features (`Khizer`)
* [ ] Implement `ml/models/baseline_xt.py`: fast tabular/grid Expected Threat baseline (Logistic / Gradient Boosted / MLP) trained on match-level train split (`Khizer`)
* [ ] Evaluate baseline xT (Brier Score, ROC-AUC, Log Loss, MSE) on held-out test matches and log in `RESULTS.md` (`Khizer`)

---

## Phase 3: ST-GNN Architecture, GPU Training & Validation (`WP-04` · `FR-02` / `OBJ-02`)

*Target: 30% Loss Curves $\rightarrow$ 60% Converged Engine · Owner: **Khizer***

* [ ] Implement `ml/models/stgnn.py`: device-agnostic PyTorch Geometric Spatio-Temporal GNN (Graph Attention / EdgeConv + Temporal GRU/TCN head) predicting continuous `xT` (`Khizer`)
* [ ] Implement `ml/models/train.py` & `ml/evaluation/metrics.py`: mixed-precision CUDA training loop with PyG window batching (`T=20..50`), deterministic seeding, checkpoint saving (`.pt` + TorchScript), and loss curve logging (`Khizer`)
* [ ] Run initial training smoke run for **30% Defense** loss curves; run full hyperparameter sweep on **Colab / Kaggle CUDA GPU** (`Khizer`)
* [ ] Benchmark ST-GNN vs. Baseline xT on strictly held-out test matches and log in `RESULTS.md` (`Khizer`)

---

## Phase 4: Counterfactual Ghosting, MTV Error Audit & Heuristic Recommender (`WP-08` · `FR-03` / `FR-04`)

*Target: 60% (`ΔxT`) $\rightarrow$ 100% (`MTV` & Recommender) · Owners: **Khizer** & **Taha***

* [ ] Implement `ml/counterfactual/ghosting.py`: single/multi-player `(x,y)` perturbation, edge & Voronoi recomputation, and `ΔxT` evaluation (`Khizer`)
* [ ] Run counterfactual directional plausibility & ablation suite (defender blocking passing lane reduces `xT`) and log in `RESULTS.md` (`Khizer`)
* [ ] Implement `ml/counterfactual/mtv_audit.py`: compute Marginal Tactical Value (`MTV`) error scores and DoWhy/EconML confounder adjustments for post-match audit trails (`Khizer`, `Taha`)
* [ ] Implement `ml/counterfactual/recommender.py`: heuristic/beam search evaluating formation & substitution permutations to return Top-3 ranked tactical interventions (`Taha`)

---

## Phase 5: FastAPI Backend, Broadcast Video Sync & Next.js Dashboard (`WP-05`, `WP-06`, `WP-07` · `FR-05` / `FR-06`)

*Target: 30% Preliminary API $\rightarrow$ 60% Interactive Canvas + OCR Sync $\rightarrow$ 100% Full Stack*

* [ ] **Preliminary FastAPI (`backend/`):** `main.py` RAM lifespan loader, Pydantic v2 `schemas.py`, JWT auth, `/health`, `/api/v1/matches`, `/api/v1/matches/{id}/frames` (`Taha`)
* [ ] **Inference & Audit Endpoints (`backend/`):** `/api/v1/counterfactual/simulate` (`<200 ms`), `/api/v1/tactics/optimize`, `/api/v1/matches/{id}/player-audit`, `/api/v1/video/sync-frame` (`Taha`)
* [ ] **Broadcast Sync Adapter (`ml/sync/`):** OpenCV scoreboard ROI detector + Tesseract OCR `MM:SS` parser + monotonic smoothing & 30 FPS fallback within `±0.5 s` (`Taha`, `Danial`)
* [ ] **Next.js 14 Frontend (`frontend/`):** App Router + TailwindCSS shell + **React-Konva** 60 FPS 2D pitch rendering 22 players + ball (`Danial`)
* [ ] **Interactive Tactical UI (`frontend/`):** Drag-and-drop player ghosting controls, real-time `ΔxT` & Voronoi overlay, dual-pane synced video player, Top-3 Recommender panel, and clickable MTV Error Audit log (`Danial`)

---

## Phase 6: End-to-End Evaluation, Load Testing & Final Thesis Polish (`WP-09`, `WP-10`)

*Target: 100% Final Defense · Owner: **All***

* [ ] Load test FastAPI `/simulate` under concurrent queries (Locust / pytest benchmark) verifying `p95 < 200 ms` (`Taha`)
* [ ] Profile React-Konva canvas FPS (`>= 60 FPS`) and complete usability walkthrough (`Danial`)
* [ ] Set up GitHub Actions CI (`ruff`, `pytest`, `>= 85%` DataOps coverage check) (`All`)
* [ ] Finalize `RESULTS.md`, thesis figures/heatmaps, and live 100% FYP Defense demo (`All`)
