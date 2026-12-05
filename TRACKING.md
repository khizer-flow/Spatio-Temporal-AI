# TRACKING.md — Tactical-AI Living Roadmap & Sprint Board

> **FYP Reference:** `FYP-26F-0143` · Group `FA23-G082` · COMSATS University Islamabad, Abbottabad Campus  
> **Supervisor:** Prof. Dr. Fiaz Gul Khan  
> **Team:** Khizer Jahangir Khan (`FA23-BCS-040`, Group Leader), Danial Talat (`FA23-BCS-014`), Taha Amir Hashmi (`FA23-BCS-056`)

---

## Active Sprint Status & Blockers

* **Current Phase:** Phase 3 (`WP-04`) — **Chunk 3B Kaggle GPU `val` Run Complete** (`SpatialGNN` `val` ROC-AUC `0.86162` / LogLoss `0.12986`, `ST-GNN` `val` ROC-AUC `0.85602` / LogLoss `0.13119` — both beat Phase 2 `HGB` `0.84360` / `0.13325`; checkpoints verified on local CPU); **30% DDA Thesis (Ch. 1–3) & 29-Slide Presentation Complete**
* **Immediate Evaluation Target:** **30% FYP Defense** (Documentation PDF + 29-slide PPTX ready for Supervisor Consent; next: ONE locked `test` evaluation pass on frozen Phase 3 checkpoints + Preliminary FastAPI skeleton `backend/` & Phase 4 Ghosting `ml/counterfactual/ghosting.py`)
* **Hardware / Storage Note:**
  * Local development runs on CPU (Intel 11th-gen laptop ~16 GB RAM; Desktop i7-10700K / 32 GB RAM with AMD RX 580 upgrading to RX 6600 XT — no local NVIDIA CUDA).
  * Heavy Phase 3 ST-GNN training runs on **Google Colab / Kaggle CUDA GPUs** (optional RX 6600 XT experimental DirectML or bare-metal Linux ROCm).
  * Canonical local working copy is **`D:\Spatio-Temporal-AI`** (`450+ GB` free on `D:\`) to protect constrained `C:\` SSD space.
* **Open Blockers:** None (all 3 open-source datasets downloaded and verified with `kloppy`).

### Changelog

* **2026-12-05 (Phase 3 — Chunk 3B Kaggle GPU Val Run & 30% Defense Pack):** Completed Kaggle `GPU T4 x2` training (`khizerjahangir/tactical-ai-phase-3-st-gnn-training` Version #2) and pulled verified checkpoints (`best_spatial.pt`, `best_stgnn.pt`), epoch histories, and `val` predictions to `data/artifacts/stgnn/`. Both GNNs outperformed Phase 2 `HGB` (`val` LogLoss `0.13325`, ROC-AUC `0.84360`, PR-AUC `0.19461`, BSS `+0.0954`): `SpatialGNN (T=1)` reached `val` LogLoss `0.12986`, BSS `+0.1111`, ROC-AUC `0.86162`, PR-AUC `0.22791`, ECE `0.00589` (`2.86 ms` p50 CPU); `SpatioTemporalGNN (T=10, gap=2)` reached `val` LogLoss `0.13119`, BSS `+0.0973`, ROC-AUC `0.85602`, PR-AUC `0.20887`, ECE `0.00552` (`28.33 ms` p50 CPU); `test` remains locked for the final ONE pass. Logged full `EXP-003` metrics in `RESULTS.md`. Also completed COMSATS DDA (30%) LaTeX thesis Chapters 1–3 (`fyp30%/tex/`, 45-page compiled PDF, 13 diagrams) and 29-slide defense deck (`fyp30%/Tactical-AI_30_Presentation.pptx`).
* **2026-12-05 (Phase 3 — Chunk 3B Pre-Flight):** Hardened `scripts/train_cloud.py` and `notebooks/phase3_stgnn_kaggle.ipynb` for Kaggle GPU execution: fixed `verify_checksums(processed_dir)` argument mismatch, added `REPO_ROOT` `sys.path` guard + `/kaggle/input/**/manifest.json` discovery, routed CSR `.pt` graph caches to ephemeral `/kaggle/temp/tactical-ai/graphs_v1` (preserving `/kaggle/working/` 20 GB output cap), added Kaggle Secret `GITHUB_TOKEN` auth without persisting PATs to `.git/config`, verified `--eval-test` remains OFF by default, and added unit tests in `tests/ml/models/test_train_cloud.py`.
* **2026-12-05 (Phase 3 — Chunk 3A):** Implemented `ml/models/stgnn.py` (`SpatialGNN` `T=1` ablation with `59,330` params and `SpatioTemporalGNN` `T>1` GRU+residual model with `90,690` params using `GATv2Conv`/`GINEConv`, ball+carrier+attention+mean readout, prior-bias init, and `weights_only=True` portable checkpoints), `ml/models/dataset_cache.py` (compact `float16`/`int16` CSR `.pt` match shard cache + boundary-safe `CachedGraphDataset`), `ml/models/train.py` (unweighted `BCEWithLogitsLoss`, `AdamW`, cosine LR, AMP, early stopping on `val` Log Loss, strict `--eval-test` lock), and turnkey Kaggle/Colab GPU runners (`scripts/train_cloud.py`, `notebooks/phase3_stgnn_kaggle.ipynb`). Verified `2.87 ms` (`SpatialGNN`) and `26.16 ms` (`SpatioTemporalGNN` `T=10`) single-query CPU inference latency, exact 180° rotational invariance, coordinate gradient flow, and CPU training smoke tests.
* **2026-12-05 (Phase 2 — Chunk 2C):** Completed Phase 2 (`WP-03`) with `ml/evaluation/metrics.py` (`EvalFrameContract`, Brier, BSS vs. train base rate, Log Loss, ROC-AUC, PR-AUC, MSE, MAE, ECE, per-vendor `SkillCorner`/`Metrica` splits, and spatial monotonicity checks) and `ml/models/baseline_xt.py` (24 vectorized possession-relative spatial/Voronoi/pressure features, `ConstantBaseRateModel`, `CalibratedMarkovXTBaseline` with train-fitted Platt scaling, `TabularHGBBaseline`, and `TabularMLPBaseline`). Tuned strictly on `val` (`131,119` frames), ran ONE locked `test` pass (`133,357` frames: best `HGB` reached Brier `0.03424`, BSS `+0.0721`, Log Loss `0.13457`, ROC-AUC `0.83015`, PR-AUC `0.15642`, ECE `0.00530` with monotonic zone progression), persisted `val`/`test` predictions & models under `data/artifacts/baselines/`, and logged full `EXP-002` metrics in `RESULTS.md`.
* **2026-12-05 (Phase 2 — Chunk 2B):** Implemented `ml/graphs/builder.py` (`GraphBuilderConfig`, pure disk-free `build_frame_graph_from_arrays` / `build_frame_graph`, CSR-like `MatchFrameStore`, lazy-indexed `TemporalWindowDataset`, and `collate_temporal_windows`) and exported the graph API in `ml/graphs/__init__.py`. Encoded 22 canonical possession-relative node features (no `is_home`/`is_away`; goal/ball geometry computed strictly after 180° rotation; nearest-attacker carrier fallback for Metrica) and 11 post-rotation edge features over sparse Delaunay + k-NN + ball-to-all + defender-pressure edges with variable `N_t` support. Verified `1.24 ms` array (`1.70 ms` DataFrame, `2.82 ms` with in-memory Voronoi recomputation) median single-frame latency (`< 5 ms` target), exact 180° rotational invariance, zero cross-period/gap temporal windows, PyG `DataLoader` batching, and Metrica/SkillCorner Parquet smoke tests across **55/55** passing pytest tests.
* **2026-12-04 (Phase 2 — Chunk 2A):** Added `data/cloud_bundle/`, `data/artifacts/`, and `data/**/*.sha256` to `.gitignore`. Caught and fixed a Metrica CSV Period 2 cumulative-timestamp bug in `ml/data_ops/events.py` (`Sample_Game_1` P2 alignment `53.82 m -> 0.480 m`, `Sample_Game_2` P2 alignment `28.78 m -> 0.459 m`, restoring `0` missing Period 2 `possession_team` frames across all 3 Metrica matches), re-exported both matches (`726,148` alive frames across 23 matches), repackaged `cloud_bundle`, and refreshed `split_v1.json` `manifest_hash` (`971c323c449d60cd`, exact same `15/4/4` match IDs). Implemented `ml/graphs/targets.py` (`TargetConfig`, 180° possession-relative rotation helpers, unbroken-possession `y_shot_10s` / `y_goal_10s` target builder, and train-only `12x8` `MarkovTransitionXT` surface with strict leakage guardrails) plus unit tests in `tests/ml/graphs/test_targets.py`.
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

* [x] **Chunk 2A:** Implement `ml/evaluation/splits.py`, audit `configs/splits/split_v1.json` vendor distribution (`15/4/4`: Metrica `1/1/1`, SkillCorner `14/3/3`), fix Metrica CSV Period 2 event alignment, and implement `ml/graphs/targets.py` (unbroken-possession `y_shot_10s`/`y_goal_10s` + train-only `12x8` `MarkovTransitionXT`) with unit tests (`Khizer`)
* [x] **Chunk 2B:** Implement `ml/graphs/builder.py`: construct native variable-node PyG `Data` / temporal window graphs $G_t = (V_t, E_t)$ (active tracked players + ball, no zero-padding at `(0,0)`, `is_detected`/`was_interpolated` flags, 180° possession-relative rotation, Delaunay + k-NN + ball + pressure edges, lazy `TemporalWindowDataset`) with unit tests (`Khizer`)
* [x] **Chunk 2C:** Implement `ml/models/baseline_xt.py` & `ml/evaluation/metrics.py`: Constant base-rate + `12x8` Markov Grid xT (raw + train-Platt calibrated) + Tabular Spatial/Voronoi `HistGradientBoosting` & `MLP` trained on `train` (15), tuned strictly on `val` (4), then ONE locked evaluation pass on `test` (4) logged in `RESULTS.md` (`Khizer`)

---

## Phase 3: ST-GNN Architecture, GPU Training & Validation (`WP-04` · `FR-02` / `OBJ-02`)

*Target: 30% Loss Curves $\rightarrow$ 60% Converged Engine · Owner: **Khizer***

* [x] **Chunk 3A:** Implement `ml/models/stgnn.py`, `ml/models/dataset_cache.py`, `ml/models/train.py`, `scripts/train_cloud.py`, & `notebooks/phase3_stgnn_kaggle.ipynb` (device-agnostic `SpatialGNN` + `SpatioTemporalGNN`, CSR `.pt` graph caching, unweighted `BCEWithLogitsLoss`, AMP, strict `--eval-test` lock, CPU smoke tests) (`Khizer`)
* [ ] **Chunk 3B:** Execute full GPU training run on **Kaggle (`P100`/`T4`)** via `tactical-ai-processed-v1`, pull checkpoints/curves, run ONE locked `test` pass, and log results in `RESULTS.md` (`Khizer`)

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
