# DOCUMENTATION.md — Tactical-AI Master Technical Specification

> **Official Reference Alignment:** Grounded in COMSATS University Islamabad (Abbottabad Campus) Approved FYP Proposal `FYP-26F-0143` (`docs/FYP-26F-0143-Approved-Proposal.pdf`) and Formal Feasibility & Scope Document v2.0 (`docs/FA23-G082-Proposal-Defence-Scope-v2.0.pdf`), Group `FA23-G082`.

---

## 1. System Overview & End-to-End Architecture

**Tactical-AI** is an end-to-end prescriptive football analytics platform that transitions match analysis from descriptive event logs to continuous spatial-physics simulation, counterfactual player ghosting, automated tactical optimization, and broadcast video synchronization.

### Three-Tier + DataOps Pipeline

```mermaid
flowchart LR
    subgraph Data["1. Data & Telemetry Tier (ml/data_ops/)"]
        RAW["Raw Open Data\nMetrica (25 Hz) · SkillCorner (10 Hz)\nStatsBomb 360 Events"]
        KLOPPY["Kloppy Standardization\n105m x 68m Center (0,0)\n10 Hz Unified Timeline"]
        KIN["Kinematic & Geometry Engine\nVelocity · Acceleration\nSciPy Voronoi Tessellation"]
        RAW --> KLOPPY --> KIN
    end

    subgraph DL["2. Deep Learning & Causal Tier (ml/graphs, models, counterfactual)"]
        GRAPH["Dynamic Pitch Graph\nG_t = (V_t, E_t)\n22 Players + Ball"]
        STGNN["PyTorch Geometric ST-GNN\nContinuous Expected Threat (xT)"]
        CAUSAL["Causal Ghosting & MTV Engine\nΔxT · Voronoi Δm² · DoWhy/EconML\nPost-Match Error Audit"]
        OPT["Heuristic Recommender\nBeam / State Search -> Top-3 Fixes"]
        GRAPH --> STGNN --> CAUSAL
        STGNN --> OPT
    end

    subgraph API["3. Async Backend Tier (backend/app/)"]
        FASTAPI["FastAPI + Uvicorn\nJWT Auth · Pydantic v2\nRAM-Cached Frames & TorchScript"]
        SYNC["OpenCV + Tesseract OCR\nBroadcast Clock Sync (±0.5s)"]
    end

    subgraph UI["4. Client Presentation Tier (frontend/)"]
        NEXT["Next.js 14 + TailwindCSS\nReact-Konva 60 FPS 2D Pitch\nDrag-Drop Ghosting · Sync Video · HUD"]
    end

    KIN --> GRAPH
    CAUSAL --> FASTAPI
    OPT --> FASTAPI
    SYNC --> FASTAPI
    FASTAPI <-->|HTTPS / JSON| NEXT
```

---

## 2. Official FYP Traceability Matrix (`OBJ-01`..`OBJ-06` & `FR-01`..`FR-06`)

| Objective | Functional Req | Module / Tier | Verification & Acceptance Target |
| :--- | :--- | :--- | :--- |
| **OBJ-01** | **FR-01**: DataOps & Kinematic Feature Engineering | `ml/data_ops/` | 100% data alignment across `>750,000` spatial frames on unified `105m x 68m` center `(0,0)` grid; `0` coordinate inversion errors; `>=85%` unit test coverage on normalization transforms. |
| **OBJ-02** | **FR-02**: Spatio-Temporal GNN Core | `ml/graphs/`, `ml/models/` | PyG ST-GNN predicting continuous `xT`; convergence verified via MSE / Cross-Entropy / Brier / AUC on strictly held-out match possession chains. |
| **OBJ-03** | **FR-03**: Causal Intervention & Error Tracking | `ml/counterfactual/` | Interactive node perturbation `(x,y)` recomputing `ΔxT`, Voronoi `Δm²`, and confounder-adjusted **Marginal Tactical Value (MTV)** audit logs in `<= 200 ms`. |
| **OBJ-04** | **FR-04**: Automated Tactical Recommender | `ml/counterfactual/` | Heuristic / beam search over formation shifts & bench substitutions returning **Top-3** ranked interventions with positive `ΔxT` gain. |
| **OBJ-05** | **FR-05**: Broadcast-to-Tracking Sync Adapter | `ml/sync/` | OpenCV + Tesseract OCR scoreboard game-clock extraction with temporal smoothing & 30 FPS fallback achieving `±0.5 s` temporal accuracy. |
| **OBJ-06** | **FR-06**: Full-Stack Interactive Web Dashboard | `backend/`, `frontend/` | Next.js 14 + **React-Konva** dual-pane synchronized video + 2D pitch at `>=60 FPS`, JWT-protected FastAPI endpoints, downloadable match audit reports. |

### Non-Functional Requirements (NFRs)

* **Performance:** `<= 200 ms` end-to-end API response for counterfactual simulation; `>= 60 FPS` 2D pitch rendering during playback/dragging.
* **Security & Validation:** Role-based JWT authentication on API endpoints; strict Pydantic v2 schema validation on all inputs.
* **Usability:** Zero-data-science-overhead drag-and-drop canvas with immediate visual `ΔxT`, Voronoi dominance, and plain-English Top-3 tactical recommendations.
* **Reliability:** Modular three-tier decoupling; `>= 85%` unit test coverage on coordinate normalization transforms; CI verification via GitHub Actions.

---

## 3. DataOps & Coordinate Standardization Specification (`FR-01`)

### 3.1 Heterogeneous Provider Normalization

| Provider | Native Coordinate System | Native FPS | Canonical Mapping to `105m x 68m`, Center `(0,0)`, `10 Hz` |
| :--- | :--- | :--- | :--- |
| **Metrica Sports** (CSV & EPTS) | $x \in [0, 1], y \in [0, 1]$ (top-left origin, $y$ downward in CSV) | 25 Hz | Resample $25 \to 10\text{ Hz}$ ($\Delta t = 0.1\text{ s}$); map $x_m = (x - 0.5)\cdot 105.0$, $y_m = (0.5 - y)\cdot 68.0$ via `kloppy` coordinate transformer. |
| **SkillCorner** (`opendata`) | Center origin in meters ($[-52.5, +52.5] \times [-34.0, +34.0]$) | 10 Hz | Verify pitch dimension metadata per match, standardize period attacking direction (`+x`), interpolate short occlusions linearly. |
| **StatsBomb 360** (`open-data`) | $x \in [0, 120]\text{ yd}, y \in [0, 80]\text{ yd}$ (top-left origin) | Event freeze-frames | Scale $(x/120 - 0.5)\cdot 105.0$, $(0.5 - y/80)\cdot 68.0$ for freeze-frame baseline validation & historical player benchmarking. |

**Canonical Pitch Domain Invariant:**
$$\forall \text{ valid player/ball } i, t:\quad x_i(t) \in [-52.5,\, +52.5]\text{ m},\quad y_i(t) \in [-34.0,\, +34.0]\text{ m}$$
*(Out-of-bounds ball/throw-in frames are flagged via `in_play` / `is_in_pitch` masks rather than silently clipped.)*

### 3.2 Kinematic & Spatial Geometry Features

* **Velocity & Acceleration:** Smoothed finite differences (Savitzky-Golay filter over 5–7 frames at 10 Hz, $\Delta t = 0.1\text{ s}$) with physical sanity clamping ($|\mathbf{v}| \le 12.0\text{ m/s}$, $|\mathbf{a}| \le 8.0\text{ m/s}^2$).
* **Dynamic Voronoi Pitch Control:** Computed via `scipy.spatial.Voronoi` over the 22 active outfield/GK coordinates bounded/clipped to the $105\text{m} \times 68\text{m}$ pitch polygon, yielding per-player controlled area ($\text{m}^2$) and team attacking-third spatial dominance ratio.

---

## 4. Mathematical Specification: Pitch Graphs, ST-GNN, Counterfactuals & MTV (`FR-02`, `FR-03`, `FR-04`)

### 4.1 Dynamic Pitch Graph $G_t = (V_t, E_t)$ (`ml/graphs/builder.py`)

At each standardized 10 Hz timestamp $t$, the pitch state is represented by `build_frame_graph` / `build_frame_graph_from_arrays` as a native variable-node PyG `Data` graph $G_t = (V_t, E_t)$ over the $|V_t| = N_t$ active tracked entities (typically 22 players $+ 1$ ball, with zero `(0,0)` padding when fewer players are tracked). All coordinates, velocities, and accelerations are rotated $180^\circ$ into the possession-relative frame (`+x` attacking) **before** computing any geometric or relational feature:

* **Canonical Node Feature Vector $\mathbf{x}_i(t) \in \mathbb{R}^{22}$ (`NODE_FEATURE_NAMES`, no `is_home`/`is_away`):**
  1. Normalized coordinates and kinematics: `x_norm` ($x_r / 52.5$), `y_norm` ($y_r / 34.0$), `vx_norm` ($v_{x,r} / 12.0$), `vy_norm` ($v_{y,r} / 12.0$), `speed_norm` ($\|\mathbf{v}_r\|_2 / 12.0$), `ax_norm` ($a_{x,r} / 8.0$), `ay_norm` ($a_{y,r} / 8.0$)
  2. Possession-relative entity & quality flags: `is_attacking_team`, `is_defending_team`, `is_ball`, `is_goalkeeper`, `is_ball_carrier` (exact `possession_player_id` match with nearest-attacker-to-ball fallback for Metrica), `is_detected`, `was_interpolated`
  3. Post-rotation goal & ball geometry: `dist_to_opp_goal_norm`, `sin_angle_to_opp_goal`, `cos_angle_to_opp_goal`, `dist_to_ball_norm`, `sin_angle_to_ball`, `cos_angle_to_ball`, `heading_to_goal_cos`
  4. Bounded Voronoi area: `voronoi_area_norm` ($A_i(t) / 7140.0$, `0.0` for ball; optionally recomputed in-memory via `GraphBuilderConfig(recompute_voronoi=True)` for counterfactual ghosting)

* **Sparse Edge Topology $E_t$ & Edge Feature Vector $\mathbf{e}_{ij}(t) \in \mathbb{R}^{11}$ (`EDGE_FEATURE_NAMES`):**
  * Deduplicated, canonically sorted directed edges formed from the union of: (a) **Delaunay triangulation** over active players (with automatic `QhullError` fallback to k-NN / complete player graph for $< 4$ or collinear players), (b) **$k$-nearest player-to-player** edges ($k=3$), (c) bidirectional **ball-to-all-players** edges, and (d) bidirectional **nearest-defender-to-ball-carrier** pressure edges ($k_{\text{press}}=3$):
    1. Normalized displacement & distance: `distance_norm`, `dx_norm`, `dy_norm`
    2. Relative kinematics: `rel_vx_norm`, `rel_vy_norm`, `closing_speed_norm`
    3. Relationship & lane direction: `same_team`, `is_ball_edge`, `passing_lane_sin`, `passing_lane_cos`
    4. Defensive corridor pressure: `corridor_clearance_norm` (minimum distance from any non-endpoint defending player to segment $\overline{\mathbf{p}_i \mathbf{p}_j}$ divided by $68.0\text{ m}$)

* **Lazy Temporal Window Index (`MatchFrameStore` & `TemporalWindowDataset`):**
  * `MatchFrameStore` holds contiguous numpy tracking arrays per match with $O(1)$ frame bounds. `TemporalWindowDataset` indexes sliding $T$-frame 10 Hz windows strictly inside single `(match_id, period)` contiguous segments (zero cross-period or gap-spanning windows) subsampled by configurable anchor `stride` (e.g., `stride=5`) and builds PyG `Data` sequences lazily in `__getitem__`, collated via `collate_temporal_windows`.

### 4.2 Continuous Expected Threat ($\text{xT}$) & ST-GNN Architecture

* **Target Formulation (`ml/graphs/targets.py`):**
  * **Primary Binary Supervision Label (`y_shot_10s` $\in \{0, 1\}$):** Equals `1.0` iff the possessing team's **current unbroken possession chain** produces a `shot` event within horizon $H = 10.0\text{ s}$ strictly inside the same `(match_id, period)` (zero cross-period or cross-match leakage; chains break on opponent turnovers, dead-ball stoppages $> 2.0\text{ s}$, or shot/set-piece restarts). Auxiliary `y_goal_10s` tracks goal-scoring chains under the same constraints. Using `y_shot_10s` avoids extreme match-level goal sparsity (`43` goals vs. `386` shots across the 15 `train` matches) while enabling exact binary evaluation (`Brier`, `ROC-AUC`, `Log Loss`, `ECE`).
  * **Train-Only `12 x 8` Markov Transition xT Surface (`MarkovTransitionXT`):** Fit strictly on `train` matches (`allowed_train_ids` guardrail) in possession-relative `+x` coordinates via value iteration $V^{(k+1)}(z) = p_{\text{shot}}(z) r(z) + p_{\text{move}}(z) \sum_{z'} T(z \to z') V^{(k)}(z')$, supporting both `mode="shot"` ($r(z)=1$) and `mode="goal"` (distance/angle logistic prior shrunk xG reward) with bilinear or discrete cell lookup.
  * **Standardized Evaluation Contract & Baselines (`ml/evaluation/metrics.py`, `ml/models/baseline_xt.py`):** All Phase 2 baselines and Phase 3 ST-GNN models share `EvalFrameContract` (`filter_eval_frames`, `evaluate_predictions`) reporting Brier Score, Brier Skill Score (BSS vs. train base rate), Log Loss, ROC-AUC, PR-AUC, MSE, MAE, 15-bin ECE, per-vendor (`SkillCorner` vs. `Metrica`) breakdowns, and 4-zone spatial monotonicity. Phase 2 baselines (`ConstantBaseRateModel`, train-Platt `CalibratedMarkovXTBaseline`, `TabularHGBBaseline`, and `TabularMLPBaseline` over 24 possession-relative ball/Voronoi/pressure features) persist `val`/`test` predictions under `data/artifacts/baselines/` for paired ST-GNN comparisons.
* **Spatio-Temporal Graph Neural Network (`ml/models/stgnn.py`, `dataset_cache.py`, `train.py`):**
  * **`SpatialFrameEncoder` & `SpatialGNN` (`T=1` ablation):** Projects 22-dim node and 11-dim edge features into `hidden_dim=64`, applies 3 residual edge-aware layers (`GATv2Conv` with `4` heads or `GINEConv` + `LayerNorm` + `GELU` + `Dropout=0.25`), and concatenates **ball-node**, **ball-carrier**, **learned soft-attention**, and **global mean** pooled embeddings (`4H -> H`).
  * **`SpatioTemporalGNN` (Full ST-GNN):** Runs the shared `SpatialFrameEncoder` across a `T=10` window (`step_gap=2` = `2.0 s` context, strictly bounded within `(match_id, period)` unbroken possession segments with left-padding for `EvalFrameContract` parity), aggregates via `nn.GRU` + `LayerNorm`, and concatenates `[h_T, z_last]` into a prior-bias-initialized binary xT head trained with unweighted `BCEWithLogitsLoss` + `AdamW` + cosine annealing (`scripts/train_cloud.py` / `notebooks/phase3_stgnn_kaggle.ipynb`).
  * **CSR Graph Caching (`dataset_cache.py`):** Pre-computes variable-node Delaunay/Voronoi graphs once into `float16`/`int16` `.pt` match shards (`weights_only=True` compatible) so cloud GPUs train without CPU triangulation bottlenecks.

### 4.3 Counterfactual "Player Ghosting" ($\Delta\text{xT}$) & Marginal Tactical Value (MTV)

* **Manual Counterfactual Simulation:** Given a factual frame $G_t$ and a user perturbation $\text{do}(\mathbf{p}_k \leftarrow \mathbf{p}_k')$ (dragging player $k$ to $(x_k', y_k')$ on the 2D canvas), the engine constructs $G_t'$, updates incident edges $\mathbf{e}_{kj}'$, recomputes Voronoi areas $A'(\mathbf{p}')$, and evaluates:
  $$\Delta\text{xT} = \widehat{\text{xT}}(G_t') - \widehat{\text{xT}}(G_t), \qquad \Delta A_{\text{team}} = A_{\text{team}}(G_t') - A_{\text{team}}(G_t)$$
* **Post-Match Error Tracking & MTV:** For critical possession frames, let $\mathbf{p}_k^*$ denote the optimal counterfactual positioning within kinematic reachability $\|\mathbf{p}_k^* - \mathbf{p}_k(t-\tau)\|_2 \le v_{\max}\tau$. The player's **Marginal Tactical Value** loss is:
  $$\text{MTV}_k(t) = \widehat{\text{xT}}(G_t^{\text{actual}}) - \widehat{\text{xT}}\!\left(G_t \mid \text{do}(\mathbf{p}_k \leftarrow \mathbf{p}_k^*)\right)$$
  Frames where $|\text{MTV}_k(t)|$ exceeds threshold $\theta_{\text{err}}$ are logged as clickable Post-Match Error Audit events, with `DoWhy` / `EconML` adjustment models controlling for observational confounders (scoreline state, match minute / fatigue proxy, and zone).

### 4.4 Automated Tactical Recommender & Broadcast Sync (`FR-04`, `FR-05`)

* **Heuristic / Beam Search Recommender:** Evaluates constrained tactical permutations (defensive line depth $\pm 5\text{ m}$, compact block shifts, pressing trigger adjustments, and bench player role swaps conditioned on historical player profiles) to rank the **Top-3** interventions maximizing $\Delta\text{xT}$ (or minimizing conceded $\Delta\text{xT}$).
* **Broadcast Synchronization Adapter:** Samples broadcast frames via OpenCV, detects scoreboard ROI, extracts `MM:SS` match clock via Tesseract OCR, applies monotonic temporal smoothing + 30 FPS frame-offset extrapolation fallback on occluded frames, and maps to the nearest 10 Hz tracking frame index within `±0.5 s`.

---

## 5. Draft REST API Contract (`backend/app/`)

All endpoints validate payloads using **Pydantic v2** and enforce **JWT role-based authentication** (except `/health`). Preprocessed match frames and `.pt` / TorchScript ST-GNN weights are preloaded into RAM during FastAPI `lifespan` startup for **sub-200 ms** counterfactual responses.

| Method & Path | Purpose | Request Payload (Summary) | Response Payload (Summary) |
| :--- | :--- | :--- | :--- |
| `GET /health` | Readiness & device status | — | `{ status, device, model_loaded, cached_matches, latency_budget_ms }` |
| `GET /api/v1/matches` | List standardized matches | Query: `provider?` | `{ matches: [{ match_id, home_team, away_team, fps, frame_count }] }` |
| `GET /api/v1/matches/{match_id}/frames` | Fetch frame window for 60 FPS playback | Query: `start_frame`, `limit<=600` | `{ match_id, fps: 10, frames: [{ frame_idx, timestamp_s, players, ball, baseline_xt }] }` |
| `POST /api/v1/counterfactual/simulate` | Player ghosting perturbation (`FR-03`) | `{ match_id, frame_idx, perturbations: [{ player_id, new_x, new_y }] }` | `{ baseline_xt, counterfactual_xt, delta_xt, voronoi_delta_m2, inference_ms }` |
| `POST /api/v1/tactics/optimize` | Top-3 Tactical Recommender (`FR-04`) | `{ match_id, frame_idx, team_side, constraints }` | `{ recommendations: [{ rank, action_type, summary, delta_xt, target_coords }] }` |
| `GET /api/v1/matches/{match_id}/player-audit` | Post-match MTV error audit log (`FR-03`) | Query: `min_mtv?`, `period?` | `{ match_id, errors: [{ frame_idx, timestamp_s, player_id, mtv_score, delta_xt }] }` |
| `POST /api/v1/video/sync-frame` | OCR clock-to-frame sync (`FR-05`) | `{ match_id, period, clock_mm_ss }` or video frame metadata | `{ match_id, tracking_frame_idx, timestamp_s, sync_confidence }` |

---

## 6. Local Setup & Cross-Machine Workflow (Local CPU / AMD Desktop $\leftrightarrow$ Cloud CUDA)

Local development runs on a CPU laptop (Intel 11th-gen, ~16 GB RAM, repo at `D:\Spatio-Temporal-AI`) and a Windows Desktop PC (Intel i7-10700K, 32 GB RAM, AMD Radeon RX 580 upgrading to RX 6600 XT — no local NVIDIA CUDA). Heavy Phase 3 ST-GNN training runs on **Google Colab / Kaggle CUDA GPUs**.

### 6.1 Local Desktop / Laptop Setup

1. Clone the repository (keep on `D:\Spatio-Temporal-AI` if `C:\` space is tight):
   ```bash
   git clone https://github.com/khizer-flow/Spatio-Temporal-AI.git
   cd Spatio-Temporal-AI
   py -3.11 -m venv .venv
   .\.venv\Scripts\Activate.ps1
   pip install torch --index-url https://download.pytorch.org/whl/cpu
   pip install -r requirements.txt
   copy .env.example .env
   python scripts/verify_env.py
   python scripts/pull_datasets.py --skillcorner-all
   python -m ml.data_ops.export --workers 4
   ```
   *(On the Desktop PC, you can either re-run `pull_datasets.py --skillcorner-all` + `ml.data_ops.export --workers 4` or copy `data/processed/v1/` directly and verify SHA-256 integrity via `python scripts/cloud_bootstrap.py --skip-install --check-only`. The tracked split file `configs/splits/split_v1.json` matches `config_hash=6afac4961dc8f068`.)*
2. **AMD GPU Guidance:** RX 580 (`gfx803`) is unsupported by current ROCm. For RX 6600 XT (`gfx1032`), `torch-directml` on Windows (experimental; PyG scatter ops may fail or fall back to CPU; set `TACTICAL_DEVICE=directml`) or bare-metal Linux ROCm (`HSA_OVERRIDE_GFX_VERSION=10.3.0`) are optional.

### 6.2 Cloud CUDA Training & Artifact Serialization

* On Google Colab / Kaggle CUDA, install CUDA PyTorch (`--index-url https://download.pytorch.org/whl/cu124`) + `pip install -r requirements.txt`.
* **Production Serialization:** Because PyTorch 2.15+ deprecates `torch.jit.script`, persist trained weights as `state_dict` `.pt` plus `torch.export` (`.pt2`) or ONNX (`.onnx`), using TorchScript only as a fallback. Always load checkpoints with `map_location="cpu"` first, then `.to(device)`.
