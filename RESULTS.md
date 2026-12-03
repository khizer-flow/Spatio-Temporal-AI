# RESULTS.md — Experiment, Data Audit & Latency Ledger

> **Reproducibility Policy:** Every data audit, baseline run, ST-GNN training experiment, counterfactual sanity check, and FastAPI latency benchmark **must** be logged here with exact dataset split IDs, git commit hash, random seed, and hardware device (`CPU` vs. `NVIDIA CUDA GPU`).

---

## Master Experiment Ledger (Phase 1+ Ready)

| Exp ID | Date | Git Commit | Hardware / Device | Split ID | Model / Config | Primary Metrics | Notes |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `EXP-000` | 2026-12-03 | `phase-0` | CPU (`verify_env.py`) | N/A | Raw Dataset Ingestion Audit | `879,358` 10 Hz frames (`1,137,313` native) | Metrica (3) + SkillCorner (11/20) + StatsBomb 360 (5) |

---

## 1. Data Inventory & Ingestion Audit (`OBJ-01` Verification)

Audited on **2026-12-03** via `scripts/pull_datasets.py` (`TACTICAL_DATA_DIR=D:/Spatio-Temporal-AI/data`, `kloppy==3.19.1`).

### 1.1 Aggregate Summary

| Metric | Verified Value | FYP Proposal Target (`OBJ-01`) | Status |
| :--- | :--- | :--- | :--- |
| **Metrica Sports Matches (25 Hz)** | `3` full matches (`Sample_Game_1`, `2`, `3`) | `3` matches | **PASS** |
| **SkillCorner Open Data Matches (10 Hz)** | `11` complete matches pulled (`20` available via `--skillcorner-all`) | `>= 10` matches | **PASS** |
| **StatsBomb Open Data 360 Matches** | `5` FIFA World Cup 2022 matches (`events + lineups + 360`) | Event + 360 freeze-frames | **PASS** |
| **Total Native Continuous Tracking Frames** | **`1,137,313` frames** | — | Verified |
| **Total Standardized 10 Hz Equiv. Frames** | **`879,358` frames** (`656,954` non-empty active frames) | **`> 750,000` spatial frames** | **PASS** |
| **Total Raw Disk Footprint (`D:\`)** | **`1,239.29 MB`** (`1.21 GB`) | Stored outside `C:\` & gitignored | **PASS** |

> *Note on SkillCorner `missing_ball_pct` / `non_empty_frames`:* SkillCorner `_tracking_extrapolated.jsonl` includes pre-kickoff, half-time, and stoppage frames where `player_data` is empty (`[]`) and `ball_data` is `null`. During Phase 1 (`FR-01`), `ml/data_ops/` filters to active in-play frames and linearly interpolates brief occlusions while enforcing strict $105\text{m} \times 68\text{m}$ bounds.

### 1.2 Metrica Sports Open Data (25 Hz $\rightarrow$ 10 Hz Resample Target)

| Match ID | Format | Native FPS | Native Frames (25 Hz) | 10 Hz Equiv. Frames | Missing Ball Frames (%) | Disk (MB) |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: |
| `Sample_Game_1` | Metrica CSV | 25 | 145,006 | 58,002 | 56,755 (39.14%) | 62.66 |
| `Sample_Game_2` | Metrica CSV | 25 | 141,156 | 56,462 | 57,884 (41.01%) | 58.81 |
| `Sample_Game_3` | FIFA EPTS | 25 | 143,761 | 57,504 | 46,325 (32.22%) | 52.68 |
| **Subtotal** | — | **25** | **429,923** | **171,968** | **160,964 (37.44%)** | **174.15** |

### 1.3 SkillCorner Open Data (10 Hz Broadcast Tracking)

| Match ID | Fixture (A-League 2024–25) | Native FPS | Total 10 Hz Frames | Active Non-Empty Frames | Missing Ball Frames (%) | Disk (MB) |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: |
| `2017461` | Melbourne V FC vs Auckland FC | 10 | 71,451 | 40,404 | 31,047 (43.45%) | 89.31 |
| `2016236` | Western United vs Adelaide United | 10 | 71,101 | 43,883 | 27,218 (38.28%) | 94.84 |
| `2015213` | Western United vs Auckland FC | 10 | 72,101 | 48,542 | 23,559 (32.67%) | 101.67 |
| `2013725` | Western United vs Sydney FC | 10 | 70,251 | 44,992 | 25,259 (35.96%) | 96.06 |
| `2011166` | Wellington P FC vs Melbourne V FC | 10 | 71,851 | 39,015 | 32,836 (45.70%) | 87.20 |
| `2010085` | Melbourne City vs CC Mariners | 10 | 58,991 | 45,521 | 13,470 (22.83%) | 92.65 |
| `2007721` | Auckland FC vs CC Mariners | 10 | 57,571 | 46,297 | 11,274 (19.58%) | 93.15 |
| `2007448` | Perth Glory vs Brisbane FC | 10 | 58,081 | 44,283 | 13,798 (23.76%) | 89.95 |
| `2006363` | Melbourne V FC vs CC Mariners | 10 | 59,101 | 44,347 | 14,754 (24.96%) | 91.11 |
| `2006229` | Melbourne City vs Macarthur FC | 10 | 59,270 | 44,171 | 15,099 (25.47%) | 90.61 |
| `1996435` | Sydney FC vs Adelaide United | 10 | 57,621 | 43,531 | 14,090 (24.45%) | 89.40 |
| **Subtotal** | **11 Matches** *(9 more via `--skillcorner-all`)* | **10** | **707,390** | **484,986** | **222,404 (31.44%)** | **1,015.95** |

### 1.4 StatsBomb Open Data (Curated World Cup 2022 360 + Event Pack)

| Match ID | Fixture | Events Loaded | 360 Freeze-Frames | Disk (MB) |
| :--- | :--- | ---: | ---: | ---: |
| `3857271` | England vs Iran | 3,649 | 3,303 | 9.37 |
| `3857282` | United States vs Wales | 3,687 | 3,299 | 10.32 |
| `3857285` | Senegal vs Netherlands | 3,133 | 2,632 | 8.91 |
| `3857286` | Qatar vs Ecuador | 3,299 | 3,073 | 8.37 |
| `3869685` | Argentina vs France (WC Final) | 4,407 | 3,683 | 12.22 |
| **Subtotal** | **5 Matches** | **18,175** | **15,990** | **49.19** |

### 1.5 `kloppy` Ingestion Smoke Tests

| Provider Check | Match Tested | Native FPS | Pitch Dims | Sampled Output | Status |
| :--- | :--- | :---: | :---: | :--- | :---: |
| `kloppy.metrica.load_tracking_csv` | `Sample_Game_1` | 25 Hz | `105x68` | `499` frames, `df_shape=(499, 97)` | **PASS** |
| `kloppy.metrica.load_tracking_epts` | `Sample_Game_3` | 25 Hz | EPTS XML | `500` frames | **PASS** |
| `kloppy.skillcorner.load` | `2017461` | 10 Hz | `105x68` | `499` frames, `df_shape=(499, 97)` | **PASS** |
| `kloppy.statsbomb.load` | `3857271` (+ 360) | Events | StatsBomb | `3,733` events, `df_shape=(3733, 24)` | **PASS** |

---

## 2. Expected Threat (xT) Baseline vs. ST-GNN Benchmarks (`OBJ-02`)

*All models must be evaluated on the exact same strict match-level held-out test split (zero `match_id` overlap).*

| Exp ID | Model Family | Train/Val/Test Split | Device | Brier Score ($\downarrow$) | ROC-AUC ($\uparrow$) | Log Loss ($\downarrow$) | MSE ($\downarrow$) | MAE ($\downarrow$) | ECE ($\downarrow$) |
| :--- | :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| — | Discrete Grid xT (Baseline) | `TBD (Phase 2)` | CPU | — | — | — | — | — | — |
| — | Tabular Spatial + Voronoi MLP/GBM | `TBD (Phase 2)` | CPU | — | — | — | — | — | — |
| — | PyG Spatial GNN (`T=1`) | `TBD (Phase 3)` | CUDA | — | — | — | — | — | — |
| — | PyG ST-GNN (`T=20..50`) | `TBD (Phase 3)` | CUDA | — | — | — | — | — | — |

---

## 3. Counterfactual Plausibility, MTV Audit & Recommender Ablations (`OBJ-03`, `OBJ-04`)

| Test ID | Scenario / Hypothesis | Expected Sign of $\Delta\text{xT}$ | Observed $\Delta\text{xT}$ | Voronoi $\Delta A_{\text{team}}$ ($\text{m}^2$) | Confounder Control | Status |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `CF-SANITY-01` | Move nearest defender 3 m closer to active passing lane | `< 0` (threat decreases) | — | — | Same frame / state | Pending (Phase 4) |
| `CF-SANITY-02` | Shift defender 5 m away from ball carrier / open goal lane | `> 0` (threat increases) | — | — | Same frame / state | Pending (Phase 4) |
| `CF-SANITY-03` | Drop backline 5 m deeper against counter-attack | Measured ablation | — | — | Scoreline + minute | Pending (Phase 4) |
| `OPT-01` | Heuristic Recommender Top-3 interventions vs. factual baseline | `> 0` on Top-3 | — | — | DoWhy / EconML | Pending (Phase 4) |

---

## 4. Broadcast Video Synchronization Accuracy (`OBJ-05`)

| Clip / Match ID | Broadcast FPS | OCR Engine | Samples Tested | Mean Error (s) | Max Error (s) | Within `±0.5s` Target (%) | Fallback Rate (%) |
| :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: |
| — | 30 FPS | OpenCV + Tesseract | — | — | — | — | — |

---

## 5. System Performance, Memory & Latency Benchmarks (`OBJ-06`, NFRs)

| Benchmark | Hardware Profile | Runtime Format | Batch / Load | p50 Latency | p95 Latency | Target | Status |
| :--- | :--- | :--- | :--- | :---: | :---: | :---: | :---: |
| ST-GNN Single Counterfactual | Colab/Kaggle CUDA | `.pt` (`state_dict`) | 1 query | — | — | `<= 200 ms` | Pending |
| ST-GNN Single Counterfactual | Desktop CPU (`i7-10700K`) | `torch.export` (`.pt2`) / ONNX | 1 query | — | — | `<= 200 ms` | Pending |
| ST-GNN Single Counterfactual | Laptop CPU | `torch.export` (`.pt2`) / ONNX | 1 query | — | — | `<= 200 ms` | Pending |
| ST-GNN Single Counterfactual | AMD DirectML *(experimental)* | `.pt` (`state_dict`) | 1 query | — | — | `<= 200 ms` | Pending |
| FastAPI `/counterfactual/simulate` | Local Uvicorn | End-to-End HTTP | Concurrent load | — | — | `<= 200 ms` | Pending |
| React-Konva 2D Pitch Canvas | Desktop Browser | HTML5 Canvas | 22 players + Voronoi | — | — | `>= 60 FPS` | Pending |
