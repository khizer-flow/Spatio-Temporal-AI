# RESULTS.md — Experiment, Data Audit & Latency Ledger

> **Reproducibility Policy:** Every data audit, baseline run, ST-GNN training experiment, counterfactual sanity check, and FastAPI latency benchmark **must** be logged here with exact dataset split IDs, git commit hash, random seed, and hardware device (`CPU` vs. `NVIDIA CUDA GPU`).

---

## Master Experiment Ledger (Phase 1+ Ready)

| Exp ID | Date | Git Commit | Hardware / Device | Split ID | Model / Config | Primary Metrics | Notes |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `EXP-000` | 2026-12-03 | `02ecb62` | CPU (`verify_env.py`) | N/A | Raw Dataset Ingestion Audit | `1,416,782` 10 Hz equiv. (`1,674,737` native) | Metrica (3) + SkillCorner (20/20) + StatsBomb 360 (5) |
| `EXP-001` | 2026-12-04 | `1aa01ff+P2fix` | CPU (`export.py --workers 4`) | `split_v1` (`15/4/4`) | Phase 1 DataOps Standardization (`v1`, `config_hash=6afac4961dc8f068`, `manifest_hash=971c323c449d60cd`) | `1,352,639` 10 Hz frames (`726,148` alive), `23/23` dir agree, `<=0.513 m` overall & `<=0.557 m` per-period align, `91.8%` `ml/data_ops` cov | Fixed Metrica CSV P2 cumulative timestamp offset (`Sample_Game_1` P2 `53.82->0.480 m`, `Sample_Game_2` P2 `28.78->0.459 m`, `0` missing P2 possession frames) |
| `EXP-002` | 2026-12-05 | `73560f2+2BC` | CPU (`baseline_xt.py`, seed `42`) | `split_v1` (`15/4/4`) | Phase 2 Baseline xT Ladder (`Constant`, `Markov 12x8 Raw/Platt`, `HGB`, `MLP` on `y_shot_10s`) | **Test:** `HGB` Brier `0.03424`, BSS `+0.0721`, LogLoss `0.13457`, ROC-AUC `0.83015`, PR-AUC `0.15642`, ECE `0.00530` (`Val` ROC-AUC `0.84360`, PR-AUC `0.19461`, BSS `+0.0954`) | Tuned strictly on `val` (`131,119` frames), ONE locked `test` pass (`133,357` frames); `24` possession-relative features (`train_stride=5` fit on `92,346` rows) |
| `EXP-003` | 2026-12-05 | `50f8729` | Kaggle `GPU T4 x2` (CUDA AMP, seed `42`) | `split_v1` (`15/4/4`) | Phase 3 `SpatialGNN` (`T=1`, `gatv2`, `59k` params) & `SpatioTemporalGNN` (`T=10, gap=2`, `gatv2+GRU`, `91k` params) | **Val (`best_ep=4`):** `SpatialGNN` Brier `0.03360`, BSS `+0.1111`, LogLoss `0.12986`, ROC-AUC `0.86162`, PR-AUC `0.22791`, ECE `0.00589`; `ST-GNN` Brier `0.03412`, BSS `+0.0973`, LogLoss `0.13119`, ROC-AUC `0.85602`, PR-AUC `0.20887`, ECE `0.00552` | Both GNNs beat Phase 2 `HGB` on `val` (`131,119` frames) with monotonic zone xT; `test` split remains strictly locked (`--eval-test` OFF); checkpoints saved locally under `data/artifacts/stgnn/` |

---

## 1. Data Inventory & Ingestion Audit (`OBJ-01` Verification)

Audited on **2026-12-03** via `scripts/pull_datasets.py` (`TACTICAL_DATA_DIR=D:/Spatio-Temporal-AI/data`, `kloppy==3.19.1`).

### 1.1 Aggregate Summary

| Metric | Verified Value | FYP Proposal Target (`OBJ-01`) | Status |
| :--- | :--- | :--- | :--- |
| **Metrica Sports Matches (25 Hz)** | `3` full matches (`Sample_Game_1`, `2`, `3`) | `3` matches | **PASS** |
| **SkillCorner Open Data Matches (10 Hz)** | `20` complete matches pulled (`20/20` via `--skillcorner-all`) | `>= 10` matches | **PASS** |
| **StatsBomb Open Data 360 Matches** | `5` FIFA World Cup 2022 matches (`events + lineups + 360`) | Event + 360 freeze-frames | **PASS** |
| **Total Native Continuous Tracking Frames** | **`1,674,737` frames** | — | Verified |
| **Total Standardized 10 Hz Equiv. Frames** | **`1,416,782` frames** (`1,050,831` non-empty active frames) | **`> 750,000` spatial frames** | **PASS** |
| **Total Raw Disk Footprint (`D:\`)** | **`2,051.86 MB`** (`2.00 GB`) | Stored outside `C:\` & gitignored | **PASS** |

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
| `1996436` | Auckland FC vs Macarthur FC | 10 | 60,280 | 43,066 | 17,214 (28.56%) | 88.54 |
| `1986691` | Western Sydney vs Auckland FC | 10 | 59,090 | 43,076 | 16,014 (27.10%) | 88.66 |
| `1959846` | Melbourne V FC vs Western United | 10 | 58,541 | 42,739 | 15,802 (26.99%) | 88.09 |
| `1953632` | CC Mariners vs Melbourne City | 10 | 59,250 | 43,912 | 15,338 (25.89%) | 90.42 |
| `1927964` | Western Sydney vs Wellington P FC | 10 | 59,070 | 44,759 | 14,311 (24.23%) | 92.23 |
| `1925299` | Brisbane FC vs Perth Glory | 10 | 61,301 | 47,942 | 13,359 (21.79%) | 97.56 |
| `1899585` | Auckland FC vs Wellington P FC | 10 | 60,530 | 40,681 | 19,849 (32.79%) | 85.90 |
| `1886347` | Auckland FC vs Newcastle | 10 | 59,061 | 43,458 | 15,603 (26.42%) | 89.98 |
| `1874553` | Brisbane FC vs Adelaide United | 10 | 60,301 | 44,244 | 16,057 (26.63%) | 91.19 |
| **Subtotal** | **20 Matches** *(100% of Open Data)* | **10** | **1,244,814** | **878,863** | **365,951 (29.40%)** | **1,828.52** |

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

### 1.6 Phase 1 Standardized 10 Hz Parquet Export & Quality Audit (`v1`, `EXP-001`)

Exported on **2026-12-03** via `python -m ml.data_ops.export --workers 3` (`pipeline_version=v1`, `config_hash=6afac4961dc8f068`, `RANDOM_SEED=42`, `STATIC_HOME_AWAY` 180° rotation, exact 100 ms grid, Savitzky-Golay kinematics, bounded `7,140 m²` Voronoi areas).

| Provider | Matches | Standardized 10 Hz Frames | Strict In-Play `alive` Frames | Tracking Rows | Event Rows | Direction Agreement | Alive OOB (%) | Event-to-Tracking Median Align (m) |
| :--- | ---: | ---: | ---: | ---: | ---: | :---: | :---: | :---: |
| **Metrica** (`CSV` + `EPTS`) | `3` | `171,969` | `101,909` | `3,890,651` | `7,274` | `3 / 3` (`0` errors) | `0.0054%–0.0236%` | `0.336–0.513 m` (`P1/P2 <= 0.557 m`) |
| **SkillCorner** (`OpenData`) | `20` | `1,180,670` | `624,239` | `20,213,532` | `94,361` | `20 / 20` (`0` errors) | `0.0069%–0.0795%` | `0.003–0.254 m` |
| **Total (`v1`)** | **`23`** | **`1,352,639`** | **`726,148`** | **`24,104,183`** | **`101,635`** | **`23 / 23` (100%)** | **`<= 0.0795%`** | **`<= 0.513 m`** |

* **Integrity & Unit Test Verification:** `verify_checksums` reported `0` errors across all `94` Parquet/JSON files in `processed/v1` and the packaged Kaggle bundle (`cloud_bundle/tactical-ai-processed-v1`). `pytest` passed **43/43** tests with **>90%** coverage on `ml/data_ops/` (NFR target `>= 85%`), including regression tests for `kloppy==3.19.1`'s Metrica CSV Y-flip and Period 2 cumulative timestamp offset (`Sample_Game_1` P2: `53.82 m -> 0.480 m`; `Sample_Game_2` P2: `28.78 m -> 0.459 m`; `0` missing P2 `possession_team` frames).
* **Deterministic Match-Level Split (`configs/splits/split_v1.json`, `seed=42`, `manifest_hash=971c323c449d60cd`, zero `match_id` overlap):**
  * **Train (`15`):** `Sample_Game_2` + `14` SkillCorner matches (`1886347`, `1899585`, `1925299`, `1953632`, `1959846`, `1996436`, `2006229`, `2007448`, `2007721`, `2010085`, `2011166`, `2013725`, `2016236`, `2017461`)
  * **Val (`4`):** `Sample_Game_1`, `1927964`, `2006363`, `2015213`
  * **Test (`4`):** `Sample_Game_3`, `1874553`, `1986691`, `1996435`

---

## 2. Expected Threat (xT) Baseline vs. ST-GNN Benchmarks (`OBJ-02`)

### 2.0 Split Vendor Distribution & Train-Only xT Target Audit (Phase 2 — Chunk 2A)

Audited via `python -m ml.graphs.targets` (`split_v1.json`, `config_hash=6afac4961dc8f068`, `manifest_hash=971c323c449d60cd`; **`test` split remains strictly frozen and untouched**):

| Split | Total Matches | Metrica | SkillCorner | Total 10 Hz Frames | Strict `alive` Frames |
| :--- | :---: | :---: | :---: | ---: | ---: |
| `train` | `15` | `1` (`Sample_Game_2`) | `14` | `882,472` | `461,672` |
| `val` | `4` | `1` (`Sample_Game_1`) | `3` | `235,849` | `131,119` |
| `test` *(frozen)* | `4` | `1` (`Sample_Game_3`) | `3` | `234,318` | `133,357` |

* **Train-Only Horizon Supervision (`461,672` active possession frames, $H = 10.0\text{ s}$, unbroken possession chains):**
  * `y_shot_10s` positives: **`16,857`** (**`3.65%`** base rate across `386` train shots)
  * `y_goal_10s` positives: **`1,548`** (**`0.335%`** base rate across `43` train goals)
* **Train-Only `12 x 8` Markov Transition xT Spatial Monotonicity (`386` shots, `43` goals, `11,972` pass moves, `1,738` losses):**

| Pitch Zone (Possession-Relative `+x`) | Train Frames | Empirical `y_shot_10s` | `MarkovTransitionXT` (`shot`) | `MarkovTransitionXT` (`goal`) |
| :--- | ---: | :---: | :---: | :---: |
| Defensive Third (`x < -17.5 m`) | `124,447` | `0.0036` | `0.0239` | `0.0013` |
| Middle Third (`-17.5 <= x <= 17.5 m`) | `214,862` | `0.0192` | `0.1003` | `0.0052` |
| Attacking Third (`x > 17.5 m`) | `122,363` | `0.1005` | `0.3307` | `0.0341` |
| Opponent Penalty Box (`x > 36 m, |y| < 20.16 m`) | `22,802` | `0.1590` | `0.6337` | `0.1049` |

### 2.1 Model Benchmark Scoreboard (`val` & Frozen `test`)

*All models are evaluated on the exact same `EvalFrameContract(target_col="y_shot_10s", stride=1)` across `split_v1.json` (zero `match_id` overlap; `train` base rate = `3.6513%` across `461,672` frames). Tuning is performed strictly on `val` (`4` matches, `131,119` frames); `test` (`4` matches, `133,357` frames, including unseen EPTS `Sample_Game_3`) is evaluated in ONE locked pass. Prediction Parquet/JSON/joblib artifacts are persisted under `data/artifacts/baselines/`.*

| Exp ID | Model Family | Split | Device | Brier ($\downarrow$) | BSS ($\uparrow$) | Log Loss ($\downarrow$) | ROC-AUC ($\uparrow$) | PR-AUC ($\uparrow$) | MAE ($\downarrow$) | ECE ($\downarrow$) | Mono |
| :--- | :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `EXP-002` | Constant Train Base Rate (`0.0365`) | `val` (`4`) | CPU | `0.03780` | `+0.0000` | `0.16595` | `0.50000` | `0.03934` | `0.07298` | `0.00283` | FAIL |
| `EXP-002` | `12x8` Markov xT (Raw Event-Chain) | `val` (`4`) | CPU | `0.05569` | `-0.4732` | `0.20700` | `0.80584` | `0.13124` | `0.14376` | `0.08933` | PASS |
| `EXP-002` | `12x8` Markov xT (Train-Platt Calibrated) | `val` (`4`) | CPU | `0.03647` | `+0.0351` | `0.14542` | `0.80584` | `0.13124` | `0.06695` | `0.01111` | PASS |
| `EXP-002` | Tabular Spatial + Voronoi `MLP` (`128,64`) | `val` (`4`) | CPU | `0.03477` | `+0.0801` | `0.13518` | `0.83899` | `0.17884` | `0.06566` | `0.00723` | PASS |
| `EXP-002` | Tabular Spatial + Voronoi `HGB` (`depth=4`) | `val` (`4`) | CPU | **`0.03419`** | **`+0.0954`** | **`0.13325`** | **`0.84360`** | **`0.19461`** | **`0.06398`** | **`0.00584`** | PASS |
| `EXP-002` | Constant Train Base Rate (`0.0365`) | `test` *(locked)* | CPU | `0.03690` | `+0.0000` | `0.16278` | `0.50000` | `0.03837` | `0.07208` | `0.00186` | FAIL |
| `EXP-002` | `12x8` Markov xT (Raw Event-Chain) | `test` *(locked)* | CPU | `0.05673` | `-0.5373` | `0.21081` | `0.78322` | `0.11811` | `0.14612` | `0.09220` | PASS |
| `EXP-002` | `12x8` Markov xT (Train-Platt Calibrated) | `test` *(locked)* | CPU | `0.03572` | `+0.0319` | `0.14522` | `0.78322` | `0.11811` | `0.06653` | `0.00952` | PASS |
| `EXP-002` | Tabular Spatial + Voronoi `MLP` (`128,64`) | `test` *(locked)* | CPU | `0.03507` | `+0.0497` | `0.13716` | `0.82734` | `0.14747` | `0.06635` | `0.00868` | PASS |
| `EXP-002` | Tabular Spatial + Voronoi `HGB` (`depth=4`) | `test` *(locked)* | CPU | **`0.03424`** | **`+0.0721`** | **`0.13457`** | **`0.83015`** | **`0.15642`** | **`0.06470`** | **`0.00530`** | PASS |
| `EXP-003` | PyG `SpatialGNN` (`T=1`, `gatv2`, `59k`, `ep=4`) | `val` (`4`) | CUDA (`T4 x2`) | **`0.03360`** | **`+0.1111`** | **`0.12986`** | **`0.86162`** | **`0.22791`** | `0.06416` | `0.00589` | PASS |
| `EXP-003` | PyG `SpatioTemporalGNN` (`T=10, gap=2`, `91k`, `ep=4`) | `val` (`4`) | CUDA (`T4 x2`) | `0.03412` | `+0.0973` | `0.13119` | `0.85602` | `0.20887` | `0.07112` | **`0.00552`** | PASS |
| — | PyG `SpatialGNN` & `SpatioTemporalGNN` | `test` *(locked)* | Pending ONE locked eval | — | — | — | — | — | — | — | — |

### 2.2 Per-Vendor Breakdown (`SkillCorner` vs. `Metrica`) & Spatial Monotonicity (`EXP-002`)

* **`val` Per-Vendor (`Metrica Sample_Game_1`: `31,564` frames, `4.90%` pos; `SkillCorner` 3 matches: `99,555` frames, `3.63%` pos):**
  * `markov_cal`: Metrica Brier `0.04542` (BSS `+0.0282`, ROC-AUC `0.81978`, PR-AUC `0.15676`); SkillCorner Brier `0.03363` (BSS `+0.0381`, ROC-AUC `0.80036`, PR-AUC `0.12494`).
  * `hgb`: Metrica Brier `0.04131` (BSS `+0.1161`, ROC-AUC `0.84730`, PR-AUC `0.23580`, ECE `0.00794`); SkillCorner Brier `0.03193` (BSS `+0.0867`, ROC-AUC `0.84063`, PR-AUC `0.17912`, ECE `0.00586`).
  * `mlp`: Metrica Brier `0.04205` (BSS `+0.1002`, ROC-AUC `0.84385`, PR-AUC `0.21456`); SkillCorner Brier `0.03246` (BSS `+0.0716`, ROC-AUC `0.83497`, PR-AUC `0.16476`).
* **Locked `test` Per-Vendor (`Metrica Sample_Game_3` EPTS: `38,864` frames, `3.42%` pos; `SkillCorner` 3 matches: `94,493` frames, `4.01%` pos):**
  * `markov_cal`: Metrica Brier `0.03131` (BSS `+0.0528`, ROC-AUC `0.81858`, PR-AUC `0.15955`, ECE `0.00834`); SkillCorner Brier `0.03754` (BSS `+0.0245`, ROC-AUC `0.76882`, PR-AUC `0.11043`, ECE `0.01042`).
  * `hgb`: Metrica Brier `0.03088` (BSS `+0.0658`, ROC-AUC `0.82375`, PR-AUC `0.15252`, ECE `0.00899`); SkillCorner Brier `0.03562` (BSS `+0.0744`, ROC-AUC `0.83264`, PR-AUC `0.15817`, ECE `0.00410`).
  * `mlp`: Metrica Brier `0.03190` (BSS `+0.0351`, ROC-AUC `0.80147`, PR-AUC `0.13176`, ECE `0.01051`); SkillCorner Brier `0.03637` (BSS `+0.0548`, ROC-AUC `0.83495`, PR-AUC `0.15381`, ECE `0.00911`).
* **Locked `test` Spatial Monotonicity (`hgb` vs. Empirical `y_shot_10s`):**
  * Defensive Third (`39,246` frames): empirical `0.00645` vs. `hgb` `0.00392` (`markov_cal` `0.00838`)
  * Middle Third (`61,750` frames): empirical `0.02290` vs. `hgb` `0.01921` (`markov_cal` `0.02501`)
  * Attacking Third (`32,361` frames): empirical `0.10661` vs. `hgb` `0.10117` (`markov_cal` `0.08203`)
  * Opponent Penalty Box (`6,592` frames): empirical `0.15049` vs. `hgb` `0.15874` (`markov_cal` `0.17889`)

### 2.3 Phase 3 Kaggle GPU `val` Breakdown & Spatial Monotonicity (`EXP-003`)

* **`val` Per-Vendor (`best_epoch=4` restored via early stopping on `val` Log Loss, `patience=5`, `epochs_run=9`):**
  * `SpatialGNN (T=1)`: Metrica Brier `0.04055` (BSS `+0.1323`, LogLoss `0.15066`, ROC-AUC `0.86816`, PR-AUC `0.31530`, ECE `0.01349`); SkillCorner Brier `0.03140` (BSS `+0.1021`, LogLoss `0.12326`, ROC-AUC `0.85740`, PR-AUC `0.19280`, ECE `0.00527`).
  * `SpatioTemporalGNN (T=10, gap=2)`: Metrica Brier `0.04173` (BSS `+0.1071`, LogLoss `0.15397`, ROC-AUC `0.85814`, PR-AUC `0.27241`, ECE `0.00909`); SkillCorner Brier `0.03171` (BSS `+0.0931`, LogLoss `0.12396`, ROC-AUC `0.85330`, PR-AUC `0.17788`, ECE `0.00503`).
* **`val` Spatial Monotonicity (`SpatialGNN` / `SpatioTemporalGNN` vs. Empirical `y_shot_10s`):**
  * Defensive Third (`39,753` frames): empirical `0.00465` vs. `SpatialGNN` `0.00328` / `ST-GNN` `0.00589`
  * Middle Third (`61,030` frames): empirical `0.02617` vs. `SpatialGNN` `0.02081` / `ST-GNN` `0.02870`
  * Attacking Third (`30,336` frames): empirical `0.11129` vs. `SpatialGNN` `0.10987` / `ST-GNN` `0.12362`
  * Opponent Penalty Box (`5,441` frames): empirical `0.18416` vs. `SpatialGNN` `0.15257` / `ST-GNN` `0.16101`
* **Key Diagnostic Observation:** Both GNN models decisively beat Phase 2 `HGB` on `val` (`SpatialGNN` leads with `+0.0180` ROC-AUC, `+0.0333` PR-AUC, `+0.0157` BSS, `-0.00339` Log Loss). Both reached best `val` Log Loss at epoch `4` before overfitting past epoch `5` (stronger on `T=10` GRU due to higher capacity on 15 training matches), indicating that stronger regularization (weight decay / GRU dropout) or evaluating both checkpoints on the locked `test` split is the clear next step.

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
| `SpatialGNN (T=1)` Single Query | Local CPU (`weights_only=True`) | `.pt` (`state_dict`, `best_spatial.pt`) | 1 query (23 nodes) | `2.86 ms` | `3.45 ms` | `<= 200 ms` | **PASS** |
| `SpatioTemporalGNN (T=10)` Single Query | Local CPU (`weights_only=True`) | `.pt` (`state_dict`, `best_stgnn.pt`) | 1 query (`T=10`, 23 nodes) | `28.33 ms` | `38.85 ms` | `<= 200 ms` | **PASS** |
| ST-GNN Single Counterfactual | Desktop CPU (`i7-10700K`) | `torch.export` (`.pt2`) / ONNX | 1 query | — | — | `<= 200 ms` | Pending |
| ST-GNN Single Counterfactual | Laptop CPU | `torch.export` (`.pt2`) / ONNX | 1 query | — | — | `<= 200 ms` | Pending |
| ST-GNN Single Counterfactual | AMD DirectML *(experimental)* | `.pt` (`state_dict`) | 1 query | — | — | `<= 200 ms` | Pending |
| FastAPI `/counterfactual/simulate` | Local Uvicorn | End-to-End HTTP | Concurrent load | — | — | `<= 200 ms` | Pending |
| React-Konva 2D Pitch Canvas | Desktop Browser | HTML5 Canvas | 22 players + Voronoi | — | — | `>= 60 FPS` | Pending |
