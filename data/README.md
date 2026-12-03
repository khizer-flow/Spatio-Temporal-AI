# Tactical-AI Data Directory (`data/`)

> **Strict Policy:** Never commit raw tracking feeds, processed tensors, model checkpoints (`.pt` / `.pth`), or broadcast video files (`.mp4`) to Git. Only this `README.md` and `.gitkeep` placeholders are tracked in version control.

---

## 1. Storage Configuration (`TACTICAL_DATA_DIR`)

All scripts and ML pipelines resolve the data root via the environment variable `TACTICAL_DATA_DIR` (configured in your gitignored `.env` file, defaulting to `./data`):

* **Standalone `D:\` Repo (`D:\Spatio-Temporal-AI\.env`):** `TACTICAL_DATA_DIR=./data`
* **Workspace Junction (`C:\Users\DELL\Desktop\FYP 30%\.env`):** `TACTICAL_DATA_DIR=D:/Spatio-Temporal-AI/data`
* **GPU Desktop PC:** Set `TACTICAL_DATA_DIR=./data` (or point to an NVMe/secondary data drive).

---

## 2. Directory Layout

```text
${TACTICAL_DATA_DIR}/
├── raw/                        # Untouched open-source downloads (managed by scripts/pull_datasets.py)
│   ├── inventory_audit.json    # Machine-generated frame & quality audit
│   ├── metrica/                # Metrica Sports Sample_Game_1, 2 (CSV 25 Hz) & 3 (EPTS 25 Hz)
│   ├── skillcorner/            # SkillCorner Open Data (10 matches @ 10 Hz JSONL + dynamic events)
│   └── statsbomb/              # StatsBomb Open Data (Curated World Cup 2022 360 + Event pack)
└── processed/                  # Phase 1+ standardized 105m x 68m 10 Hz Parquet/NPZ & PyG caches
```

---

## 3. Dataset Sources & Licensing

1. **Metrica Sports Open Data** (`https://github.com/metrica-sports/sample-data`)
   * **Content:** 3 full professional matches at 25 Hz (`Sample_Game_1`, `Sample_Game_2` in normalized `[0,1]` CSV; `Sample_Game_3` in FIFA EPTS XML/TXT + JSON events).
   * **License:** Open sample data for academic research and educational evaluation.
2. **SkillCorner Open Data** (`https://github.com/SkillCorner/opendata`)
   * **Content:** 11 full Australian A-League matches (2024–2025) pulled by default (`20` total available via `--skillcorner-all`) broadcast tracking at 10 Hz (`_tracking_extrapolated.jsonl`), match metadata (`_match.json`), dynamic events, and phases of play.
   * **License:** CC BY 4.0 / SkillCorner Open Data academic & non-commercial terms.
3. **StatsBomb Open Data & StatsBomb 360** (`https://github.com/statsbomb/open-data`)
   * **Content:** Curated FIFA World Cup 2022 benchmark matches with event streams and 360 freeze-frame spatial coordinates.
   * **License:** StatsBomb Public Data User Agreement (academic/non-commercial attribution required).

---

## 4. Reproducing the Dataset Pull

```bash
python scripts/pull_datasets.py
```

Run `python scripts/pull_datasets.py --verify-only` to re-run `kloppy` smoke tests and regenerate `inventory_audit.json` without re-downloading.
