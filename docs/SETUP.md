# Environment & Setup Guide

## Prerequisites

- **Python:** Python 3.12 recommended (verified on Python `3.12.16`).
- **Git & Git LFS:** Required only if pulling the ~1.24 GB pretrained SARIMA artifact (`models/best_sarima_model.pkl`).

---

## Standard Installation

```bash
git clone https://github.com/rohitam26/bike-share-demand-forecasting.git
cd bike-share-demand-forecasting

# Create virtual environment
python -m venv .venv

# Activate (Windows PowerShell)
.\.venv\Scripts\Activate.ps1
# Activate (macOS / Linux)
# source .venv/bin/activate

# Install core dependencies
pip install -r requirements.txt
```

---

## Dependency Reference

### Core Dependencies ([`requirements.txt`](../requirements.txt))

| Package | Role in Application |
|---|---|
| `streamlit` | Web dashboard server, layout, caching, and interactive controls |
| `pandas` | CSV ingestion, timestamp indexing, rolling/lag alignment, SQLite query loading |
| `numpy` | Numerical operations, cyclical trig encodings, clipping, confidence bounds |
| `lightgbm` | Deserialization and inference for `best_lightgbm_model.pkl` and `lightgbm_model.pkl` |
| `joblib` | Loading serialized `.pkl` model bundles |
| `plotly` | Interactive line, bar, and confidence-band visualizations |
| `shap` | `TreeExplainer` for live local SHAP explanations |

> **Note:** `requirements.txt` intentionally leaves package versions unpinned as originally authored in the repository. Verification was performed with `streamlit==1.68.0`, `pandas==3.1.2`, `numpy==2.5.5`, `lightgbm==4.7.0`, `joblib==1.6.0`, `plotly==7.2.0`, and `shap==0.54.1` on Python `3.12.16`.

### Optional Runtime Dependencies (Not Listed in `requirements.txt`)

| Package | Where Used | Fallback Behavior if Missing |
|---|---|---|
| `statsmodels` | Live inference with `models/best_sarima_model.pkl` in `forecast_sarima()` | `app.py` catches loading/runtime errors and displays precomputed intervals from `results/october_sarima_prediction_intervals.csv` |
| `matplotlib` | `configure_matplotlib_saas()` in `application/utils/ui_theme.py` | Wrapped in `try ... except Exception: pass`; UI renders identically without it |

---

## Git LFS Artifact (`models/best_sarima_model.pkl`)

`models/best_sarima_model.pkl` is approximately **1.24 GB** (`1,236,254,088` bytes) and is tracked via Git LFS ([`.gitattributes`](../.gitattributes)).

- **Running without downloading 1.24 GB (default light setup):** No extra steps are needed. All LightGBM models, Seasonal Average forecasts, evaluation comparisons, error diagnostics, SQLite persistence, and SHAP explainability run live, while selecting **SARIMA** on the **Demand Forecast** page gracefully falls back to precomputed SARIMA baseline intervals.
- **Enabling live SARIMA inference:**
  ```bash
  git lfs install
  git lfs pull
  pip install statsmodels
  ```

---

## Running & Troubleshooting

Start the application from the repository root:

```bash
streamlit run application/app.py
```

### Running Automated Tests

Install development/test dependencies and run the `pytest` suite (which uses an isolated temporary SQLite path via `BIKESHARE_DB_PATH` so `data/planner.db` is never modified):

```bash
pip install -r requirements-dev.txt
pytest -v
```

- **Local SQLite Database:** On first launch, `init_planner_db()` automatically creates `data/planner.db` (ignored by `.gitignore`).
- **Port Conflict:** Run `streamlit run application/app.py --server.port 8502` if port `8501` is already in use.
- **SHAP Fallback:** If `shap.TreeExplainer` raises an exception in restricted environments, `compute_live_shap_explanation()` automatically switches to LightGBM's native `pred_contrib=True` TreeSHAP computation.
