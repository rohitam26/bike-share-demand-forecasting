# BikeShare Demand Planner

**End-to-end hourly bike-share demand forecasting system pairing recursive LightGBM regression, SARIMA and seasonal baselines, TreeSHAP explainability, and an interactive Streamlit analytics application.**

[![Python 3.12](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-Dashboard-FF4B4B?logo=streamlit&logoColor=white)](https://streamlit.io/)
[![LightGBM](https://img.shields.io/badge/LightGBM-GBDT-02569B)](https://lightgbm.readthedocs.io/)
[![SHAP](https://img.shields.io/badge/SHAP-TreeExplainer-6366F1)](https://shap.readthedocs.io/)
[![Plotly](https://img.shields.io/badge/Plotly-Interactive_Charts-3F4F75?logo=plotly&logoColor=white)](https://plotly.com/python/)
[![SQLite](https://img.shields.io/badge/SQLite-Operational_Store-003B57?logo=sqlite&logoColor=white)](https://www.sqlite.org/)

---

## Table of Contents

1. [Project Overview](#1-project-overview)
2. [Problem Statement](#2-problem-statement)
3. [Project Objectives](#3-project-objectives)
4. [Key Features](#4-key-features)
5. [Application Screenshots](#5-application-screenshots)
6. [System Architecture](#6-system-architecture)
7. [Data Processing Pipeline](#7-data-processing-pipeline)
8. [Exploratory Data Analysis](#8-exploratory-data-analysis)
9. [Feature Engineering](#9-feature-engineering)
10. [Forecasting Methodology](#10-forecasting-methodology)
11. [Machine Learning Algorithms](#11-machine-learning-algorithms)
12. [Model Comparison & Evaluation Results](#12-model-comparison--evaluation-results)
13. [Evaluation Methodology](#13-evaluation-methodology)
14. [Explainable AI Implementation](#14-explainable-ai-implementation)
15. [Application Architecture](#15-application-architecture)
16. [Technology Stack](#16-technology-stack)
17. [Repository Structure](#17-repository-structure)
18. [Installation & Environment Configuration](#18-installation--environment-configuration)
19. [Running Instructions & Usage Guide](#19-running-instructions--usage-guide)
20. [Limitations & Future Improvements](#20-limitations--future-improvements)
21. [References, Contribution & License](#21-references-contribution--license)

---

## 1. Project Overview

**BikeShare Demand Planner** is a multi-model hourly bike-rental forecasting and decision-support system built on the UCI Bike Sharing dataset (17,379 hourly observations across 2011–2012). It combines:

- **Pretrained Forecasting Engines:** A tuned 15-feature `LGBMRegressor` (`best_lightgbm_model.pkl`), a 14-feature reduced `LGBMRegressor` (`lightgbm_model.pkl`), a two-week Seasonal Average baseline (`best_seasonal_config.json`), and a `SARIMA(1,0,1)x(2,0,1,24)` statistical model (`best_sarima_model.pkl`, stored via Git LFS with precomputed fallback intervals).
- **Precomputed Evaluation & Robustness Benchmarks:** 672-hour validation (September 2012) and 672-hour holdout evaluation (October 1–28, 2012) covering accuracy metrics, hourly/time-period error profiles, demand-tier accuracy, extreme error logs, and ±10% historical perturbation sensitivity.
- **Explainable AI (SHAP):** Global TreeSHAP feature attribution across 672 validation hours, local holdout attributions across October 2012, and live per-hour SHAP calculation with plain-English explanations.
- **Interactive Analytics Application:** A six-page Streamlit dashboard (`application/app.py`) backed by SQLite persistence (`data/planner.db`) for forecast run logging and actual-vs-predicted reconciliation.

> **Repository Scope Note:** The original training, tuning, and offline evaluation scripts/notebooks are not stored in this repository. All documented model parameters, splits, and metrics are verified directly from the serialized model artifacts, JSON metadata, CSV benchmark outputs, and application source code.

---

## 2. Problem Statement

Urban bike-sharing operators face sharp intra-day and day-of-week demand swings driven by morning/evening commuter peaks, weekend leisure riding, seasonal growth, and weather disruptions. Accurate short-to-medium-horizon hourly forecasts (24 to 168 hours) are required to support station rebalancing, fleet maintenance scheduling, and capacity planning—while remaining interpretable to operations teams when demand spikes or drops unexpectedly.

---

## 3. Project Objectives

1. **Leakage-Safe Autoregressive Forecasting:** Engineer calendar, cyclical, lag, and rolling-window features computed strictly from past observations (`history.index < timestamp`) and execute multi-step recursive forecasting without future data leakage.
2. **Rigorous Model Benchmarking:** Compare gradient boosted decision trees (`LightGBM`) against a domain-strong `Two-Week Seasonal Average` heuristic and classical `SARIMA` over a contiguous 4-week holdout period.
3. **Diagnostic Error & Robustness Profiling:** Quantify model behavior by hour of day, time-of-day segment, demand volume tier, weather regime, and historical feature perturbations.
4. **Actionable Explainability:** Expose global and local SHAP feature attributions translated into plain-English operational summaries.
5. **Operational Usability:** Deliver a clean multi-page web dashboard supporting live forecast generation, CSV export, what-if weather scenario overlays, and SQLite-backed actuals reconciliation.

---

## 4. Key Features

- **Multi-Model Live Inference:** Run 24h–168h forecasts using Best LightGBM (15F), Reduced LightGBM (14F), Seasonal Average (2-Week), or SARIMA (live LFS model or precomputed interval fallback).
- **Optional Weather Scenario Overlay:** Post-hoc multiplier (`0.40x`–`1.25x`) simulating clear, misty, rainy, or stormy conditions alongside temperature and humidity sliders without mutating base model predictions.
- **Holdout Benchmark & Error Diagnostics:** Interactive October 1–28, 2012 actual-vs-predicted overlays, daily MAE trajectories, hyperparameter tuning comparisons, hourly MAE heat bars, and extreme error logs.
- **SQLite Operational Ledger:** Automatically persists forecast runs (`saved_forecasts`) and allows operators to log actual hourly rentals (`actual_observations`) to track live MAE/RMSE.
- **Global & Local SHAP Intelligence:** Interactive TreeSHAP breakdowns for precomputed holdout hours and newly generated live forecasts.

---

## 5. Application Screenshots

Captured directly from the running Streamlit application (`streamlit run application/app.py`) at `1440×900` desktop resolution without modifying the interface.

| Executive Overview | Interactive Demand Forecast |
| :---: | :---: |
| ![Executive Overview](assets/screenshots/overview.png) | ![Demand Forecast](assets/screenshots/demand_forecast.png) |
| **Model Comparison & Validation** | **Historical Data & Actuals Ledger** |
| ![Model Comparison](assets/screenshots/model_comparison.png) | ![Historical Data](assets/screenshots/historical_data.png) |
| **Analytics & Error Diagnostics** | **Explainable AI (SHAP)** |
| ![Analytics & Insights](assets/screenshots/analytics_insights.png) | ![Explainable AI](assets/screenshots/explainability.png) |

---

## 6. System Architecture

```mermaid
flowchart LR
    subgraph Artifacts["Persisted Data & Model Artifacts"]
        CSV["data/hour.csv\n(17,379 hourly rows)"]
        LGBM15["models/best_lightgbm_model.pkl\n(15-Feature LGBMRegressor)"]
        LGBM14["models/lightgbm_model.pkl\n(14-Feature LGBMRegressor)"]
        SEAS["models/best_seasonal_config.json\n(Lags 168h & 336h)"]
        SAR["models/best_sarima_model.pkl\n(Git LFS / CSV fallback)"]
        RES["results/*.csv & predictions/*.csv\n& explainability/*"]
    end

    subgraph Engine["Application Inference & Services"]
        FC["application/utils/forecasting.py\nRecursive 15F Feature Engine"]
        PS["application/utils/planner_services.py\nMulti-Model Inference, SQLite & XAI"]
        TH["application/utils/ui_theme.py\nSaaS Styling & Plotly Helpers"]
    end

    subgraph App["Streamlit UI (application/app.py)"]
        UI["6-Page Analytics Dashboard"]
        DB[("data/planner.db\nSQLite Ledger")]
    end

    CSV --> FC
    LGBM15 --> FC
    CSV --> PS
    LGBM14 --> PS
    SEAS --> PS
    SAR --> PS
    RES --> App
    FC --> UI
    PS --> UI
    TH --> UI
    PS <--> DB
```

Detailed system and module documentation is available in [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

---

## 7. Data Processing Pipeline

1. **Ingestion (`data/hour.csv`):** Loads 17,379 hourly records (`2011-01-01` to `2012-12-31`) with 17 columns and zero NaN entries.
2. **Timestamp Construction:** Combines `dteday` and `hr` via `pd.to_datetime(df["dteday"]) + pd.to_timedelta(df["hr"], unit="h")`, setting a sorted `DatetimeIndex`.
3. **Calendar Continuity Audit:** Across the 17,544-hour span (`2011-01-01 00:00` to `2012-12-31 23:00`), 165 hourly timestamps are absent in the source data—most notably a 36-hour outage from `2012-10-29 01:00` through `2012-10-30 12:00` during Hurricane Sandy. Exact timestamp-based lag lookup (`reindex([lag_timestamp])`) handles missing hours safely without shifting indices.
4. **UI Enrichment (`load_full_dataset`):** Maps integer codes (`season`, `weathersit`, `weekday`) to human-readable labels and denormalizes `temp` (`×41 °C`), `hum` (`×100 %`), and `windspeed` (`×67 km/h`) for historical inspection only.

See [docs/DATA_PIPELINE.md](docs/DATA_PIPELINE.md) for the complete schema and data dictionary.

---

## 8. Exploratory Data Analysis

Key empirical distributions observed in `data/hour.csv` (`3,292,679` total rentals: `2,672,662` registered / `620,017` casual):

| Dimension | Segment | Hours | Mean Rentals/Hr | Peak Rentals/Hr |
|---|---|---:|---:|---:|
| **Overall Target (`cnt`)** | Full Dataset (2011–2012) | 17,379 | 189.46 | 977 |
| **Year** | 2011 (`yr=0`) | 8,645 | 143.79 | 651 |
| **Year** | 2012 (`yr=1`) | 8,734 | 234.67 | 977 |
| **Season** | Spring (`1`) / Summer (`2`) / Fall (`3`) / Winter (`4`) | 4,242 / 4,409 / 4,496 / 4,232 | 111.11 / 208.34 / 236.02 / 198.87 | 801 / 957 / 977 / 967 |
| **Day Type** | Working Day (`1`) vs. Weekend/Holiday (`0`) | 11,865 vs. 5,514 | 193.21 vs. 181.41 | 977 vs. 783 |
| **Weather** | Clear (`1`) / Mist (`2`) / Light Rain (`3`) / Heavy (`4`) | 11,413 / 4,544 / 1,419 / 3 | 204.87 / 175.17 / 111.58 / 74.33 | 977 / 957 / 891 / 164 |

- **Bimodal Weekday Commute vs. Unimodal Weekend Leisure:** Working days peak sharply at `17:00` (`525.3`), `18:00` (`492.2`), and `08:00` (`477.0`), whereas weekends/holidays peak broadly around `13:00` (`372.7`), `12:00` (`366.3`), and `14:00` (`364.6`).
- **October Holdout Weather Sensitivity (`results/october_weather_demand_correlations.csv`):** Daily demand correlates positively with temperature (`+0.258`) and negatively with humidity (`-0.364`) and windspeed (`-0.254`). Clear October days averaged `7,298` daily rentals vs. `6,345` on misty days and `4,639` on light rain days.

---

## 9. Feature Engineering

The primary production model (`best_lightgbm_model.pkl`) consumes **15 purely temporal and autoregressive demand features**—no exogenous weather columns are included in the trained model inputs:

| Category | Features (15 Total) | Construction Logic |
|---|---|---|
| **Calendar & Cyclical (4)** | `hour`, `day_of_week`, `hour_sin`, `hour_cos` | Discrete hour/weekday + $\sin(2\pi h / 24)$, $\cos(2\pi h / 24)$ clock continuity |
| **Exact Timestamp Lags (5)** | `lag_1`, `lag_24`, `lag_48`, `lag_168`, `lag_336` | Exact `timestamp - Timedelta(hours=k)` lookup via `.reindex(...)` (1h, 1d, 2d, 7d, 14d) |
| **Leakage-Safe Rolling (6)** | `rolling_mean_{6,24,168}`, `rolling_std_{6,24,168}` | `.tail(window)` computed strictly over `history.index < timestamp` |

The secondary 14-feature LightGBM model (`lightgbm_model.pkl`) uses `hour`, `day_of_week`, `day_of_month`, `month`, `year`, `is_weekend`, `lag_{1,24,48,168}`, and `rolling_{mean,std}_{24,168}`.

---

## 10. Forecasting Methodology

Multi-step forecasting runs **autoregressively** in `forecast_next_hours` (`application/utils/forecasting.py`):

```mermaid
flowchart LR
    H["Historical Series (cnt)\nUp to t_0"] --> F["Generate 15 Features\nfor Timestamp t"]
    F --> M["LightGBM Predict\ny_hat(t)"]
    M --> C["Clip Non-Negative\nmax(y_hat(t), 0)"]
    C --> A["Append y_hat(t) to History\nat Timestamp t"]
    A -->|"Repeat for t+1 ... t+H"| F
```

- **Confidence Band (LightGBM & Seasonal Average):** Symmetric empirical 95% band `predicted_cnt ± 1.96 × validation_RMSE`, clipped below at `0`.
- **SARIMA Confidence Band:** Native `get_forecast(steps=hours).conf_int(alpha=0.05)` when live model is present, or `results/october_sarima_prediction_intervals.csv` fallback.
- **Post-Hoc Weather Scenario Overlay (UI Only):** `apply_weather_scenario_adjustment` applies an optional bounded heuristic multiplier (`[0.40, 1.25]`) based on `weathersit`, `temp`, and `hum` as a separate `scenario_adjusted_cnt` series without altering model weights or base predictions.

---

## 11. Machine Learning Algorithms

Verified directly from serialized `.pkl` and `.json` artifacts:

1. **Best LightGBM (`models/best_lightgbm_model.pkl`):** `LGBMRegressor` (`gbdt`, `regression`/L2, `n_estimators=700`, `learning_rate=0.03`, `num_leaves=31`, `max_depth=6`, `min_child_samples=40`, `reg_alpha=0.1`, `reg_lambda=0.1`, `random_state=42`) on 15 features.
2. **Reduced LightGBM (`models/lightgbm_model.pkl`):** `LGBMRegressor` (`n_estimators=500`, `learning_rate=0.05`, `num_leaves=31`, `max_depth=8`, `min_child_samples=20`, `random_state=42`) on 14 features, corresponding to the top grid configuration in `results/hyperparameter_tuning.csv`.
3. **Two-Week Seasonal Average (`models/best_seasonal_config.json`):** Arithmetic mean of `lag_168` and `lag_336` (same hour 7 and 14 days earlier).
4. **SARIMA (`models/best_sarima_model.pkl`):** Seasonal ARIMA `(1,0,1)×(2,0,1,24)` capturing autoregressive momentum and 24-hour seasonality.

Full model details and hyperparameter tuning results are documented in [docs/MACHINE_LEARNING.md](docs/MACHINE_LEARNING.md).

---

## 12. Model Comparison & Evaluation Results

### Final Holdout Test Comparison (`2012-10-01` to `2012-10-28`, 672 Hours)

Verified against `results/final_test_comparison.csv` and `predictions/*.csv`:

| Model | MAE | RMSE | MAPE (%) | R² Score | Notes |
|---|---:|---:|---:|---:|---|
| **LightGBM (15-Feature)** | 55.62 | **89.54** | 39.58 | **0.859** | Lowest RMSE & highest R²; recursive 672h inference |
| **Seasonal Naive (2-Week Avg)** | **55.61** | 95.34 | **32.16** | 0.840 | Strong non-parametric baseline; lower percentage error on low-volume hours |
| **SARIMA `(1,0,1)×(2,0,1,24)`** | 85.45 | 127.83 | 66.42 | 0.713 | Captures daily cycle but struggles with weekly/multi-scale nonlinearity |

### Validation & Timing Benchmarks

- **September Validation (`2012-09-03` to `2012-09-30`, 672h):** Best LightGBM achieved `MAE = 33.83`, `RMSE = 53.74` (`models/lightgbm_metadata.json`); Two-Week Seasonal Average achieved `MAE = 53.14`, `RMSE = 94.62` (`models/best_seasonal_config.json`).
- **Compute Profile (`results/model_comparison.csv`, earlier benchmark):** 14-feature LightGBM trained in `1.09s` (`12.18s` recursive 672h forecast) vs. SARIMA `27.04s` training (`9.99s` forecast).

See [docs/MODEL_EVALUATION.md](docs/MODEL_EVALUATION.md) for weekly, demand-tier, hourly, time-period, extreme error, and perturbation robustness analyses.

---

## 13. Evaluation Methodology

Cross-verification of `data/hour.csv`, `explainability/shap_values.npy`, `models/*.json`, and `results/*.csv` establishes a strict chronological split:

- **Training Set (`2011-01-01 00:00` – `2012-09-02 23:00`, 14,539 rows):** Mean target `cnt = 179.575`, matching the exact SHAP base value (`179.574788`).
- **Validation Set (`2012-09-03 00:00` – `2012-09-30 23:00`, 672 rows / 4 weeks):** Used for model selection and validation RMSE calibration.
- **Holdout Test Set (`2012-10-01 00:00` – `2012-10-28 23:00`, 672 rows / 4 weeks):** Contiguous 4-week out-of-time evaluation ending immediately before the Hurricane Sandy service disruption on `2012-10-29`.
- **Metrics Evaluated:** `MAE`, `RMSE`, `MAPE (%)`, and `R²` (`R2 Score`).

---

## 14. Explainable AI Implementation

TreeSHAP (`shap.TreeExplainer`, with native LightGBM `pred_contrib=True` fallback) decomposes every prediction into additive feature contributions relative to the training baseline (`179.57` rentals/hr).

- **Global Feature Importance (`explainability/shap_feature_importance.csv` over 672 validation hours):**
  1. `lag_1` (`159.73` mean `|SHAP|`) — immediate hourly momentum.
  2. `lag_168` (`25.07`) & `lag_336` (`19.72`) — 7-day and 14-day weekly seasonality.
  3. `hour_cos` (`14.23`), `hour` (`11.95`), `hour_sin` (`6.44`) — circadian commuter rhythm.
  4. `rolling_mean_6` (`7.10`) & `lag_24` (`5.94`) — short-term and prior-day baseline.
- **Local & Plain-English XAI:** The UI displays bar-chart SHAP contributions alongside natural-language cards identifying baseline offset, top demand-increasing drivers, and top demand-decreasing drivers.

See [docs/EXPLAINABILITY.md](docs/EXPLAINABILITY.md) for full global and local SHAP mechanics.

---

## 15. Application Architecture

| Page | Primary Functions | Backing Artifacts / Services |
|---|---|---|
| **Overview** | KPIs, 7–60d lookback demand chart, weekday vs. weekend curve, 15F spec, holdout snapshot | `data/hour.csv`, `final_test_comparison.csv` |
| **Demand Forecast** | 4-model live 24h–168h inference, CI band, 48h context, weather overlay, CSV export | `forecasting.py`, `planner_services.py`, `planner.db` |
| **Model Comparison** | Holdout overlay (2–28d), daily MAE chart, accuracy/latency/tuning tables | `predictions/*.csv`, `results/*.csv` |
| **Historical Data & Actuals** | Filterable historical table, past SQLite runs, actuals form, live reconciliation MAE/RMSE | `data/hour.csv`, `data/planner.db` |
| **Analytics & Insights** | Hourly MAE, segment MAE, weather correlations, demand tiers, ±10% sensitivity, extreme errors | `results/lightgbm_*.csv`, `results/october_*.csv` |
| **Explainable AI** | Global SHAP ranking + Local Explorer (Live Run, October Holdout, Sample Hour) + plain-English cards | `explainability/*`, `october_lightgbm_*.csv`, `shap` |

---

## 16. Technology Stack

| Layer | Technology | Role in System |
|---|---|---|
| **Core Language** | Python 3.12 | Runtime for inference engine, data processing, and UI |
| **ML & Forecasting** | LightGBM, scikit-learn, statsmodels (optional) | Gradient boosted regression and SARIMA time-series forecasting |
| **Explainability** | SHAP (`TreeExplainer`) | Exact tree-based global and local feature attribution |
| **Data & Serialization** | pandas, NumPy, joblib | Time-series alignment, feature matrices, model persistence |
| **Visualization & UI** | Streamlit, Plotly, Matplotlib | Interactive SaaS dashboard, custom CSS theme, unified-hover charts |
| **Operational Persistence** | SQLite (`sqlite3`) | Local storage of forecast runs and actual observation reconciliation |

---

## 17. Repository Structure

```text
bike-share-demand-forecasting/
├── .github/
│   ├── ISSUE_TEMPLATE/          # Bug report and feature request templates
│   ├── workflows/               # GitHub Actions repository validation CI
│   └── PULL_REQUEST_TEMPLATE.md # Pull request checklist template
├── .streamlit/
│   └── config.toml              # Light SaaS theme and server configuration
├── application/
│   ├── .streamlit/config.toml   # App-local Streamlit config mirror
│   ├── app.py                   # 6-page Streamlit dashboard entrypoint
│   └── utils/
│       ├── evaluation.py        # Leakage-safe regime benchmarks & anomaly detection
│       ├── forecasting.py       # 15F feature builder & recursive LightGBM inference
│       ├── planner_services.py  # Multi-model inference, intervals, SQLite & SHAP
│       └── ui_theme.py          # Enterprise SaaS CSS, KPI cards & Plotly theme
├── assets/
│   └── screenshots/             # Genuine screenshots of all 6 dashboard pages
├── data/
│   └── hour.csv                 # UCI Bike Sharing hourly dataset (17,379 rows)
├── docs/                        # Detailed architecture, ML, data, eval, XAI & setup docs
├── explainability/              # Validation SHAP array, global importance & sample row
├── models/                      # Pretrained LightGBM models, configs & Git LFS SARIMA
├── predictions/                 # October 2012 holdout forecast CSVs (672 rows each)
├── results/                     # Holdout comparison, tuning, weather & robustness CSVs
├── tests/                       # Pytest suite (forecasting, services, evaluation, AppTest)
├── .gitattributes               # Git LFS tracking rule for models/best_sarima_model.pkl
├── .gitignore                   # Excludes .venv/, __pycache__/, data/planner.db, *.zip
├── CONTRIBUTING.md              # Contribution workflow and repository standards
├── README.md                    # Project overview and complete documentation index
├── requirements-dev.txt         # Runtime requirements + pytest for local/CI testing
└── requirements.txt             # Core Python dependencies
```

---

## 18. Installation & Environment Configuration

```bash
git clone https://github.com/rohitam26/bike-share-demand-forecasting.git
cd bike-share-demand-forecasting

# Create and activate a Python 3.12 virtual environment
python -m venv .venv
# Windows PowerShell:
.\.venv\Scripts\Activate.ps1
# macOS / Linux:
# source .venv/bin/activate

pip install -r requirements.txt
```

- **Git LFS Note (`models/best_sarima_model.pkl`):** The pretrained SARIMA artifact (~1.24 GB) is tracked via Git LFS. If Git LFS was not pulled during clone, you can either run `git lfs pull` or run the application immediately using its built-in fallback to `results/october_sarima_prediction_intervals.csv`.
- **Optional Dependencies:** `statsmodels` (only needed to run live `best_sarima_model.pkl` inference) and `matplotlib` (optional rcParams styling, gracefully skipped if absent) are not pinned in `requirements.txt`. See [docs/SETUP.md](docs/SETUP.md) for full details.

---

## 19. Running Instructions & Usage Guide

Launch the Streamlit dashboard from the repository root:

```bash
streamlit run application/app.py
```

Run the automated test suite (`pytest`):

```bash
pip install -r requirements-dev.txt
pytest -v
```

### Quick Usage Walkthrough

1. **Inspect Baseline Patterns:** Open **Overview** to examine recent demand windows (7–60 days), weekday/weekend hourly curves, and the 15-feature pipeline table.
2. **Generate Multi-Day Forecasts:** Go to **Demand Forecast**, choose a model and horizon (`24–168` hours), optionally toggle **Weather & Scenario Options**, and click **Generate Forecast**. Export predictions via **Download Forecast CSV**.
3. **Compare Model Performance:** Use **Model Comparison** to inspect October 1–28 holdout overlays, daily MAE trajectories, and hyperparameter tuning tables.
4. **Reconcile Actuals:** Log observed hourly rentals under **Historical Data & Actuals -> Enter Actuals** and review live MAE/RMSE in **Combined View**.
5. **Audit Errors & Drivers:** Review peak-hour misses in **Analytics & Insights** and per-hour SHAP drivers in **Explainable AI**.

---

## 20. Limitations & Future Improvements

### Observed Limitations
- **No Exogenous Weather Inputs in Trained Models:** LightGBM uses only calendar and autoregressive lag/rolling features. As evidenced by extreme forecast errors (`2012-10-02 08:00`: predicted `692.3` vs. actual `134` during rain, error `-558.3`), sudden weather shocks at rush hour cannot be anticipated from lagged counts alone.
- **Recursive Error Accumulation:** Over multi-day horizons (e.g., 168h or 672h), `lag_1` and rolling means rely on prior predictions rather than ground truth, causing validation MAE (`33.83`) to widen to `55.62` on the 672-hour recursive October holdout.
- **Training Scripts Not Included:** Model retraining and hyperparameter search workflows must be reconstructed from the documented specifications if retraining is required.
- **Calendar Gaps:** 165 missing hours exist in `data/hour.csv` (including the 36-hour Hurricane Sandy gap), which can introduce `NaN` lag values if forecasting across gaps (`LightGBM` handles missing values natively, while `Seasonal Average` falls back to available lags/24h mean).

### Planned Future Improvements
- Integrate forecasted/actual weather (`temp`, `hum`, `weathersit`, `windspeed`) and holiday indicators natively into gradient boosted models.
- Add reproducible training, cross-validation, and SHAP generation scripts plus automated `pytest` suites.
- Implement direct multi-horizon forecasting models or quantile LightGBM regression for calibrated prediction intervals.

---

## 21. References, Contribution & License

- **Dataset:** Fanaee-T, Hadi, and Joao Gama. *"Event labeling combining ensemble detectors and background knowledge."* Progress in Artificial Intelligence (2013): 1–15. [UCI Machine Learning Repository — Bike Sharing Dataset](https://archive.ics.uci.edu/ml/datasets/bike+sharing+dataset).
- **Documentation Index:** [Architecture](docs/ARCHITECTURE.md) · [Machine Learning](docs/MACHINE_LEARNING.md) · [Data Pipeline](docs/DATA_PIPELINE.md) · [Model Evaluation](docs/MODEL_EVALUATION.md) · [Explainability](docs/EXPLAINABILITY.md) · [Setup Guide](docs/SETUP.md)
- **Contributing:** See [CONTRIBUTING.md](CONTRIBUTING.md) for branch, commit, and validation standards.
- **License:** No `LICENSE` file has been added yet pending repository owner selection.
