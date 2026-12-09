# System Architecture

## Overview

The **BikeShare Demand Planner** follows a decoupled artifact-serving architecture: pretrained models, precomputed evaluation benchmarks, and SHAP attribution tables are stored on disk and served by a modular Python inference layer into a six-page Streamlit analytics application backed by local SQLite persistence.

```mermaid
flowchart TB
    subgraph Storage["Persisted Data & Artifact Layer"]
        D1["data/hour.csv\n(17,379 hourly rows)"]
        M1["models/best_lightgbm_model.pkl\n(15F LGBMRegressor bundle)"]
        M2["models/lightgbm_model.pkl\n(14F LGBMRegressor)"]
        M3["models/best_seasonal_config.json\n(2-week lag config)"]
        M4["models/best_sarima_model.pkl\n(Git LFS SARIMA)"]
        P1["predictions/*.csv\n(672h October holdout)"]
        R1["results/*.csv\n(16 benchmark & error CSVs)"]
        X1["explainability/*\n(npy + global/local CSVs)"]
    end

    subgraph Services["Application Utility Layer (application/utils/)"]
        FC["forecasting.py\nload_forecasting_engine()\ngenerate_historical_features()\nforecast_next_hours()"]
        PS["planner_services.py\nMulti-model inference & Hybrid\nCalibrated intervals, SQLite & XAI"]
        EV["evaluation.py\nLeakage-safe regime benchmarks\nInterval calibration & anomalies"]
        UI["ui_theme.py\nSaaS CSS, KPI/Insight cards\napply_saas_chart_style()"]
    end

    subgraph Runtime["Presentation & Operational State"]
        APP["application/app.py\n6-Page Streamlit Router"]
        DB[("data/planner.db\nsaved_forecasts\nactual_observations")]
    end

    D1 --> FC
    M1 --> FC
    D1 --> PS
    M2 --> PS
    M3 --> PS
    M4 -.->|"Fallback to october_sarima_prediction_intervals.csv if absent"| PS
    FC --> APP
    PS --> APP
    UI --> APP
    P1 --> APP
    R1 --> APP
    X1 --> APP
    PS <--> DB
```

---

## Component Responsibilities

### 1. Presentation Layer ([`application/app.py`](../application/app.py))
- Configures wide-layout Streamlit page settings and injects custom CSS via `inject_saas_theme()` and `configure_matplotlib_saas()`.
- Initializes the local SQLite database on startup via `init_planner_db(DB_PATH)`.
- Caches heavyweight resources using Streamlit decorators:
  - `@st.cache_resource` -> `load_engine()` loads `history`, `model`, and `feature_cols` once per server session.
  - `@st.cache_data` -> `get_full_dataset()` loads and enriches `data/hour.csv` with readable calendar/weather labels and denormalized physical units.
- Routes sidebar navigation across six pages:
  1. `render_overview_page()` — Executive Overview
  2. `render_forecast_page()` — Interactive Demand Forecast
  3. `render_model_comparison_page()` — Model Comparison & Validation
  4. `render_historical_and_actuals_page()` — Historical Data & Actuals Ledger
  5. `render_analytics_page()` — Analytics & Error Diagnostics
  6. `render_explainability_page()` — Explainable AI (SHAP Intelligence)

### 2. Primary Forecasting Engine ([`application/utils/forecasting.py`](../application/utils/forecasting.py))
- `load_forecasting_engine(data_path, model_path)`: Reads `data/hour.csv`, builds a sorted hourly `DatetimeIndex` (`dteday + hr`), and unpacks `bundle["model"]` and `bundle["features"]` from `models/best_lightgbm_model.pkl`.
- `add_calendar_features(timestamp)`: Computes `hour`, `day_of_week`, `hour_sin`, and `hour_cos`.
- `generate_historical_features(timestamp, history)`: Constructs the 15-feature vector for a target timestamp using exact timestamp `.reindex(...)` for lags and strictly pre-target slices (`history.index < timestamp`) for rolling means/standard deviations.
- `forecast_next_hours(history, model, feature_cols, hours=24)`: Iteratively generates hourly predictions from `history.index.max() + 1h`, clips predictions at `>= 0`, records the generated feature matrix for downstream SHAP explanations, and appends each predicted value into `history` for subsequent autoregressive steps.

### 3. Multi-Model Inference, Persistence & XAI ([`application/utils/planner_services.py`](../application/utils/planner_services.py))
- **Additional Model Runners:**
  - `forecast_reduced_lightgbm()`: Loads `models/lightgbm_model.pkl`, builds its 14 features (`model.feature_name_`), and forecasts recursively.
  - `forecast_seasonal_average()`: Reads `reference_lags_hours` (`[168, 336]`) from `models/best_seasonal_config.json` and averages prior demand at those lags (falling back to trailing 24h mean if missing).
  - `forecast_sarima()`: Loads `models/best_sarima_model.pkl` via `joblib` and invokes `get_forecast(steps=hours)` + `conf_int(alpha=0.05)`. If deserialization or runtime execution fails (e.g., Git LFS pointer not pulled or restricted Cython DLLs), returns `status = "unavailable:..."` so `app.py` falls back cleanly to `results/october_sarima_prediction_intervals.csv`.
- **Weather Scenario Overlay:**
  - `apply_weather_scenario_adjustment()` computes a separate `scenario_adjusted_cnt` column using a bounded multiplicative heuristic (`[0.40, 1.25]`) over `weather_sit`, normalized temperature, and normalized humidity. Base predictions are preserved untouched.
- **SQLite Operational Store (`data/planner.db`):**
  - `saved_forecasts(id, run_id, created_at, model_name, horizon_hours, timestamp, predicted_cnt, lower_95, upper_95)`
  - `actual_observations(timestamp PRIMARY KEY, actual_cnt, weather_sit, notes, updated_at)`
- **Live Explainability:**
  - `compute_live_shap_explanation()`: Uses `shap.TreeExplainer(model)` with a native LightGBM `model.predict(features_row, pred_contrib=True)` fallback.
  - `generate_plain_english_shap_summary()`: Converts baseline offset, top 2 positive contributors, and top 2 negative contributors into executive insight cards.

### 4. Visual Theme System ([`application/utils/ui_theme.py`](../application/utils/ui_theme.py))
- Defines `SAAS_PALETTE` and `CHART_COLORWAY` (Indigo `#2563EB`, Teal `#0D9488`, Emerald `#10B981`, Amber `#F59E0B`, Rose `#F43F5E`).
- Provides HTML-escaped custom components (`render_page_header`, `render_kpi_card`, `render_insight_card`) and unified Plotly layout formatting (`apply_saas_chart_style`).
- Mirrors Streamlit theme defaults in [`.streamlit/config.toml`](../.streamlit/config.toml) and [`application/.streamlit/config.toml`](../application/.streamlit/config.toml).

---

## Live Request & Data Flow

```mermaid
sequenceDiagram
    actor User
    participant UI as Streamlit UI (app.py)
    participant FC as forecasting.py
    participant PS as planner_services.py
    participant DB as SQLite (data/planner.db)

    User->>UI: Select model, horizon (24-168h), click Generate Forecast
    alt Best LightGBM (15-Feature)
        UI->>FC: forecast_next_hours(history, model, feature_cols, hours)
        FC-->>UI: predictions_df + forecast_features_df
        UI->>UI: Compute empirical 95% CI (±1.96 * val_RMSE)
    else Reduced LightGBM / Seasonal Average / SARIMA
        UI->>PS: forecast_reduced_lightgbm / forecast_seasonal_average / forecast_sarima
        PS-->>UI: predictions_df (or fallback from october_sarima_prediction_intervals.csv)
    end
    opt Weather Overlay Enabled
        UI->>PS: apply_weather_scenario_adjustment(predictions_df, weather, temp, hum)
        PS-->>UI: predictions_df + scenario_adjusted_cnt
    end
    UI->>PS: save_forecast_run(DB_PATH, model_name, horizon, predictions)
    PS->>DB: INSERT INTO saved_forecasts
    User->>UI: Switch to Explainable AI -> Live Forecast Hour
    UI->>PS: compute_live_shap_explanation(model, row_x)
    PS-->>UI: base_value + feature SHAP table
    UI->>PS: generate_plain_english_shap_summary(...)
    PS-->>UI: Natural-language driver cards
```

---

## Retrospective Development Milestones

Because the repository contains a single `initial commit` (`2026-12-08 19:30:23 +0100`) without prior commit history or original training scripts, an exact chronological commit timeline cannot be reconstructed. However, the existing repository artifacts reflect five clear engineering components:

1. **Dataset Preparation & Baseline Config:** UCI hourly dataset (`data/hour.csv`) and 2-week seasonal average specification (`models/best_seasonal_config.json`).
2. **Initial LightGBM & Hyperparameter Tuning (14F):** `models/lightgbm_model.pkl`, `results/hyperparameter_tuning.csv`, and `results/model_comparison.csv`.
3. **Refined 15F LightGBM, SARIMA & Holdout Evaluation:** `models/best_lightgbm_model.pkl`, `models/lightgbm_metadata.json`, `models/best_sarima_model.pkl`, `predictions/*.csv`, and `results/final_test_comparison.csv` + robustness diagnostics.
4. **SHAP Explainability Artifacts:** `explainability/*` (September validation SHAP) and `results/october_lightgbm_*` (October holdout SHAP).
5. **Streamlit Application & Operational Store:** `application/app.py`, `application/utils/*`, `.streamlit/config.toml`, and `requirements.txt`.
