# Machine Learning Methodology

## Scope & Verification Note

Original model training, hyperparameter tuning, and offline evaluation scripts/notebooks are not included in this repository. Every specification below is verified directly from the serialized model bundles (`models/*.pkl`, `models/*.json`), benchmark outputs (`results/*.csv`), and live inference code (`application/utils/forecasting.py`, `application/utils/planner_services.py`).

---

## Problem Formulation

- **Task:** Univariate multi-step hourly demand regression predicting total hourly bike rentals (`cnt`).
- **Target Variable (`cnt`):** Sum of `casual` + `registered` rentals per hour (`min = 1`, `max = 977`, `mean = 189.46`, `std = 181.39` across 17,379 records).
- **Important Modeling Distinction:** Exogenous weather variables (`temp`, `atemp`, `hum`, `windspeed`, `weathersit`) and holiday flags are **not** inputs to the trained LightGBM, Seasonal Average, or SARIMA models. Weather is analyzed separately in October diagnostic outputs and exposed in the Streamlit UI only as an optional post-hoc multiplicative scenario overlay (`apply_weather_scenario_adjustment`).

---

## Models Implemented

### 1. Best LightGBM Regressor (15-Feature Primary Model)
Stored as a `joblib` dictionary `{"model": LGBMRegressor, "features": [...]}` in [`models/best_lightgbm_model.pkl`](../models/best_lightgbm_model.pkl) with summary metadata in [`models/lightgbm_metadata.json`](../models/lightgbm_metadata.json).

- **Verified Hyperparameters (inspected from serialized model):**
  - `boosting_type`: `"gbdt"`
  - `objective`: `"regression"` (`metric`: `"l2"`)
  - `n_estimators`: `700` (`500` -> `700` boosted trees verified)
  - `learning_rate`: `0.03`
  - `num_leaves`: `31`
  - `max_depth`: `6`
  - `min_child_samples`: `40`
  - `reg_alpha` (`lambda_l1`): `0.1`
  - `reg_lambda` (`lambda_l2`): `0.1`
  - `subsample`: `1.0`, `colsample_bytree`: `1.0`
  - `random_state`: `42`
- **Input Features (15):**
  - Calendar / Cyclical: `hour`, `day_of_week`, `hour_sin`, `hour_cos`
  - Exact Timestamp Lags: `lag_1`, `lag_24`, `lag_48`, `lag_168`, `lag_336`
  - Leakage-Safe Rolling Stats: `rolling_mean_6`, `rolling_std_6`, `rolling_mean_24`, `rolling_std_24`, `rolling_mean_168`, `rolling_std_168`

### 2. Reduced LightGBM Regressor (14-Feature Secondary Model)
Stored as a standalone `LGBMRegressor` object in [`models/lightgbm_model.pkl`](../models/lightgbm_model.pkl) and executed by `forecast_reduced_lightgbm()` in [`application/utils/planner_services.py`](../application/utils/planner_services.py).

- **Verified Hyperparameters (inspected from serialized model):**
  - `boosting_type`: `"gbdt"`, `objective`: `"regression"`
  - `n_estimators`: `500`
  - `learning_rate`: `0.05`
  - `num_leaves`: `31`
  - `max_depth`: `8`
  - `min_child_samples`: `20`
  - `reg_alpha`: `0.0`, `reg_lambda`: `0.0`
  - `random_state`: `42`
- **Input Features (14, from `model.feature_name_`):**
  - Calendar: `hour`, `day_of_week`, `day_of_month`, `month`, `year`, `is_weekend`
  - Lags: `lag_1`, `lag_24`, `lag_48`, `lag_168`
  - Rolling Stats: `rolling_mean_24`, `rolling_std_24`, `rolling_mean_168`, `rolling_std_168`
- **Link to Tuning Table:** The `(max_depth=8, num_leaves=31, n_estimators=500)` configuration matches the top-ranked row of [`results/hyperparameter_tuning.csv`](../results/hyperparameter_tuning.csv) (`MAE = 58.85`, `RMSE = 95.82`) and [`results/model_comparison.csv`](../results/model_comparison.csv).

### 3. Two-Week Seasonal Average Baseline
Configured in [`models/best_seasonal_config.json`](../models/best_seasonal_config.json) and executed by `forecast_seasonal_average()`:

$$\hat{y}_t = \frac{1}{2}\left(y_{t - 168} + y_{t - 336}\right)$$

- Averages actual (or previously forecasted, if horizon exceeds 7 days) demand at the exact same hour **1 week (168h)** and **2 weeks (336h)** earlier.
- Falls back to the trailing 24-hour mean if neither lag exists, and clips outputs at `>= 0`.

### 4. SARIMA `(1,0,1)×(2,0,1,24)`
Stored via Git LFS in `models/best_sarima_model.pkl` (~1.24 GB `statsmodels` SARIMAX results object) and executed by `forecast_sarima()`:

- Models non-seasonal ARMA`(1,0,1)` dynamics paired with 24-hour seasonal ARMA`(2,0,1,24)`.
- Produces point forecasts via `get_forecast(steps=hours)` and native 95% prediction intervals via `conf_int(alpha=0.05)`.
- When the LFS artifact is not downloaded locally or `statsmodels` Cython DLLs are unavailable, `app.py` falls back gracefully to precomputed interval patterns in [`results/october_sarima_prediction_intervals.csv`](../results/october_sarima_prediction_intervals.csv).

---

## Recursive Multi-Step Forecasting

In `forecast_next_hours` (`application/utils/forecasting.py`) and `forecast_reduced_lightgbm` (`application/utils/planner_services.py`), forecasts beyond $t+1$ are produced **autoregressively**:

1. Initialize `history` with observed `cnt` indexed by sorted hourly `timestamp`.
2. For each future timestamp $t \in [t_{\max}+1\text{h}, \dots, t_{\max}+H\text{h}]$:
   - Compute calendar features for $t$.
   - Look up `lag_k` via `history["cnt"].reindex([t - k hours])`.
   - Slice strictly past history (`history.index < t`) to compute `rolling_mean_w` and `rolling_std_w`.
   - Predict $\hat{y}_t = \max(\text{model.predict}(X_t), 0)$.
   - Write $\hat{y}_t$ into `history.loc[t, "cnt"]` so subsequent hours $t+1, t+2, \dots$ consume $\hat{y}_t$ inside `lag_1` and rolling windows.

Verified from `results/october_lightgbm_explanations.csv`: row 1 (`2012-10-01 01:00:00`) shows `lag_1 = 36.850145`, matching row 0's `predicted_cnt = 36.850145`, confirming that the 672-hour October holdout benchmark was evaluated using recursive inference.

---

## Hyperparameter Tuning Results (14-Feature LightGBM Grid)

From [`results/hyperparameter_tuning.csv`](../results/hyperparameter_tuning.csv):

| `max_depth` | `num_leaves` | `n_estimators` | MAE | RMSE | Train Time (s) | Forecast Time (s) |
|---:|---:|---:|---:|---:|---:|---:|
| 8 | 31 | 500 | **58.85** | **95.82** | 1.086 | 12.183 |
| 8 | 31 | 300 | 59.48 | 97.47 | 0.654 | 12.073 |
| 5 | 15 | 300 | 62.32 | 99.56 | 0.442 | 12.062 |
| 12 | 63 | 300 | 62.52 | 102.19 | 1.094 | 12.864 |
| 8 | 31 | 100 | 62.64 | 100.87 | 0.278 | 12.128 |
| 3 | 7 | 300 | 69.11 | 105.35 | 0.297 | 12.737 |

Increasing tree capacity beyond `max_depth=8, num_leaves=31` (`12/63`) degraded generalization (`RMSE 102.19`), while the final 15-feature model further refined regularization (`max_depth=6`, `min_child_samples=40`, `reg_alpha=0.1`, `reg_lambda=0.1`, `learning_rate=0.03`, `n_estimators=700`) and reduced October holdout RMSE to **89.54**.

---

## Post-Hoc Weather Scenario Overlay (UI Only)

`apply_weather_scenario_adjustment` in `application/utils/planner_services.py` offers operational what-if simulation without modifying model weights:

$$\text{multiplier} = \text{clip}\left(f_{\text{weather}} \cdot \left(1 + 0.28(\tilde{T} - 0.50)\right) \cdot \left(1 - 0.25\max(\tilde{H} - 0.65, 0)\right),\; 0.40,\; 1.25\right)$$

where $f_{\text{weather}} \in \{1: 1.00,\; 2: 0.90,\; 3: 0.72,\; 4: 0.55\}$, $\tilde{T} = T_{^\circ\text{C}} / 41.0$, and $\tilde{H} = H_{\%} / 100.0$. This produces a separate `scenario_adjusted_cnt` series alongside the unmodified model forecast.
