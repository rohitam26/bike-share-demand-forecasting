# Explainable AI (SHAP) Implementation

## Overview

The **BikeShare Demand Planner** uses TreeSHAP (`shap.TreeExplainer`) to attribute every LightGBM forecast back to its 15 temporal, lag, and rolling-window inputs relative to the model's expected training baseline (`179.574788` rentals/hour).

Explainability operates in two modes:
1. **Precomputed Artifacts** (`explainability/` and `results/october_lightgbm_*.csv`) for fast dashboard exploration.
2. **Live Per-Hour Inference** (`compute_live_shap_explanation` + `generate_plain_english_shap_summary` in `application/utils/planner_services.py`) for newly generated forecasts.

---

## Global Feature Attribution (Validation Set: 672 Hours)

Computed in [`explainability/shap_values.npy`](../explainability/shap_values.npy) (`shape = (672, 15)`, `float64`) over `2012-09-03 00:00` – `2012-09-30 23:00` and summarized in [`explainability/shap_feature_importance.csv`](../explainability/shap_feature_importance.csv):

| Rank | Feature | Mean `|SHAP|` (Rentals/Hr) | Category | Behavioral Role |
|---:|---|---:|---|---|
| 1 | `lag_1` | 159.73 | Lag | Immediate prior-hour demand momentum |
| 2 | `lag_168` | 25.07 | Lag | Same hour 7 days earlier (weekly cycle) |
| 3 | `lag_336` | 19.72 | Lag | Same hour 14 days earlier (bi-weekly anchor) |
| 4 | `hour_cos` | 14.23 | Calendar | Cyclical night/day cosine phase |
| 5 | `hour` | 11.95 | Calendar | Discrete commute rush-hour splits (`08:00`, `17:00`) |
| 6 | `rolling_mean_6` | 7.10 | Rolling | Recent 6-hour demand level |
| 7 | `hour_sin` | 6.44 | Calendar | Cyclical morning/evening sine phase |
| 8 | `lag_24` | 5.94 | Lag | Same hour yesterday |
| 9 | `rolling_std_24` | 5.78 | Rolling | 24-hour demand amplitude/volatility |
| 10 | `day_of_week` | 5.21 | Calendar | Weekday vs. weekend regime |
| 11 | `rolling_mean_24` | 4.54 | Rolling | 24-hour baseline volume |
| 12 | `rolling_std_6` | 3.49 | Rolling | Short-term volatility |
| 13 | `rolling_std_168` | 3.34 | Rolling | Weekly spread |
| 14 | `rolling_mean_168` | 2.53 | Rolling | Weekly baseline volume |
| 15 | `lag_48` | 1.95 | Lag | Two-day prior hour |

### Key Global Insights
- **Autoregressive Dominance:** `lag_1` contributes over 6× more average absolute impact (`159.73`) than the second-ranked feature (`lag_168`, `25.07`). While this yields high short-term precision, it also explains why multi-day recursive forecasts amplify misses when unexpected weather hits.
- **Weekly Anchoring (`lag_168` + `lag_336`):** Combined weekly lags (`44.79` mean `|SHAP|`) preserve distinct weekday commute vs. weekend leisure curves even across multi-day horizons.

---

## Local Feature Attribution

### 1. Precomputed Validation Reference ([`explainability/individual_explanation.csv`](../explainability/individual_explanation.csv))
Matches row `0` of `explainability/shap_values.npy` (`2012-09-03 00:00:00`, `actual_cnt = 104`):
- `lag_1 = 123.0` -> `-38.78` SHAP
- `lag_168 = 32.0` -> `-24.27` SHAP
- `hour_cos = 1.0` -> `-16.68` SHAP
- `lag_336 = 26.0` -> `-16.05` SHAP
- Midnight timing and lower prior-week midnight volume pull the prediction well below the `179.57` training average.

### 2. Precomputed October Holdout Explanations (672 Hours)
- [`results/october_lightgbm_full_shap_values.csv`](../results/october_lightgbm_full_shap_values.csv): Per-hour SHAP matrix (`672 × 16` including `timestamp`).
- [`results/october_lightgbm_explanations.csv`](../results/october_lightgbm_explanations.csv): Structured metadata per holdout hour (`actual_cnt`, `predicted_cnt`, `error`, `shap_base_value = 179.574788`, plus top 3 positive and top 3 negative drivers).
- `reconstruct_october_holdout_features()` recovers the exact 15 input values for any selected October holdout hour from strictly pre-midnight history, and the **Explainable AI** page renders a cumulative SHAP waterfall (`Base Value -> Drivers -> Prediction`) plus a 672-hour `lag_1` SHAP dependence plot.

### 3. Live TreeSHAP & Plain-English Translation (`planner_services.py`)
When a user inspects a live forecast hour on the **Explainable AI** page:
1. `compute_live_shap_explanation(model, features_row)` attempts `shap.TreeExplainer(model).shap_values(features_row)`.
2. If the `shap` library fails in any constrained runtime, it falls back cleanly to LightGBM's built-in C++ TreeSHAP path: `model.predict(features_row, pred_contrib=True)` (where the final array element is `base_value`).
3. `generate_plain_english_shap_summary()` outputs three structured cards:
   - **Forecast Baseline Comparison:** Compares predicted rentals/hr against `base_value` (`~180` rentals/hr).
   - **Top Factors Increasing Demand:** Top 2 features with positive SHAP contribution.
   - **Top Factors Decreasing Demand:** Top 2 features with negative SHAP contribution.
