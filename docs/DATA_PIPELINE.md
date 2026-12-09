# Data Pipeline & Feature Engineering

## Source Dataset

- **File:** [`data/hour.csv`](../data/hour.csv)
- **Origin:** UCI Machine Learning Repository — Bike Sharing Dataset (Capital Bikeshare system, Washington, D.C., 2011–2012).
- **Dimensions:** `17,379` rows × `17` columns, `0` missing (`NaN`) cell values.
- **Time Span:** `2011-01-01 00:00:00` through `2012-12-31 23:00:00`.

### Dataset Schema

| Column | Type | Description |
|---|---|---|
| `instant` | int | Record index (`1` to `17,379`) |
| `dteday` | string | Calendar date (`YYYY-MM-DD`) |
| `season` | int | `1`: Spring, `2`: Summer, `3`: Fall, `4`: Winter |
| `yr` | int | `0`: 2011, `1`: 2012 |
| `mnth` | int | Month (`1`–`12`) |
| `hr` | int | Hour of day (`0`–`23`) |
| `holiday` | int | Holiday indicator (`0` or `1`) |
| `weekday` | int | Day of week (`0`: Sunday through `6`: Saturday) |
| `workingday` | int | `1` if neither weekend nor holiday, else `0` |
| `weathersit` | int | `1`: Clear/Partly Cloudy, `2`: Mist/Cloudy, `3`: Light Rain/Snow, `4`: Heavy Rain/Storm |
| `temp` | float | Normalized temperature in Celsius (`temp × 41.0` °C) |
| `atemp` | float | Normalized feeling temperature (`atemp × 50.0` °C) |
| `hum` | float | Normalized humidity (`hum × 100.0` %) |
| `windspeed` | float | Normalized wind speed (`windspeed × 67.0` km/h) |
| `casual` | int | Non-registered user rentals |
| `registered` | int | Registered member rentals |
| `cnt` | int | **Target variable:** Total hourly rentals (`casual + registered`) |

---

## Temporal Continuity & Calendar Gaps

A full contiguous hourly calendar from `2011-01-01 00:00` to `2012-12-31 23:00` contains `17,544` hours, whereas `data/hour.csv` contains `17,379` rows—leaving **165 missing hourly timestamps** (e.g., nighttime low-activity gaps or service outages). Most notably:

- **Hurricane Sandy Outage:** A 36-hour gap occurs between `2012-10-29 00:00` and `2012-10-30 13:00`.
- **Impact on Evaluation Split:** The October holdout benchmark covers `2012-10-01 00:00` through `2012-10-28 23:00` (`672` contiguous hours = 4 complete weeks) immediately preceding this outage.
- **Impact on Lag Generation:** Because `generate_historical_features()` uses `history["cnt"].reindex([timestamp - Timedelta(hours=lag)])`, missing timestamps yield `NaN` rather than silently shifting to an earlier hour. `LightGBM` handles `NaN` split routing natively, while `forecast_seasonal_average()` skips missing lags and falls back to the trailing 24-hour mean if all reference lags are absent.

---

## Chronological Data Partitions

Verified by cross-checking `data/hour.csv`, `models/lightgbm_metadata.json`, `models/best_seasonal_config.json`, `explainability/shap_values.npy`, `explainability/individual_explanation.csv`, and `predictions/*.csv`:

| Partition | Date Range | Row Count | Purpose | Verification Evidence |
|---|---|---:|---|---|
| **Training** | `2011-01-01 00:00` – `2012-09-02 23:00` | 14,539 | Model fitting | Mean `cnt` = `179.5748`, matching `shap_base_value = 179.574788` |
| **Validation** | `2012-09-03 00:00` – `2012-09-30 23:00` | 672 | Validation & global SHAP | `lightgbm_metadata.json` (`672` obs), `best_seasonal_config.json` (`MAE 53.14`), `shap_values.npy` row `0` = `2012-09-03 00:00` |
| **Holdout Test** | `2012-10-01 00:00` – `2012-10-28 23:00` | 672 | Final benchmark | `predictions/*.csv`, `final_test_comparison.csv`, `october_*.csv` |
| **Post-Holdout Tail** | `2012-10-29 00:00` – `2012-12-31 23:00` | 1,496 | Live demo context | Loaded into `history` for forecasts starting `2013-01-01 00:00` |

---

## Preprocessing & Feature Generation

### 1. Forecasting Pipeline (`application/utils/forecasting.py`)

```python
df["timestamp"] = pd.to_datetime(df["dteday"]) + pd.to_timedelta(df["hr"], unit="h")
history = df[["timestamp", "cnt"]].set_index("timestamp").sort_index()
```

For any target `timestamp`, `generate_historical_features(timestamp, history)` constructs **15 features**:

| Feature | Group | Formula / Source | Purpose |
|---|---|---|---|
| `hour` | Calendar | `timestamp.hour` (`0`–`23`) | Discrete hour identity for tree splits |
| `day_of_week` | Calendar | `timestamp.dayofweek` (`0`=Mon .. `6`=Sun) | Distinguishes commuter weekdays from weekends |
| `hour_sin` | Cyclical | $\sin(2\pi \cdot \text{hour} / 24)$ | Smooth midnight wrap-around (23:00 -> 00:00) |
| `hour_cos` | Cyclical | $\cos(2\pi \cdot \text{hour} / 24)$ | Orthogonal 24-hour phase coordinate |
| `lag_1` | Lag | `cnt` at `t - 1h` | Immediate demand momentum |
| `lag_24` | Lag | `cnt` at `t - 24h` | Same hour on previous day |
| `lag_48` | Lag | `cnt` at `t - 48h` | Same hour two days prior |
| `lag_168` | Lag | `cnt` at `t - 168h` | Same hour one week prior (weekly seasonality) |
| `lag_336` | Lag | `cnt` at `t - 336h` | Same hour two weeks prior |
| `rolling_mean_6` | Rolling | Mean of last 6 observations `< t` | Short-term demand level |
| `rolling_std_6` | Rolling | Std dev of last 6 observations `< t` | Short-term demand volatility |
| `rolling_mean_24` | Rolling | Mean of last 24 observations `< t` | Daily demand baseline |
| `rolling_std_24` | Rolling | Std dev of last 24 observations `< t` | Daily demand amplitude |
| `rolling_mean_168` | Rolling | Mean of last 168 observations `< t` | Weekly trend level |
| `rolling_std_168` | Rolling | Std dev of last 168 observations `< t` | Weekly volatility |

### 2. Leakage-Safety Guarantees
- Rolling statistics explicitly filter `previous = history.loc[history.index < timestamp, "cnt"]` before taking `.tail(window)`. No contemporaneous or future observations can leak into `rolling_mean_*` or `rolling_std_*`.
- Lag features explicitly query `timestamp - pd.Timedelta(hours=lag)` by timestamp rather than positional `.shift(lag)`, preventing off-by-one errors across missing calendar hours.
- Note on `dayofweek` vs. `weekday`: In `data/hour.csv`, `weekday` encodes `0=Sunday .. 6=Saturday`, whereas `pandas.Timestamp.dayofweek` used in `forecasting.py` and `planner_services.py` encodes `0=Monday .. 6=Sunday`. Both models were trained and served consistently with `timestamp.dayofweek`.

### 3. UI Enrichment Pipeline (`load_full_dataset` in `planner_services.py`)
Used exclusively for historical exploration and filtering on the **Overview** and **Historical Data & Actuals** pages:
- Maps `season` -> `season_name`, `weathersit` -> `weather_name`, `weekday` -> `weekday_name`.
- Denormalizes `temp_c = (temp * 41.0).round(1)`, `hum_pct = (hum * 100.0).round(0)`, `wind_kmh = (windspeed * 67.0).round(1)`.

### 4. Operational SQLite Store (`data/planner.db`)
Auto-created via `init_planner_db()` (gitignored via `.gitignore`):
- `saved_forecasts`: Stores each forecast generation run (`run_id`, `created_at`, `model_name`, `horizon_hours`, `timestamp`, `predicted_cnt`, `lower_95`, `upper_95`).
- `actual_observations`: Stores operator-entered actual rentals (`timestamp` primary key, `actual_cnt`, `weather_sit`, `notes`, `updated_at`) for live reconciliation against forecasts.
