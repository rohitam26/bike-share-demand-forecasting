"""Supporting analytics, multi-model inference, SQLite persistence, and XAI helpers."""

from collections import deque
from contextlib import closing
import json
import logging
from pathlib import Path
import sqlite3
from typing import Any, Sequence
import uuid

import joblib
import numpy as np
import pandas as pd

from application.utils.forecasting import (
    _safe_rolling_stats,
    forecast_next_hours,
    validate_forecast_hours,
    validate_history_dataframe,
)

logger = logging.getLogger(__name__)

# Out-of-sample September 2012 validation multi-step residual statistics (22 rolling 168h origins)
# for Best LightGBM (15F). Verified empirically on October 2012 holdout:
#   - Flat +-1.96*53.74 coverage: 82.8% (under-covers multi-step rollout)
#   - Horizon-day q95(|err|) empirical coverage: 95.6%
SEP_VALIDATION_HORIZON_Q95_ABS_ERR: dict[int, float] = {
    1: 222.80,
    2: 197.01,
    3: 204.92,
    4: 212.61,
    5: 203.08,
    6: 191.07,
    7: 183.90,
}
SEP_VALIDATION_HORIZON_RMSE: dict[int, float] = {
    1: 97.08,
    2: 88.35,
    3: 91.82,
    4: 93.08,
    5: 91.12,
    6: 91.54,
    7: 87.08,
}

SEASON_LABELS = {1: "Spring", 2: "Summer", 3: "Fall", 4: "Winter"}
WEATHER_LABELS = {
    1: "Clear / Partly Cloudy",
    2: "Mist / Cloudy",
    3: "Light Rain / Snow",
    4: "Heavy Rain / Storm",
}
WEEKDAY_LABELS = {
    0: "Sunday",
    1: "Monday",
    2: "Tuesday",
    3: "Wednesday",
    4: "Thursday",
    5: "Friday",
    6: "Saturday",
}
FEATURE_DESCRIPTIONS = {
    "lag_1": "Previous hour's bike demand (momentum from 1 hour ago)",
    "lag_24": "Demand at the same hour yesterday (24 hours ago)",
    "lag_48": "Demand at the same hour two days ago (48 hours ago)",
    "lag_168": "Demand at the exact same hour last week (7 days ago)",
    "lag_336": "Demand at the exact same hour two weeks ago (14 days ago)",
    "hour": "Hour of the day (commute vs. off-peak timing)",
    "hour_sin": "Cyclical time-of-day sine encoding",
    "hour_cos": "Cyclical time-of-day cosine encoding",
    "day_of_week": "Day of the week (weekday commute vs. weekend leisure)",
    "rolling_mean_6": "Average demand across the past 6 hours",
    "rolling_std_6": "Short-term demand volatility over the past 6 hours",
    "rolling_mean_24": "24-hour rolling average demand baseline",
    "rolling_std_24": "24-hour rolling demand variability",
    "rolling_mean_168": "Weekly rolling average demand level",
    "rolling_std_168": "Weekly demand variability",
}


def load_full_dataset(data_path: Path) -> pd.DataFrame:
    """Load the full hourly bike-share dataset with readable calendar and weather labels."""
    df = pd.read_csv(data_path)
    df["timestamp"] = pd.to_datetime(df["dteday"]) + pd.to_timedelta(df["hr"], unit="h")
    df = df.sort_values("timestamp").reset_index(drop=True)
    df["season_name"] = df["season"].map(SEASON_LABELS).fillna("Unknown")
    df["weather_name"] = df["weathersit"].map(WEATHER_LABELS).fillna("Other")
    df["weekday_name"] = df["weekday"].map(WEEKDAY_LABELS).fillna("Unknown")
    df["temp_c"] = (df["temp"] * 41.0).round(1)
    df["hum_pct"] = (df["hum"] * 100.0).round(0)
    df["wind_kmh"] = (df["windspeed"] * 67.0).round(1)
    return df


def load_json_safe(path: Path) -> dict:
    """Read a JSON configuration file safely, returning an empty dict if missing."""
    if not path.exists():
        return {}
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def load_csv_safe(path: Path) -> pd.DataFrame:
    """Read a CSV file safely, returning an empty DataFrame if missing."""
    if not path.exists():
        return pd.DataFrame()
    return pd.read_csv(path)


def validate_forecast_inputs(history: pd.DataFrame, hours: int) -> tuple[pd.DataFrame, int]:
    """Validate historical demand DataFrame and forecast horizon consistently across models."""
    return validate_history_dataframe(history), validate_forecast_hours(hours)


def forecast_reduced_lightgbm(
    history: pd.DataFrame,
    model_path: Path,
    hours: int = 24,
) -> pd.DataFrame:
    """Run recursive hourly forecast using the 14-feature LightGBM model artifact."""
    hist, horizon = validate_forecast_inputs(history, hours)
    model_file = Path(model_path)
    if not model_file.exists():
        raise FileNotFoundError(f"Reduced LightGBM model file not found: {model_file}")

    model = joblib.load(model_file)
    feature_cols = list(model.feature_name_)
    start_time = hist.index.max() + pd.Timedelta(hours=1)
    future_index = pd.date_range(start=start_time, periods=horizon, freq="h")

    cnt_by_ts: dict[pd.Timestamp, float] = {
        pd.Timestamp(ts): float(val) for ts, val in hist["cnt"].items()
    }
    recent_buffer: deque[float] = deque(
        (float(v) for v in hist["cnt"].tail(168).values),
        maxlen=168,
    )
    buffer_list = list(recent_buffer)
    booster = getattr(model, "booster_", None)

    preds: list[float] = []
    for ts in future_index:
        row = {
            "hour": ts.hour,
            "day_of_week": ts.day_of_week,
            "day_of_month": ts.day,
            "month": ts.month,
            "year": ts.year,
            "is_weekend": int(ts.day_of_week >= 5),
        }
        for lag in (1, 24, 48, 168):
            lag_ts = ts - pd.Timedelta(hours=lag)
            row[f"lag_{lag}"] = cnt_by_ts.get(lag_ts, np.nan)
        for window in (24, 168):
            mean_val, std_val = _safe_rolling_stats(buffer_list[-window:])
            row[f"rolling_mean_{window}"] = mean_val
            row[f"rolling_std_{window}"] = std_val

        x_df = pd.DataFrame([row], index=[ts])[feature_cols]
        raw_pred = (
            float(booster.predict(x_df.to_numpy(dtype=float))[0])
            if booster is not None
            else float(model.predict(x_df)[0])
        )
        pred = max(raw_pred, 0.0) if np.isfinite(raw_pred) else 0.0
        preds.append(pred)
        cnt_by_ts[ts] = pred
        recent_buffer.append(pred)
        buffer_list = list(recent_buffer)

    return pd.DataFrame({"predicted_cnt": preds}, index=future_index)


def forecast_seasonal_average(
    history: pd.DataFrame,
    config_path: Path,
    hours: int = 24,
) -> pd.DataFrame:
    """Forecast hourly demand using the two-week seasonal average configuration."""
    hist, horizon = validate_forecast_inputs(history, hours)
    cfg = load_json_safe(Path(config_path))
    lags = [int(lag) for lag in cfg.get("reference_lags_hours", [168, 336])]
    start_time = hist.index.max() + pd.Timedelta(hours=1)
    future_index = pd.date_range(start=start_time, periods=horizon, freq="h")

    cnt_by_ts: dict[pd.Timestamp, float] = {
        pd.Timestamp(ts): float(val) for ts, val in hist["cnt"].items()
    }
    trailing_mean = float(hist["cnt"].tail(24).mean())
    fallback_mean = trailing_mean if np.isfinite(trailing_mean) else 0.0

    preds: list[float] = []
    for ts in future_index:
        ref_vals = []
        for lag in lags:
            ref_ts = ts - pd.Timedelta(hours=lag)
            val = cnt_by_ts.get(ref_ts)
            if val is not None and np.isfinite(val):
                ref_vals.append(float(val))
        pred = max(float(np.mean(ref_vals)) if ref_vals else fallback_mean, 0.0)
        preds.append(pred)
        cnt_by_ts[ts] = pred

    return pd.DataFrame({"predicted_cnt": preds}, index=future_index)


def forecast_hybrid_ensemble(
    history: pd.DataFrame,
    model: Any,
    feature_cols: Sequence[str],
    seasonal_config_path: Path,
    hours: int = 24,
    lgbm_weight: float = 0.65,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Generate an experimental weighted blend of Best LightGBM (15F) and Seasonal Average."""
    if not (0.0 <= float(lgbm_weight) <= 1.0):
        raise ValueError(f"'lgbm_weight' must be between 0.0 and 1.0, got {lgbm_weight!r}.")
    lgb_preds, feats_df = forecast_next_hours(history, model, feature_cols, hours=hours)
    seas_preds = forecast_seasonal_average(history, Path(seasonal_config_path), hours=hours)
    w = float(lgbm_weight)
    blended = np.clip(w * lgb_preds["predicted_cnt"].values + (1.0 - w) * seas_preds["predicted_cnt"].values, 0.0, None)
    out = pd.DataFrame({"predicted_cnt": blended}, index=lgb_preds.index)
    return out, feats_df


def apply_prediction_intervals(
    predictions_df: pd.DataFrame,
    method: str = "calibrated_empirical",
    fixed_rmse: float = 53.74,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Attach lower_95/upper_95 bounds using calibrated horizon-day or fixed validation error."""
    if "predicted_cnt" not in predictions_df.columns:
        raise ValueError("'predictions_df' must contain a 'predicted_cnt' column.")

    df = predictions_df.copy()
    if method == "calibrated_empirical":
        max_calibrated_day = max(SEP_VALIDATION_HORIZON_Q95_ABS_ERR)
        half_widths = []
        for step in range(1, len(df) + 1):
            horizon_day = min((step - 1) // 24 + 1, max_calibrated_day)
            half_widths.append(SEP_VALIDATION_HORIZON_Q95_ABS_ERR[horizon_day])
        hw_arr = np.asarray(half_widths, dtype=float)
        df["lower_95"] = (df["predicted_cnt"].values - hw_arr).clip(min=0.0)
        df["upper_95"] = df["predicted_cnt"].values + hw_arr
        info = {
            "method": "calibrated_empirical",
            "label": "Calibrated Empirical Band (Sep Val q95 |error|)",
            "empirical_coverage_note": "95.6% measured on Oct 2012 rolling 168h holdout",
            "mean_half_width": float(hw_arr.mean()) if hw_arr.size else 0.0,
        }
    elif method == "fixed_validation":
        half_width = 1.96 * float(fixed_rmse)
        df["lower_95"] = (df["predicted_cnt"] - half_width).clip(lower=0.0)
        df["upper_95"] = df["predicted_cnt"] + half_width
        info = {
            "method": "fixed_validation",
            "label": f"Fixed 1-Step Val Band (±1.96 × {fixed_rmse:.2f})",
            "empirical_coverage_note": "~82.8% measured on Oct 2012 multi-step rollouts (under-covers)",
            "mean_half_width": float(half_width),
        }
    else:
        raise ValueError(f"Unknown prediction interval method: {method!r}.")

    return df, info


def forecast_sarima(
    history: pd.DataFrame,
    model_path: Path,
    hours: int = 24,
) -> tuple[pd.DataFrame, str]:
    """Forecast hourly demand with confidence intervals using the pretrained SARIMA model."""
    hist, horizon = validate_forecast_inputs(history, hours)
    start_time = hist.index.max() + pd.Timedelta(hours=1)
    future_index = pd.date_range(start=start_time, periods=horizon, freq="h")
    try:
        sarima_res = joblib.load(model_path)
        fc = sarima_res.get_forecast(steps=horizon)
        mean_pred = np.clip(np.asarray(fc.predicted_mean, dtype=float), 0.0, None)
        ci = np.asarray(fc.conf_int(alpha=0.05), dtype=float)
        lower_95 = np.clip(ci[:, 0], 0.0, None)
        upper_95 = np.clip(ci[:, 1], 0.0, None)
        df = pd.DataFrame(
            {"predicted_cnt": mean_pred, "lower_95": lower_95, "upper_95": upper_95},
            index=future_index,
        )
        return df, "live"
    except Exception as exc:
        logger.warning("Live SARIMA inference unavailable (%s); falling back to precomputed intervals.", exc)
        return pd.DataFrame(index=future_index), f"unavailable:{exc}"


def apply_weather_scenario_adjustment(
    predictions_df: pd.DataFrame,
    weather_sit: int,
    temp_norm: float,
    hum_norm: float,
) -> pd.DataFrame:
    """Compute an optional weather-adjusted scenario column without altering base model output."""
    if "predicted_cnt" not in predictions_df.columns:
        raise ValueError("'predictions_df' must contain a 'predicted_cnt' column.")
    df = predictions_df.copy()
    weather_factor = {1: 1.00, 2: 0.90, 3: 0.72, 4: 0.55}.get(int(weather_sit), 1.0)
    t_norm = float(np.clip(temp_norm, 0.0, 1.0))
    h_norm = float(np.clip(hum_norm, 0.0, 1.0))
    # Reference baseline from dataset mean temp (~0.50) and hum (~0.63)
    temp_adj = 1.0 + (t_norm - 0.50) * 0.28
    hum_adj = 1.0 - max(h_norm - 0.65, 0.0) * 0.25
    multiplier = float(np.clip(weather_factor * temp_adj * hum_adj, 0.40, 1.25))
    df["scenario_adjusted_cnt"] = (df["predicted_cnt"] * multiplier).clip(lower=0.0)
    return df


def _connect_sqlite(db_path: Path) -> sqlite3.Connection:
    """Open a SQLite connection configured with busy timeout and WAL concurrency safety."""
    conn = sqlite3.connect(db_path, timeout=10.0)
    conn.execute("PRAGMA busy_timeout=5000")
    conn.execute("PRAGMA journal_mode=WAL")
    return conn


def init_planner_db(db_path: Path) -> None:
    """Initialize SQLite tables and indexes for saved forecasts and user-entered actual demand."""
    db_path = Path(db_path)
    db_path.parent.mkdir(parents=True, exist_ok=True)
    with closing(_connect_sqlite(db_path)) as conn:
        with conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS saved_forecasts (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    run_id TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    model_name TEXT NOT NULL,
                    horizon_hours INTEGER NOT NULL,
                    timestamp TEXT NOT NULL,
                    predicted_cnt REAL NOT NULL,
                    lower_95 REAL,
                    upper_95 REAL
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS actual_observations (
                    timestamp TEXT PRIMARY KEY,
                    actual_cnt REAL NOT NULL,
                    weather_sit INTEGER,
                    notes TEXT,
                    updated_at TEXT NOT NULL
                )
                """
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_saved_forecasts_run_id ON saved_forecasts(run_id)"
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_saved_forecasts_created_at ON saved_forecasts(created_at DESC)"
            )


def save_forecast_run(
    db_path: Path,
    model_name: str,
    horizon_hours: int,
    predictions_df: pd.DataFrame,
) -> str:
    """Persist a generated forecast run to SQLite with a collision-safe run_id."""
    if predictions_df.empty:
        raise ValueError("Cannot save an empty forecast run to SQLite.")
    if "predicted_cnt" not in predictions_df.columns:
        raise ValueError("'predictions_df' must contain a 'predicted_cnt' column.")

    db_path = Path(db_path)
    init_planner_db(db_path)
    now_ts = pd.Timestamp.now()
    now_str = now_ts.strftime("%Y-%m-%d %H:%M:%S.%f")[:-3]
    run_id = f"{now_ts.strftime('%Y%m%d_%H%M%S_%f')[:-3]}_{uuid.uuid4().hex[:6]}"
    rows = []
    for ts, row in predictions_df.iterrows():
        rows.append(
            (
                run_id,
                now_str,
                str(model_name),
                int(horizon_hours),
                pd.Timestamp(ts).strftime("%Y-%m-%d %H:%M:%S"),
                float(row["predicted_cnt"]),
                float(row["lower_95"]) if "lower_95" in row and pd.notna(row["lower_95"]) else None,
                float(row["upper_95"]) if "upper_95" in row and pd.notna(row["upper_95"]) else None,
            )
        )
    with closing(_connect_sqlite(db_path)) as conn:
        with conn:
            conn.executemany(
                """
                INSERT INTO saved_forecasts
                (run_id, created_at, model_name, horizon_hours, timestamp, predicted_cnt, lower_95, upper_95)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                rows,
            )
    logger.info("Saved forecast run %s (%s, %d hours) to %s.", run_id, model_name, len(rows), db_path)
    return run_id


def save_actual_observation(
    db_path: Path,
    timestamp: pd.Timestamp,
    actual_cnt: float,
    weather_sit: int = 1,
    notes: str = "",
) -> None:
    """Insert or update an actual hourly bike demand observation in SQLite."""
    if float(actual_cnt) < 0:
        raise ValueError(f"Actual bike rentals cannot be negative, got {actual_cnt!r}.")
    db_path = Path(db_path)
    init_planner_db(db_path)
    ts_str = pd.Timestamp(timestamp).strftime("%Y-%m-%d %H:%M:%S")
    now_str = pd.Timestamp.now().strftime("%Y-%m-%d %H:%M:%S")
    with closing(_connect_sqlite(db_path)) as conn:
        with conn:
            conn.execute(
                """
                INSERT INTO actual_observations (timestamp, actual_cnt, weather_sit, notes, updated_at)
                VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(timestamp) DO UPDATE SET
                    actual_cnt=excluded.actual_cnt,
                    weather_sit=excluded.weather_sit,
                    notes=excluded.notes,
                    updated_at=excluded.updated_at
                """,
                (ts_str, float(actual_cnt), int(weather_sit), str(notes).strip(), now_str),
            )


def delete_actual_observation(db_path: Path, timestamp: pd.Timestamp | str) -> int:
    """Delete a logged actual observation by timestamp, returning deleted row count."""
    db_path = Path(db_path)
    init_planner_db(db_path)
    ts_str = pd.Timestamp(timestamp).strftime("%Y-%m-%d %H:%M:%S")
    with closing(_connect_sqlite(db_path)) as conn:
        with conn:
            cur = conn.execute("DELETE FROM actual_observations WHERE timestamp = ?", (ts_str,))
            return int(cur.rowcount)


def load_saved_forecasts(db_path: Path) -> pd.DataFrame:
    """Load saved forecast runs from SQLite ordered newest run first."""
    db_path = Path(db_path)
    init_planner_db(db_path)
    with closing(_connect_sqlite(db_path)) as conn:
        df = pd.read_sql_query(
            "SELECT run_id, created_at, model_name, horizon_hours, timestamp, predicted_cnt, lower_95, upper_95 "
            "FROM saved_forecasts ORDER BY created_at DESC, id DESC, timestamp ASC",
            conn,
        )
    if not df.empty:
        df["timestamp"] = pd.to_datetime(df["timestamp"])
    return df


def load_actual_observations(db_path: Path) -> pd.DataFrame:
    """Load user-logged actual demand observations from SQLite."""
    db_path = Path(db_path)
    init_planner_db(db_path)
    with closing(_connect_sqlite(db_path)) as conn:
        df = pd.read_sql_query(
            "SELECT timestamp, actual_cnt, weather_sit, notes, updated_at "
            "FROM actual_observations ORDER BY timestamp ASC",
            conn,
        )
    if not df.empty:
        df["timestamp"] = pd.to_datetime(df["timestamp"])
        df["weather_name"] = df["weather_sit"].map(WEATHER_LABELS).fillna("Clear / Partly Cloudy")
    return df


def merge_logged_actuals_into_history(history: pd.DataFrame, db_path: Path) -> tuple[pd.DataFrame, int]:
    """Merge operator-logged actuals from SQLite into live forecasting history (never for offline eval)."""
    base = validate_history_dataframe(history)
    actuals_df = load_actual_observations(Path(db_path))
    if actuals_df.empty:
        return base, 0

    logged = (
        actuals_df[["timestamp", "actual_cnt"]]
        .rename(columns={"actual_cnt": "cnt"})
        .set_index("timestamp")
    )
    combined = base.copy()
    combined.update(logged)
    new_rows = logged.loc[~logged.index.isin(combined.index)]
    if not new_rows.empty:
        combined = pd.concat([combined, new_rows]).sort_index()
    return validate_history_dataframe(combined), int(len(logged))


def reconstruct_october_holdout_features(
    history: pd.DataFrame,
    model: Any,
    feature_cols: Sequence[str],
    target_ts: pd.Timestamp | str,
) -> pd.Series:
    """Reconstruct exact 15-feature inputs for an October holdout hour using daily-origin rollout."""
    ts = pd.Timestamp(target_ts)
    day_origin = ts.normalize()
    pre_day = history.loc[history.index < day_origin]
    if pre_day.empty:
        return pd.Series(dtype=float)
    step_hours = int((ts - day_origin).total_seconds() // 3600) + 1
    _, feats_df = forecast_next_hours(pre_day, model, feature_cols, hours=step_hours)
    if ts in feats_df.index:
        return feats_df.loc[ts]
    return pd.Series(dtype=float)


def compute_live_shap_explanation(model, features_row: pd.DataFrame) -> tuple[float, pd.DataFrame]:
    """Compute live SHAP contributions for a single forecasted feature row."""
    if features_row.empty:
        raise ValueError("'features_row' cannot be empty.")
    try:
        import shap

        explainer = shap.TreeExplainer(model)
        shap_vals = explainer.shap_values(features_row)
        base_value = explainer.expected_value
        if isinstance(base_value, (list, np.ndarray)):
            base_value = float(np.asarray(base_value).ravel()[0])
        else:
            base_value = float(base_value)
        vals = np.asarray(shap_vals).ravel()
    except Exception as exc:
        logger.info("Falling back to native LightGBM pred_contrib TreeSHAP (%s).", exc)
        # Native LightGBM TreeSHAP fallback (last column is expected/base value)
        contrib = np.asarray(model.predict(features_row, pred_contrib=True)).ravel()
        vals = contrib[:-1]
        base_value = float(contrib[-1])

    rows = []
    for col, fval, sval in zip(features_row.columns, features_row.iloc[0].values, vals):
        rows.append(
            {
                "feature": col,
                "feature_value": float(fval) if pd.notna(fval) else np.nan,
                "shap_contribution": float(sval),
                "abs_shap": abs(float(sval)),
                "impact": "Increases demand" if sval >= 0 else "Decreases demand",
            }
        )
    df = pd.DataFrame(rows).sort_values("abs_shap", ascending=False).drop(columns=["abs_shap"])
    return base_value, df


def generate_plain_english_shap_summary(
    explanation_df: pd.DataFrame,
    predicted_value: float,
    base_value: float | None = None,
) -> list[dict]:
    """Translate top positive and negative SHAP drivers into plain-English insights."""
    insights = []
    if explanation_df.empty:
        return insights

    if base_value is not None:
        diff = predicted_value - base_value
        direction = "above" if diff >= 0 else "below"
        insights.append(
            {
                "tone": "indigo",
                "title": "Forecast Baseline Comparison",
                "body": (
                    f"The model starts from an average baseline of {base_value:,.0f} rentals/hour and "
                    f"adjusts to {predicted_value:,.0f} rentals/hour ({abs(diff):,.0f} {direction} baseline)."
                ),
            }
        )

    def _format_driver(row: pd.Series, verb: str) -> str:
        desc = FEATURE_DESCRIPTIONS.get(row["feature"], row["feature"]).lower()
        val_txt = f", value {row['feature_value']:,.1f}" if pd.notna(row["feature_value"]) else ""
        if verb == "adds":
            return f"{row['feature']} ({desc}{val_txt}) adds +{row['shap_contribution']:,.1f} rentals"
        return f"{row['feature']} ({desc}{val_txt}) lowers forecast by {abs(row['shap_contribution']):,.1f} rentals"

    pos = explanation_df[explanation_df["shap_contribution"] > 0].head(2)
    if not pos.empty:
        parts = [_format_driver(r, "adds") for _, r in pos.iterrows()]
        insights.append(
            {
                "tone": "emerald",
                "title": "Top Factors Increasing Demand",
                "body": " • ".join(parts).capitalize() + ".",
            }
        )

    neg = explanation_df[explanation_df["shap_contribution"] < 0].head(2)
    if not neg.empty:
        parts = [_format_driver(r, "lowers") for _, r in neg.iterrows()]
        insights.append(
            {
                "tone": "rose",
                "title": "Top Factors Decreasing Demand",
                "body": " • ".join(parts).capitalize() + ".",
            }
        )

    return insights


def round_numeric_columns(df: pd.DataFrame, decimals: int = 2) -> pd.DataFrame:
    """Round only numeric columns in a DataFrame, avoiding pandas datetime-round warnings."""
    if df.empty:
        return df.copy()
    out = df.copy()
    num_cols = out.select_dtypes(include=[np.number]).columns
    if len(num_cols) > 0:
        out[num_cols] = out[num_cols].round(decimals)
    return out
