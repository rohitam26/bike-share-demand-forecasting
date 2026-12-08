"""Supporting analytics, multi-model inference, SQLite persistence, and XAI helpers."""

from contextlib import closing
import json
import sqlite3
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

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


def forecast_reduced_lightgbm(
    history: pd.DataFrame,
    model_path: Path,
    hours: int = 24,
) -> pd.DataFrame:
    """Run recursive hourly forecast using the 14-feature LightGBM model artifact."""
    model = joblib.load(model_path)
    feature_cols = list(model.feature_name_)
    hist = history[["cnt"]].copy().sort_index()
    start_time = hist.index.max() + pd.Timedelta(hours=1)
    future_index = pd.date_range(start=start_time, periods=hours, freq="h")

    preds = []
    for ts in future_index:
        previous = hist.loc[hist.index < ts, "cnt"]
        row = {
            "hour": ts.hour,
            "day_of_week": ts.dayofweek,
            "day_of_month": ts.day,
            "month": ts.month,
            "year": ts.year,
            "is_weekend": int(ts.dayofweek >= 5),
        }
        for lag in (1, 24, 48, 168):
            lag_ts = ts - pd.Timedelta(hours=lag)
            row[f"lag_{lag}"] = hist["cnt"].reindex([lag_ts]).values[0]
        for window in (24, 168):
            recent = previous.tail(window)
            row[f"rolling_mean_{window}"] = recent.mean()
            row[f"rolling_std_{window}"] = recent.std()

        x_df = pd.DataFrame([row], index=[ts])[feature_cols]
        pred = max(float(model.predict(x_df)[0]), 0.0)
        preds.append(pred)
        hist.loc[ts, "cnt"] = pred

    return pd.DataFrame({"predicted_cnt": preds}, index=future_index)


def forecast_seasonal_average(
    history: pd.DataFrame,
    config_path: Path,
    hours: int = 24,
) -> pd.DataFrame:
    """Forecast hourly demand using the two-week seasonal average configuration."""
    cfg = load_json_safe(config_path)
    lags = cfg.get("reference_lags_hours", [168, 336])
    hist = history[["cnt"]].copy().sort_index()
    start_time = hist.index.max() + pd.Timedelta(hours=1)
    future_index = pd.date_range(start=start_time, periods=hours, freq="h")

    preds = []
    for ts in future_index:
        ref_vals = []
        for lag in lags:
            ref_ts = ts - pd.Timedelta(hours=lag)
            val = hist["cnt"].reindex([ref_ts]).values[0]
            if pd.notna(val):
                ref_vals.append(float(val))
        pred = max(float(np.mean(ref_vals)) if ref_vals else float(hist["cnt"].tail(24).mean()), 0.0)
        preds.append(pred)
        hist.loc[ts, "cnt"] = pred

    return pd.DataFrame({"predicted_cnt": preds}, index=future_index)


def forecast_sarima(
    history: pd.DataFrame,
    model_path: Path,
    hours: int = 24,
) -> tuple[pd.DataFrame, str]:
    """Forecast hourly demand with confidence intervals using the pretrained SARIMA model."""
    start_time = history.index.max() + pd.Timedelta(hours=1)
    future_index = pd.date_range(start=start_time, periods=hours, freq="h")
    try:
        sarima_res = joblib.load(model_path)
        fc = sarima_res.get_forecast(steps=hours)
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
        # Fallback if statsmodels Cython DLLs are blocked by host policy
        return pd.DataFrame(index=future_index), f"unavailable:{exc}"


def apply_weather_scenario_adjustment(
    predictions_df: pd.DataFrame,
    weather_sit: int,
    temp_norm: float,
    hum_norm: float,
) -> pd.DataFrame:
    """Compute an optional weather-adjusted scenario column without altering base model output."""
    df = predictions_df.copy()
    weather_factor = {1: 1.00, 2: 0.90, 3: 0.72, 4: 0.55}.get(weather_sit, 1.0)
    # Reference baseline from dataset mean temp (~0.50) and hum (~0.63)
    temp_adj = 1.0 + (temp_norm - 0.50) * 0.28
    hum_adj = 1.0 - max(hum_norm - 0.65, 0.0) * 0.25
    multiplier = float(np.clip(weather_factor * temp_adj * hum_adj, 0.40, 1.25))
    df["scenario_adjusted_cnt"] = (df["predicted_cnt"] * multiplier).clip(lower=0.0)
    return df


def init_planner_db(db_path: Path) -> None:
    """Initialize SQLite tables for saved forecasts and user-entered actual demand."""
    db_path.parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(db_path)) as conn:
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


def save_forecast_run(
    db_path: Path,
    model_name: str,
    horizon_hours: int,
    predictions_df: pd.DataFrame,
) -> str:
    """Persist a generated forecast run to SQLite."""
    init_planner_db(db_path)
    now_str = pd.Timestamp.now().strftime("%Y-%m-%d %H:%M:%S")
    run_id = pd.Timestamp.now().strftime("%Y%m%d_%H%M%S")
    rows = []
    for ts, row in predictions_df.iterrows():
        rows.append(
            (
                run_id,
                now_str,
                model_name,
                int(horizon_hours),
                pd.Timestamp(ts).strftime("%Y-%m-%d %H:%M:%S"),
                float(row["predicted_cnt"]),
                float(row["lower_95"]) if "lower_95" in row and pd.notna(row["lower_95"]) else None,
                float(row["upper_95"]) if "upper_95" in row and pd.notna(row["upper_95"]) else None,
            )
        )
    with closing(sqlite3.connect(db_path)) as conn:
        with conn:
            conn.executemany(
                """
                INSERT INTO saved_forecasts
                (run_id, created_at, model_name, horizon_hours, timestamp, predicted_cnt, lower_95, upper_95)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                rows,
            )
    return run_id


def save_actual_observation(
    db_path: Path,
    timestamp: pd.Timestamp,
    actual_cnt: float,
    weather_sit: int = 1,
    notes: str = "",
) -> None:
    """Insert or update an actual hourly bike demand observation in SQLite."""
    init_planner_db(db_path)
    ts_str = pd.Timestamp(timestamp).strftime("%Y-%m-%d %H:%M:%S")
    now_str = pd.Timestamp.now().strftime("%Y-%m-%d %H:%M:%S")
    with closing(sqlite3.connect(db_path)) as conn:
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
                (ts_str, float(actual_cnt), int(weather_sit), notes.strip(), now_str),
            )


def load_saved_forecasts(db_path: Path) -> pd.DataFrame:
    """Load saved forecast runs from SQLite."""
    init_planner_db(db_path)
    with closing(sqlite3.connect(db_path)) as conn:
        df = pd.read_sql_query(
            "SELECT run_id, created_at, model_name, horizon_hours, timestamp, predicted_cnt, lower_95, upper_95 "
            "FROM saved_forecasts ORDER BY created_at DESC, timestamp ASC",
            conn,
        )
    if not df.empty:
        df["timestamp"] = pd.to_datetime(df["timestamp"])
    return df


def load_actual_observations(db_path: Path) -> pd.DataFrame:
    """Load user-logged actual demand observations from SQLite."""
    init_planner_db(db_path)
    with closing(sqlite3.connect(db_path)) as conn:
        df = pd.read_sql_query(
            "SELECT timestamp, actual_cnt, weather_sit, notes, updated_at "
            "FROM actual_observations ORDER BY timestamp ASC",
            conn,
        )
    if not df.empty:
        df["timestamp"] = pd.to_datetime(df["timestamp"])
        df["weather_name"] = df["weather_sit"].map(WEATHER_LABELS).fillna("Clear / Partly Cloudy")
    return df


def compute_live_shap_explanation(model, features_row: pd.DataFrame) -> tuple[float, pd.DataFrame]:
    """Compute live SHAP contributions for a single forecasted feature row."""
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
    except Exception:
        # Native LightGBM TreeSHAP fallback (last column is expected/base value)
        contrib = np.asarray(model.predict(features_row, pred_contrib=True)).ravel()
        vals = contrib[:-1]
        base_value = float(contrib[-1])

    rows = []
    for col, fval, sval in zip(features_row.columns, features_row.iloc[0].values, vals):
        rows.append(
            {
                "feature": col,
                "feature_value": float(fval),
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

    pos = explanation_df[explanation_df["shap_contribution"] > 0].head(2)
    if not pos.empty:
        parts = []
        for _, r in pos.iterrows():
            desc = FEATURE_DESCRIPTIONS.get(r["feature"], r["feature"])
            parts.append(
                f"{r['feature']} ({desc.lower()}, value {r['feature_value']:,.1f}) adds +{r['shap_contribution']:,.1f} rentals"
            )
        insights.append(
            {
                "tone": "emerald",
                "title": "Top Factors Increasing Demand",
                "body": " • ".join(parts).capitalize() + ".",
            }
        )

    neg = explanation_df[explanation_df["shap_contribution"] < 0].head(2)
    if not neg.empty:
        parts = []
        for _, r in neg.iterrows():
            desc = FEATURE_DESCRIPTIONS.get(r["feature"], r["feature"])
            parts.append(
                f"{r['feature']} ({desc.lower()}, value {r['feature_value']:,.1f}) lowers forecast by {abs(r['shap_contribution']):,.1f} rentals"
            )
        insights.append(
            {
                "tone": "rose",
                "title": "Top Factors Decreasing Demand",
                "body": " • ".join(parts).capitalize() + ".",
            }
        )

    return insights
