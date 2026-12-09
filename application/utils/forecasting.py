
"""Core data loading, temporal feature engineering, and recursive LightGBM forecasting."""

from collections import deque
import logging
from pathlib import Path
from typing import Any, Sequence

import joblib
import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

LAG_HOURS = (1, 24, 48, 168, 336)
ROLLING_WINDOWS = (6, 24, 168)


def validate_forecast_hours(hours: int) -> int:
    """Validate that the requested forecast horizon is a positive integer."""
    if isinstance(hours, bool) or not isinstance(hours, (int, np.integer)) or int(hours) <= 0:
        raise ValueError(f"Forecast horizon 'hours' must be a positive integer, got {hours!r}.")
    return int(hours)


def validate_history_dataframe(history: pd.DataFrame) -> pd.DataFrame:
    """Validate and normalize historical demand DataFrame indexed by sorted timestamps."""
    if not isinstance(history, pd.DataFrame):
        raise TypeError(f"Expected 'history' to be a pandas DataFrame, got {type(history).__name__}.")
    if history.empty:
        raise ValueError("Historical demand DataFrame 'history' cannot be empty.")
    if "cnt" not in history.columns:
        raise ValueError("Historical demand DataFrame 'history' must contain a 'cnt' column.")
    if not isinstance(history.index, pd.DatetimeIndex):
        raise ValueError("Historical demand DataFrame 'history' must use a DatetimeIndex.")

    cleaned = history[["cnt"]].copy()
    cleaned["cnt"] = pd.to_numeric(cleaned["cnt"], errors="coerce")
    cleaned = cleaned.dropna(subset=["cnt"])
    if cleaned.empty:
        raise ValueError("Historical demand DataFrame 'history' contains no valid numeric 'cnt' observations.")

    if not cleaned.index.is_unique:
        logger.warning("Duplicate timestamps detected in history; keeping the latest observation per timestamp.")
        cleaned = cleaned[~cleaned.index.duplicated(keep="last")]

    if not cleaned.index.is_monotonic_increasing:
        cleaned = cleaned.sort_index()

    return cleaned


def load_forecasting_engine(
    data_path: str | Path,
    model_path: str | Path,
) -> tuple[pd.DataFrame, Any, list[str]]:
    """Load historical demand and the saved LightGBM model bundle."""
    data_file = Path(data_path)
    model_file = Path(model_path)
    if not data_file.exists():
        raise FileNotFoundError(f"Dataset file not found: {data_file}")
    if not model_file.exists():
        raise FileNotFoundError(f"Model bundle file not found: {model_file}")

    df = pd.read_csv(data_file)
    required_cols = {"dteday", "hr", "cnt"}
    missing_cols = required_cols - set(df.columns)
    if missing_cols:
        raise ValueError(f"Dataset {data_file} is missing required columns: {sorted(missing_cols)}")

    df["timestamp"] = pd.to_datetime(df["dteday"]) + pd.to_timedelta(df["hr"], unit="h")
    history = validate_history_dataframe(df[["timestamp", "cnt"]].set_index("timestamp"))

    bundle = joblib.load(model_file)
    if not isinstance(bundle, dict) or "model" not in bundle or "features" not in bundle:
        raise ValueError(f"Model bundle {model_file} must be a dict containing 'model' and 'features'.")

    model = bundle["model"]
    feature_cols = list(bundle["features"])
    if not feature_cols:
        raise ValueError(f"Model bundle {model_file} contains an empty 'features' list.")

    logger.info("Loaded forecasting engine with %d observations and %d features.", len(history), len(feature_cols))
    return history, model, feature_cols


def add_calendar_features(timestamp: pd.Timestamp | str) -> pd.DataFrame:
    """Generate the original calendar features."""
    ts = pd.Timestamp(timestamp)
    return pd.DataFrame(
        {
            "hour": [ts.hour],
            "day_of_week": [ts.day_of_week],
            "hour_sin": [np.sin(2 * np.pi * ts.hour / 24)],
            "hour_cos": [np.cos(2 * np.pi * ts.hour / 24)],
        },
        index=[ts],
    )


def _safe_rolling_stats(values: Sequence[float] | pd.Series) -> tuple[float, float]:
    """Compute sample mean and std (ddof=1) with safe fallbacks for short windows."""
    arr = np.asarray(values, dtype=float)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return 0.0, 0.0
    mean_val = float(arr.mean())
    std_val = float(arr.std(ddof=1)) if arr.size >= 2 else 0.0
    return mean_val, std_val


def generate_historical_features(
    timestamp: pd.Timestamp | str,
    history: pd.DataFrame,
) -> pd.DataFrame:
    """Generate lag and rolling features using strictly prior observations."""
    ts = pd.Timestamp(timestamp)
    hist = validate_history_dataframe(history)
    result = add_calendar_features(ts)

    # Exact timestamp-based lag features
    for lag in LAG_HOURS:
        lag_timestamp = ts - pd.Timedelta(hours=lag)
        result[f"lag_{lag}"] = hist["cnt"].reindex([lag_timestamp]).values

    # Rolling features from strictly previous observations only
    previous = hist.loc[hist.index < ts, "cnt"]
    for window in ROLLING_WINDOWS:
        mean_val, std_val = _safe_rolling_stats(previous.tail(window).values)
        result[f"rolling_mean_{window}"] = mean_val
        result[f"rolling_std_{window}"] = std_val

    return result


def _predict_single_row(model: Any, x_df: pd.DataFrame) -> float:
    """Predict a single non-negative finite demand value using booster fast-path when available."""
    booster = getattr(model, "booster_", None)
    if booster is not None:
        raw_pred = float(booster.predict(x_df.to_numpy(dtype=float))[0])
    else:
        raw_pred = float(model.predict(x_df)[0])

    if not np.isfinite(raw_pred):
        raise ValueError(f"Model produced non-finite prediction: {raw_pred!r}")
    return max(raw_pred, 0.0)


def forecast_next_hours(
    history: pd.DataFrame,
    model: Any,
    feature_cols: Sequence[str],
    hours: int = 24,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Generate recursive hourly demand predictions without data leakage."""
    horizon = validate_forecast_hours(hours)
    hist = validate_history_dataframe(history)
    cols = list(feature_cols)
    if not cols:
        raise ValueError("'feature_cols' must contain at least one feature name.")
    if not hasattr(model, "predict"):
        raise TypeError("Model object must implement a '.predict()' method.")

    start_time = hist.index.max() + pd.Timedelta(hours=1)
    future_index = pd.date_range(start=start_time, periods=horizon, freq="h")

    # Fast O(1) lookup structures preserving exact parity with generate_historical_features
    cnt_by_ts: dict[pd.Timestamp, float] = {
        pd.Timestamp(ts): float(val) for ts, val in hist["cnt"].items()
    }
    max_window = max(ROLLING_WINDOWS)
    recent_buffer: deque[float] = deque(
        (float(v) for v in hist["cnt"].tail(max_window).values),
        maxlen=max_window,
    )
    buffer_list = list(recent_buffer)

    predictions: list[float] = []
    generated_features: list[dict[str, float]] = []

    for ts in future_index:
        row: dict[str, float] = {
            "hour": ts.hour,
            "day_of_week": ts.day_of_week,
            "hour_sin": float(np.sin(2 * np.pi * ts.hour / 24)),
            "hour_cos": float(np.cos(2 * np.pi * ts.hour / 24)),
        }
        for lag in LAG_HOURS:
            lag_ts = ts - pd.Timedelta(hours=lag)
            row[f"lag_{lag}"] = cnt_by_ts.get(lag_ts, np.nan)

        for window in ROLLING_WINDOWS:
            mean_val, std_val = _safe_rolling_stats(buffer_list[-window:])
            row[f"rolling_mean_{window}"] = mean_val
            row[f"rolling_std_{window}"] = std_val

        x_df = pd.DataFrame([row], index=[ts])[cols]
        prediction = _predict_single_row(model, x_df)

        predictions.append(prediction)
        generated_features.append({c: float(x_df.iloc[0][c]) if pd.notna(x_df.iloc[0][c]) else np.nan for c in cols})

        # Feed prediction forward for autoregressive subsequent hours
        cnt_by_ts[ts] = prediction
        recent_buffer.append(prediction)
        buffer_list = list(recent_buffer)

    predictions_df = pd.DataFrame({"predicted_cnt": predictions}, index=future_index)
    features_df = pd.DataFrame(generated_features, index=future_index)
    logger.info("Generated %d-hour recursive forecast starting %s.", horizon, start_time)
    return predictions_df, features_df

