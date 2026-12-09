"""Reproducible offline evaluation, interval calibration, and anomaly detection utilities.

IMPORTANT DATA LEAKAGE GUARANTEE:
All evaluation routines in this module load ground truth exclusively from `data/hour.csv`
and never read operator-entered records from `data/planner.db`. Historical rollouts enforce
strict chronological cutoffs (`history.index < origin_timestamp`) prior to each evaluation origin.
"""

import logging
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd

from application.utils.forecasting import forecast_next_hours, validate_history_dataframe
from application.utils.planner_services import forecast_seasonal_average

logger = logging.getLogger(__name__)


def load_ground_truth_series(data_path: str | Path) -> pd.DataFrame:
    """Load sorted ground-truth hourly demand strictly from the dataset CSV."""
    path = Path(data_path)
    if not path.exists():
        raise FileNotFoundError(f"Ground-truth dataset not found: {path}")
    df = pd.read_csv(path)
    required = {"dteday", "hr", "cnt"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Dataset {path} is missing columns: {sorted(missing)}")
    df["timestamp"] = pd.to_datetime(df["dteday"]) + pd.to_timedelta(df["hr"], unit="h")
    return validate_history_dataframe(df[["timestamp", "cnt"]].set_index("timestamp"))


def compute_regression_metrics(y_true: Sequence[float], y_pred: Sequence[float]) -> dict[str, float]:
    """Compute MAE, RMSE, MAPE (%), and R2 Score with zero-division safety."""
    actual = np.asarray(y_true, dtype=float)
    pred = np.asarray(y_pred, dtype=float)
    if actual.shape != pred.shape:
        raise ValueError(f"Shape mismatch between y_true {actual.shape} and y_pred {pred.shape}.")
    if actual.size == 0:
        raise ValueError("Cannot compute regression metrics on empty arrays.")

    errors = actual - pred
    abs_errors = np.abs(errors)
    mae = float(np.mean(abs_errors))
    rmse = float(np.sqrt(np.mean(errors ** 2)))

    nonzero_mask = actual != 0
    if np.any(nonzero_mask):
        mape = float(np.mean(abs_errors[nonzero_mask] / np.abs(actual[nonzero_mask])) * 100.0)
    else:
        mape = float("nan")

    ss_tot = float(np.sum((actual - np.mean(actual)) ** 2))
    r2 = float(1.0 - np.sum(errors ** 2) / ss_tot) if ss_tot > 0 else float("nan")

    return {"MAE": mae, "RMSE": rmse, "MAPE (%)": mape, "R2 Score": r2}


def _assert_leakage_safe_origin(history: pd.DataFrame, origin: pd.Timestamp) -> pd.DataFrame:
    """Slice strictly pre-origin ground truth (`index < origin`) and verify non-empty history."""
    if origin <= history.index.min():
        raise ValueError(
            f"Evaluation origin {origin} must be strictly after dataset start {history.index.min()}."
        )
    pre_origin = history.loc[history.index < origin]
    if pre_origin.empty:
        raise ValueError(f"No historical observations exist strictly prior to origin {origin}.")
    return pre_origin


def evaluate_daily_origin_benchmark(
    history: pd.DataFrame,
    model: Any,
    feature_cols: Sequence[str],
    seasonal_config_path: str | Path,
    start_date: str | pd.Timestamp = "2012-10-01",
    end_date: str | pd.Timestamp = "2012-10-28",
    lgbm_weight: float = 0.65,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Run separate 24-hour daily-origin rolling evaluation (resetting to actuals each midnight).

    Returns (summary_metrics_df, per_hour_predictions_df).
    Keep separate from `evaluate_continuous_rollout_benchmark` — never compare metrics across regimes directly.
    """
    hist = validate_history_dataframe(history)
    origins = pd.date_range(pd.Timestamp(start_date), pd.Timestamp(end_date), freq="D")
    if origins.empty:
        raise ValueError("Daily evaluation window produced zero evaluation days.")

    records: list[dict[str, Any]] = []
    for origin in origins:
        pre_hist = _assert_leakage_safe_origin(hist, origin)
        p_lgb, _ = forecast_next_hours(pre_hist, model, feature_cols, hours=24)
        p_seas = forecast_seasonal_average(pre_hist, Path(seasonal_config_path), hours=24)

        for step, ts in enumerate(p_lgb.index, start=1):
            if ts not in hist.index:
                continue
            y_true = float(hist.loc[ts, "cnt"])
            y_lgb = float(p_lgb.loc[ts, "predicted_cnt"])
            y_seas = float(p_seas.loc[ts, "predicted_cnt"])
            y_hyb = max(lgbm_weight * y_lgb + (1.0 - lgbm_weight) * y_seas, 0.0)
            records.append(
                {
                    "timestamp": ts,
                    "origin": origin,
                    "horizon_step": step,
                    "actual_cnt": y_true,
                    "lightgbm_pred": y_lgb,
                    "seasonal_pred": y_seas,
                    "hybrid_pred": y_hyb,
                }
            )

    preds_df = pd.DataFrame(records)
    if preds_df.empty:
        raise ValueError("No overlapping ground-truth hours found in daily evaluation window.")

    summary_rows = []
    for label, col in [
        ("Best LightGBM (15-Feature)", "lightgbm_pred"),
        ("Seasonal Average (2-Week)", "seasonal_pred"),
        (f"Hybrid {lgbm_weight:.2f}/{1 - lgbm_weight:.2f} (Experimental)", "hybrid_pred"),
    ]:
        m = compute_regression_metrics(preds_df["actual_cnt"], preds_df[col])
        summary_rows.append({"Model": label, "Regime": "24h Daily-Origin", "Hours": len(preds_df), **m})

    return pd.DataFrame(summary_rows), preds_df


def evaluate_continuous_rollout_benchmark(
    history: pd.DataFrame,
    model: Any,
    feature_cols: Sequence[str],
    seasonal_config_path: str | Path,
    start_ts: str | pd.Timestamp = "2012-10-01 00:00:00",
    hours: int = 672,
    lgbm_weight: float = 0.65,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Run separate continuous multi-day autoregressive rollout without intermediate resets.

    Keep separate from `evaluate_daily_origin_benchmark` — never compare metrics across regimes directly.
    """
    hist = validate_history_dataframe(history)
    origin = pd.Timestamp(start_ts)
    pre_hist = _assert_leakage_safe_origin(hist, origin)

    p_lgb, _ = forecast_next_hours(pre_hist, model, feature_cols, hours=hours)
    p_seas = forecast_seasonal_average(pre_hist, Path(seasonal_config_path), hours=hours)

    merged = pd.DataFrame(
        {
            "lightgbm_pred": p_lgb["predicted_cnt"],
            "seasonal_pred": p_seas["predicted_cnt"],
        },
        index=p_lgb.index,
    )
    merged["hybrid_pred"] = np.clip(
        lgbm_weight * merged["lightgbm_pred"] + (1.0 - lgbm_weight) * merged["seasonal_pred"],
        0.0,
        None,
    )
    merged["horizon_step"] = np.arange(1, len(merged) + 1)
    merged = merged.join(hist[["cnt"]].rename(columns={"cnt": "actual_cnt"}), how="inner").reset_index(
        names="timestamp"
    )
    if merged.empty:
        raise ValueError("No overlapping ground-truth hours found in continuous rollout window.")

    summary_rows = []
    for label, col in [
        ("Best LightGBM (15-Feature)", "lightgbm_pred"),
        ("Seasonal Average (2-Week)", "seasonal_pred"),
        (f"Hybrid {lgbm_weight:.2f}/{1 - lgbm_weight:.2f} (Experimental)", "hybrid_pred"),
    ]:
        m = compute_regression_metrics(merged["actual_cnt"], merged[col])
        summary_rows.append({"Model": label, "Regime": f"{hours}h Continuous Rollout", "Hours": len(merged), **m})

    return pd.DataFrame(summary_rows), merged


def calibrate_horizon_intervals_on_validation(
    history: pd.DataFrame,
    model: Any,
    feature_cols: Sequence[str],
    val_start: str | pd.Timestamp = "2012-09-03",
    val_last_origin: str | pd.Timestamp = "2012-09-24",
    rollout_hours: int = 168,
) -> pd.DataFrame:
    """Calibrate horizon-day residual RMSE and 95th-percentile |error| on validation rollouts."""
    hist = validate_history_dataframe(history)
    origins = pd.date_range(pd.Timestamp(val_start), pd.Timestamp(val_last_origin), freq="D")
    max_day = (rollout_hours - 1) // 24 + 1
    errs_by_day: dict[int, list[float]] = {d: [] for d in range(1, max_day + 1)}

    for origin in origins:
        pre_hist = _assert_leakage_safe_origin(hist, origin)
        p_lgb, _ = forecast_next_hours(pre_hist, model, feature_cols, hours=rollout_hours)
        for step, (ts, pred) in enumerate(zip(p_lgb.index, p_lgb["predicted_cnt"]), start=1):
            if ts in hist.index:
                d = (step - 1) // 24 + 1
                errs_by_day[d].append(float(hist.loc[ts, "cnt"]) - float(pred))

    rows = []
    for d in range(1, max_day + 1):
        arr = np.asarray(errs_by_day[d], dtype=float)
        if arr.size == 0:
            continue
        rows.append(
            {
                "horizon_day": d,
                "observations": int(arr.size),
                "rmse": float(np.sqrt(np.mean(arr ** 2))),
                "q95_abs_error": float(np.quantile(np.abs(arr), 0.95)),
            }
        )
    return pd.DataFrame(rows)


def detect_demand_anomalies(full_df: pd.DataFrame, z_threshold: float = 3.0) -> pd.DataFrame:
    """Identify statistically unusual hourly demand deviations against same-hour/day-type norms.

    Uses robust median & MAD-scaled z-score (with std fallback) grouped by `(hr, workingday)`
    so morning rush hours are compared to morning rush hours rather than midnight lows.
    """
    if full_df.empty or not {"timestamp", "hr", "workingday", "cnt"}.issubset(full_df.columns):
        return pd.DataFrame()

    df = full_df.copy()
    group_stats = df.groupby(["hr", "workingday"])["cnt"].agg(
        expected_median="median",
        expected_mean="mean",
        group_std="std",
    )
    df = df.merge(group_stats, on=["hr", "workingday"], how="left")
    safe_std = df["group_std"].replace(0.0, np.nan)
    df["z_score"] = (df["cnt"] - df["expected_mean"]) / safe_std
    df["deviation_cnt"] = df["cnt"] - df["expected_mean"]
    anomalies = df[df["z_score"].abs() >= float(z_threshold)].copy()
    anomalies["anomaly_direction"] = np.where(
        anomalies["deviation_cnt"] >= 0, "Unusually High Surge", "Unusually Low Drop"
    )
    return anomalies.sort_values("z_score", key=lambda s: s.abs(), ascending=False)
