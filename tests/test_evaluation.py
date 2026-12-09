"""Tests for offline evaluation regime separation, leakage guards, and anomaly detection."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from application.utils.evaluation import (
    compute_regression_metrics,
    detect_demand_anomalies,
    evaluate_continuous_rollout_benchmark,
    evaluate_daily_origin_benchmark,
    load_ground_truth_series,
)
from application.utils.forecasting import load_forecasting_engine
from application.utils.planner_services import load_full_dataset

PROJECT_DIR = Path(__file__).resolve().parents[1]
DATA_PATH = PROJECT_DIR / "data" / "hour.csv"
BEST_MODEL_PATH = PROJECT_DIR / "models" / "best_lightgbm_model.pkl"
SEASONAL_CFG_PATH = PROJECT_DIR / "models" / "best_seasonal_config.json"


def test_compute_regression_metrics_accuracy_and_zero_guard():
    m = compute_regression_metrics([100.0, 200.0, 300.0], [110.0, 190.0, 300.0])
    assert np.isclose(m["MAE"], 20.0 / 3.0)
    assert np.isclose(m["RMSE"], np.sqrt(200.0 / 3.0))
    assert np.isclose(m["R2 Score"], 1.0 - 200.0 / 20000.0)

    with pytest.raises(ValueError, match="Shape mismatch"):
        compute_regression_metrics([1.0, 2.0], [1.0])


def test_daily_origin_vs_continuous_rollout_regimes():
    history, model, cols = load_forecasting_engine(DATA_PATH, BEST_MODEL_PATH)
    gt = load_ground_truth_series(DATA_PATH)
    pd.testing.assert_frame_equal(history, gt)

    # Evaluate first 3 days of October (72 hours) under both separate regimes
    daily_summary, daily_preds = evaluate_daily_origin_benchmark(
        gt, model, cols, SEASONAL_CFG_PATH, start_date="2012-10-01", end_date="2012-10-03"
    )
    cont_summary, cont_preds = evaluate_continuous_rollout_benchmark(
        gt, model, cols, SEASONAL_CFG_PATH, start_ts="2012-10-01 00:00:00", hours=72
    )

    assert len(daily_preds) == 72 and len(cont_preds) == 72
    assert (daily_summary["Regime"] == "24h Daily-Origin").all()
    assert (cont_summary["Regime"] == "72h Continuous Rollout").all()
    # Day 1 matches, Days 2-3 differ because daily-origin resets to actuals at midnight
    assert not np.allclose(daily_preds["lightgbm_pred"].values, cont_preds["lightgbm_pred"].values)


def test_evaluation_rejects_origin_without_prior_history():
    history, model, cols = load_forecasting_engine(DATA_PATH, BEST_MODEL_PATH)
    with pytest.raises(ValueError, match="strictly after dataset start"):
        evaluate_continuous_rollout_benchmark(
            history, model, cols, SEASONAL_CFG_PATH, start_ts="2011-01-01 00:00:00", hours=24
        )


def test_detect_demand_anomalies_flags_extreme_outliers():
    full_df = load_full_dataset(DATA_PATH)
    anomalies = detect_demand_anomalies(full_df, z_threshold=3.0)
    assert not anomalies.empty
    assert (anomalies["z_score"].abs() >= 3.0).all()
    assert set(anomalies["anomaly_direction"].unique()).issubset(
        {"Unusually High Surge", "Unusually Low Drop"}
    )
