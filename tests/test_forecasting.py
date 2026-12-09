"""Tests for core forecasting validation, leakage safety, edge cases, and baseline parity."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from application.utils.forecasting import (
    add_calendar_features,
    forecast_next_hours,
    generate_historical_features,
    load_forecasting_engine,
)

PROJECT_DIR = Path(__file__).resolve().parents[1]
DATA_PATH = PROJECT_DIR / "data" / "hour.csv"
MODEL_PATH = PROJECT_DIR / "models" / "best_lightgbm_model.pkl"
PREDS_PATH = PROJECT_DIR / "predictions" / "lightgbm_predictions.csv"


def _make_history(periods: int = 400, start: str = "2012-09-01 00:00:00", value: float = 100.0) -> pd.DataFrame:
    idx = pd.date_range(start, periods=periods, freq="h")
    vals = [value + (i % 24) * 5.0 for i in range(periods)]
    return pd.DataFrame({"cnt": vals}, index=idx)


class _DummyEchoModel:
    """Minimal mock model returning lag_1 * 0.5 + 10 for testing recursive updates."""

    def predict(self, x_df: pd.DataFrame) -> np.ndarray:
        lag1 = float(x_df["lag_1"].iloc[0]) if pd.notna(x_df["lag_1"].iloc[0]) else 0.0
        return np.array([lag1 * 0.5 + 10.0])


class _NegativeModel:
    def predict(self, x_df: pd.DataFrame) -> np.ndarray:
        return np.array([-42.5])


def test_add_calendar_features_cyclical_encoding():
    f0 = add_calendar_features(pd.Timestamp("2012-10-01 00:00:00"))
    assert f0["hour"].iloc[0] == 0
    assert f0["day_of_week"].iloc[0] == 0  # Monday
    assert np.isclose(f0["hour_sin"].iloc[0], 0.0, atol=1e-12)
    assert np.isclose(f0["hour_cos"].iloc[0], 1.0, atol=1e-12)

    f6 = add_calendar_features(pd.Timestamp("2012-10-01 06:00:00"))
    assert np.isclose(f6["hour_sin"].iloc[0], 1.0, atol=1e-12)
    assert np.isclose(f6["hour_cos"].iloc[0], 0.0, atol=1e-12)


def test_generate_historical_features_no_future_leakage():
    hist = _make_history(periods=400)
    target_ts = pd.Timestamp("2012-09-16 12:00:00")
    feats_clean = generate_historical_features(target_ts, hist)

    # Corrupt target hour and all future timestamps dramatically
    corrupted = hist.copy()
    corrupted.loc[corrupted.index >= target_ts, "cnt"] = 999999.0
    feats_corrupted = generate_historical_features(target_ts, corrupted)

    pd.testing.assert_frame_equal(feats_clean, feats_corrupted)


def test_generate_historical_features_missing_lag_and_short_history():
    # Single-row history: rolling_std_* must fall back to 0.0 (not NaN)
    one_row = pd.DataFrame({"cnt": [150.0]}, index=pd.DatetimeIndex(["2012-10-01 00:00:00"]))
    feats = generate_historical_features(pd.Timestamp("2012-10-01 01:00:00"), one_row)
    assert feats["lag_1"].iloc[0] == 150.0
    assert np.isnan(feats["lag_24"].iloc[0])
    assert feats["rolling_mean_6"].iloc[0] == 150.0
    assert feats["rolling_std_6"].iloc[0] == 0.0
    assert feats["rolling_std_168"].iloc[0] == 0.0


def test_forecast_next_hours_validation_errors():
    hist = _make_history(periods=24)
    model = _DummyEchoModel()
    cols = ["hour", "day_of_week", "hour_sin", "hour_cos", "lag_1"]

    with pytest.raises(ValueError, match="positive integer"):
        forecast_next_hours(hist, model, cols, hours=0)
    with pytest.raises(ValueError, match="positive integer"):
        forecast_next_hours(hist, model, cols, hours=-5)
    with pytest.raises(ValueError, match="positive integer"):
        forecast_next_hours(hist, model, cols, hours=True)
    with pytest.raises(ValueError, match="empty"):
        forecast_next_hours(hist.iloc[0:0], model, cols, hours=2)
    with pytest.raises(ValueError, match="cnt"):
        forecast_next_hours(pd.DataFrame({"other": [1.0]}, index=hist.index[:1]), model, cols, hours=2)
    with pytest.raises(ValueError, match="DatetimeIndex"):
        forecast_next_hours(pd.DataFrame({"cnt": [1.0]}, index=[0]), model, cols, hours=2)


def test_forecast_next_hours_recursive_update_and_non_negative_clipping():
    hist = pd.DataFrame({"cnt": [100.0]}, index=pd.DatetimeIndex(["2012-10-01 00:00:00"]))
    cols = ["hour", "day_of_week", "hour_sin", "hour_cos", "lag_1"]

    preds, feats = forecast_next_hours(hist, _DummyEchoModel(), cols, hours=3)
    # Step 1: 100 * 0.5 + 10 = 60.0; Step 2: 60 * 0.5 + 10 = 40.0; Step 3: 40 * 0.5 + 10 = 30.0
    assert np.allclose(preds["predicted_cnt"].values, [60.0, 40.0, 30.0])
    assert np.allclose(feats["lag_1"].values, [100.0, 60.0, 40.0])

    neg_preds, _ = forecast_next_hours(hist, _NegativeModel(), cols, hours=2)
    assert np.all(neg_preds["predicted_cnt"].values == 0.0)


def test_real_model_matches_october_day1_baseline_and_feature_parity():
    history, model, feature_cols = load_forecasting_engine(DATA_PATH, MODEL_PATH)
    assert len(history) == 17379
    assert len(feature_cols) == 15

    pre_oct = history.loc[history.index < "2012-10-01 00:00:00"]
    preds, feats = forecast_next_hours(pre_oct, model, feature_cols, hours=24)

    # Verify exact match with precomputed Day-1 October predictions (first 24h before daily reset)
    saved = pd.read_csv(PREDS_PATH).head(24)
    assert np.allclose(preds["predicted_cnt"].values, saved["predicted_cnt"].values, atol=1e-6)

    # Verify fast feature builder matches standalone generate_historical_features on step 0
    step0_feats = generate_historical_features(preds.index[0], pre_oct)[feature_cols].iloc[0]
    assert np.allclose(feats.iloc[0].values, step0_feats.values, atol=1e-9, equal_nan=True)
