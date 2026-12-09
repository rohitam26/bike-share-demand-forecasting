"""Tests for multi-model inference, prediction intervals, SQLite persistence, and SHAP helpers."""

from pathlib import Path
import sys
import types

import numpy as np
import pandas as pd
import pytest

from application.utils.forecasting import load_forecasting_engine
from application.utils.planner_services import (
    apply_prediction_intervals,
    apply_weather_scenario_adjustment,
    compute_live_shap_explanation,
    delete_actual_observation,
    forecast_hybrid_ensemble,
    forecast_reduced_lightgbm,
    forecast_sarima,
    forecast_seasonal_average,
    generate_plain_english_shap_summary,
    load_actual_observations,
    load_saved_forecasts,
    merge_logged_actuals_into_history,
    reconstruct_october_holdout_features,
    round_numeric_columns,
    save_actual_observation,
    save_forecast_run,
)

PROJECT_DIR = Path(__file__).resolve().parents[1]
DATA_PATH = PROJECT_DIR / "data" / "hour.csv"
BEST_MODEL_PATH = PROJECT_DIR / "models" / "best_lightgbm_model.pkl"
REDUCED_MODEL_PATH = PROJECT_DIR / "models" / "lightgbm_model.pkl"
SEASONAL_CFG_PATH = PROJECT_DIR / "models" / "best_seasonal_config.json"


def test_reduced_lightgbm_and_seasonal_and_hybrid_inference():
    history, model, cols = load_forecasting_engine(DATA_PATH, BEST_MODEL_PATH)
    tail_hist = history.tail(400)

    red = forecast_reduced_lightgbm(tail_hist, REDUCED_MODEL_PATH, hours=12)
    seas = forecast_seasonal_average(tail_hist, SEASONAL_CFG_PATH, hours=12)
    hyb, feats = forecast_hybrid_ensemble(tail_hist, model, cols, SEASONAL_CFG_PATH, hours=12, lgbm_weight=0.65)

    assert len(red) == 12 and (red["predicted_cnt"] >= 0).all()
    assert len(seas) == 12 and (seas["predicted_cnt"] >= 0).all()
    assert len(hyb) == 12 and len(feats) == 12
    assert (hyb["predicted_cnt"] >= 0).all()

    with pytest.raises(ValueError, match="lgbm_weight"):
        forecast_hybrid_ensemble(tail_hist, model, cols, SEASONAL_CFG_PATH, hours=6, lgbm_weight=1.5)


def test_sarima_missing_artifact_graceful_fallback(tmp_path: Path):
    hist = pd.DataFrame({"cnt": [50.0, 60.0]}, index=pd.date_range("2012-10-01", periods=2, freq="h"))
    df, status = forecast_sarima(hist, tmp_path / "missing_sarima.pkl", hours=6)
    assert df.empty
    assert len(df.index) == 6
    assert status.startswith("unavailable:")


def test_prediction_intervals_calibrated_and_fixed():
    idx = pd.date_range("2013-01-01", periods=48, freq="h")
    base = pd.DataFrame({"predicted_cnt": np.full(48, 200.0)}, index=idx)

    cal_df, cal_info = apply_prediction_intervals(base, method="calibrated_empirical")
    fix_df, fix_info = apply_prediction_intervals(base, method="fixed_validation", fixed_rmse=53.74)

    assert (cal_df["lower_95"] >= 0).all()
    assert (cal_df["upper_95"] > cal_df["predicted_cnt"]).all()
    # Day 1 calibrated half-width (222.80) differs from Day 2 (197.01)
    assert cal_df.iloc[0]["upper_95"] != cal_df.iloc[24]["upper_95"]
    assert "95.6%" in cal_info["empirical_coverage_note"]
    assert "82.8%" in fix_info["empirical_coverage_note"]
    assert np.isclose(fix_df.iloc[0]["upper_95"] - 200.0, 1.96 * 53.74)


def test_weather_scenario_adjustment_bounds_and_non_mutation():
    idx = pd.date_range("2013-01-01", periods=4, freq="h")
    df = pd.DataFrame({"predicted_cnt": [100.0, 200.0, 300.0, 400.0]}, index=idx)
    adj = apply_weather_scenario_adjustment(df, weather_sit=4, temp_norm=0.0, hum_norm=1.0)
    assert "scenario_adjusted_cnt" in adj.columns
    assert np.allclose(adj["predicted_cnt"], df["predicted_cnt"])
    # 0.55 * (1 - 0.50*0.28) * (1 - 0.35*0.25) = 0.4316125 (within [0.40, 1.25])
    assert np.allclose(adj["scenario_adjusted_cnt"], df["predicted_cnt"] * 0.4316125)
    # Test clamping at lower 0.40 bound using out-of-range fallback & check upper bound <= 1.25
    adj_clear_hot = apply_weather_scenario_adjustment(df, weather_sit=1, temp_norm=1.0, hum_norm=0.0)
    ratios = adj_clear_hot["scenario_adjusted_cnt"] / df["predicted_cnt"]
    assert ((ratios >= 0.40) & (ratios <= 1.25)).all()


def test_sqlite_persistence_collision_safe_and_actuals_crud(tmp_path: Path):
    db_path = tmp_path / "test_planner.db"
    idx = pd.date_range("2013-01-01", periods=6, freq="h")
    preds = pd.DataFrame(
        {"predicted_cnt": [10, 20, 30, 40, 50, 60], "lower_95": [0]*6, "upper_95": [100]*6},
        index=idx,
    )

    run1 = save_forecast_run(db_path, "Best LightGBM (15-Feature)", 6, preds)
    run2 = save_forecast_run(db_path, "Best LightGBM (15-Feature)", 6, preds)
    assert run1 != run2

    loaded_fc = load_saved_forecasts(db_path)
    assert set(loaded_fc["run_id"].unique()) == {run1, run2}
    assert len(loaded_fc) == 12

    ts = pd.Timestamp("2013-01-01 00:00:00")
    save_actual_observation(db_path, ts, 42.0, weather_sit=2, notes="Morning drizzle")
    save_actual_observation(db_path, ts, 55.0, weather_sit=1, notes="Updated count")
    actuals = load_actual_observations(db_path)
    assert len(actuals) == 1
    assert actuals.iloc[0]["actual_cnt"] == 55.0
    assert actuals.iloc[0]["notes"] == "Updated count"

    with pytest.raises(ValueError, match="negative"):
        save_actual_observation(db_path, ts, -1.0)

    # Merge actuals into live history without losing base history
    base_hist = pd.DataFrame({"cnt": [100.0]}, index=pd.DatetimeIndex(["2012-12-31 23:00:00"]))
    merged, n_logged = merge_logged_actuals_into_history(base_hist, db_path)
    assert n_logged == 1
    assert merged.loc[ts, "cnt"] == 55.0

    deleted = delete_actual_observation(db_path, ts)
    assert deleted == 1
    assert load_actual_observations(db_path).empty


def test_shap_explanation_fallback_and_october_reconstruction(monkeypatch):
    history, model, cols = load_forecasting_engine(DATA_PATH, BEST_MODEL_PATH)
    target_ts = pd.Timestamp("2012-10-01 08:00:00")
    feat_series = reconstruct_october_holdout_features(history, model, cols, target_ts)
    assert not feat_series.empty
    assert set(cols).issubset(set(feat_series.index))

    row_df = feat_series.to_frame().T[cols]
    base_shap, exp_shap = compute_live_shap_explanation(model, row_df)

    # Simulate shap import failure to verify native LightGBM pred_contrib=True fallback
    broken_shap = types.ModuleType("shap")
    monkeypatch.setitem(sys.modules, "shap", broken_shap)
    base_fb, exp_fb = compute_live_shap_explanation(model, row_df)

    assert np.isclose(base_shap, base_fb, atol=1e-6)
    m = exp_shap.merge(exp_fb, on="feature", suffixes=("_shap", "_fb"))
    assert np.allclose(m["shap_contribution_shap"], m["shap_contribution_fb"], atol=1e-6)

    cards = generate_plain_english_shap_summary(exp_fb, predicted_value=float(model.predict(row_df)[0]), base_value=base_fb)
    assert len(cards) >= 2
    assert cards[0]["title"] == "Forecast Baseline Comparison"


def test_round_numeric_columns_preserves_datetime_without_warning():
    df = pd.DataFrame(
        {
            "timestamp": pd.date_range("2013-01-01", periods=2, freq="h"),
            "predicted_cnt": [12.3456, 78.9123],
            "label": ["a", "b"],
        }
    )
    rounded = round_numeric_columns(df, 2)
    assert rounded["predicted_cnt"].tolist() == [12.35, 78.91]
    assert pd.api.types.is_datetime64_any_dtype(rounded["timestamp"])
