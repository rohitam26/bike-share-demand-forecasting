"""BikeShare Demand Planner — Modern Enterprise SaaS Analytics Dashboard."""

import logging
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

PROJECT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_DIR))

from application.utils.evaluation import (
    compute_regression_metrics,
    detect_demand_anomalies,
    evaluate_continuous_rollout_benchmark,
    evaluate_daily_origin_benchmark,
)
from application.utils.forecasting import (
    forecast_next_hours,
    load_forecasting_engine,
)
from application.utils.planner_services import (
    FEATURE_DESCRIPTIONS,
    WEATHER_LABELS,
    apply_prediction_intervals,
    apply_weather_scenario_adjustment,
    compute_live_shap_explanation,
    delete_actual_observation,
    forecast_hybrid_ensemble,
    forecast_reduced_lightgbm,
    forecast_sarima,
    forecast_seasonal_average,
    generate_plain_english_shap_summary,
    init_planner_db,
    load_actual_observations,
    load_csv_safe,
    load_full_dataset,
    load_json_safe,
    load_saved_forecasts,
    merge_logged_actuals_into_history,
    reconstruct_october_holdout_features,
    round_numeric_columns,
    save_actual_observation,
    save_forecast_run,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
logger = logging.getLogger(__name__)
from application.utils.ui_theme import (
    SAAS_PALETTE,
    apply_saas_chart_style,
    configure_matplotlib_saas,
    inject_saas_theme,
    render_insight_card,
    render_kpi_card,
    render_page_header,
)

# Paths to existing artifacts (read-only models/data + local SQLite operational store)
DATA_PATH = PROJECT_DIR / "data" / "hour.csv"
DB_PATH = Path(os.environ.get("BIKESHARE_DB_PATH", str(PROJECT_DIR / "data" / "planner.db")))
MODEL_PATH = PROJECT_DIR / "models" / "best_lightgbm_model.pkl"
REDUCED_MODEL_PATH = PROJECT_DIR / "models" / "lightgbm_model.pkl"
SARIMA_MODEL_PATH = PROJECT_DIR / "models" / "best_sarima_model.pkl"
SEASONAL_CONFIG_PATH = PROJECT_DIR / "models" / "best_seasonal_config.json"
LGBM_META_PATH = PROJECT_DIR / "models" / "lightgbm_metadata.json"

SHAP_PATH = PROJECT_DIR / "explainability" / "shap_feature_importance.csv"
INDIVIDUAL_SHAP_PATH = PROJECT_DIR / "explainability" / "individual_explanation.csv"

RESULTS_DIR = PROJECT_DIR / "results"
PREDICTIONS_DIR = PROJECT_DIR / "predictions"

st.set_page_config(
    page_title="BikeShare Demand Planner | Enterprise Analytics",
    page_icon="🚲",
    layout="wide",
    initial_sidebar_state="expanded",
)

inject_saas_theme()
configure_matplotlib_saas()
init_planner_db(DB_PATH)


@st.cache_resource
def load_engine():
    """Load baseline forecasting history, pretrained LightGBM model, and 15 feature names."""
    return load_forecasting_engine(str(DATA_PATH), str(MODEL_PATH))


@st.cache_data
def get_full_dataset() -> pd.DataFrame:
    """Load the enriched historical dataset with weather and calendar labels."""
    return load_full_dataset(DATA_PATH)


@st.cache_data
def get_regime_benchmarks() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Compute separate 24h daily-origin and 672h continuous rollout October benchmarks."""
    hist_series, lgb_model, feat_cols = load_engine()
    daily_summary, daily_preds = evaluate_daily_origin_benchmark(
        hist_series, lgb_model, feat_cols, SEASONAL_CONFIG_PATH
    )
    cont_summary, cont_preds = evaluate_continuous_rollout_benchmark(
        hist_series, lgb_model, feat_cols, SEASONAL_CONFIG_PATH, hours=672
    )
    return daily_summary, daily_preds, cont_summary, cont_preds


@st.cache_data
def get_demand_anomalies(z_threshold: float) -> pd.DataFrame:
    """Detect statistically unusual hourly demand deviations against same-hour/day-type norms."""
    return detect_demand_anomalies(get_full_dataset(), z_threshold=z_threshold)


try:
    history, model, feature_cols = load_engine()
    full_df = get_full_dataset()
except Exception as error:
    st.error(f"Could not load forecasting engine: {error}")
    st.stop()


def render_sidebar() -> str:
    """Render the SaaS navigation sidebar with active section state and model status."""
    st.sidebar.markdown(
        """
        <div class="saas-sidebar-brand">
            <div style="font-size:0.72rem;font-weight:700;text-transform:uppercase;letter-spacing:0.06em;color:#2563EB;">
                Demand Intelligence
            </div>
            <div style="font-family:'Plus Jakarta Sans',Inter,sans-serif;font-size:1.12rem;font-weight:700;color:#0F172A;margin-top:0.15rem;">
                BikeShare Planner
            </div>
            <div style="font-size:0.78rem;color:#475569;margin-top:0.15rem;">
                Enterprise Forecasting &amp; XAI Suite
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.sidebar.markdown('<div class="saas-section-label">Workspace</div>', unsafe_allow_html=True)
    page = st.sidebar.radio(
        "Choose a section",
        [
            "Overview",
            "Demand Forecast",
            "Model Comparison",
            "Historical Data & Actuals",
            "Analytics & Insights",
            "Explainable AI",
        ],
        label_visibility="collapsed",
    )

    st.sidebar.divider()
    st.sidebar.markdown('<div class="saas-section-label">Engine Status</div>', unsafe_allow_html=True)
    lgb_meta = load_json_safe(LGBM_META_PATH)
    st.sidebar.markdown(
        f"""
        <div style="background:#F8FAFC;border:1px solid #E2E8F0;border-radius:10px;padding:0.75rem 0.85rem;font-size:0.8rem;color:#475569;">
            <div style="display:flex;justify-content:space-between;margin-bottom:0.35rem;">
                <span>Primary Model</span>
                <strong style="color:#0F172A;">LightGBM (15F)</strong>
            </div>
            <div style="display:flex;justify-content:space-between;margin-bottom:0.35rem;">
                <span>Records Loaded</span>
                <strong style="color:#0F172A;">{len(history):,}</strong>
            </div>
            <div style="display:flex;justify-content:space-between;">
                <span>Val MAE / RMSE</span>
                <strong style="color:#0D9488;">{lgb_meta.get('MAE', 33.83):.1f} / {lgb_meta.get('RMSE', 53.74):.1f}</strong>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.sidebar.caption("BikeShare Demand Planner • Modern SaaS v2.0")
    return page


def render_overview_page() -> None:
    """Render the Executive Overview page."""
    render_page_header(
        "Executive Overview",
        "Real-time operational snapshot of historical bike-share demand, seasonality, and active forecasting pipelines.",
        badge_text="Production Engine Ready",
        badge_tone="emerald",
    )

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        render_kpi_card("Historical Observations", f"{len(history):,}", "Hourly records (2011–2012)", "indigo")
    with c2:
        render_kpi_card("Active Primary Model", "LightGBM", "Tuned 15-feature regressor", "teal")
    with c3:
        render_kpi_card("Average Hourly Demand", f"{history['cnt'].mean():,.1f}", f"Peak recorded: {history['cnt'].max():,.0f} rentals/hr", "emerald")
    with c4:
        render_kpi_card("Data Coverage End", history.index.max().strftime("%b %d, %Y"), f"Starts {history.index.min().strftime('%b %d, %Y')}", "indigo")

    st.markdown("<div style='height:0.85rem'></div>", unsafe_allow_html=True)

    col_left, col_right = st.columns([1.85, 1.15], gap="medium")

    with col_left:
        with st.container(border=True):
            ctrl_col1, ctrl_col2 = st.columns([2, 1])
            with ctrl_col1:
                st.subheader("Historical Bike Rental Demand")
            with ctrl_col2:
                lookback_days = st.selectbox(
                    "Lookback Window",
                    [7, 14, 30, 60],
                    index=0,
                    format_func=lambda d: f"Last {d} Days",
                    label_visibility="collapsed",
                )

            hist_slice = history.tail(24 * lookback_days).reset_index()
            fig = go.Figure()
            fig.add_trace(
                go.Scatter(
                    x=hist_slice["timestamp"],
                    y=hist_slice["cnt"],
                    mode="lines",
                    name="Actual Rentals",
                    line={"color": SAAS_PALETTE["primary"], "width": 2.2},
                    fill="tozeroy",
                    fillcolor="rgba(37, 99, 235, 0.08)",
                )
            )
            apply_saas_chart_style(
                fig,
                title=f"Hourly Demand Trend — Last {lookback_days} Available Days",
                height=370,
                x_title="Date & Time",
                y_title="Bike Rentals / Hour",
                show_legend=False,
            )
            fig.update_layout(
                margin={"l": 85, "r": 20, "t": 48, "b": 54},
                yaxis={"automargin": True, "title_standoff": 18},
            )
            st.plotly_chart(fig, width="stretch", theme=None, config={"displayModeBar": False})

    with col_right:
        with st.container(border=True):
            st.subheader("Average Hourly Rhythm")
            st.caption("Weekday vs. Weekend Demand Curve")
            hourly_profile = (
                full_df.groupby(["hr", "workingday"])["cnt"]
                .mean()
                .reset_index()
            )
            hourly_profile["Day Type"] = hourly_profile["workingday"].map({1: "Weekday (Commute)", 0: "Weekend / Holiday"})
            fig_hr = px.line(
                hourly_profile,
                x="hr",
                y="cnt",
                color="Day Type",
                color_discrete_map={
                    "Weekday (Commute)": SAAS_PALETTE["primary"],
                    "Weekend / Holiday": SAAS_PALETTE["teal"],
                },
            )
            fig_hr.update_traces(line={"width": 2.4})
            apply_saas_chart_style(
                fig_hr,
                title="",
                height=370,
                x_title="Hour of Day (0–23)",
                y_title="Avg Rentals",
                show_legend=True,
            )
            fig_hr.update_layout(
                legend_title_text="",
                legend={
                    "title": {"text": ""},
                    "orientation": "h",
                    "yanchor": "top",
                    "y": -0.22,
                    "xanchor": "center",
                    "x": 0.5,
                },
                margin={"l": 85, "r": 20, "t": 20, "b": 70},
                yaxis={"automargin": True, "title_standoff": 18},
            )
            st.plotly_chart(fig_hr, width="stretch", theme=None, config={"displayModeBar": False})

    st.markdown("<div style='height:0.5rem'></div>", unsafe_allow_html=True)

    info_col1, info_col2 = st.columns([1.3, 1.0], gap="medium")
    with info_col1:
        with st.container(border=True):
            st.subheader("15-Feature Pipeline Specification")
            st.caption("Calendar encodings, multi-horizon lag signals, and leakage-safe rolling statistics.")
            feat_rows = [
                {
                    "Feature": col,
                    "Category": (
                        "Calendar"
                        if col in {"hour", "day_of_week", "hour_sin", "hour_cos"}
                        else ("Lag" if col.startswith("lag_") else "Rolling Window")
                    ),
                    "Description": FEATURE_DESCRIPTIONS.get(col, col),
                }
                for col in feature_cols
            ]
            st.dataframe(pd.DataFrame(feat_rows), width="stretch", hide_index=True, height=280)

    with info_col2:
        with st.container(border=True):
            st.subheader("Benchmark Snapshot (October Holdout)")
            eval_df = load_csv_safe(RESULTS_DIR / "final_test_comparison.csv")
            if not eval_df.empty:
                st.dataframe(eval_df.round(2), width="stretch", hide_index=True)
            render_insight_card(
                "Operational Takeaway",
                "LightGBM achieves the highest R² (0.86) and lowest RMSE (89.5) by combining recent 1-hour momentum with 7-day and 14-day weekly seasonality.",
                tone="teal",
            )

    st.markdown("<div style='height:0.5rem'></div>", unsafe_allow_html=True)

    m_col1, m_col2 = st.columns([1.45, 1.05], gap="medium")
    with m_col1:
        with st.container(border=True):
            st.subheader("Monthly Demand Trajectory (2011 vs. 2012)")
            st.caption("Year-over-year ridership expansion (+63.2% average hourly growth in 2012)")
            monthly_df = (
                full_df.groupby(["yr", "mnth"])["cnt"]
                .mean()
                .reset_index()
            )
            monthly_df["Year"] = monthly_df["yr"].map({0: "2011", 1: "2012"})
            fig_m = px.line(
                monthly_df,
                x="mnth",
                y="cnt",
                color="Year",
                markers=True,
                color_discrete_map={"2011": "#94A3B8", "2012": SAAS_PALETTE["primary"]},
            )
            apply_saas_chart_style(
                fig_m,
                title="",
                height=310,
                x_title="Month (1–12)",
                y_title="Avg Hourly Rentals",
                show_legend=True,
            )
            st.plotly_chart(fig_m, width="stretch", theme=None, config={"displayModeBar": False})

    with m_col2:
        with st.container(border=True):
            st.subheader("Seasonal Demand & Rider Mix")
            st.caption("Registered commuters vs. casual riders across seasons")
            season_summary = (
                full_df.groupby("season_name", as_index=False)
                .agg(
                    hours=("cnt", "count"),
                    mean_cnt=("cnt", "mean"),
                    casual_mean=("casual", "mean"),
                    registered_mean=("registered", "mean"),
                    peak_cnt=("cnt", "max"),
                )
            )
            season_order = ["Spring", "Summer", "Fall", "Winter"]
            season_summary["season_name"] = pd.Categorical(
                season_summary["season_name"], categories=season_order, ordered=True
            )
            season_summary = season_summary.sort_values("season_name")
            fig_s = go.Figure()
            fig_s.add_trace(
                go.Bar(
                    x=season_summary["season_name"],
                    y=season_summary["registered_mean"],
                    name="Registered",
                    marker_color=SAAS_PALETTE["primary"],
                )
            )
            fig_s.add_trace(
                go.Bar(
                    x=season_summary["season_name"],
                    y=season_summary["casual_mean"],
                    name="Casual",
                    marker_color=SAAS_PALETTE["teal"],
                )
            )
            fig_s.update_layout(barmode="stack")
            apply_saas_chart_style(
                fig_s,
                title="",
                height=310,
                x_title="Season",
                y_title="Avg Rentals / Hour",
                show_legend=True,
            )
            st.plotly_chart(fig_s, width="stretch", theme=None, config={"displayModeBar": False})


def render_forecast_page() -> None:
    """Render the interactive Demand Forecast & Scenario Configuration page."""
    render_page_header(
        "Interactive Demand Forecast",
        "Generate hourly, daily, or multi-day forecasts with pretrained models, weather scenario overlays, and CSV export.",
        badge_text="Live Inference",
        badge_tone="indigo",
    )

    with st.container(border=True):
        st.markdown('<div class="saas-section-label">Forecast Configuration</div>', unsafe_allow_html=True)
        cfg1, cfg2, cfg3, cfg4 = st.columns([1.45, 1.25, 0.95, 1.35])
        with cfg1:
            selected_model = st.selectbox(
                "Forecasting Model",
                [
                    "Best LightGBM (15-Feature)",
                    "Reduced LightGBM (14-Feature)",
                    "Seasonal Average (2-Week)",
                    "SARIMA (1,0,1)x(2,0,1,24)",
                    "Hybrid LightGBM + Seasonal (Experimental)",
                ],
            )
            if "Experimental" in selected_model:
                st.caption("Experimental 65/35 blend; benchmarked separately under Model Comparison.")
        with cfg2:
            forecast_hours = st.slider(
                "Forecast Horizon (Hours)",
                min_value=24,
                max_value=168,
                value=48,
                step=24,
            )
            interval_mode = st.selectbox(
                "Prediction Interval",
                ["Calibrated Empirical (Sep Val q95)", "Fixed 1-Step Val (±1.96 × RMSE)"],
                index=0,
            )
        with cfg3:
            granularity = st.radio("Aggregation View", ["Hourly", "Daily Summary"], horizontal=False)
        with cfg4:
            show_ci = st.checkbox("Show Confidence Band", value=True)
            show_history_ctx = st.checkbox("Show Prior 48h Context", value=True)
            include_logged_actuals = st.checkbox("Use Logged Actuals", value=False)

        with st.expander("Weather & Scenario Options (Optional Overlay)", expanded=False):
            w1, w2, w3, w4 = st.columns(4)
            with w1:
                enable_weather_adj = st.checkbox("Enable Weather Scenario Overlay", value=False)
            with w2:
                weather_sit = st.selectbox(
                    "Expected Weather",
                    [1, 2, 3, 4],
                    format_func=lambda k: WEATHER_LABELS[k],
                )
            with w3:
                temp_c = st.slider("Temperature (°C)", min_value=0, max_value=40, value=20)
            with w4:
                hum_pct = st.slider("Humidity (%)", min_value=15, max_value=100, value=60)

        active_history = history
        logged_count = 0
        if include_logged_actuals:
            active_history, logged_count = merge_logged_actuals_into_history(history, DB_PATH)

        run_col1, run_col2 = st.columns([1, 3])
        with run_col1:
            generate_clicked = st.button("Generate Forecast", type="primary", width="stretch")
        with run_col2:
            origin_note = (
                f"Live ledger active ({logged_count} logged actuals merged); forecasts start after "
                f"{active_history.index.max().strftime('%Y-%m-%d %H:%M')}."
                if include_logged_actuals and logged_count > 0
                else (
                    "Demonstration mode: forecasts start immediately after the last historical observation "
                    f"({active_history.index.max().strftime('%Y-%m-%d %H:%M')})."
                )
            )
            st.caption(origin_note)

    if generate_clicked:
        with st.spinner(f"Running {selected_model} for {forecast_hours} hours..."):
            forecast_features = pd.DataFrame()
            status_note = ""
            ci_method = "calibrated_empirical" if interval_mode.startswith("Calibrated") else "fixed_validation"
            ci_info: dict = {}

            if selected_model == "Best LightGBM (15-Feature)":
                predictions, forecast_features = forecast_next_hours(
                    active_history,
                    model,
                    feature_cols,
                    hours=forecast_hours,
                )
                lgb_meta = load_json_safe(LGBM_META_PATH)
                rmse_val = float(lgb_meta.get("RMSE", 53.74))
                predictions, ci_info = apply_prediction_intervals(
                    predictions, method=ci_method, fixed_rmse=rmse_val
                )

            elif selected_model == "Reduced LightGBM (14-Feature)":
                predictions = forecast_reduced_lightgbm(active_history, REDUCED_MODEL_PATH, hours=forecast_hours)
                predictions, ci_info = apply_prediction_intervals(
                    predictions, method=ci_method, fixed_rmse=65.0
                )

            elif selected_model == "Seasonal Average (2-Week)":
                predictions = forecast_seasonal_average(active_history, SEASONAL_CONFIG_PATH, hours=forecast_hours)
                cfg = load_json_safe(SEASONAL_CONFIG_PATH)
                rmse_val = float(cfg.get("validation_rmse", 94.62))
                predictions, ci_info = apply_prediction_intervals(
                    predictions, method="fixed_validation", fixed_rmse=rmse_val
                )

            elif selected_model == "Hybrid LightGBM + Seasonal (Experimental)":
                predictions, forecast_features = forecast_hybrid_ensemble(
                    active_history,
                    model,
                    feature_cols,
                    SEASONAL_CONFIG_PATH,
                    hours=forecast_hours,
                    lgbm_weight=0.65,
                )
                predictions, ci_info = apply_prediction_intervals(
                    predictions, method=ci_method, fixed_rmse=53.74
                )
                status_note = (
                    "Experimental 65% Best LightGBM + 35% Seasonal Average blend active. "
                    "Best LightGBM (15-Feature) remains the recommended production default."
                )

            else:
                predictions, sarima_status = forecast_sarima(active_history, SARIMA_MODEL_PATH, hours=forecast_hours)
                if sarima_status == "live":
                    status_note = (
                        "Live SARIMA model forecasts forward from its saved Sept 2012 training cutoff "
                        "and aligns step horizons to the demonstration start timestamp."
                    )
                else:
                    sarima_csv = load_csv_safe(RESULTS_DIR / "october_sarima_prediction_intervals.csv")
                    if not sarima_csv.empty:
                        sample = sarima_csv.head(forecast_hours).copy()
                        future_idx = pd.date_range(
                            start=active_history.index.max() + pd.Timedelta(hours=1),
                            periods=forecast_hours,
                            freq="h",
                        )
                        predictions = pd.DataFrame(
                            {
                                "predicted_cnt": np.clip(sample["predicted_cnt"].values, 0.0, None),
                                "lower_95": np.clip(sample["lower_95"].values, 0.0, None),
                                "upper_95": np.clip(sample["upper_95"].values, 0.0, None),
                            },
                            index=future_idx,
                        )
                        status_note = (
                            "Live SARIMA artifact (`models/best_sarima_model.pkl`) is not pulled locally; showing "
                            "precomputed SARIMA baseline interval pattern."
                        )

            st.session_state["predictions"] = predictions
            st.session_state["forecast_features"] = forecast_features
            st.session_state["forecast_model_name"] = selected_model
            st.session_state["forecast_horizon"] = forecast_hours
            st.session_state["forecast_status_note"] = status_note
            st.session_state["forecast_ci_info"] = ci_info
            st.session_state["forecast_history_snapshot"] = active_history

            if not predictions.empty:
                run_id = save_forecast_run(DB_PATH, selected_model, forecast_hours, predictions)
                st.session_state["last_run_id"] = run_id

    if "predictions" in st.session_state and not st.session_state["predictions"].empty:
        predictions = st.session_state["predictions"].copy()
        active_model_name = st.session_state.get("forecast_model_name", "Best LightGBM (15-Feature)")
        note = st.session_state.get("forecast_status_note", "")
        ci_info = st.session_state.get("forecast_ci_info", {})
        plot_history = st.session_state.get("forecast_history_snapshot", active_history)
        if note:
            st.info(note)

        if enable_weather_adj:
            predictions = apply_weather_scenario_adjustment(
                predictions,
                weather_sit=weather_sit,
                temp_norm=temp_c / 41.0,
                hum_norm=hum_pct / 100.0,
            )

        base_total = float(predictions["predicted_cnt"].sum())
        base_avg = float(predictions["predicted_cnt"].mean())
        base_peak = float(predictions["predicted_cnt"].max())
        base_daily_avg = float(predictions.resample("D")["predicted_cnt"].sum().mean())

        if enable_weather_adj and "scenario_adjusted_cnt" in predictions.columns:
            adj_total = float(predictions["scenario_adjusted_cnt"].sum())
            adj_avg = float(predictions["scenario_adjusted_cnt"].mean())
            adj_peak = float(predictions["scenario_adjusted_cnt"].max())
            adj_peak_ts = predictions["scenario_adjusted_cnt"].idxmax()
            adj_daily = float(predictions.resample("D")["scenario_adjusted_cnt"].sum().mean())
            k1, k2, k3, k4 = st.columns(4)
            with k1:
                render_kpi_card("Weather-Adjusted Total", f"{adj_total:,.0f}", f"Base: {base_total:,.0f} ({adj_total - base_total:+,.0f})", "indigo")
            with k2:
                render_kpi_card("Adjusted Hourly Avg", f"{adj_avg:,.1f}", f"Base: {base_avg:,.1f} | {active_model_name}", "teal")
            with k3:
                render_kpi_card("Adjusted Peak Demand", f"{adj_peak:,.1f}", f"Base: {base_peak:,.1f} at {pd.Timestamp(adj_peak_ts).strftime('%b %d, %H:%M')}", "emerald")
            with k4:
                render_kpi_card("Adjusted Daily Avg", f"{adj_daily:,.0f}", f"Base: {base_daily_avg:,.0f} / 24h cycle", "amber")
        else:
            peak_ts = predictions["predicted_cnt"].idxmax()
            k1, k2, k3, k4 = st.columns(4)
            with k1:
                render_kpi_card("Total Predicted Rentals", f"{base_total:,.0f}", f"Across {len(predictions)} forecast hours", "indigo")
            with k2:
                render_kpi_card("Average Hourly Demand", f"{base_avg:,.1f}", f"Model: {active_model_name}", "teal")
            with k3:
                render_kpi_card("Peak Hourly Demand", f"{base_peak:,.1f}", f"Peak at {pd.Timestamp(peak_ts).strftime('%b %d, %H:%M')}", "emerald")
            with k4:
                render_kpi_card("Projected Daily Avg", f"{base_daily_avg:,.0f}", "Rentals per 24h cycle", "amber")

        if show_ci and ci_info:
            st.caption(f"Interval calibration: {ci_info.get('label', '')} — {ci_info.get('empirical_coverage_note', '')}.")

        st.markdown("<div style='height:0.85rem'></div>", unsafe_allow_html=True)

        band_name = ci_info.get("label", "Prediction Interval") if ci_info else "SARIMA 95% Interval"

        with st.container(border=True):
            if granularity == "Hourly":
                fig = go.Figure()
                if show_history_ctx:
                    hist_ctx = plot_history.tail(48).reset_index()
                    fig.add_trace(
                        go.Scatter(
                            x=hist_ctx["timestamp"],
                            y=hist_ctx["cnt"],
                            mode="lines",
                            name="Recent Actuals (48h)",
                            line={"color": "#94A3B8", "width": 1.8, "dash": "dot"},
                        )
                    )

                if show_ci and {"lower_95", "upper_95"}.issubset(predictions.columns):
                    fig.add_trace(
                        go.Scatter(
                            x=list(predictions.index) + list(predictions.index[::-1]),
                            y=list(predictions["upper_95"]) + list(predictions["lower_95"][::-1]),
                            fill="toself",
                            fillcolor="rgba(37, 99, 235, 0.12)",
                            line={"color": "rgba(255,255,255,0)"},
                            hoverinfo="skip",
                            name=band_name,
                        )
                    )

                fig.add_trace(
                    go.Scatter(
                        x=predictions.index,
                        y=predictions["predicted_cnt"],
                        mode="lines+markers",
                        name=f"{active_model_name} Forecast",
                        line={"color": SAAS_PALETTE["primary"], "width": 2.6},
                        marker={"size": 5, "color": SAAS_PALETTE["primary"]},
                    )
                )

                if enable_weather_adj and "scenario_adjusted_cnt" in predictions.columns:
                    fig.add_trace(
                        go.Scatter(
                            x=predictions.index,
                            y=predictions["scenario_adjusted_cnt"],
                            mode="lines",
                            name="Weather-Adjusted Scenario",
                            line={"color": SAAS_PALETTE["teal"], "width": 2.2, "dash": "dash"},
                        )
                    )

                apply_saas_chart_style(
                    fig,
                    title=f"Hourly Bike Demand Forecast — {active_model_name}",
                    height=420,
                    x_title="Date & Time",
                    y_title="Bike Rentals / Hour",
                )
                st.plotly_chart(fig, width="stretch", theme=None)

                display_df = predictions.copy()
            else:
                daily_agg = (
                    predictions.resample("D")
                    .agg(
                        total_predicted=("predicted_cnt", "sum"),
                        avg_hourly=("predicted_cnt", "mean"),
                        peak_hourly=("predicted_cnt", "max"),
                    )
                )
                if "scenario_adjusted_cnt" in predictions.columns:
                    daily_agg["weather_adjusted_total"] = predictions.resample("D")["scenario_adjusted_cnt"].sum()
                daily_agg.index.name = "date"

                fig = go.Figure()
                fig.add_trace(
                    go.Bar(
                        x=daily_agg.index.strftime("%Y-%m-%d"),
                        y=daily_agg["total_predicted"],
                        name="Daily Forecast Total",
                        marker_color=SAAS_PALETTE["primary"],
                    )
                )
                if "weather_adjusted_total" in daily_agg.columns:
                    fig.add_trace(
                        go.Bar(
                            x=daily_agg.index.strftime("%Y-%m-%d"),
                            y=daily_agg["weather_adjusted_total"],
                            name="Weather-Adjusted Total",
                            marker_color=SAAS_PALETTE["teal"],
                        )
                    )
                apply_saas_chart_style(
                    fig,
                    title="Daily & Multi-Day Demand Projection",
                    height=400,
                    x_title="Date",
                    y_title="Total Daily Rentals",
                )
                st.plotly_chart(fig, width="stretch", theme=None)
                display_df = daily_agg

        with st.container(border=True):
            head_col, dl_col = st.columns([3, 1])
            with head_col:
                st.subheader("Forecast Data Table")
                if "last_run_id" in st.session_state:
                    st.caption(f"Saved automatically to local history database (Run ID: {st.session_state['last_run_id']}).")
            with dl_col:
                csv_bytes = display_df.round(2).to_csv().encode("utf-8")
                st.download_button(
                    "Download Forecast CSV",
                    data=csv_bytes,
                    file_name="bike_demand_forecast.csv",
                    mime="text/csv",
                    width="stretch",
                )

            st.dataframe(display_df.round(2), width="stretch", height=320)
    else:
        render_insight_card(
            "Ready to Forecast",
            "Select a pretrained model and forecast horizon above, then click 'Generate Forecast' to compute predictions, confidence intervals, and downloadable reports.",
            tone="indigo",
        )


def render_model_comparison_page() -> None:
    """Render the Model Selection & Evaluation benchmark page."""
    render_page_header(
        "Model Comparison & Validation",
        "Side-by-side accuracy, error distribution, and prediction interval evaluation across LightGBM, Seasonal Naive, and SARIMA.",
        badge_text="October Holdout Benchmark",
        badge_tone="teal",
    )

    test_comp = load_csv_safe(RESULTS_DIR / "final_test_comparison.csv")
    timing_comp = load_csv_safe(RESULTS_DIR / "model_comparison.csv")
    daily_perf = load_csv_safe(RESULTS_DIR / "october_daily_model_performance.csv")

    lgb_preds = load_csv_safe(PREDICTIONS_DIR / "lightgbm_predictions.csv")
    seas_preds = load_csv_safe(PREDICTIONS_DIR / "seasonal_average_predictions.csv")
    sarima_ci = load_csv_safe(RESULTS_DIR / "october_sarima_prediction_intervals.csv")

    if not test_comp.empty:
        best_row = test_comp.sort_values("RMSE").iloc[0]
        k1, k2, k3, k4 = st.columns(4)
        with k1:
            render_kpi_card("Lowest RMSE Model", str(best_row["Model"]), f"RMSE: {best_row['RMSE']:.2f}", "indigo")
        with k2:
            render_kpi_card("Best R² Score", f"{test_comp['R2 Score'].max():.3f}", "Variance explained on holdout", "emerald")
        with k3:
            render_kpi_card("Lowest MAE", f"{test_comp['MAE'].min():.2f}", "Mean absolute hourly error", "teal")
        with k4:
            render_kpi_card("Models Benchmarked", str(len(test_comp)), "LightGBM • Seasonal • SARIMA", "indigo")

    st.markdown("<div style='height:0.85rem'></div>", unsafe_allow_html=True)

    tab1, tab2, tab3, tab4, tab5 = st.tabs(
        [
            "Actual vs. Predicted Overlay",
            "Daily Error Comparison",
            "Benchmark Tables & Tuning",
            "Residual & Error Distribution",
            "Regime Benchmarks (24h vs. 672h)",
        ]
    )

    with tab1:
        with st.container(border=True):
            if not lgb_preds.empty and not seas_preds.empty and not sarima_ci.empty:
                lgb_preds["timestamp"] = pd.to_datetime(lgb_preds["timestamp"])
                seas_preds["timestamp"] = pd.to_datetime(seas_preds["timestamp"])
                sarima_ci["timestamp"] = pd.to_datetime(sarima_ci["timestamp"])

                min_d = lgb_preds["timestamp"].min().date()
                c1, c2 = st.columns([2, 1])
                with c1:
                    selected_models = st.multiselect(
                        "Models to Display",
                        ["LightGBM", "Seasonal Average", "SARIMA", "Hybrid 65/35 (Experimental)"],
                        default=["LightGBM", "Seasonal Average"],
                    )
                with c2:
                    days_range = st.slider("Inspect Days of Holdout", min_value=2, max_value=28, value=7)

                end_cutoff = pd.Timestamp(min_d) + pd.Timedelta(days=days_range)
                actual_slice = lgb_preds[lgb_preds["timestamp"] < end_cutoff]

                fig = go.Figure()
                fig.add_trace(
                    go.Scatter(
                        x=actual_slice["timestamp"],
                        y=actual_slice["actual_cnt"],
                        mode="lines",
                        name="Actual Demand",
                        line={"color": "#0F172A", "width": 2.4},
                    )
                )
                if "LightGBM" in selected_models:
                    fig.add_trace(
                        go.Scatter(
                            x=actual_slice["timestamp"],
                            y=actual_slice["predicted_cnt"],
                            mode="lines",
                            name="LightGBM",
                            line={"color": SAAS_PALETTE["primary"], "width": 2.0},
                        )
                    )
                if "Seasonal Average" in selected_models:
                    seas_slice = seas_preds[seas_preds["timestamp"] < end_cutoff]
                    fig.add_trace(
                        go.Scatter(
                            x=seas_slice["timestamp"],
                            y=seas_slice["predicted_cnt"],
                            mode="lines",
                            name="Seasonal Average",
                            line={"color": SAAS_PALETTE["teal"], "width": 2.0, "dash": "dash"},
                        )
                    )
                if "Hybrid 65/35 (Experimental)" in selected_models:
                    seas_slice = seas_preds[seas_preds["timestamp"] < end_cutoff]
                    hyb_y = 0.65 * actual_slice["predicted_cnt"].values + 0.35 * seas_slice["predicted_cnt"].values
                    fig.add_trace(
                        go.Scatter(
                            x=actual_slice["timestamp"],
                            y=hyb_y,
                            mode="lines",
                            name="Hybrid 65/35 (Experimental)",
                            line={"color": "#6366F1", "width": 2.0, "dash": "dot"},
                        )
                    )
                if "SARIMA" in selected_models:
                    sar_slice = sarima_ci[sarima_ci["timestamp"] < end_cutoff]
                    fig.add_trace(
                        go.Scatter(
                            x=list(sar_slice["timestamp"]) + list(sar_slice["timestamp"][::-1]),
                            y=list(sar_slice["upper_95"].clip(lower=0)) + list(sar_slice["lower_95"].clip(lower=0)[::-1]),
                            fill="toself",
                            fillcolor="rgba(245, 158, 11, 0.14)",
                            line={"color": "rgba(255,255,255,0)"},
                            name="SARIMA 95% CI",
                            hoverinfo="skip",
                        )
                    )
                    fig.add_trace(
                        go.Scatter(
                            x=sar_slice["timestamp"],
                            y=sar_slice["predicted_cnt"].clip(lower=0),
                            mode="lines",
                            name="SARIMA",
                            line={"color": SAAS_PALETTE["amber"], "width": 2.0},
                        )
                    )

                apply_saas_chart_style(
                    fig,
                    title=f"Holdout Comparison ({min_d} — {days_range} Days)",
                    height=430,
                    x_title="Timestamp",
                    y_title="Bike Rentals / Hour",
                )
                st.plotly_chart(fig, width="stretch", theme=None)

    with tab2:
        with st.container(border=True):
            if not daily_perf.empty:
                melted = daily_perf.melt(
                    id_vars=["date", "actual_daily_demand"],
                    value_vars=["lightgbm_daily_mae", "seasonal_daily_mae", "sarima_daily_mae"],
                    var_name="Model",
                    value_name="Daily MAE",
                )
                melted["Model"] = melted["Model"].map(
                    {
                        "lightgbm_daily_mae": "LightGBM",
                        "seasonal_daily_mae": "Seasonal Average",
                        "sarima_daily_mae": "SARIMA",
                    }
                )
                fig_daily = px.line(
                    melted,
                    x="date",
                    y="Daily MAE",
                    color="Model",
                    color_discrete_map={
                        "LightGBM": SAAS_PALETTE["primary"],
                        "Seasonal Average": SAAS_PALETTE["teal"],
                        "SARIMA": SAAS_PALETTE["amber"],
                    },
                    markers=True,
                )
                apply_saas_chart_style(
                    fig_daily,
                    title="Daily MAE Trajectory Across Holdout Month",
                    height=400,
                    x_title="Date",
                    y_title="Mean Absolute Error (Rentals/Hr)",
                )
                st.plotly_chart(fig_daily, width="stretch", theme=None)

    with tab3:
        col_a, col_b = st.columns(2, gap="medium")
        with col_a:
            with st.container(border=True):
                st.subheader("Accuracy Metrics (Holdout Test)")
                if not test_comp.empty:
                    st.dataframe(round_numeric_columns(test_comp, 2), width="stretch", hide_index=True)
        with col_b:
            with st.container(border=True):
                st.subheader("Compute & Latency Profile")
                if not timing_comp.empty:
                    st.dataframe(round_numeric_columns(timing_comp, 3), width="stretch", hide_index=True)

        tuning_df = load_csv_safe(RESULTS_DIR / "hyperparameter_tuning.csv")
        if not tuning_df.empty:
            with st.container(border=True):
                st.subheader("LightGBM Hyperparameter Tuning Results")
                st.dataframe(round_numeric_columns(tuning_df, 3), width="stretch", hide_index=True)

    with tab4:
        with st.container(border=True):
            sar_preds = load_csv_safe(PREDICTIONS_DIR / "sarima_predictions.csv")
            if not lgb_preds.empty and not seas_preds.empty and not sar_preds.empty:
                st.subheader("Residual Error Distribution (Actual − Predicted)")
                st.caption("Centered near 0 indicates unbiased predictions; narrow spread indicates lower variance.")
                res_df = pd.concat(
                    [
                        pd.DataFrame({"Residual": lgb_preds["error"], "Model": "LightGBM"}),
                        pd.DataFrame({"Residual": seas_preds["error"], "Model": "Seasonal Average"}),
                        pd.DataFrame({"Residual": sar_preds["error"], "Model": "SARIMA"}),
                    ],
                    ignore_index=True,
                )
                fig_res = px.histogram(
                    res_df,
                    x="Residual",
                    color="Model",
                    barmode="overlay",
                    nbins=50,
                    opacity=0.55,
                    color_discrete_map={
                        "LightGBM": SAAS_PALETTE["primary"],
                        "Seasonal Average": SAAS_PALETTE["teal"],
                        "SARIMA": SAAS_PALETTE["amber"],
                    },
                )
                apply_saas_chart_style(
                    fig_res,
                    title="October Holdout Residual Distribution (672 Hours)",
                    height=380,
                    x_title="Residual (Actual - Predicted Rentals/Hr)",
                    y_title="Hour Count",
                )
                st.plotly_chart(fig_res, width="stretch", theme=None)

                lgb_tmp = lgb_preds.copy()
                lgb_tmp["timestamp"] = pd.to_datetime(lgb_tmp["timestamp"])
                lgb_tmp["Day Type"] = np.where(lgb_tmp["timestamp"].dt.day_of_week >= 5, "Weekend", "Weekday")
                daytype_summary = (
                    lgb_tmp.groupby("Day Type", as_index=False)
                    .agg(
                        hours=("absolute_error", "count"),
                        mean_error=("error", "mean"),
                        MAE=("absolute_error", "mean"),
                        RMSE=("error", lambda s: float(np.sqrt(np.mean(s ** 2)))),
                    )
                )
                st.dataframe(round_numeric_columns(daytype_summary, 2), width="stretch", hide_index=True)

    with tab5:
        with st.container(border=True):
            st.subheader("Reproducible Regime Benchmarks (Strictly Separate Evaluations)")
            render_insight_card(
                "Why These Regimes Are Kept Separate",
                "24-Hour Daily-Origin resets lag features to actual counts each midnight, whereas a 672-Hour Continuous Rollout feeds model predictions recursively across 4 consecutive weeks without ground-truth resets. Never compare numbers across different forecast horizons or reset regimes directly.",
                tone="indigo",
            )
            daily_sum, _, cont_sum, _ = get_regime_benchmarks()
            r1, r2 = st.columns(2, gap="medium")
            with r1:
                st.markdown("**Regime A: 24-Hour Daily-Origin Benchmark (Oct 1–28, 2012)**")
                st.dataframe(round_numeric_columns(daily_sum, 3), width="stretch", hide_index=True)
            with r2:
                st.markdown("**Regime B: Continuous 672-Hour Rollout Benchmark (Oct 1–28, 2012)**")
                st.dataframe(round_numeric_columns(cont_sum, 3), width="stretch", hide_index=True)
            st.caption(
                "Experimental Hybrid (65% Best LightGBM + 35% Seasonal Average) weight was selected out-of-sample on September 2012 validation."
            )


def render_historical_and_actuals_page() -> None:
    """Render Historical Data views and Enter Actuals SQLite workflow."""
    render_page_header(
        "Historical Data & Actuals Ledger",
        "Inspect original 2011–2012 bike-share observations, review past forecast runs, log actual counts, and reconcile accuracy.",
        badge_text="SQLite Persistence Active",
        badge_tone="indigo",
    )

    tab_orig, tab_past, tab_enter, tab_combined = st.tabs(
        ["Original Dataset", "Past Forecasts", "Enter Actuals", "Combined View"]
    )

    with tab_orig:
        with st.container(border=True):
            min_hist_date = full_df["timestamp"].min().date()
            max_hist_date = full_df["timestamp"].max().date()
            f1, f2, f3 = st.columns([1.15, 1.25, 1.0])
            with f1:
                seasons_sel = st.multiselect(
                    "Season",
                    ["Spring", "Summer", "Fall", "Winter"],
                    default=["Spring", "Summer", "Fall", "Winter"],
                )
            with f2:
                weather_sel = st.multiselect(
                    "Weather Condition",
                    list(WEATHER_LABELS.values()),
                    default=list(WEATHER_LABELS.values()),
                )
            with f3:
                hour_range = st.slider("Hour Range", 0, 23, (0, 23))

            d1, d2, _ = st.columns([1.0, 1.0, 1.4])
            with d1:
                start_d = st.date_input(
                    "Start Date",
                    value=min_hist_date,
                    min_value=min_hist_date,
                    max_value=max_hist_date,
                )
            with d2:
                end_d = st.date_input(
                    "End Date",
                    value=max_hist_date,
                    min_value=min_hist_date,
                    max_value=max_hist_date,
                )
            if start_d > end_d:
                start_d, end_d = end_d, start_d

            filtered = full_df[
                full_df["season_name"].isin(seasons_sel)
                & full_df["weather_name"].isin(weather_sel)
                & full_df["hr"].between(hour_range[0], hour_range[1])
                & (full_df["timestamp"].dt.date >= start_d)
                & (full_df["timestamp"].dt.date <= end_d)
            ]

            m1, m2, m3 = st.columns(3)
            m1.metric("Filtered Hours", f"{len(filtered):,}")
            m2.metric("Average Rentals", f"{filtered['cnt'].mean():,.1f}" if not filtered.empty else "0")
            m3.metric("Total Volume", f"{filtered['cnt'].sum():,.0f}" if not filtered.empty else "0")

            cols_show = ["timestamp", "season_name", "weather_name", "temp_c", "hum_pct", "casual", "registered", "cnt"]
            st.dataframe(round_numeric_columns(filtered[cols_show].tail(500), 2), width="stretch", hide_index=True, height=340)

    with tab_past:
        with st.container(border=True):
            saved_fc = load_saved_forecasts(DB_PATH)
            if saved_fc.empty:
                render_insight_card(
                    "No Saved Forecast Runs Yet",
                    "Generate a forecast on the Demand Forecast page to automatically log predictions here.",
                    tone="indigo",
                )
            else:
                runs = saved_fc[["run_id", "created_at", "model_name", "horizon_hours"]].drop_duplicates()
                selected_run = st.selectbox(
                    "Select Forecast Run",
                    runs["run_id"].tolist(),
                    format_func=lambda rid: (
                        f"{rid} — {runs.loc[runs['run_id'] == rid, 'model_name'].iloc[0]} "
                        f"({runs.loc[runs['run_id'] == rid, 'horizon_hours'].iloc[0]}h)"
                    ),
                )
                run_df = saved_fc[saved_fc["run_id"] == selected_run]
                st.dataframe(round_numeric_columns(run_df, 2), width="stretch", hide_index=True, height=340)

    with tab_enter:
        with st.container(border=True):
            st.subheader("Log Actual Hourly Demand")
            st.caption("Save observed hourly rentals to the local SQLite database for forecast reconciliation.")
            default_ts = history.index.max() + pd.Timedelta(hours=1)
            with st.form("enter_actuals_form"):
                a1, a2, a3 = st.columns(3)
                with a1:
                    obs_date = st.date_input("Observation Date", value=default_ts.date())
                with a2:
                    obs_hour = st.number_input("Hour (0–23)", min_value=0, max_value=23, value=int(default_ts.hour))
                with a3:
                    obs_cnt = st.number_input("Actual Bike Rentals", min_value=0, max_value=5000, value=120, step=5)

                b1, b2 = st.columns([1, 2])
                with b1:
                    obs_weather = st.selectbox(
                        "Observed Weather",
                        [1, 2, 3, 4],
                        format_func=lambda k: WEATHER_LABELS[k],
                    )
                with b2:
                    obs_notes = st.text_input("Operational Notes (optional)", placeholder="e.g., Commuter surge, street event")

                submitted = st.form_submit_button("Save Actual Observation", type="primary")
                if submitted:
                    obs_ts = pd.Timestamp(obs_date) + pd.Timedelta(hours=int(obs_hour))
                    save_actual_observation(DB_PATH, obs_ts, obs_cnt, obs_weather, obs_notes)
                    st.success(f"Saved actual demand ({obs_cnt:,} rentals) for {obs_ts.strftime('%Y-%m-%d %H:%M')}.")

            actuals_df = load_actual_observations(DB_PATH)
            if not actuals_df.empty:
                st.subheader("Recorded Actuals")
                st.dataframe(round_numeric_columns(actuals_df, 2), width="stretch", hide_index=True, height=240)
                del_col1, del_col2 = st.columns([2.5, 1])
                with del_col1:
                    del_ts = st.selectbox(
                        "Remove Recorded Actual",
                        actuals_df["timestamp"].tolist(),
                        format_func=lambda t: pd.Timestamp(t).strftime("%Y-%m-%d %H:%M"),
                    )
                with del_col2:
                    st.markdown("<div style='height:1.75rem'></div>", unsafe_allow_html=True)
                    if st.button("Delete Selected Actual", type="secondary", width="stretch"):
                        delete_actual_observation(DB_PATH, del_ts)
                        st.rerun()

    with tab_combined:
        with st.container(border=True):
            saved_fc = load_saved_forecasts(DB_PATH)
            actuals_df = load_actual_observations(DB_PATH)

            hist_tail = history.tail(72).reset_index().rename(columns={"cnt": "historical_actual_cnt"})
            combined = hist_tail.copy()

            selected_fc = pd.DataFrame()
            if not saved_fc.empty:
                runs = saved_fc[["run_id", "created_at", "model_name", "horizon_hours"]].drop_duplicates()
                chosen_run_id = st.selectbox(
                    "Forecast Run to Reconcile",
                    runs["run_id"].tolist(),
                    key="combined_run_select",
                    format_func=lambda rid: (
                        f"{rid} — {runs.loc[runs['run_id'] == rid, 'model_name'].iloc[0]} "
                        f"({runs.loc[runs['run_id'] == rid, 'horizon_hours'].iloc[0]}h)"
                    ),
                )
                selected_fc = saved_fc[saved_fc["run_id"] == chosen_run_id][
                    ["timestamp", "predicted_cnt", "lower_95", "upper_95", "model_name"]
                ]
                combined = pd.merge(
                    combined,
                    selected_fc[["timestamp", "predicted_cnt", "model_name"]],
                    on="timestamp",
                    how="outer",
                )

            if not actuals_df.empty:
                combined = pd.merge(
                    combined,
                    actuals_df[["timestamp", "actual_cnt"]].rename(columns={"actual_cnt": "logged_actual_cnt"}),
                    on="timestamp",
                    how="outer",
                )

            combined = combined.sort_values("timestamp").reset_index(drop=True)

            if "predicted_cnt" in combined.columns and "logged_actual_cnt" in combined.columns:
                overlap = combined.dropna(subset=["predicted_cnt", "logged_actual_cnt"])
                if not overlap.empty:
                    metrics = compute_regression_metrics(
                        overlap["logged_actual_cnt"].values, overlap["predicted_cnt"].values
                    )
                    c1, c2, c3 = st.columns(3)
                    c1.metric("Matched Hours", f"{len(overlap)}")
                    c2.metric("Live MAE", f"{metrics['MAE']:.2f}")
                    c3.metric("Live RMSE", f"{metrics['RMSE']:.2f}")

            if not selected_fc.empty or not actuals_df.empty:
                fig_rec = go.Figure()
                fig_rec.add_trace(
                    go.Scatter(
                        x=hist_tail["timestamp"],
                        y=hist_tail["historical_actual_cnt"],
                        mode="lines",
                        name="Historical Tail (72h)",
                        line={"color": "#94A3B8", "width": 1.8, "dash": "dot"},
                    )
                )
                if not selected_fc.empty:
                    if selected_fc["lower_95"].notna().all() and selected_fc["upper_95"].notna().all():
                        fig_rec.add_trace(
                            go.Scatter(
                                x=list(selected_fc["timestamp"]) + list(selected_fc["timestamp"][::-1]),
                                y=list(selected_fc["upper_95"]) + list(selected_fc["lower_95"][::-1]),
                                fill="toself",
                                fillcolor="rgba(37, 99, 235, 0.12)",
                                line={"color": "rgba(255,255,255,0)"},
                                hoverinfo="skip",
                                name="Prediction Band",
                            )
                        )
                    fig_rec.add_trace(
                        go.Scatter(
                            x=selected_fc["timestamp"],
                            y=selected_fc["predicted_cnt"],
                            mode="lines",
                            name=f"Forecast ({selected_fc['model_name'].iloc[0]})",
                            line={"color": SAAS_PALETTE["primary"], "width": 2.4},
                        )
                    )
                if not actuals_df.empty:
                    fig_rec.add_trace(
                        go.Scatter(
                            x=actuals_df["timestamp"],
                            y=actuals_df["actual_cnt"],
                            mode="markers+lines",
                            name="Logged Actuals",
                            marker={"size": 7, "color": SAAS_PALETTE["emerald"]},
                            line={"color": SAAS_PALETTE["emerald"], "width": 2.0},
                        )
                    )
                apply_saas_chart_style(
                    fig_rec,
                    title="Forecast vs. Logged Actuals Reconciliation",
                    height=340,
                    x_title="Timestamp",
                    y_title="Bike Rentals / Hour",
                )
                st.plotly_chart(fig_rec, width="stretch", theme=None)

            rounded_combined = round_numeric_columns(combined, 2)
            st.dataframe(rounded_combined, width="stretch", hide_index=True, height=340)
            st.download_button(
                "Export Combined Dataset CSV",
                data=rounded_combined.to_csv(index=False).encode("utf-8"),
                file_name="combined_bike_demand.csv",
                mime="text/csv",
            )


def render_analytics_page() -> None:
    """Render Error Analysis, Peak-Hour Insights, and Weather Sensitivity Analytics."""
    render_page_header(
        "Analytics & Error Diagnostics",
        "Hourly error distribution, peak-demand stress testing, weather sensitivity, and operational takeaways.",
        badge_text="Diagnostic Suite",
        badge_tone="teal",
    )

    hourly_err = load_csv_safe(RESULTS_DIR / "lightgbm_hourly_error_analysis.csv")
    period_err = load_csv_safe(RESULTS_DIR / "lightgbm_time_period_error_analysis.csv")
    demand_lvl = load_csv_safe(RESULTS_DIR / "lightgbm_demand_level_performance.csv")
    weather_sum = load_csv_safe(RESULTS_DIR / "october_weather_situation_summary.csv")
    weather_corr = load_csv_safe(RESULTS_DIR / "october_weather_demand_correlations.csv")
    sensitivity = load_csv_safe(RESULTS_DIR / "lightgbm_historical_sensitivity.csv")
    extreme_err = load_csv_safe(RESULTS_DIR / "lightgbm_extreme_forecast_errors.csv")

    if not hourly_err.empty:
        best_hr = hourly_err.sort_values("MAE").iloc[0]
        worst_hr = hourly_err.sort_values("MAE", ascending=False).iloc[0]
        k1, k2, k3 = st.columns(3)
        with k1:
            render_kpi_card("Most Accurate Hour", f"{int(best_hr['hour']):02d}:00", f"Hourly MAE: {best_hr['MAE']:.1f} rentals", "emerald")
        with k2:
            render_kpi_card("Highest Variance Hour", f"{int(worst_hr['hour']):02d}:00", f"Hourly MAE: {worst_hr['MAE']:.1f} rentals", "rose")
        with k3:
            if not weather_sum.empty:
                clear_avg = weather_sum.loc[weather_sum["weather_situation"] == 1, "average_daily_demand"].iloc[0]
                render_kpi_card("Clear Weather Avg", f"{clear_avg:,.0f}", "Daily rentals on clear days", "indigo")

    st.markdown("<div style='height:0.85rem'></div>", unsafe_allow_html=True)

    c_left, c_right = st.columns(2, gap="medium")
    with c_left:
        with st.container(border=True):
            if not hourly_err.empty:
                fig_h = px.bar(
                    hourly_err,
                    x="hour",
                    y="MAE",
                    color="MAE",
                    color_continuous_scale=["#99F6E4", "#0D9488", "#2563EB", "#F43F5E"],
                )
                fig_h.update_layout(coloraxis_showscale=False)
                apply_saas_chart_style(
                    fig_h,
                    title="Forecast MAE by Hour of Day",
                    height=360,
                    x_title="Hour (0–23)",
                    y_title="Mean Absolute Error",
                    show_legend=False,
                )
                st.plotly_chart(fig_h, width="stretch", theme=None)

    with c_right:
        with st.container(border=True):
            if not period_err.empty:
                fig_p = px.bar(
                    period_err.sort_values("MAE"),
                    x="MAE",
                    y="time_period",
                    orientation="h",
                    color_discrete_sequence=[SAAS_PALETTE["primary"]],
                )
                apply_saas_chart_style(
                    fig_p,
                    title="Error by Time-of-Day Segment",
                    height=360,
                    x_title="Mean Absolute Error",
                    y_title="Period",
                    show_legend=False,
                )
                st.plotly_chart(fig_p, width="stretch", theme=None)

    w_left, w_right = st.columns(2, gap="medium")
    with w_left:
        with st.container(border=True):
            st.subheader("Weather Impact on Daily Demand")
            if not weather_sum.empty:
                fig_w = px.bar(
                    weather_sum,
                    x="weather_description",
                    y="average_daily_demand",
                    color_discrete_sequence=[SAAS_PALETTE["teal"]],
                )
                apply_saas_chart_style(
                    fig_w,
                    title="Average Daily Rentals by Weather Regime",
                    height=330,
                    x_title="Weather Category",
                    y_title="Avg Daily Rentals",
                    show_legend=False,
                )
                st.plotly_chart(fig_w, width="stretch", theme=None)
            if not weather_corr.empty:
                weather_corr.columns = ["Weather Metric", "Correlation with Daily Demand"]
                st.dataframe(weather_corr.round(3), width="stretch", hide_index=True)

    with w_right:
        with st.container(border=True):
            st.subheader("Demand Tier & Perturbation Sensitivity")
            if not demand_lvl.empty:
                st.dataframe(demand_lvl.round(2), width="stretch", hide_index=True)
            if not sensitivity.empty:
                st.caption("Model sensitivity when historical lag/rolling features shift by ±10%:")
                st.dataframe(sensitivity.round(2), width="stretch", hide_index=True)

    if not extreme_err.empty:
        with st.container(border=True):
            st.subheader("Top Extreme Error Events (Diagnostic Log)")
            st.dataframe(round_numeric_columns(extreme_err.head(15), 2), width="stretch", hide_index=True)
            render_insight_card(
                "Peak-Hour & Weather Shock Insight",
                "Largest forecast misses occur during morning (08:00) and evening (17:00–18:00) commuter peaks on rainy or holiday-adjacent days when sudden weather shifts override recent 1-hour momentum.",
                tone="amber",
            )

    with st.container(border=True):
        st.subheader("Hour × Weekday Demand Heatmap (2011–2012)")
        st.caption("Average hourly rentals across all 7 days of the week and 24 hours of the day.")
        day_order = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
        heat_pivot = (
            full_df.pivot_table(index="weekday_name", columns="hr", values="cnt", aggfunc="mean")
            .reindex(day_order)
        )
        fig_hm = px.imshow(
            heat_pivot,
            color_continuous_scale=["#F8FAFC", "#99F6E4", "#0D9488", "#2563EB", "#1E3A8A"],
            aspect="auto",
            labels={"x": "Hour of Day", "y": "Day of Week", "color": "Avg Rentals"},
        )
        apply_saas_chart_style(
            fig_hm,
            title="",
            height=320,
            x_title="Hour of Day (0–23)",
            y_title="",
            show_legend=False,
        )
        st.plotly_chart(fig_hm, width="stretch", theme=None)

    with st.container(border=True):
        anom_c1, anom_c2 = st.columns([2.2, 1.0])
        with anom_c1:
            st.subheader("Statistical Demand Anomaly Detection")
            st.caption(
                "Flags hours whose demand deviates significantly from same-hour & day-type (weekday vs. weekend) norms."
            )
        with anom_c2:
            z_thresh = st.slider("Z-Score Threshold (|z| ≥)", min_value=2.5, max_value=4.5, value=3.0, step=0.25)

        anomalies = get_demand_anomalies(z_thresh)
        if anomalies.empty:
            st.info("No hourly observations exceed the selected z-score threshold.")
        else:
            surges = int((anomalies["anomaly_direction"] == "Unusually High Surge").sum())
            drops = int((anomalies["anomaly_direction"] == "Unusually Low Drop").sum())
            a1, a2, a3 = st.columns(3)
            a1.metric("Flagged Anomalous Hours", f"{len(anomalies):,}")
            a2.metric("High-Demand Surges", f"{surges:,}")
            a3.metric("Sharp Demand Drops", f"{drops:,}")

            fig_anom = px.scatter(
                anomalies.head(150),
                x="timestamp",
                y="cnt",
                color="anomaly_direction",
                size=anomalies.head(150)["z_score"].abs(),
                hover_data=["weather_name", "expected_mean", "z_score"],
                color_discrete_map={
                    "Unusually High Surge": SAAS_PALETTE["emerald"],
                    "Unusually Low Drop": SAAS_PALETTE["rose"],
                },
            )
            apply_saas_chart_style(
                fig_anom,
                title=f"Top Flagged Demand Anomalies (|z| ≥ {z_thresh:.2f})",
                height=340,
                x_title="Timestamp",
                y_title="Observed Rentals / Hour",
                show_legend=True,
            )
            st.plotly_chart(fig_anom, width="stretch", theme=None)
            anom_cols = [
                "timestamp",
                "weekday_name",
                "weather_name",
                "cnt",
                "expected_mean",
                "deviation_cnt",
                "z_score",
                "anomaly_direction",
            ]
            st.dataframe(round_numeric_columns(anomalies[anom_cols].head(25), 2), width="stretch", hide_index=True)


def render_explainability_page() -> None:
    """Render Explainable AI (Global & Local SHAP) with natural-language explanations."""
    render_page_header(
        "Explainable AI — SHAP Intelligence",
        "Transparent global feature attribution and plain-English local drivers explaining why the LightGBM model raises or lowers forecasts.",
        badge_text="SHAP TreeExplainer",
        badge_tone="indigo",
    )

    shap_df = load_csv_safe(SHAP_PATH)
    if not shap_df.empty:
        top_feat = shap_df.sort_values("mean_abs_shap", ascending=False).iloc[0]
        second_feat = shap_df.sort_values("mean_abs_shap", ascending=False).iloc[1]
        k1, k2, k3 = st.columns(3)
        with k1:
            render_kpi_card("#1 Global Driver", str(top_feat["feature"]), f"Mean |SHAP|: {top_feat['mean_abs_shap']:.2f} rentals", "indigo")
        with k2:
            render_kpi_card("#2 Global Driver", str(second_feat["feature"]), f"Mean |SHAP|: {second_feat['mean_abs_shap']:.2f} rentals", "teal")
        with k3:
            render_kpi_card("Explained Features", str(len(shap_df)), "Full 15-feature attribution", "emerald")

    st.markdown("<div style='height:0.85rem'></div>", unsafe_allow_html=True)

    tab_global, tab_local, tab_dep = st.tabs(
        ["Global Feature Importance", "Local Prediction Explorer", "Feature Dependence (October)"]
    )

    with tab_global:
        if not shap_df.empty:
            col_chart, col_text = st.columns([1.6, 1.0], gap="medium")
            with col_chart:
                with st.container(border=True):
                    sorted_shap = shap_df.sort_values("mean_abs_shap", ascending=True)
                    fig = px.bar(
                        sorted_shap,
                        x="mean_abs_shap",
                        y="feature",
                        orientation="h",
                        color="mean_abs_shap",
                        color_continuous_scale=["#99F6E4", "#0D9488", "#2563EB"],
                        labels={"mean_abs_shap": "Mean |SHAP| Impact (Rentals)", "feature": "Feature"},
                    )
                    fig.update_layout(coloraxis_showscale=False)
                    apply_saas_chart_style(
                        fig,
                        title="Global Mean Absolute SHAP Feature Importance",
                        height=460,
                        x_title="Mean Absolute SHAP Impact (Rentals / Hr)",
                        y_title="Input Feature",
                        show_legend=False,
                    )
                    st.plotly_chart(fig, width="stretch", theme=None)

            with col_text:
                with st.container(border=True):
                    st.subheader("What Drives Demand Overall?")
                    render_insight_card(
                        "1. Immediate Demand Momentum (lag_1)",
                        "The prior hour's rental count is by far the strongest signal (±160 rentals average impact), capturing real-time weather and commuter flow.",
                        tone="indigo",
                    )
                    render_insight_card(
                        "2. Weekly Rhythm (lag_168 & lag_336)",
                        "Demand at the exact same hour 1 week and 2 weeks ago anchors weekday vs. weekend ridership patterns.",
                        tone="teal",
                    )
                    render_insight_card(
                        "3. Time-of-Day Cyclicality (hour, hour_cos, hour_sin)",
                        "Cyclical clock encodings capture sharp morning (08:00) and evening (17:00–18:00) rush-hour peaks smoothly.",
                        tone="emerald",
                    )
                    st.dataframe(shap_df.round(3), width="stretch", hide_index=True, height=200)
        else:
            st.warning("SHAP feature importance file was not found in the explainability directory.")

    with tab_local:
        with st.container(border=True):
            modes = ["Holdout Hour Explorer (October)", "Sample Individual Explanation"]
            has_live = (
                "forecast_features" in st.session_state
                and isinstance(st.session_state["forecast_features"], pd.DataFrame)
                and not st.session_state["forecast_features"].empty
            )
            if has_live:
                modes.insert(0, "Live Forecast Hour (Latest Run)")

            local_mode = st.radio("Explanation Source", modes, horizontal=True)

            if local_mode == "Live Forecast Hour (Latest Run)":
                feats_df = st.session_state["forecast_features"]
                preds_df = st.session_state["predictions"]
                chosen_ts = st.selectbox(
                    "Select Forecasted Timestamp",
                    feats_df.index.tolist(),
                    format_func=lambda t: pd.Timestamp(t).strftime("%Y-%m-%d %H:%M"),
                )
                row_x = feats_df.loc[[chosen_ts]]
                pred_val = float(preds_df.loc[chosen_ts, "predicted_cnt"])
                base_val, exp_df = compute_live_shap_explanation(model, row_x)
                subtitle = f"Live prediction at {pd.Timestamp(chosen_ts).strftime('%Y-%m-%d %H:%M')}: {pred_val:,.1f} rentals"

            elif local_mode == "Holdout Hour Explorer (October)":
                oct_exp = load_csv_safe(RESULTS_DIR / "october_lightgbm_explanations.csv")
                oct_full = load_csv_safe(RESULTS_DIR / "october_lightgbm_full_shap_values.csv")
                if oct_exp.empty or oct_full.empty:
                    st.warning("October SHAP explanation artifacts were not found.")
                    return
                ts_list = oct_exp["timestamp"].tolist()
                chosen_str = st.selectbox("Select Holdout Hour", ts_list, index=8)
                meta_row = oct_exp[oct_exp["timestamp"] == chosen_str].iloc[0]
                shap_row = oct_full[oct_full["timestamp"] == chosen_str].iloc[0]
                base_val = float(meta_row["shap_base_value"])
                pred_val = float(meta_row["predicted_cnt"])
                actual_val = float(meta_row["actual_cnt"])
                reconstructed_vals = reconstruct_october_holdout_features(
                    history, model, feature_cols, pd.Timestamp(chosen_str)
                )
                subtitle = (
                    f"Holdout {chosen_str} — Predicted: {pred_val:,.1f} | Actual: {actual_val:,.0f} "
                    f"(Error: {meta_row['error']:+.1f})"
                )
                rows = []
                for col in feature_cols:
                    sval = float(shap_row[col])
                    fval = float(reconstructed_vals[col]) if col in reconstructed_vals.index else np.nan
                    rows.append(
                        {
                            "feature": col,
                            "feature_value": fval,
                            "shap_contribution": sval,
                            "impact": "Increases demand" if sval >= 0 else "Decreases demand",
                        }
                    )
                exp_df = pd.DataFrame(rows).reindex(
                    pd.Series([abs(r["shap_contribution"]) for r in rows]).sort_values(ascending=False).index
                )
            else:
                exp_df = load_csv_safe(INDIVIDUAL_SHAP_PATH)
                if exp_df.empty:
                    st.warning("Individual explanation file not found.")
                    return
                base_val = 179.57
                pred_val = float(exp_df["shap_contribution"].sum()) + base_val
                subtitle = "Reference single-hour local attribution breakdown (2012-09-03 00:00)"

            st.caption(subtitle)
            top_local = exp_df.head(12).iloc[::-1]
            colors = [
                SAAS_PALETTE["emerald"] if v >= 0 else SAAS_PALETTE["rose"]
                for v in top_local["shap_contribution"]
            ]
            c_bar, c_wf = st.columns(2, gap="medium")
            with c_bar:
                fig_loc = go.Figure(
                    go.Bar(
                        x=top_local["shap_contribution"],
                        y=top_local["feature"],
                        orientation="h",
                        marker_color=colors,
                    )
                )
                apply_saas_chart_style(
                    fig_loc,
                    title="Local SHAP Feature Contributions",
                    height=410,
                    x_title="SHAP Contribution (Rentals)",
                    y_title="Feature",
                    show_legend=False,
                )
                st.plotly_chart(fig_loc, width="stretch", theme=None)

            with c_wf:
                top_wf = exp_df.head(8)
                other_sum = float(exp_df.iloc[8:]["shap_contribution"].sum()) if len(exp_df) > 8 else 0.0
                wf_labels = ["Base Value"] + top_wf["feature"].tolist()
                wf_measures = ["absolute"] + ["relative"] * len(top_wf)
                wf_values = [float(base_val)] + top_wf["shap_contribution"].astype(float).tolist()
                if len(exp_df) > 8:
                    wf_labels.append("Other Features")
                    wf_measures.append("relative")
                    wf_values.append(other_sum)
                wf_labels.append("Prediction")
                wf_measures.append("total")
                wf_values.append(0.0)

                fig_wf = go.Figure(
                    go.Waterfall(
                        orientation="v",
                        measure=wf_measures,
                        x=wf_labels,
                        y=wf_values,
                        increasing={"marker": {"color": SAAS_PALETTE["emerald"]}},
                        decreasing={"marker": {"color": SAAS_PALETTE["rose"]}},
                        totals={"marker": {"color": SAAS_PALETTE["primary"]}},
                    )
                )
                apply_saas_chart_style(
                    fig_wf,
                    title="Cumulative SHAP Waterfall (Baseline → Prediction)",
                    height=410,
                    x_title="",
                    y_title="Predicted Rentals / Hr",
                    show_legend=False,
                )
                st.plotly_chart(fig_wf, width="stretch", theme=None)

            st.subheader("Plain-English Explanation for Decision Makers")
            for card in generate_plain_english_shap_summary(exp_df, pred_val, base_val):
                render_insight_card(card["title"], card["body"], tone=card["tone"])

            st.dataframe(round_numeric_columns(exp_df, 3), width="stretch", hide_index=True, height=260)

    with tab_dep:
        with st.container(border=True):
            oct_exp = load_csv_safe(RESULTS_DIR / "october_lightgbm_explanations.csv")
            oct_full = load_csv_safe(RESULTS_DIR / "october_lightgbm_full_shap_values.csv")
            if not oct_exp.empty and not oct_full.empty:
                st.subheader("lag_1 Momentum vs. SHAP Impact Across October Holdout (672 Hours)")
                st.caption(
                    "Shows how prior-hour demand (`lag_1`) drives positive or negative SHAP shifts relative to the 179.6 training baseline."
                )
                lag1_vals = []
                for _, r in oct_exp.iterrows():
                    if r["positive_1_feature"] == "lag_1":
                        lag1_vals.append(r["positive_1_value"])
                    elif r["negative_1_feature"] == "lag_1":
                        lag1_vals.append(r["negative_1_value"])
                    elif r["positive_2_feature"] == "lag_1":
                        lag1_vals.append(r["positive_2_value"])
                    elif r["negative_2_feature"] == "lag_1":
                        lag1_vals.append(r["negative_2_value"])
                    elif r["positive_3_feature"] == "lag_1":
                        lag1_vals.append(r["positive_3_value"])
                    elif r["negative_3_feature"] == "lag_1":
                        lag1_vals.append(r["negative_3_value"])
                    else:
                        lag1_vals.append(np.nan)
                dep_df = pd.DataFrame(
                    {
                        "timestamp": oct_exp["timestamp"],
                        "lag_1_value": lag1_vals,
                        "lag_1_shap": oct_full["lag_1"],
                        "predicted_cnt": oct_exp["predicted_cnt"],
                    }
                ).dropna()
                fig_dep = px.scatter(
                    dep_df,
                    x="lag_1_value",
                    y="lag_1_shap",
                    color="predicted_cnt",
                    color_continuous_scale=["#99F6E4", "#0D9488", "#2563EB"],
                    hover_data=["timestamp", "predicted_cnt"],
                )
                apply_saas_chart_style(
                    fig_dep,
                    title="SHAP Dependence Plot: lag_1 Value vs. SHAP Contribution",
                    height=400,
                    x_title="Previous Hour Rentals (lag_1)",
                    y_title="lag_1 SHAP Contribution (Rentals/Hr)",
                    show_legend=False,
                )
                st.plotly_chart(fig_dep, width="stretch", theme=None)


def main() -> None:
    """Main application router."""
    page = render_sidebar()

    if page == "Overview":
        render_overview_page()
    elif page == "Demand Forecast":
        render_forecast_page()
    elif page == "Model Comparison":
        render_model_comparison_page()
    elif page == "Historical Data & Actuals":
        render_historical_and_actuals_page()
    elif page == "Analytics & Insights":
        render_analytics_page()
    elif page == "Explainable AI":
        render_explainability_page()


if __name__ == "__main__":
    main()
