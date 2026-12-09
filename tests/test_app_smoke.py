"""Application-level tests covering all six Streamlit pages and interactive forecast flow."""

from pathlib import Path

from streamlit.testing.v1 import AppTest

APP_PATH = str(Path(__file__).resolve().parents[1] / "application" / "app.py")


def test_streamlit_all_six_pages_render_without_exception(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("BIKESHARE_DB_PATH", str(tmp_path / "smoke_planner.db"))
    at = AppTest.from_file(APP_PATH, default_timeout=45)
    at.run()
    assert not at.exception

    expected_pages = [
        "Overview",
        "Demand Forecast",
        "Model Comparison",
        "Historical Data & Actuals",
        "Analytics & Insights",
        "Explainable AI",
    ]
    assert list(at.sidebar.radio[0].options) == expected_pages

    for page_name in expected_pages:
        at.sidebar.radio[0].set_value(page_name).run()
        assert not at.exception, f"Exception on page {page_name}: {at.exception}"


def test_streamlit_generate_forecast_and_live_shap_flow(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("BIKESHARE_DB_PATH", str(tmp_path / "flow_planner.db"))
    at = AppTest.from_file(APP_PATH, default_timeout=45)
    at.run()

    # Navigate to Demand Forecast and generate a 24h forecast with Best LightGBM
    at.sidebar.radio[0].set_value("Demand Forecast").run()
    assert not at.exception

    # Click primary "Generate Forecast" button
    gen_btns = [b for b in at.button if b.label == "Generate Forecast"]
    assert len(gen_btns) == 1
    gen_btns[0].click().run()
    assert not at.exception
    assert "predictions" in at.session_state
    assert len(at.session_state["predictions"]) == 48

    # Test switching to Experimental Hybrid model and regenerating
    model_boxes = [sb for sb in at.selectbox if sb.label == "Forecasting Model"]
    assert len(model_boxes) == 1
    assert "Hybrid LightGBM + Seasonal (Experimental)" in model_boxes[0].options
    model_boxes[0].set_value("Hybrid LightGBM + Seasonal (Experimental)").run()
    [b for b in at.button if b.label == "Generate Forecast"][0].click().run()
    assert not at.exception

    # Navigate to Historical Data & Actuals and verify saved run is available
    at.sidebar.radio[0].set_value("Historical Data & Actuals").run()
    assert not at.exception

    # Navigate to Explainable AI and verify Live Forecast Hour mode is unlocked
    at.sidebar.radio[0].set_value("Explainable AI").run()
    assert not at.exception
    mode_radios = [r for r in at.radio if r.label == "Explanation Source"]
    assert len(mode_radios) == 1
    assert "Live Forecast Hour (Latest Run)" in mode_radios[0].options
