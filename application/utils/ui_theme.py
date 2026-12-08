"""Modern Enterprise SaaS Analytics theme, CSS, and chart styling helpers."""

import html
import plotly.graph_objects as go
import streamlit as st

SAAS_PALETTE = {
    "bg": "#F8FAFC",
    "surface": "#FFFFFF",
    "surface_muted": "#F1F5F9",
    "border": "#E2E8F0",
    "border_strong": "#CBD5E1",
    "text": "#0F172A",
    "text_muted": "#475569",
    "text_subtle": "#64748B",
    "primary": "#2563EB",
    "primary_dark": "#1D4ED8",
    "primary_soft": "#EFF6FF",
    "teal": "#0D9488",
    "teal_soft": "#F0FDFA",
    "emerald": "#10B981",
    "emerald_soft": "#ECFDF5",
    "amber": "#F59E0B",
    "amber_soft": "#FFFBEB",
    "rose": "#F43F5E",
    "rose_soft": "#FFF1F2",
    "indigo_soft": "#EEF2FF",
}

CHART_COLORWAY = [
    "#2563EB",  # Primary Indigo/Blue
    "#0D9488",  # Secondary Teal
    "#6366F1",  # Soft Indigo
    "#10B981",  # Emerald
    "#F59E0B",  # Amber
    "#F43F5E",  # Rose
    "#64748B",  # Slate
]


def inject_saas_theme() -> None:
    """Inject Modern Enterprise SaaS global CSS into the Streamlit app."""
    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=Plus+Jakarta+Sans:wght@600;700&display=swap');

        :root {
            --bg-app: #F8FAFC;
            --bg-card: #FFFFFF;
            --border-subtle: #E2E8F0;
            --border-strong: #CBD5E1;
            --text-primary: #0F172A;
            --text-secondary: #475569;
            --text-muted: #64748B;
            --accent-primary: #2563EB;
            --accent-primary-hover: #1D4ED8;
            --accent-teal: #0D9488;
            --shadow-card: 0 1px 3px rgba(15, 23, 42, 0.06), 0 1px 2px rgba(15, 23, 42, 0.04);
            --shadow-card-hover: 0 4px 12px rgba(15, 23, 42, 0.07), 0 2px 4px rgba(15, 23, 42, 0.04);
        }

        html, body, [class*="css"], .stApp {
            font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
            color: var(--text-primary);
            background-color: var(--bg-app);
            font-variant-numeric: tabular-nums;
        }

        .stApp {
            background-color: var(--bg-app);
        }

        .block-container {
            padding-top: 1.75rem;
            padding-bottom: 3rem;
            max-width: 1360px;
        }

        h1, h2, h3, h4 {
            font-family: 'Plus Jakarta Sans', 'Inter', sans-serif;
            color: var(--text-primary);
            letter-spacing: -0.02em;
        }

        /* Sidebar Styling */
        section[data-testid="stSidebar"] {
            background-color: #FFFFFF;
            border-right: 1px solid #E2E8F0;
        }

        section[data-testid="stSidebar"] .block-container {
            padding-top: 1.25rem;
        }

        /* Sidebar Radio Navigation Pills */
        section[data-testid="stSidebar"] div[role="radiogroup"] {
            gap: 0.35rem;
        }

        section[data-testid="stSidebar"] div[role="radiogroup"] > label {
            background-color: transparent;
            border: 1px solid transparent;
            border-radius: 10px;
            padding: 0.55rem 0.85rem;
            margin: 0;
            transition: all 0.16s ease;
            cursor: pointer;
        }

        section[data-testid="stSidebar"] div[role="radiogroup"] > label:hover {
            background-color: #F1F5F9;
            border-color: #E2E8F0;
        }

        section[data-testid="stSidebar"] div[role="radiogroup"] > label:has(input:checked) {
            background-color: #EFF6FF;
            border-color: #BFDBFE;
            color: #1D4ED8;
            font-weight: 600;
        }

        /* Elevated Card Containers */
        div[data-testid="stVerticalBlockBorderWrapper"] {
            background-color: #FFFFFF;
            border: 1px solid #E2E8F0 !important;
            border-radius: 12px !important;
            box-shadow: var(--shadow-card);
        }

        /* Native st.metric polish */
        div[data-testid="stMetric"] {
            background-color: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-radius: 12px;
            padding: 1rem 1.15rem;
            box-shadow: var(--shadow-card);
            transition: box-shadow 0.18s ease, transform 0.18s ease;
        }

        div[data-testid="stMetric"]:hover {
            box-shadow: var(--shadow-card-hover);
        }

        div[data-testid="stMetric"] label {
            color: #64748B !important;
            font-size: 0.78rem !important;
            font-weight: 600 !important;
            text-transform: uppercase;
            letter-spacing: 0.04em;
        }

        div[data-testid="stMetric"] [data-testid="stMetricValue"] {
            color: #0F172A !important;
            font-weight: 700 !important;
            font-variant-numeric: tabular-nums;
        }

        /* Buttons */
        .stButton > button,
        .stDownloadButton > button,
        .stFormSubmitButton > button {
            border-radius: 10px !important;
            font-weight: 600 !important;
            font-size: 0.88rem !important;
            padding: 0.55rem 1.15rem !important;
            transition: all 0.18s ease !important;
            box-shadow: 0 1px 2px rgba(15, 23, 42, 0.05) !important;
        }

        .stButton > button[kind="primary"],
        .stFormSubmitButton > button[kind="primary"] {
            background-color: #2563EB !important;
            border: 1px solid #2563EB !important;
            color: #FFFFFF !important;
        }

        .stButton > button[kind="primary"]:hover,
        .stFormSubmitButton > button[kind="primary"]:hover {
            background-color: #1D4ED8 !important;
            border-color: #1D4ED8 !important;
            box-shadow: 0 4px 10px rgba(37, 99, 235, 0.22) !important;
            transform: translateY(-1px);
        }

        .stButton > button[kind="secondary"],
        .stDownloadButton > button {
            background-color: #FFFFFF !important;
            border: 1px solid #CBD5E1 !important;
            color: #0F172A !important;
        }

        .stButton > button[kind="secondary"]:hover,
        .stDownloadButton > button:hover {
            background-color: #F8FAFC !important;
            border-color: #2563EB !important;
            color: #2563EB !important;
        }

        /* Inputs, Selects, Sliders */
        div[data-baseweb="select"] > div,
        div[data-baseweb="input"] > div,
        div[data-baseweb="base-input"] > input,
        .stNumberInput input,
        .stTextInput input,
        .stDateInput input {
            border-radius: 10px !important;
            border-color: #E2E8F0 !important;
            background-color: #FFFFFF !important;
        }

        /* Tabs */
        .stTabs [data-baseweb="tab-list"] {
            gap: 0.4rem;
            background-color: #F1F5F9;
            padding: 0.3rem;
            border-radius: 12px;
            border: 1px solid #E2E8F0;
        }

        .stTabs [data-baseweb="tab"] {
            border-radius: 9px;
            padding: 0.45rem 1rem;
            color: #475569;
            font-weight: 500;
            border: none !important;
        }

        .stTabs [aria-selected="true"] {
            background-color: #FFFFFF !important;
            color: #2563EB !important;
            font-weight: 600 !important;
            box-shadow: 0 1px 2px rgba(15, 23, 42, 0.06);
        }

        .stTabs [data-baseweb="tab-highlight"] {
            display: none;
        }

        /* Alerts / Info / Warning */
        div[data-testid="stAlert"] {
            border-radius: 12px !important;
            border: 1px solid #E2E8F0 !important;
            box-shadow: var(--shadow-card);
        }

        /* Dataframes & Tables */
        div[data-testid="stDataFrame"],
        div[data-testid="stTable"] {
            background-color: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-radius: 12px;
            overflow: hidden;
            box-shadow: var(--shadow-card);
        }

        /* Expanders */
        details[data-testid="stExpander"] {
            background-color: #FFFFFF;
            border: 1px solid #E2E8F0 !important;
            border-radius: 12px !important;
            box-shadow: var(--shadow-card);
        }

        /* Custom SaaS Components */
        .saas-page-header {
            background: linear-gradient(135deg, #FFFFFF 0%, #F8FAFC 100%);
            border: 1px solid #E2E8F0;
            border-radius: 14px;
            padding: 1.35rem 1.5rem;
            margin-bottom: 1.25rem;
            box-shadow: var(--shadow-card);
            display: flex;
            justify-content: space-between;
            align-items: center;
            flex-wrap: wrap;
            gap: 1rem;
        }

        .saas-page-title {
            font-family: 'Plus Jakarta Sans', 'Inter', sans-serif;
            font-size: 1.5rem;
            font-weight: 700;
            color: #0F172A;
            margin: 0;
            line-height: 1.25;
        }

        .saas-page-subtitle {
            color: #475569;
            font-size: 0.92rem;
            margin: 0.3rem 0 0 0;
        }

        .saas-badge {
            display: inline-flex;
            align-items: center;
            gap: 0.35rem;
            padding: 0.3rem 0.75rem;
            border-radius: 999px;
            font-size: 0.78rem;
            font-weight: 600;
            letter-spacing: 0.01em;
        }

        .saas-badge-indigo {
            background-color: #EFF6FF;
            color: #1D4ED8;
            border: 1px solid #BFDBFE;
        }

        .saas-badge-teal {
            background-color: #F0FDFA;
            color: #0F766E;
            border: 1px solid #99F6E4;
        }

        .saas-badge-emerald {
            background-color: #ECFDF5;
            color: #047857;
            border: 1px solid #A7F3D0;
        }

        .saas-badge-amber {
            background-color: #FFFBEB;
            color: #B45309;
            border: 1px solid #FDE68A;
        }

        .saas-badge-rose {
            background-color: #FFF1F2;
            color: #BE123C;
            border: 1px solid #FECDD3;
        }

        .saas-kpi-card {
            background-color: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-radius: 12px;
            padding: 1.05rem 1.2rem;
            box-shadow: var(--shadow-card);
            border-top: 3px solid #2563EB;
            height: 100%;
        }

        .saas-kpi-card.teal { border-top-color: #0D9488; }
        .saas-kpi-card.emerald { border-top-color: #10B981; }
        .saas-kpi-card.amber { border-top-color: #F59E0B; }
        .saas-kpi-card.rose { border-top-color: #F43F5E; }

        .saas-kpi-label {
            font-size: 0.74rem;
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: 0.05em;
            color: #64748B;
            margin-bottom: 0.35rem;
        }

        .saas-kpi-value {
            font-size: 1.65rem;
            font-weight: 700;
            color: #0F172A;
            line-height: 1.2;
            font-variant-numeric: tabular-nums;
        }

        .saas-kpi-delta {
            font-size: 0.8rem;
            color: #475569;
            margin-top: 0.35rem;
        }

        .saas-insight-card {
            background-color: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-left: 4px solid #2563EB;
            border-radius: 12px;
            padding: 1rem 1.2rem;
            margin-bottom: 0.75rem;
            box-shadow: var(--shadow-card);
        }

        .saas-insight-card.teal { border-left-color: #0D9488; }
        .saas-insight-card.emerald { border-left-color: #10B981; }
        .saas-insight-card.amber { border-left-color: #F59E0B; }
        .saas-insight-card.rose { border-left-color: #F43F5E; }

        .saas-insight-title {
            font-weight: 600;
            font-size: 0.92rem;
            color: #0F172A;
            margin-bottom: 0.25rem;
        }

        .saas-insight-body {
            font-size: 0.88rem;
            color: #475569;
            line-height: 1.5;
            margin: 0;
        }

        .saas-section-label {
            font-size: 0.76rem;
            font-weight: 700;
            text-transform: uppercase;
            letter-spacing: 0.06em;
            color: #64748B;
            margin: 0.25rem 0 0.6rem 0;
        }

        .saas-sidebar-brand {
            padding: 0.75rem 0.85rem;
            background: linear-gradient(135deg, #EFF6FF 0%, #F0FDFA 100%);
            border: 1px solid #DBEAFE;
            border-radius: 12px;
            margin-bottom: 1rem;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_page_header(title: str, subtitle: str, badge_text: str = "", badge_tone: str = "indigo") -> None:
    """Render an elevated Modern Enterprise SaaS page header."""
    safe_title = html.escape(title)
    safe_subtitle = html.escape(subtitle)
    badge_html = ""
    if badge_text:
        badge_html = f'<span class="saas-badge saas-badge-{html.escape(badge_tone)}">{html.escape(badge_text)}</span>'

    st.markdown(
        f"""
        <div class="saas-page-header">
            <div>
                <h1 class="saas-page-title">{safe_title}</h1>
                <p class="saas-page-subtitle">{safe_subtitle}</p>
            </div>
            <div>{badge_html}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_kpi_card(label: str, value: str, delta: str = "", tone: str = "indigo") -> None:
    """Render a clean KPI card with subtle top accent and tabular numbers."""
    delta_html = f'<div class="saas-kpi-delta">{html.escape(delta)}</div>' if delta else ""
    st.markdown(
        f"""
        <div class="saas-kpi-card {html.escape(tone)}">
            <div class="saas-kpi-label">{html.escape(label)}</div>
            <div class="saas-kpi-value">{html.escape(value)}</div>
            {delta_html}
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_insight_card(title: str, body: str, tone: str = "indigo") -> None:
    """Render a natural-language insight callout card."""
    st.markdown(
        f"""
        <div class="saas-insight-card {html.escape(tone)}">
            <div class="saas-insight-title">{html.escape(title)}</div>
            <p class="saas-insight-body">{html.escape(body)}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def apply_saas_chart_style(
    fig: go.Figure,
    title: str = "",
    height: int = 390,
    x_title: str = "",
    y_title: str = "",
    show_legend: bool = True,
) -> go.Figure:
    """Apply consistent Modern Enterprise SaaS styling to any Plotly figure."""
    top_margin = 48 if title else 20
    bottom_margin = 70 if show_legend else 54

    fig.update_layout(
        title={
            "text": title,
            "font": {"family": "Plus Jakarta Sans, Inter, sans-serif", "size": 15, "color": "#0F172A"},
            "x": 0.0,
            "xanchor": "left",
            "y": 0.96,
            "yanchor": "top",
            "yref": "container",
        } if title else None,
        height=height,
        colorway=CHART_COLORWAY,
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#FFFFFF",
        font={"family": "Inter, sans-serif", "size": 12, "color": "#475569"},
        margin={"l": 85, "r": 20, "t": top_margin, "b": bottom_margin},
        hovermode="x unified",
        hoverlabel={
            "bgcolor": "#0F172A",
            "bordercolor": "#0F172A",
            "font": {"family": "Inter, sans-serif", "size": 12, "color": "#FFFFFF"},
        },
        showlegend=show_legend,
        legend_title_text="",
        legend={
            "title": {"text": ""},
            "orientation": "h",
            "yanchor": "top",
            "y": -0.22,
            "xanchor": "center",
            "x": 0.5,
            "bgcolor": "rgba(255,255,255,0.9)",
            "font": {"size": 11, "color": "#334155"},
        },
    )
    fig.update_xaxes(
        title_text=x_title or None,
        title_standoff=12,
        automargin=True,
        showgrid=False,
        linecolor="#E2E8F0",
        tickfont={"color": "#64748B", "size": 11},
        title_font={"color": "#475569", "size": 12},
        zeroline=False,
    )
    fig.update_yaxes(
        title_text=y_title or None,
        title_standoff=18,
        automargin=True,
        showgrid=True,
        gridcolor="#F1F5F9",
        gridwidth=1,
        linecolor="#E2E8F0",
        tickfont={"color": "#64748B", "size": 11},
        title_font={"color": "#475569", "size": 12},
        zeroline=False,
    )
    return fig


def configure_matplotlib_saas() -> None:
    """Configure Matplotlib rcParams to match the Indigo/Teal/Slate SaaS palette."""
    try:
        import matplotlib as mpl

        mpl.rcParams.update(
            {
                "figure.facecolor": "#FFFFFF",
                "axes.facecolor": "#FFFFFF",
                "axes.edgecolor": "#E2E8F0",
                "axes.labelcolor": "#334155",
                "axes.titlecolor": "#0F172A",
                "axes.grid": True,
                "grid.color": "#F1F5F9",
                "grid.linewidth": 0.9,
                "xtick.color": "#64748B",
                "ytick.color": "#64748B",
                "text.color": "#0F172A",
                "font.family": "sans-serif",
                "font.sans-serif": ["Inter", "Segoe UI", "DejaVu Sans"],
                "legend.frameon": False,
            }
        )
    except Exception:
        pass
