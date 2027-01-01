"""Energy Meter Forecast (ASHRAE) dashboard.

Run with: streamlit run app/streamlit_app.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.forecast_service import (  # noqa: E402
    METER_SPECS,
    PRIMARY_USES,
    ForecastResult,
    add_uncertainty_band,
    build_24h_feature_frame,
    compute_grid_kpis,
    compute_window_breakdown,
    default_inputs,
    evaluate_counterfactual_replay,
    get_building_profile,
    inspect_artifacts,
    load_holdout_info,
    load_meter_info,
    load_shap_shares,
    make_sample_actual_replay,
    predict_24h,
    predict_hour,
)

st.set_page_config(page_title="Energy Meter Forecast", page_icon="⚡", layout="wide")

DARK, YELLOW, CREAM = "#17161b", "#ffd400", "#f6f0e1"
BG, PANEL, BORDER = "#ffffff", "#ffffff", "#e5dfcf"
TEXT, MUTED = DARK, "#6b6760"
EMERALD, AMBER, ROSE, LOWER = "#d9a300", DARK, "#dc4c4c", "#15803d"
CHEAP_BLUE = "#0284c7"

# A real screenshot of the running dashboard, committed at app/assets/screenshot.png.
SCREENSHOT = Path(__file__).resolve().parent / "assets" / "screenshot.png"

TEAM_MEMBERS = [
    {
        "name": "Zeinab Mahrous",
        "scope": "01 Problem & data understanding, 02 Cleaning, 03 EDA",
        "status": "Done",
    },
    {
        "name": "Omar Hossam",
        "scope": "04 Preprocessing & 05 Models",
        "status": "Done",
    },
    {
        "name": "Sohaila Mohamed",
        "scope": "06 Evaluation & 07 Explainable AI (SHAP)",
        "status": "Done",
    },
    {
        "name": "Rania Ahmed",
        "scope": "08 Application & Deployment (Streamlit)",
        "status": "Done",
    },
]

PAGES = ["Overview", "Team", "Forecast", "Reports"]


@st.cache_data(ttl=60)
def cached_artifacts() -> dict:
    return inspect_artifacts(ROOT)


@st.cache_data(ttl=60)
def cached_markdown(path_str: str) -> str:
    return Path(path_str).read_text(encoding="utf-8")


@st.cache_data(ttl=300)
def cached_eval_table() -> pd.DataFrame | None:
    """Holdout scores, straight from the file Step 06 wrote."""
    path = ROOT / "reports" / "evaluation_summary.csv"
    if not path.exists():
        return None
    return pd.read_csv(path)


@st.cache_data(show_spinner=False)
def cached_predict_24h(inputs_tuple: tuple[tuple[str, object], ...]) -> ForecastResult:
    return predict_24h(dict(inputs_tuple))


def _freeze_inputs(inputs: dict) -> tuple[tuple[str, object], ...]:
    return tuple((k, str(v) if k == "forecast_date" else v) for k, v in sorted(inputs.items()))


def inject_css() -> None:
    st.markdown(
        f"""
        <style>
        #MainMenu, footer, [data-testid="stMainMenu"],
        [data-testid="stAppDeployButton"] {{ display: none; }}
        .stApp {{ background: {CREAM}; color: {DARK}; }}
        [data-testid="stHeader"] {{ background: transparent; }}
        [data-testid="stSidebar"] {{
            background: {DARK};
            clip-path: polygon(0 0, 100% 0, 94% 100%, 0 100%);
        }}
        [data-testid="stSidebarContent"] {{ padding-right: 1.2rem; }}
        [data-testid="stSidebar"] p, [data-testid="stSidebar"] h2,
        [data-testid="stSidebar"] label {{ color: {CREAM}; }}
        [data-testid="stSidebar"] div[data-baseweb="select"] p,
        [data-testid="stSidebar"] div[data-baseweb="select"] span {{ color: {DARK}; }}
        [data-testid="stSidebar"] [role="radiogroup"] {{ gap: 6px; width: 100%; }}
        [data-testid="stSidebar"] [role="radiogroup"] label {{
            width: 100%; margin: 0; padding: 6px 10px; border: 1px solid {YELLOW};
            text-transform: uppercase; letter-spacing: 0.1em;
        }}
        [data-testid="stSidebar"] [role="radiogroup"] label > div:first-child,
        [data-testid="stSidebar"] [data-baseweb="radio"] > div:first-child {{ display: none; }}
        /* Streamlit paints the expander header with the light secondary background,
           which leaves the cream sidebar text unreadable on it. Keep the header on
           the dark sidebar instead. */
        [data-testid="stSidebar"] [data-testid="stExpander"] summary,
        [data-testid="stSidebar"] [data-testid="stExpander"] details > summary {{
            background: transparent;
        }}
        [data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked) {{ background: {YELLOW}; }}
        [data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked) p {{
            color: {DARK}; font-weight: 700;
        }}
        h1, h2, h3 {{ color: {DARK}; font-style: italic; }}
        .page-number {{
            text-align: right; font-size: 6rem; font-style: italic; line-height: 1;
            color: {YELLOW}; opacity: 0.55;
        }}
        .page-title {{
            text-transform: uppercase; font-style: italic; font-size: 2.6rem;
            line-height: 1.15; margin: 0 0 0.4rem;
        }}
        .page-title::after {{
            content: ""; display: block; width: 64px; height: 4px;
            background: {YELLOW}; margin-top: 8px;
        }}
        .hero {{
            height: 220px; border-radius: 12px; margin-bottom: 1.5rem;
            background: repeating-linear-gradient(100deg, {DARK} 0 58px, #2b3a55 58px 118px);
            border-bottom: 8px solid {YELLOW};
        }}
        [data-testid="stMetric"] {{
            background: #ffffff; border-radius: 12px; border-top: 4px solid {YELLOW};
            padding: 18px 20px; box-shadow: 0 6px 16px rgba(23, 22, 27, 0.08);
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )


def sidebar_inputs() -> tuple[dict, dict]:
    defaults = default_inputs()
    with st.sidebar.expander("Building & weather inputs", expanded=True):
        inputs: dict = {}
        st.header("🏢 Building")
        inputs["meter"] = st.selectbox("Meter type", list(METER_SPECS.keys()))

        # Each trained model only knows certain sites and building uses (reports/model_manifest.json).
        info = load_meter_info(inputs["meter"])
        uses = [u for u in PRIMARY_USES if info is None or u in info["uses"]]
        sites = list(range(16)) if info is None else list(info["sites"])
        inputs["primary_use"] = st.selectbox("Primary use", uses)
        inputs["site_id"] = st.selectbox("Site ID", sites)

        inputs["square_feet"] = st.number_input(
            "Floor area (sq ft)", min_value=500, max_value=900_000, value=defaults["square_feet"], step=500
        )

        unknown_year = st.checkbox("Year built unknown", value=False)
        year_val = st.slider("Year built", 1900, 2026, defaults["year_built"], disabled=unknown_year)
        inputs["year_built"] = None if unknown_year else year_val

        unknown_floors = st.checkbox("Floor count unknown", value=False)
        floor_val = st.number_input(
            "Floor count", min_value=1, max_value=100, value=defaults["floor_count"], step=1, disabled=unknown_floors
        )
        inputs["floor_count"] = None if unknown_floors else int(floor_val)

        st.header("📅 Date & schedule")
        forecast_date = st.date_input("Forecast date", value=defaults["forecast_date"])
        inputs["forecast_date"] = forecast_date
        inputs["local_hour"] = st.slider("Local hour (0–23)", 0, 23, int(defaults["local_hour"]))
        default_weekend = forecast_date.weekday() >= 5
        inputs["is_weekend"] = st.toggle("Weekend schedule", value=default_weekend)

        st.header("🌤️ Weather")
        inputs["air_temperature"] = st.slider("Air temperature (°C)", -30.0, 50.0, float(defaults["air_temperature"]))
        inputs["dew_temperature"] = st.slider("Dew temperature (°C)", -35.0, 30.0, float(defaults["dew_temperature"]))

    with st.sidebar.expander("Optional weather, tariff & CO₂", expanded=False):
        unknown_wind = st.checkbox("Wind speed unknown", value=False)
        wind_val = st.slider("Wind speed (m/s)", 0.0, 20.0, float(defaults["wind_speed"]), disabled=unknown_wind)
        inputs["wind_speed"] = None if unknown_wind else wind_val

        unknown_cloud = st.checkbox("Cloud coverage unknown", value=False)
        cloud_val = st.slider("Cloud coverage (oktas)", 0, 9, int(defaults["cloud_coverage"]), disabled=unknown_cloud)
        inputs["cloud_coverage"] = None if unknown_cloud else cloud_val

        unknown_rain = st.checkbox("Rain (precipitation) unknown", value=False)
        rain_val = st.number_input(
            "Precipitation (mm/hr)", 0.0, 200.0, float(defaults["precip_depth_1_hr"]), step=0.5, disabled=unknown_rain
        )
        inputs["precip_depth_1_hr"] = None if unknown_rain else rain_val

        unknown_pressure = st.checkbox("Sea-level pressure unknown", value=False)
        press_val = st.number_input(
            "Sea-level pressure (hPa)", 950.0, 1060.0, float(defaults["sea_level_pressure"]), step=1.0, disabled=unknown_pressure
        )
        inputs["sea_level_pressure"] = None if unknown_pressure else press_val
        default_price = METER_SPECS[inputs["meter"]]["default_price"]
        unit = METER_SPECS[inputs["meter"]]["unit"]

        tou_enabled = st.toggle("Enable Time-of-Use (ToU) tariff", value=False)
        if tou_enabled:
            p_start, p_end = st.slider("Peak tariff window (hours)", 0, 23, (13, 18))
            peak_rate = st.number_input(
                f"Peak rate ($/{unit})", min_value=0.0, max_value=10.0, value=0.22, step=0.01, format="%.2f"
            )
            offpeak_rate = st.number_input(
                f"Off-peak rate ($/{unit})", min_value=0.0, max_value=10.0, value=0.09, step=0.01, format="%.2f"
            )
            unit_price: float | None = offpeak_rate
            tou_config = {
                "enabled": True,
                "peak_start": p_start,
                "peak_end": p_end,
                "peak_rate": peak_rate,
                "offpeak_rate": offpeak_rate,
            }
        else:
            rate = st.number_input(
                f"Flat tariff ($ per {unit}, 0 to hide cost)",
                min_value=0.0,
                max_value=10.0,
                value=float(default_price) if default_price is not None else 0.0,
                step=0.01,
                format="%.2f",
            )
            unit_price = rate if rate > 0 else None
            tou_config = {"enabled": False, "peak_start": 13, "peak_end": 18}

        co2_factor = st.number_input(
            "Grid CO₂ intensity (kg/kWh, Electricity only)",
            min_value=0.0,
            max_value=2.0,
            value=0.40,
            step=0.05,
            format="%.2f",
        )

    economics = {
        "unit_price": unit_price,
        "tou_config": tou_config,
        "co2_factor": co2_factor,
    }
    return inputs, economics


def style_figure(fig: go.Figure, x_title: str, y_title: str) -> go.Figure:
    fig.update_layout(
        height=400,
        margin=dict(l=70, r=10, t=30, b=60),
        paper_bgcolor=PANEL,
        plot_bgcolor=PANEL,
        font=dict(color=TEXT),
        showlegend=False,
        hoverlabel=dict(bgcolor=BG),
        xaxis_title=x_title,
        yaxis_title=y_title,
    )
    fig.update_xaxes(gridcolor=BORDER, zerolinecolor=MUTED)
    fig.update_yaxes(gridcolor=BORDER, zerolinecolor=MUTED)
    return fig


def hourly_chart(
    df: pd.DataFrame,
    unit: str,
    cheapest_hours: list[int] | None = None,
    tou_config: dict | None = None,
    selected_hour: int | None = None,
    band: pd.DataFrame | None = None,
) -> go.Figure:
    peak = df.loc[df["value"].idxmax()]
    fig = go.Figure(
        go.Scatter(
            x=df["hour"],
            y=df["value"],
            mode="lines",
            fill="tozeroy",
            line=dict(color=EMERALD, width=3, shape="spline"),
            fillcolor=f"rgba({int(EMERALD[1:3], 16)}, {int(EMERALD[3:5], 16)}, {int(EMERALD[5:], 16)}, 0.18)",
            hovertemplate=f"%{{x}}:00<br>%{{y:,.1f}} {unit}<extra></extra>",
        )
    )
    if band is not None:
        fig.add_trace(
            go.Scatter(
                x=band["hour"],
                y=band["high"],
                mode="lines",
                line=dict(width=0),
                hoverinfo="skip",
                showlegend=False,
            )
        )
        fig.add_trace(
            go.Scatter(
                x=band["hour"],
                y=band["low"],
                mode="lines",
                line=dict(width=0),
                fill="tonexty",
                fillcolor="rgba(2, 132, 199, 0.15)",
                hoverinfo="skip",
                showlegend=False,
            )
        )

    if tou_config and tou_config.get("enabled"):
        fig.add_vrect(
            x0=tou_config["peak_start"],
            x1=tou_config["peak_end"],
            fillcolor=ROSE,
            opacity=0.09,
            line_width=0,
            annotation_text="Peak tariff",
            annotation_position="top left",
        )
    else:
        fig.add_vrect(
            x0=max(peak["hour"] - 1, 0),
            x1=min(peak["hour"] + 1, 23),
            fillcolor=AMBER,
            opacity=0.10,
            line_width=0,
        )

    if cheapest_hours:
        cheap_df = df[df["hour"].isin(cheapest_hours)]
        fig.add_trace(
            go.Scatter(
                x=cheap_df["hour"],
                y=cheap_df["value"],
                mode="markers",
                name="Cheapest hours",
                marker=dict(color=CHEAP_BLUE, size=9, symbol="circle-open", line=dict(width=2.5)),
                hovertemplate=f"Off-peak %{{x}}:00<br>%{{y:,.1f}} {unit}<extra></extra>",
            )
        )

    fig.add_trace(
        go.Scatter(
            x=[peak["hour"]],
            y=[peak["value"]],
            mode="markers+text",
            marker=dict(color=AMBER, size=12),
            text=["Peak hour"],
            textposition="top center",
            hoverinfo="skip",
        )
    )
    if selected_hour is not None:
        sel_row = df.loc[df["hour"] == int(selected_hour)]
        if not sel_row.empty:
            fig.add_trace(
                go.Scatter(
                    x=[int(selected_hour)],
                    y=[float(sel_row["value"].iloc[0])],
                    mode="markers",
                    name="Selected hour",
                    marker=dict(color=ROSE, size=13, symbol="diamond"),
                    hovertemplate=f"Selected {int(selected_hour):02d}:00<br>%{{y:,.1f}} {unit}<extra></extra>",
                )
            )
    fig.update_xaxes(dtick=2)
    fig.update_yaxes(rangemode="tozero")
    return style_figure(fig, "Hour of Day (local solar time)", f"Energy ({unit})")


def contribution_chart(contributions: dict[str, float], unit: str) -> go.Figure:
    items = sorted(contributions.items(), key=lambda kv: abs(kv[1]))
    names, values = [k for k, _ in items], [v for _, v in items]
    fig = go.Figure(
        go.Bar(
            x=values,
            y=names,
            orientation="h",
            marker_color=[LOWER if v < 0 else ROSE for v in values],
            text=[f"{v:+,.1f}" for v in values],
            textposition="outside",
            cliponaxis=False,
            hovertemplate=f"%{{y}}: %{{x:+,.1f}} {unit}<extra></extra>",
        )
    )
    limit = max((abs(v) for v in values), default=1) * 1.3 or 1
    fig.update_xaxes(range=[-limit, limit])
    style_figure(fig, f"Impact on hourly load ({unit})", "")
    fig.update_layout(margin=dict(l=165, r=25, t=30, b=60))
    fig.update_yaxes(automargin=True)
    return fig


def load_factor_gauge(load_factor: float) -> go.Figure:
    pct = round(load_factor * 100.0, 1)
    fig = go.Figure(
        go.Indicator(
            mode="gauge+number+delta",
            value=pct,
            number={"suffix": "%", "font": {"size": 34, "color": DARK}},
            delta={"reference": 85.0, "suffix": "%", "increasing": {"color": LOWER}, "decreasing": {"color": ROSE}},
            title={"text": "Load Factor (Avg / Peak · Target 85%)", "font": {"size": 14, "color": MUTED}},
            gauge={
                "axis": {"range": [0, 100], "tickcolor": MUTED},
                "bar": {"color": EMERALD, "thickness": 0.72},
                "bgcolor": CREAM,
                "borderwidth": 1,
                "bordercolor": BORDER,
                "threshold": {"line": {"color": CHEAP_BLUE, "width": 3}, "thickness": 0.8, "value": 85},
            },
        )
    )
    fig.update_layout(
        height=320,
        margin=dict(l=38, r=38, t=55, b=30),
        paper_bgcolor=PANEL,
        font=dict(color=TEXT),
    )
    return fig


def window_donut_chart(breakdown: dict[str, float], unit: str, peak_start: int, peak_end: int) -> go.Figure:
    labels = [
        f"Peak ({peak_start:02d}–{peak_end:02d}h)",
        "Mid-day",
        "Off-peak",
    ]
    values = [breakdown["Peak"], breakdown["Mid-day"], breakdown["Off-peak"]]
    total = sum(values)
    fig = go.Figure(
        go.Pie(
            labels=labels,
            values=values,
            hole=0.56,
            sort=False,
            domain=dict(x=[0.05, 0.95], y=[0.08, 0.96]),
            marker=dict(colors=[ROSE, CHEAP_BLUE, EMERALD], line=dict(color=PANEL, width=2)),
            textinfo="percent",
            textposition="inside",
            insidetextorientation="horizontal",
            hovertemplate=f"%{{label}}<br>%{{value:,.0f}} {unit} (%{{percent}})<extra></extra>",
        )
    )
    fig.update_layout(
        height=320,
        margin=dict(l=20, r=20, t=55, b=52),
        paper_bgcolor=PANEL,
        font=dict(color=TEXT),
        title={"text": "Daily Energy by Window", "font": {"size": 14, "color": MUTED}, "x": 0.5},
        legend=dict(orientation="h", y=-0.06, x=0.5, xanchor="center"),
        annotations=[
            dict(text=f"<b>{total:,.0f}</b><br>{unit}", x=0.5, y=0.52, font_size=13, showarrow=False)
        ],
    )
    return fig


def shap_importance_chart(shares: dict[str, float]) -> go.Figure:
    items = sorted(shares.items(), key=lambda kv: kv[1])
    names = [k for k, _ in items]
    values = [v for _, v in items]
    fig = go.Figure(
        go.Bar(
            x=values,
            y=names,
            orientation="h",
            marker_color=EMERALD,
            text=[f"{v:.1f}%" for v in values],
            textposition="outside",
            cliponaxis=False,
            hovertemplate="%{y}: %{x:.1f}%<extra></extra>",
        )
    )
    fig.update_xaxes(range=[0, max(values) * 1.25])
    style_figure(fig, "Share of the model's total feature importance (%)", "")
    fig.update_layout(margin=dict(l=150, r=40, t=30, b=60))
    fig.update_yaxes(automargin=True)
    return fig


def summary_text(result: ForecastResult, inputs: dict, kpis: dict) -> str:
    df = result.hourly
    peak_hour = int(df.loc[df["value"].idxmax(), "hour"])
    cheap_str = ", ".join(f"{h:02d}:00" for h in kpis["cheapest_hours"])
    name, value = max(result.contributions.items(), key=lambda kv: kv[1])
    why_clause = (
        f"Top upward driver: {name.lower()} ({value:+,.1f} {result.unit}/hr)."
        if value > 0
        else "Drivers are currently offsetting base load."
    )
    return (
        f"**WHERE:** Site {inputs['site_id']} · {inputs['primary_use']} ({inputs['meter']}) | "
        f"**WHEN:** Peak at {peak_hour:02d}:00 ({kpis['peak']:,.1f} {result.unit}); "
        f"best off-peak hours: {cheap_str} | "
        f"**WHY:** {why_clause}"
    )


def render_model_banner(result: ForecastResult) -> None:
    if result.is_demo:
        st.warning(
            "**Demo mode: these are illustrative values, not model output.** "
            "The trained pipelines are not present in this deployment. Run the app from a clone "
            "with `models/` populated to get real predictions.",
            icon="🧪",
        )
    else:
        st.success(f"**Live Model Connected:** {result.model_label}", icon="✅")


def team_page() -> None:
    st.markdown('<h1 class="page-title">Team</h1>', unsafe_allow_html=True)
    columns = st.columns(2)
    for i, member in enumerate(TEAM_MEMBERS):
        with columns[i % 2]:
            st.metric(member["scope"], member["name"], member["status"])


def main_page() -> None:
    # A real screenshot of the running app, when one is committed. No stock art:
    # a placeholder banner looks worse than none.
    if SCREENSHOT.exists():
        st.image(str(SCREENSHOT), use_container_width=True)
    st.markdown('<h1 class="page-title">⚡ Energy Meter Forecast</h1>', unsafe_allow_html=True)
    st.write(
        "Forecasting hourly building energy consumption across four meter types and explaining "
        "temperature-driven demand for counterfactual efficiency estimation. "
        "Dataset: **ASHRAE Great Energy Predictor III (Year 2016)**."
    )

    st.subheader("About the data")
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("🏢 Buildings", "1,449")
    col2.metric("📍 Sites", "16")
    col3.metric("📅 Data Year", "2016")
    col4.metric("📟 Meter types", "4", "20.2M hourly rows", delta_color="off")
    st.info(
        "**Dataset origin note:** This dataset is **not Egyptian**. It comes from 16 international sites "
        "(primarily North America and Europe) in **2016**, so weather regimes, building codes, and utility "
        "tariffs differ from Egypt. Exploratory figures are loaded from `reports/figures/` on the **Reports** page.",
        icon="🌍",
    )

    st.subheader("Beyond kWh: Where, When & Why the Peak Occurred")
    provenance = [
        (
            "📍 WHERE (Site & Meter Boundary)",
            "Separates 16 sites, 16 building uses, and 4 physical sub-meters (Electricity, Chilled water, Steam, Hot water) without ever summing incompatible units.",
        ),
        (
            "🕒 WHEN (Time-Aligned Intervals)",
            "Weather timestamps are shifted from GMT to local site time so hourly peaks (14:00–16:00) reflect true coincident demand and Time-of-Use windows.",
        ),
        (
            "🔍 WHY (Driver Attribution)",
            "Decomposes load into weather physics (CDH/HDH), schedule effects, and building metadata — ready for SHAP explanations and peak-shaving decisions.",
        ),
    ]
    for column, (title, text) in zip(st.columns(3), provenance):
        column.markdown(f"**{title}**")
        column.write(text)

    st.subheader("What the models actually score")
    table = cached_eval_table()
    if table is None:
        st.info("`reports/evaluation_summary.csv` is not present in this deployment.")
    else:
        shown = table.rename(
            columns={
                "meter": "Meter",
                "model": "Model",
                "holdout_RMSLE": "RMSLE (holdout)",
                "holdout_MAE": "MAE",
                "holdout_R2": "R2",
                "within_factor_2": "Within 2x",
            }
        )[["Meter", "Model", "RMSLE (holdout)", "MAE", "R2", "Within 2x"]]
        shown["RMSLE (holdout)"] = shown["RMSLE (holdout)"].round(3)
        shown["MAE"] = shown["MAE"].round(1)
        shown["R2"] = shown["R2"].round(3)
        shown["Within 2x"] = (shown["Within 2x"] * 100).round(1).astype(str) + "%"
        st.dataframe(shown, hide_index=True, use_container_width=True)
        best = table.loc[table["meter"] == "electricity", "within_factor_2"]
        lead = f"{best.iloc[0] * 100:.0f}% of electricity estimates" if len(best) else "Most estimates"
        st.caption(
            "Scored on 290 buildings the models never saw. Per-building breakdown, error "
            "analysis and SHAP are on the Reports page and in `reports/final_report.md`."
        )
        st.warning(
            f"{lead} land within a factor of 2, which makes electricity usable. Chilled water, "
            "steam and hot water have R2 near zero: read those as an order of magnitude only.",
            icon="⚠️",
        )


_ARCHETYPE_SVGS: dict[str, str] = {
    "campus": '<svg viewBox="0 0 96 76" width="84" height="66"><path d="M8 66h80M14 66V30l34-18 34 18v36" fill="none" stroke="#ffd400" stroke-width="2.5" stroke-linejoin="round"/><rect x="24" y="36" width="12" height="12" rx="1.5" fill="none" stroke="#d9a300" stroke-width="2"/><rect x="60" y="36" width="12" height="12" rx="1.5" fill="none" stroke="#d9a300" stroke-width="2"/><path d="M41 66V46h14v20" fill="none" stroke="#ffd400" stroke-width="2.5"/><circle cx="48" cy="24" r="4" fill="#ffd400"/></svg>',
    "tower": '<svg viewBox="0 0 96 76" width="84" height="66"><path d="M10 66h76M20 66V14h32v52M52 28h24v38" fill="none" stroke="#ffd400" stroke-width="2.5" stroke-linejoin="round"/><path d="M27 22h6M39 22h6M27 32h6M39 32h6M27 42h6M39 42h6M59 36h10M59 46h10M59 56h10" stroke="#d9a300" stroke-width="2.5" stroke-linecap="round"/><path d="M32 66V54h8v12" fill="none" stroke="#ffd400" stroke-width="2"/></svg>',
    "healthcare": '<svg viewBox="0 0 96 76" width="84" height="66"><path d="M10 66h76M18 66V20h60v46" fill="none" stroke="#ffd400" stroke-width="2.5" stroke-linejoin="round"/><path d="M48 28v16M40 36h16" stroke="#dc4c4c" stroke-width="4" stroke-linecap="round"/><path d="M26 50h12M58 50h12M26 58h12M58 58h12" stroke="#d9a300" stroke-width="2.5" stroke-linecap="round"/></svg>',
    "lodging": '<svg viewBox="0 0 96 76" width="84" height="66"><path d="M10 66h76M16 66V28l32-14 32 14v38" fill="none" stroke="#ffd400" stroke-width="2.5" stroke-linejoin="round"/><path d="M26 36h10v10H26zM43 36h10v10H43zM60 36h10v10H60z" fill="none" stroke="#d9a300" stroke-width="2"/><path d="M42 66V52h12v14" fill="none" stroke="#ffd400" stroke-width="2.5"/></svg>',
    "industrial": '<svg viewBox="0 0 96 76" width="84" height="66"><path d="M8 66h80M14 66V30l18-10v10l18-10v10l18-10 14 8v38" fill="none" stroke="#ffd400" stroke-width="2.5" stroke-linejoin="round"/><rect x="22" y="46" width="16" height="20" fill="none" stroke="#d9a300" stroke-width="2"/><rect x="52" y="42" width="18" height="10" rx="2" fill="none" stroke="#0284c7" stroke-width="2"/></svg>',
    "public": '<svg viewBox="0 0 96 76" width="84" height="66"><path d="M8 66h80M16 66V32h64v34M12 32l36-18 36 18" fill="none" stroke="#ffd400" stroke-width="2.5" stroke-linejoin="round"/><path d="M28 38v22M42 38v22M54 38v22M68 38v22" stroke="#d9a300" stroke-width="2.5" stroke-linecap="round"/></svg>',
    "parking": '<svg viewBox="0 0 96 76" width="84" height="66"><rect x="14" y="16" width="68" height="50" rx="6" fill="none" stroke="#ffd400" stroke-width="2.5"/><path d="M14 34h68M14 50h68" stroke="#d9a300" stroke-width="2" stroke-dasharray="6 4"/><text x="48" y="29" text-anchor="middle" fill="#ffd400" font-size="13" font-weight="bold">P</text></svg>',
}


def render_building_card(inputs: dict) -> None:
    prof = get_building_profile(inputs)
    svg = _ARCHETYPE_SVGS.get(prof["archetype"], _ARCHETYPE_SVGS["tower"])
    year_txt = f"Built {prof['year_built']}" if prof["year_built"] is not None else "Year unknown"
    floors_txt = f"{prof['floor_count']} floors" if prof["floor_count"] is not None else "Floors unknown"
    st.markdown(
        f"""
        <div style="background:#ffffff;border-radius:12px;border-top:4px solid {YELLOW};
                    padding:14px 18px;margin-bottom:14px;box-shadow:0 6px 16px rgba(23,22,27,0.08);
                    display:flex;align-items:center;gap:16px;flex-wrap:wrap;">
          <div style="background:{DARK};border-radius:10px;padding:10px 14px;display:flex;
                      align-items:center;justify-content:center;border:1px solid {YELLOW};">
            {svg}
          </div>
          <div style="flex:1;min-width:220px;">
            <div style="display:flex;align-items:center;gap:8px;flex-wrap:wrap;margin-bottom:4px;">
              <span style="font-size:1.15rem;font-weight:700;color:{DARK};">{prof['primary_use']}</span>
              <span style="background:{YELLOW};color:{DARK};font-size:0.75rem;font-weight:700;
                           padding:2px 8px;border-radius:6px;">{prof['intensity']:.2f}x Intensity</span>
              <span style="border:1px solid {BORDER};color:{MUTED};font-size:0.75rem;
                           padding:2px 8px;border-radius:6px;">{prof['meter']} · {prof['unit']}</span>
            </div>
            <div style="color:{MUTED};font-size:0.88rem;margin-bottom:4px;">{prof['tagline']}</div>
            <div style="color:{DARK};font-size:0.82rem;font-family:monospace;">
              {prof['square_feet']:,} sq ft &nbsp;•&nbsp; Site {prof['site_id']} &nbsp;•&nbsp; {year_txt} &nbsp;•&nbsp; {floors_txt}
            </div>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def forecast_page(inputs: dict, economics: dict) -> None:
    st.markdown('<h1 class="page-title">Live forecast</h1>', unsafe_allow_html=True)
    result = cached_predict_24h(_freeze_inputs(inputs))
    hour_pred = predict_hour(inputs)
    render_model_banner(result)

    # Accuracy note: holdout scores from Step 06, cross-validation scores from Step 05 as fallback.
    holdout = load_holdout_info(inputs["meter"])
    info = load_meter_info(inputs["meter"])
    if not result.is_demo:
        if holdout:
            msg = (
                f"Final test on {holdout['buildings']} unseen buildings: RMSLE {holdout['rmsle']:.2f} · "
                f"R² {holdout['r2']:.2f} · {holdout['within2'] * 100:.0f}% of estimates within a factor of 2"
            )
            low_confidence = holdout["within2"] < 0.5
        elif info:
            msg = f"Model: {info['model']} · CV RMSLE {info['rmsle']:.2f} · R² {info['r2']:.2f} (unseen buildings)"
            low_confidence = info["rmsle"] > 2.0 or info["r2"] < 0.2
        else:
            msg, low_confidence = "", False
        if msg:
            if low_confidence:
                st.warning(msg + ". Low confidence for this meter, treat the estimate as a rough order of magnitude.")
            else:
                st.caption(msg)
            st.caption(
                "Tested on new buildings at sites the model was trained on. "
                "Accuracy at a brand-new site has not been measured."
            )

    render_building_card(inputs)

    df = result.hourly
    unit = result.unit
    kpis = compute_grid_kpis(
        df,
        meter=result.meter,
        unit=unit,
        unit_price=economics["unit_price"],
        tou_config=economics["tou_config"],
        co2_factor=economics["co2_factor"],
    )

    st.caption(f"**Meter:** {result.meter} ({unit}) — {METER_SPECS[result.meter]['description']}")
    col0, col1, col2, col3, col4 = st.columns(5)
    col0.metric(
        f"🕒 Hour {hour_pred['hour']:02d}:00",
        f"{hour_pred['value']:,.1f} {unit}",
        "Demo value, not a real prediction" if hour_pred["is_demo"] else "Model prediction",
        delta_color="off",
    )
    col1.metric("⚡ Peak Hourly Load", f"{kpis['peak']:,.1f} {unit}", f"At {kpis['peak_hour']:02d}:00", delta_color="off")
    col2.metric("🔋 Daily Total", f"{kpis['total']:,.0f} {unit}", f"Load factor: {kpis['load_factor']:.2f}", delta_color="off")
    if kpis["daily_cost"] is not None:
        tariff_label = "ToU tariff" if economics["tou_config"].get("enabled") else f"${economics['unit_price']:.2f}/{unit}"
        col3.metric("💰 Estimated Daily Cost", f"${kpis['daily_cost']:,.2f}", tariff_label, delta_color="off")
    else:
        intensity = kpis["total"] / max(float(inputs["square_feet"]), 1.0) * 1000.0
        col3.metric("📐 Daily Intensity", f"{intensity:,.1f} {unit}/1k sq ft")

    if kpis["co2_kg"] is not None:
        col4.metric("🌱 Estimated CO₂", f"{kpis['co2_kg']:,.1f} kg", f"{kpis['peak_window_share_pct']:.0f}% in peak window", delta_color="off")
    else:
        col4.metric("📊 Peak-to-Avg Ratio", f"{kpis['peak_to_avg']:.2f}x", f"{kpis['peak_window_share_pct']:.0f}% in peak window", delta_color="off")

    st.info(summary_text(result, inputs, kpis))

    band = None
    if holdout and not result.is_demo:
        show_band = st.checkbox(
            "Show 80% uncertainty range",
            value=holdout["within2"] >= 0.5,
            help="Based on the spread of errors on held-out buildings. Very wide for chilled water, steam and hot water.",
        )
        if show_band:
            band = add_uncertainty_band(df, holdout["q10"], holdout["q90"])

    st.subheader("24-hour load profile")
    st.plotly_chart(
        hourly_chart(
            df,
            unit,
            cheapest_hours=kpis["cheapest_hours"],
            tou_config=economics["tou_config"],
            selected_hour=hour_pred["hour"],
            band=band,
        ),
        theme=None,
        use_container_width=True,
    )
    st.caption(
        "Red diamond marks your selected local hour; blue open circles mark the 4 cheapest/lowest-load hours."
    )
    if band is not None:
        st.caption(
            "Blue band: about 80% of readings on held-out buildings fell inside this range. "
            "It describes typical error, not a guarantee for one building."
        )

    p_start = int(economics["tou_config"].get("peak_start", 13))
    p_end = int(economics["tou_config"].get("peak_end", 18))
    breakdown = compute_window_breakdown(df, peak_start=p_start, peak_end=p_end)
    g_col, d_col = st.columns(2)
    g_col.plotly_chart(load_factor_gauge(kpis["load_factor"]), theme=None, use_container_width=True)
    d_col.plotly_chart(window_donut_chart(breakdown, unit, p_start, p_end), theme=None, use_container_width=True)

    shares = load_shap_shares(inputs["meter"], top=8)
    if shares and not result.is_demo:
        st.subheader("What the model relies on (SHAP)")
        st.plotly_chart(shap_importance_chart(shares), theme=None, use_container_width=True)
        st.caption(
            "Average importance of each input across 1,500 held-out readings (Step 07). "
            "It describes the model in general, not your specific inputs. "
            "Weather inputs overlap, so they share the credit."
        )
        if "site_id" in list(shares)[:3]:
            st.warning(
                "Site ID is one of the top drivers for this meter, so estimates may not transfer "
                "to a site the model has not seen."
            )
    else:
        st.subheader("What moves the forecast")
        st.plotly_chart(contribution_chart(result.contributions, unit), theme=None, use_container_width=True)
        st.caption(
            "Red raises hourly load and green lowers it. These are approximate EDA-based drivers, "
            "not SHAP."
        )

    with st.expander("Actual vs Counterfactual Forecast (CSV Replay)"):
        st.write(
            "Upload a 24-hour CSV (`hour, actual`) for a building after an energy-efficiency retrofit "
            "to compare actual consumption against the model's counterfactual baseline."
        )
        uploaded = st.file_uploader("Upload 24h actual CSV", type=["csv"], key="replay_csv")
        use_sample = st.checkbox("Preview with sample post-retrofit data (-12%)", value=False)
        actual_df = None
        if uploaded is not None:
            actual_df = pd.read_csv(uploaded)
        elif use_sample:
            actual_df = make_sample_actual_replay(df, reduction_pct=12.0)

        if actual_df is not None:
            try:
                replay = evaluate_counterfactual_replay(df, actual_df)
                r1, r2, r3 = st.columns(3)
                r1.metric("Counterfactual Baseline", f"{replay['forecast_total']:,.0f} {unit}")
                r2.metric("Actual Measured", f"{replay['actual_total']:,.0f} {unit}")
                r3.metric(
                    "Estimated Savings",
                    f"{replay['savings_total']:+,.0f} {unit}",
                    f"{replay['savings_pct']:+.1f}%",
                )
                r_fig = go.Figure()
                for name, col_name, color, dash in [
                    ("Counterfactual (Forecast)", "forecast", EMERALD, "solid"),
                    ("Actual (Measured)", "actual", CHEAP_BLUE, "dash"),
                ]:
                    r_fig.add_trace(
                        go.Scatter(
                            x=replay["hourly"]["hour"],
                            y=replay["hourly"][col_name],
                            name=name,
                            mode="lines",
                            line=dict(color=color, width=3, dash=dash, shape="spline"),
                        )
                    )
                style_figure(r_fig, "Hour of Day", f"Energy ({unit})")
                r_fig.update_layout(showlegend=True, legend=dict(orientation="h", y=1.12))
                r_fig.update_yaxes(rangemode="tozero")
                st.plotly_chart(r_fig, theme=None, use_container_width=True)
            except ValueError as exc:
                st.error(str(exc))

    with st.expander("Inspect model-ready 24h feature vector"):
        feat_df = build_24h_feature_frame(inputs)
        st.dataframe(feat_df.head(6), use_container_width=True)
        st.caption(f"Full 24-row x {feat_df.shape[1]}-column feature matrix aligned with src/features.py.")

    export_df = df.rename(columns={"value": f"forecast_{unit.replace('-', '_')}"})
    st.download_button(
        "Download hourly forecast (CSV)",
        export_df.to_csv(index=False),
        f"forecast_{inputs['meter'].lower().replace(' ', '_')}.csv",
        "text/csv",
    )


def reports_page(artifacts: dict) -> None:
    st.markdown('<h1 class="page-title">Model reports</h1>', unsafe_allow_html=True)

    tab_fig, tab_eda, tab_data, tab_model, tab_eval = st.tabs(
        ["Figures", "EDA findings", "Cleaning report", "Modelling report", "Evaluation & SHAP"]
    )

    with tab_fig:
        top_figs = artifacts["top_figures"]
        deep_figs = artifacts["deep_figures"]
        if not top_figs and not deep_figs:
            st.info("No figures found in `reports/figures/` for this deployment.")
        else:
            if top_figs:
                groups = {
                    "EDA": [p for p in top_figs if p.name[:2].isdigit()],
                    "Modelling": [p for p in top_figs if p.name.startswith("modeling_")],
                    "Evaluation": [p for p in top_figs if p.name.startswith("eval_")],
                    "SHAP explanations": [p for p in top_figs if p.name.startswith("xai_")],
                }
                used = {p for group in groups.values() for p in group}
                groups["Other"] = [p for p in top_figs if p not in used]
                groups = {name: files for name, files in groups.items() if files}

                choice = st.radio("Figure group", list(groups), horizontal=True)
                shown = groups[choice]
                if choice in ("Evaluation", "SHAP explanations"):
                    meter_pick = st.selectbox("Meter", ["All", "electricity", "chilledwater", "steam", "hotwater"])
                    if meter_pick != "All":
                        shown = [p for p in shown if f"_{meter_pick}_" in p.name]

                st.subheader(f"{choice} figures ({len(shown)})")
                cols = st.columns(2)
                for i, path in enumerate(shown):
                    cols[i % 2].image(
                        str(path),
                        caption=path.stem.replace("_", " ").capitalize(),
                        use_container_width=True,
                    )
            if deep_figs:
                with st.expander(f"Deep-dive EDA figures ({len(deep_figs)})", expanded=False):
                    selected = st.multiselect(
                        "Filter figures by name",
                        options=[p.name for p in deep_figs],
                        default=[p.name for p in deep_figs[:6]],
                    )
                    chosen = [p for p in deep_figs if p.name in selected]
                    cols = st.columns(2)
                    for i, path in enumerate(chosen):
                        cols[i % 2].image(
                            str(path),
                            caption=path.stem.replace("_", " ").capitalize(),
                            use_container_width=True,
                        )

    with tab_eda:
        eda_path = ROOT / "reports" / "eda_findings.md"
        if eda_path.exists():
            st.markdown(cached_markdown(str(eda_path)))
        else:
            st.info("`reports/eda_findings.md` is missing from this deployment.")

    with tab_data:
        data_rep_path = ROOT / "reports" / "data_report.md"
        if data_rep_path.exists():
            st.markdown(cached_markdown(str(data_rep_path)))
        else:
            st.info("`reports/data_report.md` is missing from this deployment.")

    with tab_model:
        model_rep_path = ROOT / "reports" / "report_04_05.md"
        if model_rep_path.exists():
            st.markdown(cached_markdown(str(model_rep_path)))
        else:
            st.info("`reports/report_04_05.md` is missing from this deployment.")

    with tab_eval:
        eval_rep_path = ROOT / "reports" / "report_06_07.md"
        if eval_rep_path.exists():
            st.markdown(cached_markdown(str(eval_rep_path)))
        else:
            st.info("`reports/report_06_07.md` is missing from this deployment.")


def main() -> None:
    inject_css()
    page = st.sidebar.radio("Navigation", PAGES, label_visibility="collapsed")
    artifacts = cached_artifacts()

    number = f'<div class="page-number">{PAGES.index(page):02d}</div>'
    st.markdown(number, unsafe_allow_html=True)

    if page == "Overview":
        main_page()
    elif page == "Team":
        team_page()
    elif page == "Forecast":
        # The building controls only mean something on the forecast page.
        inputs, economics = sidebar_inputs()
        forecast_page(inputs, economics)
    else:
        reports_page(artifacts)


if __name__ == "__main__":
    main()