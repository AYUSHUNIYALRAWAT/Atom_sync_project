from pathlib import Path
from datetime import date

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import requests
import streamlit as st


PROJECT_ROOT = Path(__file__).resolve().parent.parent
PREDICTION_FILE = PROJECT_ROOT / "models" / "prediction_pipeline_results" / "risk_predictions.csv"
FEATURE_FILE = PROJECT_ROOT / "data" / "analytics" / "weather_features.csv"
CONTAINER_FILE = PROJECT_ROOT / "AtmoSync_Synthetic_Dataset" / "containers.csv"
ROUTE_FILE = PROJECT_ROOT / "AtmoSync_Synthetic_Dataset" / "market_routes.csv"
PRICE_FILE = PROJECT_ROOT / "AtmoSync_Synthetic_Dataset" / "commodity_market_prices.csv"
HISTORY_FILE = PROJECT_ROOT / "models" / "prediction_history" / "prediction_history.csv"
API_URL = "http://127.0.0.1:8001/predict"

st.set_page_config(
    page_title="AtmoSync | Shipment Intelligence",
    page_icon="◈",
    layout="wide",
    initial_sidebar_state="expanded",
)

BG = "#0B0A12"
PANEL = "#15131F"
PANEL_ALT = "#1B1828"
LINE = "#2B2638"
TEXT = "#F5F1FA"
MUTED = "#9A93A8"
PURPLE = "#C568E8"
PURPLE_DARK = "#8050D7"
TEAL = "#55D5C2"
AMBER = "#F3B95F"
RED = "#FF7189"
RISK_COLORS = {"High": RED, "Medium": AMBER, "Low": TEAL}
PLOT_CONFIG = {"displayModeBar": False, "responsive": True}

st.markdown(
    f"""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Space+Grotesk:wght@500;600;700&display=swap');
    :root {{ color-scheme: dark; }}
    html, body, [class*="css"] {{ font-family: 'DM Sans', sans-serif; }}
    .stApp {{ background: {BG}; color: {TEXT}; }}
    [data-testid="stHeader"] {{ background: rgba(11,10,18,.92); }}
    [data-testid="stSidebar"] {{ background: #100E18; border-right: 1px solid {LINE}; }}
    [data-testid="stSidebar"] > div:first-child {{ padding-top: 1.1rem; }}
    .block-container {{ max-width: 1600px; padding: 1.35rem 2rem 2.5rem; }}
    h1, h2, h3 {{ font-family: 'Space Grotesk', sans-serif !important; color: {TEXT} !important; letter-spacing: -.035em; }}
    h1 {{ font-size: 2rem !important; }} h2 {{ font-size: 1.4rem !important; }} h3 {{ font-size: 1.04rem !important; }}
    p, label, [data-testid="stMarkdownContainer"] {{ color: {TEXT}; }}
    [data-testid="stCaptionContainer"] {{ color: {MUTED}; }}
    [data-testid="stMetric"] {{ background: {PANEL}; border: 1px solid {LINE}; border-radius: 14px; padding: 17px 18px; min-height: 120px; }}
    [data-testid="stMetricLabel"] {{ color: {MUTED} !important; font-size: .78rem !important; }}
    [data-testid="stMetricValue"] {{ color: {TEXT} !important; font-family: 'Space Grotesk', sans-serif; font-weight: 700; }}
    [data-testid="stMetricDelta"] {{ font-size: .78rem; }}
    div[data-testid="stVerticalBlockBorderWrapper"] {{ background: {PANEL}; border: 1px solid {LINE}; border-radius: 16px; }}
    .stButton > button, .stDownloadButton > button {{ border-radius: 9px; border: 1px solid #59416D; background: #21192C; color: {TEXT}; font-weight: 600; }}
    .stButton > button:hover, .stDownloadButton > button:hover {{ border-color: {PURPLE}; color: #fff; }}
    .stButton > button[kind="primary"] {{ background: linear-gradient(110deg, {PURPLE_DARK}, {PURPLE}); border: 0; }}
    [data-testid="stDataFrame"] {{ border: 1px solid {LINE}; border-radius: 12px; overflow: hidden; }}
    [data-baseweb="select"] > div, [data-testid="stDateInput"] input, [data-testid="stNumberInput"] input {{ background: {PANEL}; border-color: {LINE}; }}
    hr {{ border-color: {LINE}; }}
    .brand {{ font: 700 1.2rem 'Space Grotesk',sans-serif; letter-spacing: .04em; color: white; }}
    .brand-mark {{ display:inline-flex; width:31px; height:31px; border-radius:10px; align-items:center; justify-content:center; margin-right:9px; color:white; background:linear-gradient(145deg,#8B54DB,#D16FE2); box-shadow:0 0 24px #b85bda55; }}
    .eyebrow {{ color:{PURPLE}; font-size:.68rem; letter-spacing:.18em; font-weight:700; text-transform:uppercase; }}
    .hero {{ border:1px solid #30243A; background:radial-gradient(ellipse at 90% 0%,#54305b66,transparent 42%),linear-gradient(120deg,#191522,#111019); padding:24px 28px; border-radius:18px; margin:2px 0 20px; }}
    .hero-title {{ color:white; font:700 1.85rem 'Space Grotesk',sans-serif; letter-spacing:-.045em; margin:6px 0 3px; }}
    .hero-sub {{ color:#B8B0C4; font-size:.9rem; }}
    .status-pill {{ display:inline-block; border:1px solid #33594F; color:{TEAL}; background:#11231F; border-radius:999px; padding:6px 10px; font-size:.72rem; font-weight:600; }}
    .section-heading {{ margin: 1.1rem 0 .15rem; }}
    .section-note {{ color:{MUTED}; margin:0 0 .8rem; font-size:.8rem; }}
    .small-label {{ color:{MUTED}; text-transform:uppercase; letter-spacing:.12em; font-size:.66rem; font-weight:700; }}
    .stRadio [role="radiogroup"] {{ gap: 4px; }}
    .stRadio [role="radiogroup"] label {{ background:transparent; border-radius:9px; padding:7px 9px; }}
    .stRadio [role="radiogroup"] label[data-checked="true"] {{ background:#241C30; }}
    @media (max-width: 800px) {{ .block-container {{ padding:1rem .85rem 2rem; }} .hero-title {{font-size:1.45rem;}} }}
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_data(ttl=60)
def load_data():
    predictions = pd.read_csv(PREDICTION_FILE)
    features = pd.read_csv(FEATURE_FILE) if FEATURE_FILE.exists() else pd.DataFrame()
    containers = pd.read_csv(CONTAINER_FILE) if CONTAINER_FILE.exists() else pd.DataFrame()
    routes = pd.read_csv(ROUTE_FILE) if ROUTE_FILE.exists() else pd.DataFrame()
    prices = pd.read_csv(PRICE_FILE) if PRICE_FILE.exists() else pd.DataFrame()
    predictions["TIMESTAMP"] = pd.to_datetime(predictions["TIMESTAMP"], errors="coerce")
    if not features.empty:
        features["TIMESTAMP"] = pd.to_datetime(features["TIMESTAMP"], errors="coerce")
    return predictions, features, containers, routes, prices


def plot_layout(fig, height=300, legend=True):
    fig.update_layout(
        template="plotly_dark", height=height,
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font={"family": "DM Sans", "color": "#C9C2D1", "size": 11},
        margin={"l": 8, "r": 8, "t": 18, "b": 8},
        legend={"orientation": "h", "y": 1.08, "x": 0, "font": {"color": "#C9C2D1", "size": 10}},
        showlegend=legend,
    )
    fig.update_xaxes(gridcolor="#292533", zerolinecolor="#292533", linecolor="#292533", title=None)
    fig.update_yaxes(gridcolor="#292533", zerolinecolor="#292533", linecolor="#292533", title=None)
    return fig


def section_title(title, note=None):
    st.markdown(f'<div class="section-heading"><h2>{title}</h2></div>', unsafe_allow_html=True)
    if note:
        st.markdown(f'<div class="section-note">{note}</div>', unsafe_allow_html=True)


def risk_counts(frame):
    if frame.empty:
        return pd.DataFrame(columns=["PREDICTED_RISK", "Records"])
    return (frame["PREDICTED_RISK"].astype(str).str.title().value_counts()
            .rename_axis("PREDICTED_RISK").reset_index(name="Records"))


def load_history():
    if not HISTORY_FILE.exists() or HISTORY_FILE.stat().st_size == 0:
        return pd.DataFrame()
    try:
        return pd.read_csv(HISTORY_FILE)
    except (pd.errors.EmptyDataError, pd.errors.ParserError):
        return pd.DataFrame()


def save_history(record):
    HISTORY_FILE.parent.mkdir(parents=True, exist_ok=True)
    history = load_history()
    pd.concat([history, pd.DataFrame([record])], ignore_index=True).to_csv(HISTORY_FILE, index=False)


def city_coordinates():
    return {
        "Ahmedabad": (23.0225, 72.5714), "Bengaluru": (12.9716, 77.5946),
        "Bhopal": (23.2599, 77.4126), "Bhubaneswar": (20.2961, 85.8245),
        "Chandigarh": (30.7333, 76.7794), "Chennai": (13.0827, 80.2707),
        "Delhi": (28.6139, 77.2090), "Hyderabad": (17.3850, 78.4867),
        "Jaipur": (26.9124, 75.7873), "Kochi": (9.9312, 76.2673),
        "Kolkata": (22.5726, 88.3639), "Lucknow": (26.8467, 80.9462),
        "Mumbai": (19.0760, 72.8777), "Nagpur": (21.1458, 79.0882),
        "Patna": (25.5941, 85.1376), "Pune": (18.5204, 73.8567),
        "Surat": (21.1702, 72.8311), "Varanasi": (25.3176, 82.9739),
    }


def route_map(route_rows, container_meta):
    coords = city_coordinates()
    fig = go.Figure()
    if not route_rows.empty:
        joined = route_rows.merge(container_meta, left_on=["origin_market", "destination_market"], right_on=["origin_market", "planned_destination"], how="left")
        joined = joined.dropna(subset=["container_id"])
        for _, row in joined.head(35).iterrows():
            origin = coords.get(row["origin_market"])
            dest = coords.get(row["destination_market"])
            if origin and dest:
                fig.add_trace(go.Scattergeo(
                    lat=[origin[0], dest[0]], lon=[origin[1], dest[1]], mode="lines",
                    line={"width": 1, "color": "#73548A"}, opacity=.38,
                    hoverinfo="text", text=f"{row['origin_market']} → {row['destination_market']}<br>{row.get('container_id','')}", showlegend=False,
                ))
    markets = sorted(set(container_meta.get("origin_market", pd.Series(dtype=str)).dropna()) | set(container_meta.get("planned_destination", pd.Series(dtype=str)).dropna()))
    pts = [(m, coords[m]) for m in markets if m in coords]
    if pts:
        fig.add_trace(go.Scattergeo(
            lat=[p[1][0] for p in pts], lon=[p[1][1] for p in pts], text=[p[0] for p in pts],
            mode="markers+text", textposition="top center", textfont={"color": "#D6C8E1", "size": 9},
            marker={"size": 8, "color": PURPLE, "line": {"width": 1, "color": "#F0B8FF"}},
            hovertemplate="%{text}<extra></extra>", showlegend=False,
        ))
    fig.update_geos(
        projection_type="natural earth", scope="asia", center={"lat": 21, "lon": 78},
        lataxis_range=[5, 37], lonaxis_range=[67, 98], showland=True, landcolor="#211D2C",
        showocean=True, oceancolor="#100F18", showcountries=True, countrycolor="#51465D",
        showcoastlines=True, coastlinecolor="#51465D", showframe=False, bgcolor="rgba(0,0,0,0)",
    )
    fig.update_layout(template="plotly_dark", height=360, paper_bgcolor="rgba(0,0,0,0)", margin={"l": 0, "r": 0, "t": 5, "b": 0})
    return fig


try:
    predictions, features, containers, routes, prices = load_data()
except Exception as exc:
    st.error(f"AtmoSync could not load the dashboard data: {exc}")
    st.stop()

if predictions.empty or "PREDICTED_RISK" not in predictions:
    st.error("The prediction dataset is empty or does not include PREDICTED_RISK.")
    st.stop()

# Bring current sensor context into the prediction table for operational drill-downs.
data = predictions.copy()
if not features.empty:
    sensor_cols = [c for c in ["TIMESTAMP", "CONTAINER_ID", "TEMPERATURE_C", "HUMIDITY_PCT", "VIBRATION_G", "SENSOR_STATUS", "TEMPERATURE_DEVIATION_C"] if c in features.columns]
    sensor_context = features[sensor_cols].drop_duplicates(["CONTAINER_ID", "TIMESTAMP"])
    data = data.merge(sensor_context, on=["CONTAINER_ID", "TIMESTAMP"], how="left")
if not containers.empty:
    meta = containers.rename(columns={"container_id": "CONTAINER_ID"})
    data = data.merge(meta, on="CONTAINER_ID", how="left")

st.sidebar.markdown('<div class="brand"><span class="brand-mark">◈</span>ATMOSYNC</div>', unsafe_allow_html=True)
st.sidebar.caption("SHIPMENT INTELLIGENCE")
st.sidebar.markdown("---")
st.sidebar.markdown('<div class="small-label">Single-page dashboard</div>', unsafe_allow_html=True)
st.sidebar.caption("All analytics are shown together below. Use the filters to narrow every section.")
page = "All dashboard"
st.sidebar.markdown("---")
st.sidebar.markdown('<div class="small-label">Dashboard filters</div>', unsafe_allow_html=True)
risk_options = [r for r in ["High", "Medium", "Low"] if r in data["PREDICTED_RISK"].astype(str).str.title().unique()]
selected_risks = st.sidebar.multiselect("Predicted risk", risk_options, default=risk_options)
container_options = sorted(data["CONTAINER_ID"].dropna().astype(str).unique()) if "CONTAINER_ID" in data else []
selected_containers = st.sidebar.multiselect("Container", container_options, default=container_options)
valid_dates = data["TIMESTAMP"].dropna() if "TIMESTAMP" in data else pd.Series(dtype="datetime64[ns]")
if not valid_dates.empty:
    date_bounds = (valid_dates.min().date(), valid_dates.max().date())
    selected_range = st.sidebar.date_input("Observation window", value=date_bounds, min_value=date_bounds[0], max_value=date_bounds[1])
else:
    selected_range = ()
filtered = data[data["PREDICTED_RISK"].astype(str).str.title().isin(selected_risks)]
if selected_containers:
    filtered = filtered[filtered["CONTAINER_ID"].astype(str).isin(selected_containers)]
else:
    filtered = filtered.iloc[0:0]
if isinstance(selected_range, (tuple, list)) and len(selected_range) == 2:
    filtered = filtered[filtered["TIMESTAMP"].dt.date.between(selected_range[0], selected_range[1])]
st.sidebar.markdown("---")
st.sidebar.caption(f"{len(filtered):,} of {len(data):,} predictions shown")
st.sidebar.markdown("<div style='height:14px'></div>", unsafe_allow_html=True)
st.sidebar.caption("Model · Hierarchical XGBoost")
st.sidebar.caption("Data · Synthetic project dataset")

latest_time = data["TIMESTAMP"].max() if "TIMESTAMP" in data else pd.NaT
st.markdown(
    f"""<div class="hero"><div style="display:flex;justify-content:space-between;gap:16px;align-items:flex-start;flex-wrap:wrap">
    <div><div class="eyebrow">MICRO-CLIMATE · LOGISTICS · DECISION SUPPORT</div>
    <div class="hero-title">Shipment performance</div>
    <div class="hero-sub">A live view of container conditions, risk signals, and route performance.</div></div>
    <div class="status-pill">●&nbsp; DATA READY &nbsp;·&nbsp; {latest_time.strftime('%d %b %Y') if pd.notna(latest_time) else 'No timestamp'}</div>
    </div></div>""",
    unsafe_allow_html=True,
)

if page == "All dashboard":
    n_records = len(filtered)
    n_containers = filtered["CONTAINER_ID"].nunique() if "CONTAINER_ID" in filtered else 0
    labels = filtered["PREDICTED_RISK"].astype(str).str.title()
    high = int(labels.eq("High").sum())
    high_pct = high / n_records * 100 if n_records else 0
    if "TEMPERATURE_DEVIATION_C" in filtered:
        avg_dev = pd.to_numeric(filtered["TEMPERATURE_DEVIATION_C"], errors="coerce").abs().mean()
    else:
        avg_dev = np.nan
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Sensor observations", f"{n_records:,}", "Filtered records")
    c2.metric("Containers in view", f"{n_containers:,}", "Unique shipments")
    c3.metric("High risk signals", f"{high:,}", f"{high_pct:.1f}% of observations", delta_color="inverse")
    c4.metric("Avg. temperature deviation", f"{avg_dev:.1f}°C" if pd.notna(avg_dev) else "—", "Absolute from target")

    left, right = st.columns([1.55, 1], gap="large")
    with left:
        with st.container(border=True):
            section_title("Shipment timeline", "Hourly model classifications across the selected observation window")
            if not filtered.empty and filtered["TIMESTAMP"].notna().any():
                trend = filtered.assign(Hour=filtered["TIMESTAMP"].dt.floor("h"), Risk=filtered["PREDICTED_RISK"].astype(str).str.title()).groupby(["Hour", "Risk"]).size().reset_index(name="Readings")
                fig = px.bar(trend, x="Hour", y="Readings", color="Risk", color_discrete_map=RISK_COLORS)
                fig.update_layout(barmode="stack", hovermode="x unified")
                plot_layout(fig, 310)
                st.plotly_chart(fig, use_container_width=True, config=PLOT_CONFIG)
            else:
                st.info("No readings match the selected filters.")
    with right:
        with st.container(border=True):
            section_title("Risk mix", "Share of predicted risk labels")
            counts = risk_counts(filtered)
            if not counts.empty:
                fig = px.pie(counts, values="Records", names="PREDICTED_RISK", hole=.69, color="PREDICTED_RISK", color_discrete_map=RISK_COLORS)
                fig.update_traces(textposition="outside", textinfo="percent", marker={"line": {"color": PANEL, "width": 3}})
                fig.update_layout(showlegend=True, legend={"orientation":"h", "y":-.08, "x":.1}, annotations=[{"text":f"{n_records:,}<br><span style='font-size:10px'>signals</span>", "x":.5,"y":.5,"showarrow":False,"font":{"size":18,"color":TEXT}}])
                plot_layout(fig, 310)
                st.plotly_chart(fig, use_container_width=True, config=PLOT_CONFIG)
            else:
                st.info("No readings match the selected filters.")

    lower_left, lower_right = st.columns([1.3, 1], gap="large")
    with lower_left:
        with st.container(border=True):
            section_title("Priority containers", "Containers with the most high-risk readings in this window")
            if not filtered.empty:
                rank = filtered.assign(Risk=filtered["PREDICTED_RISK"].astype(str).str.title()).groupby("CONTAINER_ID").agg(
                    High=("Risk", lambda s: int(s.eq("High").sum())),
                    Medium=("Risk", lambda s: int(s.eq("Medium").sum())),
                    Observations=("Risk", "size"),
                ).sort_values(["High", "Medium"], ascending=False).head(8).reset_index()
                fig = px.bar(rank.sort_values("High"), x="High", y="CONTAINER_ID", orientation="h", color="High", color_continuous_scale=["#59336B", RED], text="High", hover_data=["Medium", "Observations"])
                fig.update_layout(showlegend=False, coloraxis_showscale=False)
                plot_layout(fig, 300, False)
                st.plotly_chart(fig, use_container_width=True, config=PLOT_CONFIG)
            else:
                st.info("No containers match the selected filters.")
    with lower_right:
        with st.container(border=True):
            section_title("Network overview", "Synthetic origin and planned destination markets")
            if not containers.empty:
                route_rows = routes if not routes.empty else pd.DataFrame()
                st.plotly_chart(route_map(route_rows, containers), use_container_width=True, config=PLOT_CONFIG)
            else:
                st.info("Route metadata is unavailable.")
    st.caption("Prototype dashboard using synthetic data. Risk labels and route estimates are illustrative, not validated operational guidance.")

if page == "All dashboard":
    section_title("Container health", "Drill into condition signals and model predictions by shipment")
    if filtered.empty:
        st.info("No containers match the current filters.")
    else:
        current = filtered.sort_values("TIMESTAMP").groupby("CONTAINER_ID", as_index=False).tail(1)
        display_cols = [c for c in ["CONTAINER_ID", "commodity", "origin_market", "planned_destination", "TIMESTAMP", "PREDICTED_RISK", "TEMPERATURE_C", "HUMIDITY_PCT", "VIBRATION_G", "TEMPERATURE_DEVIATION_C"] if c in current]
        styled = current[display_cols].rename(columns={"CONTAINER_ID":"Container", "commodity":"Commodity", "origin_market":"Origin", "planned_destination":"Destination", "TIMESTAMP":"Last reading", "PREDICTED_RISK":"Predicted risk", "TEMPERATURE_C":"Temp °C", "HUMIDITY_PCT":"Humidity %", "VIBRATION_G":"Vibration g", "TEMPERATURE_DEVIATION_C":"Temp deviation °C"})
        with st.container(border=True):
            st.dataframe(styled, use_container_width=True, hide_index=True, height=320)
        chosen = st.selectbox("Open container", sorted(filtered["CONTAINER_ID"].dropna().unique()))
        detail = filtered[filtered["CONTAINER_ID"] == chosen].sort_values("TIMESTAMP")
        a, b = st.columns([1.5, 1], gap="large")
        with a:
            with st.container(border=True):
                section_title(f"{chosen} · Sensor trend")
                measure_options = [c for c in ["TEMPERATURE_C", "HUMIDITY_PCT", "VIBRATION_G", "TEMPERATURE_DEVIATION_C"] if c in detail]
                measure = st.selectbox("Signal", measure_options, format_func=lambda x: x.replace("_", " ").title())
                line = px.line(detail, x="TIMESTAMP", y=measure, color_discrete_sequence=[PURPLE])
                line.update_traces(line={"width":2}, connectgaps=True)
                plot_layout(line, 340, False)
                st.plotly_chart(line, use_container_width=True, config=PLOT_CONFIG)
        with b:
            with st.container(border=True):
                section_title("Risk history", "Distribution over selected observations")
                counts = risk_counts(detail)
                if not counts.empty:
                    fig = px.bar(counts, x="PREDICTED_RISK", y="Records", color="PREDICTED_RISK", color_discrete_map=RISK_COLORS)
                    fig.update_layout(showlegend=False)
                    plot_layout(fig, 340, False)
                    st.plotly_chart(fig, use_container_width=True, config=PLOT_CONFIG)
                else:
                    st.info("No risk history available.")
                st.caption("Prototype dashboard using synthetic data. Consult validated commodity standards before operational use.")

if page == "All dashboard":
    section_title("Environmental analytics", "Sensor conditions across the selected shipments and time window")
    sensor_cols = [c for c in ["TEMPERATURE_C", "HUMIDITY_PCT", "VIBRATION_G", "TEMPERATURE_DEVIATION_C"] if c in filtered]
    if filtered.empty or not sensor_cols:
        st.info("Sensor readings are unavailable for the current selection.")
    else:
        sensor_data = filtered.copy()
        for col in sensor_cols:
            sensor_data[col] = pd.to_numeric(sensor_data[col], errors="coerce")
        stat_cols = st.columns(min(len(sensor_cols), 4))
        labels = {"TEMPERATURE_C":"Avg. temperature", "HUMIDITY_PCT":"Avg. humidity", "VIBRATION_G":"Avg. vibration", "TEMPERATURE_DEVIATION_C":"Avg. deviation"}
        units = {"TEMPERATURE_C":"°C", "HUMIDITY_PCT":"%", "VIBRATION_G":"g", "TEMPERATURE_DEVIATION_C":"°C"}
        for col, signal in zip(stat_cols, sensor_cols):
            avg = sensor_data[signal].mean()
            col.metric(labels.get(signal, signal), f"{avg:.1f}{units.get(signal, '')}" if pd.notna(avg) else "—")
        left, right = st.columns(2, gap="large")
        with left:
            with st.container(border=True):
                section_title("Temperature distribution")
                fig = px.histogram(sensor_data.dropna(subset=["TEMPERATURE_C"]), x="TEMPERATURE_C", color="PREDICTED_RISK", color_discrete_map=RISK_COLORS, nbins=30, barmode="overlay", opacity=.82)
                plot_layout(fig, 280)
                st.plotly_chart(fig, use_container_width=True, config=PLOT_CONFIG)
        with right:
            with st.container(border=True):
                section_title("Humidity and sensor status")
                if "HUMIDITY_PCT" in sensor_data:
                    fig = px.histogram(sensor_data.dropna(subset=["HUMIDITY_PCT"]), x="HUMIDITY_PCT", color="PREDICTED_RISK", color_discrete_map=RISK_COLORS, nbins=30, barmode="overlay", opacity=.82)
                    plot_layout(fig, 280)
                    st.plotly_chart(fig, use_container_width=True, config=PLOT_CONFIG)
                else:
                    st.info("Humidity readings are unavailable.")
        if "TIMESTAMP" in sensor_data and "TEMPERATURE_C" in sensor_data:
            with st.container(border=True):
                section_title("Hourly sensor conditions", "Average temperature and humidity")
                hourly_cols = [c for c in ["TEMPERATURE_C", "HUMIDITY_PCT"] if c in sensor_data]
                hourly = sensor_data.dropna(subset=["TIMESTAMP"]).assign(Hour=sensor_data["TIMESTAMP"].dt.floor("h")).groupby("Hour")[hourly_cols].mean().reset_index()
                long_hourly = hourly.melt(id_vars="Hour", var_name="Signal", value_name="Reading")
                fig = px.line(long_hourly, x="Hour", y="Reading", color="Signal", color_discrete_sequence=[PURPLE, TEAL])
                fig.update_traces(line={"width":2})
                plot_layout(fig, 300)
                st.plotly_chart(fig, use_container_width=True, config=PLOT_CONFIG)

if page == "All dashboard":
    section_title("Market intelligence", "Compare illustrative commodity prices and planned route costs")
    if prices.empty or containers.empty:
        st.info("Market or shipment metadata is unavailable.")
    else:
        prices["price_date"] = pd.to_datetime(prices["price_date"], errors="coerce")
        latest_date = prices["price_date"].max()
        latest_prices = prices[prices["price_date"] == latest_date]
        commodities = sorted(latest_prices["commodity"].dropna().unique())
        commodity = st.selectbox("Commodity", commodities)
        market_prices = latest_prices[latest_prices["commodity"] == commodity].sort_values("price_per_kg_inr", ascending=False)
        a, b = st.columns([1.2, 1], gap="large")
        with a:
            with st.container(border=True):
                section_title(f"{commodity} · Market prices", f"Illustrative prices per kg · {latest_date:%d %b %Y}")
                fig = px.bar(market_prices, x="market", y="price_per_kg_inr", color="price_per_kg_inr", color_continuous_scale=["#664781", PURPLE], text_auto=".0f", hover_data=["demand_index", "market_capacity_kg"])
                fig.update_layout(coloraxis_showscale=False)
                plot_layout(fig, 340, False)
                st.plotly_chart(fig, use_container_width=True, config=PLOT_CONFIG)
        with b:
            with st.container(border=True):
                section_title("Planned routes", "Estimated distance and transport cost")
                route_view = containers.merge(routes, left_on=["origin_market", "planned_destination"], right_on=["origin_market", "destination_market"], how="left")
                route_view = route_view[route_view["commodity"] == commodity]
                show = [c for c in ["container_id", "origin_market", "planned_destination", "estimated_distance_km", "estimated_travel_hours", "extra_transport_cost_inr", "quantity_kg"] if c in route_view]
                st.dataframe(route_view[show].rename(columns={"container_id":"Container", "origin_market":"Origin", "planned_destination":"Destination", "estimated_distance_km":"Distance km", "estimated_travel_hours":"Travel hours", "extra_transport_cost_inr":"Route cost ₹", "quantity_kg":"Quantity kg"}), use_container_width=True, hide_index=True, height=300)
        st.caption("Prices, routes, and cost estimates are synthetic examples. No rerouting recommendation is produced by this prototype.")

if page == "All dashboard":
    section_title("Live risk prediction", "Send one complete engineered sensor record to the local prediction service")
    if features.empty:
        st.error("The engineered sensor dataset is unavailable.")
    else:
        model_features = ["TEMPERATURE_C", "HUMIDITY_PCT", "VIBRATION_G", "TEMPERATURE_DEVIATION_C", "TEMPERATURE_C_ROLLING_MEAN_4", "HUMIDITY_PCT_ROLLING_MEAN_4", "VIBRATION_G_ROLLING_MEAN_4", "TEMPERATURE_DEVIATION_C_ROLLING_MEAN_4", "TEMPERATURE_C_ROLLING_STD_4", "HUMIDITY_PCT_ROLLING_STD_4", "VIBRATION_G_ROLLING_STD_4", "TEMPERATURE_DEVIATION_C_ROLLING_STD_4", "TEMPERATURE_C_PREVIOUS", "TEMPERATURE_C_CHANGE", "HUMIDITY_PCT_PREVIOUS", "HUMIDITY_PCT_CHANGE", "VIBRATION_G_PREVIOUS", "VIBRATION_G_CHANGE", "HOUR", "DAY_OF_WEEK", "TEMP_DEV_LAG_2", "TEMP_DEV_LAG_3", "TEMP_DEV_ROLLING_MAX_4", "TEMP_DEV_ROLLING_MIN_4", "TEMP_DEV_ABSOLUTE_CHANGE", "TEMP_DEV_ACCELERATION"]
        required = model_features + ["SENSOR_STATUS"]
        missing = [c for c in required if c not in features]
        if missing:
            st.error(f"Required input fields are missing: {', '.join(missing)}")
        else:
            usable = features.copy()
            usable[model_features] = usable[model_features].apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan)
            usable = usable.dropna(subset=required).reset_index(drop=True)
            if usable.empty:
                st.warning("No complete engineered records are available.")
            else:
                idx = st.number_input("Engineered record", min_value=0, max_value=len(usable)-1, value=0, step=1)
                row = usable.iloc[int(idx)]
                left, right = st.columns([1, 1], gap="large")
                with left:
                    with st.container(border=True):
                        st.markdown(f"**{row.get('CONTAINER_ID','Selected container')}** · {row.get('TIMESTAMP','')}")
                        st.dataframe(row[required].astype(str).rename("Value").to_frame(), use_container_width=True, height=390)
                with right:
                    with st.container(border=True):
                        section_title("Prediction result", "The local FastAPI service must be running on port 8001")
                        if st.button("Generate prediction", type="primary", use_container_width=True):
                            payload = {c: float(row[c]) for c in model_features}
                            payload["SENSOR_STATUS"] = str(row["SENSOR_STATUS"])
                            try:
                                response = requests.post(API_URL, json=payload, timeout=30)
                                response.raise_for_status()
                                result = response.json()
                                prediction = result.get("prediction", result)
                                risk = str(prediction.get("PREDICTED_RISK", "Unknown")).title()
                                st.metric("Predicted risk", risk)
                                probability_cols = st.columns(3)
                                for col, key, label in zip(probability_cols, ["STAGE1_PROBABILITY_HIGH", "STAGE1_PROBABILITY_MEDIUM", "STAGE1_PROBABILITY_LOW"], ["High", "Medium", "Low"]):
                                    val = prediction.get(key)
                                    col.metric(f"{label} probability", f"{float(val):.1%}" if val is not None else "—")
                                save_history({"PREDICTION_TIME": pd.Timestamp.now().isoformat(), "RECORD_INDEX": int(idx), "CONTAINER_ID": row.get("CONTAINER_ID"), "PREDICTED_RISK": risk, "STAGE1_PROBABILITY_HIGH": prediction.get("STAGE1_PROBABILITY_HIGH"), "STAGE1_PROBABILITY_MEDIUM": prediction.get("STAGE1_PROBABILITY_MEDIUM"), "STAGE1_PROBABILITY_LOW": prediction.get("STAGE1_PROBABILITY_LOW")})
                                st.success("Prediction saved to history.")
                                st.json(result)
                            except requests.RequestException as exc:
                                st.error(f"Could not reach the prediction service: {exc}")
                            except (ValueError, TypeError, KeyError) as exc:
                                st.error(f"The prediction response could not be read: {exc}")
if page == "All dashboard":
    section_title("Prediction history", "Saved predictions from the local model service")
    history = load_history()
    if history.empty:
        st.info("No live predictions have been saved yet. Generate one in the Live risk prediction section above.")
    else:
        if "PREDICTED_RISK" in history:
            history["PREDICTED_RISK"] = history["PREDICTED_RISK"].astype(str).str.title()
            total_live = len(history)
            high_live = int(history["PREDICTED_RISK"].eq("High").sum())
            medium_live = int(history["PREDICTED_RISK"].eq("Medium").sum())
            low_live = int(history["PREDICTED_RISK"].eq("Low").sum())
            h1, h2, h3, h4 = st.columns(4)
            h1.metric("Saved predictions", f"{total_live:,}")
            h2.metric("High", f"{high_live:,}")
            h3.metric("Medium", f"{medium_live:,}")
            h4.metric("Low", f"{low_live:,}")
        history_view = history.copy()
        if "PREDICTION_TIME" in history_view:
            history_view["PREDICTION_TIME"] = pd.to_datetime(history_view["PREDICTION_TIME"], errors="coerce")
            history_view = history_view.sort_values("PREDICTION_TIME", ascending=False, na_position="last")
        with st.container(border=True):
            st.dataframe(history_view, use_container_width=True, hide_index=True, height=260)
        st.download_button("Download prediction history", history.to_csv(index=False).encode("utf-8"), "atmosync_prediction_history.csv", "text/csv")

if page == "All dashboard":
    section_title("Data explorer", "Search, sort, and export the filtered prediction records")
    if filtered.empty:
        st.info("No records match the current filters.")
    else:
        search = st.text_input("Find a container", placeholder="For example, CONT-001")
        view = filtered.copy()
        if search.strip():
            view = view[view["CONTAINER_ID"].astype(str).str.contains(search.strip(), case=False, na=False)]
        st.caption(f"Showing {min(len(view), 1000):,} of {len(view):,} matching observations")
        st.dataframe(view.head(1000), use_container_width=True, hide_index=True, height=520)
        st.download_button("Download filtered CSV", view.to_csv(index=False).encode("utf-8"), "atmosync_filtered_predictions.csv", "text/csv")
        st.caption("Synthetic project records. Data is intended for demonstration and analysis only.")
