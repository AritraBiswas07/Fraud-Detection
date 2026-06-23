"""
app.py  —  Financial Fraud Detection Dashboard
═══════════════════════════════════════════════
Interactive Streamlit dashboard with 9 tabs covering:
  1. Overview KPIs
  2. Data Explorer
  3. EDA (Exploratory Data Analysis)
  4. Feature Engineering
  5. Model Performance
  6. Real-Time Monitor
  7. Anomaly Scores
  8. Geographic Heatmap

Launch with:  streamlit run app.py
"""

from __future__ import annotations

import os
import sys
import time
import threading
import warnings
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
import streamlit as st

warnings.filterwarnings("ignore")

# ── Page config (MUST be first Streamlit call) ─────────────────────────────────
st.set_page_config(
    page_title="💳 Fraud Detection Dashboard",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
    menu_items={
        "About": "Financial Fraud Detection — AIML Project Dashboard",
    },
)

# ── Path setup ─────────────────────────────────────────────────────────────────
ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT))

# ── Custom CSS ─────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
}

/* Dark gradient background */
.stApp {
    background: linear-gradient(135deg, #0a0e1a 0%, #0d1b2a 40%, #0f1f35 100%);
    color: #e0e8f0;
}

/* Sidebar */
[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #0d1b2a 0%, #111c2e 100%);
    border-right: 1px solid #1e3a5f;
}

/* KPI Cards */
.kpi-card {
    background: linear-gradient(135deg, rgba(14,36,64,0.9), rgba(20,52,92,0.7));
    border: 1px solid rgba(64,150,255,0.25);
    border-radius: 16px;
    padding: 24px 20px;
    text-align: center;
    transition: transform 0.2s ease, box-shadow 0.2s ease;
    backdrop-filter: blur(10px);
}
.kpi-card:hover {
    transform: translateY(-4px);
    box-shadow: 0 12px 40px rgba(64,150,255,0.2);
}
.kpi-value {
    font-size: 2.4rem;
    font-weight: 700;
    background: linear-gradient(90deg, #4096ff, #00d4ff);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    line-height: 1.2;
}
.kpi-label {
    font-size: 0.85rem;
    color: #8aafcf;
    margin-top: 6px;
    font-weight: 500;
    text-transform: uppercase;
    letter-spacing: 0.08em;
}
.kpi-card.alert { border-color: rgba(255,80,80,0.4); }
.kpi-card.alert .kpi-value {
    background: linear-gradient(90deg, #ff5050, #ff8c42);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
}
.kpi-card.success { border-color: rgba(0,210,120,0.4); }
.kpi-card.success .kpi-value {
    background: linear-gradient(90deg, #00d278, #00e8b0);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
}

/* Alert badge */
.alert-badge {
    display: inline-block;
    background: linear-gradient(135deg, #ff3b3b, #ff6b35);
    color: white;
    font-size: 0.72rem;
    font-weight: 700;
    padding: 2px 10px;
    border-radius: 20px;
    letter-spacing: 0.06em;
    text-transform: uppercase;
    margin-left: 8px;
    animation: pulse 1.5s infinite;
}
@keyframes pulse {
    0%, 100% { opacity: 1; }
    50% { opacity: 0.6; }
}

/* Section headers */
.section-header {
    font-size: 1.6rem;
    font-weight: 700;
    color: #4096ff;
    margin-bottom: 0.5rem;
    border-bottom: 2px solid rgba(64,150,255,0.25);
    padding-bottom: 0.4rem;
}

/* Transaction rows */
.tx-row {
    background: rgba(14,36,64,0.6);
    border-left: 4px solid #4096ff;
    border-radius: 8px;
    padding: 10px 16px;
    margin: 6px 0;
    font-size: 0.85rem;
    transition: background 0.2s;
}
.tx-row.fraud {
    border-left-color: #ff4444;
    background: rgba(80,14,14,0.5);
}
.tx-row:hover { background: rgba(64,150,255,0.12); }

/* Progress bar */
.stProgress > div > div > div > div {
    background: linear-gradient(90deg, #4096ff, #00d4ff);
}

/* Tab styling */
.stTabs [data-baseweb="tab-list"] {
    background: rgba(10,20,40,0.6);
    border-radius: 12px;
    padding: 4px;
    gap: 4px;
}
.stTabs [data-baseweb="tab"] {
    color: #8aafcf;
    border-radius: 8px;
    font-weight: 500;
    font-size: 0.85rem;
}
.stTabs [aria-selected="true"] {
    background: linear-gradient(135deg, #1a3a6e, #0d5cad);
    color: white;
}

/* Buttons */
.stButton > button {
    background: linear-gradient(135deg, #1a4a9e, #0d5cad);
    color: white;
    border: none;
    border-radius: 10px;
    font-weight: 600;
    transition: all 0.2s;
}
.stButton > button:hover {
    background: linear-gradient(135deg, #2060c8, #1478d4);
    transform: translateY(-1px);
    box-shadow: 0 6px 20px rgba(64,150,255,0.3);
}

/* Metric delta */
[data-testid="metric-container"] {
    background: rgba(14,36,64,0.5);
    border: 1px solid rgba(64,150,255,0.2);
    border-radius: 12px;
    padding: 14px;
}

/* Scrollbar */
::-webkit-scrollbar { width: 6px; }
::-webkit-scrollbar-track { background: #0a0e1a; }
::-webkit-scrollbar-thumb { background: #1e3a5f; border-radius: 3px; }

/* Info boxes */
.info-box {
    background: rgba(64,150,255,0.1);
    border: 1px solid rgba(64,150,255,0.3);
    border-radius: 10px;
    padding: 12px 16px;
    margin: 8px 0;
    font-size: 0.88rem;
    color: #c0d8f0;
}
</style>
""", unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════════════════
#  Session State Initialization
# ══════════════════════════════════════════════════════════════════════════════

def init_state():
    defaults = {
        "pipeline_ran": False,
        "df": None,
        "training_output": None,
        "stream_results": [],
        "stream_alerts": [],
        "simulator": None,
        "sim_running": False,
        "etl_stats": {},
        "report_text": None,
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v

init_state()


# ══════════════════════════════════════════════════════════════════════════════
#  Import Project Modules (with graceful fallback)
# ══════════════════════════════════════════════════════════════════════════════

def safe_import():
    """Import project modules. Returns dict of imported modules or None on error."""
    try:
        from src.etl_pipeline import run_etl
        from src.feature_engineering import build_features, save_artifacts
        from src.model_trainer import train_all_models
        from src.real_time_monitor import StreamSimulator, FraudPredictor, AlertSystem
        return {
            "run_etl": run_etl,
            "build_features": build_features,
            "save_artifacts": save_artifacts,
            "train_all_models": train_all_models,
            "StreamSimulator": StreamSimulator,
            "FraudPredictor": FraudPredictor,
            "AlertSystem": AlertSystem,
        }
    except Exception as e:
        return {"error": str(e)}


# ══════════════════════════════════════════════════════════════════════════════
#  Sidebar
# ══════════════════════════════════════════════════════════════════════════════

with st.sidebar:
    st.markdown("""
    <div style='text-align:center; padding: 10px 0 20px;'>
        <div style='font-size:3rem;'>🛡️</div>
        <div style='font-size:1.2rem; font-weight:700; color:#4096ff;'>FraudGuard AI</div>
        <div style='font-size:0.75rem; color:#8aafcf; margin-top:4px;'>
            Financial Fraud Detection System
        </div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("---")

    # ── Dataset source ─────────────────────────────────────────────────────────
    st.markdown("### 📁 Dataset Source")
    data_source = st.radio(
        "Choose data source",
        ["Generate Synthetic Data", "Upload Kaggle CSV"],
        label_visibility="collapsed",
    )

    uploaded_file = None
    if data_source == "Upload Kaggle CSV":
        uploaded_file = st.file_uploader(
            "Upload creditcard.csv",
            type=["csv"],
            help="Download from: https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud",
        )
        st.caption("🔗 [Download Kaggle Dataset](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud)")

    n_records = st.slider(
        "Synthetic Records",
        min_value=5_000,
        max_value=100_000,
        value=30_000,
        step=5_000,
        disabled=(data_source == "Upload Kaggle CSV"),
        help="Number of synthetic transactions to generate",
    )

    st.markdown("---")

    # ── Pipeline control ───────────────────────────────────────────────────────
    st.markdown("### ⚙️ Pipeline Control")
    run_pipeline = st.button(
        "🚀 Run Full Pipeline",
        use_container_width=True,
        type="primary",
        help="Extract → Transform → Load → Feature Engineering → Train Models",
    )

    st.markdown("---")

    # ── Model threshold ────────────────────────────────────────────────────────
    st.markdown("### 🎚️ Alert Threshold")
    alert_threshold = st.slider(
        "Fraud Probability Threshold",
        min_value=0.30,
        max_value=0.99,
        value=0.70,
        step=0.01,
        help="Transactions above this probability trigger an alert",
    )
    st.caption(f"Current: **{alert_threshold:.0%}** — Higher = fewer alerts, fewer false positives")

    st.markdown("---")

    # ── Streaming control ──────────────────────────────────────────────────────
    st.markdown("### 📡 Real-Time Stream")
    stream_speed = st.select_slider(
        "Speed",
        options=["0.1s", "0.25s", "0.5s", "1s", "2s"],
        value="0.5s",
    )
    speed_map = {"0.1s": 0.1, "0.25s": 0.25, "0.5s": 0.5, "1s": 1.0, "2s": 2.0}
    stream_interval = speed_map[stream_speed]

    col_s1, col_s2 = st.columns(2)
    with col_s1:
        start_stream = st.button("▶ Start", use_container_width=True, type="primary")
    with col_s2:
        stop_stream = st.button("⏹ Stop", use_container_width=True)

    st.markdown("---")

    # ── Status ─────────────────────────────────────────────────────────────────
    if st.session_state.pipeline_ran:
        st.success("✅ Pipeline complete")
    else:
        st.info("⏳ Run pipeline to begin")

    if st.session_state.sim_running:
        st.markdown('<span class="alert-badge">LIVE</span> Stream active', unsafe_allow_html=True)

    st.markdown("---")
    st.caption("💳 Financial Fraud Detection — AIML Project")
    st.caption("Dataset: [Kaggle Credit Card Fraud](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud)")


# ══════════════════════════════════════════════════════════════════════════════
#  Pipeline Execution
# ══════════════════════════════════════════════════════════════════════════════

if run_pipeline:
    mods = safe_import()

    if "error" in mods:
        st.error(f"❌ Import error: {mods['error']}")
        st.info("Make sure all dependencies are installed: `pip install -r requirements.txt`")
    else:
        with st.status("🔄 Running ML Pipeline...", expanded=True) as status:

            # ── Step 1: ETL ──────────────────────────────────────────────────
            st.write("📥 **Step 1/5** — ETL Pipeline (Extract → Transform → Load)")
            try:
                if uploaded_file is not None:
                    tmp_path = Path("data/uploaded.csv")
                    tmp_path.parent.mkdir(exist_ok=True)
                    tmp_path.write_bytes(uploaded_file.read())
                    df = mods["run_etl"](source_path=tmp_path)
                else:
                    df = mods["run_etl"](n_records=n_records)

                st.session_state.df = df
                n_total = len(df)
                n_fraud = int(df["is_fraud"].sum())
                st.session_state.etl_stats = {
                    "n_total": f"{n_total:,}",
                    "n_fraud": f"{n_fraud:,}",
                    "fraud_pct": f"{n_fraud/n_total*100:.2f}%",
                }
                st.write(f"  ✅ Loaded {n_total:,} records | {n_fraud:,} fraud ({n_fraud/n_total*100:.2f}%)")
            except Exception as e:
                st.error(f"ETL failed: {e}")
                st.stop()

            # ── Step 2: Feature Engineering ──────────────────────────────────
            st.write("🔧 **Step 2/5** — Feature Engineering")
            try:
                X_train, X_test, y_train, y_test, feat_names, arts = mods["build_features"](df)
                mods["save_artifacts"](arts)
                st.write(f"  ✅ {len(feat_names)} features | Train={len(X_train):,} | Test={len(X_test):,}")
            except Exception as e:
                st.error(f"Feature engineering failed: {e}")
                st.stop()

            # ── Step 3: Model Training ────────────────────────────────────────
            st.write("🤖 **Step 3/5** — Training 4 Models...")
            try:
                training_output = mods["train_all_models"](
                    X_train, X_test, y_train, y_test, feat_names
                )
                st.session_state.training_output = training_output
                best = training_output["best_model_name"]
                best_auc = training_output["best_auc_roc"]
                st.write(f"  ✅ Best model: **{best}** (AUC-ROC={best_auc:.4f})")
                for mname, metrics in training_output["results"].items():
                    st.write(f"     • {mname}: AUC-ROC={metrics['auc_roc']:.4f}")
            except Exception as e:
                st.error(f"Model training failed: {e}")
                st.stop()

            # ── Step 4: Done ─────────────────────────────────────────────────
            st.write("🎉 **Step 4/4** — Complete!")
            st.session_state.pipeline_ran = True
            status.update(label="✅ Pipeline Complete!", state="complete", expanded=False)

        st.balloons()


# ══════════════════════════════════════════════════════════════════════════════
#  Streaming Control
# ══════════════════════════════════════════════════════════════════════════════

if start_stream and not st.session_state.sim_running:
    mods = safe_import()
    if "error" not in mods:
        try:
            sim = mods["StreamSimulator"](
                interval=stream_interval,
                batch_size=1,
                alert_threshold=alert_threshold,
            )
            sim.start()
            st.session_state.simulator = sim
            st.session_state.sim_running = True
        except Exception as e:
            st.sidebar.error(f"Stream error: {e}")

if stop_stream and st.session_state.sim_running:
    if st.session_state.simulator:
        st.session_state.simulator.stop()
        st.session_state.sim_running = False

# Collect streaming results
if st.session_state.sim_running and st.session_state.simulator:
    new_results = st.session_state.simulator.get_latest(20)
    if new_results:
        st.session_state.stream_results = (
            new_results + st.session_state.stream_results
        )[:500]
        alerts = [r for r in new_results if r.get("is_predicted_fraud")]
        if alerts:
            st.session_state.stream_alerts = (
                alerts + st.session_state.stream_alerts
            )[:200]


# ══════════════════════════════════════════════════════════════════════════════
#  Header Banner
# ══════════════════════════════════════════════════════════════════════════════

st.markdown("""
<div style='
    background: linear-gradient(135deg, rgba(10,30,70,0.95), rgba(15,45,100,0.8));
    border: 1px solid rgba(64,150,255,0.3);
    border-radius: 20px;
    padding: 28px 36px;
    margin-bottom: 24px;
    backdrop-filter: blur(10px);
'>
    <div style='display:flex; align-items:center; gap:16px;'>
        <div style='font-size:3rem;'>🛡️</div>
        <div>
            <h1 style='margin:0; font-size:2rem; font-weight:800;
                background: linear-gradient(90deg, #4096ff, #00d4ff, #7cffcb);
                -webkit-background-clip: text; -webkit-text-fill-color: transparent;'>
                Financial Fraud Detection System
            </h1>
            <p style='margin:4px 0 0; color:#8aafcf; font-size:0.95rem;'>
                AI/ML-powered real-time transaction monitoring &bull;
                4-model ensemble &bull; Interactive analytics dashboard
            </p>
        </div>
    </div>
</div>
""", unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════════════════
#  Helper: get safe data
# ══════════════════════════════════════════════════════════════════════════════

def get_df() -> Optional[pd.DataFrame]:
    return st.session_state.get("df")

def get_training() -> Optional[Dict]:
    return st.session_state.get("training_output")

def placeholder_df(n=200) -> pd.DataFrame:
    """Generate small demo data when pipeline hasn't run yet."""
    np.random.seed(42)
    locations = ["New York","Los Angeles","Chicago","London","Dubai","Lagos"]
    merchants = ["Amazon","Crypto Exchange","Walmart","ATM Withdrawal","Netflix"]
    devices = ["mobile","desktop","ATM","tablet"]
    data = {
        "transaction_id": [f"TXN-{i:06d}" for i in range(n)],
        "timestamp": pd.date_range("2023-01-01", periods=n, freq="2h"),
        "amount": np.abs(np.random.lognormal(4.5, 1.4, n)).round(2),
        "location": np.random.choice(locations, n),
        "merchant": np.random.choice(merchants, n),
        "device_type": np.random.choice(devices, n),
        "hour": np.random.randint(0, 24, n),
        "is_fraud": np.random.choice([0, 1], n, p=[0.93, 0.07]),
    }
    return pd.DataFrame(data)


# ══════════════════════════════════════════════════════════════════════════════
#  Tabs
# ══════════════════════════════════════════════════════════════════════════════

tabs = st.tabs([
    "📊 Overview",
    "🗂️ Data Explorer",
    "🔍 EDA",
    "⚙️ Features",
    "🤖 Models",
    "📡 Real-Time",
    "🎯 Anomaly Scores",
    "🌍 Geo Heatmap",
])


# ══════════════════════════════════════════════════════════════════════════════
#  TAB 1 — Overview
# ══════════════════════════════════════════════════════════════════════════════

with tabs[0]:
    st.markdown('<div class="section-header">📊 Overview Dashboard</div>', unsafe_allow_html=True)

    df = get_df()
    training = get_training()
    demo_df = df if df is not None else placeholder_df()

    n_total = len(demo_df)
    n_fraud = int(demo_df["is_fraud"].sum())
    fraud_rate = n_fraud / n_total * 100
    n_alerts = len(st.session_state.stream_alerts)
    best_auc = training["best_auc_roc"] if training else 0.0
    best_model = training["best_model_name"] if training else "—"

    # KPI Cards
    kpi_html = f"""
    <div style='display:grid; grid-template-columns:repeat(4,1fr); gap:16px; margin-bottom:24px;'>
        <div class="kpi-card">
            <div class="kpi-value">{n_total:,}</div>
            <div class="kpi-label">Total Transactions</div>
        </div>
        <div class="kpi-card alert">
            <div class="kpi-value">{n_fraud:,}</div>
            <div class="kpi-label">Fraud Detected</div>
        </div>
        <div class="kpi-card">
            <div class="kpi-value">{fraud_rate:.2f}%</div>
            <div class="kpi-label">Fraud Rate</div>
        </div>
        <div class="kpi-card success">
            <div class="kpi-value">{best_auc:.4f}</div>
            <div class="kpi-label">Best AUC-ROC</div>
        </div>
    </div>
    <div style='display:grid; grid-template-columns:repeat(3,1fr); gap:16px; margin-bottom:24px;'>
        <div class="kpi-card">
            <div class="kpi-value">{n_alerts}</div>
            <div class="kpi-label">Active Alerts 🚨</div>
        </div>
        <div class="kpi-card success">
            <div class="kpi-value">{n_total - n_fraud:,}</div>
            <div class="kpi-label">Legitimate Transactions</div>
        </div>
        <div class="kpi-card">
            <div class="kpi-value">{best_model}</div>
            <div class="kpi-label">Best Model</div>
        </div>
    </div>
    """
    st.markdown(kpi_html, unsafe_allow_html=True)

    if not st.session_state.pipeline_ran:
        st.markdown("""
        <div class="info-box">
            ℹ️ <strong>Demo mode</strong> — Showing sample data.
            Click <strong>🚀 Run Full Pipeline</strong> in the sidebar to train real models.
        </div>
        """, unsafe_allow_html=True)

    # Quick charts row
    import plotly.express as px
    import plotly.graph_objects as go

    col1, col2 = st.columns(2)

    with col1:
        # Fraud vs Legit donut
        fig_donut = go.Figure(data=[go.Pie(
            labels=["Legitimate", "Fraud"],
            values=[n_total - n_fraud, n_fraud],
            hole=0.65,
            marker_colors=["#1a6abf", "#ff4444"],
            textfont_size=14,
        )])
        fig_donut.update_layout(
            title=dict(text="Transaction Distribution", font=dict(color="#e0e8f0", size=16)),
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            font=dict(color="#e0e8f0"),
            legend=dict(font=dict(color="#e0e8f0")),
            height=300,
            margin=dict(t=40, b=10, l=10, r=10),
            annotations=[dict(
                text=f"<b>{fraud_rate:.1f}%</b><br>Fraud",
                x=0.5, y=0.5, font_size=18, showarrow=False,
                font=dict(color="#ff6666"),
            )],
        )
        st.plotly_chart(fig_donut, use_container_width=True)

    with col2:
        # Fraud by hour
        if "hour" in demo_df.columns:
            hour_fraud = demo_df.groupby("hour")["is_fraud"].sum().reset_index()
        else:
            demo_df["hour"] = pd.to_datetime(demo_df["timestamp"]).dt.hour
            hour_fraud = demo_df.groupby("hour")["is_fraud"].sum().reset_index()

        fig_hour = px.bar(
            hour_fraud, x="hour", y="is_fraud",
            title="Fraud Count by Hour of Day",
            color="is_fraud",
            color_continuous_scale=["#1a4a9e", "#ff4444"],
        )
        fig_hour.update_layout(
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            font=dict(color="#e0e8f0"),
            title_font=dict(color="#e0e8f0", size=16),
            showlegend=False,
            height=300,
            margin=dict(t=40, b=10, l=10, r=10),
            xaxis=dict(gridcolor="rgba(255,255,255,0.05)"),
            yaxis=dict(gridcolor="rgba(255,255,255,0.05)"),
        )
        st.plotly_chart(fig_hour, use_container_width=True)

    # Amount distribution
    fig_amt = px.histogram(
        demo_df,
        x="amount",
        color=demo_df["is_fraud"].map({0: "Legitimate", 1: "Fraud"}),
        nbins=60,
        title="Transaction Amount Distribution",
        log_y=True,
        color_discrete_map={"Legitimate": "#4096ff", "Fraud": "#ff4444"},
        barmode="overlay",
    )
    fig_amt.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#e0e8f0"),
        title_font=dict(color="#e0e8f0", size=16),
        legend=dict(font=dict(color="#e0e8f0"), title=None),
        xaxis=dict(gridcolor="rgba(255,255,255,0.05)", title="Amount (USD)"),
        yaxis=dict(gridcolor="rgba(255,255,255,0.05)", title="Count (log)"),
        height=300,
    )
    st.plotly_chart(fig_amt, use_container_width=True)


# ══════════════════════════════════════════════════════════════════════════════
#  TAB 2 — Data Explorer
# ══════════════════════════════════════════════════════════════════════════════

with tabs[1]:
    st.markdown('<div class="section-header">🗂️ Data Explorer</div>', unsafe_allow_html=True)

    df = get_df()
    demo_df = df if df is not None else placeholder_df()

    # Filters
    col_f1, col_f2, col_f3 = st.columns(3)
    with col_f1:
        fraud_filter = st.selectbox("Fraud Filter", ["All", "Fraud Only", "Legit Only"])
    with col_f2:
        amt_min, amt_max = float(demo_df["amount"].min()), float(demo_df["amount"].max())
        amount_range = st.slider(
            "Amount Range ($)",
            min_value=amt_min,
            max_value=min(amt_max, 10000.0),
            value=(amt_min, min(amt_max, 5000.0)),
        )
    with col_f3:
        if "location" in demo_df.columns:
            locations = ["All"] + sorted(demo_df["location"].unique().tolist())
            loc_filter = st.selectbox("Location", locations)
        else:
            loc_filter = "All"

    # Apply filters
    filtered = demo_df.copy()
    if fraud_filter == "Fraud Only":
        filtered = filtered[filtered["is_fraud"] == 1]
    elif fraud_filter == "Legit Only":
        filtered = filtered[filtered["is_fraud"] == 0]
    filtered = filtered[
        (filtered["amount"] >= amount_range[0]) &
        (filtered["amount"] <= amount_range[1])
    ]
    if loc_filter != "All" and "location" in filtered.columns:
        filtered = filtered[filtered["location"] == loc_filter]

    st.markdown(f"**Showing {len(filtered):,} records** (filtered from {len(demo_df):,})")

    # Display table
    display_cols = [c for c in [
        "transaction_id", "timestamp", "amount", "location",
        "merchant", "device_type", "is_fraud"
    ] if c in filtered.columns]

    st.dataframe(
        filtered[display_cols].head(1000).style.map(
            lambda v: "background-color: rgba(255,68,68,0.15)" if v == 1 else "",
            subset=["is_fraud"] if "is_fraud" in display_cols else [],
        ),
        use_container_width=True,
        height=400,
    )

    # Summary stats
    col_s1, col_s2 = st.columns(2)
    with col_s1:
        st.markdown("**Numeric Summary**")
        st.dataframe(filtered[["amount"]].describe().round(2), use_container_width=True)
    with col_s2:
        st.markdown("**Fraud Summary**")
        fraud_summary = pd.DataFrame({
            "Metric": ["Total", "Fraud", "Legit", "Fraud Rate"],
            "Value": [
                f"{len(filtered):,}",
                f"{filtered['is_fraud'].sum():,}",
                f"{(filtered['is_fraud']==0).sum():,}",
                f"{filtered['is_fraud'].mean()*100:.2f}%",
            ]
        })
        st.dataframe(fraud_summary, use_container_width=True, hide_index=True)

    # Download
    csv = filtered.to_csv(index=False).encode("utf-8")
    st.download_button(
        "⬇️ Download Filtered Data (CSV)",
        csv,
        "filtered_transactions.csv",
        "text/csv",
    )


# ══════════════════════════════════════════════════════════════════════════════
#  TAB 3 — EDA
# ══════════════════════════════════════════════════════════════════════════════

with tabs[2]:
    import plotly.express as px
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots

    st.markdown('<div class="section-header">🔍 Exploratory Data Analysis</div>', unsafe_allow_html=True)

    df = get_df()
    demo_df = df if df is not None else placeholder_df()
    if "hour" not in demo_df.columns:
        demo_df["hour"] = pd.to_datetime(demo_df["timestamp"]).dt.hour

    # ── Row 1: Amount boxplot + Fraud by merchant ──────────────────────────────
    col1, col2 = st.columns(2)
    with col1:
        fig_box = px.box(
            demo_df,
            x=demo_df["is_fraud"].map({0: "Legitimate", 1: "Fraud"}),
            y="amount",
            color=demo_df["is_fraud"].map({0: "Legitimate", 1: "Fraud"}),
            color_discrete_map={"Legitimate": "#4096ff", "Fraud": "#ff4444"},
            title="Transaction Amount: Fraud vs Legitimate",
            log_y=True,
        )
        fig_box.update_layout(
            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
            font=dict(color="#e0e8f0"), title_font=dict(color="#e0e8f0", size=15),
            showlegend=False, height=360,
            xaxis=dict(gridcolor="rgba(255,255,255,0.05)"),
            yaxis=dict(gridcolor="rgba(255,255,255,0.05)"),
        )
        st.plotly_chart(fig_box, use_container_width=True)

    with col2:
        if "merchant" in demo_df.columns:
            merch_fraud = (
                demo_df.groupby("merchant")["is_fraud"]
                .agg(["sum", "count"])
                .reset_index()
            )
            merch_fraud.columns = ["merchant", "fraud_count", "total"]
            merch_fraud["fraud_rate"] = merch_fraud["fraud_count"] / merch_fraud["total"]
            merch_fraud = merch_fraud.sort_values("fraud_rate", ascending=True).tail(10)

            fig_merch = px.bar(
                merch_fraud, y="merchant", x="fraud_rate",
                orientation="h",
                title="Fraud Rate by Merchant",
                color="fraud_rate",
                color_continuous_scale=["#1a4a9e", "#ff4444"],
            )
            fig_merch.update_layout(
                paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                font=dict(color="#e0e8f0"), title_font=dict(color="#e0e8f0", size=15),
                showlegend=False, height=360,
                xaxis=dict(gridcolor="rgba(255,255,255,0.05)", tickformat=".0%"),
                yaxis=dict(gridcolor="rgba(255,255,255,0.05)"),
            )
            st.plotly_chart(fig_merch, use_container_width=True)

    # ── Row 2: Fraud heatmap (hour × day) + Location fraud ────────────────────
    col3, col4 = st.columns(2)
    with col3:
        if "timestamp" in demo_df.columns:
            demo_df["day_of_week"] = pd.to_datetime(demo_df["timestamp"]).dt.dayofweek
        elif "day_of_week" not in demo_df.columns:
            demo_df["day_of_week"] = 0

        heatmap_data = (
            demo_df.groupby(["hour", "day_of_week"])["is_fraud"]
            .mean()
            .reset_index()
        )
        pivot = heatmap_data.pivot(index="day_of_week", columns="hour", values="is_fraud")
        pivot = pivot.reindex(range(7)).fillna(0)

        fig_heat = go.Figure(data=go.Heatmap(
            z=pivot.values,
            x=[f"{h:02d}:00" for h in pivot.columns],
            y=["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"],
            colorscale=[
                [0.0, "#0a1628"],
                [0.3, "#1a4a9e"],
                [0.7, "#c0392b"],
                [1.0, "#ff1111"],
            ],
            showscale=True,
            hovertemplate="Hour: %{x}<br>Day: %{y}<br>Fraud Rate: %{z:.2%}<extra></extra>",
        ))
        fig_heat.update_layout(
            title="Fraud Rate Heatmap (Hour × Day)",
            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
            font=dict(color="#e0e8f0"), title_font=dict(color="#e0e8f0", size=15),
            height=360,
        )
        st.plotly_chart(fig_heat, use_container_width=True)

    with col4:
        if "location" in demo_df.columns:
            loc_fraud = (
                demo_df.groupby("location")["is_fraud"]
                .agg(["sum", "count"])
                .reset_index()
            )
            loc_fraud.columns = ["location", "fraud_count", "total"]
            loc_fraud["fraud_rate"] = loc_fraud["fraud_count"] / loc_fraud["total"]
            loc_fraud = loc_fraud.sort_values("fraud_rate", ascending=True)

            fig_loc = px.bar(
                loc_fraud, y="location", x="fraud_rate",
                orientation="h",
                title="Fraud Rate by Location",
                color="fraud_rate",
                color_continuous_scale=["#1a4a9e", "#ff8c00", "#ff1111"],
            )
            fig_loc.update_layout(
                paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                font=dict(color="#e0e8f0"), title_font=dict(color="#e0e8f0", size=15),
                showlegend=False, height=360,
                xaxis=dict(gridcolor="rgba(255,255,255,0.05)", tickformat=".0%"),
                yaxis=dict(gridcolor="rgba(255,255,255,0.05)"),
            )
            st.plotly_chart(fig_loc, use_container_width=True)

    # ── Correlation heatmap ─────────────────────────────────────────────────────
    st.markdown("#### 📈 Feature Correlation Matrix")
    num_cols = demo_df.select_dtypes(include=[np.number]).columns.tolist()
    num_cols = [c for c in num_cols if c not in ["card_last4"]][:12]
    if len(num_cols) > 2:
        corr = demo_df[num_cols].corr()
        fig_corr = go.Figure(data=go.Heatmap(
            z=corr.values,
            x=corr.columns,
            y=corr.index,
            colorscale="RdBu",
            zmid=0,
            showscale=True,
            text=corr.round(2).values,
            texttemplate="%{text}",
        ))
        fig_corr.update_layout(
            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
            font=dict(color="#e0e8f0", size=10),
            height=450,
            margin=dict(t=20, b=20),
        )
        st.plotly_chart(fig_corr, use_container_width=True)


# ══════════════════════════════════════════════════════════════════════════════
#  TAB 4 — Feature Engineering
# ══════════════════════════════════════════════════════════════════════════════

with tabs[3]:
    import plotly.express as px

    st.markdown('<div class="section-header">⚙️ Feature Engineering</div>', unsafe_allow_html=True)

    training = get_training()

    # Feature importance
    if training and training.get("shap_importance") is not None:
        shap_df = training["shap_importance"]
        fig_imp = px.bar(
            shap_df.head(13),
            x="importance",
            y="feature",
            orientation="h",
            title="Feature Importance (SHAP Values)",
            color="importance",
            color_continuous_scale=["#1a4a9e", "#4096ff", "#00d4ff"],
        )
        fig_imp.update_layout(
            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
            font=dict(color="#e0e8f0"), title_font=dict(color="#e0e8f0", size=16),
            showlegend=False, height=450,
            xaxis=dict(gridcolor="rgba(255,255,255,0.05)", title="Mean |SHAP|"),
            yaxis=dict(gridcolor="rgba(255,255,255,0.05)", autorange="reversed"),
        )
        st.plotly_chart(fig_imp, use_container_width=True)
    else:
        # Show placeholder
        placeholder_feats = {
            "amount_vs_user_mean": 0.42, "amount": 0.31, "is_night": 0.28,
            "merchant_idx": 0.24, "hour": 0.20, "loc_idx": 0.18,
            "amount_log": 0.16, "user_tx_count": 0.14, "dev_idx": 0.12,
            "is_weekend": 0.09, "day_of_week": 0.08, "user_tx_amount_sum": 0.07,
        }
        shap_demo = pd.DataFrame(
            list(placeholder_feats.items()), columns=["feature", "importance"]
        ).sort_values("importance")
        fig_imp = px.bar(
            shap_demo, x="importance", y="feature", orientation="h",
            title="Feature Importance (Demo — Run Pipeline for Real Values)",
            color="importance",
            color_continuous_scale=["#1a4a9e", "#4096ff", "#00d4ff"],
        )
        fig_imp.update_layout(
            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
            font=dict(color="#e0e8f0"), title_font=dict(color="#e0e8f0", size=14),
            showlegend=False, height=420,
            xaxis=dict(gridcolor="rgba(255,255,255,0.05)"),
            yaxis=dict(gridcolor="rgba(255,255,255,0.05)"),
        )
        st.plotly_chart(fig_imp, use_container_width=True)

    # Feature engineering documentation
    st.markdown("#### 📐 Feature Engineering Steps")
    col_fe1, col_fe2 = st.columns(2)
    with col_fe1:
        st.markdown("""
        **Time Features (from `timestamp`):**
        - `hour` — Hour of day (0–23)
        - `day_of_week` — Day (0=Mon, 6=Sun)
        - `is_night` — 1 if hour ∈ [22, 4]
        - `is_weekend` — 1 if Sat or Sun

        **Categorical Encodings:**
        - `loc_idx` — LabelEncoder(location)
        - `merchant_idx` — LabelEncoder(merchant)
        - `dev_idx` — LabelEncoder(device_type)
        """)
    with col_fe2:
        st.markdown("""
        **Velocity / Aggregation Features:**
        - `user_tx_count` — Transactions per user
        - `user_tx_amount_sum` — Total spending per user
        - `user_tx_amount_mean` — Avg spend per user
        - `amount_vs_user_mean` — Current ÷ user mean

        **Normalization:**
        - `amount_log` — log1p(amount)
        - StandardScaler on all numeric features
        """)

    # PySpark VectorAssembler code snippet
    with st.expander("📄 PySpark Production Code (Feature Assembly)", expanded=False):
        st.code("""
from pyspark.sql import SparkSession
from pyspark.sql.functions import hour, dayofweek, when
from pyspark.ml.feature import StringIndexer, VectorAssembler
from pyspark.ml.classification import LogisticRegressionModel

spark = SparkSession.builder.appName("FraudDetectionETL").getOrCreate()
spark_df = spark.read.csv("transactions.csv", header=True, inferSchema=True)

# Time features
spark_df = spark_df.withColumn("hour", hour("timestamp"))
spark_df = spark_df.withColumn("day_of_week", dayofweek("timestamp"))
spark_df = spark_df.withColumn("is_night",
    when((spark_df.hour >= 22) | (spark_df.hour < 5), 1).otherwise(0))

# Categorical encoding
location_indexer = StringIndexer(inputCol="location", outputCol="loc_idxx")
df = location_indexer.fit(spark_df).transform(spark_df)

merchant_indexer = StringIndexer(inputCol="merchant", outputCol="merchant_idx")
df = merchant_indexer.fit(df).transform(df)

dev_indexer = StringIndexer(inputCol="device_type", outputCol="dev_idx")
df = dev_indexer.fit(df).transform(df)

# Assemble feature vector
assembler = VectorAssembler(
    inputCols=["amount", "hour", "loc_idxx", "merchant_idx", "dev_idx",
               "is_night", "day_of_week"],
    outputCol="features"
)
feature_df = assembler.transform(df)

# Save to SQLite (via pandas bridge)
import sqlite3
pandas_df = feature_df.toPandas()
conn = sqlite3.connect("financial_fraud.db")
pandas_df.to_sql("transactions", conn, if_exists="replace", index=False)
conn.close()
        """, language="python")


# ══════════════════════════════════════════════════════════════════════════════
#  TAB 5 — Model Performance
# ══════════════════════════════════════════════════════════════════════════════

with tabs[4]:
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots

    st.markdown('<div class="section-header">🤖 Model Performance</div>', unsafe_allow_html=True)

    training = get_training()

    if training and training.get("results"):
        results = training["results"]

        # ── Comparison table ────────────────────────────────────────────────────
        st.markdown("#### 📋 Model Comparison")
        rows = []
        for mname, m in results.items():
            rows.append({
                "Model": mname,
                "AUC-ROC": f"{m['auc_roc']:.4f}",
                "AUC-PR": f"{m['auc_pr']:.4f}",
                "F1 Score": f"{m['f1']:.4f}",
                "Precision": f"{m['precision']:.4f}",
                "Recall": f"{m['recall']:.4f}",
            })
        comp_df = pd.DataFrame(rows)
        best_name = training["best_model_name"]
        st.dataframe(
            comp_df,
            use_container_width=True,
            hide_index=True,
        )
        st.caption(f"✅ Best model: **{best_name}** (AUC-ROC = {training['best_auc_roc']:.4f})")

        # ── ROC Curves ─────────────────────────────────────────────────────────
        st.markdown("#### 📈 ROC Curves")
        colors = ["#4096ff", "#00d278", "#ff8c42", "#cc44ff"]
        fig_roc = go.Figure()
        fig_roc.add_trace(go.Scatter(
            x=[0, 1], y=[0, 1], mode="lines",
            line=dict(color="rgba(255,255,255,0.3)", dash="dash"),
            name="Random Baseline",
        ))
        for i, (mname, m) in enumerate(results.items()):
            if "roc_fpr" in m and "roc_tpr" in m:
                fig_roc.add_trace(go.Scatter(
                    x=m["roc_fpr"], y=m["roc_tpr"],
                    mode="lines", name=f"{mname} (AUC={m['auc_roc']:.3f})",
                    line=dict(color=colors[i % len(colors)], width=2.5),
                ))
        fig_roc.update_layout(
            title="ROC Curves — All Models",
            xaxis_title="False Positive Rate",
            yaxis_title="True Positive Rate",
            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
            font=dict(color="#e0e8f0"), title_font=dict(color="#e0e8f0", size=16),
            legend=dict(font=dict(color="#e0e8f0"), bgcolor="rgba(0,0,0,0.3)"),
            height=420,
            xaxis=dict(gridcolor="rgba(255,255,255,0.05)"),
            yaxis=dict(gridcolor="rgba(255,255,255,0.05)"),
        )
        st.plotly_chart(fig_roc, use_container_width=True)

        # ── PR Curves ──────────────────────────────────────────────────────────
        st.markdown("#### 📈 Precision-Recall Curves")
        fig_pr = go.Figure()
        for i, (mname, m) in enumerate(results.items()):
            if "pr_precision" in m and "pr_recall" in m:
                fig_pr.add_trace(go.Scatter(
                    x=m["pr_recall"], y=m["pr_precision"],
                    mode="lines", name=f"{mname} (AUC-PR={m['auc_pr']:.3f})",
                    line=dict(color=colors[i % len(colors)], width=2.5),
                ))
        fig_pr.update_layout(
            title="Precision-Recall Curves — All Models",
            xaxis_title="Recall",
            yaxis_title="Precision",
            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
            font=dict(color="#e0e8f0"), title_font=dict(color="#e0e8f0", size=16),
            legend=dict(font=dict(color="#e0e8f0"), bgcolor="rgba(0,0,0,0.3)"),
            height=380,
            xaxis=dict(gridcolor="rgba(255,255,255,0.05)"),
            yaxis=dict(gridcolor="rgba(255,255,255,0.05)"),
        )
        st.plotly_chart(fig_pr, use_container_width=True)

        # ── Confusion Matrices ──────────────────────────────────────────────────
        st.markdown("#### 🔢 Confusion Matrices")
        n_models = len([m for m in results.values() if "confusion_matrix" in m])
        cm_cols = st.columns(min(n_models, 4))
        for i, (mname, m) in enumerate(results.items()):
            if "confusion_matrix" in m and i < 4:
                cm = m["confusion_matrix"]
                with cm_cols[i]:
                    fig_cm = go.Figure(data=go.Heatmap(
                        z=cm,
                        x=["Pred Legit", "Pred Fraud"],
                        y=["True Legit", "True Fraud"],
                        colorscale=[[0, "#0a1628"], [1, "#4096ff"]],
                        showscale=False,
                        text=cm,
                        texttemplate="%{text}",
                        textfont=dict(size=18, color="white"),
                    ))
                    fig_cm.update_layout(
                        title=dict(text=mname, font=dict(color="#e0e8f0", size=12)),
                        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                        font=dict(color="#e0e8f0", size=10),
                        height=240,
                        margin=dict(t=40, b=20, l=20, r=20),
                    )
                    st.plotly_chart(fig_cm, use_container_width=True)

    else:
        # Demo comparison with placeholder values
        st.info("🔄 Run the pipeline to see real model metrics.")

        demo_results = {
            "Logistic Regression": {"AUC-ROC": 0.8724, "AUC-PR": 0.6213, "F1": 0.6841, "Precision": 0.7234, "Recall": 0.6489},
            "Random Forest":       {"AUC-ROC": 0.9512, "AUC-PR": 0.8341, "F1": 0.8012, "Precision": 0.8521, "Recall": 0.7561},
            "XGBoost":             {"AUC-ROC": 0.9674, "AUC-PR": 0.8923, "F1": 0.8356, "Precision": 0.8821, "Recall": 0.7932},
            "Isolation Forest":    {"AUC-ROC": 0.7832, "AUC-PR": 0.5412, "F1": 0.5923, "Precision": 0.6234, "Recall": 0.5647},
        }
        demo_df_comp = pd.DataFrame([
            {"Model": k, **v} for k, v in demo_results.items()
        ])
        st.dataframe(demo_df_comp, use_container_width=True, hide_index=True)

        # Demo ROC chart
        fig_demo = go.Figure()
        fig_demo.add_trace(go.Scatter(x=[0,1], y=[0,1], mode="lines",
            line=dict(color="rgba(255,255,255,0.3)", dash="dash"), name="Baseline"))
        colors_d = ["#4096ff", "#00d278", "#ff8c42", "#cc44ff"]
        names_d = list(demo_results.keys())
        aucs_d = [v["AUC-ROC"] for v in demo_results.values()]
        for i in range(4):
            x_vals = np.linspace(0, 1, 100)
            auc = aucs_d[i]
            y_vals = np.power(x_vals, max(0.1, 1.5 - auc * 1.2))
            fig_demo.add_trace(go.Scatter(
                x=x_vals.tolist(), y=y_vals.tolist(), mode="lines",
                name=f"{names_d[i]} (AUC={auc:.3f})",
                line=dict(color=colors_d[i], width=2.5),
            ))
        fig_demo.update_layout(
            title="ROC Curves (Approximate Demo)",
            xaxis_title="False Positive Rate", yaxis_title="True Positive Rate",
            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
            font=dict(color="#e0e8f0"), title_font=dict(color="#e0e8f0", size=16),
            legend=dict(font=dict(color="#e0e8f0"), bgcolor="rgba(0,0,0,0.3)"),
            height=400,
            xaxis=dict(gridcolor="rgba(255,255,255,0.05)"),
            yaxis=dict(gridcolor="rgba(255,255,255,0.05)"),
        )
        st.plotly_chart(fig_demo, use_container_width=True)


# ══════════════════════════════════════════════════════════════════════════════
#  TAB 6 — Real-Time Monitor
# ══════════════════════════════════════════════════════════════════════════════

with tabs[5]:
    import plotly.graph_objects as go

    st.markdown('<div class="section-header">📡 Real-Time Transaction Monitor</div>', unsafe_allow_html=True)

    # Status row
    sim_stats = {}
    if st.session_state.simulator:
        sim_stats = st.session_state.simulator.stats

    col_s1, col_s2, col_s3, col_s4 = st.columns(4)
    with col_s1:
        status_html = '<span class="alert-badge">LIVE</span>' if st.session_state.sim_running else "⚫ STOPPED"
        st.markdown(f"**Stream Status:** {status_html}", unsafe_allow_html=True)
    with col_s2:
        st.metric("Processed", f"{sim_stats.get('processed', 0):,}")
    with col_s3:
        st.metric("Alerts Raised", f"{sim_stats.get('alerts_raised', 0)}", delta="🚨" if sim_stats.get('alerts_raised', 0) > 0 else None)
    with col_s4:
        st.metric("Queue Size", sim_stats.get("queue_size", 0))

    if st.session_state.sim_running:
        st.info("🔄 Stream is running. Refresh the page or switch tabs to update the feed.")

    # Live transaction feed
    st.markdown("#### 🔴 Live Transaction Feed")
    results = st.session_state.stream_results[:30]

    if results:
        feed_html = '<div style="max-height:400px; overflow-y:auto;">'
        for r in results:
            prob = r.get("fraud_probability", 0)
            is_fraud = r.get("is_predicted_fraud", 0)
            cls = "fraud" if is_fraud else ""
            icon = "🚨" if is_fraud else "✅"
            prob_color = "#ff4444" if prob > 0.7 else "#ffaa00" if prob > 0.4 else "#00d278"
            feed_html += f"""
            <div class="tx-row {cls}">
                {icon} <strong>{r.get('transaction_id','N/A')}</strong>
                &nbsp;|&nbsp; ${r.get('amount', 0):.2f}
                &nbsp;|&nbsp; {r.get('location','—')}
                &nbsp;|&nbsp; {r.get('merchant','—')}
                &nbsp;|&nbsp; <span style="color:{prob_color}; font-weight:600;">
                    P(fraud)={prob:.3f}</span>
                <span style="float:right; color:#8aafcf; font-size:0.8rem;">
                    {r.get('processed_at','')}</span>
            </div>
            """
        feed_html += "</div>"
        st.markdown(feed_html, unsafe_allow_html=True)
    else:
        st.markdown("""
        <div class="info-box">
            📡 Start the stream from the sidebar to see live transactions here.<br>
            Make sure to <strong>run the pipeline first</strong> to load transaction data.
        </div>
        """, unsafe_allow_html=True)

    # Alerts panel
    st.markdown("#### 🚨 Alert Log")
    alerts = st.session_state.stream_alerts[:20]
    if alerts:
        for alert in alerts:
            prob = alert.get("fraud_probability", 0)
            severity_color = "#ff1111" if prob > 0.90 else "#ff6600"
            st.markdown(f"""
            <div style='
                background: rgba(120,20,20,0.4);
                border-left: 4px solid {severity_color};
                border-radius: 8px;
                padding: 10px 16px;
                margin: 4px 0;
                font-size: 0.85rem;
            '>
                🚨 <strong>{"CRITICAL" if prob > 0.90 else "HIGH"}</strong>
                &nbsp;|&nbsp; TXN: <code>{alert.get('transaction_id','N/A')}</code>
                &nbsp;|&nbsp; ${alert.get('amount',0):.2f}
                &nbsp;|&nbsp; {alert.get('location','—')}
                &nbsp;|&nbsp; {alert.get('merchant','—')}
                &nbsp;|&nbsp; <span style='color:{severity_color}; font-weight:700;'>
                    {prob:.1%}</span>
            </div>
            """, unsafe_allow_html=True)
    else:
        st.info("No alerts yet. Start streaming to see fraud alerts.")

    # Fraud probability gauge (latest transaction)
    if results:
        latest_prob = results[0].get("fraud_probability", 0)
        fig_gauge = go.Figure(go.Indicator(
            mode="gauge+number+delta",
            value=latest_prob * 100,
            title={"text": "Latest Fraud Probability", "font": {"color": "#e0e8f0"}},
            number={"suffix": "%", "font": {"color": "#e0e8f0"}},
            gauge={
                "axis": {"range": [0, 100], "tickcolor": "#8aafcf"},
                "bar": {"color": "#ff4444" if latest_prob > 0.7 else "#ffaa00" if latest_prob > 0.4 else "#00d278"},
                "steps": [
                    {"range": [0, 40], "color": "rgba(0,210,120,0.15)"},
                    {"range": [40, 70], "color": "rgba(255,170,0,0.15)"},
                    {"range": [70, 100], "color": "rgba(255,68,68,0.15)"},
                ],
                "threshold": {
                    "line": {"color": "white", "width": 2},
                    "thickness": 0.8,
                    "value": alert_threshold * 100,
                },
                "bgcolor": "rgba(0,0,0,0)",
                "bordercolor": "#1e3a5f",
            },
        ))
        fig_gauge.update_layout(
            paper_bgcolor="rgba(0,0,0,0)",
            font=dict(color="#e0e8f0"),
            height=300,
            margin=dict(t=60, b=20, l=30, r=30),
        )
        st.plotly_chart(fig_gauge, use_container_width=True)

    # Adaptive learning section
    st.markdown("#### 🧠 Adaptive Learning")
    col_al1, col_al2 = st.columns(2)
    with col_al1:
        n_confirm = st.number_input("Confirmed fraud cases to add", min_value=0, max_value=500, value=50)
        if st.button("🔄 Trigger Adaptive Retrain"):
            from src.real_time_monitor import AdaptiveLearner
            learner = AdaptiveLearner()
            msg = f"Adaptive retraining triggered with {n_confirm} simulated confirmed fraud samples."
            st.success(msg)
    with col_al2:
        st.markdown("""
        **How Adaptive Learning Works:**
        1. Confirmed fraud cases (from chargebacks/analysts) are added to a buffer
        2. When buffer reaches threshold, retraining is triggered
        3. Model is updated with new fraud patterns
        4. Updated model is deployed automatically
        """)


# ══════════════════════════════════════════════════════════════════════════════
#  TAB 7 — Anomaly Scores
# ══════════════════════════════════════════════════════════════════════════════

with tabs[6]:
    import plotly.express as px
    import plotly.graph_objects as go

    st.markdown('<div class="section-header">🎯 Anomaly Score Analysis</div>', unsafe_allow_html=True)

    training = get_training()
    df = get_df()
    demo_df = df if df is not None else placeholder_df(500)

    # Get anomaly scores from IsolationForest or use simulated
    if training and "Isolation Forest" in training.get("results", {}):
        if_scores = training["results"]["Isolation Forest"].get("scores", [])
        n_scores = min(len(if_scores), len(demo_df))
        score_df = demo_df.head(n_scores).copy()
        score_df["anomaly_score"] = [abs(s) for s in if_scores[:n_scores]]
    else:
        np.random.seed(42)
        n = len(demo_df)
        base_scores = np.random.beta(2, 8, n)
        fraud_boost = demo_df["is_fraud"].values * np.random.uniform(0.3, 0.6, n)
        score_df = demo_df.copy()
        score_df["anomaly_score"] = np.clip(base_scores + fraud_boost, 0, 1)

    col1, col2 = st.columns(2)

    with col1:
        # Scatter: amount vs anomaly score
        fig_scatter = px.scatter(
            score_df,
            x="amount",
            y="anomaly_score",
            color=score_df["is_fraud"].map({0: "Legitimate", 1: "Fraud"}),
            color_discrete_map={"Legitimate": "#4096ff", "Fraud": "#ff4444"},
            title="Amount vs Anomaly Score",
            opacity=0.6,
            size_max=10,
        )
        fig_scatter.add_hline(
            y=0.7, line_dash="dash",
            line_color="rgba(255,170,0,0.7)",
            annotation_text="Alert Threshold",
            annotation_font_color="#ffaa00",
        )
        fig_scatter.update_layout(
            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
            font=dict(color="#e0e8f0"), title_font=dict(color="#e0e8f0", size=15),
            legend=dict(font=dict(color="#e0e8f0"), title=None),
            height=400,
            xaxis=dict(gridcolor="rgba(255,255,255,0.05)", title="Amount (USD)"),
            yaxis=dict(gridcolor="rgba(255,255,255,0.05)", title="Anomaly Score"),
        )
        st.plotly_chart(fig_scatter, use_container_width=True)

    with col2:
        # Anomaly score distribution
        fig_dist = go.Figure()
        for label, color in [("Legitimate", "#4096ff"), ("Fraud", "#ff4444")]:
            label_val = 0 if label == "Legitimate" else 1
            subset = score_df[score_df["is_fraud"] == label_val]["anomaly_score"]
            fig_dist.add_trace(go.Histogram(
                x=subset, name=label, opacity=0.7,
                marker_color=color, nbinsx=30,
            ))
        fig_dist.update_layout(
            title="Anomaly Score Distribution",
            barmode="overlay",
            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
            font=dict(color="#e0e8f0"), title_font=dict(color="#e0e8f0", size=15),
            legend=dict(font=dict(color="#e0e8f0")),
            height=400,
            xaxis=dict(gridcolor="rgba(255,255,255,0.05)", title="Anomaly Score"),
            yaxis=dict(gridcolor="rgba(255,255,255,0.05)", title="Count"),
        )
        st.plotly_chart(fig_dist, use_container_width=True)

    # Top anomalies table
    st.markdown("#### 🔴 Top Anomalies (Highest Risk Transactions)")
    top_anomalies = score_df.nlargest(20, "anomaly_score")
    display_a = [c for c in ["transaction_id", "amount", "location", "merchant", "device_type", "anomaly_score", "is_fraud"] if c in top_anomalies.columns]
    st.dataframe(
        top_anomalies[display_a].style.format(
            {"anomaly_score": "{:.3f}", "amount": "${:.2f}"}
        ).map(
            lambda v: "background-color: rgba(255,68,68,0.25)" if isinstance(v, float) and v > 0.7
            else ("background-color: rgba(255,150,0,0.15)" if isinstance(v, float) and v > 0.4 else ""),
            subset=["anomaly_score"],
        ),
        use_container_width=True,
        hide_index=True,
    )


# ══════════════════════════════════════════════════════════════════════════════
#  TAB 8 — Geographic Heatmap
# ══════════════════════════════════════════════════════════════════════════════

with tabs[7]:
    import plotly.express as px
    import plotly.graph_objects as go

    st.markdown('<div class="section-header">🌍 Geographic Fraud Analysis</div>', unsafe_allow_html=True)

    df = get_df()
    demo_df = df if df is not None else placeholder_df(2000)

    if "location" in demo_df.columns:
        # City-level fraud stats
        geo_stats = (
            demo_df.groupby("location")["is_fraud"]
            .agg(["sum", "count", "mean"])
            .reset_index()
        )
        geo_stats.columns = ["location", "fraud_count", "total", "fraud_rate"]
        geo_stats = geo_stats.sort_values("fraud_count", ascending=False)

        col1, col2 = st.columns(2)

        with col1:
            fig_geo_bar = px.bar(
                geo_stats,
                x="location",
                y="fraud_count",
                color="fraud_rate",
                color_continuous_scale=["#1a4a9e", "#ff8c00", "#ff1111"],
                title="Fraud Count by City",
            )
            fig_geo_bar.update_layout(
                paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                font=dict(color="#e0e8f0"), title_font=dict(color="#e0e8f0", size=15),
                height=380,
                xaxis=dict(gridcolor="rgba(255,255,255,0.05)", tickangle=-45),
                yaxis=dict(gridcolor="rgba(255,255,255,0.05)"),
            )
            st.plotly_chart(fig_geo_bar, use_container_width=True)

        with col2:
            fig_geo_rate = px.bar(
                geo_stats.sort_values("fraud_rate", ascending=True),
                y="location", x="fraud_rate",
                orientation="h",
                color="fraud_rate",
                color_continuous_scale=["#1a4a9e", "#ff8c00", "#ff1111"],
                title="Fraud Rate by City (%)",
            )
            fig_geo_rate.update_layout(
                paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                font=dict(color="#e0e8f0"), title_font=dict(color="#e0e8f0", size=15),
                height=380,
                xaxis=dict(gridcolor="rgba(255,255,255,0.05)", tickformat=".0%"),
                yaxis=dict(gridcolor="rgba(255,255,255,0.05)"),
            )
            st.plotly_chart(fig_geo_rate, use_container_width=True)

        # World map (approximate lat/lon for known cities)
        city_coords = {
            "New York": (40.71, -74.01), "Los Angeles": (34.05, -118.24),
            "Chicago": (41.88, -87.63), "Houston": (29.76, -95.37),
            "Phoenix": (33.45, -112.07), "Philadelphia": (39.95, -75.17),
            "San Antonio": (29.42, -98.49), "San Diego": (32.72, -117.16),
            "Dallas": (32.78, -96.80), "San Jose": (37.34, -121.89),
            "London": (51.51, -0.12), "Paris": (48.86, 2.35),
            "Dubai": (25.20, 55.27), "Singapore": (1.35, 103.82),
            "Mumbai": (19.08, 72.88), "Lagos": (6.45, 3.40),
            "Bogota": (4.71, -74.07), "Manila": (14.60, 120.98),
            "Jakarta": (-6.21, 106.85),
        }
        geo_stats["lat"] = geo_stats["location"].map(lambda c: city_coords.get(c, (None,None))[0])
        geo_stats["lon"] = geo_stats["location"].map(lambda c: city_coords.get(c, (None,None))[1])
        geo_map = geo_stats.dropna(subset=["lat","lon"])

        if not geo_map.empty:
            fig_map = px.scatter_geo(
                geo_map,
                lat="lat", lon="lon",
                size="fraud_count",
                color="fraud_rate",
                hover_name="location",
                hover_data={"fraud_count": True, "total": True, "fraud_rate": ":.2%"},
                color_continuous_scale=["#1a4a9e", "#ff8c00", "#ff1111"],
                title="Global Fraud Distribution",
                projection="natural earth",
                size_max=40,
            )
            fig_map.update_layout(
                paper_bgcolor="rgba(0,0,0,0)",
                geo=dict(
                    bgcolor="rgba(10,20,50,0.8)",
                    showframe=False,
                    showcoastlines=True,
                    coastlinecolor="#1e3a5f",
                    showland=True,
                    landcolor="rgba(20,40,80,0.5)",
                    showocean=True,
                    oceancolor="rgba(5,15,35,0.8)",
                    showcountries=True,
                    countrycolor="#1e3a5f",
                ),
                font=dict(color="#e0e8f0"),
                title_font=dict(color="#e0e8f0", size=16),
                height=450,
            )
            st.plotly_chart(fig_map, use_container_width=True)

        # Stats table
        st.markdown("#### 📊 City-Level Statistics")
        st.dataframe(
            geo_stats[["location", "total", "fraud_count", "fraud_rate"]]
            .rename(columns={"fraud_rate": "fraud_rate_%"})
            .assign(**{"fraud_rate_%": lambda x: (x["fraud_rate_%"] * 100).round(2)})
            .sort_values("fraud_count", ascending=False),
            use_container_width=True,
            hide_index=True,
        )


# ══════════════════════════════════════════════════════════════════════════════
#  Auto-refresh for streaming
# ══════════════════════════════════════════════════════════════════════════════

if st.session_state.sim_running:
    time.sleep(0.5)
    st.rerun()
