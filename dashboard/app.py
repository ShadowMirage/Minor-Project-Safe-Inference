# dashboard/app.py
# Streamlit monitoring dashboard — reads directly from SQLite

import os
import time
import sqlite3
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
import seaborn as sns

# ── Config ─────────────────────────────────────────────────────────────────────
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DB_PATH = os.path.join(BASE_DIR, "database", "runtime.db")
REFRESH_INTERVAL = 10  # seconds

st.set_page_config(
    page_title="SafeInference Dashboard",
    page_icon="🛡️",
    layout="wide",
)


def get_connection():
    return sqlite3.connect(DB_PATH)


def load_predictions(limit=100):
    try:
        conn = get_connection()
        df = pd.read_sql_query(
            f"""SELECT timestamp, confidence, confidence_level,
                final_prediction, drift_detected
                FROM predictions ORDER BY id DESC LIMIT {limit}""",
            conn,
        )
        conn.close()
        return df
    except Exception:
        return pd.DataFrame()


def load_drift_events(limit=50):
    try:
        conn = get_connection()
        df = pd.read_sql_query(
            f"""SELECT timestamp, feature, metric, value, threshold
                FROM drift_events ORDER BY id DESC LIMIT {limit}""",
            conn,
        )
        conn.close()
        return df
    except Exception:
        return pd.DataFrame()


def load_health_log(limit=200):
    try:
        conn = get_connection()
        df = pd.read_sql_query(
            f"""SELECT timestamp, health_score, status
                FROM health_log ORDER BY id DESC LIMIT {limit}""",
            conn,
        )
        conn.close()
        return df
    except Exception:
        return pd.DataFrame()


def load_contract_failures(limit=50):
    try:
        conn = get_connection()
        df = pd.read_sql_query(
            f"""SELECT timestamp, field, error_message
                FROM contract_failures ORDER BY id DESC LIMIT {limit}""",
            conn,
        )
        conn.close()
        return df
    except Exception:
        return pd.DataFrame()


def load_stats():
    try:
        conn = get_connection()
        cur = conn.cursor()
        total = cur.execute("SELECT COUNT(*) FROM predictions").fetchone()[0]
        low = cur.execute(
            "SELECT COUNT(*) FROM predictions WHERE confidence_level='LOW'"
        ).fetchone()[0]
        drifts = cur.execute("SELECT COUNT(*) FROM drift_events").fetchone()[0]
        failures = cur.execute("SELECT COUNT(*) FROM contract_failures").fetchone()[0]
        avg = cur.execute("SELECT AVG(confidence) FROM predictions").fetchone()[0] or 0.0
        conn.close()
        return {
            "total": total,
            "low_pct": round(low / total * 100, 1) if total > 0 else 0.0,
            "drifts": drifts,
            "failures": failures,
            "avg_conf": round(avg, 3),
        }
    except Exception:
        return {"total": 0, "low_pct": 0, "drifts": 0, "failures": 0, "avg_conf": 0}


# ── Layout ─────────────────────────────────────────────────────────────────────
st.title("🛡️ SafeInference Collective — Live Dashboard")
st.caption("Contract-Based Runtime Verification Framework | Auto-refreshes every 10s")

stats = load_stats()

# ── KPI row ────────────────────────────────────────────────────────────────────
c1, c2, c3, c4, c5 = st.columns(5)
c1.metric("Total Predictions", stats["total"])
c2.metric("Avg Confidence", stats["avg_conf"])
c3.metric("Low Confidence %", f"{stats['low_pct']}%")
c4.metric("Drift Events", stats["drifts"])
c5.metric("Contract Failures", stats["failures"])

st.divider()

# ── Health score chart ─────────────────────────────────────────────────────────
st.subheader("📊 System Health Score (Last 200 readings)")
health_df = load_health_log()
if not health_df.empty:
    health_df = health_df.sort_values("timestamp")
    fig, ax = plt.subplots(figsize=(12, 3))
    color_map = {"HEALTHY": "green", "DEGRADED": "orange", "CRITICAL": "red"}
    colors = health_df["status"].map(color_map).fillna("gray")
    ax.bar(range(len(health_df)), health_df["health_score"], color=colors, width=1.0)
    ax.axhline(80, color="orange", linestyle="--", linewidth=0.8, label="Degraded (80)")
    ax.axhline(60, color="red", linestyle="--", linewidth=0.8, label="Critical (60)")
    ax.set_ylim(0, 105)
    ax.set_ylabel("Health Score")
    ax.set_xlabel("Reading (newest right)")
    ax.legend(loc="lower left", fontsize=8)
    ax.set_xticks([])
    st.pyplot(fig)
    plt.close()

    latest = health_df.iloc[-1]
    score = int(latest["health_score"])
    status = latest["status"]
    color = "green" if status == "HEALTHY" else ("orange" if status == "DEGRADED" else "red")
    st.markdown(f"**Current Status:** :{color}[{status}] — Score: **{score}**")
else:
    st.info("No health data yet. Start the API and make some requests.")

st.divider()

# ── Confidence distribution ────────────────────────────────────────────────────
st.subheader("🎯 Recent Predictions (Last 100)")
pred_df = load_predictions()
if not pred_df.empty:
    col1, col2 = st.columns(2)
    with col1:
        fig2, ax2 = plt.subplots(figsize=(5, 3))
        pred_df["confidence"].hist(bins=20, ax=ax2, color="#4C72B0", edgecolor="white")
        ax2.axvline(0.85, color="green", linestyle="--", label="HIGH (0.85)")
        ax2.axvline(0.65, color="orange", linestyle="--", label="MEDIUM (0.65)")
        ax2.set_title("Confidence Distribution")
        ax2.set_xlabel("Confidence")
        ax2.legend(fontsize=7)
        st.pyplot(fig2)
        plt.close()

    with col2:
        level_counts = pred_df["confidence_level"].value_counts()
        fig3, ax3 = plt.subplots(figsize=(4, 3))
        colors_pie = [
            "#2ecc71" if l == "HIGH" else "#f39c12" if l == "MEDIUM" else "#e74c3c"
            for l in level_counts.index
        ]
        ax3.pie(level_counts.values, labels=level_counts.index,
                autopct="%1.1f%%", colors=colors_pie)
        ax3.set_title("Confidence Levels")
        st.pyplot(fig3)
        plt.close()

    st.dataframe(pred_df.head(20), use_container_width=True)
else:
    st.info("No predictions yet.")

st.divider()

# ── Drift events ───────────────────────────────────────────────────────────────
st.subheader("🌊 Drift Events (Last 50)")
drift_df = load_drift_events()
if not drift_df.empty:
    st.dataframe(drift_df, use_container_width=True)
else:
    st.success("No drift events detected.")

st.divider()

# ── Contract failures ──────────────────────────────────────────────────────────
st.subheader("❌ Contract Failures (Last 50)")
fail_df = load_contract_failures()
if not fail_df.empty:
    st.dataframe(fail_df, use_container_width=True)
else:
    st.success("No contract failures.")

# ── Auto-refresh ───────────────────────────────────────────────────────────────
time.sleep(REFRESH_INTERVAL)
st.rerun()
