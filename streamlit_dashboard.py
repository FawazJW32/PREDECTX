#for work: 

# Terminal 1
# python simulate_sensors.py
# # Terminal 2
# streamlit run streamlit_dashboard.py
#python -m streamlit run streamlit_dashboard.py


"""
dashboard.py — PredictX Live Monitoring Dashboard
===================================================
3 pages (Machine L, M, H) with live gauges, sensor cards,
history charts, and danger alerts. Auto-refreshes every 5s.

Run: streamlit run dashboard.py
"""

import streamlit as st
import pandas as pd
import numpy as np
import joblib, math, re
import plotly.graph_objects as go
from datetime import datetime

# ─────────────────────────────────────────────────────────────────────────
# PAGE CONFIG
# ─────────────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="PredictX — Live Monitor",
    page_icon="⚙️",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ─────────────────────────────────────────────────────────────────────────
# CSS
# ─────────────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Rajdhani:wght@400;600;700&family=Share+Tech+Mono:wght@400&display=swap');

:root {
  --bg:      #07090F;
  --panel:   #0D1119;
  --border:  #1C2535;
  --accent:  #00C8FF;
  --green:   #00E5A0;
  --orange:  #FF8C00;
  --red:     #FF1F3D;
  --text:    #C8D8E8;
  --dim:     #3A5060;
  --mono:    'Share Tech Mono', monospace;
  --head:    'Rajdhani', sans-serif;
}

html, body, [class*="css"] {
  background: var(--bg) !important;
  color: var(--text);
  font-family: var(--head);
}
#MainMenu, footer, header { visibility: hidden; }
.block-container { padding: 0.8rem 1.4rem 2rem; max-width: 1700px; }
section[data-testid="stSidebar"] { display: none; }

/* ── TOP BAR ── */
.topbar {
  background: var(--panel);
  border: 1px solid var(--border);
  border-top: 3px solid var(--accent);
  border-radius: 12px;
  padding: 0.7rem 1.6rem;
  margin-bottom: 1rem;
  display: flex; align-items: center; justify-content: space-between;
}
.tb-logo { font-family: var(--head); font-size: 1.5rem; font-weight: 700; letter-spacing: 4px; }
.tb-logo span { color: var(--accent); }
.tb-logo sub { font-size: 0.55rem; color: var(--dim); letter-spacing: 1px; margin-left: 6px; }
.tb-right { display: flex; align-items: center; gap: 20px; }
.tb-clock { font-family: var(--mono); font-size: 0.72rem; color: var(--dim); }
.live-pill {
  display: flex; align-items: center; gap: 5px;
  background: rgba(0,229,160,0.08); border: 1px solid rgba(0,229,160,0.25);
  border-radius: 20px; padding: 3px 10px;
  font-family: var(--mono); font-size: 0.68rem; color: var(--green);
}
.dot { width: 6px; height: 6px; border-radius: 50%; background: var(--green); animation: blink 1.4s infinite; }
@keyframes blink { 0%,100%{opacity:1;} 50%{opacity:0.2;} }

/* ── MACHINE PAGE ── */
.page-title {
  font-family: var(--head); font-size: 1.8rem; font-weight: 700;
  letter-spacing: 3px; color: #fff; margin-bottom: 0.3rem;
}
.page-subtitle { font-family: var(--mono); font-size: 0.7rem; color: var(--dim); margin-bottom: 1rem; }

/* ── STATUS BANNER ── */
.status-safe {
  background: rgba(0,229,160,0.07); border: 1px solid rgba(0,229,160,0.3);
  border-left: 4px solid var(--green);
  border-radius: 10px; padding: 0.7rem 1.2rem;
  font-family: var(--mono); font-size: 0.85rem; color: var(--green);
  margin-bottom: 1rem;
}
.status-warning {
  background: rgba(255,140,0,0.07); border: 1px solid rgba(255,140,0,0.3);
  border-left: 4px solid var(--orange);
  border-radius: 10px; padding: 0.7rem 1.2rem;
  font-family: var(--mono); font-size: 0.85rem; color: var(--orange);
  margin-bottom: 1rem;
}
.status-danger {
  background: rgba(255,31,61,0.08); border: 1px solid rgba(255,31,61,0.4);
  border-left: 4px solid var(--red);
  border-radius: 10px; padding: 0.7rem 1.2rem;
  font-family: var(--mono); font-size: 0.85rem; color: var(--red);
  margin-bottom: 1rem;
  animation: flash-border 1s infinite;
}
@keyframes flash-border { 0%,100%{border-left-color:var(--red);} 50%{border-left-color:transparent;} }

/* ── SENSOR CARDS ── */
.sensor-row { display: grid; grid-template-columns: repeat(6,1fr); gap: 10px; margin-bottom: 1rem; }
.scard {
  background: var(--panel); border: 1px solid var(--border);
  border-radius: 10px; padding: 12px 10px; text-align: center;
  transition: border-color 0.5s;
}
.scard.alert { border-color: var(--red); box-shadow: 0 0 12px rgba(255,31,61,0.2); }
.scard.warn  { border-color: var(--orange); }
.scard-label { font-family: var(--mono); font-size: 0.58rem; color: var(--dim); text-transform: uppercase; margin-bottom: 6px; letter-spacing: 1px; }
.scard-val   { font-family: var(--mono); font-size: 1.1rem; font-weight: 600; color: #fff; }
.scard-val.alert { color: var(--red); }
.scard-val.warn  { color: var(--orange); }
.scard-unit { font-size: 0.55rem; color: var(--dim); margin-left: 2px; }
.scard-trend { font-family: var(--mono); font-size: 0.6rem; color: var(--dim); margin-top: 3px; }

/* ── SECTION LABEL ── */
.sec-label {
  font-family: var(--mono); font-size: 0.65rem; color: var(--dim);
  letter-spacing: 2px; text-transform: uppercase;
  border-bottom: 1px solid var(--border); padding-bottom: 4px; margin-bottom: 0.6rem;
}

/* ── TABS ── */
.stTabs [data-baseweb="tab-list"] {
  background: var(--panel); border: 1px solid var(--border);
  border-radius: 10px; padding: 4px; gap: 4px; margin-bottom: 0.8rem;
}
.stTabs [data-baseweb="tab"] {
  font-family: var(--head); font-size: 1rem; font-weight: 600;
  color: var(--dim); padding: 8px 24px; border-radius: 8px;
  letter-spacing: 1.5px;
}
.stTabs [aria-selected="true"] {
  background: rgba(0,200,255,0.1) !important;
  color: var(--accent) !important;
  border-bottom: 2px solid var(--accent) !important;
}

/* ── METRIC BOX ── */
.metric-box {
  background: var(--panel); border: 1px solid var(--border);
  border-radius: 10px; padding: 14px; text-align: center;
}
.metric-label { font-family: var(--mono); font-size: 0.6rem; color: var(--dim); margin-bottom: 6px; text-transform: uppercase; }
.metric-val   { font-family: var(--mono); font-size: 1.4rem; font-weight: 600; }
</style>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────────────────
# LOAD MODEL
# ─────────────────────────────────────────────────────────────────────────
@st.cache_resource
def load_model():
    b = joblib.load("model_bundle.pkl")
    return b

bundle    = load_model()
model     = bundle["model"]
threshold = float(bundle["threshold"])


# ─────────────────────────────────────────────────────────────────────────
# HELPERS
# ─────────────────────────────────────────────────────────────────────────
def clean_cols(cols):
    return [re.sub(r"_+","_",re.sub(r"[^0-9a-zA-Z_]","_",c)).strip("_") for c in cols]

def predict_row(row):
    te  = {"L":0,"M":1,"H":2}[str(row["Type"])]
    air = float(row["Air temperature [K]"])
    prc = float(row["Process temperature [K]"])
    spd = float(row["Rotational speed [rpm]"])
    trq = float(row["Torque [Nm]"])
    wrn = float(row["Tool wear [min]"])
    pw  = trq * spd * 2 * math.pi / 60
    td  = prc - air
    tsr = trq / spd
    raw = pd.DataFrame([{
        "Torque_speed_ratio": tsr, "Torque [Nm]": trq,
        "Power [W]": pw, "Temp_diff [K]": td,
        "Tool wear [min]": wrn, "Air temperature [K]": air,
        "Rotational speed [rpm]": spd, "Type": te,
        "Process temperature [K]": prc,
    }])
    raw.columns = clean_cols(raw.columns)
    prob = float(model.predict_proba(raw)[0][1])
    if prob >= threshold:
        risk = "danger"
    elif prob >= threshold * 0.6:
        risk = "warning"
    else:
        risk = "safe"
    return {"prob": prob, "pct": round(prob*100,1), "risk": risk}

@st.cache_data(ttl=5)
def load_live():
    try:
        return pd.read_csv("sensors_live.csv")
    except:
        return pd.DataFrame()

def get_trend(series, col):
    if len(series) < 2:
        return ""
    last, prev = float(series[col].iloc[-1]), float(series[col].iloc[-2])
    diff = last - prev
    if abs(diff) < 0.05: return "─"
    return f"▲ +{diff:.1f}" if diff > 0 else f"▼ {diff:.1f}"


# ─────────────────────────────────────────────────────────────────────────
# GAUGE CHART
# ─────────────────────────────────────────────────────────────────────────
def make_gauge(prob_pct, threshold_pct, risk):
    color_map = {"safe": "#00E5A0", "warning": "#FF8C00", "danger": "#FF1F3D"}
    color = color_map[risk]

    fig = go.Figure(go.Indicator(
        mode="gauge+number+delta",
        value=prob_pct,
        delta={
            "reference": threshold_pct,
            "increasing": {"color": "#FF1F3D"},
            "decreasing": {"color": "#00E5A0"},
            "font": {"size": 13, "family": "Share Tech Mono"},
        },
        number={
            "suffix": "%",
            "font": {"size": 42, "color": color, "family": "Share Tech Mono"},
        },
        title={
            "text": "Failure Probability",
            "font": {"size": 13, "color": "#3A5060", "family": "Share Tech Mono"},
        },
        gauge={
            "axis": {
                "range": [0, 100],
                "tickwidth": 1,
                "tickcolor": "#1C2535",
                "tickfont": {"size": 9, "color": "#3A5060", "family": "Share Tech Mono"},
            },
            "bar": {"color": color, "thickness": 0.22},
            "bgcolor": "#0D1119",
            "borderwidth": 0,
            "steps": [
                {"range": [0, threshold_pct * 0.6],   "color": "rgba(0,229,160,0.07)"},
                {"range": [threshold_pct * 0.6, threshold_pct], "color": "rgba(255,140,0,0.1)"},
                {"range": [threshold_pct, 100],        "color": "rgba(255,31,61,0.12)"},
            ],
            "threshold": {
                "line": {"color": "#FFD700", "width": 2},
                "thickness": 0.85,
                "value": threshold_pct,
            },
        },
    ))

    fig.update_layout(
        height=260,
        margin=dict(t=40, b=0, l=20, r=20),
        paper_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#C8D8E8"),
    )
    return fig


# ─────────────────────────────────────────────────────────────────────────
# HISTORY CHART
# ─────────────────────────────────────────────────────────────────────────
def make_history(df_m, threshold_pct):
    hist = df_m.tail(60).copy()
    probs, risks = [], []
    for _, r in hist.iterrows():
        try:
            res = predict_row(r.to_dict())
            probs.append(res["pct"])
            risks.append(res["risk"])
        except:
            probs.append(0)
            risks.append("safe")

    times = list(range(len(probs)))
    colors = {"safe": "#00E5A0", "warning": "#FF8C00", "danger": "#FF1F3D"}
    line_color = colors[risks[-1]] if risks else "#00E5A0"

    fig = go.Figure()

    # Danger zone fill
    fig.add_hrect(y0=threshold_pct, y1=100,
                  fillcolor="rgba(255,31,61,0.05)",
                  line_width=0)

    # Threshold line
    fig.add_hline(y=threshold_pct,
                  line_dash="dot", line_color="rgba(255,215,0,0.5)",
                  line_width=1.5,
                  annotation_text=f"Threshold {threshold_pct:.0f}%",
                  annotation_font=dict(size=8, color="#FFD700", family="Share Tech Mono"),
                  annotation_position="top right")

    # Probability line
    fig.add_trace(go.Scatter(
        x=times, y=probs,
        mode="lines",
        line=dict(color=line_color, width=2.5, shape="spline"),
        fill="tozeroy",
        fillcolor=f"rgba({','.join(str(int(line_color.lstrip('#')[i:i+2],16)) for i in (0,2,4))},0.08)",
        name="Failure %",
    ))

    fig.update_layout(
        height=180,
        margin=dict(t=10, b=10, l=45, r=10),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#3A5060", family="Share Tech Mono", size=9),
        xaxis=dict(showticklabels=False, showgrid=False, zeroline=False),
        yaxis=dict(range=[0,100], gridcolor="#1C2535", ticksuffix="%",
                   tickfont=dict(size=8), zeroline=False),
        showlegend=False,
    )
    return fig


# ─────────────────────────────────────────────────────────────────────────
# SENSOR MINI CHART
# ─────────────────────────────────────────────────────────────────────────
def make_sensor_chart(series, col, color):
    vals = list(series[col].tail(40))
    fig = go.Figure(go.Scatter(
        y=vals, mode="lines",
        line=dict(color=color, width=1.5, shape="spline"),
        fill="tozeroy",
        fillcolor=f"rgba({','.join(str(int(color.lstrip('#')[i:i+2],16)) for i in (0,2,4))},0.07)",
    ))
    fig.update_layout(
        height=80, margin=dict(t=4,b=4,l=4,r=4),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        xaxis=dict(visible=False), yaxis=dict(visible=False),
        showlegend=False,
    )
    return fig


# ─────────────────────────────────────────────────────────────────────────
# RENDER ONE MACHINE PAGE
# ─────────────────────────────────────────────────────────────────────────
def render_page(machine_name, df_live):
    df_m = df_live[df_live["machine"] == machine_name].copy() if not df_live.empty else pd.DataFrame()

    mtype = machine_name.split()[-1]

    st.markdown(f"""
    <div class="page-title">⚙ {machine_name}</div>
    <div class="page-subtitle">MACHINE TYPE — {mtype} &nbsp;|&nbsp; PREDICTIVE MAINTENANCE MONITOR &nbsp;|&nbsp; MODEL: XGBoost &nbsp;|&nbsp; THRESHOLD: {round(threshold*100,0):.0f}%</div>
    """, unsafe_allow_html=True)

    if df_m.empty:
        st.info("⏳ Waiting for sensor data... Run `python simulate_sensors.py` first.")
        return

    latest = df_m.iloc[-1].to_dict()
    result = predict_row(latest)
    risk   = result["risk"]
    pct    = result["pct"]
    thr_pct = round(threshold * 100, 1)

    # ── Status banner ─────────────────────────────────────────────────────
    banners = {
        "safe":    ("status-safe",    f"✓ SYSTEM NOMINAL — Failure probability {pct}% is below threshold {thr_pct}%"),
        "warning": ("status-warning", f"⚠ APPROACHING DANGER — Failure probability {pct}% is rising toward threshold {thr_pct}%"),
        "danger":  ("status-danger",  f"✕ FAILURE PREDICTED — Probability {pct}% exceeds threshold {thr_pct}% — Schedule maintenance immediately"),
    }
    cls, msg = banners[risk]
    st.markdown(f'<div class="{cls}">{msg}</div>', unsafe_allow_html=True)

    # ── Main layout: Gauge | Sensor cards ────────────────────────────────
    col_gauge, col_sensors = st.columns([1, 2])

    with col_gauge:
        st.markdown('<div class="sec-label">◈ Failure Probability Gauge</div>', unsafe_allow_html=True)
        st.plotly_chart(make_gauge(pct, thr_pct, risk),
                        use_container_width=True,
                        config={"displayModeBar": False},
                        key=f"gauge_{machine_name}")

        # Quick stats below gauge
        color_map = {"safe": "#00E5A0", "warning": "#FF8C00", "danger": "#FF1F3D"}
        c = color_map[risk]
        st.markdown(f"""
        <div style="display:grid;grid-template-columns:1fr 1fr;gap:8px;margin-top:4px;">
          <div class="metric-box">
            <div class="metric-label">Current Risk</div>
            <div class="metric-val" style="color:{c}">{risk.upper()}</div>
          </div>
          <div class="metric-box">
            <div class="metric-label">Threshold</div>
            <div class="metric-val" style="color:#FFD700">{thr_pct}%</div>
          </div>
        </div>
        """, unsafe_allow_html=True)

    with col_sensors:
        st.markdown('<div class="sec-label">◈ Live Sensor Readings</div>', unsafe_allow_html=True)

        # Helper for alert class
        def ac(val, w, d, hi=True):
            if hi:
                if val >= d: return "alert"
                if val >= w: return "warn"
            else:
                if val <= d: return "alert"
                if val <= w: return "warn"
            return ""

        sensors = [
            ("Air Temp",    "Air temperature [K]",     "K",   ac(latest["Air temperature [K]"],    302, 303.5)),
            ("Proc Temp",   "Process temperature [K]", "K",   ac(latest["Process temperature [K]"], 312, 313)),
            ("Speed",       "Rotational speed [rpm]",  "rpm", ac(latest["Rotational speed [rpm]"],  1350, 1300, hi=False)),
            ("Torque",      "Torque [Nm]",             "Nm",  ac(latest["Torque [Nm]"],             55, 60)),
            ("Tool Wear",   "Tool wear [min]",         "min", ac(latest["Tool wear [min]"],         180, 210)),
            ("Fail Prob",   None,                      "%",   "alert" if risk=="danger" else "warn" if risk=="warning" else ""),
        ]

        trend_col = "Air temperature [K]"
        cols6 = st.columns(6)
        for i, (label, col, unit, cls) in enumerate(sensors):
            val = pct if col is None else round(float(latest[col]), 1)
            trend = get_trend(df_m, col) if col and len(df_m) > 1 else ""
            val_color = "#FF1F3D" if cls=="alert" else "#FF8C00" if cls=="warn" else "#ffffff"
            with cols6[i]:
                st.markdown(f"""
                <div class="scard {cls}">
                  <div class="scard-label">{label}</div>
                  <div class="scard-val {cls}" style="color:{val_color}">{val}<span class="scard-unit">{unit}</span></div>
                  <div class="scard-trend">{trend}</div>
                </div>
                """, unsafe_allow_html=True)

        # ── Mini sensor trend charts ──────────────────────────────────────
        st.markdown('<div class="sec-label" style="margin-top:1rem;">◈ Sensor Trends (Last 40 Readings)</div>', unsafe_allow_html=True)

        sensor_charts = [
            ("Air temperature [K]",     "#00C8FF"),
            ("Process temperature [K]", "#7B61FF"),
            ("Rotational speed [rpm]",  "#00E5A0"),
            ("Torque [Nm]",             "#FF8C00"),
            ("Tool wear [min]",         "#FF6B6B"),
        ]
        chart_cols = st.columns(5)
        for i, (col, color) in enumerate(sensor_charts):
            with chart_cols[i]:
                st.markdown(f'<div style="font-family:var(--mono);font-size:0.58rem;color:var(--dim);text-align:center;margin-bottom:2px;">{col.split("[")[0].strip().upper()}</div>', unsafe_allow_html=True)
                if len(df_m) >= 2:
                    st.plotly_chart(make_sensor_chart(df_m, col, color),
                                    use_container_width=True,
                                    config={"displayModeBar": False},
                                    key=f"sensor_{machine_name}_{i}")

    # ── History chart ─────────────────────────────────────────────────────
    st.markdown('<div class="sec-label">◈ Failure Probability History</div>', unsafe_allow_html=True)
    if len(df_m) >= 2:
        st.plotly_chart(make_history(df_m, thr_pct),
                        use_container_width=True,
                        config={"displayModeBar": False},
                        key=f"history_{machine_name}")

    # Last updated
    st.markdown(f"""
    <div style="font-family:var(--mono);font-size:0.62rem;color:var(--dim);text-align:right;margin-top:4px;">
    Last reading: {latest.get('timestamp','—')} &nbsp;|&nbsp; Total readings: {len(df_m)} &nbsp;|&nbsp; Auto-refresh: 5s
    </div>
    """, unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────────────────
# TOP BAR
# ─────────────────────────────────────────────────────────────────────────
now = datetime.now().strftime("%Y-%m-%d  %H:%M:%S")
st.markdown(f"""
<div class="topbar">
  <div class="tb-logo">PREDICT<span>X</span><sub>LIVE MONITOR</sub></div>
  <div class="tb-right">
    <div class="live-pill"><div class="dot"></div>LIVE</div>
    <div class="tb-clock">⟳ AUTO-REFRESH 5s &nbsp;·&nbsp; {now}</div>
  </div>
</div>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────────────────
# TABS
# ─────────────────────────────────────────────────────────────────────────
tab1, tab2, tab3 = st.tabs(["⚙  Machine L", "⚙  Machine M", "⚙  Machine H"])

df_live = load_live()

with tab1:
    render_page("Machine L", df_live)

with tab2:
    render_page("Machine M", df_live)

with tab3:
    render_page("Machine H", df_live)


# ─────────────────────────────────────────────────────────────────────────
# AUTO REFRESH
# ─────────────────────────────────────────────────────────────────────────
st.markdown("""
<script>
  setTimeout(function(){ window.location.reload(); }, 5000);
</script>
""", unsafe_allow_html=True)
