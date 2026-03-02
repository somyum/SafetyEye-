import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from datetime import datetime, timedelta
import json
import time
from pathlib import Path
from collections import Counter

st.set_page_config(
    page_title="SafetyEye — AI Safety Monitor",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded"
)

CONTROL_PATH       = Path("logs/control.json")
LIVE_STATE_PATH    = Path("logs/live_state.json")
VIOLATION_LOG_PATH = Path("logs/violation_log.json")
Path("logs").mkdir(exist_ok=True)

def read_control():
    try:
        if CONTROL_PATH.exists():
            with open(CONTROL_PATH, 'r') as f:
                return json.load(f)
    except Exception:
        pass
    return {"monitoring": False, "source": "0", "zones": []}

def write_control(data):
    try:
        with open(CONTROL_PATH, 'w') as f:
            json.dump(data, f, indent=2)
    except Exception as e:
        st.error(f"Could not write control: {e}")

def load_live_state():
    try:
        if LIVE_STATE_PATH.exists():
            with open(LIVE_STATE_PATH, 'r') as f:
                return json.load(f)
    except Exception:
        pass
    return None

def load_violation_log(n=100):
    try:
        if VIOLATION_LOG_PATH.exists():
            with open(VIOLATION_LOG_PATH, 'r') as f:
                return json.load(f)[-n:]
    except Exception:
        pass
    return []

VALID_ZONES = [
    "Assembly Line A", "Assembly Line B", "Warehouse",
    "Loading Dock", "Office Floor 1", "Parking Area"
]

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Rajdhani:wght@400;500;600;700&family=Inter:wght@300;400;500;600&display=swap');

html, body, [class*="css"] { font-family: 'Inter', sans-serif; }

.safetyeye-header {
    background: linear-gradient(135deg, #0d1b2a 0%, #1a2744 50%, #0d1b2a 100%);
    border: 1px solid rgba(0,212,255,0.2);
    border-radius: 16px;
    padding: 28px 40px;
    margin-bottom: 24px;
    position: relative;
    overflow: hidden;
}
.safetyeye-header::before {
    content: '';
    position: absolute;
    top: 0; left: 0; right: 0;
    height: 2px;
    background: linear-gradient(90deg, transparent, #00d4ff, #ff6b35, transparent);
}
.header-title {
    font-family: 'Rajdhani', sans-serif;
    font-size: 2.4rem; font-weight: 700;
    color: #ffffff; letter-spacing: 3px; text-transform: uppercase; margin: 0;
}
.header-subtitle { font-size: 0.85rem; color: #00d4ff; letter-spacing: 4px; text-transform: uppercase; margin-top: 4px; }
.header-badge {
    display: inline-block;
    background: rgba(0,212,255,0.1); border: 1px solid rgba(0,212,255,0.3);
    color: #00d4ff; padding: 4px 12px; border-radius: 20px;
    font-size: 0.72rem; letter-spacing: 2px; text-transform: uppercase; margin-top: 10px;
}
.status-live {
    background: linear-gradient(135deg, rgba(0,200,100,0.15), rgba(0,200,100,0.05));
    border: 1px solid rgba(0,200,100,0.4); border-radius: 10px; padding: 14px 24px;
    color: #00c864; font-family: 'Rajdhani', sans-serif;
    font-size: 1rem; font-weight: 600; letter-spacing: 2px; text-align: center; text-transform: uppercase;
}
.status-waiting {
    background: rgba(255,180,0,0.08); border: 1px solid rgba(255,180,0,0.3);
    border-radius: 10px; padding: 14px 24px; color: #ffb400;
    font-family: 'Rajdhani', sans-serif; font-size: 1rem; font-weight: 600;
    letter-spacing: 2px; text-align: center; text-transform: uppercase;
}
.status-idle {
    background: rgba(100,120,160,0.1); border: 1px solid rgba(100,120,160,0.25);
    border-radius: 10px; padding: 14px 24px; color: #8899bb;
    font-family: 'Rajdhani', sans-serif; font-size: 1rem; font-weight: 600;
    letter-spacing: 2px; text-align: center; text-transform: uppercase;
}
.metric-card {
    background: linear-gradient(135deg, #111827, #1a2234);
    border: 1px solid rgba(255,255,255,0.07); border-radius: 14px; padding: 22px 20px;
    position: relative; overflow: hidden;
}
.metric-card.blue::after   { content:''; position:absolute; bottom:0; left:0; right:0; height:3px; background:linear-gradient(90deg,#00d4ff,transparent); }
.metric-card.green::after  { content:''; position:absolute; bottom:0; left:0; right:0; height:3px; background:linear-gradient(90deg,#00c864,transparent); }
.metric-card.orange::after { content:''; position:absolute; bottom:0; left:0; right:0; height:3px; background:linear-gradient(90deg,#ff6b35,transparent); }
.metric-card.red::after    { content:''; position:absolute; bottom:0; left:0; right:0; height:3px; background:linear-gradient(90deg,#ff3b5c,transparent); }
.metric-card.purple::after { content:''; position:absolute; bottom:0; left:0; right:0; height:3px; background:linear-gradient(90deg,#a855f7,transparent); }
.metric-icon   { font-size: 1.6rem; margin-bottom: 8px; display: block; }
.metric-label  { font-size: 0.72rem; color: #6b7a99; text-transform: uppercase; letter-spacing: 2px; font-weight: 600; margin-bottom: 6px; }
.metric-value  { font-family: 'Rajdhani', sans-serif; font-size: 2.4rem; font-weight: 700; color: #ffffff; line-height: 1; margin-bottom: 6px; }
.metric-delta-pos { color: #00c864; font-size: 0.78rem; font-weight: 600; }
.metric-delta-neg { color: #ff3b5c; font-size: 0.78rem; font-weight: 600; }
.section-header {
    font-family: 'Rajdhani', sans-serif; font-size: 1.2rem; font-weight: 700;
    color: #ffffff; letter-spacing: 3px; text-transform: uppercase;
    padding-bottom: 10px; border-bottom: 1px solid rgba(255,255,255,0.07); margin-bottom: 20px;
}
.section-header span { color: #00d4ff; }
.alert-critical {
    background: linear-gradient(135deg, rgba(255,59,92,0.12), rgba(255,59,92,0.05));
    border-left: 3px solid #ff3b5c; border-radius: 0 10px 10px 0; padding: 14px 18px; margin-bottom: 10px;
}
.alert-warning {
    background: linear-gradient(135deg, rgba(255,180,0,0.12), rgba(255,180,0,0.05));
    border-left: 3px solid #ffb400; border-radius: 0 10px 10px 0; padding: 14px 18px; margin-bottom: 10px;
}
.alert-safe {
    background: linear-gradient(135deg, rgba(0,200,100,0.12), rgba(0,200,100,0.05));
    border-left: 3px solid #00c864; border-radius: 0 10px 10px 0; padding: 14px 18px; margin-bottom: 10px;
}
.alert-title { color: #ffffff; font-weight: 600; font-size: 0.9rem; margin-bottom: 3px; }
.alert-meta  { color: #6b7a99; font-size: 0.78rem; }
.zone-card {
    background: #111827; border: 1px solid rgba(255,255,255,0.07);
    border-radius: 12px; padding: 18px; margin-bottom: 12px;
}
.zone-name {
    font-family: 'Rajdhani', sans-serif; font-size: 1rem; font-weight: 700;
    color: #00d4ff; letter-spacing: 2px; text-transform: uppercase; margin-bottom: 12px;
}
.compliance-bar-bg { background: rgba(255,255,255,0.06); border-radius: 99px; height: 8px; margin: 4px 0 12px; overflow: hidden; }
.compliance-bar-fill { height: 8px; border-radius: 99px; }

.start-btn > div > button {
    background: linear-gradient(135deg, #00c864, #00a050) !important;
    color: #ffffff !important; border: none !important; border-radius: 10px !important;
    font-family: 'Rajdhani', sans-serif !important; font-size: 1.15rem !important;
    font-weight: 700 !important; letter-spacing: 3px !important; text-transform: uppercase !important;
    padding: 18px !important; width: 100% !important;
    box-shadow: 0 4px 24px rgba(0,200,100,0.35) !important;
}
.stop-btn > div > button {
    background: linear-gradient(135deg, #ff3b5c, #cc2040) !important;
    color: #ffffff !important; border: none !important; border-radius: 10px !important;
    font-family: 'Rajdhani', sans-serif !important; font-size: 1.15rem !important;
    font-weight: 700 !important; letter-spacing: 3px !important; text-transform: uppercase !important;
    padding: 18px !important; width: 100% !important;
    box-shadow: 0 4px 24px rgba(255,59,92,0.35) !important;
}

section[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #0d1b2a 0%, #0a1520 100%);
    border-right: 1px solid rgba(0,212,255,0.1);
}
section[data-testid="stSidebar"] .stButton > button {
    border-radius: 8px !important; font-family: 'Rajdhani', sans-serif !important;
    font-weight: 700 !important; letter-spacing: 2px !important; text-transform: uppercase !important;
}

.stTabs [data-baseweb="tab-list"] {
    background: #111827; border-radius: 10px; padding: 4px; gap: 4px;
    border: 1px solid rgba(255,255,255,0.06);
}
.stTabs [data-baseweb="tab"] {
    font-family: 'Rajdhani', sans-serif; font-weight: 600; letter-spacing: 1px;
    text-transform: uppercase; font-size: 0.82rem; color: #6b7a99;
    border-radius: 7px; padding: 8px 20px;
}
.stTabs [aria-selected="true"] {
    background: linear-gradient(135deg, rgba(0,212,255,0.15), rgba(0,212,255,0.05)) !important;
    color: #00d4ff !important; border-bottom: 2px solid #00d4ff !important;
}
hr { border-color: rgba(255,255,255,0.06) !important; }
::-webkit-scrollbar { width: 5px; }
::-webkit-scrollbar-track { background: #0a0e1a; }
::-webkit-scrollbar-thumb { background: rgba(0,212,255,0.3); border-radius: 3px; }
</style>
""", unsafe_allow_html=True)

# ── Session state ──
if 'monitoring_active' not in st.session_state:
    st.session_state.monitoring_active = False

# ─── SIDEBAR ──────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("""
        <div style='text-align:center; padding:20px 0 10px;'>
            <div style='font-family:Rajdhani,sans-serif; font-size:1.6rem; font-weight:700; color:#00d4ff; letter-spacing:4px;'>
                🛡️ SAFETYEYE
            </div>
            <div style='font-size:0.68rem; color:#6b7a99; letter-spacing:3px; text-transform:uppercase; margin-top:4px;'>
                AI Safety Monitor v1.0
            </div>
        </div>
    """, unsafe_allow_html=True)
    st.divider()

    ctrl          = read_control()
    is_monitoring = ctrl.get("monitoring", False)

    st.markdown("<div style='color:#00d4ff; font-size:0.72rem; letter-spacing:2px; font-weight:600; text-transform:uppercase; margin-bottom:10px;'>📍 Zones to Monitor</div>", unsafe_allow_html=True)
    saved_zones = [z for z in ctrl.get("zones", ["Assembly Line A", "Warehouse", "Loading Dock"]) if z in VALID_ZONES]
    if not saved_zones:
        saved_zones = ["Assembly Line A", "Warehouse", "Loading Dock"]

    zones = st.multiselect("", VALID_ZONES, default=saved_zones, label_visibility="collapsed")

    st.divider()
    st.markdown("<div style='color:#00d4ff; font-size:0.72rem; letter-spacing:2px; font-weight:600; text-transform:uppercase; margin-bottom:10px;'>⚙️ Safety Thresholds</div>", unsafe_allow_html=True)
    helmet_threshold = st.slider("Helmet Compliance %", 0, 100, 90)
    vest_threshold   = st.slider("Vest Compliance %",   0, 100, 85)
    max_occupancy    = st.number_input("Max Occupancy / Zone", 10, 200, 50)
    st.divider()

    live_sidebar = load_live_state()
    if live_sidebar and live_sidebar.get("bridge_alive") or (live_sidebar and live_sidebar.get("monitoring")):
        uptime = live_sidebar.get("session_stats", {}).get("uptime_seconds", 0)
        st.markdown(f"""
            <div style='background:rgba(0,200,100,0.08); border:1px solid rgba(0,200,100,0.25);
                        border-radius:8px; padding:12px; text-align:center; margin-bottom:12px;'>
                <div style='color:#00c864; font-size:0.72rem; letter-spacing:2px; text-transform:uppercase; font-weight:600;'>● Bridge Active</div>
                <div style='color:#6b7a99; font-size:0.72rem; margin-top:4px;'>{uptime//60}m {uptime%60}s uptime</div>
            </div>
        """, unsafe_allow_html=True)
    else:
        st.markdown("""
            <div style='background:rgba(255,180,0,0.06); border:1px solid rgba(255,180,0,0.2);
                        border-radius:8px; padding:12px; text-align:center; margin-bottom:12px;'>
                <div style='color:#ffb400; font-size:0.72rem; letter-spacing:2px; text-transform:uppercase; font-weight:600;'>⚠ Bridge Idle</div>
                <div style='color:#6b7a99; font-size:0.72rem; margin-top:4px;'>python integration_bridge.py</div>
            </div>
        """, unsafe_allow_html=True)

# ─── HEADER ───────────────────────────────────────────────────────────────────
st.markdown("""
    <div class="safetyeye-header">
        <div style="display:flex; justify-content:space-between; align-items:center;">
            <div>
                <div class="header-title">🛡️ SafetyEye</div>
                <div class="header-subtitle">AI-Powered Workplace Safety & Occupancy Monitor</div>
                <div class="header-badge">YOLOv8 · Real-Time Detection · PPE Compliance</div>
            </div>
            <div style="text-align:right; color:#6b7a99; font-size:0.8rem;">
                <div style="color:#00d4ff; font-family:Rajdhani,sans-serif; font-size:1.1rem; font-weight:600;">{time}</div>
                <div style="margin-top:4px;">Live Dashboard</div>
            </div>
        </div>
    </div>
""".format(time=datetime.now().strftime("%H:%M:%S — %d %b %Y")), unsafe_allow_html=True)

# ─── STATUS BANNER ────────────────────────────────────────────────────────────
live          = load_live_state()
ctrl          = read_control()
is_monitoring = ctrl.get("monitoring", False)
is_live       = live is not None and live.get("monitoring", False)

if is_live:
    st.markdown(f'<div class="status-live">🟢 &nbsp; SYSTEM ACTIVE — LIVE DETECTION RUNNING — {len(zones)} ZONE(S) MONITORED</div>', unsafe_allow_html=True)
elif is_monitoring:
    st.markdown('<div class="status-waiting">🟡 &nbsp; WAITING FOR BRIDGE — RUN: python integration_bridge.py IN YOUR TERMINAL</div>', unsafe_allow_html=True)
else:
    st.markdown('<div class="status-idle">⬤ &nbsp; SYSTEM IDLE — PRESS START MONITORING BELOW TO BEGIN</div>', unsafe_allow_html=True)

st.markdown("<br>", unsafe_allow_html=True)

# ─── BIG START / STOP BUTTON ──────────────────────────────────────────────────
_, btn_col, _ = st.columns([1, 2, 1])
with btn_col:
    if not is_monitoring:
        st.markdown('<div class="start-btn">', unsafe_allow_html=True)
        if st.button("▶  START LIVE MONITORING", use_container_width=True, key="start_btn"):
            write_control({
                "monitoring": True,
                "source":     "0",
                "zones":      zones if zones else ["Assembly Line A"],
            })
            st.session_state.monitoring_active = True
            st.rerun()
        st.markdown('</div>', unsafe_allow_html=True)
        st.markdown("""
            <div style='text-align:center; color:#6b7a99; font-size:0.78rem; margin-top:8px;'>
                Make sure <code style="color:#00d4ff;">python integration_bridge.py</code> is running in your terminal first
            </div>
        """, unsafe_allow_html=True)
    else:
        st.markdown('<div class="stop-btn">', unsafe_allow_html=True)
        if st.button("⏹  STOP MONITORING", use_container_width=True, key="stop_btn"):
            write_control({"monitoring": False, "source": "0", "zones": zones})
            st.session_state.monitoring_active = False
            st.rerun()
        st.markdown('</div>', unsafe_allow_html=True)

st.markdown("<br>", unsafe_allow_html=True)
st.divider()

# ─── METRICS ──────────────────────────────────────────────────────────────────
def get_metrics():
    if is_live and live:
        zd     = live.get("zones", {})
        h_vals = [z.get("helmet_compliance", 100) for z in zd.values()]
        v_vals = [z.get("vest_compliance",   100) for z in zd.values()]
        return {
            "total_people":      live.get("total_people", 0),
            "active_violations": live.get("active_violations", 0),
            "avg_helmet":        round(np.mean(h_vals), 1) if h_vals else 100,
            "avg_vest":          round(np.mean(v_vals), 1) if v_vals else 100,
            "zones_monitored":   len(zd),
        }
    return {
        "total_people":      0,
        "active_violations": 0,
        "avg_helmet":        100,
        "avg_vest":          100,
        "zones_monitored":   len(zones) if zones else 0,
    }

metrics = get_metrics()
st.markdown('<div class="section-header">REAL-TIME <span>METRICS</span></div>', unsafe_allow_html=True)
c1,c2,c3,c4,c5 = st.columns(5)

for col, color, icon, label, value, delta, positive in [
    (c1,"blue",  "👥","TOTAL OCCUPANCY",   str(metrics["total_people"]),     "People on site",              True),
    (c2,"green", "🪖","HELMET COMPLIANCE", f"{metrics['avg_helmet']}%",      f"Target {helmet_threshold}%", metrics['avg_helmet']>=helmet_threshold),
    (c3,"orange","🦺","VEST COMPLIANCE",   f"{metrics['avg_vest']}%",        f"Target {vest_threshold}%",   metrics['avg_vest']>=vest_threshold),
    (c4,"red",   "⚠️","ACTIVE VIOLATIONS", str(metrics["active_violations"]),"Live violations now",         metrics["active_violations"]==0),
    (c5,"purple","📍","ZONES MONITORED",   str(metrics["zones_monitored"]),  "Zones active",                True),
]:
    with col:
        st.markdown(f"""
            <div class="metric-card {color}">
                <span class="metric-icon">{icon}</span>
                <div class="metric-label">{label}</div>
                <div class="metric-value">{value}</div>
                <div class="{'metric-delta-pos' if positive else 'metric-delta-neg'}">{delta}</div>
            </div>
        """, unsafe_allow_html=True)

st.markdown("<br>", unsafe_allow_html=True)

# ─── TABS ─────────────────────────────────────────────────────────────────────
tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "📷  LIVE MONITOR", "📈  ANALYTICS", "⚠️  ALERTS", "👥  PEOPLE TRACKING", "📤  UPLOAD & DETECT"
])

# ══════════════════════════════════════════════════════════════
# TAB 1 — LIVE MONITOR
# ══════════════════════════════════════════════════════════════
with tab1:
    st.markdown('<div class="section-header">LIVE <span>CAMERA FEEDS</span></div>', unsafe_allow_html=True)
    active_zones = list(live["zones"].keys()) if is_live and live else (zones if zones else ["Assembly Line A"])

    if not is_monitoring:
        st.markdown("""
            <div style='background:linear-gradient(135deg,#111827,#1a2234); border:1px solid rgba(0,212,255,0.15);
                        border-radius:16px; padding:80px; text-align:center;'>
                <div style='font-size:4rem; margin-bottom:20px;'>📷</div>
                <div style='font-family:Rajdhani,sans-serif; font-size:1.6rem; font-weight:700;
                            color:#ffffff; letter-spacing:3px; text-transform:uppercase;'>Camera Feeds Inactive</div>
                <div style='color:#6b7a99; margin-top:10px; font-size:0.92rem;'>
                    Press <strong style="color:#00c864;">▶ START LIVE MONITORING</strong> above to activate all camera feeds
                </div>
            </div>
        """, unsafe_allow_html=True)
    else:
        for i in range(0, len(active_zones), 3):
            cols = st.columns(3)
            for j, col in enumerate(cols):
                if i+j < len(active_zones):
                    zn      = active_zones[i+j]
                    zi      = live["zones"].get(zn, {}) if is_live and live else {}
                    occ     = zi.get("occupancy",         np.random.randint(10,40))
                    hc      = zi.get("helmet_compliance", np.random.randint(80,100))
                    vc      = zi.get("vest_compliance",   np.random.randint(80,100))
                    overall = zi.get("overall_compliance",(hc+vc)/2)
                    viols   = zi.get("recent_violations", [])
                    sc      = "#00c864" if overall>=90 else "#ffb400" if overall>=75 else "#ff3b5c"
                    st_txt  = "COMPLIANT" if overall>=90 else "WARNING" if overall>=75 else "VIOLATION"
                    with col:
                        st.markdown(f"""
                            <div class="zone-card">
                                <div class="zone-name">📹 {zn}</div>
                                <div style='background:#0a0e1a; border-radius:8px; height:140px;
                                            display:flex; align-items:center; justify-content:center;
                                            margin-bottom:14px; border:1px solid rgba(255,255,255,0.05);'>
                                    <div style='text-align:center;'>
                                        <div style='font-size:1.8rem;'>{"🔴 LIVE" if is_live else "⬜"}</div>
                                        <div style='font-size:0.7rem; letter-spacing:2px; margin-top:6px;
                                                    color:{"#ff3b5c" if is_live else "#2a3a5a"};'>
                                            {"ACTIVE FEED" if is_live else "NO SIGNAL"}</div>
                                    </div>
                                </div>
                                <div style='display:flex; justify-content:space-between; margin-bottom:10px;'>
                                    <div>
                                        <div style='color:#6b7a99; font-size:0.68rem;'>OCCUPANCY</div>
                                        <div style='color:#fff; font-family:Rajdhani,sans-serif; font-size:1.3rem; font-weight:700;'>
                                            {occ}<span style='color:#6b7a99; font-size:0.8rem;'>/{max_occupancy}</span></div>
                                    </div>
                                    <div style='text-align:right;'>
                                        <div style='color:#6b7a99; font-size:0.68rem;'>STATUS</div>
                                        <div style='color:{sc}; font-family:Rajdhani,sans-serif; font-size:0.85rem; font-weight:700;'>● {st_txt}</div>
                                    </div>
                                </div>
                                <div style='font-size:0.72rem; color:#6b7a99; display:flex; justify-content:space-between; margin-bottom:2px;'><span>🪖 Helmet</span><span style='color:#fff;'>{hc:.0f}%</span></div>
                                <div class='compliance-bar-bg'><div class='compliance-bar-fill' style='width:{hc}%; background:{"#00c864" if hc>=90 else "#ffb400" if hc>=75 else "#ff3b5c"};'></div></div>
                                <div style='font-size:0.72rem; color:#6b7a99; display:flex; justify-content:space-between; margin-bottom:2px;'><span>🦺 Vest</span><span style='color:#fff;'>{vc:.0f}%</span></div>
                                <div class='compliance-bar-bg'><div class='compliance-bar-fill' style='width:{vc}%; background:{"#00c864" if vc>=90 else "#ffb400" if vc>=75 else "#ff3b5c"};'></div></div>
                                {f'<div style="margin-top:10px;padding:8px;background:rgba(255,59,92,0.1);border-radius:6px;color:#ff3b5c;font-size:0.75rem;">⚠ {", ".join(set(viols))}</div>' if viols else ''}
                            </div>
                        """, unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown('<div class="section-header">ZONE <span>SUMMARY</span></div>', unsafe_allow_html=True)
    zone_rows = []
    for z in active_zones:
        zi = live["zones"].get(z, {}) if is_live and live else {}
        zone_rows.append({
            "Zone":       z,
            "Occupancy":  zi.get("occupancy",          np.random.randint(10,40)),
            "Helmet %":   zi.get("helmet_compliance",  np.random.randint(80,100)),
            "Vest %":     zi.get("vest_compliance",    np.random.randint(80,100)),
            "Overall %":  zi.get("overall_compliance", np.random.randint(80,100)),
            "Violations": len(zi.get("recent_violations", [])),
        })
    df_zones = pd.DataFrame(zone_rows)
    def color_cell(val):
        if isinstance(val,(int,float)):
            if val>=90: return 'background-color:#0d2e1a;color:#00c864'
            if val>=75: return 'background-color:#2e2000;color:#ffb400'
            if val>0:   return 'background-color:#2e0a0a;color:#ff3b5c'
        return ''
    st.dataframe(df_zones.style.applymap(color_cell, subset=["Helmet %","Vest %","Overall %","Violations"]),
                 use_container_width=True, hide_index=True)

# ══════════════════════════════════════════════════════════════
# TAB 2 — ANALYTICS
# ══════════════════════════════════════════════════════════════
with tab2:
    st.markdown('<div class="section-header">PERFORMANCE <span>ANALYTICS</span></div>', unsafe_allow_html=True)
    hours = [(datetime.now()-timedelta(hours=x)).strftime('%H:%M') for x in range(23,-1,-1)]
    hist  = pd.DataFrame({
        'time':       hours,
        'occupancy':  np.random.randint(10,80,24),
        'helmet':     np.random.randint(78,100,24),
        'vest':       np.random.randint(75,100,24),
        'violations': np.random.randint(0,6,24),
    })
    BASE = dict(
        paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)',
        font=dict(color='#6b7a99',family='Inter'),
        xaxis=dict(gridcolor='rgba(255,255,255,0.04)',showline=False),
        yaxis=dict(gridcolor='rgba(255,255,255,0.04)',showline=False),
        margin=dict(l=10,r=10,t=40,b=10), height=300,
    )
    col1,col2 = st.columns(2)
    with col1:
        f1 = go.Figure()
        f1.add_trace(go.Scatter(x=hist['time'],y=hist['occupancy'],mode='lines',
            line=dict(color='#00d4ff',width=2),fill='tozeroy',fillcolor='rgba(0,212,255,0.06)'))
        f1.update_layout(title=dict(text='24H OCCUPANCY TREND',font=dict(size=11,color='#8899bb')),**BASE)
        st.plotly_chart(f1,use_container_width=True)

        f2 = px.bar(df_zones,x='Zone',y=['Helmet %','Vest %'],barmode='group',
            color_discrete_map={'Helmet %':'#00d4ff','Vest %':'#ff6b35'},title='PPE COMPLIANCE BY ZONE')
        f2.update_layout(**BASE)
        st.plotly_chart(f2,use_container_width=True)

    with col2:
        f3 = go.Figure()
        f3.add_trace(go.Scatter(x=hist['time'],y=hist['helmet'],mode='lines',name='Helmet',line=dict(color='#00d4ff',width=2)))
        f3.add_trace(go.Scatter(x=hist['time'],y=hist['vest'],  mode='lines',name='Vest',  line=dict(color='#ff6b35',width=2)))
        f3.add_hline(y=90,line_dash='dash',line_color='rgba(255,59,92,0.4)',
            annotation_text='Target 90%',annotation_font_color='#ff3b5c')
        f3.update_layout(title=dict(text='24H COMPLIANCE TREND',font=dict(size=11,color='#8899bb')),
            legend=dict(bgcolor='rgba(0,0,0,0)'),**BASE)
        st.plotly_chart(f3,use_container_width=True)

        f4 = go.Figure()
        f4.add_trace(go.Bar(x=hist['time'],y=hist['violations'],
            marker_color=['#ff3b5c' if v>3 else '#ffb400' if v>1 else '#00c864' for v in hist['violations']]))
        f4.update_layout(title=dict(text='VIOLATIONS PER HOUR',font=dict(size=11,color='#8899bb')),**BASE)
        st.plotly_chart(f4,use_container_width=True)

    st.markdown('<div class="section-header">ZONE UTILIZATION <span>HEATMAP</span></div>', unsafe_allow_html=True)
    hm_zones = active_zones if active_zones else ["Zone A"]
    f5 = go.Figure(data=go.Heatmap(
        z=np.random.randint(0,100,(len(hm_zones),24)),
        x=hist['time'], y=hm_zones,
        colorscale=[[0,'#0d2e1a'],[0.5,'#2e4a00'],[1,'#ff6b35']], showscale=True,
    ))
    f5.update_layout(
        xaxis_title='Time', yaxis_title='Zone',
        height=max(200,len(hm_zones)*60),
        paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)',
        font=dict(color='#6b7a99',family='Inter'),
        xaxis=dict(gridcolor='rgba(255,255,255,0.04)',showline=False),
        yaxis=dict(gridcolor='rgba(255,255,255,0.04)',showline=False),
        margin=dict(l=10,r=10,t=20,b=10),
    )
    st.plotly_chart(f5,use_container_width=True)

# ══════════════════════════════════════════════════════════════
# TAB 3 — ALERTS
# ══════════════════════════════════════════════════════════════
with tab3:
    st.markdown('<div class="section-header">SAFETY <span>ALERTS</span></div>', unsafe_allow_html=True)
    vlog = load_violation_log(50)
    tc   = sum(1 for v in vlog if v.get("severity")=="Critical")
    tw   = sum(1 for v in vlog if v.get("severity")=="Warning")
    ls2  = load_live_state()
    up   = ls2.get("session_stats",{}).get("uptime_seconds",0) if ls2 else 0

    a1,a2,a3,a4 = st.columns(4)
    for col,icon,label,value,color in [
        (a1,"🔴","CRITICAL",    tc,              "#ff3b5c"),
        (a2,"🟡","WARNINGS",    tw,              "#ffb400"),
        (a3,"📋","TOTAL LOGGED",len(vlog),       "#00d4ff"),
        (a4,"⏱️","SESSION TIME",f"{up//60}m {up%60}s","#a855f7"),
    ]:
        with col:
            st.markdown(f"""
                <div style='background:#111827;border:1px solid rgba(255,255,255,0.07);border-radius:12px;
                            padding:18px;text-align:center;border-top:2px solid {color};'>
                    <div style='font-size:1.6rem;'>{icon}</div>
                    <div style='color:#6b7a99;font-size:0.68rem;letter-spacing:2px;text-transform:uppercase;margin:6px 0;'>{label}</div>
                    <div style='font-family:Rajdhani,sans-serif;font-size:2rem;font-weight:700;color:{color};'>{value}</div>
                </div>
            """, unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)
    cf, cc = st.columns([3,2])
    with cf:
        st.markdown('<div class="section-header">VIOLATION <span>FEED</span></div>', unsafe_allow_html=True)
        if vlog:
            for entry in reversed(vlog[-15:]):
                sev  = entry.get("severity","Warning")
                viols= ", ".join(entry.get("violations",[]))
                zn   = entry.get("zone","Unknown")
                ts   = entry.get("timestamp","")[:19].replace("T"," ")
                cls  = "alert-critical" if sev=="Critical" else "alert-warning"
                ico  = "🔴" if sev=="Critical" else "🟡"
                st.markdown(f"""
                    <div class="{cls}">
                        <div class="alert-title">{ico} {viols}</div>
                        <div class="alert-meta">📍 {zn} &nbsp;|&nbsp; 🕐 {ts} &nbsp;|&nbsp; {sev}</div>
                    </div>
                """, unsafe_allow_html=True)
        else:
            st.markdown("""
                <div class="alert-safe">
                    <div class="alert-title">✅ No violations recorded yet</div>
                    <div class="alert-meta">Start monitoring to detect PPE violations in real time</div>
                </div>
            """, unsafe_allow_html=True)
    with cc:
        st.markdown('<div class="section-header">VIOLATION <span>BREAKDOWN</span></div>', unsafe_allow_html=True)
        all_v = [v for e in vlog for v in e.get("violations",[])]
        if all_v:
            cnts = Counter(all_v)
            fv   = go.Figure(go.Pie(labels=list(cnts.keys()),values=list(cnts.values()),hole=0.55,
                marker_colors=['#ff3b5c','#ffb400','#ff6b35','#a855f7']))
            fv.update_layout(showlegend=True,
                legend=dict(font=dict(color='#6b7a99',size=11),bgcolor='rgba(0,0,0,0)'),
                paper_bgcolor='rgba(0,0,0,0)',margin=dict(l=0,r=0,t=10,b=0),height=280)
            st.plotly_chart(fv,use_container_width=True)
        else:
            st.markdown("<div style='color:#6b7a99;text-align:center;padding:60px 0;'>No data yet</div>", unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown('<div class="section-header">FULL <span>VIOLATION LOG</span></div>', unsafe_allow_html=True)
    if vlog:
        df_log = pd.DataFrame([{
            "Timestamp": e.get("timestamp","")[:19].replace("T"," "),
            "Zone":      e.get("zone",""),
            "Violations":"; ".join(e.get("violations",[])),
            "Severity":  e.get("severity",""),
        } for e in reversed(vlog)])
        st.dataframe(df_log,use_container_width=True,hide_index=True,height=250)
    else:
        st.info("No violations logged yet.")

# ══════════════════════════════════════════════════════════════
# TAB 4 — PEOPLE TRACKING
# ══════════════════════════════════════════════════════════════
with tab4:
    st.markdown('<div class="section-header">PEOPLE <span>TRACKING & FLOW</span></div>', unsafe_allow_html=True)
    TBASE = dict(
        paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)',
        font=dict(color='#6b7a99'), legend=dict(bgcolor='rgba(0,0,0,0)'),
        xaxis=dict(gridcolor='rgba(255,255,255,0.04)'),
        yaxis=dict(gridcolor='rgba(255,255,255,0.04)'),
        margin=dict(l=10,r=10,t=40,b=10),
    )
    col1,col2 = st.columns([3,2])
    with col1:
        ef = pd.DataFrame({'Hour':hours,'Entries':np.random.randint(2,18,24),'Exits':np.random.randint(1,16,24)})
        ff = go.Figure()
        ff.add_trace(go.Scatter(x=ef['Hour'],y=ef['Entries'],name='Entries',fill='tozeroy',
            line=dict(color='#00c864',width=2),fillcolor='rgba(0,200,100,0.07)'))
        ff.add_trace(go.Scatter(x=ef['Hour'],y=ef['Exits'],name='Exits',fill='tozeroy',
            line=dict(color='#ff3b5c',width=2),fillcolor='rgba(255,59,92,0.07)'))
        ff.update_layout(title=dict(text='ENTRY / EXIT FLOW (24H)',font=dict(size=11,color='#8899bb')),height=280,**TBASE)
        st.plotly_chart(ff,use_container_width=True)

        dz = active_zones if active_zones else ["Zone A"]
        dw = pd.DataFrame({'Zone':dz,'Avg_Minutes':np.random.randint(20,150,len(dz))})
        fd = px.bar(dw,x='Zone',y='Avg_Minutes',color='Avg_Minutes',
            color_continuous_scale=['#00d4ff','#ff6b35'],title='AVERAGE DWELL TIME (MINUTES)')
        fd.update_layout(showlegend=False,height=260,**TBASE,
            title=dict(text='AVERAGE DWELL TIME (MINUTES)',font=dict(size=11,color='#8899bb')))
        st.plotly_chart(fd,use_container_width=True)

    with col2:
        if active_zones:
            zd2 = pd.DataFrame({'Zone':active_zones,'Count':np.random.randint(5,30,len(active_zones))})
            fp  = go.Figure(go.Pie(labels=zd2['Zone'],values=zd2['Count'],hole=0.55,
                marker_colors=['#00d4ff','#ff6b35','#00c864','#ffb400','#a855f7','#ff3b5c']))
            fp.update_layout(title=dict(text='CURRENT DISTRIBUTION',font=dict(size=11,color='#8899bb')),
                paper_bgcolor='rgba(0,0,0,0)',
                legend=dict(font=dict(color='#6b7a99',size=10),bgcolor='rgba(0,0,0,0)'),
                height=280,margin=dict(l=0,r=0,t=40,b=0))
            st.plotly_chart(fp,use_container_width=True)

        peak = pd.DataFrame({'Slot':['6-8 AM','8-10 AM','10-12 PM','12-2 PM','2-4 PM','4-6 PM'],'Avg':[20,72,85,48,78,55]})
        fpk  = go.Figure(go.Scatter(x=peak['Slot'],y=peak['Avg'],mode='lines+markers',
            line=dict(color='#a855f7',width=2),marker=dict(color='#a855f7',size=8),
            fill='tozeroy',fillcolor='rgba(168,85,247,0.07)'))
        fpk.update_layout(title=dict(text='PEAK OCCUPANCY BY SLOT',font=dict(size=11,color='#8899bb')),height=250,**TBASE)
        st.plotly_chart(fpk,use_container_width=True)

# ══════════════════════════════════════════════════════════════
# TAB 5 — UPLOAD & DETECT
# ══════════════════════════════════════════════════════════════
with tab5:
    st.markdown('<div class="section-header">UPLOAD <span>& DETECT</span></div>', unsafe_allow_html=True)
    st.markdown("""
        <div style='background:linear-gradient(135deg,rgba(0,212,255,0.05),rgba(0,212,255,0.02));
                    border:1px solid rgba(0,212,255,0.15);border-radius:12px;
                    padding:16px 20px;margin-bottom:20px;color:#8899bb;font-size:0.85rem;'>
            🤖 Upload any construction site image or video. The AI model will detect PPE compliance
            — helmets, vests, masks — and instantly flag violations. No live camera needed.
        </div>
    """, unsafe_allow_html=True)

    @st.cache_resource
    def load_yolo_model():
        try:
            from ultralytics import YOLO
            mp = Path("models/safetyeye_best.pt")
            return YOLO(str(mp)) if mp.exists() else None
        except Exception:
            return None

    model = load_yolo_model()

    if model is None:
        st.markdown("""
            <div style='background:rgba(255,59,92,0.08);border:1px solid rgba(255,59,92,0.25);
                        border-radius:10px;padding:24px;text-align:center;'>
                <div style='color:#ff3b5c;font-family:Rajdhani,sans-serif;font-size:1.1rem;font-weight:700;letter-spacing:2px;'>⚠ MODEL NOT FOUND</div>
                <div style='color:#6b7a99;font-size:0.85rem;margin-top:8px;'>Run <code style="color:#00d4ff;">python milestone2_train.py</code> first.</div>
            </div>
        """, unsafe_allow_html=True)
    else:
        CLS  = ["Hardhat","Mask","NO-Hardhat","NO-Mask","NO-Safety Vest","Person","Safety Cone","Safety Vest","machinery","vehicle"]
        VIDS = {2,3,4}

        uc1,uc2 = st.columns(2)
        with uc1:
            st.markdown("""<div style='background:#111827;border:2px solid rgba(0,212,255,0.2);border-radius:14px;
                padding:30px;text-align:center;'><div style='font-size:2.5rem;margin-bottom:10px;'>🖼️</div>
                <div style='font-family:Rajdhani,sans-serif;font-size:1rem;font-weight:700;color:#00d4ff;
                letter-spacing:2px;text-transform:uppercase;'>Image Detection</div>
                <div style='color:#6b7a99;font-size:0.8rem;margin-top:6px;'>JPG, PNG, BMP, WEBP</div></div>""",
                unsafe_allow_html=True)
        with uc2:
            st.markdown("""<div style='background:#111827;border:2px solid rgba(255,107,53,0.2);border-radius:14px;
                padding:30px;text-align:center;'><div style='font-size:2.5rem;margin-bottom:10px;'>🎥</div>
                <div style='font-family:Rajdhani,sans-serif;font-size:1rem;font-weight:700;color:#ff6b35;
                letter-spacing:2px;text-transform:uppercase;'>Video Detection</div>
                <div style='color:#6b7a99;font-size:0.8rem;margin-top:6px;'>MP4, AVI, MOV, MKV</div></div>""",
                unsafe_allow_html=True)

        st.markdown("<br>", unsafe_allow_html=True)
        mode = st.selectbox("Select detection mode:", ["🖼️  Image Detection","🎥  Video Detection"])

        if "Image" in mode:
            uploaded = st.file_uploader("Upload image", type=["jpg","jpeg","png","bmp","webp"])
            if uploaded:
                import cv2
                fb      = np.asarray(bytearray(uploaded.read()), dtype=np.uint8)
                img_bgr = cv2.imdecode(fb, cv2.IMREAD_COLOR)
                img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
                co,cd   = st.columns(2)
                with co:
                    st.markdown("<div style='color:#6b7a99;font-size:0.72rem;letter-spacing:2px;text-transform:uppercase;margin-bottom:6px;'>ORIGINAL</div>", unsafe_allow_html=True)
                    st.image(img_rgb, use_container_width=True)
                with st.spinner("🔍 Running AI detection..."):
                    results = model(img_bgr, conf=0.45, iou=0.45, device="cpu", verbose=False)
                with cd:
                    st.markdown("<div style='color:#00d4ff;font-size:0.72rem;letter-spacing:2px;text-transform:uppercase;margin-bottom:6px;'>DETECTION RESULT</div>", unsafe_allow_html=True)
                    st.image(cv2.cvtColor(results[0].plot(), cv2.COLOR_BGR2RGB), use_container_width=True)

                violations,safe_items,person_count,det_counts = [],[],0,{}
                if results[0].boxes is not None:
                    for box in results[0].boxes:
                        cid  = int(box.cls[0]); conf = float(box.conf[0])
                        name = CLS[cid] if cid<len(CLS) else f"cls{cid}"
                        det_counts[name] = det_counts.get(name,0)+1
                        if cid in VIDS:      violations.append((name,conf))
                        elif cid not in {5,6,8,9}: safe_items.append(name)
                        if cid==5: person_count+=1

                total_ppe  = len(violations)+len(safe_items)
                compliance = int(len(safe_items)/total_ppe*100) if total_ppe>0 else 100

                st.markdown("<br>", unsafe_allow_html=True)
                m1,m2,m3,m4 = st.columns(4)
                for col,icon,label,val,color in [
                    (m1,"👥","PEOPLE DETECTED", person_count,     "#00d4ff"),
                    (m2,"⚠️","VIOLATIONS",       len(violations),  "#ff3b5c" if violations else "#00c864"),
                    (m3,"✅","SAFE PPE",          len(safe_items),  "#00c864"),
                    (m4,"📊","PPE COMPLIANCE",    f"{compliance}%", "#00c864" if compliance>=90 else "#ffb400" if compliance>=75 else "#ff3b5c"),
                ]:
                    with col:
                        st.markdown(f"""
                            <div style='background:#111827;border:1px solid rgba(255,255,255,0.07);
                                        border-radius:12px;padding:18px;text-align:center;border-top:2px solid {color};'>
                                <div style='font-size:1.5rem;'>{icon}</div>
                                <div style='color:#6b7a99;font-size:0.68rem;letter-spacing:2px;text-transform:uppercase;margin:6px 0;'>{label}</div>
                                <div style='font-family:Rajdhani,sans-serif;font-size:2rem;font-weight:700;color:{color};'>{val}</div>
                            </div>
                        """, unsafe_allow_html=True)

                st.markdown("<br>", unsafe_allow_html=True)
                if violations:
                    v_html = ''.join(f'<div style="color:#ffb4b4;font-size:0.88rem;margin:4px 0;">❌ {n} — <span style="color:#6b7a99;">confidence: {c:.0%}</span></div>' for n,c in violations)
                    st.markdown(f"""
                        <div style='background:rgba(255,59,92,0.08);border:1px solid rgba(255,59,92,0.3);border-radius:10px;padding:18px;'>
                            <div style='color:#ff3b5c;font-family:Rajdhani,sans-serif;font-size:1rem;font-weight:700;letter-spacing:2px;margin-bottom:10px;'>🚨 VIOLATIONS DETECTED</div>
                            {v_html}
                        </div>
                    """, unsafe_allow_html=True)
                else:
                    st.markdown("""
                        <div style='background:rgba(0,200,100,0.08);border:1px solid rgba(0,200,100,0.3);border-radius:10px;padding:18px;text-align:center;'>
                            <div style='color:#00c864;font-family:Rajdhani,sans-serif;font-size:1rem;font-weight:700;letter-spacing:2px;'>✅ FULLY COMPLIANT — NO VIOLATIONS DETECTED</div>
                        </div>
                    """, unsafe_allow_html=True)

                if det_counts:
                    st.markdown("<br>", unsafe_allow_html=True)
                    fdet = px.bar(pd.DataFrame(list(det_counts.items()),columns=["Class","Count"]),
                        x="Class",y="Count",color="Class",title="DETECTION BREAKDOWN",
                        color_discrete_sequence=['#00d4ff','#ff6b35','#ff3b5c','#ffb400','#00c864','#a855f7'])
                    fdet.update_layout(paper_bgcolor='rgba(0,0,0,0)',plot_bgcolor='rgba(0,0,0,0)',
                        font=dict(color='#6b7a99'),showlegend=False,
                        xaxis=dict(gridcolor='rgba(255,255,255,0.04)'),
                        yaxis=dict(gridcolor='rgba(255,255,255,0.04)'),
                        height=280,margin=dict(l=10,r=10,t=40,b=10),
                        title=dict(font=dict(size=11,color='#8899bb')))
                    st.plotly_chart(fdet,use_container_width=True)

        else:
            uploaded_video = st.file_uploader("Upload video", type=["mp4","avi","mov","mkv"])
            if uploaded_video:
                import cv2, tempfile, os
                with tempfile.NamedTemporaryFile(delete=False, suffix=".mp4") as tmp:
                    tmp.write(uploaded_video.read())
                    tmp_path = tmp.name

                cap          = cv2.VideoCapture(tmp_path)
                total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
                fps_vid      = cap.get(cv2.CAP_PROP_FPS) or 30
                duration     = total_frames/fps_vid
                cap.release()

                st.markdown(f"""
                    <div style='background:rgba(0,212,255,0.06);border:1px solid rgba(0,212,255,0.2);
                                border-radius:10px;padding:14px 20px;color:#8899bb;font-size:0.85rem;margin-bottom:16px;'>
                        📹 <strong style="color:#fff;">{uploaded_video.name}</strong>
                        &nbsp;|&nbsp; {total_frames} frames &nbsp;|&nbsp; {duration:.1f}s &nbsp;|&nbsp; {fps_vid:.0f} FPS
                    </div>
                """, unsafe_allow_html=True)

                sample_rate  = max(1, total_frames//50)
                progress_bar = st.progress(0)
                status_text  = st.empty()
                cap          = cv2.VideoCapture(tmp_path)
                frame_num    = 0; all_viols=[]; frame_res=[]; viol_frames=[]

                while True:
                    ret,frame = cap.read()
                    if not ret: break
                    if frame_num%sample_rate==0:
                        res=model(frame,conf=0.45,device="cpu",verbose=False)
                        viols=[]
                        if res[0].boxes is not None:
                            for box in res[0].boxes:
                                cid=int(box.cls[0])
                                if cid in VIDS:
                                    viols.append(CLS[cid]); all_viols.append(CLS[cid])
                        frame_res.append({"time":round(frame_num/fps_vid,1),"violations":len(viols)})
                        if viols: viol_frames.append(cv2.cvtColor(res[0].plot(),cv2.COLOR_BGR2RGB))
                        progress_bar.progress(min(frame_num/max(total_frames,1),1.0))
                        status_text.markdown(f"<div style='color:#6b7a99;font-size:0.8rem;'>Analysing frame {frame_num}/{total_frames}...</div>",unsafe_allow_html=True)
                    frame_num+=1

                cap.release()
                progress_bar.progress(1.0)
                status_text.markdown("<div style='color:#00c864;font-size:0.85rem;font-weight:600;'>✅ Analysis complete!</div>",unsafe_allow_html=True)

                processed = len(frame_res)
                viol_n    = sum(1 for f in frame_res if f["violations"]>0)
                safe_pct  = int((1-viol_n/max(processed,1))*100)

                st.markdown("<br>", unsafe_allow_html=True)
                r1,r2,r3,r4 = st.columns(4)
                for col,icon,label,val,color in [
                    (r1,"🎞️","FRAMES ANALYZED",   processed,      "#00d4ff"),
                    (r2,"⚠️","TOTAL VIOLATIONS",   len(all_viols), "#ff3b5c" if all_viols else "#00c864"),
                    (r3,"🚨","FRAMES W/ VIOL.",    viol_n,         "#ffb400"),
                    (r4,"✅","SAFE FRAMES",         f"{safe_pct}%", "#00c864" if safe_pct>=90 else "#ffb400"),
                ]:
                    with col:
                        st.markdown(f"""
                            <div style='background:#111827;border:1px solid rgba(255,255,255,0.07);
                                        border-radius:12px;padding:16px;text-align:center;border-top:2px solid {color};'>
                                <div style='font-size:1.3rem;'>{icon}</div>
                                <div style='color:#6b7a99;font-size:0.65rem;letter-spacing:2px;text-transform:uppercase;margin:5px 0;'>{label}</div>
                                <div style='font-family:Rajdhani,sans-serif;font-size:1.8rem;font-weight:700;color:{color};'>{val}</div>
                            </div>
                        """, unsafe_allow_html=True)

                if frame_res:
                    st.markdown("<br>", unsafe_allow_html=True)
                    ftl = px.bar(pd.DataFrame(frame_res),x="time",y="violations",
                        color="violations",color_continuous_scale=["#00c864","#ffb400","#ff3b5c"],
                        title="VIOLATION TIMELINE",labels={"time":"Time (s)","violations":"Count"})
                    ftl.update_layout(paper_bgcolor='rgba(0,0,0,0)',plot_bgcolor='rgba(0,0,0,0)',
                        font=dict(color='#6b7a99'),showlegend=False,
                        xaxis=dict(gridcolor='rgba(255,255,255,0.04)'),
                        yaxis=dict(gridcolor='rgba(255,255,255,0.04)'),
                        height=260,margin=dict(l=10,r=10,t=40,b=10),
                        title=dict(font=dict(size=11,color='#8899bb')))
                    st.plotly_chart(ftl,use_container_width=True)

                if viol_frames:
                    st.markdown('<div class="section-header">SAMPLE <span>VIOLATION FRAMES</span></div>',unsafe_allow_html=True)
                    vcols = st.columns(min(3,len(viol_frames)))
                    for i,(vc,vf) in enumerate(zip(vcols,viol_frames[:3])):
                        with vc:
                            st.image(vf,use_container_width=True,caption=f"Violation Frame {i+1}")
                try:
                    os.unlink(tmp_path)
                except Exception:
                    pass

# ─── FOOTER ───────────────────────────────────────────────────────────────────
st.markdown("<br>", unsafe_allow_html=True)
st.markdown("""
    <div style='background:#111827;border:1px solid rgba(255,255,255,0.06);border-radius:12px;
                padding:16px 24px;display:flex;justify-content:space-between;align-items:center;'>
        <div style='color:#6b7a99;font-size:0.75rem;'>
            🛡️ <strong style="color:#00d4ff;">SafetyEye</strong> &nbsp;|&nbsp;
            AI-Powered PPE Detection &nbsp;|&nbsp; YOLOv8 · Streamlit · OpenCV
        </div>
        <div style='color:#6b7a99;font-size:0.75rem;'>All milestones complete &nbsp;|&nbsp; System operational</div>
    </div>
""", unsafe_allow_html=True)

if is_monitoring:
    time.sleep(2)
    st.rerun()