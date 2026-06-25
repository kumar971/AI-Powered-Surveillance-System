"""
app.py — AI Surveillance System (Integrated)

Flow: Upload video → Enter email → Click Start → Draw zone → Process
Processing loop: Detection + Tracking + Behavior + Zone check + Alerts (all in ONE loop)

Run: streamlit run app.py
"""

import os, sys, time, tempfile
import cv2
import numpy as np
import streamlit as st
from datetime import datetime

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config as C

st.set_page_config(
    page_title=C.PAGE_TITLE, page_icon=C.PAGE_ICON,
    layout="wide", initial_sidebar_state="expanded",
)

# ─── CSS ──────────────────────────────────────────────────────────────
st.markdown("""
<style>
    .main .block-container { padding-top: 0.5rem; padding-bottom: 0.5rem; }

    .main-header {
        background: linear-gradient(135deg, #0f0f23 0%, #1a1a3e 50%, #0d1b2a 100%);
        color: #e0e0e0; padding: 0.8rem 1.5rem; border-radius: 10px;
        margin-bottom: 0.8rem; border: 1px solid #2a2a5a;
    }
    .main-header h1 { margin:0; font-size:1.4rem; color:#00d4ff; }
    .main-header p  { margin:0.2rem 0 0; font-size:0.8rem; color:#8899aa; }

    /* Constrain video */
    .stImage > img { max-height: 420px !important; border-radius: 8px; object-fit: contain !important; }

    .stat-card {
        background: linear-gradient(135deg, #141428, #1a1a3e);
        border: 1px solid #2a2a5a; border-radius: 8px;
        padding: 0.6rem; text-align: center;
    }
    .stat-card .val { font-size:1.6rem; font-weight:700; color:#00d4ff; }
    .stat-card .lbl { font-size:0.7rem; color:#8899aa; text-transform:uppercase; }

    .detection-log {
        background: #0f0f1a; border: 1px solid #2a2a4a; border-radius: 6px;
        padding: 0.5rem; max-height: 280px; overflow-y: auto;
        font-family: monospace; font-size: 0.72rem;
    }
    .log-entry { padding:0.2rem 0.4rem; margin:0.15rem 0; border-radius:3px; border-left:3px solid; }
    .log-running  { border-color:#ff3366; background:rgba(255,51,102,0.08); color:#ff8899; }
    .log-falling  { border-color:#ff0000; background:rgba(255,0,0,0.12); color:#ff6666; }
    .log-fighting { border-color:#ff0044; background:rgba(255,0,68,0.12); color:#ff6688; }
    .log-zone     { border-color:#ff6b6b; background:rgba(255,107,107,0.15); color:#ff6b6b; }

    /* LIGHT SIDEBAR */
    section[data-testid="stSidebar"] { background: #f0f2f6 !important; }
    section[data-testid="stSidebar"] * { color: #1a1a2e !important; }
    section[data-testid="stSidebar"] .stMarkdown h3 { color: #0d47a1 !important; }

    #MainMenu {visibility:hidden;} footer {visibility:hidden;} header {visibility:hidden;}
</style>
""", unsafe_allow_html=True)

# ─── Zone drawing function ────────────────────────────────────────────
def draw_zone_cv2(video_path):
    """Open OpenCV window to draw restricted zone polygon."""
    cap = cv2.VideoCapture(video_path)
    cap.set(cv2.CAP_PROP_POS_FRAMES, 30)
    ret, frame = cap.read()
    cap.release()
    if not ret:
        return [], 640, 360

    points = []
    def mouse(event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN:
            points.append((x, y))

    cv2.namedWindow("Draw Zone", cv2.WINDOW_NORMAL)
    cv2.setWindowProperty("Draw Zone", cv2.WND_PROP_TOPMOST, 1)
    cv2.setMouseCallback("Draw Zone", mouse)

    while True:
        temp = frame.copy()
        for p in points:
            cv2.circle(temp, p, 5, (0, 0, 255), -1)
        if len(points) > 1:
            cv2.polylines(temp, [np.array(points)], True, (0, 255, 0), 2)
        cv2.putText(temp, "Click points | ENTER=confirm | BACKSPACE=undo | ESC=skip",
                    (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        cv2.imshow("Draw Zone", temp)
        key = cv2.waitKey(1)
        if key == 13: break
        elif key == 8 and points: points.pop()
        elif key == 27: points = []; break
    cv2.destroyAllWindows()
    return points, frame.shape[1], frame.shape[0]

# ─── Session state ────────────────────────────────────────────────────
for k, v in [("running", False), ("detection_log", []), ("show_db", False),
             ("selected_image", None), ("phase", "idle"),
             ("zone_pts", []), ("zone_ow", 1), ("zone_oh", 1), ("video_path", None)]:
    if k not in st.session_state:
        st.session_state[k] = v

@st.cache_resource
def load_pipeline(_receiver_email="", _alerts_enabled=True):
    from pipeline import SurveillancePipeline
    return SurveillancePipeline(
        receiver_email=_receiver_email,
        alerts_enabled=_alerts_enabled,
    )

# ─── Header ───────────────────────────────────────────────────────────
st.markdown("""
<div class="main-header">
    <h1>🛡️ AI-Powered Security & Surveillance System</h1>
    <p>Behaviour recognition · Restricted zone monitoring · Multi-person tracking · Auto alerts</p>
</div>
""", unsafe_allow_html=True)

# ─── Sidebar ──────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("### ⚙️ Configuration")
    st.markdown("---")
    st.markdown("**📹 Input**")
    source = st.radio("Source", ["Upload Video", "Webcam"], label_visibility="collapsed")

    uploaded_file = None
    if source == "Upload Video":
        uploaded_file = st.file_uploader("Upload video", type=["mp4","avi","mov","mkv","webm"])

    st.markdown("---")
    st.markdown("**🎛️ Performance**")
    frame_width = st.select_slider("Frame Width", [320, 480, 640, 800, 960], value=640)
    det_conf = st.slider("Detection Confidence", 0.2, 0.8, 0.50, 0.05)
    smoothing = st.slider("Label Smoothing", 1, 15, C.SMOOTHING_WINDOW)

    st.markdown("---")
    st.markdown("**🚨 Alert System**")
    alerts_enabled = st.checkbox("Enable Auto Alerts", True)
    receiver_email = st.text_input("📧 Alert Email", placeholder="receiver@gmail.com")

    st.markdown("---")
    st.markdown("**🚧 Restricted Zone**")
    zone_enabled = st.checkbox("Enable Zone Monitoring", True,
                                help="Draw restricted zone before processing starts")

    st.markdown("---")
    import torch
    st.markdown(f"**💻 Device:** {'🟢 GPU' if torch.cuda.is_available() else '🟡 CPU'}")

    st.markdown("---")
    c1, c2 = st.columns(2)
    start_btn = c1.button("▶️ Start", use_container_width=True, type="primary")
    stop_btn = c2.button("⏹️ Stop", use_container_width=True)

# Apply settings
C.DETECT_CONF = det_conf
C.DISPLAY_WIDTH = frame_width
C.SMOOTHING_WINDOW = smoothing

# ─── Main layout ──────────────────────────────────────────────────────
col_vid, col_info = st.columns([3, 1])

with col_vid:
    video_ph = st.empty()

with col_info:
    sr = st.columns(2)
    fps_ph = sr[0].empty()
    det_ph = sr[1].empty()
    st.markdown("#### 📋 Detection Log")
    log_ph = st.empty()
    st.markdown("#### 📊 Active Persons")
    per_ph = st.empty()

# ─── Stop handler ─────────────────────────────────────────────────────
if stop_btn:
    st.session_state.running = False
    st.session_state.phase = "idle"

# ─── Start handler ────────────────────────────────────────────────────
if start_btn:
    if source == "Upload Video" and uploaded_file:
        with tempfile.NamedTemporaryFile(delete=False, suffix=".mp4") as tmp:
            tmp.write(uploaded_file.read())
            st.session_state.video_path = tmp.name
        st.session_state.phase = "draw_zone" if zone_enabled else "process"
        st.rerun()
    elif source == "Webcam":
        st.session_state.video_path = "webcam"
        st.session_state.phase = "process"
        st.rerun()
    else:
        st.warning("Upload a video or select Webcam.")

# ─── Phase: DRAW ZONE ────────────────────────────────────────────────
if st.session_state.phase == "draw_zone":
    vp = st.session_state.video_path
    if vp and vp != "webcam":
        st.info("🔲 Draw restricted zone → Click points → Press ENTER (Alt+Tab if window hidden) → Press ESC to skip")
        pts, ow, oh = draw_zone_cv2(vp)
        st.session_state.zone_pts = pts
        st.session_state.zone_ow = ow
        st.session_state.zone_oh = oh
        st.session_state.phase = "process"
        st.rerun()
    else:
        st.session_state.phase = "process"
        st.rerun()

# ─── Phase: PROCESS ──────────────────────────────────────────────────
if st.session_state.phase == "process":
    pipeline = load_pipeline(
        _receiver_email=receiver_email,
        _alerts_enabled=alerts_enabled,
    )
    pipeline.alert_mgr.receiver_email = receiver_email
    pipeline.alert_mgr.enabled = alerts_enabled

    # Set zone if drawn
    if st.session_state.zone_pts and len(st.session_state.zone_pts) >= 3:
        pipeline.set_zone(st.session_state.zone_pts,
                          st.session_state.zone_ow, st.session_state.zone_oh)
        st.success(f"✅ Zone set with {len(st.session_state.zone_pts)} points")

    vp = st.session_state.video_path
    cap = cv2.VideoCapture(vp if vp != "webcam" else 0)
    if not cap.isOpened():
        st.error("Cannot open video source.")
        st.session_state.phase = "idle"
    else:
        st.session_state.running = True
        try:
            while st.session_state.running:
                ret, frame = cap.read()
                if not ret:
                    if vp != "webcam":
                        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                        continue
                    break

                annotated, persons = pipeline.process_frame(frame, draw=True)
                rgb = cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB)
                video_ph.image(rgb, channels="RGB", use_container_width=True)

                fps_ph.markdown(f'<div class="stat-card"><div class="val">{pipeline._fps:.1f}</div><div class="lbl">FPS</div></div>', unsafe_allow_html=True)
                det_ph.markdown(f'<div class="stat-card"><div class="val">{len(persons)}</div><div class="lbl">Persons</div></div>', unsafe_allow_html=True)

                # Log abnormal behavior + zone intrusions
                for p in persons:
                    if p["label"] in ("Fighting", "Running"):
                        st.session_state.detection_log.insert(0, {
                            "time": datetime.now().strftime("%H:%M:%S"),
                            "id": p["track_id"], "label": p["label"],
                            "conf": p["confidence"], "type": "behavior",
                        })
                    if p.get("inside_zone", False):
                        st.session_state.detection_log.insert(0, {
                            "time": datetime.now().strftime("%H:%M:%S"),
                            "id": p["track_id"], "label": "ZONE INTRUSION",
                            "conf": 1.0, "type": "zone",
                        })
                    if len(st.session_state.detection_log) > 30:
                        st.session_state.detection_log = st.session_state.detection_log[:30]

                if st.session_state.detection_log:
                    html = '<div class="detection-log">'
                    for e in st.session_state.detection_log[:15]:
                        if e.get("type") == "zone":
                            css = "zone"
                        else:
                            css = e["label"].lower().replace(" ", "")
                        html += f'<div class="log-entry log-{css}">[{e["time"]}] ID {e["id"]} — {e["label"]} ({e["conf"]:.2f})</div>'
                    html += '</div>'
                    log_ph.markdown(html, unsafe_allow_html=True)

                if persons:
                    md = "| ID | Behaviour | Zone | Conf |\n|:---:|:---|:---:|:---:|\n"
                    for p in sorted(persons, key=lambda x: x["track_id"]):
                        z = "🔴" if p.get("inside_zone") else "🟢"
                        md += f"| **{p['track_id']}** | {p['label']} | {z} | {p['confidence']:.2f} |\n"
                    per_ph.markdown(md)

                time.sleep(0.001)

        except Exception as e:
            st.error(f"Error: {e}")
        finally:
            cap.release()
            st.session_state.running = False
            st.session_state.phase = "idle"
            if vp and vp != "webcam":
                try: os.unlink(vp)
                except: pass

# ─── Default view ─────────────────────────────────────────────────────
if st.session_state.phase == "idle" and not start_btn:
    with col_vid:
        st.markdown("""
        <div style="background:#0a0a1a; border:2px dashed #2a2a5a; border-radius:10px;
                    padding:3rem 1.5rem; text-align:center; color:#556677;">
            <div style="font-size:2.5rem; margin-bottom:0.8rem;">📹</div>
            <div style="font-size:1rem; color:#8899aa;">Upload a video or connect webcam</div>
            <div style="font-size:0.8rem;">Start → Draw Zone → Auto Detection + Alerts</div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("---")
    fc = st.columns(4)
    for col, (ic, ti, de) in zip(fc, [
        ("🎯","Person Detection","YOLOv8 pose model"),
        ("🦴","Full Skeleton","17 COCO keypoints"),
        ("🏃","6 Behaviours","Walk, Stand, Sit, Run, Fall, Fight"),
        ("🚧","Zone + Alerts","Restricted area + email alerts"),
    ]):
        col.markdown(f'<div style="background:#141428; border:1px solid #2a2a5a; border-radius:8px; padding:1rem; text-align:center; height:120px;"><div style="font-size:1.8rem;">{ic}</div><div style="font-size:0.85rem; font-weight:600; color:#00d4ff; margin:0.3rem 0;">{ti}</div><div style="font-size:0.7rem; color:#778899;">{de}</div></div>', unsafe_allow_html=True)

# ─── Alert Database Viewer ────────────────────────────────────────────
st.markdown("---")
st.markdown("### 🚨 Alert & Intrusion History")

db_col1, db_col2 = st.columns(2)
with db_col1:
    if st.button("📂 View Alert Database"):
        st.session_state.show_db = True
with db_col2:
    if st.button("❌ Close Database"):
        st.session_state.show_db = False
        st.session_state.selected_image = None

if st.session_state.show_db:
    import sqlite3, pandas as pd
    from alert_system import DB_PATH

    try:
        conn = sqlite3.connect(DB_PATH, check_same_thread=False)
        cursor = conn.cursor()
        cursor.execute("SELECT * FROM alerts ORDER BY id DESC")
        rows = cursor.fetchall()

        if rows:
            df = pd.DataFrame(rows, columns=["ID", "Message", "Timestamp", "Image Path"])
            st.dataframe(df, use_container_width=True)

            st.markdown("#### 🔍 View Screenshot")
            selected_id = st.number_input("Enter Alert ID", min_value=1, step=1)

            if st.button("Show Screenshot"):
                cursor.execute("SELECT image_path FROM alerts WHERE id=?", (selected_id,))
                result = cursor.fetchone()
                if result:
                    st.session_state.selected_image = result[0]
                else:
                    st.session_state.selected_image = None
                    st.warning("Alert ID not found")
        else:
            st.info("No alerts yet. Alerts auto-capture on abnormal behaviour or zone intrusion.")

        conn.close()
    except Exception as e:
        st.error(f"Database error: {e}")

if st.session_state.selected_image:
    if os.path.exists(st.session_state.selected_image):
        st.image(st.session_state.selected_image, caption="Alert Screenshot", use_container_width=True)
    else:
        st.warning("Screenshot file not found")
