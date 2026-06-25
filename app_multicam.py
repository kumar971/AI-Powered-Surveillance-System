"""
app_multicam.py — Dual-Camera AI Surveillance with Cross-Camera / Cross-Video ReID

Key fixes vs previous version:
  1. ReID now uses face (FaceNet) + body (ResNet18) embeddings with persistent gallery.
     Works across SEPARATE video files, not just live streams.
  2. No wall-clock time-gating — identities persist forever so Video 1 persons
     are correctly matched in Video 2.
  3. camera_id stored in every alert DB row.
  4. Full alert viewer with screenshot + all details (from app.py parity).
  5. register() now takes full frame (not pre-cropped) so face detection works.

Run:
    streamlit run app_multicam.py
"""

import os, sys, time, tempfile
import cv2
import numpy as np
import streamlit as st
from datetime import datetime

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config as C

st.set_page_config(
    page_title="Dual-Camera AI Surveillance",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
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

    .cam-header {
        background: linear-gradient(90deg, #141428, #1a2040);
        border: 1px solid #2a2a5a; border-radius: 8px;
        padding: 0.4rem 0.8rem; margin-bottom: 0.4rem;
        font-size: 0.85rem; color: #00d4ff; font-weight: 600;
    }

    .stImage > img { max-height: 380px !important; border-radius: 6px; object-fit: contain !important; }

    .stat-card {
        background: linear-gradient(135deg, #141428, #1a1a3e);
        border: 1px solid #2a2a5a; border-radius: 8px;
        padding: 0.5rem; text-align: center;
    }
    .stat-card .val { font-size:1.4rem; font-weight:700; color:#00d4ff; }
    .stat-card .lbl { font-size:0.65rem; color:#8899aa; text-transform:uppercase; }

    .detection-log {
        background: #0f0f1a; border: 1px solid #2a2a4a; border-radius: 6px;
        padding: 0.4rem; max-height: 240px; overflow-y: auto;
        font-family: monospace; font-size: 0.68rem;
    }
    .log-entry { padding:0.15rem 0.3rem; margin:0.1rem 0; border-radius:3px; border-left:3px solid; }
    .log-running  { border-color:#ff3366; background:rgba(255,51,102,0.08); color:#ff8899; }
    .log-falling  { border-color:#ff0000; background:rgba(255,0,0,0.12); color:#ff6666; }
    .log-fighting { border-color:#ff0044; background:rgba(255,0,68,0.12); color:#ff6688; }
    .log-zone     { border-color:#ff6b6b; background:rgba(255,107,107,0.15); color:#ff6b6b; }
    .log-reid     { border-color:#00d4ff; background:rgba(0,212,255,0.08); color:#00d4ff; }

    .alert-detail-card {
        background: linear-gradient(135deg, #0f0f23, #141428);
        border: 1px solid #2a2a5a; border-radius: 10px;
        padding: 1.2rem; margin: 0.5rem 0;
    }
    .alert-detail-title { font-size:1.1rem; font-weight:700; color:#00d4ff; margin-bottom:0.6rem; }
    .alert-detail-row { display:flex; justify-content:space-between;
        padding:0.3rem 0; border-bottom:1px solid #1a1a3a; font-size:0.85rem; }
    .alert-detail-label { color:#8899aa; }
    .alert-detail-value { color:#e0e0e0; font-weight:600; }

    section[data-testid="stSidebar"] { background: #f0f2f6 !important; }
    section[data-testid="stSidebar"] * { color: #1a1a2e !important; }
    section[data-testid="stSidebar"] .stMarkdown h3 { color: #0d47a1 !important; }

    #MainMenu {visibility:hidden;} footer {visibility:hidden;} header {visibility:hidden;}
</style>
""", unsafe_allow_html=True)


# ─── Session state ────────────────────────────────────────────────────
DEFAULTS = {
    "running": False,
    "phase": "idle",
    "detection_log": [],
    "vid_path_1": None,
    "vid_path_2": None,
    "zone_pts_1": [], "zone_ow_1": 1, "zone_oh_1": 1,
    "zone_pts_2": [], "zone_ow_2": 1, "zone_oh_2": 1,
    "reid_events": [],
    "show_db": False,
    "selected_alert_id": None,
    "alert_detail": None,
}
for k, v in DEFAULTS.items():
    if k not in st.session_state:
        st.session_state[k] = v


# ─── Cached resources ─────────────────────────────────────────────────
@st.cache_resource
def load_pipeline_cached(cam_id, camera_label="Cam1"):
    from pipeline import SurveillancePipeline
    p = SurveillancePipeline(camera_id=camera_label)
    return p

@st.cache_resource
def load_reid_manager(body_thresh=0.70, face_thresh=0.65, max_age=150):
    from multi_camera_reid import GlobalReIDManager
    return GlobalReIDManager(
        num_cameras=2,
        similarity_thresh=body_thresh,
        face_thresh=face_thresh,
        max_track_age=max_age,
    )


# ─── Zone drawing ─────────────────────────────────────────────────────
def draw_zone_cv2(video_path, window_title="Draw Zone"):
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
    cv2.namedWindow(window_title, cv2.WINDOW_NORMAL)
    cv2.setWindowProperty(window_title, cv2.WND_PROP_TOPMOST, 1)
    cv2.setMouseCallback(window_title, mouse)
    while True:
        temp = frame.copy()
        for p in points:
            cv2.circle(temp, p, 5, (0, 0, 255), -1)
        if len(points) > 1:
            cv2.polylines(temp, [np.array(points)], True, (0, 255, 0), 2)
        cv2.putText(temp, f"{window_title} | ENTER=confirm  BACKSPACE=undo  ESC=skip",
                    (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 0), 2)
        cv2.imshow(window_title, temp)
        key = cv2.waitKey(1)
        if key == 13: break
        elif key == 8 and points: points.pop()
        elif key == 27: points = []; break
    cv2.destroyAllWindows()
    return points, frame.shape[1], frame.shape[0]


# ─── Header ───────────────────────────────────────────────────────────
st.markdown("""
<div class="main-header">
    <h1>🛡️ Multi-Camera AI Surveillance </h1>
    <p>Stable person IDs across cameras &amp; separate video files </p>
</div>
""", unsafe_allow_html=True)


# ─── Sidebar ──────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("### ⚙️ Configuration")
    st.markdown("---")

    st.markdown("**📹 Camera 1**")
    src1 = st.radio("Source 1", ["Upload Video", "Webcam (0)"], key="src1", label_visibility="collapsed")
    up1 = None
    if src1 == "Upload Video":
        up1 = st.file_uploader("Camera 1 video", type=["mp4","avi","mov","mkv","webm"], key="up1")

    st.markdown("**📹 Camera 2**")
    src2 = st.radio("Source 2", ["Upload Video", "Webcam (1)"], key="src2", label_visibility="collapsed")
    up2 = None
    if src2 == "Upload Video":
        up2 = st.file_uploader("Camera 2 video", type=["mp4","avi","mov","mkv","webm"], key="up2")

    st.markdown("---")
    st.markdown("**🎛️ Performance**")
    frame_width  = st.select_slider("Frame Width", [320, 480, 640], value=480)
    det_conf     = st.slider("Detection Confidence", 0.2, 0.8, 0.40, 0.05)
    smoothing    = st.slider("Label Smoothing", 1, 15, C.SMOOTHING_WINDOW)

    st.markdown("---")
    st.markdown("**🪪 Cross-Camera ReID**")
    body_thresh  = st.slider("Body Match Threshold", 0.50, 0.90, 0.70, 0.05,
                              help="Cosine similarity for body appearance matching. Higher = stricter.")
    face_thresh  = st.slider("Face Match Threshold", 0.50, 0.85, 0.65, 0.05,
                              help="Cosine similarity for face matching (more reliable). Lower threshold still works well.")
    max_reid_age = st.slider("Track Keep-Alive (frames)", 50, 300, 150,
                              help="How many frames to keep a person in gallery after last seen")

    st.markdown("---")
    st.markdown("**🚨 Alert System**")
    alerts_enabled = st.checkbox("Enable Auto Alerts", True)
    receiver_email = st.text_input("📧 Alert Email", placeholder="receiver@gmail.com")

    st.markdown("---")
    st.markdown("**🚧 Restricted Zone**")
    zone_enabled = st.checkbox("Enable Zone Monitoring", True)

    st.markdown("---")
    import torch
    st.markdown(f"**💻 Device:** {'🟢 GPU' if torch.cuda.is_available() else '🟡 CPU'}")

    st.markdown("---")
    c1, c2 = st.columns(2)
    start_btn = c1.button("▶️ Start", use_container_width=True, type="primary")
    stop_btn  = c2.button("⏹️ Stop",  use_container_width=True)

# Apply config
C.DETECT_CONF      = det_conf
C.DISPLAY_WIDTH    = frame_width
C.SMOOTHING_WINDOW = smoothing

if stop_btn:
    st.session_state.running = False
    st.session_state.phase   = "idle"


# ─── Start handler ────────────────────────────────────────────────────
if start_btn:
    ok = True

    if src1 == "Upload Video":
        if up1:
            with tempfile.NamedTemporaryFile(delete=False, suffix=".mp4") as tmp:
                tmp.write(up1.read())
                st.session_state.vid_path_1 = tmp.name
        else:
            st.warning("Upload a video for Camera 1."); ok = False
    else:
        st.session_state.vid_path_1 = "webcam0"

    if src2 == "Upload Video":
        if up2:
            with tempfile.NamedTemporaryFile(delete=False, suffix=".mp4") as tmp:
                tmp.write(up2.read())
                st.session_state.vid_path_2 = tmp.name
        else:
            st.warning("Upload a video for Camera 2."); ok = False
    else:
        st.session_state.vid_path_2 = "webcam1"

    if ok:
        st.session_state.phase = "draw_zone" if zone_enabled else "process"
        st.rerun()


# ─── Phase: DRAW ZONES ────────────────────────────────────────────────
if st.session_state.phase == "draw_zone":
    st.info("🔲 Draw restricted zones for each camera. Press ENTER to confirm, ESC to skip.")

    vp1 = st.session_state.vid_path_1
    vp2 = st.session_state.vid_path_2

    if vp1 and vp1 not in ("webcam0", "webcam1"):
        st.write("**Camera 1 zone** — drawing window will open...")
        pts, ow, oh = draw_zone_cv2(vp1, "Camera 1 — Draw Zone")
        st.session_state.zone_pts_1 = pts
        st.session_state.zone_ow_1  = ow
        st.session_state.zone_oh_1  = oh

    if vp2 and vp2 not in ("webcam0", "webcam1"):
        st.write("**Camera 2 zone** — drawing window will open...")
        pts, ow, oh = draw_zone_cv2(vp2, "Camera 2 — Draw Zone")
        st.session_state.zone_pts_2 = pts
        st.session_state.zone_ow_2  = ow
        st.session_state.zone_oh_2  = oh

    st.session_state.phase = "process"
    st.rerun()


# ─── Layout ───────────────────────────────────────────────────────────
cam_col1, cam_col2 = st.columns(2)

with cam_col1:
    st.markdown('<div class="cam-header">📹 Camera 1</div>', unsafe_allow_html=True)
    vid_ph1 = st.empty()
    stat_cols1 = st.columns(3)
    fps_ph1 = stat_cols1[0].empty()
    det_ph1 = stat_cols1[1].empty()
    gid_ph1 = stat_cols1[2].empty()

with cam_col2:
    st.markdown('<div class="cam-header">📹 Camera 2</div>', unsafe_allow_html=True)
    vid_ph2 = st.empty()
    stat_cols2 = st.columns(3)
    fps_ph2 = stat_cols2[0].empty()
    det_ph2 = stat_cols2[1].empty()
    gid_ph2 = stat_cols2[2].empty()

st.markdown("---")
log_col, table_col = st.columns([1, 1])

with log_col:
    st.markdown("#### 📋 Event Log")
    log_ph = st.empty()

with table_col:
    st.markdown("#### 🌐 Global ID Table (Cross-Camera)")
    table_ph = st.empty()

st.markdown("#### 🪪 ReID Events")
reid_ph = st.empty()


def stat_card(val, label):
    return (f'<div class="stat-card">'
            f'<div class="val">{val}</div>'
            f'<div class="lbl">{label}</div></div>')


# ─── Phase: PROCESS ──────────────────────────────────────────────────
if st.session_state.phase == "process":

    # Load pipelines (one per camera) — pass camera_id label so alerts tag correctly
    pipe1 = load_pipeline_cached(0, "Cam1")
    pipe2 = load_pipeline_cached(1, "Cam2")

    # Update runtime settings
    for pipe, cam_label in [(pipe1, "Cam1"), (pipe2, "Cam2")]:
        pipe.alert_mgr.receiver_email = receiver_email
        pipe.alert_mgr.enabled = alerts_enabled
        pipe.alert_mgr.camera_id = cam_label

    # Set zones
    if st.session_state.zone_pts_1 and len(st.session_state.zone_pts_1) >= 3:
        pipe1.set_zone(st.session_state.zone_pts_1,
                       st.session_state.zone_ow_1, st.session_state.zone_oh_1)
    if st.session_state.zone_pts_2 and len(st.session_state.zone_pts_2) >= 3:
        pipe2.set_zone(st.session_state.zone_pts_2,
                       st.session_state.zone_ow_2, st.session_state.zone_oh_2)

    # Load ReID manager (persistent across reruns via cache)
    reid = load_reid_manager(body_thresh, face_thresh, max_reid_age)

    # Open video captures
    def _open_cap(vp):
        if vp == "webcam0": return cv2.VideoCapture(0)
        if vp == "webcam1": return cv2.VideoCapture(1)
        return cv2.VideoCapture(vp)

    vp1 = st.session_state.vid_path_1
    vp2 = st.session_state.vid_path_2
    cap1 = _open_cap(vp1)
    cap2 = _open_cap(vp2)

    if not cap1.isOpened():
        st.error("Cannot open Camera 1.")
        st.session_state.phase = "idle"
    elif not cap2.isOpened():
        st.error("Cannot open Camera 2.")
        st.session_state.phase = "idle"
    else:
        st.session_state.running = True

        # Track which global IDs appear in which cameras
        global_id_cameras: dict[int, set] = {}   # gid → set of cam ids

        try:
            while st.session_state.running:
                # ── Read frames ───────────────────────────────────────
                ret1, frame1 = cap1.read()
                ret2, frame2 = cap2.read()

                if not ret1:
                    if vp1 not in ("webcam0", "webcam1"):
                        cap1.set(cv2.CAP_PROP_POS_FRAMES, 0)
                        ret1, frame1 = cap1.read()
                    if not ret1: break

                if not ret2:
                    if vp2 not in ("webcam0", "webcam1"):
                        cap2.set(cv2.CAP_PROP_POS_FRAMES, 0)
                        ret2, frame2 = cap2.read()
                    if not ret2: break

                # ── Surveillance pipeline ─────────────────────────────
                annotated1, persons1 = pipe1.process_frame(frame1, draw=True)
                annotated2, persons2 = pipe2.process_frame(frame2, draw=True)

                # ── Cross-camera ReID ─────────────────────────────────
                # Pass the FULL frame so FaceNet can detect faces properly.
                # The new register() API takes frame instead of pre-cropped image.
                cam1_gid_map: dict[int, int] = {}
                cam2_gid_map: dict[int, int] = {}

                for p in persons1:
                    gid = reid.register(
                        camera_id=0,
                        local_track_id=p["track_id"],
                        bbox_xyxy=p["bbox_xyxy"],
                        frame=frame1,
                    )
                    cam1_gid_map[p["track_id"]] = gid
                    global_id_cameras.setdefault(gid, set()).add(0)

                for p in persons2:
                    gid = reid.register(
                        camera_id=1,
                        local_track_id=p["track_id"],
                        bbox_xyxy=p["bbox_xyxy"],
                        frame=frame2,
                    )
                    cam2_gid_map[p["track_id"]] = gid
                    global_id_cameras.setdefault(gid, set()).add(1)

                # Tick ReID (age old tracks)
                reid.tick(0)
                reid.tick(1)

                # ── Overlay global IDs on annotated frames ────────────
                def overlay_gid(frame, persons, gid_map):
                    for p in persons:
                        gid = gid_map.get(p["track_id"])
                        if gid is None:
                            continue
                        x1, y1, x2, y2 = p["bbox_xyxy"]
                        # NOTE: cv2.putText cannot render unicode/emoji — use plain ASCII only
                        # Cross-camera persons get [X] suffix instead of emoji
                        tag = f"G:{gid}"
                        # Draw background pill
                        (tw, th), _ = cv2.getTextSize(tag, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
                        cv2.rectangle(frame, (x1, y2 + 2), (x1 + tw + 6, y2 + th + 10),
                                      (0, 80, 120), -1)
                        cv2.putText(frame, tag, (x1 + 3, y2 + th + 6),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 212, 255), 2, cv2.LINE_AA)
                    return frame

                annotated1 = overlay_gid(annotated1, persons1, cam1_gid_map)
                annotated2 = overlay_gid(annotated2, persons2, cam2_gid_map)

                # ── Display frames ────────────────────────────────────
                rgb1 = cv2.cvtColor(annotated1, cv2.COLOR_BGR2RGB)
                rgb2 = cv2.cvtColor(annotated2, cv2.COLOR_BGR2RGB)
                vid_ph1.image(rgb1, channels="RGB", use_container_width=True)
                vid_ph2.image(rgb2, channels="RGB", use_container_width=True)

                # ── Stat cards ────────────────────────────────────────
                fps_ph1.markdown(stat_card(f"{pipe1._fps:.1f}", "FPS"), unsafe_allow_html=True)
                det_ph1.markdown(stat_card(len(persons1), "Persons"), unsafe_allow_html=True)
                gid_ph1.markdown(stat_card(len(cam1_gid_map), "Global IDs"), unsafe_allow_html=True)

                fps_ph2.markdown(stat_card(f"{pipe2._fps:.1f}", "FPS"), unsafe_allow_html=True)
                det_ph2.markdown(stat_card(len(persons2), "Persons"), unsafe_allow_html=True)
                gid_ph2.markdown(stat_card(len(cam2_gid_map), "Global IDs"), unsafe_allow_html=True)

                # ── Log events ────────────────────────────────────────
                now_str = datetime.now().strftime("%H:%M:%S")

                def log_persons(persons, gid_map, cam_label):
                    for p in persons:
                        gid = gid_map.get(p["track_id"], "?")
                        if p["label"] in ("Falling", "Fighting", "Running"):
                            st.session_state.detection_log.insert(0, {
                                "time": now_str, "cam": cam_label,
                                "gid": gid, "local": p["track_id"],
                                "label": p["label"], "conf": p["confidence"],
                                "type": "behavior",
                            })
                        if p.get("inside_zone", False):
                            st.session_state.detection_log.insert(0, {
                                "time": now_str, "cam": cam_label,
                                "gid": gid, "local": p["track_id"],
                                "label": "ZONE INTRUSION", "conf": 1.0,
                                "type": "zone",
                            })
                    if len(st.session_state.detection_log) > 50:
                        st.session_state.detection_log = st.session_state.detection_log[:50]

                log_persons(persons1, cam1_gid_map, "Cam1")
                log_persons(persons2, cam2_gid_map, "Cam2")

                # ── ReID events ───────────────────────────────────────
                for gid, cams in global_id_cameras.items():
                    if len(cams) >= 2:
                        existing = [e for e in st.session_state.reid_events if e["gid"] == gid]
                        if not existing:
                            st.session_state.reid_events.insert(0, {
                                "time": now_str, "gid": gid, "cams": sorted(cams),
                            })
                            if len(st.session_state.reid_events) > 30:
                                st.session_state.reid_events = st.session_state.reid_events[:30]

                # ── Render event log ──────────────────────────────────
                if st.session_state.detection_log:
                    html = '<div class="detection-log">'
                    for e in st.session_state.detection_log[:20]:
                        css = "zone" if e["type"] == "zone" else e["label"].lower().replace(" ", "")
                        html += (f'<div class="log-entry log-{css}">'
                                 f'[{e["time"]}] {e["cam"]} G:{e["gid"]} '
                                 f'(local {e["local"]}) — {e["label"]} '
                                 f'({e["conf"]:.2f})</div>')
                    html += '</div>'
                    log_ph.markdown(html, unsafe_allow_html=True)

                # ── Global ID table ───────────────────────────────────
                all_persons = []
                for p in persons1:
                    gid = cam1_gid_map.get(p["track_id"], "?")
                    all_persons.append(("Cam1", gid, p["track_id"], p["label"],
                                        p["confidence"], "🔴" if p.get("inside_zone") else "🟢"))
                for p in persons2:
                    gid = cam2_gid_map.get(p["track_id"], "?")
                    all_persons.append(("Cam2", gid, p["track_id"], p["label"],
                                        p["confidence"], "🔴" if p.get("inside_zone") else "🟢"))

                if all_persons:
                    md = "| Camera | Global ID | Local ID | Behaviour | Zone | Conf |\n"
                    md += "|:---:|:---:|:---:|:---|:---:|:---:|\n"
                    for (cam, gid, lid, lbl, conf, zone) in sorted(all_persons, key=lambda x: x[1]):
                        md += f"| **{cam}** | **G:{gid}** | {lid} | {lbl} | {zone} | {conf:.2f} |\n"
                    table_ph.markdown(md)

                # ── ReID events panel ─────────────────────────────────
                if st.session_state.reid_events:
                    html = '<div class="detection-log">'
                    for e in st.session_state.reid_events[:15]:
                        cams_str = " + ".join(f"Cam{c+1}" for c in e["cams"])
                        html += (f'<div class="log-entry log-reid">'
                                 f'[{e["time"]}] 🌐 Global ID {e["gid"]} '
                                 f'seen across {cams_str}</div>')
                    html += '</div>'
                    reid_ph.markdown(html, unsafe_allow_html=True)

                time.sleep(0.001)

        except Exception as e:
            st.error(f"Processing error: {e}")
            import traceback
            st.code(traceback.format_exc())
        finally:
            cap1.release()
            cap2.release()
            st.session_state.running = False
            st.session_state.phase = "idle"
            for vp in [vp1, vp2]:
                if vp and vp not in ("webcam0", "webcam1"):
                    try: os.unlink(vp)
                    except: pass


# ─── Idle view ────────────────────────────────────────────────────────
if st.session_state.phase == "idle" and not start_btn:
    with cam_col1:
        st.markdown("""
        <div style="background:#0a0a1a; border:2px dashed #2a2a5a; border-radius:10px;
                    padding:2rem 1rem; text-align:center; color:#556677; min-height:200px;">
            <div style="font-size:2rem;">📹</div>
            <div style="font-size:0.85rem; color:#8899aa; margin-top:0.5rem;">Camera 1</div>
        </div>
        """, unsafe_allow_html=True)

    with cam_col2:
        st.markdown("""
        <div style="background:#0a0a1a; border:2px dashed #2a2a5a; border-radius:10px;
                    padding:2rem 1rem; text-align:center; color:#556677; min-height:200px;">
            <div style="font-size:2rem;">📹</div>
            <div style="font-size:0.85rem; color:#8899aa; margin-top:0.5rem;">Camera 2</div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("---")
st.markdown("---")
st.markdown("### 🚨 Alert & Intrusion History")

db_c1, db_c2 = st.columns(2)
with db_c1:
    if st.button("📂 View Alert Database"):
        st.session_state.show_db = True
        st.session_state.alert_detail = None
with db_c2:
    if st.button("❌ Close Database"):
        st.session_state.show_db = False
        st.session_state.alert_detail = None
        st.session_state.selected_alert_id = None

if st.session_state.show_db:
    import sqlite3
    try:
        import pandas as pd
        _has_pd = True
    except ImportError:
        _has_pd = False

    from alert_system import DB_PATH

    try:
        conn = sqlite3.connect(DB_PATH, check_same_thread=False)
        cursor = conn.cursor()

        # Detect columns (handles old DB without camera_id)
        cursor.execute("PRAGMA table_info(alerts)")
        cols_info = [row[1] for row in cursor.fetchall()]
        has_cam_col = "camera_id" in cols_info

        if has_cam_col:
            cursor.execute("SELECT id, camera_id, message, timestamp, image_path FROM alerts ORDER BY id DESC")
            col_names = ["ID", "Camera", "Message", "Timestamp", "Image Path"]
        else:
            cursor.execute("SELECT id, message, timestamp, image_path FROM alerts ORDER BY id DESC")
            col_names = ["ID", "Message", "Timestamp", "Image Path"]

        rows = cursor.fetchall()

        if rows:
            if _has_pd:
                df = pd.DataFrame(rows, columns=col_names)
                st.dataframe(df, use_container_width=True)
            else:
                # Fallback table
                md = "| " + " | ".join(col_names) + " |\n"
                md += "| " + " | ".join(["---"] * len(col_names)) + " |\n"
                for row in rows[:30]:
                    md += "| " + " | ".join(str(v) for v in row) + " |\n"
                st.markdown(md)

            # ── Screenshot viewer (ported from app.py + enhanced) ────
            st.markdown("---")
            st.markdown("#### 🔍 View Alert Details")

            search_col, btn_col = st.columns([3, 1])
            with search_col:
                selected_id = st.number_input(
                    "Enter Alert ID", min_value=1,
                    value=int(st.session_state.selected_alert_id or rows[0][0]),
                    step=1,
                )
            with btn_col:
                st.markdown("<br>", unsafe_allow_html=True)
                show_btn = st.button("🔎 Show Details", use_container_width=True)

            if show_btn:
                if has_cam_col:
                    cursor.execute(
                        "SELECT id, camera_id, message, timestamp, image_path FROM alerts WHERE id=?",
                        (selected_id,)
                    )
                else:
                    cursor.execute(
                        "SELECT id, message, timestamp, image_path FROM alerts WHERE id=?",
                        (selected_id,)
                    )
                result = cursor.fetchone()
                if result:
                    st.session_state.selected_alert_id = selected_id
                    st.session_state.alert_detail = result
                else:
                    st.session_state.alert_detail = None
                    st.warning(f"Alert ID {selected_id} not found.")

            # Render detail card
            if st.session_state.alert_detail:
                row = st.session_state.alert_detail

                if has_cam_col:
                    alert_id, camera, message, timestamp, img_path = row
                else:
                    alert_id, message, timestamp, img_path = row
                    camera = "—"

                detail_col, img_col = st.columns([1, 1])

                with detail_col:
                    st.markdown(f"""
<div class="alert-detail-card">
    <div class="alert-detail-title">🚨 Alert #{alert_id}</div>
    <div class="alert-detail-row">
        <span class="alert-detail-label">📷 Camera</span>
        <span class="alert-detail-value">{camera}</span>
    </div>
    <div class="alert-detail-row">
        <span class="alert-detail-label">⚠️ Event</span>
        <span class="alert-detail-value">{message}</span>
    </div>
    <div class="alert-detail-row">
        <span class="alert-detail-label">🕐 Time</span>
        <span class="alert-detail-value">{timestamp}</span>
    </div>
    <div class="alert-detail-row">
        <span class="alert-detail-label">💾 File</span>
        <span class="alert-detail-value" style="font-size:0.72rem; word-break:break-all;">{os.path.basename(img_path) if img_path else 'N/A'}</span>
    </div>
</div>
""", unsafe_allow_html=True)

                with img_col:
                    if img_path and os.path.exists(img_path):
                        img = cv2.imread(img_path)
                        if img is not None:
                            rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                            st.image(rgb, caption=f"Alert #{alert_id} — {camera}", use_container_width=True)
                        else:
                            st.warning("Could not read screenshot file.")
                    else:
                        st.info("📷 No screenshot available for this alert.")

        else:
            st.info("No alerts yet. Alerts are captured automatically on abnormal behaviour or zone intrusion.")

        conn.close()

    except Exception as e:
        st.error(f"Database error: {e}")
        import traceback
        st.code(traceback.format_exc())
