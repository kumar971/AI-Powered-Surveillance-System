"""
pipeline.py — Main inference pipeline with integrated zone monitoring.
ONLY CHANGE: added zone polygon + intrusion check inside tracking loop.
All behavior/detection/tracking logic is UNTOUCHED.
"""

import time
import cv2
import numpy as np
from datetime import datetime

import config as C
from detection import PersonDetector
from tracker import PersonTracker
from behavior import BehaviourClassifier
from features import extract_features
from sequence_buffer import SequenceBufferManager
from skeleton import draw_skeleton, draw_bbox_label, draw_fps_info, draw_timestamp
from alert_system import AlertManager


class SurveillancePipeline:

    def __init__(self, model_path=None, receiver_email="", alerts_enabled=True, camera_id="Cam1"):
        print("[Pipeline] Initialising...")
        self.detector   = PersonDetector()
        self.tracker    = PersonTracker()
        self.classifier = BehaviourClassifier(model_path=model_path)
        self.buffers    = SequenceBufferManager()

        self._frame_times = []
        self._fps = 0.0
        self._frame_count = 0

        # Clean ID remapping
        self._id_map = {}
        self._next_display_id = 1

        # Alert system for abnormal behaviour
        self.alert_mgr = AlertManager(
            receiver_email=receiver_email,
            enabled=alerts_enabled,
            camera_id=camera_id,
        )

        # ── ADDED: Zone monitoring ────────────────────────────────────
        self.zone_polygon = []
        self.zone_orig_w = 1
        self.zone_orig_h = 1
        self.zone_cooldown = {}

        print("[Pipeline] Ready.")

    def set_zone(self, points, orig_w, orig_h):
        """Set restricted zone polygon."""
        self.zone_polygon = points
        self.zone_orig_w = orig_w
        self.zone_orig_h = orig_h
        print(f"[Pipeline] Zone set with {len(points)} points")

    def _point_in_zone(self, point, scaled_zone):
        if len(scaled_zone) < 3:
            return False
        return cv2.pointPolygonTest(
            np.array(scaled_zone, dtype=np.int32), point, False) >= 0

    def _get_scaled_zone(self, fw, fh):
        if not self.zone_polygon:
            return []
        return [(int(x * fw / self.zone_orig_w), int(y * fh / self.zone_orig_h))
                for x, y in self.zone_polygon]
    # ── END ADDED ─────────────────────────────────────────────────────

    def _remap_id(self, internal_id):
        if internal_id not in self._id_map:
            self._id_map[internal_id] = self._next_display_id
            self._next_display_id += 1
        return self._id_map[internal_id]

    def _cleanup_id_map(self, active_internal_ids):
        if self._frame_count % 300 == 0:
            stale = [k for k in self._id_map if k not in active_internal_ids]
            for k in stale:
                del self._id_map[k]

    def process_frame(self, frame, draw=True):
        t_start = time.time()
        self._frame_count += 1

        try:
            return self._process_inner(frame, draw, t_start)
        except Exception as e:
            print(f"[Pipeline] Frame {self._frame_count} error: {e}")
            elapsed = time.time() - t_start
            self._frame_times.append(elapsed)
            if len(self._frame_times) > 30:
                self._frame_times.pop(0)
            return frame, []

    def _process_inner(self, frame, draw, t_start):
        h, w = frame.shape[:2]
        if w > C.DISPLAY_WIDTH:
            scale = C.DISPLAY_WIDTH / w
            frame = cv2.resize(frame, None, fx=scale, fy=scale)

        fh, fw = frame.shape[:2]
        scaled_zone = self._get_scaled_zone(fw, fh)  # ADDED

        # Detection
        if self._frame_count % C.PROCESS_EVERY_N == 0:
            detections = self.detector.detect(frame)
        else:
            detections = []

        # Tracking
        try:
            tracked = self.tracker.update(detections, frame)
        except Exception as e:
            print(f"[Pipeline] Tracker error: {e}")
            tracked = []

        # Per-person processing
        active_ids = set()
        active_internal = set()
        persons = []

        for trk in tracked:
            raw_tid = trk["track_id"]
            if isinstance(raw_tid, str):
                raw_tid = hash(raw_tid) % 100000
            active_internal.add(raw_tid)
            tid = self._remap_id(raw_tid)
            active_ids.add(tid)

            buf = self.buffers.get_or_create(tid)

            feat, valid = extract_features(
                trk["keypoints_xy"], trk["keypoints_conf"], trk["bbox_xywh"]
            )
            if valid:
                buf.push(feat, fps=max(self._fps, 1.0))

            seq = buf.get_sequence()
            if seq is not None:
                label, conf = self.classifier.classify(seq)
                label, conf = buf.smooth_label(label, conf)
            else:
                label, conf = buf.last_label, buf.last_conf

            # ── ADDED: Zone intrusion check ───────────────────────────
            inside_zone = False
            if scaled_zone:
                x1, y1, x2, y2 = trk["bbox_xyxy"]
                if self._point_in_zone((x1, y2), scaled_zone) or \
                   self._point_in_zone((x2, y2), scaled_zone):
                    inside_zone = True
            # ── END ADDED ─────────────────────────────────────────────

            persons.append({
                "track_id":       tid,
                "label":          label,
                "confidence":     conf,
                "bbox_xyxy":      trk["bbox_xyxy"],
                "keypoints_xy":   trk["keypoints_xy"],
                "keypoints_conf": trk["keypoints_conf"],
                "inside_zone":    inside_zone,  # ADDED
            })

        self.buffers.mark_inactive(active_ids)
        self.buffers.cleanup()
        self._cleanup_id_map(active_internal)

        # Drawing
        if draw:
            # ── ADDED: Draw zone overlay ──────────────────────────────
            if scaled_zone:
                ov = frame.copy()
                cv2.fillPoly(ov, [np.array(scaled_zone)], (0, 0, 80))
                cv2.addWeighted(ov, 0.3, frame, 0.7, 0, frame)
                cv2.polylines(frame, [np.array(scaled_zone)], True, (0, 0, 255), 2)
            # ── END ADDED ─────────────────────────────────────────────

            for p in persons:
                # ADDED: red colour if inside zone
                if p["inside_zone"]:
                    colour = (0, 0, 255)
                else:
                    colour = C.colour_for_id(p["track_id"])

                draw_skeleton(frame, p["keypoints_xy"], p["keypoints_conf"],
                              track_colour=colour, line_thickness=2, point_radius=4)

                # ADDED: append zone warning to label
                disp_label = p["label"]
                if p["inside_zone"]:
                    disp_label = f"{p['label']} [ZONE]"

                draw_bbox_label(frame, p["bbox_xyxy"], p["track_id"],
                                disp_label, p["confidence"], colour)

            draw_fps_info(frame, self._fps, len(persons))
            now = datetime.now().strftime("LIVE | %H:%M:%S | %d %b %Y")
            draw_timestamp(frame, now)

        # ── Alerts: behavior (existing) + zone (ADDED) ────────────────
        now_t = time.time()
        new_intruders = []     # persons whose cooldown just expired → triggers alert
        all_zone_persons = []  # ALL persons currently inside zone (for email/DB)

        for p in persons:
            # Existing behavior alert
            self.alert_mgr.check_and_alert(
                frame, p["track_id"], p["label"], p["confidence"]
            )

            if p["inside_zone"]:
                all_zone_persons.append(p)  # everyone in zone right now
                cd_key = (p["track_id"], "ZONE")
                if (now_t - self.zone_cooldown.get(cd_key, 0)) > 10:
                    self.zone_cooldown[cd_key] = now_t
                    new_intruders.append(p)  # only newly triggered ones

        # Alert fires when at least one new intruder detected.
        # Email + DB list ALL current zone occupants, not just the new one.
        if new_intruders:
            self.alert_mgr.log_zone_intrusion_multi(
                frame, new_intruders, all_zone_persons
            )

        elapsed = time.time() - t_start
        self._frame_times.append(elapsed)
        if len(self._frame_times) > 30:
            self._frame_times.pop(0)
        avg = sum(self._frame_times) / len(self._frame_times)
        self._fps = 1.0 / max(avg, 1e-6)

        return frame, persons

    def process_video(self, video_path, output_path=None, show=False):
        cap = cv2.VideoCapture(video_path if video_path != "webcam" else 0)
        if not cap.isOpened():
            print(f"[Pipeline] Cannot open {video_path}")
            return
        fps = cap.get(cv2.CAP_PROP_FPS) or 30
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

        writer = None
        if output_path:
            out_w = min(w, C.DISPLAY_WIDTH)
            out_h = int(h * (out_w / w))
            writer = cv2.VideoWriter(output_path, cv2.VideoWriter_fourcc(*"mp4v"),
                                     fps, (out_w, out_h))
        frame_idx = 0
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            frame_idx += 1
            annotated, persons = self.process_frame(frame)
            if writer:
                writer.write(annotated)
            if show:
                cv2.imshow("AI Surveillance", annotated)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
            if frame_idx % 100 == 0:
                print(f"  Frame {frame_idx}/{total} | FPS: {self._fps:.1f}")
        cap.release()
        if writer:
            writer.release()
        if show:
            cv2.destroyAllWindows()
