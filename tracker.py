"""
tracker.py — Multi-person tracking with improved DeepSORT / ByteTrack.

Key fixes for ID stability:
  1. Increased max_age so tracks survive brief occlusions.
  2. Lower cosine distance threshold for tighter appearance matching.
  3. IoU-based fallback when appearance features are weak.
  4. Confirmed tracks require fewer initial hits (n_init=3).

Supports two backends:
  - deep_sort_realtime (preferred, pip install deep-sort-realtime)
  - Simple IoU tracker (fallback if DeepSORT is unavailable)
"""

import numpy as np
import config as C


class SimpleIoUTracker:
    """
    Fallback tracker using IoU matching + Kalman-like velocity.
    Use this if deep_sort_realtime is not installed.
    """

    def __init__(self, max_age=50, iou_thresh=0.2):
        self.max_age = max_age
        self.iou_thresh = iou_thresh
        self.tracks = {}  # id -> {bbox, age, hits}
        self.next_id = 1

    @staticmethod
    def _iou(box1, box2):
        x1 = max(box1[0], box2[0])
        y1 = max(box1[1], box2[1])
        x2 = min(box1[2], box2[2])
        y2 = min(box1[3], box2[3])
        inter = max(0, x2 - x1) * max(0, y2 - y1)
        a1 = (box1[2] - box1[0]) * (box1[3] - box1[1])
        a2 = (box2[2] - box2[0]) * (box2[3] - box2[1])
        return inter / (a1 + a2 - inter + 1e-6)

    def update(self, detections):
        """
        Parameters
        ----------
        detections : list of (x1, y1, x2, y2, conf)

        Returns
        -------
        tracks : list of (track_id, x1, y1, x2, y2)
        """
        # Age all tracks
        for tid in list(self.tracks.keys()):
            self.tracks[tid]["age"] += 1
            if self.tracks[tid]["age"] > self.max_age:
                del self.tracks[tid]

        if not detections:
            return []

        det_boxes = [d[:4] for d in detections]
        matched_dets = set()
        matched_tracks = set()

        # Match by IoU
        pairs = []
        for tid, t in self.tracks.items():
            for di, db in enumerate(det_boxes):
                iou = self._iou(t["bbox"], db)
                if iou > self.iou_thresh:
                    pairs.append((iou, tid, di))
        pairs.sort(reverse=True)

        for _, tid, di in pairs:
            if tid in matched_tracks or di in matched_dets:
                continue
            self.tracks[tid]["bbox"] = det_boxes[di]
            self.tracks[tid]["age"] = 0
            self.tracks[tid]["hits"] += 1
            matched_tracks.add(tid)
            matched_dets.add(di)

        # Create new tracks for unmatched detections
        for di in range(len(det_boxes)):
            if di not in matched_dets:
                self.tracks[self.next_id] = {
                    "bbox": det_boxes[di],
                    "age": 0,
                    "hits": 1,
                }
                self.next_id += 1

        # Return confirmed tracks
        results = []
        for tid, t in self.tracks.items():
            if t["hits"] >= 2 and t["age"] == 0:
                b = t["bbox"]
                results.append((tid, int(b[0]), int(b[1]), int(b[2]), int(b[3])))
        return results


class PersonTracker:
    """Wrapper that tries DeepSORT first, falls back to IoU tracker."""

    def __init__(self):
        self.backend = None
        self._init_deepsort()

    def _init_deepsort(self):
        try:
            import torch
            has_gpu = torch.cuda.is_available()

            from deep_sort_realtime.deepsort_tracker import DeepSort
            self.tracker = DeepSort(
                max_age=C.TRACKER_MAX_AGE,
                n_init=C.TRACKER_N_INIT,
                max_iou_distance=C.TRACKER_MAX_IOU_DIST,
                max_cosine_distance=C.TRACKER_MAX_COSINE_DIST,
                nn_budget=C.TRACKER_NN_BUDGET,
                override_track_class=None,
                embedder="mobilenet",
                half=has_gpu,           # FP16 only works on GPU
                bgr=True,
                embedder_gpu=has_gpu,   # auto-detect GPU
            )
            self.backend = "deepsort"
            device_str = "GPU" if has_gpu else "CPU"
            print(f"[Tracker] Using DeepSORT with MobileNet embedder on {device_str}")
        except Exception as e:
            print(f"[Tracker] DeepSORT init failed ({e}), using IoU fallback")
            self.tracker = SimpleIoUTracker(max_age=C.TRACKER_MAX_AGE)
            self.backend = "iou"

    def update(self, detections: list[dict], frame: np.ndarray) -> list[dict]:
        """
        Update tracker with new detections.

        Parameters
        ----------
        detections : list of dict from PersonDetector.detect()
        frame      : BGR image (for DeepSORT appearance extraction)

        Returns
        -------
        tracked : list of dict with keys:
            - track_id       : int
            - bbox_xyxy      : (x1, y1, x2, y2)
            - bbox_xywh      : (x, y, w, h)
            - keypoints_xy   : ndarray (17, 2)
            - keypoints_conf : ndarray (17,)
            - det_conf       : float
        """
        if not detections:
            if self.backend == "deepsort":
                try:
                    self.tracker.update_tracks([], frame=frame)
                except Exception:
                    pass
            return []

        if self.backend == "deepsort":
            return self._update_deepsort(detections, frame)
        else:
            return self._update_iou(detections)

    def _update_deepsort(self, detections, frame):
        # DeepSORT expects [ ([left, top, w, h], conf, class), ... ]
        ds_dets = []
        for d in detections:
            x1, y1, x2, y2 = d["bbox_xyxy"]
            w = x2 - x1
            h = y2 - y1
            ds_dets.append(([int(x1), int(y1), int(w), int(h)],
                            float(d["confidence"]), "person"))

        try:
            tracks = self.tracker.update_tracks(ds_dets, frame=frame)
        except Exception as e:
            print(f"[Tracker] DeepSORT update failed: {e}, falling back to IoU")
            # Fall back to IoU for this frame
            self.tracker = SimpleIoUTracker(max_age=C.TRACKER_MAX_AGE)
            self.backend = "iou"
            return self._update_iou(detections)

        # Match tracks back to detections by IoU for keypoint association
        result = []
        for trk in tracks:
            if not trk.is_confirmed():
                continue
            tid = trk.track_id
            ltrb = trk.to_ltrb()
            x1, y1, x2, y2 = int(ltrb[0]), int(ltrb[1]), int(ltrb[2]), int(ltrb[3])
            w, h = x2 - x1, y2 - y1

            # Find closest detection (by IoU) to get keypoints
            best_iou = 0
            best_det = None
            for d in detections:
                iou = self._iou_calc((x1, y1, x2, y2), d["bbox_xyxy"])
                if iou > best_iou:
                    best_iou = iou
                    best_det = d

            if best_det is not None and best_iou > 0.3:
                kp_xy = best_det["keypoints_xy"]
                kp_conf = best_det["keypoints_conf"]
                det_conf = best_det["confidence"]
            else:
                kp_xy = np.zeros((17, 2), dtype=np.float32)
                kp_conf = np.zeros(17, dtype=np.float32)
                det_conf = 0.5

            result.append({
                "track_id":       tid,
                "bbox_xyxy":      (x1, y1, x2, y2),
                "bbox_xywh":      (float(x1), float(y1), float(w), float(h)),
                "keypoints_xy":   kp_xy,
                "keypoints_conf": kp_conf,
                "det_conf":       det_conf,
            })

        return result

    def _update_iou(self, detections):
        simple_dets = [(d["bbox_xyxy"][0], d["bbox_xyxy"][1],
                        d["bbox_xyxy"][2], d["bbox_xyxy"][3],
                        d["confidence"]) for d in detections]
        tracked = self.tracker.update(simple_dets)

        result = []
        for (tid, x1, y1, x2, y2) in tracked:
            w, h = x2 - x1, y2 - y1
            # Match to detection for keypoints
            best_iou = 0
            best_det = None
            for d in detections:
                iou = self._iou_calc((x1, y1, x2, y2), d["bbox_xyxy"])
                if iou > best_iou:
                    best_iou = iou
                    best_det = d

            if best_det is not None:
                kp_xy = best_det["keypoints_xy"]
                kp_conf = best_det["keypoints_conf"]
                det_conf = best_det["confidence"]
            else:
                kp_xy = np.zeros((17, 2), dtype=np.float32)
                kp_conf = np.zeros(17, dtype=np.float32)
                det_conf = 0.5

            result.append({
                "track_id":       tid,
                "bbox_xyxy":      (x1, y1, x2, y2),
                "bbox_xywh":      (float(x1), float(y1), float(w), float(h)),
                "keypoints_xy":   kp_xy,
                "keypoints_conf": kp_conf,
                "det_conf":       det_conf,
            })
        return result

    @staticmethod
    def _iou_calc(box1, box2):
        x1 = max(box1[0], box2[0])
        y1 = max(box1[1], box2[1])
        x2 = min(box1[2], box2[2])
        y2 = min(box1[3], box2[3])
        inter = max(0, x2 - x1) * max(0, y2 - y1)
        a1 = (box1[2] - box1[0]) * (box1[3] - box1[1])
        a2 = (box2[2] - box2[0]) * (box2[3] - box2[1])
        return inter / (a1 + a2 - inter + 1e-6)
