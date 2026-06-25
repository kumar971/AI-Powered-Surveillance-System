"""
detection.py — YOLOv8 person detection + pose estimation.

Uses two models:
  1. YOLOv8n     → fast person bounding boxes
  2. YOLOv8n-pose → 17-keypoint pose for detected persons

Optimization: pose model runs on cropped person regions, not full frame.
"""

import numpy as np
from ultralytics import YOLO
import config as C


class PersonDetector:
    """Detects persons and extracts pose keypoints."""

    def __init__(self, device: str = None):
        if device is None:
            import torch
            device = "cuda" if torch.cuda.is_available() else "cpu"

        self.device = device
        print(f"[Detection] Loading models on {device}...")

        # Use pose model for both detection AND keypoints (single model, faster)
        self.pose_model = YOLO(C.YOLO_POSE_MODEL)
        print("[Detection] Pose model loaded.")

    def detect(self, frame: np.ndarray) -> list[dict]:
        """
        Detect persons and extract keypoints in one pass.

        Parameters
        ----------
        frame : BGR image (H, W, 3)

        Returns
        -------
        detections : list of dict with keys:
            - bbox_xyxy  : (x1, y1, x2, y2) int
            - bbox_xywh  : (x, y, w, h) float — for feature extraction
            - confidence : float
            - keypoints_xy   : ndarray (17, 2)
            - keypoints_conf : ndarray (17,)
        """
        try:
            results = self.pose_model(
                frame,
                conf=C.DETECT_CONF,
                iou=C.DETECT_IOU,
                device=self.device,
                verbose=False,
                imgsz=C.INPUT_SIZE,
            )
        except Exception as e:
            print(f"[Detection] Error: {e}")
            return []

        detections = []
        for r in results:
            if r.boxes is None or len(r.boxes) == 0:
                continue

            boxes  = r.boxes.xyxy.cpu().numpy()       # (N, 4)
            confs  = r.boxes.conf.cpu().numpy()        # (N,)
            kps    = r.keypoints                        # Keypoints object

            for i in range(len(boxes)):
                x1, y1, x2, y2 = boxes[i].astype(int)
                w = x2 - x1
                h = y2 - y1

                # Skip tiny detections
                if w < 20 or h < 30:
                    continue

                # Extract keypoints
                if kps is not None and i < len(kps.xy):
                    kp_xy   = kps.xy[i].cpu().numpy()        # (17, 2)
                    kp_conf = kps.conf[i].cpu().numpy()       # (17,)
                else:
                    kp_xy   = np.zeros((17, 2), dtype=np.float32)
                    kp_conf = np.zeros(17, dtype=np.float32)

                detections.append({
                    "bbox_xyxy":      (int(x1), int(y1), int(x2), int(y2)),
                    "bbox_xywh":      (float(x1), float(y1), float(w), float(h)),
                    "confidence":     float(confs[i]),
                    "keypoints_xy":   kp_xy,
                    "keypoints_conf": kp_conf,
                })

        return detections

    def detect_simple(self, frame: np.ndarray) -> list[tuple]:
        """
        Return just bounding boxes for DeepSORT format.
        Returns list of (x1, y1, x2, y2, confidence)
        """
        dets = self.detect(frame)
        return [(d["bbox_xyxy"][0], d["bbox_xyxy"][1],
                 d["bbox_xyxy"][2], d["bbox_xyxy"][3],
                 d["confidence"]) for d in dets]
