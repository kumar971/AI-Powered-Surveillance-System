"""
skeleton.py — Full-body skeleton drawing with coloured limbs.

Draws all 17 COCO keypoints and skeleton connections on each person,
matching the expected output style from the reference image.
"""

import cv2
import numpy as np
import config as C

# Limb colour groups (BGR)
_HEAD_COLOUR  = (0, 255, 255)   # yellow
_TORSO_COLOUR = (0, 255, 0)     # green
_LARM_COLOUR  = (255, 128, 0)   # orange
_RARM_COLOUR  = (0, 128, 255)   # sky blue
_LLEG_COLOUR  = (255, 0, 255)   # magenta
_RLEG_COLOUR  = (255, 255, 0)   # cyan

# Map each connection to a colour
CONNECTION_COLOURS = {
    (C.KP_NOSE, C.KP_LEYE): _HEAD_COLOUR,
    (C.KP_NOSE, C.KP_REYE): _HEAD_COLOUR,
    (C.KP_LEYE, C.KP_LEAR): _HEAD_COLOUR,
    (C.KP_REYE, C.KP_REAR): _HEAD_COLOUR,
    (C.KP_LSHO, C.KP_RSHO): _TORSO_COLOUR,
    (C.KP_LSHO, C.KP_LHIP): _TORSO_COLOUR,
    (C.KP_RSHO, C.KP_RHIP): _TORSO_COLOUR,
    (C.KP_LHIP, C.KP_RHIP): _TORSO_COLOUR,
    (C.KP_LSHO, C.KP_LELB): _LARM_COLOUR,
    (C.KP_LELB, C.KP_LWRI): _LARM_COLOUR,
    (C.KP_RSHO, C.KP_RELB): _RARM_COLOUR,
    (C.KP_RELB, C.KP_RWRI): _RARM_COLOUR,
    (C.KP_LHIP, C.KP_LKNE): _LLEG_COLOUR,
    (C.KP_LKNE, C.KP_LANK): _LLEG_COLOUR,
    (C.KP_RHIP, C.KP_RKNE): _RLEG_COLOUR,
    (C.KP_RKNE, C.KP_RANK): _RLEG_COLOUR,
}


def draw_skeleton(
    frame: np.ndarray,
    keypoints_xy: np.ndarray,
    keypoints_conf: np.ndarray,
    track_colour: tuple[int, int, int] = (0, 255, 0),
    line_thickness: int = 2,
    point_radius: int = 4,
    conf_thresh: float = None,
):
    """
    Draw full-body skeleton on frame.

    Parameters
    ----------
    frame          : BGR image (H, W, 3) — modified in-place
    keypoints_xy   : ndarray (17, 2)
    keypoints_conf : ndarray (17,)
    track_colour   : fallback colour if no limb-specific colour
    line_thickness : skeleton line width
    point_radius   : keypoint circle radius
    conf_thresh    : minimum confidence to draw (defaults to config)
    """
    if conf_thresh is None:
        conf_thresh = C.KP_CONF_THRESH

    kp = keypoints_xy.astype(int)
    cf = keypoints_conf

    # Draw connections first (behind dots)
    for (i, j) in C.SKELETON_CONNECTIONS:
        if cf[i] > conf_thresh and cf[j] > conf_thresh:
            colour = CONNECTION_COLOURS.get((i, j), track_colour)
            pt1 = tuple(kp[i])
            pt2 = tuple(kp[j])
            cv2.line(frame, pt1, pt2, colour, line_thickness, cv2.LINE_AA)

    # Draw keypoints on top
    for i in range(17):
        if cf[i] > conf_thresh:
            # Colour based on body part
            if i <= 4:
                dot_colour = _HEAD_COLOUR
            elif i in (5, 6, 11, 12):
                dot_colour = _TORSO_COLOUR
            elif i in (7, 9):
                dot_colour = _LARM_COLOUR
            elif i in (8, 10):
                dot_colour = _RARM_COLOUR
            elif i in (13, 15):
                dot_colour = _LLEG_COLOUR
            else:
                dot_colour = _RLEG_COLOUR

            cv2.circle(frame, tuple(kp[i]), point_radius, dot_colour, -1, cv2.LINE_AA)
            cv2.circle(frame, tuple(kp[i]), point_radius, (0, 0, 0), 1, cv2.LINE_AA)


def draw_bbox_label(
    frame: np.ndarray,
    bbox: tuple[int, int, int, int],  # x1, y1, x2, y2
    track_id: int,
    label: str,
    confidence: float,
    colour: tuple[int, int, int],
    thickness: int = 2,
):
    """Draw bounding box with ID and behaviour label."""
    x1, y1, x2, y2 = bbox
    cv2.rectangle(frame, (x1, y1), (x2, y2), colour, thickness)

    # Label background
    text = f"ID {track_id} {label} ({confidence:.2f})"
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.6
    font_thick = 2
    (tw, th), baseline = cv2.getTextSize(text, font, font_scale, font_thick)

    # Position above bbox
    label_y = max(y1 - 8, th + 4)
    label_x = x1

    # Background rectangle
    cv2.rectangle(
        frame,
        (label_x, label_y - th - 4),
        (label_x + tw + 4, label_y + baseline),
        colour,
        -1,
    )

    # Text
    cv2.putText(
        frame, text,
        (label_x + 2, label_y - 2),
        font, font_scale, (0, 0, 0), font_thick, cv2.LINE_AA,
    )


def draw_fps_info(
    frame: np.ndarray,
    fps: float,
    num_detections: int,
):
    """Draw FPS and detection count overlay."""
    font = cv2.FONT_HERSHEY_SIMPLEX

    # Semi-transparent background
    overlay = frame.copy()
    cv2.rectangle(overlay, (10, 10), (280, 80), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.6, frame, 0.4, 0, frame)

    cv2.putText(frame, f"FPS: {fps:.1f}", (20, 38),
                font, 0.8, (0, 255, 0), 2, cv2.LINE_AA)
    cv2.putText(frame, f"Detections: {num_detections}", (20, 68),
                font, 0.8, (0, 255, 0), 2, cv2.LINE_AA)


def draw_timestamp(frame: np.ndarray, text: str):
    """Draw LIVE timestamp at top-left."""
    h, w = frame.shape[:2]
    font = cv2.FONT_HERSHEY_SIMPLEX

    # Background
    overlay = frame.copy()
    cv2.rectangle(overlay, (10, h - 40), (350, h - 5), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.6, frame, 0.4, 0, frame)

    cv2.putText(frame, text, (15, h - 15),
                font, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
