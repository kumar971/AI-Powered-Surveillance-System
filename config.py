"""
AI-Powered Security & Surveillance System — Central Configuration
"""

import os

# ─── Paths ────────────────────────────────────────────────────────────
BASE_DIR        = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR       = os.path.join(BASE_DIR, "models")
DATA_DIR        = os.path.join(BASE_DIR, "data")
DATASET_DIR     = os.path.join(DATA_DIR, "dataset")
TRAINED_MODEL   = os.path.join(MODEL_DIR, "behavior_lstm.pth")

# ─── YOLOv8 Detection ────────────────────────────────────────────────
YOLO_POSE_MODEL     = "yolov8n-pose.pt"
DETECT_CONF         = 0.45
DETECT_IOU          = 0.45
PERSON_CLASS_ID     = 0
INPUT_SIZE          = 640        # must be 640 for reliable detection

# ─── DeepSORT Tracking ────────────────────────────────────────────────
TRACKER_MAX_AGE         = 90      # keep lost tracks 3 seconds (at 30fps)
TRACKER_N_INIT          = 3       # need 3 hits to confirm (kills ghosts)
TRACKER_MAX_IOU_DIST    = 0.8     # lenient position matching
TRACKER_MAX_COSINE_DIST = 0.4     # lenient appearance matching
TRACKER_NN_BUDGET       = 100

# ─── Pose / Skeleton ─────────────────────────────────────────────────
KP_NOSE, KP_LEYE, KP_REYE     = 0, 1, 2
KP_LEAR, KP_REAR               = 3, 4
KP_LSHO, KP_RSHO               = 5, 6
KP_LELB, KP_RELB               = 7, 8
KP_LWRI, KP_RWRI               = 9, 10
KP_LHIP, KP_RHIP               = 11, 12
KP_LKNE, KP_RKNE               = 13, 14
KP_LANK, KP_RANK               = 15, 16

SKELETON_CONNECTIONS = [
    (KP_NOSE, KP_LEYE), (KP_NOSE, KP_REYE),
    (KP_LEYE, KP_LEAR), (KP_REYE, KP_REAR),
    (KP_LSHO, KP_RSHO),
    (KP_LSHO, KP_LHIP), (KP_RSHO, KP_RHIP),
    (KP_LHIP, KP_RHIP),
    (KP_LSHO, KP_LELB), (KP_LELB, KP_LWRI),
    (KP_RSHO, KP_RELB), (KP_RELB, KP_RWRI),
    (KP_LHIP, KP_LKNE), (KP_LKNE, KP_LANK),
    (KP_RHIP, KP_RKNE), (KP_RKNE, KP_RANK),
]

KP_CONF_THRESH = 0.3

# ─── Feature Engineering ─────────────────────────────────────────────
NUM_RAW_FEATURES = 67

# ─── Behaviour Recognition (Raise Hand REMOVED) ──────────────────────
BEHAVIOURS = [
    "Walking",
    "Standing",
    "Sitting",
    "Running",
    "Falling",
    "Fighting",
]
NUM_CLASSES     = len(BEHAVIOURS)
SEQ_LEN         = 20
LSTM_HIDDEN     = 128
LSTM_LAYERS     = 2
LSTM_DROPOUT    = 0.3
LSTM_BIDIRECT   = True

# ─── Rule thresholds ─────────────────────────────────────────────────
FALL_ASPECT_THRESH   = 0.5
FALL_VELOCITY_THRESH = 0.20
RAISE_HAND_MARGIN    = 0.10    # kept for feature extraction even though label removed

# ─── Sequence Buffer ─────────────────────────────────────────────────
MAX_PERSONS         = 50
SMOOTHING_WINDOW    = 7       # majority vote window (higher = more stable labels)

# ─── Training ─────────────────────────────────────────────────────────
TRAIN_EPOCHS        = 80
TRAIN_BATCH         = 64
TRAIN_LR            = 1e-3
TRAIN_WEIGHT_DECAY  = 1e-4
TRAIN_PATIENCE      = 15
AUGMENT_NOISE_STD   = 0.02
AUGMENT_SCALE_RANGE = (0.9, 1.1)
AUGMENT_TIME_WARP   = True

# ─── Inference / Performance ──────────────────────────────────────────
PROCESS_EVERY_N     = 1       # must be 1 (frame skip breaks DeepSORT tracking)
POSE_EVERY_N        = 1
TARGET_FPS          = 30
DISPLAY_WIDTH       = 480       # smaller = much faster on CPU
DISPLAY_HEIGHT      = 540

# ─── Streamlit UI ─────────────────────────────────────────────────────
PAGE_TITLE      = "AI Security & Surveillance System"
PAGE_ICON       = "🛡️"
SIDEBAR_WIDTH   = 320

# ─── Colour palette for tracked persons ───────────────────────────────
TRACK_COLOURS = [
    (0, 0, 255),     # red
    (0, 255, 0),     # green
    (255, 0, 0),     # blue
    (0, 255, 255),   # yellow
    (255, 0, 255),   # magenta
    (255, 165, 0),   # orange
    (128, 0, 128),   # purple
    (0, 128, 128),   # teal
    (255, 192, 203), # pink
    (0, 128, 0),     # dark green
]

def colour_for_id(track_id: int):
    return TRACK_COLOURS[track_id % len(TRACK_COLOURS)]
