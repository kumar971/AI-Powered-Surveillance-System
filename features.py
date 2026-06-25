"""
features.py — Extract 67 engineered features from COCO-17 keypoints.
"""

import numpy as np
import config as C


def _angle_3pts(a, b, c):
    ba = a - b
    bc = c - b
    cos_val = np.dot(ba, bc) / (np.linalg.norm(ba) * np.linalg.norm(bc) + 1e-8)
    return np.degrees(np.arccos(np.clip(cos_val, -1.0, 1.0)))


def _mid(a, b):
    return (a + b) / 2.0


def _valid(kp, idx, conf):
    return conf[idx] > C.KP_CONF_THRESH


def extract_features(keypoints_xy, keypoints_conf, bbox_xywh):
    kp = keypoints_xy.copy().astype(np.float32)
    cf = keypoints_conf.copy().astype(np.float32)
    bx, by, bw, bh = bbox_xywh

    core_vis = sum(1 for i in [C.KP_LSHO, C.KP_RSHO, C.KP_LHIP, C.KP_RHIP]
                   if _valid(kp, i, cf))
    if core_vis < 3 or bh < 10:
        return np.zeros(C.NUM_RAW_FEATURES, dtype=np.float32), False

    # 1. Normalised keypoints (34)
    norm = kp.copy()
    norm[:, 0] = (norm[:, 0] - bx) / (bw + 1e-6)
    norm[:, 1] = (norm[:, 1] - by) / (bh + 1e-6)
    for i in range(17):
        if cf[i] < C.KP_CONF_THRESH:
            norm[i] = 0.0
    feats = list(norm.flatten())  # 34

    # 2. Joint angles (8)
    angle_defs = [
        (C.KP_LHIP, C.KP_LKNE, C.KP_LANK),
        (C.KP_RHIP, C.KP_RKNE, C.KP_RANK),
        (C.KP_LSHO, C.KP_LHIP, C.KP_LKNE),
        (C.KP_RSHO, C.KP_RHIP, C.KP_RKNE),
        (C.KP_LSHO, C.KP_LELB, C.KP_LWRI),
        (C.KP_RSHO, C.KP_RELB, C.KP_RWRI),
        (C.KP_LELB, C.KP_LSHO, C.KP_LHIP),
        (C.KP_RELB, C.KP_RSHO, C.KP_RHIP),
    ]
    for (a, b, c) in angle_defs:
        if all(_valid(kp, i, cf) for i in [a, b, c]):
            feats.append(_angle_3pts(kp[a], kp[b], kp[c]) / 180.0)
        else:
            feats.append(0.0)

    # 3. Body ratios (7)
    mid_sho = _mid(kp[C.KP_LSHO], kp[C.KP_RSHO])
    mid_hip = _mid(kp[C.KP_LHIP], kp[C.KP_RHIP])
    torso_len = np.linalg.norm(mid_sho - mid_hip)
    sho_w = np.linalg.norm(kp[C.KP_LSHO] - kp[C.KP_RSHO])
    hip_w = np.linalg.norm(kp[C.KP_LHIP] - kp[C.KP_RHIP])

    feats.append(bh / (bw + 1e-6))                        # [42] aspect ratio
    feats.append(torso_len / (bh + 1e-6))                 # [43] torso ratio
    feats.append(sho_w / (bw + 1e-6))                     # [44] shoulder width ratio
    feats.append(hip_w / (bw + 1e-6))                     # [45] hip width ratio

    visible = [kp[i] for i in range(17) if cf[i] > C.KP_CONF_THRESH]
    if visible:
        com_y = np.mean([p[1] for p in visible])
        feats.append((com_y - by) / (bh + 1e-6))          # [46] CoM Y
    else:
        feats.append(0.5)

    for hip_kp, knee_kp, ank_kp in [(C.KP_LHIP, C.KP_LKNE, C.KP_LANK),
                                     (C.KP_RHIP, C.KP_RKNE, C.KP_RANK)]:
        if all(_valid(kp, i, cf) for i in [hip_kp, knee_kp, ank_kp]):
            ll = np.linalg.norm(kp[hip_kp] - kp[knee_kp]) + \
                 np.linalg.norm(kp[knee_kp] - kp[ank_kp])
            feats.append(ll / (bh + 1e-6))                # [47,48] leg lengths
        else:
            feats.append(0.0)

    # 4. Boolean flags (8)
    lh_raised = 0.0
    if _valid(kp, C.KP_LWRI, cf) and _valid(kp, C.KP_LSHO, cf):
        if kp[C.KP_LWRI][1] < kp[C.KP_LSHO][1] - C.RAISE_HAND_MARGIN * bh:
            lh_raised = 1.0
    feats.append(lh_raised)                                 # [49]

    rh_raised = 0.0
    if _valid(kp, C.KP_RWRI, cf) and _valid(kp, C.KP_RSHO, cf):
        if kp[C.KP_RWRI][1] < kp[C.KP_RSHO][1] - C.RAISE_HAND_MARGIN * bh:
            rh_raised = 1.0
    feats.append(rh_raised)                                 # [50]
    feats.append(max(lh_raised, rh_raised))                 # [51]

    # Body tilt
    if all(_valid(kp, i, cf) for i in [C.KP_LSHO, C.KP_RSHO, C.KP_LHIP, C.KP_RHIP]):
        torso_vec = mid_sho - mid_hip
        vertical = np.array([0.0, -1.0])
        cos_tilt = np.dot(torso_vec, vertical) / (np.linalg.norm(torso_vec) + 1e-8)
        feats.append(np.degrees(np.arccos(np.clip(cos_tilt, -1, 1))) / 180.0)  # [52]
    else:
        feats.append(0.0)

    # Knee bent flag
    knee_angles = []
    for (a, b, c) in [(C.KP_LHIP, C.KP_LKNE, C.KP_LANK),
                       (C.KP_RHIP, C.KP_RKNE, C.KP_RANK)]:
        if all(_valid(kp, i, cf) for i in [a, b, c]):
            knee_angles.append(_angle_3pts(kp[a], kp[b], kp[c]))
    if knee_angles:
        feats.append(1.0 if np.mean(knee_angles) < 140 else 0.0)  # [53] loosened from 130
    else:
        feats.append(0.0)

    # Legs spread
    if _valid(kp, C.KP_LANK, cf) and _valid(kp, C.KP_RANK, cf):
        spread = abs(kp[C.KP_LANK][0] - kp[C.KP_RANK][0]) / (bw + 1e-6)
        feats.append(min(spread, 2.0) / 2.0)               # [54]
    else:
        feats.append(0.0)

    # Arms spread
    if _valid(kp, C.KP_LWRI, cf) and _valid(kp, C.KP_RWRI, cf):
        arm_spread = abs(kp[C.KP_LWRI][0] - kp[C.KP_RWRI][0]) / (bw + 1e-6)
        feats.append(min(arm_spread, 3.0) / 3.0)           # [55]
    else:
        feats.append(0.0)

    # Head below hips
    if _valid(kp, C.KP_NOSE, cf):
        feats.append(1.0 if kp[C.KP_NOSE][1] > mid_hip[1] else 0.0)  # [56]
    else:
        feats.append(0.0)

    # 5. Velocity placeholders (10) — filled by sequence_buffer
    feats.extend([0.0] * 10)  # [57:67]

    feat_arr = np.array(feats, dtype=np.float32)
    assert len(feat_arr) == C.NUM_RAW_FEATURES, \
        f"Feature size mismatch: {len(feat_arr)} vs {C.NUM_RAW_FEATURES}"
    return feat_arr, True


def compute_velocity_features(current_feats, prev_feats, fps=30.0):
    if prev_feats is None:
        return current_feats
    f = current_feats.copy()
    dt = 1.0 / max(fps, 1.0)
    vel_start = C.NUM_RAW_FEATURES - 10

    com_idx = 46
    f[vel_start + 0] = (current_feats[com_idx] - prev_feats[com_idx]) / dt
    lsho_x = C.KP_LSHO * 2
    rsho_x = C.KP_RSHO * 2
    curr_cx = (current_feats[lsho_x] + current_feats[rsho_x]) / 2
    prev_cx = (prev_feats[lsho_x] + prev_feats[rsho_x]) / 2
    f[vel_start + 1] = (curr_cx - prev_cx) / dt

    for vi, idx in enumerate([C.KP_LWRI*2+1, C.KP_RWRI*2+1,
                               C.KP_LANK*2+1, C.KP_RANK*2+1]):
        f[vel_start + 2 + vi] = (current_feats[idx] - prev_feats[idx]) / dt

    f[vel_start + 6] = current_feats[42] - prev_feats[42]
    f[vel_start + 7] = current_feats[52] - prev_feats[52]

    kp_diffs = []
    for i in range(17):
        cx, cy = current_feats[i*2], current_feats[i*2+1]
        px, py = prev_feats[i*2], prev_feats[i*2+1]
        if cx != 0 and cy != 0 and px != 0 and py != 0:
            kp_diffs.append(np.sqrt((cx-px)**2 + (cy-py)**2))
    movement = np.mean(kp_diffs) if kp_diffs else 0.0
    f[vel_start + 8] = movement / dt

    if movement < 0.012:
        f[vel_start + 9] = 0.0      # still (noise floor raised)
    elif movement < 0.03:
        f[vel_start + 9] = 0.33     # slow walk
    elif movement < 0.06:
        f[vel_start + 9] = 0.66     # brisk walk
    else:
        f[vel_start + 9] = 1.0      # running

    return f
