"""
dataset_generator.py — Extract + augment training data. 6 behaviours only.
"""

import os, sys, argparse
import numpy as np
import cv2
from collections import Counter

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config as C
from features import extract_features, compute_velocity_features


def extract_sequences_from_video(video_path, label, detector, seq_len=C.SEQ_LEN, stride=5):
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return []
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    all_feats = []
    prev = None
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        dets = detector.detect(frame)
        if not dets:
            all_feats.append(np.zeros(C.NUM_RAW_FEATURES, dtype=np.float32))
            prev = None
            continue
        det = max(dets, key=lambda d: d["bbox_xywh"][2] * d["bbox_xywh"][3])
        feat, valid = extract_features(det["keypoints_xy"], det["keypoints_conf"], det["bbox_xywh"])
        if valid and prev is not None:
            feat = compute_velocity_features(feat, prev, fps)
        all_feats.append(feat)
        if valid:
            prev = feat.copy()
    cap.release()

    seqs = []
    for start in range(0, len(all_feats) - seq_len + 1, stride):
        seq = np.stack(all_feats[start:start+seq_len])
        if np.sum(np.abs(seq).sum(axis=1) > 0) >= seq_len * 0.6:
            seqs.append(seq)
    return seqs


def augment_sequence(seq, n=3):
    augmented = []
    for _ in range(n):
        aug = seq.copy()
        r = np.random.random()
        if r < 0.25:
            aug += np.random.normal(0, C.AUGMENT_NOISE_STD, aug.shape).astype(np.float32)
        elif r < 0.5:
            aug[:,:34] *= np.random.uniform(*C.AUGMENT_SCALE_RANGE)
        elif r < 0.75:
            T = len(aug)
            speed = np.random.uniform(0.8, 1.2)
            idx = np.clip(np.linspace(0, T-1, int(T*speed)), 0, T-1)
            warped = np.zeros_like(aug)
            for fi in range(aug.shape[1]):
                warped[:,fi] = np.interp(np.arange(T), np.linspace(0,T-1,len(idx)),
                                         aug[np.round(idx).astype(int), fi])
            aug = warped
        else:
            T = len(aug)
            n_drop = max(1, int(T * np.random.uniform(0.1,0.2)))
            for di in np.random.choice(range(1,T-1), n_drop, replace=False):
                aug[di] = (aug[di-1] + aug[min(di+1,T-1)]) / 2
        augmented.append(aug.astype(np.float32))
    return augmented


def build_balanced_dataset(raw_dir, output_path):
    all_seqs, all_labels = [], []
    for li, label in enumerate(C.BEHAVIOURS):
        fp = os.path.join(raw_dir, f"{label}_sequences.npz")
        if not os.path.exists(fp):
            continue
        seqs = np.load(fp)["sequences"]
        print(f"  {label}: {len(seqs)} raw")
        all_seqs.extend(seqs)
        all_labels.extend([li]*len(seqs))

    if not all_seqs:
        print("No data!"); return

    counts = Counter(all_labels)
    mx = max(counts.values())
    bal_s, bal_l = [], []
    for li, label in enumerate(C.BEHAVIOURS):
        idx = [i for i,l in enumerate(all_labels) if l==li]
        if not idx: continue
        cs = [all_seqs[i] for i in idx]
        bal_s.extend(cs); bal_l.extend([li]*len(cs))
        deficit = mx - len(cs)
        if deficit > 0:
            augs = []
            for s in cs:
                augs.extend(augment_sequence(s, max(1, deficit//len(cs)+1)))
                if len(augs) >= deficit: break
            augs = augs[:deficit]
            bal_s.extend(augs); bal_l.extend([li]*len(augs))

    perm = np.random.permutation(len(bal_s))
    X = np.array(bal_s, dtype=np.float32)[perm]
    y = np.array(bal_l, dtype=np.int64)[perm]
    sp = int(0.85 * len(X))
    np.savez(output_path, X_train=X[:sp], y_train=y[:sp], X_val=X[sp:], y_val=y[sp:])
    print(f"\n  Saved: train={sp}, val={len(X)-sp}")
    for i,l in enumerate(C.BEHAVIOURS):
        print(f"    {l}: {Counter(y[:sp].tolist()).get(i,0)}")


# ─── Synthetic data generators ────────────────────────────────────────

def _generate_base_pose(label, t, T):
    kp = np.zeros(34, dtype=np.float32)
    phase = t / max(T-1, 1)
    if label == "Standing":
        kp[0],kp[1] = 0.50,0.05
        kp[10],kp[11] = 0.40,0.25; kp[12],kp[13] = 0.60,0.25
        kp[14],kp[15] = 0.38,0.40; kp[16],kp[17] = 0.62,0.40
        kp[18],kp[19] = 0.36,0.50; kp[20],kp[21] = 0.64,0.50
        kp[22],kp[23] = 0.45,0.55; kp[24],kp[25] = 0.55,0.55
        kp[26],kp[27] = 0.44,0.75; kp[28],kp[29] = 0.56,0.75
        kp[30],kp[31] = 0.43,0.95; kp[32],kp[33] = 0.57,0.95
        kp += np.random.normal(0,0.01,34).astype(np.float32)
    elif label == "Walking":
        s = 0.04*np.sin(2*np.pi*phase*2)
        kp[0],kp[1] = 0.50+s*0.5,0.05
        kp[10],kp[11] = 0.40,0.25; kp[12],kp[13] = 0.60,0.25
        kp[22],kp[23] = 0.45,0.55; kp[24],kp[25] = 0.55,0.55
        kp[26],kp[27] = 0.44+s*2,0.75; kp[28],kp[29] = 0.56-s*2,0.75
        kp[30],kp[31] = 0.43+s*3,0.95; kp[32],kp[33] = 0.57-s*3,0.95
        kp += np.random.normal(0,0.015,34).astype(np.float32)
    elif label == "Running":
        s = 0.08*np.sin(2*np.pi*phase*3)
        kp[0],kp[1] = 0.50+s,0.08
        kp[10],kp[11] = 0.40,0.28; kp[12],kp[13] = 0.60,0.28
        kp[22],kp[23] = 0.45,0.55; kp[24],kp[25] = 0.55,0.55
        kp[26],kp[27] = 0.42+s*3,0.72; kp[28],kp[29] = 0.58-s*3,0.72
        kp[30],kp[31] = 0.40+s*4,0.90; kp[32],kp[33] = 0.60-s*4,0.90
        kp += np.random.normal(0,0.02,34).astype(np.float32)
    elif label == "Sitting":
        kp[0],kp[1] = 0.50,0.10
        kp[10],kp[11] = 0.40,0.30; kp[12],kp[13] = 0.60,0.30
        kp[14],kp[15] = 0.38,0.45; kp[16],kp[17] = 0.62,0.45
        kp[18],kp[19] = 0.40,0.55; kp[20],kp[21] = 0.60,0.55
        kp[22],kp[23] = 0.42,0.58; kp[24],kp[25] = 0.58,0.58
        kp[26],kp[27] = 0.38,0.75; kp[28],kp[29] = 0.62,0.75
        kp[30],kp[31] = 0.38,0.90; kp[32],kp[33] = 0.62,0.90
        kp += np.random.normal(0,0.01,34).astype(np.float32)
    elif label == "Falling":
        tilt = phase*0.8
        kp[0],kp[1] = 0.50+tilt*0.3,0.05+tilt*0.5
        kp[10],kp[11] = 0.40+tilt*0.2,0.25+tilt*0.3
        kp[12],kp[13] = 0.60+tilt*0.2,0.25+tilt*0.3
        kp[22],kp[23] = 0.45,0.55+tilt*0.2; kp[24],kp[25] = 0.55,0.55+tilt*0.2
        kp[30],kp[31] = 0.43-tilt*0.2,0.95; kp[32],kp[33] = 0.57+tilt*0.2,0.95
        kp += np.random.normal(0,0.02,34).astype(np.float32)
    elif label == "Fighting":
        s = 0.06*np.sin(2*np.pi*phase*4)
        kp[0],kp[1] = 0.50,0.08
        kp[10],kp[11] = 0.35,0.25; kp[12],kp[13] = 0.65,0.25
        kp[14],kp[15] = 0.25+s,0.30; kp[16],kp[17] = 0.75-s,0.30
        kp[18],kp[19] = 0.15+s*2,0.25; kp[20],kp[21] = 0.85-s*2,0.25
        kp[22],kp[23] = 0.45,0.55; kp[24],kp[25] = 0.55,0.55
        kp[30],kp[31] = 0.43,0.95; kp[32],kp[33] = 0.57,0.95
        kp += np.random.normal(0,0.025,34).astype(np.float32)
    return kp

def _generate_angles(label, t):
    a = np.zeros(8, dtype=np.float32)
    if label == "Standing":     a[:] = [0.95,0.95,0.95,0.95,0.85,0.85,0.80,0.80]
    elif label == "Walking":
        p = np.sin(2*np.pi*t/20*2)
        a[:] = [0.85+p*0.05,0.85-p*0.05,0.90,0.90,0.85,0.85,0.80,0.80]
    elif label == "Running":
        p = np.sin(2*np.pi*t/20*3)
        a[:] = [0.70+p*0.1,0.70-p*0.1,0.80,0.80,0.60,0.60,0.70,0.70]
    elif label == "Sitting":    a[:] = [0.50,0.50,0.50,0.50,0.85,0.85,0.75,0.75]
    elif label == "Falling":
        r = t/max(C.SEQ_LEN-1,1)
        a[:] = [0.90-r*0.3]*4 + [0.80-r*0.2]*4
    elif label == "Fighting":   a[:] = [0.85,0.85,0.80,0.80,0.55,0.55,0.60,0.60]
    return a + np.random.normal(0,0.03,8).astype(np.float32)

def _generate_ratios(label):
    r = np.zeros(7, dtype=np.float32)
    if label == "Standing":   r[:] = [2.5,0.35,0.40,0.30,0.50,0.45,0.45]
    elif label == "Walking":  r[:] = [2.3,0.34,0.40,0.30,0.48,0.44,0.44]
    elif label == "Running":  r[:] = [2.0,0.32,0.42,0.30,0.45,0.43,0.43]
    elif label == "Sitting":  r[:] = [1.3,0.42,0.45,0.35,0.55,0.30,0.30]
    elif label == "Falling":  r[:] = [0.8,0.30,0.38,0.28,0.60,0.40,0.40]
    elif label == "Fighting": r[:] = [2.2,0.33,0.45,0.30,0.48,0.44,0.44]
    return r + np.random.normal(0,0.05,7).astype(np.float32)

def _generate_flags(label, t):
    f = np.zeros(8, dtype=np.float32)
    if label == "Sitting":
        f[4] = 1.0  # knees bent
    elif label == "Falling":
        r = t/max(C.SEQ_LEN-1,1)
        f[3] = min(r*0.8,0.7)
        f[7] = 1.0 if r > 0.6 else 0.0
    return f + np.random.normal(0,0.02,8).astype(np.float32).clip(0,1)

def _generate_velocities(label, t, T):
    v = np.zeros(10, dtype=np.float32)
    if label == "Standing":  v[9] = 0.0
    elif label == "Walking": v[1]=np.random.uniform(0.3,0.8); v[8]=np.random.uniform(0.02,0.05); v[9]=0.33
    elif label == "Running": v[1]=np.random.uniform(0.8,1.5); v[8]=np.random.uniform(0.08,0.15); v[9]=1.0
    elif label == "Sitting": v[9] = 0.0
    elif label == "Falling":
        r = t/max(T-1,1); v[0]=r*0.3; v[6]=-r*0.4; v[8]=r*0.1; v[9]=0.66
    elif label == "Fighting":
        v[8]=np.random.uniform(0.05,0.12); v[9]=0.66
    return v + np.random.normal(0,0.02,10).astype(np.float32)

def generate_synthetic_data(output_dir, samples=200):
    os.makedirs(output_dir, exist_ok=True)
    for li, label in enumerate(C.BEHAVIOURS):
        seqs = []
        for _ in range(samples):
            seq = np.zeros((C.SEQ_LEN, C.NUM_RAW_FEATURES), dtype=np.float32)
            for t in range(C.SEQ_LEN):
                seq[t,:34] = _generate_base_pose(label, t, C.SEQ_LEN)
                seq[t,34:42] = _generate_angles(label, t)
                seq[t,42:49] = _generate_ratios(label)
                seq[t,49:57] = _generate_flags(label, t)
                seq[t,57:67] = _generate_velocities(label, t, C.SEQ_LEN)
            seqs.append(seq)
        for s in seqs[:samples//2]:
            seqs.extend(augment_sequence(s, 2))
        arr = np.array(seqs, dtype=np.float32)
        np.savez(os.path.join(output_dir, f"{label}_sequences.npz"), sequences=arr)
        print(f"  {label}: {len(arr)} synthetic sequences")

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--video"); p.add_argument("--label")
    p.add_argument("--output-dir", default=C.DATASET_DIR)
    p.add_argument("--build", action="store_true")
    p.add_argument("--synthetic", action="store_true")
    p.add_argument("--samples", type=int, default=300)
    a = p.parse_args()
    os.makedirs(a.output_dir, exist_ok=True)
    if a.synthetic:
        generate_synthetic_data(a.output_dir, a.samples)
        build_balanced_dataset(a.output_dir, os.path.join(a.output_dir,"balanced_dataset.npz"))
    elif a.build:
        build_balanced_dataset(a.output_dir, os.path.join(a.output_dir,"balanced_dataset.npz"))
    elif a.video and a.label:
        from detection import PersonDetector
        det = PersonDetector()
        seqs = extract_sequences_from_video(a.video, a.label, det)
        if seqs:
            out = os.path.join(a.output_dir, f"{a.label}_sequences.npz")
            if os.path.exists(out):
                existing = np.load(out)["sequences"]
                seqs = np.concatenate([existing, np.array(seqs)])
            else:
                seqs = np.array(seqs)
            np.savez(out, sequences=seqs)
