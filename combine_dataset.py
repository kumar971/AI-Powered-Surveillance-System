"""
combine_dataset.py — Build training dataset from video folders.

Supports:
  data/behaviour/Walking/  (30 videos)
  data/behaviour/Standing/ (30 videos)
  ...etc

Usage:
  python combine_dataset.py --data-dir data/behaviour --synthetic --train
"""

import os, sys, argparse
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config as C

NAME_MAP = {
    "walking":"Walking", "standing":"Standing", "sitting":"Sitting",
    "running":"Running", "fighting":"Fighting",
}
VIDEO_EXTS = ('.mp4','.avi','.mov','.mkv','.webm')

def _clean(name):
    name = name.lower().strip()
    while name and (name[-1].isdigit() or name[-1] in '_- .'):
        name = name[:-1]
    return name.strip()

def find_videos(data_dir):
    label_videos = {l: [] for l in C.BEHAVIOURS}
    for entry in sorted(os.listdir(data_dir)):
        full = os.path.join(data_dir, entry)
        if os.path.isdir(full):
            clean = _clean(entry)
            if clean not in NAME_MAP:
                continue
            label = NAME_MAP[clean]
            for f in sorted(os.listdir(full)):
                if any(f.lower().endswith(e) for e in VIDEO_EXTS):
                    label_videos[label].append(os.path.join(full, f))
            if label_videos[label]:
                print(f"  📂 {entry}/ → {label}: {len(label_videos[label])} videos")
        elif any(entry.lower().endswith(e) for e in VIDEO_EXTS):
            clean = _clean(os.path.splitext(entry)[0])
            if clean in NAME_MAP:
                label = NAME_MAP[clean]
                label_videos[label].append(os.path.join(data_dir, entry))
                print(f"  📄 {entry} → {label}")
    return label_videos

def extract_all(data_dir, output_dir):
    from detection import PersonDetector
    from dataset_generator import extract_sequences_from_video
    print("\n" + "="*60 + "\nSTEP 1: Scanning videos\n" + "="*60)
    vids = find_videos(data_dir)
    total = sum(len(v) for v in vids.values())
    if total == 0:
        print("❌ No videos found!"); return False
    print(f"\n  Total: {total} videos")
    print("\n" + "="*60 + "\nSTEP 2: Loading pose model\n" + "="*60)
    det = PersonDetector()
    print("\n" + "="*60 + "\nSTEP 3: Extracting features\n" + "="*60)
    os.makedirs(output_dir, exist_ok=True)
    for label in C.BEHAVIOURS:
        videos = vids[label]
        if not videos: print(f"  ⚠ {label}: no videos"); continue
        print(f"\n  {label} ({len(videos)} videos)...")
        all_seq = []
        for i, vp in enumerate(videos):
            print(f"    [{i+1}/{len(videos)}] {os.path.basename(vp)}", end=" ")
            s = extract_sequences_from_video(vp, label, det, seq_len=C.SEQ_LEN, stride=3)
            all_seq.extend(s); print(f"→ {len(s)} seqs")
        if all_seq:
            np.savez(os.path.join(output_dir, f"{label}_sequences.npz"),
                     sequences=np.array(all_seq, dtype=np.float32))
            print(f"  ✅ {label}: {len(all_seq)} sequences")
    return True

def fill_synthetic(output_dir, min_samples=150):
    from dataset_generator import (_generate_base_pose, _generate_angles,
        _generate_ratios, _generate_flags, _generate_velocities)
    for label in C.BEHAVIOURS:
        fp = os.path.join(output_dir, f"{label}_sequences.npz")
        count = len(np.load(fp)["sequences"]) if os.path.exists(fp) else 0
        if count >= min_samples: print(f"  {label}: {count} (ok)"); continue
        deficit = min_samples - count
        print(f"  {label}: {count} → generating {deficit} synthetic")
        seqs = []
        for _ in range(deficit):
            seq = np.zeros((C.SEQ_LEN, C.NUM_RAW_FEATURES), dtype=np.float32)
            for t in range(C.SEQ_LEN):
                seq[t,:34] = _generate_base_pose(label, t, C.SEQ_LEN)
                seq[t,34:42] = _generate_angles(label, t)
                seq[t,42:49] = _generate_ratios(label)
                seq[t,49:57] = _generate_flags(label, t)
                seq[t,57:67] = _generate_velocities(label, t, C.SEQ_LEN)
            seqs.append(seq)
        if os.path.exists(fp):
            existing = np.load(fp)["sequences"]
            all_s = np.concatenate([existing, np.array(seqs, dtype=np.float32)])
        else:
            all_s = np.array(seqs, dtype=np.float32)
        np.savez(fp, sequences=all_s)
        print(f"  ✅ {label}: {len(all_s)} total")

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", default=os.path.join(C.BASE_DIR,"data"))
    p.add_argument("--output-dir", default=C.DATASET_DIR)
    p.add_argument("--synthetic", action="store_true")
    p.add_argument("--train", action="store_true")
    p.add_argument("--min-samples", type=int, default=150)
    a = p.parse_args()

    ok = extract_all(a.data_dir, a.output_dir)
    if not ok and not a.synthetic:
        print("💡 Use --synthetic"); return
    if a.synthetic or not ok:
        print("\n" + "="*60 + "\nSTEP 4: Synthetic fill\n" + "="*60)
        fill_synthetic(a.output_dir, a.min_samples)
    print("\n" + "="*60 + "\nSTEP 5: Balance dataset\n" + "="*60)
    from dataset_generator import build_balanced_dataset
    dp = os.path.join(a.output_dir, "balanced_dataset.npz")
    build_balanced_dataset(a.output_dir, dp)
    if a.train:
        print("\n" + "="*60 + "\nSTEP 6: Training\n" + "="*60)
        from train import train
        train(dp)
    print("\n✅ DONE! Run: streamlit run app.py")

if __name__ == "__main__":
    main()
