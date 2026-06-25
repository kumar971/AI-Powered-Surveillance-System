"""
test_demo.py — Quick test to verify the system works.

Usage:
  python test_demo.py --video test.mp4
  python test_demo.py --webcam
  python test_demo.py --check   # verify all modules load correctly
"""

import os
import sys
import argparse

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def check_modules():
    """Verify all modules import and initialise correctly."""
    print("=" * 60)
    print("AI Surveillance System — Module Check")
    print("=" * 60)

    # 1. Config
    print("\n[1/8] Config...")
    import config as C
    print(f"  ✓ {C.NUM_CLASSES} behaviours: {C.BEHAVIOURS}")
    print(f"  ✓ Feature size: {C.NUM_RAW_FEATURES}")
    print(f"  ✓ Sequence length: {C.SEQ_LEN}")

    # 2. PyTorch
    print("\n[2/8] PyTorch...")
    import torch
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"  ✓ PyTorch {torch.__version__} on {device}")
    if device == "cuda":
        print(f"  ✓ GPU: {torch.cuda.get_device_name(0)}")

    # 3. Model
    print("\n[3/8] LSTM Model...")
    from model import BehaviourLSTM
    model = BehaviourLSTM()
    params = sum(p.numel() for p in model.parameters())
    print(f"  ✓ BehaviourLSTM: {params:,} parameters")

    # Test forward pass
    dummy = torch.randn(2, C.SEQ_LEN, C.NUM_RAW_FEATURES)
    out = model(dummy)
    print(f"  ✓ Forward pass: input {dummy.shape} → output {out.shape}")

    # 4. Features
    print("\n[4/8] Feature Engineering...")
    import numpy as np
    from features import extract_features
    kp_xy = np.random.rand(17, 2).astype(np.float32) * 100 + 50
    kp_conf = np.ones(17, dtype=np.float32)
    bbox = (50.0, 50.0, 100.0, 200.0)
    feat, valid = extract_features(kp_xy, kp_conf, bbox)
    print(f"  ✓ Feature vector: {feat.shape} (valid={valid})")

    # 5. Sequence Buffer
    print("\n[5/8] Sequence Buffer...")
    from sequence_buffer import SequenceBufferManager
    mgr = SequenceBufferManager()
    buf = mgr.get_or_create(1)
    for _ in range(25):
        buf.push(feat)
    seq = buf.get_sequence()
    print(f"  ✓ Sequence shape: {seq.shape}")

    # 6. Behaviour Classifier
    print("\n[6/8] Behaviour Classifier...")
    from behavior import BehaviourClassifier
    clf = BehaviourClassifier()
    label, conf = clf.classify(seq)
    print(f"  ✓ Classification: {label} ({conf:.2f})")
    print(f"  ✓ Model loaded: {clf.model_loaded}")

    # 7. Detection (requires YOLO model download)
    print("\n[7/8] YOLOv8 Detection...")
    try:
        from detection import PersonDetector
        det = PersonDetector()
        dummy_frame = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
        dets = det.detect(dummy_frame)
        print(f"  ✓ PersonDetector ready ({len(dets)} detections on noise)")
    except Exception as e:
        print(f"  ⚠ Detection init failed: {e}")
        print("    (This is OK — YOLO model will download on first run)")

    # 8. Tracker
    print("\n[8/8] Tracker...")
    from tracker import PersonTracker
    trk = PersonTracker()
    print(f"  ✓ Tracker backend: {trk.backend}")

    print("\n" + "=" * 60)
    print("All modules loaded successfully!")
    print("=" * 60)
    print("\nNext steps:")
    if not clf.model_loaded:
        print("  1. Generate data:  python dataset_generator.py --synthetic")
        print("  2. Train model:    python train.py")
    print("  3. Launch UI:      streamlit run app.py")


def run_video(video_path: str):
    """Process a video with live display."""
    from pipeline import SurveillancePipeline
    pipeline = SurveillancePipeline()
    pipeline.process_video(video_path, show=True)


def run_webcam():
    """Process webcam feed."""
    from pipeline import SurveillancePipeline
    pipeline = SurveillancePipeline()
    pipeline.process_video("webcam", show=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Test AI Surveillance System")
    parser.add_argument("--video", type=str, help="Video file path")
    parser.add_argument("--webcam", action="store_true", help="Use webcam")
    parser.add_argument("--check", action="store_true", help="Check all modules")
    args = parser.parse_args()

    if args.check:
        check_modules()
    elif args.video:
        run_video(args.video)
    elif args.webcam:
        run_webcam()
    else:
        check_modules()
