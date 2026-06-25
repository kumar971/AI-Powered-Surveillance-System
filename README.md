# AI-Powered Security & Surveillance System

Real-time person detection, multi-object tracking, full-body skeleton, and 7-behaviour recognition.

## Quick Start

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Generate synthetic training data + train model
python dataset_generator.py --synthetic --samples 400
python train.py

# 3. Launch the app
streamlit run app.py
```

## Architecture

```
Video Frame
    │
    ▼
┌──────────────────┐
│ YOLOv8n-pose     │ → Person detection + 17 keypoints (single model)
└────────┬─────────┘
         │
    ▼
┌──────────────────┐
│ DeepSORT Tracker  │ → Stable person IDs across frames
└────────┬─────────┘
         │
    ▼
┌──────────────────┐
│ Feature Engineer  │ → 67 features: angles, ratios, velocities, flags
└────────┬─────────┘
         │
    ▼
┌──────────────────┐
│ Per-Person Buffer │ → Sliding window (20 frames) per track ID
└────────┬─────────┘
         │
    ▼
┌──────────────────┐
│ Hybrid Classifier │ → Rule-based + BiLSTM with attention
└────────┬─────────┘
         │
    ▼
┌──────────────────┐
│ Label Smoothing   │ → Majority vote over 5 predictions
└────────┬─────────┘
         │
    ▼
  Annotated Frame (skeleton + bbox + ID + label)
```

## Project Structure

| File | Purpose |
|------|---------|
| `app.py` | Streamlit UI — the main entry point |
| `pipeline.py` | Orchestrates detection → tracking → classification → drawing |
| `detection.py` | YOLOv8n-pose for persons + keypoints |
| `tracker.py` | DeepSORT wrapper with IoU fallback |
| `features.py` | 67-feature extraction: angles, ratios, velocities, flags |
| `sequence_buffer.py` | Per-person sliding window (prevents cross-person mixing) |
| `behavior.py` | Hybrid rule + BiLSTM classifier |
| `model.py` | BiLSTM with temporal attention |
| `skeleton.py` | Full 17-keypoint skeleton + coloured limbs |
| `config.py` | All tunable parameters |
| `dataset_generator.py` | Create training data from videos or synthetic |
| `train.py` | Training pipeline with class balancing, early stopping |
| `requirements.txt` | Dependencies |

## Recognised Behaviours

| Behaviour | Detection Method |
|-----------|-----------------|
| Walking | Velocity features + LSTM temporal patterns |
| Standing | Near-zero movement + upright posture |
| Sitting | Low aspect ratio + bent knees |
| Running | High velocity + wide stride |
| Falling | Rapid aspect-ratio drop + CoM descent |
| Fighting | Extended arms + rapid movement |
| Raise Hand | Wrist above shoulder (explicit rule) |

## Training With Your Own Videos

**Step 1**: Record 30-60 second clips of each behaviour. Save as `Walking_01.mp4`, `Standing_01.mp4`, etc.

**Step 2**: Extract features from each video:
```bash
python dataset_generator.py --video Walking_01.mp4 --label Walking
python dataset_generator.py --video Standing_01.mp4 --label Standing
python dataset_generator.py --video Sitting_01.mp4 --label Sitting
python dataset_generator.py --video Running_01.mp4 --label Running
python dataset_generator.py --video Falling_01.mp4 --label Falling
python dataset_generator.py --video Fighting_01.mp4 --label Fighting
python dataset_generator.py --video RaiseHand_01.mp4 --label "Raise Hand"
```

**Step 3**: Build balanced dataset:
```bash
python dataset_generator.py --build
```

**Step 4**: Train:
```bash
python train.py --dataset data/dataset/balanced_dataset.npz
```

The model saves to `models/behavior_lstm.pth` with best validation F1.

## Key Improvements Over Original

1. **Feature engineering**: 67 engineered features instead of raw coordinates. Angles, ratios, and velocities are position/scale invariant.

2. **Per-person buffers**: Each tracked person has an independent sliding window. No cross-person data mixing.

3. **Hybrid classification**: Rule-based checks for high-confidence cases (raise hand, falling) with LSTM for learned patterns.

4. **Label smoothing**: Majority vote over recent predictions prevents flickering labels.

5. **Stable tracking**: DeepSORT with increased max_age (50 frames), MobileNet appearance features, and tighter cosine distance.

6. **Full skeleton**: All 17 COCO keypoints with coloured limb groups.

7. **Velocity features**: Frame-to-frame velocity of keypoints distinguishes walking/standing/running.

8. **Balanced training**: Oversampling + augmentation ensures all classes are equally represented.

## Hardware Requirements

- CPU: Intel i5 / AMD Ryzen 5 (minimum)
- GPU: NVIDIA GTX 1650+ recommended (runs on CPU too)
- RAM: 8 GB minimum
- Storage: 2 GB for models and data

## Tuning Tips

Edit `config.py` to adjust:
- `DETECT_CONF`: Lower (0.25) for more detections, higher (0.5) for fewer false positives
- `TRACKER_MAX_AGE`: Higher (80) for longer occlusion tolerance
- `SEQ_LEN`: Longer (30) for more temporal context but slower response
- `SMOOTHING_WINDOW`: Higher (10) for more stable but delayed labels
- `PROCESS_EVERY_N`: Set to 2 or 3 on slower hardware
