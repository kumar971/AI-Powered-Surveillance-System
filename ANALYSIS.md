# Complete Analysis & Fixes Report

## A. Issues Found in Original Code

### 1. Behaviour Misclassification (Root Cause)
**Problem**: Raw keypoint (x, y) coordinates were fed directly to the LSTM.
**Why it fails**: Raw pixel positions are NOT translation/scale invariant. A person standing at the left of the frame has completely different features from a person standing at the right. The model learns position, not posture.

**Fix**: Engineered 67 features that are position-independent:
- Normalised keypoints relative to bounding box (0-1 range)
- Joint angles (knee, hip, elbow, shoulder)
- Body ratios (aspect ratio, torso length, limb proportions)
- Explicit flags (hand raised, body tilt, knees bent)
- Frame-to-frame velocities (distinguishes walking vs standing)

### 2. Walking vs Standing Confusion
**Problem**: Without velocity information, a still image of someone mid-stride looks identical to someone standing with one foot forward.

**Fix**: Added 10 velocity features computed between consecutive frames:
- Centre-of-mass X/Y velocity
- Wrist and ankle velocities
- Overall body movement magnitude
- Speed category (still/slow/medium/fast)

Standing = near-zero velocity. Walking = moderate velocity. Running = high velocity.

### 3. Falling Detection Weakness
**Problem**: Falling is a TRANSITION, not a static pose. A single frame cannot distinguish "person on the ground" from "person who just fell."

**Fix**: Three-pronged approach:
- Rule: Rapid drop in bbox aspect ratio (tall→wide) + downward CoM velocity
- Rule: Head position below hip midpoint + high body tilt
- LSTM: Trained on sequences that capture the transition from upright to horizontal

### 4. Raise Hand Detection Weakness
**Problem**: Without explicit wrist-vs-shoulder comparison, the model has no reliable way to detect raised hands from normalised coordinates alone.

**Fix**: Hard-coded rule in `behavior.py`:
```
if wrist_Y < shoulder_Y - 10% of bbox height → Raise Hand (confidence 0.90)
```
This rule fires BEFORE the LSTM and overrides it when confident. The explicit flag is also included in the feature vector so the LSTM can learn to recognise it.

### 5. Unstable Person IDs
**Problem**: Default DeepSORT parameters were too aggressive in dropping tracks.
- max_age too low → tracks deleted during brief occlusions
- Cosine distance threshold too loose → ID swaps between similar-looking people

**Fix** in `config.py`:
- `TRACKER_MAX_AGE`: 30 → 50 (survives 1.6 seconds of occlusion at 30fps)
- `TRACKER_N_INIT`: reduced to 3 (faster track confirmation)
- `TRACKER_MAX_COSINE_DIST`: 0.3 (tighter appearance matching)
- `TRACKER_NN_BUDGET`: 100 (larger gallery per identity)

### 6. Cross-Person Data Mixing
**Problem**: A single global feature buffer was shared across all persons. When person A leaves and person B enters, person B inherits person A's history.

**Fix**: `sequence_buffer.py` — each track ID gets an independent `PersonBuffer` with its own deque. Old buffers are cleaned up when tracks expire.

### 7. Laggy Output Video
**Problem**: Running both detection AND pose models sequentially on every frame doubles inference time.

**Fix**: Use a SINGLE `yolov8n-pose` model that outputs both bounding boxes and keypoints in one forward pass. This halves the compute. Additional optimisation via `PROCESS_EVERY_N` parameter.

### 8. Incomplete Skeleton Drawing
**Problem**: Only partial keypoints were drawn, missing head, hands, and feet connections.

**Fix**: `skeleton.py` draws all 16 COCO skeleton connections with colour-coded limb groups (head=yellow, torso=green, arms=orange/blue, legs=magenta/cyan) and all 17 keypoints with filled circles.

### 9. Weak Dataset
**Problem**: Imbalanced classes, no augmentation, insufficient temporal coverage.

**Fix**: `dataset_generator.py` provides:
- Per-video feature extraction with stride-based sliding windows
- 4 augmentation types (noise, scaling, time-warp, frame dropout)
- Automatic oversampling to balance classes
- Synthetic data generation for bootstrapping
- 85/15 train/val split

### 10. Streamlit UI
**Problem**: Basic default Streamlit appearance with no styling.

**Fix**: Professional dark-themed UI with:
- Custom CSS gradient headers
- Real-time FPS and detection count cards
- Colour-coded detection log
- Active persons table
- Feature overview cards
- Configurable sidebar controls

---

## B. Final Architecture

```
YOLOv8n-pose (single model) → DeepSORT → Feature Engineer (67 dims)
→ Per-Person Buffer (20 frames) → Rule Check → BiLSTM+Attention
→ Label Smoothing (majority vote) → Annotated Output
```

**Why this architecture?**
- Single pose model = fastest inference
- Engineered features = position invariant, interpretable
- Rule-based override = reliable for clear cases (raise hand, falling)
- BiLSTM + attention = captures temporal patterns
- Label smoothing = stable output

---

## C. Dataset & Training Improvements

| Aspect | Before | After |
|--------|--------|-------|
| Features per frame | Raw x,y (34) | Engineered (67) |
| Augmentation | None | Noise, scale, time-warp, dropout |
| Class balance | Imbalanced | Oversampled to max class |
| Loss function | CrossEntropy | Weighted CrossEntropy |
| Scheduler | None | Cosine annealing |
| Early stopping | None | Patience=15, F1-based |
| Evaluation | Accuracy only | Per-class accuracy + confusion matrix + macro F1 |

---

## D. Tracking Fixes

| Parameter | Before | After | Effect |
|-----------|--------|-------|--------|
| max_age | 30 | 50 | Survives 1.6s occlusion |
| n_init | 5 | 3 | Faster confirmation |
| max_cosine_dist | 0.5 | 0.3 | Tighter appearance matching |
| nn_budget | 30 | 100 | Better re-identification |
| Embedder | basic | MobileNet | Stronger appearance features |

---

## E. Behaviour Recognition Fixes

### Hybrid Pipeline:
1. **Rule engine** checks latest frame for: Raise Hand (wrist above shoulder), Falling (aspect ratio drop + CoM descent), Running (high velocity), Standing (near-zero movement)
2. **BiLSTM** classifies the full 20-frame sequence
3. **Fusion**: Strong rule (>0.80) overrides LSTM. Confident LSTM (>0.65) is trusted unless rule says Raise Hand. Low-confidence falls back to rules.
4. **Smoothing**: Majority vote over last 5 predictions

### Model Architecture:
- Input projection (Linear + LayerNorm + ReLU)
- 2-layer Bidirectional LSTM (hidden=128)
- Temporal attention (learns which frames matter most)
- Classifier head (Linear → ReLU → Dropout → Linear)

---

## F. UI Improvements

- Dark theme with gradient backgrounds
- Real-time stats cards (FPS, detection count)
- Colour-coded detection log (alerts for running, falling, fighting, raise hand)
- Active persons table with live behaviour labels
- Sidebar controls: confidence, frame skip, display width, smoothing window
- Feature overview cards when idle
- Hidden Streamlit branding for professional appearance

---

## G. File-by-File Changes

| File | Status | Key Changes |
|------|--------|-------------|
| `config.py` | **NEW** | Centralised all parameters |
| `features.py` | **NEW** | 67-feature engineering from keypoints |
| `sequence_buffer.py` | **NEW** | Per-person sliding windows |
| `model.py` | **NEW** | BiLSTM + temporal attention |
| `behavior.py` | **NEW** | Hybrid rule + LSTM classifier |
| `detection.py` | **REWRITTEN** | Single pose model for detection + keypoints |
| `tracker.py` | **REWRITTEN** | Improved DeepSORT params + IoU fallback |
| `skeleton.py` | **NEW** | Full 17-keypoint coloured skeleton |
| `pipeline.py` | **NEW** | Clean orchestration of all modules |
| `app.py` | **REWRITTEN** | Professional Streamlit UI |
| `dataset_generator.py` | **NEW** | Video extraction + synthetic + augmentation |
| `train.py` | **NEW** | Balanced training with proper evaluation |

---

## H. Final Run Steps

### First-Time Setup:
```bash
cd AI_Surveillance_System

# Install dependencies
pip install -r requirements.txt

# Create model directory
mkdir -p models data/dataset

# Generate training data (synthetic for quick start)
python dataset_generator.py --synthetic --samples 400

# Train the model (~2-5 minutes on GPU, ~10-15 on CPU)
python train.py

# Launch
streamlit run app.py
```

### For Better Accuracy (with real videos):
```bash
# Record 30-60s videos of each behaviour
# Extract features
python dataset_generator.py --video walking.mp4 --label Walking
python dataset_generator.py --video standing.mp4 --label Standing
# ... repeat for all 7 behaviours ...

# Build balanced dataset
python dataset_generator.py --build

# Train
python train.py --dataset data/dataset/balanced_dataset.npz
```

### Daily Usage:
```bash
streamlit run app.py
# Upload video or use webcam
# Adjust settings in sidebar as needed
```

---

## I. Summary

This rewrite addresses every reported issue through principled engineering rather than parameter hacks. The key insight is that **raw keypoint coordinates are the wrong input for behaviour classification** — they encode position, not posture. By computing angles, ratios, velocities, and explicit flags, the classifier becomes invariant to where the person is in the frame and how far they are from the camera.

The hybrid rule+LSTM approach ensures that clearly identifiable behaviours (raise hand, falling) are detected reliably even when the LSTM is uncertain, while the LSTM captures complex temporal patterns (walking gait, fighting sequences) that rules alone cannot express.
