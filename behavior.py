"""
behavior.py — Hybrid behaviour classifier (FINAL).

Rule priority redesigned for abnormal behaviour detection:

  1. BODY ORIENTATION → Falling  (horizontal body, head at hip level)
  2. ARM PATTERN      → Fighting (arms extended + rapid erratic movement)
  3. SPEED HIGH       → Running  (fast + upright)
  4. SPEED LOW + POSE → Sitting  (bent knees + compact bbox)
  5. SPEED MODERATE   → Walking  (upright + moving)
  6. SPEED ZERO       → Standing (upright + still)

Key insight: check WHAT the body looks like BEFORE checking how fast it moves.
A fallen person lying on ground may twitch (→ speed > 0 → was misclassified as Walking).
A fighting person moves fast (→ was misclassified as Running/Walking).
"""

import os
import numpy as np
import torch
import config as C
from model import BehaviourLSTM


class BehaviourClassifier:

    def __init__(self, model_path=None, device=None):
        if device is None:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)

        self.model = BehaviourLSTM().to(self.device)
        self.model_loaded = False

        path = model_path or C.TRAINED_MODEL
        if os.path.exists(path):
            try:
                state = torch.load(path, map_location=self.device, weights_only=True)
                self.model.load_state_dict(state)
                self.model.eval()
                self.model_loaded = True
                print(f"[Behaviour] Loaded model from {path}")
            except Exception as e:
                print(f"[Behaviour] Model load failed: {e}")
        else:
            print(f"[Behaviour] No model at {path} — rule-based only")

    def _rule_based(self, feat):
        """
        Feature layout (67 total):
          [0:34]  normalised keypoints (17×2)
          [34:42] joint angles (8) — [34]=L_knee, [35]=R_knee, etc.
          [42]    aspect ratio (h/w)
          [43]    torso_len / bbox_h
          [44]    shoulder_w / bbox_w
          [45]    hip_w / bbox_w
          [46]    CoM Y (0=top, 1=bottom of bbox)
          [47]    left leg len / bbox_h
          [48]    right leg len / bbox_h
          [49]    left hand raised
          [50]    right hand raised
          [51]    either hand raised
          [52]    body tilt (0=upright, 1=horizontal)
          [53]    knees bent flag
          [54]    legs spread
          [55]    arms spread
          [56]    head below hips flag
          [57:67] velocities
        """
        vel_start = C.NUM_RAW_FEATURES - 10

        aspect_ratio = feat[42]
        torso_ratio  = feat[43]
        com_y        = feat[46]
        body_tilt    = feat[52]
        knees_bent   = feat[53]
        legs_spread  = feat[54]
        arms_spread  = feat[55]
        head_below   = feat[56]

        left_knee  = feat[34]
        right_knee = feat[35]

        com_y_vel   = feat[vel_start + 0]
        ar_change   = feat[vel_start + 6]
        tilt_change = feat[vel_start + 7]
        movement    = feat[vel_start + 8]
        speed_cat   = feat[vel_start + 9]

        # ═══════════════════════════════════════════════════════════════
        # PRIORITY 1: FALLING — check body orientation FIRST
        # A person lying on the ground has:
        #   - Very low aspect ratio (wide bbox, not tall)
        #   - Head at same level as hips or below
        #   - High body tilt (torso not vertical)
        # This fires BEFORE velocity checks so a twitching fallen
        # person isn't misclassified as "Walking".
        # ═══════════════════════════════════════════════════════════════

        falling_score = 0

        # Body is horizontal (bbox wider than tall)
        if aspect_ratio < 0.8:
            falling_score += 3
        elif aspect_ratio < 1.2:
            falling_score += 1

        # Head is at or below hip level
        if head_below > 0.5:
            falling_score += 3

        # Body tilt is high (not upright)
        if body_tilt > 0.35:
            falling_score += 2
        elif body_tilt > 0.25:
            falling_score += 1

        # Aspect ratio is DROPPING (transitional fall)
        if ar_change < -0.3:
            falling_score += 2

        # CoM moving downward rapidly
        if com_y_vel > 0.12:
            falling_score += 1

        # Strong evidence of being on the ground
        if falling_score >= 4:
            conf = min(0.60 + falling_score * 0.05, 0.95)
            return "Falling", conf

        # ═══════════════════════════════════════════════════════════════
        # PRIORITY 2: FIGHTING — wrist velocity + erratic movement
        # Key insight: punching shows HIGH WRIST VELOCITY, not just
        # arm spread. Arms spread only catches wide swings.
        # ═══════════════════════════════════════════════════════════════

        fighting_score = 0

        # Wrist velocities (feat[59]=left_wrist_y_vel, feat[60]=right_wrist_y_vel)
        lwrist_vel = abs(feat[vel_start + 2])  # left wrist Y velocity
        rwrist_vel = abs(feat[vel_start + 3])  # right wrist Y velocity
        max_wrist_vel = max(lwrist_vel, rwrist_vel)

        # Fast wrist movement = punching/striking
        if max_wrist_vel > 0.8:
            fighting_score += 3
        elif max_wrist_vel > 0.4:
            fighting_score += 2
        elif max_wrist_vel > 0.2:
            fighting_score += 1

        # Arms spread wide (pushing, grappling)
        if arms_spread > 0.45:
            fighting_score += 2
        elif arms_spread > 0.25:
            fighting_score += 1

        # Erratic body movement (not clean locomotion)
        if movement > 0.03 and speed_cat >= 0.30:
            fighting_score += 1

        # Body tilt fluctuating (dodging, leaning)
        if abs(tilt_change) > 0.04:
            fighting_score += 1

        # Hands raised / active
        if feat[51] > 0.5:
            fighting_score += 1

        # Either hand raised high (punching stance)
        if feat[49] > 0.5 or feat[50] > 0.5:
            fighting_score += 1

        if fighting_score >= 4:
            conf = min(0.60 + fighting_score * 0.05, 0.95)
            return "Fighting", conf

        # ═══════════════════════════════════════════════════════════════
        # PRIORITY 3: RUNNING — high speed + upright body
        # ═══════════════════════════════════════════════════════════════

        if speed_cat >= 0.70 and aspect_ratio > 1.0:
            return "Running", 0.88

        # Also catch high speed even without perfect aspect ratio
        if speed_cat >= 0.85:
            return "Running", 0.85

        # ═══════════════════════════════════════════════════════════════
        # PRIORITY 4: SITTING — check pose BEFORE walking/standing
        # Sitting check runs for ANY low-to-moderate speed person
        # ═══════════════════════════════════════════════════════════════

        if speed_cat < 0.50:
            sitting_score = 0
            if knees_bent > 0.5:
                sitting_score += 3
            if aspect_ratio < 1.6:
                sitting_score += 2
            elif aspect_ratio < 2.0:
                sitting_score += 1
            if torso_ratio > 0.38:
                sitting_score += 1
            avg_knee = (left_knee + right_knee) / 2
            if 0 < avg_knee < 0.72:
                sitting_score += 2
            if com_y < 0.45:
                sitting_score += 1

            if sitting_score >= 3:
                conf = min(0.55 + sitting_score * 0.05, 0.92)
                return "Sitting", conf

        # ═══════════════════════════════════════════════════════════════
        # PRIORITY 5: WALKING — needs REAL movement, not keypoint noise
        # Raised from 0.25 → 0.40 so standing persons aren't "Walking"
        # speed_cat 0.33 = natural keypoint jitter, NOT actual walking
        # ═══════════════════════════════════════════════════════════════

        if speed_cat >= 0.40:
            return "Walking", 0.85

        # ═══════════════════════════════════════════════════════════════
        # PRIORITY 6: STANDING — anything else that's slow + upright
        # ═══════════════════════════════════════════════════════════════

        return "Standing", 0.85

    @torch.no_grad()
    def predict_lstm(self, sequences):
        x = torch.tensor(sequences, dtype=torch.float32).to(self.device)
        logits = self.model(x)
        probs = torch.softmax(logits, dim=-1)
        confs, preds = probs.max(dim=-1)
        labels = [C.BEHAVIOURS[p.item()] for p in preds]
        confs = [c.item() for c in confs]
        return labels, confs

    def classify(self, sequence):
        latest = sequence[-1]
        rule_label, rule_conf = self._rule_based(latest)

        if self.model_loaded:
            try:
                lstm_labels, lstm_confs = self.predict_lstm(sequence[np.newaxis])
                lstm_label, lstm_conf = lstm_labels[0], lstm_confs[0]
            except Exception:
                lstm_label, lstm_conf = None, 0.0
        else:
            lstm_label, lstm_conf = None, 0.0

        # ── Fusion: prioritise abnormal behaviours ────────────────────

        # Falling: if rule says Falling with decent confidence, trust it
        if rule_label == "Falling" and rule_conf > 0.70:
            return "Falling", rule_conf

        # Fighting: trust rules OR LSTM
        if rule_label == "Fighting" and rule_conf > 0.55:
            if lstm_label == "Fighting":
                return "Fighting", max(rule_conf, lstm_conf)
            if lstm_label and lstm_conf > 0.85 and lstm_label != "Fighting":
                return lstm_label, lstm_conf
            return "Fighting", rule_conf

        # LSTM says Fighting — trust it even if rules missed
        if lstm_label == "Fighting" and lstm_conf > 0.55:
            return "Fighting", lstm_conf

        # Running: trust rules OR LSTM
        if rule_label == "Running" and rule_conf > 0.75:
            if lstm_label == "Fighting" and lstm_conf > 0.55:
                return "Fighting", lstm_conf
            return "Running", rule_conf

        # LSTM says Running — trust it
        if lstm_label == "Running" and lstm_conf > 0.60:
            return "Running", lstm_conf

        # Sitting: trust rules, boost with LSTM
        if rule_label == "Sitting" and rule_conf > 0.65:
            if lstm_label == "Sitting" and lstm_conf > 0.5:
                return "Sitting", max(rule_conf, lstm_conf)
            return "Sitting", rule_conf

        # LSTM confident — but don't override orientation-based Falling
        if lstm_label and lstm_conf > 0.75:
            # Don't let LSTM say Walking/Standing if person is horizontal
            if lstm_label in ("Walking", "Standing") and rule_label == "Falling":
                return "Falling", rule_conf
            return lstm_label, lstm_conf

        # Walking / Standing from rules
        if rule_label in ("Walking", "Standing") and rule_conf > 0.75:
            # Check if LSTM sees something abnormal
            if lstm_label in ("Falling", "Fighting") and lstm_conf > 0.60:
                return lstm_label, lstm_conf
            return rule_label, rule_conf

        if rule_label:
            return rule_label, rule_conf
        if lstm_label:
            return lstm_label, lstm_conf

        return "Standing", 0.5

    def classify_batch(self, sequences, latest_feats):
        return [self.classify(sequences[i]) for i in range(sequences.shape[0])]
