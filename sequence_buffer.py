"""
sequence_buffer.py — Per-person sliding-window buffer.

Each tracked person gets their own deque of feature vectors.
This prevents cross-person data mixing (a major bug source)
and enables proper temporal behaviour recognition.
"""

from collections import deque, Counter
import numpy as np
import config as C
from features import compute_velocity_features


class PersonBuffer:
    """Sliding window of features for a single tracked person."""

    __slots__ = ("track_id", "features", "labels", "last_label",
                 "last_conf", "frames_since_update", "prev_feats")

    def __init__(self, track_id: int):
        self.track_id = track_id
        self.features = deque(maxlen=C.SEQ_LEN)
        self.labels   = deque(maxlen=C.SMOOTHING_WINDOW)
        self.last_label = "Standing"
        self.last_conf  = 0.0
        self.frames_since_update = 0
        self.prev_feats = None

    def push(self, feat_vec: np.ndarray, fps: float = 30.0):
        """Add a new feature frame, computing velocity from previous."""
        feat_with_vel = compute_velocity_features(feat_vec, self.prev_feats, fps)
        self.features.append(feat_with_vel)
        self.prev_feats = feat_vec.copy()
        self.frames_since_update = 0

    def get_sequence(self) -> np.ndarray | None:
        """
        Return (SEQ_LEN, NUM_RAW_FEATURES) array.
        Pads with zeros at the front if not enough frames yet.
        Returns None if fewer than 3 frames collected.
        """
        n = len(self.features)
        if n < 3:
            return None
        seq = np.zeros((C.SEQ_LEN, C.NUM_RAW_FEATURES), dtype=np.float32)
        start = max(0, C.SEQ_LEN - n)
        for i, f in enumerate(self.features):
            idx = start + i
            if idx < C.SEQ_LEN:
                seq[idx] = f
        return seq

    def smooth_label(self, raw_label: str, raw_conf: float) -> tuple[str, float]:
        """Majority-vote smoothing over recent predictions."""
        # Warmup: show "Analyzing..." until enough frames for reliable classification
        if len(self.features) < 15:
            return "Analyzing...", 0.0
        self.labels.append(raw_label)
        counts = Counter(self.labels)
        best_label = counts.most_common(1)[0][0]
        # Confidence = proportion of votes for winner
        smoothed_conf = counts[best_label] / len(self.labels)
        self.last_label = best_label
        self.last_conf  = max(raw_conf, smoothed_conf)
        return best_label, self.last_conf


class SequenceBufferManager:
    """Manages per-person buffers for all active tracks."""

    def __init__(self):
        self.buffers: dict[int, PersonBuffer] = {}
        self._cleanup_counter = 0

    def get_or_create(self, track_id: int) -> PersonBuffer:
        if track_id not in self.buffers:
            self.buffers[track_id] = PersonBuffer(track_id)
        return self.buffers[track_id]

    def mark_inactive(self, active_ids: set[int]):
        """Increment age for tracks not seen this frame."""
        for tid in list(self.buffers.keys()):
            if tid not in active_ids:
                self.buffers[tid].frames_since_update += 1

    def cleanup(self, max_age: int = 60):
        """Remove buffers for tracks that have been gone too long."""
        self._cleanup_counter += 1
        if self._cleanup_counter % 30 != 0:  # only check every 30 frames
            return
        stale = [tid for tid, buf in self.buffers.items()
                 if buf.frames_since_update > max_age]
        for tid in stale:
            del self.buffers[tid]

    def get_batch_sequences(self, track_ids: list[int]) -> tuple[np.ndarray | None, list[int]]:
        """
        Build a batch of sequences for multiple tracks at once
        (enables batched LSTM inference for speed).

        Returns
        -------
        batch : ndarray (B, SEQ_LEN, NUM_RAW_FEATURES) or None
        valid_ids : list of track_ids that had enough data
        """
        seqs = []
        valid_ids = []
        for tid in track_ids:
            buf = self.buffers.get(tid)
            if buf is None:
                continue
            seq = buf.get_sequence()
            if seq is not None:
                seqs.append(seq)
                valid_ids.append(tid)
        if not seqs:
            return None, []
        return np.stack(seqs, axis=0), valid_ids
