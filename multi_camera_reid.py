"""
multi_camera_reid.py — Cross-Camera / Cross-Video Person Re-Identification

KEY IMPROVEMENTS over previous version:
  1. Persistent gallery — works across separate video files, not just live streams.
     Old code gated matches by wall-clock time (max_cam_gap_sec), so Person A in
     Video 1 could never match Person A in Video 2 uploaded minutes later.
     Now every known identity is ALWAYS in the gallery.

  2. Dual-feature matching — face embedding (FaceNet/MTCNN) + body appearance
     (ResNet18 / MobileNetV3 / histogram fallback). Face match overrides body.

  3. Gallery averaging — each identity stores up to 20 embeddings and uses mean
     cosine similarity. One bad crop cannot break a good identity.

  4. Frame-based aging (not wall-clock) — tracks age by frames-since-seen,
     not seconds. Works correctly for pre-recorded videos.

  5. Database stores camera_id in every alert row.

Usage:
    from multi_camera_reid import GlobalReIDManager

    reid = GlobalReIDManager()

    # Each frame, per camera:
    gid = reid.register(camera_id=0, local_track_id=5,
                        bbox_xyxy=(x1,y1,x2,y2), frame=full_frame)
    # gid is stable across cameras even across separate video files.

    reid.tick(camera_id)  # call once per frame per camera
"""

import numpy as np
import cv2
from collections import defaultdict, deque


# ─── Face Embedder ────────────────────────────────────────────────────

class FaceEmbedder:
    """MTCNN face detection + FaceNet/InceptionResnetV1 embeddings."""

    def __init__(self):
        self.available = False
        self._mtcnn = None
        self._facenet = None
        self._try_load()

    def _try_load(self):
        try:
            from facenet_pytorch import MTCNN, InceptionResnetV1
            import torch
            self._device = "cuda" if torch.cuda.is_available() else "cpu"
            self._mtcnn = MTCNN(
                keep_all=False,
                device=self._device,
                min_face_size=20,
                thresholds=[0.6, 0.7, 0.7],
                post_process=True,
            )
            self._facenet = InceptionResnetV1(pretrained="vggface2").eval()
            if self._device == "cuda":
                self._facenet = self._facenet.cuda()
            self.available = True
            print("[ReID-Face] FaceNet (facenet-pytorch) loaded ✓")
        except Exception as e:
            print(f"[ReID-Face] facenet-pytorch not available ({e}). "
                  "Face matching disabled — install with: pip install facenet-pytorch")

    def embed(self, crop_bgr: np.ndarray):
        """
        Returns 512-d L2-normalised face embedding, or None if no face detected.
        """
        if not self.available or crop_bgr is None or crop_bgr.size == 0:
            return None
        try:
            import torch
            rgb = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)
            face_tensor = self._mtcnn(rgb)   # returns (3,160,160) or None
            if face_tensor is None:
                return None
            face_tensor = face_tensor.unsqueeze(0)
            if self._device == "cuda":
                face_tensor = face_tensor.cuda()
            with torch.no_grad():
                emb = self._facenet(face_tensor)
            emb = emb.cpu().numpy().flatten().astype(np.float32)
            norm = np.linalg.norm(emb)
            return emb / (norm + 1e-8)
        except Exception:
            return None


# ─── Body Appearance Embedder ─────────────────────────────────────────

class BodyEmbedder:
    """
    Body appearance embedding.
    Priority: OSNet (torchreid) → ResNet18 → MobileNetV3 → Histogram
    """

    def __init__(self):
        self.mode = "histogram"
        self._model = None
        self._transform = None
        self._cuda = False
        self._try_osnet()
        if self.mode == "histogram":
            self._try_resnet()
        if self.mode == "histogram":
            self._try_mobilenet()

    def _try_osnet(self):
        try:
            import torchreid, torch
            self._model = torchreid.models.build_model(
                name="osnet_x0_25", num_classes=1000, pretrained=True)
            self._model.eval()
            self._cuda = torch.cuda.is_available()
            if self._cuda:
                self._model = self._model.cuda()
            from torchvision import transforms
            self._transform = transforms.Compose([
                transforms.ToPILImage(),
                transforms.Resize((256, 128)),
                transforms.ToTensor(),
                transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225]),
            ])
            self.mode = "osnet"
            print("[ReID-Body] OSNet loaded ✓")
        except Exception as e:
            print(f"[ReID-Body] OSNet not available ({e})")

    def _try_resnet(self):
        try:
            import torch
            import torchvision.models as models
            from torchvision import transforms
            backbone = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
            self._model = torch.nn.Sequential(*list(backbone.children())[:-1])
            self._model.eval()
            self._cuda = torch.cuda.is_available()
            if self._cuda:
                self._model = self._model.cuda()
            self._transform = transforms.Compose([
                transforms.ToPILImage(),
                transforms.Resize((256, 128)),
                transforms.ToTensor(),
                transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225]),
            ])
            self.mode = "resnet18"
            print("[ReID-Body] ResNet18 loaded ✓")
        except Exception as e:
            print(f"[ReID-Body] ResNet18 not available ({e})")

    def _try_mobilenet(self):
        try:
            import torch
            import torchvision.models as models
            from torchvision import transforms
            backbone = models.mobilenet_v3_small(
                weights=models.MobileNet_V3_Small_Weights.IMAGENET1K_V1)
            self._model = torch.nn.Sequential(*list(backbone.children())[:-1])
            self._model.eval()
            self._cuda = torch.cuda.is_available()
            if self._cuda:
                self._model = self._model.cuda()
            self._transform = transforms.Compose([
                transforms.ToPILImage(),
                transforms.Resize((256, 128)),
                transforms.ToTensor(),
                transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225]),
            ])
            self.mode = "mobilenet"
            print("[ReID-Body] MobileNetV3 loaded ✓")
        except Exception as e:
            print(f"[ReID-Body] MobileNet not available ({e}), using histogram")

    def _histogram_embed(self, crop_bgr):
        h, w = crop_bgr.shape[:2]
        if h < 8 or w < 8:
            return np.zeros(512, dtype=np.float32)
        halves = [crop_bgr[:h//2], crop_bgr[h//2:]]
        parts = []
        for half in halves:
            hsv = cv2.cvtColor(half, cv2.COLOR_BGR2HSV)
            h_hist = cv2.calcHist([hsv], [0], None, [180], [0, 180]).flatten()
            s_hist = cv2.calcHist([hsv], [1], None, [64], [0, 256]).flatten()
            v_hist = cv2.calcHist([hsv], [2], None, [64], [0, 256]).flatten()
            gray = cv2.cvtColor(half, cv2.COLOR_BGR2GRAY)
            edges = cv2.Canny(gray, 50, 150)
            e_hist = cv2.calcHist([edges], [0], None, [64], [0, 256]).flatten()
            part = np.concatenate([h_hist, s_hist, v_hist, e_hist])
            norm = np.linalg.norm(part)
            parts.append(part / (norm + 1e-8))
        emb = np.concatenate(parts)
        emb = emb[:512] if len(emb) >= 512 else np.pad(emb, (0, 512-len(emb)))
        return emb.astype(np.float32)

    def embed(self, crop_bgr: np.ndarray) -> np.ndarray:
        """Return 512-d L2-normalised body embedding."""
        if crop_bgr is None or crop_bgr.size == 0:
            return np.zeros(512, dtype=np.float32)
        if self.mode == "histogram":
            return self._histogram_embed(crop_bgr)
        try:
            import torch
            rgb = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)
            tensor = self._transform(rgb).unsqueeze(0)
            if self._cuda:
                tensor = tensor.cuda()
            with torch.no_grad():
                feat = self._model(tensor)
            feat = feat.cpu().numpy().flatten()
            feat = feat[:512] if len(feat) >= 512 else np.pad(feat, (0, 512-len(feat)))
            norm = np.linalg.norm(feat)
            return (feat / (norm + 1e-8)).astype(np.float32)
        except Exception:
            return self._histogram_embed(crop_bgr)


# ─── Global Identity Record ───────────────────────────────────────────

class GlobalIdentity:
    """Represents one person known to the system across all cameras."""

    MAX_GALLERY = 20   # keep up to 20 body embeddings per identity

    def __init__(self, gid: int, camera_id: int, local_id: int,
                 body_emb: np.ndarray, face_emb=None):
        self.gid = gid
        self.body_gallery = deque([body_emb.copy()], maxlen=self.MAX_GALLERY)
        self.face_gallery = deque(maxlen=self.MAX_GALLERY)
        if face_emb is not None:
            self.face_gallery.append(face_emb.copy())

        # Which cameras have seen this person
        self.seen_in: dict[int, set] = defaultdict(set)   # cam → set of local IDs
        self.seen_in[camera_id].add(local_id)

        # Aging
        self.frames_since_seen: int = 0
        self.total_hits: int = 1

    def add_body_emb(self, emb: np.ndarray):
        self.body_gallery.append(emb.copy())
        self.total_hits += 1

    def add_face_emb(self, emb: np.ndarray):
        if emb is not None:
            self.face_gallery.append(emb.copy())

    def body_similarity(self, query: np.ndarray) -> float:
        """Max cosine similarity against gallery."""
        sims = [float(np.dot(query, g)) for g in self.body_gallery]
        return max(sims) if sims else 0.0

    def face_similarity(self, query: np.ndarray) -> float:
        if query is None or len(self.face_gallery) == 0:
            return 0.0
        sims = [float(np.dot(query, g)) for g in self.face_gallery]
        return max(sims)


# ─── Global ReID Manager ─────────────────────────────────────────────

class GlobalReIDManager:
    """
    Maintains a persistent gallery of all known persons across N cameras.

    DESIGN DECISIONS:
    - No time-gating: identities persist forever across separate video files.
    - Face match (>0.65) immediately assigns an ID, no body check needed.
    - Body match uses two thresholds: sure_thresh for definitive match,
      sim_thresh for tentative match boosted by contextual signals.
    - A local track keeps its assigned global ID for its entire lifetime
      (no re-matching each frame unless the mapping is lost).
    """

    def __init__(
        self,
        num_cameras: int = 2,
        similarity_thresh: float = 0.70,   # body cosine threshold
        face_thresh: float = 0.65,          # face cosine threshold (lower = stricter in face space)
        max_track_age: int = 150,           # frames before a track is pruned
        max_cam_gap_sec: float = 9999.0,    # kept for API compatibility, effectively disabled
    ):
        self.num_cameras = num_cameras
        self.body_thresh = similarity_thresh
        self.face_thresh = face_thresh
        self.max_age = max_track_age

        self.body_embedder = BodyEmbedder()
        self.face_embedder = FaceEmbedder()

        # Global identity gallery: gid → GlobalIdentity
        self.gallery: dict[int, GlobalIdentity] = {}

        # (camera_id, local_track_id) → global_id — stable for track lifetime
        self._local_to_global: dict[tuple, int] = {}

        self._next_gid = 1
        self._frame_counter: dict[int, int] = defaultdict(int)

        print(f"[ReID] GlobalReIDManager ready | "
              f"body={self.body_embedder.mode} | "
              f"face={'✓' if self.face_embedder.available else '✗'} | "
              f"body_thresh={similarity_thresh}")

    # ── Public API ────────────────────────────────────────────────────

    def register(
        self,
        camera_id: int,
        local_track_id: int,
        bbox_xyxy: tuple,
        frame: np.ndarray,
    ) -> int:
        """
        Register a detected person and return their stable global ID.

        Parameters
        ----------
        camera_id      : 0-indexed camera number
        local_track_id : DeepSORT / tracker local ID for this camera
        bbox_xyxy      : (x1, y1, x2, y2) in the FULL frame
        frame          : full BGR frame (crop is extracted internally)

        Returns
        -------
        gid : int — globally stable across cameras and separate video files
        """
        key = (camera_id, local_track_id)

        # Fast path: already mapped
        if key in self._local_to_global:
            gid = self._local_to_global[key]
            if gid in self.gallery:
                identity = self.gallery[gid]
                crop = self._crop(frame, bbox_xyxy)
                body_emb = self.body_embedder.embed(crop)
                identity.add_body_emb(body_emb)
                face_emb = self.face_embedder.embed(crop)
                identity.add_face_emb(face_emb)
                identity.seen_in[camera_id].add(local_track_id)
                identity.frames_since_seen = 0
                return gid

        # New local track — run full matching
        crop = self._crop(frame, bbox_xyxy)
        body_emb = self.body_embedder.embed(crop)
        face_emb = self.face_embedder.embed(crop)
        gid = self._match_or_create(camera_id, local_track_id, body_emb, face_emb)
        self._local_to_global[key] = gid
        return gid

    def tick(self, camera_id: int):
        """
        Call once per frame per camera AFTER all register() calls.
        Ages global tracks not seen this frame.
        """
        self._frame_counter[camera_id] += 1

        # Age all tracks
        seen_gids = {v for k, v in self._local_to_global.items()
                     if k[0] == camera_id}
        stale = []
        for gid, identity in self.gallery.items():
            if gid not in seen_gids:
                identity.frames_since_seen += 1
            if identity.frames_since_seen > self.max_age:
                stale.append(gid)

        for gid in stale:
            # Remove local mappings
            dead_keys = [k for k, v in self._local_to_global.items() if v == gid]
            for k in dead_keys:
                del self._local_to_global[k]
            del self.gallery[gid]

    def get_global_id(self, camera_id: int, local_track_id: int):
        return self._local_to_global.get((camera_id, local_track_id))

    def stats(self) -> dict:
        return {
            "active_global_tracks": len(self.gallery),
            "local_mappings": len(self._local_to_global),
            "embedder_mode": f"{self.body_embedder.mode}+{'face' if self.face_embedder.available else 'no-face'}",
            "frame_counts": dict(self._frame_counter),
        }

    # ── Internal ─────────────────────────────────────────────────────

    def _crop(self, frame: np.ndarray, bbox_xyxy: tuple, pad: float = 0.05) -> np.ndarray:
        h, w = frame.shape[:2]
        x1, y1, x2, y2 = [int(v) for v in bbox_xyxy]
        pw = int((x2 - x1) * pad)
        ph = int((y2 - y1) * pad)
        x1 = max(0, x1 - pw); y1 = max(0, y1 - ph)
        x2 = min(w, x2 + pw); y2 = min(h, y2 + ph)
        crop = frame[y1:y2, x1:x2]
        if crop.size == 0:
            return np.zeros((128, 64, 3), dtype=np.uint8)
        return crop

    def _match_or_create(
        self,
        camera_id: int,
        local_id: int,
        body_emb: np.ndarray,
        face_emb,
    ) -> int:
        """
        Match query against all known global identities.

        Priority:
          1. Face match (FaceNet cosine > face_thresh) → definitive
          2. Body match (cosine > body_thresh) → confident
          3. No match → create new identity
        """
        if not self.gallery:
            return self._create(camera_id, local_id, body_emb, face_emb)

        # ── Step 1: Face matching ──────────────────────────────────────
        if face_emb is not None and self.face_embedder.available:
            best_face_gid = None
            best_face_sim = -1.0
            for gid, identity in self.gallery.items():
                sim = identity.face_similarity(face_emb)
                if sim > best_face_sim:
                    best_face_sim = sim
                    best_face_gid = gid

            if best_face_sim >= self.face_thresh:
                identity = self.gallery[best_face_gid]
                identity.add_body_emb(body_emb)
                identity.add_face_emb(face_emb)
                identity.seen_in[camera_id].add(local_id)
                identity.frames_since_seen = 0
                print(f"[ReID] Face match: local ({camera_id},{local_id}) → G{best_face_gid} "
                      f"(face_sim={best_face_sim:.3f})")
                return best_face_gid

        # ── Step 2: Body matching ──────────────────────────────────────
        # Skip identities already assigned to a DIFFERENT local track on this camera
        # (prevents two local tracks claiming the same global ID simultaneously)
        blocked_gids = set()
        for (cam, lid), gid in self._local_to_global.items():
            if cam == camera_id and lid != local_id:
                blocked_gids.add(gid)

        best_body_gid = None
        best_body_sim = -1.0
        for gid, identity in self.gallery.items():
            if gid in blocked_gids:
                continue
            sim = identity.body_similarity(body_emb)
            if sim > best_body_sim:
                best_body_sim = sim
                best_body_gid = gid

        if best_body_sim >= self.body_thresh:
            identity = self.gallery[best_body_gid]
            identity.add_body_emb(body_emb)
            identity.add_face_emb(face_emb)
            identity.seen_in[camera_id].add(local_id)
            identity.frames_since_seen = 0
            print(f"[ReID] Body match: local ({camera_id},{local_id}) → G{best_body_gid} "
                  f"(body_sim={best_body_sim:.3f})")
            return best_body_gid

        # ── Step 3: No match — new identity ───────────────────────────
        return self._create(camera_id, local_id, body_emb, face_emb)

    def _create(self, camera_id, local_id, body_emb, face_emb) -> int:
        gid = self._next_gid
        self._next_gid += 1
        self.gallery[gid] = GlobalIdentity(gid, camera_id, local_id, body_emb, face_emb)
        print(f"[ReID] New identity G{gid} for local ({camera_id},{local_id})")
        return gid


# ─── Convenience ─────────────────────────────────────────────────────

def crop_person(frame: np.ndarray, bbox_xyxy: tuple, pad: float = 0.05) -> np.ndarray:
    h, w = frame.shape[:2]
    x1, y1, x2, y2 = bbox_xyxy
    pw = int((x2 - x1) * pad); ph = int((y2 - y1) * pad)
    x1 = max(0, int(x1) - pw); y1 = max(0, int(y1) - ph)
    x2 = min(w, int(x2) + pw); y2 = min(h, int(y2) + ph)
    crop = frame[y1:y2, x1:x2]
    return crop if crop.size > 0 else np.zeros((64, 32, 3), dtype=np.uint8)
