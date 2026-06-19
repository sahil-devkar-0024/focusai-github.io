"""
FocusAI - Attention Detector
Uses OpenCV (no MediaPipe) — compatible with Python 3.13
"""

import cv2
import numpy as np
import time

# ── Load OpenCV's built-in face & eye detectors ──────────────────────────────
FACE_CASCADE = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
EYE_CASCADE  = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_eye.xml')


class AttentionDetector:
    def __init__(self):
        self.blink_counter     = 0
        self.blink_total       = 0
        self.last_eye_state    = 'open'
        self.no_face_since     = None
        self.distracted_since  = None
        self.last_seen         = time.time()

        # Rolling attention score (0–100)
        self._score_history: list[float] = []

        print("[AttentionDetector] Initialized with OpenCV Haar cascades (Python 3.13 compatible)")

    # ── Main entry point ─────────────────────────────────────────────────────

    def analyze(self, frame: np.ndarray) -> dict:
        """
        Analyse a single BGR frame and return an attention result dict.
        Compatible with the same interface the original MediaPipe version used.
        """
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        gray = cv2.equalizeHist(gray)          # improve detection in low light

        faces = FACE_CASCADE.detectMultiScale(
            gray, scaleFactor=1.1, minNeighbors=5, minSize=(60, 60)
        )

        now = time.time()

        # ── No face detected ────────────────────────────────────────────────
        if len(faces) == 0:
            if self.no_face_since is None:
                self.no_face_since = now
            away_sec = round(now - self.no_face_since, 1)

            score = self._update_score(0)
            return {
                'face_detected':   False,
                'eyes_open':       False,
                'attention':       'absent',
                'attention_score': score,
                'blink_count':     self.blink_total,
                'head_pose':       'unknown',
                'distracted':      True,
                'away_seconds':    away_sec,
                'alert':           self._alert(away_sec),
                'timestamp':       now,
            }

        # ── Face found ──────────────────────────────────────────────────────
        self.no_face_since = None
        self.last_seen     = now

        # Pick the largest face
        x, y, w, h = max(faces, key=lambda r: r[2] * r[3])

        face_roi_gray  = gray[y:y+h, x:x+w]
        face_roi_color = frame[y:y+h, x:x+w]

        # ── Eye detection ───────────────────────────────────────────────────
        eyes = EYE_CASCADE.detectMultiScale(
            face_roi_gray, scaleFactor=1.1, minNeighbors=10, minSize=(20, 20)
        )
        eyes_open = len(eyes) >= 2

        # Simple blink detection (state machine)
        if not eyes_open and self.last_eye_state == 'open':
            self.blink_total  += 1
            self.blink_counter = 0
        self.last_eye_state = 'open' if eyes_open else 'closed'

        # ── Head-pose estimation (lightweight) ──────────────────────────────
        head_pose = self._estimate_head_pose(gray, x, y, w, h)

        # ── Attention classification ─────────────────────────────────────────
        looking = eyes_open and head_pose in ('forward', 'slight_left', 'slight_right')

        if not looking:
            if self.distracted_since is None:
                self.distracted_since = now
        else:
            self.distracted_since = None

        distracted_sec = round(now - self.distracted_since, 1) if self.distracted_since else 0

        if looking:
            attention = 'focused'
            base_score = 90 if eyes_open else 60
        elif eyes_open:
            attention = 'distracted'
            base_score = 50
        else:
            attention = 'drowsy'
            base_score = 30

        score = self._update_score(base_score)

        return {
            'face_detected':    True,
            'eyes_open':        eyes_open,
            'attention':        attention,
            'attention_score':  score,
            'blink_count':      self.blink_total,
            'head_pose':        head_pose,
            'distracted':       not looking,
            'away_seconds':     0,
            'distracted_seconds': distracted_sec,
            'alert':            self._alert_distracted(distracted_sec),
            'face_box':         {'x': int(x), 'y': int(y), 'w': int(w), 'h': int(h)},
            'timestamp':        now,
        }

    # ── Helpers ──────────────────────────────────────────────────────────────

    def _estimate_head_pose(self, gray, x, y, w, h) -> str:
        """
        Lightweight head-pose using face-region symmetry (no 3-D model needed).
        Returns one of: forward / slight_left / slight_right / left / right / unknown
        """
        try:
            # Use the horizontal centre of mass of edge energy in the face crop
            face_crop = gray[y:y+h, x:x+w]
            edges     = cv2.Sobel(face_crop, cv2.CV_64F, 1, 0, ksize=3)
            edges     = np.abs(edges)

            # Column-wise energy
            col_energy = edges.sum(axis=0)
            total      = col_energy.sum()
            if total == 0:
                return 'unknown'

            # Weighted centre of mass (normalised 0-1)
            cx = float(np.dot(np.arange(len(col_energy)), col_energy)) / total / len(col_energy)

            if   cx < 0.35: return 'right'          # face turned right (mirrored)
            elif cx < 0.43: return 'slight_right'
            elif cx < 0.57: return 'forward'
            elif cx < 0.65: return 'slight_left'
            else:           return 'left'
        except Exception:
            return 'unknown'

    def _update_score(self, raw: float) -> float:
        """Smooth the attention score over a rolling window of 10 frames."""
        self._score_history.append(raw)
        if len(self._score_history) > 10:
            self._score_history.pop(0)
        return round(float(np.mean(self._score_history)), 1)

    @staticmethod
    def _alert(away_sec: float) -> str | None:
        if away_sec > 30: return 'You have been away for over 30 seconds!'
        if away_sec > 10: return 'No face detected — are you still there?'
        return None

    @staticmethod
    def _alert_distracted(distracted_sec: float) -> str | None:
        if distracted_sec > 20: return 'You seem distracted — try to refocus!'
        if distracted_sec > 10: return 'Stay focused!'
        return None