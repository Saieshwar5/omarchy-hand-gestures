"""Shared MediaPipe 2-hand landmark extraction & normalization (137 features/frame)."""

from pathlib import Path
import time
import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision

HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20),
    (0, 17),
]

FEATURE_DIM = 137


class HandTracker:
    def __init__(self, model_path: str | Path, num_hands: int = 2, min_conf: float = 0.5):
        base_options = mp_python.BaseOptions(model_asset_path=str(model_path))
        options = mp_vision.HandLandmarkerOptions(
            base_options=base_options,
            running_mode=mp_vision.RunningMode.VIDEO,
            num_hands=num_hands,
            min_hand_detection_confidence=min_conf,
            min_hand_presence_confidence=min_conf,
            min_tracking_confidence=min_conf,
        )
        self.landmarker = mp_vision.HandLandmarker.create_from_options(options)
        self._last_ts_ms = 0
        self._prev_left_wrist = None
        self._prev_right_wrist = None

    def reset_motion(self):
        self._prev_left_wrist = None
        self._prev_right_wrist = None

    def close(self):
        self.landmarker.close()

    def process(self, bgr_frame: np.ndarray):
        """Run MediaPipe on a BGR frame. Returns (features_137, raw_result, status_dict)."""
        rgb = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

        ts_ms = int(time.monotonic() * 1000)
        if ts_ms <= self._last_ts_ms:
            ts_ms = self._last_ts_ms + 1
        self._last_ts_ms = ts_ms

        result = self.landmarker.detect_for_video(mp_image, ts_ms)
        features, status = self._extract_features(result)
        return features, result, status

    def _extract_features(self, result):
        left_raw = None
        right_raw = None

        if result.hand_landmarks:
            for idx, lm_list in enumerate(result.hand_landmarks):
                pts = np.array([[lm.x, lm.y, lm.z] for lm in lm_list], dtype=np.float32)
                label = "Right"
                if result.handedness and idx < len(result.handedness) and result.handedness[idx]:
                    label = result.handedness[idx][0].category_name
                if label == "Left":
                    if left_raw is None:
                        left_raw = pts
                    elif right_raw is None:
                        right_raw = pts
                else:
                    if right_raw is None:
                        right_raw = pts
                    elif left_raw is None:
                        left_raw = pts

        left_norm, left_wrist, left_scale = self._normalize_hand(left_raw)
        right_norm, right_wrist, right_scale = self._normalize_hand(right_raw)

        # Wrist velocities normalized by hand scale (captures flicks, pulls, pushes)
        left_vel = np.zeros(3, dtype=np.float32)
        if left_wrist is not None:
            if self._prev_left_wrist is not None:
                left_vel = (left_wrist - self._prev_left_wrist) / left_scale
            self._prev_left_wrist = left_wrist
        else:
            self._prev_left_wrist = None

        right_vel = np.zeros(3, dtype=np.float32)
        if right_wrist is not None:
            if self._prev_right_wrist is not None:
                right_vel = (right_wrist - self._prev_right_wrist) / right_scale
            self._prev_right_wrist = right_wrist
        else:
            self._prev_right_wrist = None

        # Relative inter-hand vector (captures crossed wrists X, L-frame, pull apart, push together)
        inter_hand = np.zeros(3, dtype=np.float32)
        if left_wrist is not None and right_wrist is not None:
            avg_scale = max((left_scale + right_scale) * 0.5, 1e-4)
            inter_hand = (right_wrist - left_wrist) / avg_scale

        presence = np.array(
            [1.0 if left_raw is not None else 0.0, 1.0 if right_raw is not None else 0.0],
            dtype=np.float32,
        )

        feat = np.concatenate(
            [left_norm, right_norm, left_vel, right_vel, inter_hand, presence],
            axis=0,
        ).astype(np.float32)

        status = {
            "has_left": left_raw is not None,
            "has_right": right_raw is not None,
            "num_hands": int(left_raw is not None) + int(right_raw is not None),
        }
        return feat, status

    @staticmethod
    def _normalize_hand(pts: np.ndarray | None):
        if pts is None:
            return np.zeros(63, dtype=np.float32), None, 1.0
        wrist = pts[0].copy()
        centered = pts - wrist
        scale = float(np.linalg.norm(centered[9]))  # wrist -> middle MCP
        if scale < 1e-4:
            scale = 1e-4
        norm = (centered / scale).reshape(-1).astype(np.float32)
        return norm, wrist, scale


def draw_hands(frame: np.ndarray, result) -> None:
    """Draw clean green/cyan hand skeletons onto a BGR frame."""
    if not result.hand_landmarks:
        return
    h, w = frame.shape[:2]
    for idx, lm_list in enumerate(result.hand_landmarks):
        pts = [(int(lm.x * w), int(lm.y * h)) for lm in lm_list]
        color = (0, 230, 180) if idx == 0 else (255, 200, 0)
        for a, b in HAND_CONNECTIONS:
            cv2.line(frame, pts[a], pts[b], color, 2, cv2.LINE_AA)
        for x, y in pts:
            cv2.circle(frame, (x, y), 4, (255, 255, 255), -1, cv2.LINE_AA)
            cv2.circle(frame, (x, y), 4, color, 1, cv2.LINE_AA)
