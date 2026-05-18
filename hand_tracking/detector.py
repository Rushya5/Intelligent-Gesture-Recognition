# hand_tracking/detector.py - MediaPipe 0.10.x Tasks API hand landmark detection

import cv2
import numpy as np
import os
import mediapipe as mp
from mediapipe.tasks.python.vision import (
    HandLandmarker,
    HandLandmarkerOptions,
    HandLandmarksConnections,
    RunningMode,
)
from mediapipe.tasks.python.core.base_options import BaseOptions
import config

# Path to the .task model file (sits next to main.py)
_MODEL_PATH = os.path.join(os.path.dirname(__file__), "..", "hand_landmarker.task")


class HandDetector:
    """
    Wraps the MediaPipe 0.10.x HandLandmarker Tasks API.

    Uses VIDEO running mode so timestamps drive tracking continuity —
    this gives the same low-latency behaviour as the old Hands() API
    without needing a callback.

    Exposes:
        landmarks        : list of (x_norm, y_norm, z_norm) — 21 points
        raw_landmarks    : raw NormalizedLandmark list from the result
        bbox             : (x, y, w, h) in frame pixels
        hand_size_ratio  : bbox_width / frame_width  (for long-range scaling)
        hand_detected    : bool
    """

    def __init__(self):
        model_path = os.path.abspath(_MODEL_PATH)
        if not os.path.exists(model_path):
            raise FileNotFoundError(
                f"[HandDetector] Model not found at: {model_path}\n"
                "Run: curl -L -o hand_landmarker.task "
                "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
                "hand_landmarker/float16/1/hand_landmarker.task"
            )

        options = HandLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=model_path),
            running_mode=RunningMode.VIDEO,          # VIDEO = timestamp-based tracking
            num_hands=config.MAX_HANDS,
            min_hand_detection_confidence=config.DETECTION_CONFIDENCE,
            min_hand_presence_confidence=config.DETECTION_CONFIDENCE,
            min_tracking_confidence=config.TRACKING_CONFIDENCE,
        )
        self._detector = HandLandmarker.create_from_options(options)
        self._connections = HandLandmarksConnections.HAND_CONNECTIONS

        # CLAHE for low-light robustness
        self._clahe = cv2.createCLAHE(
            clipLimit=config.CLAHE_CLIP_LIMIT,
            tileGridSize=config.CLAHE_TILE_GRID,
        )

        # Monotonically increasing timestamp for VIDEO mode (milliseconds)
        self._timestamp_ms: int = 0

        # ROI state: (x, y, w, h) in frame pixels, None = full frame
        self._roi: tuple | None = None
        self._roi_miss_count: int = 0
        self._ROI_MISS_LIMIT = 5
        self._ROI_PADDING = 60

        # Public detection results
        self.landmarks: list | None = None
        self.raw_landmarks = None
        self.bbox: tuple | None = None
        self.hand_size_ratio: float = 0.0
        self.hand_detected: bool = False

        print(f"[HandDetector] Initialised — model: {model_path}")

    # ──────────────────────────────────────────────────────────────────────────
    # Public API
    # ──────────────────────────────────────────────────────────────────────────

    def process_frame(self, frame: np.ndarray) -> np.ndarray:
        """
        Run hand detection on `frame`.
        Updates self.landmarks, self.bbox, self.hand_detected, etc.
        Returns the (possibly annotated) frame.
        """
        h, w = frame.shape[:2]

        # 1. Low-light enhancement on full frame
        enhanced = self._enhance(frame) if config.ENABLE_LOW_LIGHT_ENHANCEMENT else frame

        # 2. Determine processing region (ROI or full frame)
        if self._roi is not None:
            rx, ry, rw, rh = self._roi
            # Clamp ROI to frame bounds
            rx = max(0, min(rx, w - 1))
            ry = max(0, min(ry, h - 1))
            rw = max(1, min(rw, w - rx))
            rh = max(1, min(rh, h - ry))
            roi_img = enhanced[ry:ry + rh, rx:rx + rw]
        else:
            rx, ry = 0, 0
            rw, rh = w, h
            roi_img = enhanced

        # 3. Convert ROI to MediaPipe Image (RGB)
        rgb = cv2.cvtColor(roi_img, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

        # 4. Increment timestamp (VIDEO mode requires strictly increasing values)
        self._timestamp_ms += 33   # ~30 FPS cadence

        # 5. Run detection
        result = self._detector.detect_for_video(mp_image, self._timestamp_ms)

        # 6. Parse results
        if result.hand_landmarks:
            self._roi_miss_count = 0
            hand_lms = result.hand_landmarks[0]   # First (only) hand

            # Convert normalised ROI coords → normalised full-frame coords
            lm_list = []
            xs, ys = [], []
            for lm in hand_lms:
                # lm.x, lm.y are normalised within the ROI crop
                abs_x = rx + lm.x * rw   # pixel x in full frame
                abs_y = ry + lm.y * rh   # pixel y in full frame
                lm_list.append((abs_x / w, abs_y / h, lm.z))
                xs.append(int(abs_x))
                ys.append(int(abs_y))

            self.landmarks = lm_list
            self.raw_landmarks = hand_lms

            # Bounding box in full-frame pixels
            x_min, x_max = min(xs), max(xs)
            y_min, y_max = min(ys), max(ys)
            bw = x_max - x_min
            bh = y_max - y_min
            self.bbox = (x_min, y_min, bw, bh)
            self.hand_size_ratio = bw / w
            self.hand_detected = True

            # Update ROI for next frame (with padding)
            pad = self._ROI_PADDING
            self._roi = (
                max(0, x_min - pad),
                max(0, y_min - pad),
                min(w, bw + 2 * pad),
                min(h, bh + 2 * pad),
            )

            # Draw debug overlays
            if config.DEBUG_MODE:
                self._draw_landmarks(frame, lm_list, w, h)

        else:
            self._roi_miss_count += 1
            self.hand_detected = False
            self.landmarks = None
            self.raw_landmarks = None
            self.bbox = None
            self.hand_size_ratio = 0.0

            if self._roi_miss_count >= self._ROI_MISS_LIMIT:
                self._roi = None

        return frame

    def get_landmark(self, index: int) -> tuple | None:
        """Return (x_norm, y_norm, z_norm) for landmark `index`, or None."""
        if self.landmarks and 0 <= index < len(self.landmarks):
            return self.landmarks[index]
        return None

    def get_landmark_px(self, index: int, frame_w: int, frame_h: int) -> tuple | None:
        """Return (x_px, y_px) for landmark `index` in pixel coordinates."""
        lm = self.get_landmark(index)
        if lm:
            return int(lm[0] * frame_w), int(lm[1] * frame_h)
        return None

    def release(self):
        """Clean up MediaPipe resources."""
        self._detector.close()
        print("[HandDetector] Released")

    # ──────────────────────────────────────────────────────────────────────────
    # Private helpers
    # ──────────────────────────────────────────────────────────────────────────

    def _enhance(self, frame: np.ndarray) -> np.ndarray:
        """Apply CLAHE histogram equalisation to the luminance channel."""
        try:
            lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
            l, a, b = cv2.split(lab)
            l_eq = self._clahe.apply(l)
            lab_eq = cv2.merge([l_eq, a, b])
            return cv2.cvtColor(lab_eq, cv2.COLOR_LAB2BGR)
        except Exception as e:
            print(f"[HandDetector] Enhancement error: {e}")
            return frame

    def _draw_landmarks(self, frame: np.ndarray, lm_list: list, fw: int, fh: int):
        """Draw skeleton connections and landmark dots on the full frame."""
        # Draw connections
        for conn in self._connections:
            s, e = conn.start, conn.end
            if s < len(lm_list) and e < len(lm_list):
                sx = int(lm_list[s][0] * fw)
                sy = int(lm_list[s][1] * fh)
                ex = int(lm_list[e][0] * fw)
                ey = int(lm_list[e][1] * fh)
                cv2.line(frame, (sx, sy), (ex, ey), (0, 200, 0), 1)

        # Draw landmark dots
        for lm in lm_list:
            px = int(lm[0] * fw)
            py = int(lm[1] * fh)
            cv2.circle(frame, (px, py), 4, (0, 0, 255), -1)

        # Draw bounding box
        if self.bbox:
            x, y, bw, bh = self.bbox
            cv2.rectangle(frame, (x, y), (x + bw, y + bh), (255, 100, 0), 1)
