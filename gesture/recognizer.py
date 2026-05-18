# gesture/recognizer.py - Rule-based gesture recognition (no heavy ML models)

import time
import numpy as np
import config
from utils.smoothing import normalised_distance


# ─── MediaPipe landmark indices ───────────────────────────────────────────────
# Fingertip indices
THUMB_TIP   = 4
INDEX_TIP   = 8
MIDDLE_TIP  = 12
RING_TIP    = 16
PINKY_TIP   = 20

# Second-joint (PIP) indices — used to check if finger is extended
THUMB_IP    = 3
INDEX_PIP   = 6
MIDDLE_PIP  = 10
RING_PIP    = 14
PINKY_PIP   = 18

# MCP (knuckle) indices
INDEX_MCP   = 5
MIDDLE_MCP  = 9
RING_MCP    = 13
PINKY_MCP   = 17

# Wrist
WRIST       = 0


class GestureRecognizer:
    """
    Classifies hand gestures from MediaPipe landmarks using geometric rules.

    Recognised gestures:
        - open_hand   : all 5 fingers extended
        - fist        : all fingers curled
        - pointing    : only index finger extended
        - peace       : index + middle extended (V sign)
        - thumbs_up   : only thumb extended, hand upright
        - pinch       : thumb tip close to index tip
        - two_fingers : index + middle extended and close together (scroll mode)
        - swipe_left / swipe_right / swipe_up / swipe_down : directional swipes
    """

    def __init__(self):
        # Swipe tracking state
        self._swipe_start_pos: tuple | None = None
        self._swipe_start_time: float = 0.0
        self._last_swipe_time: float = 0.0
        self._SWIPE_COOLDOWN = 0.5          # Seconds between swipe registrations

        # Current and previous gesture for transition detection
        self.current_gesture: str = "none"
        self.previous_gesture: str = "none"

        print("[GestureRecognizer] Initialised (rule-based)")

    # ──────────────────────────────────────────────────────────────────────────
    # Public API
    # ──────────────────────────────────────────────────────────────────────────

    def recognise(self, landmarks: list, frame_w: int, frame_h: int) -> str:
        """
        Classify the current hand pose.

        Args:
            landmarks : list of (x_norm, y_norm, z_norm) from HandDetector
            frame_w, frame_h : frame dimensions for pixel-space swipe detection

        Returns:
            Gesture name string.
        """
        if not landmarks or len(landmarks) < 21:
            self.current_gesture = "none"
            return "none"

        fingers = self._fingers_extended(landmarks)
        gesture = self._classify_static(landmarks, fingers)

        # Check for swipe if pointing or open hand
        if gesture in ("pointing", "open_hand", "peace"):
            swipe = self._detect_swipe(landmarks, frame_w, frame_h)
            if swipe:
                gesture = swipe

        self.previous_gesture = self.current_gesture
        self.current_gesture = gesture
        return gesture

    def is_pinching(self, landmarks: list) -> bool:
        """Quick pinch check without full classification."""
        if not landmarks or len(landmarks) < 21:
            return False
        d = self._norm_dist(landmarks, THUMB_TIP, INDEX_TIP)
        return d < config.PINCH_THRESHOLD

    def is_two_finger_scroll(self, landmarks: list) -> bool:
        """True when index and middle are both up and close together."""
        if not landmarks or len(landmarks) < 21:
            return False
        fingers = self._fingers_extended(landmarks)
        if not (fingers[1] and fingers[2]):
            return False
        d = self._norm_dist(landmarks, INDEX_TIP, MIDDLE_TIP)
        return d < config.TWO_FINGER_SCROLL_THRESHOLD

    def get_scroll_direction(self, landmarks: list, prev_y: float) -> int:
        """
        Returns +1 (scroll down), -1 (scroll up), or 0 based on index finger
        vertical movement relative to previous position.
        """
        if not landmarks:
            return 0
        curr_y = landmarks[INDEX_TIP][1]
        dy = curr_y - prev_y
        if abs(dy) < 0.01:
            return 0
        return 1 if dy > 0 else -1

    # ──────────────────────────────────────────────────────────────────────────
    # Static gesture classification
    # ──────────────────────────────────────────────────────────────────────────

    def _classify_static(self, landmarks: list, fingers: list) -> str:
        """
        Map finger extension pattern to a gesture name.
        fingers = [thumb, index, middle, ring, pinky] booleans
        """
        thumb, index, middle, ring, pinky = fingers

        # Pinch: thumb and index tips very close
        if self._norm_dist(landmarks, THUMB_TIP, INDEX_TIP) < config.PINCH_THRESHOLD:
            return "pinch"

        # Fist: no fingers extended
        if not any(fingers):
            return "fist"

        # Four fingers vs open hand
        if index and middle and ring and pinky:
            thumb_dist = self._norm_dist(landmarks, THUMB_TIP, INDEX_MCP)
            # open_hand: thumb is genuinely spread away from the hand (dist > 0.35)
            # four_fingers: thumb is tucked or close to the palm (dist <= 0.35)
            if thumb_dist > 0.35:
                return "open_hand"
            return "four_fingers"

        # Pointing: only index up
        if index and not middle and not ring and not pinky:
            return "pointing"

        # Peace / V sign: index + middle up
        if index and middle and not ring and not pinky:
            return "peace"

        # Thumbs up: only thumb extended, all fingers curled
        if thumb and not index and not middle and not ring and not pinky:
            return "thumbs_up"

        # Three fingers: index + middle + ring
        if index and middle and ring and not pinky:
            return "three_fingers"

        return "unknown"

    # ──────────────────────────────────────────────────────────────────────────
    # Finger extension detection
    # ──────────────────────────────────────────────────────────────────────────

    def _fingers_extended(self, landmarks: list) -> list:
        """
        Return [thumb, index, middle, ring, pinky] booleans.

        Thumb: tip must be far from the index finger's MCP knuckle.
               When thumb is curled into a fist/pointing pose, the tip
               stays close to INDEX_MCP. When extended (thumbs_up or
               open hand), it moves far away.
               Threshold tuned to real MediaPipe coordinates.

        Other fingers: tip y < pip y (tip is higher on screen = extended).
        """
        extended = []

        def dist2d(a, b):
            return ((landmarks[a][0] - landmarks[b][0])**2 +
                    (landmarks[a][1] - landmarks[b][1])**2) ** 0.5

        # Thumb: extended when tip is far from index MCP knuckle
        # Curled thumb sits near INDEX_MCP; extended thumb moves away
        thumb_extended = dist2d(THUMB_TIP, INDEX_MCP) > 0.12
        extended.append(thumb_extended)

        # Other fingers: tip above pip = extended
        for tip, pip in [
            (INDEX_TIP,  INDEX_PIP),
            (MIDDLE_TIP, MIDDLE_PIP),
            (RING_TIP,   RING_PIP),
            (PINKY_TIP,  PINKY_PIP),
        ]:
            extended.append(landmarks[tip][1] < landmarks[pip][1])

        return extended

    # ──────────────────────────────────────────────────────────────────────────
    # Swipe detection
    # ──────────────────────────────────────────────────────────────────────────

    def _detect_swipe(self, landmarks: list, frame_w: int, frame_h: int) -> str | None:
        """
        Detect directional swipe by tracking index fingertip displacement over time.
        Returns swipe direction string or None.
        """
        now = time.time()

        # Cooldown between swipes
        if now - self._last_swipe_time < self._SWIPE_COOLDOWN:
            return None

        tip = landmarks[INDEX_TIP]
        curr_x = tip[0] * frame_w
        curr_y = tip[1] * frame_h

        if self._swipe_start_pos is None:
            self._swipe_start_pos = (curr_x, curr_y)
            self._swipe_start_time = now
            return None

        elapsed = now - self._swipe_start_time

        # Timeout: reset if gesture takes too long
        if elapsed > config.SWIPE_MAX_TIME_SEC:
            self._swipe_start_pos = (curr_x, curr_y)
            self._swipe_start_time = now
            return None

        dx = curr_x - self._swipe_start_pos[0]
        dy = curr_y - self._swipe_start_pos[1]
        dist = (dx ** 2 + dy ** 2) ** 0.5

        if dist < config.SWIPE_MIN_DISTANCE:
            return None

        # Determine dominant direction
        if abs(dx) > abs(dy):
            direction = "swipe_right" if dx > 0 else "swipe_left"
        else:
            direction = "swipe_down" if dy > 0 else "swipe_up"

        # Reset for next swipe
        self._swipe_start_pos = None
        self._last_swipe_time = now
        print(f"[GestureRecognizer] Swipe detected: {direction} (dist={dist:.1f}px, t={elapsed:.2f}s)")
        return direction

    # ──────────────────────────────────────────────────────────────────────────
    # Utility
    # ──────────────────────────────────────────────────────────────────────────

    def _norm_dist(self, landmarks: list, i: int, j: int) -> float:
        """Normalised Euclidean distance between landmark i and j."""
        lx = landmarks[i][0] - landmarks[j][0]
        ly = landmarks[i][1] - landmarks[j][1]
        return (lx ** 2 + ly ** 2) ** 0.5
