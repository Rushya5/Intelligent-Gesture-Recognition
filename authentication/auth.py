# authentication/auth.py - Gesture-based secure authentication

import time
import cv2
import config


class GestureAuthenticator:
    """
    Locks the system at startup and requires the user to perform a predefined
    gesture sequence to unlock.

    Security factors used:
    1. Gesture sequence  — must match AUTH_GESTURE_SEQUENCE in order
    2. Timing pattern    — each gesture must be held for AUTH_HOLD_FRAMES
    3. Hand geometry     — basic sanity check (hand must be detected)

    The authenticator runs ONCE at startup. After successful authentication,
    is_authenticated returns True and the main loop proceeds.
    """

    def __init__(self):
        self._sequence = config.AUTH_GESTURE_SEQUENCE
        self._step: int = 0                     # Current position in sequence
        self._hold_count: int = 0               # Frames current gesture has been held
        self._start_time: float | None = None   # When authentication attempt began
        self._last_step_time: float = 0.0       # Time last step was completed

        self.is_authenticated: bool = False
        self.failed: bool = False               # True after timeout

        # Visual feedback
        self._status_msg: str = "LOCKED — Perform gesture sequence to unlock"
        self._msg_color = (0, 0, 255)           # Red = locked

        print(f"[Auth] Sequence: {self._sequence}")
        print(f"[Auth] System LOCKED. Perform gestures to unlock.")

    # ──────────────────────────────────────────────────────────────────────────
    # Public API
    # ──────────────────────────────────────────────────────────────────────────

    def update(self, gesture: str, hand_detected: bool) -> bool:
        """
        Process the current gesture and advance the authentication state machine.

        Args:
            gesture       : current recognised gesture string
            hand_detected : whether a hand is visible (geometry check)

        Returns:
            True if authentication just succeeded this frame.
        """
        if self.is_authenticated:
            return True

        # Start timer on first hand detection
        if hand_detected and self._start_time is None:
            self._start_time = time.time()
            print("[Auth] Timer started")

        # Check timeout
        if self._start_time is not None:
            elapsed = time.time() - self._start_time
            if elapsed > config.AUTH_TIMEOUT_SEC and not self.failed:
                self._fail("Timeout — press 'r' to retry")
                return False

        # Don't process anything once failed
        if self.failed:
            return False

        if not hand_detected:
            return False

        # Enforce minimum gap between steps
        now = time.time()
        if now - self._last_step_time < config.AUTH_INTER_GESTURE_GAP:
            return False

        expected = self._sequence[self._step]

        if gesture == expected:
            self._hold_count += 1
            remaining = config.AUTH_HOLD_FRAMES - self._hold_count
            self._status_msg = (
                f"Step {self._step + 1}/{len(self._sequence)}: "
                f"Hold '{expected}' ({remaining} frames left)"
            )
            self._msg_color = (0, 200, 255)

            if self._hold_count >= config.AUTH_HOLD_FRAMES:
                self._advance_step()
        else:
            # Wrong gesture — reset hold count but don't reset step
            if self._hold_count > 0:
                self._hold_count = 0
                self._status_msg = (
                    f"Step {self._step + 1}/{len(self._sequence)}: "
                    f"Need '{expected}'"
                )
                self._msg_color = (0, 100, 255)

        return self.is_authenticated

    def draw_overlay(self, frame):
        """Draw authentication status overlay on the frame."""
        h, w = frame.shape[:2]

        # Dark semi-transparent overlay when locked
        if not self.is_authenticated:
            overlay = frame.copy()
            cv2.rectangle(overlay, (0, 0), (w, 80), (0, 0, 0), -1)
            cv2.addWeighted(overlay, 0.6, frame, 0.4, 0, frame)

        # Status message
        cv2.putText(
            frame, self._status_msg,
            (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.65,
            self._msg_color, 2
        )

        # If failed, show retry instruction prominently
        if self.failed:
            cv2.putText(
                frame, "Press 'r' to retry authentication",
                (10, 55), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                (0, 200, 255), 2
            )
            return frame

        # Progress bar
        if not self.is_authenticated and self._sequence:
            bar_w = int((self._step / len(self._sequence)) * (w - 20))
            cv2.rectangle(frame, (10, 45), (10 + bar_w, 60), (0, 200, 100), -1)
            cv2.rectangle(frame, (10, 45), (w - 10, 60), (100, 100, 100), 1)

        # Hold progress indicator
        if self._hold_count > 0 and not self.is_authenticated:
            hold_frac = self._hold_count / config.AUTH_HOLD_FRAMES
            hold_w = int(hold_frac * (w - 20))
            cv2.rectangle(frame, (10, 62), (10 + hold_w, 72), (255, 200, 0), -1)

        # Timeout countdown
        if self._start_time is not None and not self.is_authenticated:
            remaining = max(0, config.AUTH_TIMEOUT_SEC - (time.time() - self._start_time))
            cv2.putText(
                frame, f"Time: {remaining:.1f}s",
                (w - 120, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                (200, 200, 200), 1
            )

        return frame

    def reset(self):
        """Reset authentication state (for re-authentication)."""
        self._step = 0
        self._hold_count = 0
        self._start_time = None
        self._last_step_time = 0.0
        self.is_authenticated = False
        self.failed = False
        self._status_msg = "LOCKED — Perform gesture sequence to unlock"
        self._msg_color = (0, 0, 255)
        print("[Auth] Reset")

    # ──────────────────────────────────────────────────────────────────────────
    # Private helpers
    # ──────────────────────────────────────────────────────────────────────────

    def _advance_step(self):
        """Move to the next step in the sequence."""
        self._step += 1
        self._hold_count = 0
        self._last_step_time = time.time()

        if self._step >= len(self._sequence):
            self._unlock()
        else:
            next_gesture = self._sequence[self._step]
            print(f"[Auth] Step {self._step}/{len(self._sequence)}: next = '{next_gesture}'")
            self._status_msg = (
                f"Step {self._step + 1}/{len(self._sequence)}: "
                f"Now show '{next_gesture}'"
            )
            self._msg_color = (0, 200, 255)

    def _unlock(self):
        """Authentication succeeded."""
        self.is_authenticated = True
        self._status_msg = "UNLOCKED"
        self._msg_color = (0, 255, 0)
        print("[Auth] ✓ Authentication SUCCESSFUL — system unlocked")

    def _fail(self, reason: str):
        """Authentication failed."""
        self.failed = True
        self._status_msg = f"FAILED: {reason}"
        self._msg_color = (0, 0, 255)
        print(f"[Auth] ✗ Authentication FAILED: {reason}")
