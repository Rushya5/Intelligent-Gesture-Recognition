# mouse/controller.py - Virtual mouse control with smoothing and long-range scaling

import time
import pyautogui
import config
from utils.smoothing import ExponentialSmoother, DeadZoneFilter, map_coordinates

# Disable PyAutoGUI's built-in fail-safe pause for low latency
pyautogui.PAUSE = 0
pyautogui.FAILSAFE = True           # Keep fail-safe: move mouse to corner to abort


class MouseController:
    """
    Translates hand landmark positions into smooth mouse actions.

    Features:
    - Exponential smoothing to eliminate jitter
    - Dead-zone filter to suppress micro-tremors
    - Long-range scaling: amplifies cursor movement when hand is far away
    - Click cooldown to prevent accidental double-clicks
    - Scroll support via PyAutoGUI
    """

    def __init__(self):
        self._screen_w, self._screen_h = pyautogui.size()
        self._smoother = ExponentialSmoother(config.SMOOTHING_FACTOR)
        self._dead_zone = DeadZoneFilter(config.DEAD_ZONE_PIXELS)

        self._last_click_time: float = 0.0
        self._last_scroll_time: float = 0.0
        self._SCROLL_COOLDOWN = 0.08        # Seconds between scroll events

        # Track whether we are currently in a "click held" state
        self._mouse_down: bool = False

        # Previous cursor position for delta-based scroll
        self._prev_scroll_y: float | None = None

        print(f"[MouseController] Screen: {self._screen_w}x{self._screen_h}")

    # ──────────────────────────────────────────────────────────────────────────
    # Cursor movement
    # ──────────────────────────────────────────────────────────────────────────

    def move(
        self,
        norm_x: float,
        norm_y: float,
        frame_w: int,
        frame_h: int,
        scale: float = 1.0,
    ):
        """
        Move the cursor to the position indicated by normalised hand coordinates.

        Precision zones: when cursor is near the top of the screen (macOS
        title bar / traffic lights) or screen edges, speed is reduced by 60%
        so small buttons like minimise/close are easy to hit.
        """
        # Map to screen coordinates with optional long-range scaling
        raw_x, raw_y = map_coordinates(
            norm_x, norm_y,
            frame_w, frame_h,
            self._screen_w, self._screen_h,
            scale=scale * config.CURSOR_SPEED_MULTIPLIER,
        )

        # ── Precision zone detection ────────────────────────────────────────
        # Slow down near top 80px (title bar / traffic lights) and
        # near any screen edge (within 120px) where UI controls cluster.
        current_x, current_y = pyautogui.position()
        near_top   = current_y < 80
        near_edge  = (current_x < 120 or current_x > self._screen_w - 120
                      or current_y > self._screen_h - 120)

        if near_top or near_edge:
            # Blend toward current position more strongly = slower movement
            precision_factor = 0.06   # very slow and steady
        else:
            precision_factor = None   # use default from config

        # Apply dead-zone filter first
        dz_x, dz_y = self._dead_zone.filter(raw_x, raw_y)

        # Apply exponential smoothing (override factor in precision zone)
        if precision_factor is not None:
            old_factor = self._smoother.factor
            self._smoother.factor = precision_factor
            sx, sy = self._smoother.smooth(dz_x, dz_y)
            self._smoother.factor = old_factor
        else:
            sx, sy = self._smoother.smooth(dz_x, dz_y)

        pyautogui.moveTo(int(sx), int(sy))

    def reset_smoothing(self):
        """
        Call when hand re-enters frame.
        Seeds the smoother at the CURRENT cursor position so the cursor
        stays where it is and glides toward the finger — no jump.
        """
        cx, cy = pyautogui.position()
        # Pre-load smoother with current cursor position
        self._smoother._prev_x = float(cx)
        self._smoother._prev_y = float(cy)
        # Pre-load dead zone at same position
        self._dead_zone._locked_x = float(cx)
        self._dead_zone._locked_y = float(cy)
        self._prev_scroll_y = None

    # ──────────────────────────────────────────────────────────────────────────
    # Click actions
    # ──────────────────────────────────────────────────────────────────────────

    def left_click(self):
        """Single left click — native Quartz on macOS for reliability."""
        now = time.time()
        if now - self._last_click_time < config.CLICK_COOLDOWN_SEC:
            return
        try:
            from utils.mac_drag import click as mac_click
            x, y = pyautogui.position()
            mac_click(x, y)
        except Exception:
            pyautogui.click()
        self._last_click_time = now
        print("[MouseController] Left click")

    def right_click(self):
        """Single right click with cooldown guard."""
        now = time.time()
        if now - self._last_click_time < config.CLICK_COOLDOWN_SEC:
            return
        pyautogui.rightClick()
        self._last_click_time = now
        print("[MouseController] Right click")

    def double_click(self):
        """Double click with cooldown guard."""
        now = time.time()
        if now - self._last_click_time < config.CLICK_COOLDOWN_SEC:
            return
        pyautogui.doubleClick()
        self._last_click_time = now
        print("[MouseController] Double click")

    def mouse_down(self):
        """Press and hold left mouse button."""
        if not self._mouse_down:
            pyautogui.mouseDown()
            self._mouse_down = True

    def mouse_up(self):
        """Release left mouse button."""
        if self._mouse_down:
            pyautogui.mouseUp()
            self._mouse_down = False

    # ──────────────────────────────────────────────────────────────────────────
    # Scroll actions
    # ──────────────────────────────────────────────────────────────────────────

    def scroll(self, direction: int):
        """
        Scroll the active window.

        Args:
            direction: +1 = scroll up, -1 = scroll down
        """
        now = time.time()
        if now - self._last_scroll_time < self._SCROLL_COOLDOWN:
            return
        clicks = config.SCROLL_SENSITIVITY * direction
        pyautogui.scroll(clicks)
        self._last_scroll_time = now

    def scroll_from_finger_movement(self, curr_y_norm: float):
        """
        Derive scroll direction from vertical finger movement.
        Call each frame while in two-finger scroll mode.
        """
        if self._prev_scroll_y is None:
            self._prev_scroll_y = curr_y_norm
            return

        dy = curr_y_norm - self._prev_scroll_y
        self._prev_scroll_y = curr_y_norm

        if abs(dy) < 0.008:          # Ignore tiny movements
            return

        direction = -1 if dy < 0 else 1   # Finger up → scroll up
        self.scroll(direction)

    # ──────────────────────────────────────────────────────────────────────────
    # Long-range scale computation
    # ──────────────────────────────────────────────────────────────────────────

    @staticmethod
    def compute_scale(hand_size_ratio: float) -> float:
        """
        Compute cursor amplification scale based on hand bounding-box size.

        When the hand is far (small bbox), scale > 1 so small movements still
        cover the full screen. When close, scale ≈ 1.

        Args:
            hand_size_ratio: bbox_width / frame_width (0.0 – 1.0)

        Returns:
            Scale factor in [NEAR_SCALE, FAR_SCALE]
        """
        if hand_size_ratio <= 0:
            return config.FAR_SCALE

        # Linear interpolation between near and far scale
        ratio = (hand_size_ratio - config.FAR_HAND_RATIO) / (
            config.NEAR_HAND_RATIO - config.FAR_HAND_RATIO
        )
        ratio = max(0.0, min(1.0, ratio))   # Clamp to [0, 1]
        scale = config.FAR_SCALE + ratio * (config.NEAR_SCALE - config.FAR_SCALE)
        return scale
