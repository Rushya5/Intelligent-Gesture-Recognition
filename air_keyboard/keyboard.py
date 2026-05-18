# air_keyboard/keyboard.py - Virtual air keyboard (dwell-to-press)
#
# INTERACTION MODEL (simple):
#   - Point your index finger at a key
#   - Hold it there for AIR_KB_DWELL_SEC seconds → key fires automatically
#   - A progress bar fills up on the key so you know when it will fire
#   - No tap gesture needed — just hover and wait
#
# FINGER MAPPING:
#   - Index fingertip (normalised 0-1) is mapped directly onto the keyboard
#     canvas, which is shown in a separate window at the bottom of the screen.
#   - The keyboard canvas covers the full screen width so the mapping is
#     natural: move your hand left/right/up/down to reach keys.
#
# ACTIVATION:
#   - Hold three_fingers for AIR_KB_ACTIVATE_FRAMES to toggle on/off
#   - Or set .active = True/False directly (auto-activate in PPT)
#
# MAIN THREAD RULE (macOS):
#   - update()  → called from DetectionThread, NO cv2 GUI calls
#   - tick()    → called from main loop, does all cv2.imshow / window mgmt

import time
import cv2
import numpy as np
import pyautogui
import config

# ─── Landmark indices ─────────────────────────────────────────────────────────
INDEX_TIP = 8
INDEX_PIP = 6

# ─── Layout ───────────────────────────────────────────────────────────────────
_ROWS = [
    ["1", "2", "3", "4", "5", "6", "7", "8", "9", "0", "⌫"],
    ["Q", "W", "E", "R", "T", "Y", "U", "I", "O", "P"],
    ["A", "S", "D", "F", "G", "H", "J", "K", "L", "↵"],
    ["Z", "X", "C", "V", "B", "N", "M", ",", ".", "⇧"],
    ["SPACE"],
]

# ─── Sizing ───────────────────────────────────────────────────────────────────
_KEY_H      = 70       # taller keys — easier to target
_KEY_GAP    = 8
_KB_PADDING = 16
_FONT       = cv2.FONT_HERSHEY_SIMPLEX

# ─── Colours (BGR) ────────────────────────────────────────────────────────────
_BG          = ( 18,  18,  18)
_KEY_BG      = ( 55,  55,  55)
_KEY_FG      = (230, 230, 230)
_KEY_BORDER  = ( 90,  90,  90)
_HOVER_BG    = ( 30,  90, 180)   # blue when hovering
_DWELL_BAR   = (  0, 210, 255)   # yellow-ish dwell progress
_PRESS_BG    = ( 40, 200,  60)   # green flash on press
_PRESS_FG    = ( 10,  10,  10)
_SHIFT_BG    = (  0, 140, 255)
_CURSOR_COL  = (  0, 255, 255)   # fingertip dot

_WIN_TITLE         = "Air Keyboard"
_PRESS_DISPLAY_SEC = 0.35
_DWELL_SEC         = getattr(config, "AIR_KB_DWELL_SEC", 0.8)   # seconds to press


class AirKeyboard:
    """
    Dwell-based virtual keyboard.
    Hover your index finger over a key for _DWELL_SEC to press it.
    """

    def __init__(self):
        self._active: bool = False
        self._shifted: bool = False

        # Dwell state
        self._hovered_key: str | None = None
        self._dwell_key:   str | None = None   # key currently being dwelled on
        self._dwell_start: float = 0.0
        self._dwell_progress: float = 0.0      # 0.0 – 1.0

        # Cooldown after a press so the same key doesn't re-fire immediately
        self._last_press: dict[str, float] = {}
        self._KEY_COOLDOWN = getattr(config, "AIR_KB_KEY_COOLDOWN", 0.6)

        # Activation
        self._activate_count: int = 0
        self._ACTIVATE_FRAMES = getattr(config, "AIR_KB_ACTIVATE_FRAMES", 20)

        # Feedback
        self._last_pressed: str | None = None
        self._last_pressed_time: float = 0.0

        # Finger cursor position on canvas (for drawing)
        self._cursor_cx: int = -1
        self._cursor_cy: int = -1

        # Main-thread flags
        self._wants_open:  bool = False
        self._wants_close: bool = False
        self._window_open: bool = False

        self._screen_w, self._screen_h = pyautogui.size()

        # Build layout
        self._key_rects: list[dict] = []
        self._canvas_w: int = 0
        self._canvas_h: int = 0
        self._build_layout()

        print("[AirKeyboard] Initialised (dwell mode)")

    # ── active property ───────────────────────────────────────────────────────

    @property
    def active(self) -> bool:
        return self._active

    @active.setter
    def active(self, value: bool):
        if value == self._active:
            return
        self._active = value
        if value:
            self._wants_open = True
            print("[AirKeyboard] ON")
        else:
            self._wants_close = True
            self._reset_state()
            print("[AirKeyboard] OFF")

    # ── Detection thread ──────────────────────────────────────────────────────

    def update(
        self,
        gesture: str,
        landmarks: list | None,
        frame_w: int,
        frame_h: int,
    ) -> str | None:
        """Pure logic — no cv2 GUI. Returns pressed key or None."""

        # Toggle via three_fingers
        if gesture == "three_fingers":
            self._activate_count += 1
            if self._activate_count >= self._ACTIVATE_FRAMES:
                self._activate_count = 0
                self.active = not self._active
        else:
            self._activate_count = 0

        if not self._active or not landmarks or len(landmarks) < 21:
            self._cursor_cx = -1
            self._cursor_cy = -1
            return None

        # ── Map index fingertip (normalised) → keyboard canvas coords ─────
        # The keyboard canvas is placed at the bottom-centre of the screen.
        # We map the finger's normalised position directly onto the canvas
        # so the full hand range covers the full keyboard.
        tip_nx = landmarks[INDEX_TIP][0]   # 0.0 (left) – 1.0 (right)
        tip_ny = landmarks[INDEX_TIP][1]   # 0.0 (top)  – 1.0 (bottom)

        # Map to canvas pixel coords
        cx = int(tip_nx * self._canvas_w)
        cy = int(tip_ny * self._canvas_h)
        self._cursor_cx = cx
        self._cursor_cy = cy

        # ── Hover detection ───────────────────────────────────────────────
        hovered = None
        for kr in self._key_rects:
            if (kr["x"] <= cx <= kr["x"] + kr["w"]
                    and kr["y"] <= cy <= kr["y"] + kr["h"]):
                hovered = kr["label"]
                break
        self._hovered_key = hovered

        # ── Dwell logic ───────────────────────────────────────────────────
        now = time.time()
        pressed_key = None

        if hovered is None:
            # Not over any key — reset dwell
            self._dwell_key = None
            self._dwell_start = 0.0
            self._dwell_progress = 0.0

        elif hovered != self._dwell_key:
            # Moved to a new key — restart dwell
            self._dwell_key = hovered
            self._dwell_start = now
            self._dwell_progress = 0.0

        else:
            # Still on the same key — accumulate dwell
            elapsed = now - self._dwell_start
            self._dwell_progress = min(elapsed / _DWELL_SEC, 1.0)

            if (self._dwell_progress >= 1.0
                    and now - self._last_press.get(hovered, 0.0) >= self._KEY_COOLDOWN):
                # Fire the key
                self._last_press[hovered] = now
                pressed_key = hovered
                self._last_pressed = hovered
                self._last_pressed_time = now
                self._press_key(hovered)
                # Reset dwell so it doesn't re-fire immediately
                self._dwell_start = now + self._KEY_COOLDOWN
                self._dwell_progress = 0.0

        return pressed_key

    # ── Main thread ───────────────────────────────────────────────────────────

    def tick(self):
        """Call from main loop every frame — handles all cv2 GUI."""
        if self._wants_open:
            self._wants_open = False
            cv2.namedWindow(_WIN_TITLE, cv2.WINDOW_NORMAL)
            cv2.resizeWindow(_WIN_TITLE, self._canvas_w, self._canvas_h)
            wx = (self._screen_w - self._canvas_w) // 2
            wy = self._screen_h - self._canvas_h - 40
            cv2.moveWindow(_WIN_TITLE, wx, wy)
            self._window_open = True

        if self._wants_close:
            self._wants_close = False
            if self._window_open:
                cv2.destroyWindow(_WIN_TITLE)
                self._window_open = False

        if self._window_open and self._active:
            cv2.imshow(_WIN_TITLE, self._render())
            cv2.waitKey(1)

    def draw_overlay(self, frame: np.ndarray) -> np.ndarray:
        """Minimal status on camera frame."""
        if self._active:
            cv2.putText(frame, "Air Keyboard: ON  (hover to type)",
                        (10, 20), _FONT, 0.5, (0, 255, 100), 1)
        else:
            cv2.putText(frame, "Air Keyboard: OFF  (3 fingers to activate)",
                        (10, 20), _FONT, 0.5, (80, 80, 80), 1)
        return frame

    def reset(self):
        self.active = False

    # ── Rendering ─────────────────────────────────────────────────────────────

    def _render(self) -> np.ndarray:
        img = np.full((self._canvas_h, self._canvas_w, 3), _BG, dtype=np.uint8)
        now = time.time()

        for kr in self._key_rects:
            kx, ky, kw, kh = kr["x"], kr["y"], kr["w"], kr["h"]
            label = kr["label"]
            display = self._display_label(label)

            recently_pressed = (
                label == self._last_pressed
                and now - self._last_pressed_time < _PRESS_DISPLAY_SEC
            )
            is_hovered  = label == self._hovered_key
            is_dwelling = label == self._dwell_key and self._dwell_progress > 0

            if recently_pressed:
                bg, fg = _PRESS_BG, _PRESS_FG
            elif is_hovered:
                bg, fg = _HOVER_BG, (255, 255, 255)
            elif label == "⇧" and self._shifted:
                bg, fg = _SHIFT_BG, (255, 255, 255)
            else:
                bg, fg = _KEY_BG, _KEY_FG

            # Key fill
            cv2.rectangle(img, (kx, ky), (kx + kw, ky + kh), bg, -1)

            # Dwell progress bar at bottom of key
            if is_dwelling and not recently_pressed:
                bar_w = int(kw * self._dwell_progress)
                cv2.rectangle(img,
                              (kx, ky + kh - 6),
                              (kx + bar_w, ky + kh),
                              _DWELL_BAR, -1)

            # Border
            cv2.rectangle(img, (kx, ky), (kx + kw, ky + kh), _KEY_BORDER, 1)

            # Label
            font_scale = 0.65 if len(display) == 1 else 0.45
            (tw, th), _ = cv2.getTextSize(display, _FONT, font_scale, 2)
            tx = kx + (kw - tw) // 2
            ty = ky + (kh + th) // 2
            cv2.putText(img, display, (tx, ty), _FONT, font_scale, fg, 2)

        # Shift indicator
        if self._shifted:
            cv2.putText(img, "SHIFT ON",
                        (self._canvas_w - 100, 20),
                        _FONT, 0.5, _SHIFT_BG, 1)

        # Fingertip cursor dot
        if 0 <= self._cursor_cx < self._canvas_w and 0 <= self._cursor_cy < self._canvas_h:
            cv2.circle(img, (self._cursor_cx, self._cursor_cy), 10, _CURSOR_COL, -1)
            cv2.circle(img, (self._cursor_cx, self._cursor_cy), 10, (255, 255, 255), 1)

        # Last pressed feedback
        if self._last_pressed and now - self._last_pressed_time < _PRESS_DISPLAY_SEC + 0.3:
            display = self._display_label(self._last_pressed)
            cv2.putText(img, f"Typed: {display}",
                        (10, self._canvas_h - 10),
                        _FONT, 0.6, _PRESS_BG, 2)

        return img

    # ── Layout ────────────────────────────────────────────────────────────────

    def _build_layout(self):
        widest = max(len(r) for r in _ROWS if r != ["SPACE"])
        key_w = 72   # wider keys
        canvas_w = 2 * _KB_PADDING + widest * key_w + (widest - 1) * _KEY_GAP
        canvas_h = (2 * _KB_PADDING
                    + len(_ROWS) * _KEY_H
                    + (len(_ROWS) - 1) * _KEY_GAP)
        self._canvas_w = canvas_w
        self._canvas_h = canvas_h

        for row_idx, row in enumerate(_ROWS):
            n = len(row)
            row_y = _KB_PADDING + row_idx * (_KEY_H + _KEY_GAP)
            if row == ["SPACE"]:
                usable = canvas_w - 2 * _KB_PADDING
                self._key_rects.append({
                    "label": "SPACE",
                    "x": _KB_PADDING, "y": row_y,
                    "w": usable,      "h": _KEY_H,
                })
            else:
                kw = (canvas_w - 2 * _KB_PADDING - (n - 1) * _KEY_GAP) // n
                for col_idx, label in enumerate(row):
                    kx = _KB_PADDING + col_idx * (kw + _KEY_GAP)
                    self._key_rects.append({
                        "label": label,
                        "x": kx,  "y": row_y,
                        "w": kw,  "h": _KEY_H,
                    })

    # ── Helpers ───────────────────────────────────────────────────────────────

    def _display_label(self, label: str) -> str:
        special = {"⌫": "DEL", "↵": "ENT", "⇧": "SHF", "SPACE": "SPACE"}
        if label in special:
            return special[label]
        return label.upper() if self._shifted else label.lower()

    def _reset_state(self):
        self._shifted = False
        self._hovered_key = None
        self._dwell_key = None
        self._dwell_start = 0.0
        self._dwell_progress = 0.0
        self._last_press.clear()
        self._last_pressed = None
        self._activate_count = 0
        self._cursor_cx = -1
        self._cursor_cy = -1

    def _press_key(self, label: str):
        print(f"[AirKeyboard] '{label}'")
        if label == "⌫":
            pyautogui.press("backspace")
        elif label == "↵":
            pyautogui.press("enter")
        elif label == "⇧":
            self._shifted = not self._shifted
            print(f"[AirKeyboard] Shift {'ON' if self._shifted else 'OFF'}")
        elif label == "SPACE":
            pyautogui.press("space")
        else:
            char = label.upper() if self._shifted else label.lower()
            pyautogui.typewrite(char, interval=0)
            if self._shifted:
                self._shifted = False
