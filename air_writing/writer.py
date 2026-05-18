# air_writing/writer.py - Air writing trajectory capture, OCR, and PPT type-in

import cv2
import numpy as np
import threading
import time
import config

try:
    import pytesseract
    _TESSERACT_AVAILABLE = True
except ImportError:
    _TESSERACT_AVAILABLE = False
    print("[AirWriter] WARNING: pytesseract not installed. OCR disabled.")


class AirWriter:
    """
    State machine:
        IDLE        → finger up  → RECORDING
        RECORDING   → finger down / idle timeout → OCR_PENDING
        OCR_PENDING → OCR thread done → IDLE  (on_text_ready callback fired)

    After OCR completes, calls on_text_ready(text) if set.
    The caller (DetectionThread) wires this to type the text into PowerPoint.
    """

    STATE_IDLE        = "idle"
    STATE_RECORDING   = "recording"
    STATE_OCR_PENDING = "ocr_pending"

    def __init__(self):
        self._points: list[tuple[int, int]] = []
        self._state: str = self.STATE_IDLE
        self._idle_frame_count: int = 0

        # OCR result
        self.last_ocr_text: str = ""
        self.ocr_running: bool  = False

        # ── Callback: set this to receive text after OCR ───────────────────
        # Signature: on_text_ready(text: str)
        self.on_text_ready = None

        # Canvas for OCR rendering
        cw, ch = config.AIR_CANVAS_SIZE
        self._canvas = np.zeros((ch, cw), dtype=np.uint8)

        print("[AirWriter] Initialised")

    # ──────────────────────────────────────────────────────────────────────────
    # Public API
    # ──────────────────────────────────────────────────────────────────────────

    def update(self, finger_up: bool, tip_x_norm: float, tip_y_norm: float,
               frame_w: int, frame_h: int):
        tip_px = (int(tip_x_norm * frame_w), int(tip_y_norm * frame_h))

        if self._state == self.STATE_IDLE:
            if finger_up:
                self._start_recording(tip_px)

        elif self._state == self.STATE_RECORDING:
            if finger_up:
                self._record_point(tip_px)
                self._idle_frame_count = 0
            else:
                self._idle_frame_count += 1
                if self._idle_frame_count >= config.AIR_WRITE_IDLE_FRAMES:
                    self._trigger_ocr()

        # STATE_OCR_PENDING: wait for thread

    def draw_overlay(self, frame: np.ndarray) -> np.ndarray:
        """Draw trajectory + status + OCR result onto frame."""
        # Draw trajectory
        for i in range(1, len(self._points)):
            cv2.line(frame, self._points[i - 1], self._points[i], (0, 255, 255), 2)

        state_color = {
            self.STATE_IDLE:        (180, 180, 180),
            self.STATE_RECORDING:   (0, 255, 100),
            self.STATE_OCR_PENDING: (0, 180, 255),
        }.get(self._state, (255, 255, 255))

        h = frame.shape[0]

        if self._points or self._state != self.STATE_IDLE:
            cv2.putText(frame, f"Air Write: {self._state.upper()}",
                        (10, h - 60),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, state_color, 1)

        if self.last_ocr_text:
            cv2.putText(frame, f"Typed: {self.last_ocr_text}",
                        (10, h - 35),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 100), 2)

        return frame

    def clear(self):
        self._points.clear()
        self._state = self.STATE_IDLE
        self._idle_frame_count = 0
        self.last_ocr_text = ""
        self._canvas[:] = 0
        print("[AirWriter] Cleared")

    @property
    def is_recording(self) -> bool:
        return self._state == self.STATE_RECORDING

    # ──────────────────────────────────────────────────────────────────────────
    # Private helpers
    # ──────────────────────────────────────────────────────────────────────────

    def _start_recording(self, tip_px):
        self._points.clear()
        self._canvas[:] = 0
        self._state = self.STATE_RECORDING
        self._idle_frame_count = 0
        self._points.append(tip_px)
        print("[AirWriter] Recording started")

    def _record_point(self, tip_px):
        if len(self._points) >= config.AIR_WRITE_MAX_POINTS:
            keep = config.AIR_WRITE_MAX_POINTS * 3 // 4
            self._points = self._points[-keep:]
        self._points.append(tip_px)

    def _trigger_ocr(self):
        if len(self._points) < config.AIR_WRITE_MIN_POINTS:
            print("[AirWriter] Too few points — discarding")
            self._state = self.STATE_IDLE
            return

        self._state = self.STATE_OCR_PENDING
        self.ocr_running = True
        print(f"[AirWriter] Triggering OCR on {len(self._points)} points")

        points_snapshot = list(self._points)
        threading.Thread(
            target=self._run_ocr,
            args=(points_snapshot,),
            daemon=True,
        ).start()

    def _run_ocr(self, points: list):
        try:
            img = self._render_to_canvas(points)
            if _TESSERACT_AVAILABLE:
                cfg = (
                    r"--oem 3 --psm 7 "
                    r"-c tessedit_char_whitelist="
                    r"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz"
                    r"0123456789 .,!?-"
                )
                text = pytesseract.image_to_string(img, config=cfg).strip()
                self.last_ocr_text = text if text else ""
            else:
                self.last_ocr_text = ""

            print(f"[AirWriter] OCR result: '{self.last_ocr_text}'")

            # Fire callback so caller can type text into PPT
            if self.last_ocr_text and self.on_text_ready:
                self.on_text_ready(self.last_ocr_text)

        except Exception as e:
            print(f"[AirWriter] OCR error: {e}")
            self.last_ocr_text = ""
        finally:
            self.ocr_running = False
            self._state = self.STATE_IDLE

    def _render_to_canvas(self, points: list) -> np.ndarray:
        cw, ch = config.AIR_CANVAS_SIZE
        canvas = np.ones((ch, cw), dtype=np.uint8) * 255   # white bg

        if len(points) < 2:
            return canvas

        xs = [p[0] for p in points]
        ys = [p[1] for p in points]
        x_min, x_max = min(xs), max(xs)
        y_min, y_max = min(ys), max(ys)

        span_x = max(x_max - x_min, 1)
        span_y = max(y_max - y_min, 1)

        pad = 20
        scale = min((cw - 2 * pad) / span_x, (ch - 2 * pad) / span_y)

        scaled = [
            (int(pad + (p[0] - x_min) * scale),
             int(pad + (p[1] - y_min) * scale))
            for p in points
        ]

        for i in range(1, len(scaled)):
            cv2.line(canvas, scaled[i - 1], scaled[i], 0, 3)

        canvas = cv2.GaussianBlur(canvas, (3, 3), 0)
        return canvas
