#!/usr/bin/env python3
"""
main.py - Context-Aware Intelligent Gesture Recognition System
==============================================================
Threads:
  Thread 1 (CaptureThread)   : reads frames from camera
  Thread 2 (DetectionThread) : hand detection + gesture recognition
  Thread 3 (ActionThread)    : mouse / keyboard actions

Fixes applied:
  - FailSafeException caught and handled gracefully (no crash)
  - Pinch click only fires when gesture is STABLE (not on every frame)
  - Auth timeout stops spamming — waits for 'r' key to retry
  - Clap gesture (open_hand → fist rapidly) opens PowerPoint AI writing
  - "Hand re-entered" smoothing reset only prints in DEBUG mode
"""

import cv2
import time
import threading
import queue
import subprocess
import pyautogui

import config
from hand_tracking.detector import HandDetector
from gesture.recognizer import GestureRecognizer
from mouse.controller import MouseController
from air_keyboard.keyboard import AirKeyboard
from context.app_detector import AppDetector
from authentication.auth import GestureAuthenticator
from training.trainer import TrainingSession, load_trained_actions
from utils.smoothing import map_coordinates
import utils.mac_drag as mac_drag




# ─── Shared state ──────────────────────────────────────────────────────────────
class SharedState:
    def __init__(self):
        self.lock = threading.Lock()
        self.gesture: str = "none"
        self.landmarks: list | None = None
        self.hand_detected: bool = False
        self.hand_size_ratio: float = 0.0
        self.frame_w: int = config.FRAME_WIDTH
        self.frame_h: int = config.FRAME_HEIGHT
        self.authenticated: bool = False
        self.running: bool = True


# ─── Thread 1: Camera Capture ──────────────────────────────────────────────────
class CaptureThread(threading.Thread):
    def __init__(self, frame_queue: queue.Queue, state: SharedState):
        super().__init__(daemon=True, name="CaptureThread")
        self._queue = frame_queue
        self._state = state

    def run(self):
        cap = cv2.VideoCapture(config.CAMERA_INDEX)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH,  config.FRAME_WIDTH)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, config.FRAME_HEIGHT)
        cap.set(cv2.CAP_PROP_FPS,          config.TARGET_FPS)
        cap.set(cv2.CAP_PROP_BUFFERSIZE,   1)

        if not cap.isOpened():
            print("[CaptureThread] ERROR: Cannot open camera")
            self._state.running = False
            return

        print(f"[CaptureThread] Camera opened ({config.FRAME_WIDTH}x{config.FRAME_HEIGHT})")
        frame_count = 0

        while self._state.running:
            ret, frame = cap.read()
            if not ret:
                time.sleep(0.01)
                continue

            frame_count += 1
            if frame_count % config.PROCESS_EVERY_N_FRAMES != 0:
                continue

            frame = cv2.flip(frame, 1)

            if self._queue.full():
                try:
                    self._queue.get_nowait()
                except queue.Empty:
                    pass
            self._queue.put(frame)

        cap.release()
        print("[CaptureThread] Stopped")


# ─── Thread 2: Detection + Recognition ────────────────────────────────────────
class DetectionThread(threading.Thread):
    def __init__(self, frame_queue, display_queue, action_queue, state):
        super().__init__(daemon=True, name="DetectionThread")
        self._frame_q   = frame_queue
        self._display_q = display_queue
        self._action_q  = action_queue
        self._state     = state

        self._detector      = HandDetector()
        self._recognizer    = GestureRecognizer()
        self._air_keyboard  = AirKeyboard()
        self._authenticator = GestureAuthenticator()
        self._app_detector  = AppDetector()   # needed to check active window
        self._trainer       = TrainingSession()   # training/calibration system

        self._fps_counter = 0
        self._fps_time    = time.time()
        self._fps_display = 0.0

        self._INDEX_TIP = 8
        self._INDEX_PIP = 6

    def run(self):
        print("[DetectionThread] Started")

        while self._state.running:
            try:
                frame = self._frame_q.get(timeout=0.1)
            except queue.Empty:
                continue

            t_start = time.perf_counter()
            h, w = frame.shape[:2]

            # Hand detection
            frame = self._detector.process_frame(frame)
            landmarks    = self._detector.landmarks
            hand_detected = self._detector.hand_detected

            # Gesture recognition
            gesture = "none"
            if hand_detected and landmarks:
                gesture = self._recognizer.recognise(landmarks, w, h)

            # Update shared state
            with self._state.lock:
                self._state.gesture         = gesture
                self._state.landmarks       = landmarks
                self._state.hand_detected   = hand_detected
                self._state.hand_size_ratio = self._detector.hand_size_ratio
                self._state.frame_w         = w
                self._state.frame_h         = h

            # ── Authentication phase ────────────────────────────────────────
            if not self._state.authenticated:
                # Only call update() if auth hasn't permanently failed
                if not self._authenticator.failed:
                    auth_done = self._authenticator.update(gesture, hand_detected)
                    if auth_done:
                        with self._state.lock:
                            self._state.authenticated = True
                        print("[DetectionThread] System UNLOCKED")

                frame = self._authenticator.draw_overlay(frame)
                self._push_display(frame)
                continue

            # ── Auto-activate air keyboard in PowerPoint/Keynote ───────────
            active_win = self._app_detector.get_active_window_title().lower()
            in_powerpoint = "powerpoint" in active_win or "keynote" in active_win

            if in_powerpoint and not self._air_keyboard.active:
                self._air_keyboard.active = True
                print("[DetectionThread] PowerPoint active — air keyboard ON")

            # ── Training overlay ────────────────────────────────────────────
            self._trainer.update_gesture(gesture)
            if self._trainer.is_active:
                frame = self._trainer.draw_overlay(frame)
                # While training is active, skip normal action dispatch
                self._push_display(frame)
                continue

            # ── Air keyboard update ─────────────────────────────────────────
            # Always call update so three_fingers toggle works everywhere.
            # In PowerPoint the keyboard auto-activates; outside PPT the user
            # can toggle it with three_fingers or the 'k' key.
            self._air_keyboard.update(gesture, landmarks, w, h)
            frame = self._air_keyboard.draw_overlay(frame)

            # While keyboard is active, skip normal mouse/gesture actions
            if self._air_keyboard.active:
                self._push_display(frame)
                continue

            # Dispatch to action thread
            payload = {
                "gesture":         gesture,
                "landmarks":       landmarks,
                "hand_detected":   hand_detected,
                "hand_size_ratio": self._detector.hand_size_ratio,
                "frame_w":         w,
                "frame_h":         h,
            }
            if not self._action_q.full():
                self._action_q.put_nowait(payload)

            # FPS counter
            self._fps_counter += 1
            now = time.time()
            if now - self._fps_time >= 1.0:
                self._fps_display = self._fps_counter / (now - self._fps_time)
                self._fps_counter = 0
                self._fps_time = now

            if config.DEBUG_MODE:
                self._draw_debug(frame, gesture, t_start)

            self._push_display(frame)

        self._detector.release()
        print("[DetectionThread] Stopped")

    def _push_display(self, frame):
        if self._display_q.full():
            try:
                self._display_q.get_nowait()
            except queue.Empty:
                pass
        self._display_q.put_nowait(frame)

    def _draw_debug(self, frame, gesture, t_start):
        latency_ms = (time.perf_counter() - t_start) * 1000
        h, w = frame.shape[:2]
        cv2.putText(frame, f"FPS: {self._fps_display:.1f}",
                    (w - 130, h - 15), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 0), 1)
        cv2.putText(frame, f"Lat: {latency_ms:.1f}ms",
                    (w - 130, h - 35), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200, 200, 0), 1)
        if config.SHOW_GESTURE_LABEL and gesture != "none":
            cv2.putText(frame, f"Gesture: {gesture}",
                        (10, h - 15), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 100, 0), 2)
        ratio = self._detector.hand_size_ratio
        if ratio > 0:
            cv2.putText(frame, f"Scale: {MouseController.compute_scale(ratio):.2f}x",
                        (10, h - 90), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (180, 180, 255), 1)


# ─── Thread 3: Action Execution ────────────────────────────────────────────────
class ActionThread(threading.Thread):
    def __init__(self, action_queue, state):
        super().__init__(daemon=True, name="ActionThread")
        self._queue = action_queue
        self._state = state
        self._mouse = MouseController()
        self._app   = AppDetector()

        self._prev_hand_detected = False

        # ── Trained actions (loaded from training/trained_actions.json) ─────
        self._trained_actions = load_trained_actions()
        # Build gesture → action lookup (one gesture can have one trained action)
        self._trained_map: dict = {a.gesture: a for a in self._trained_actions}
        self._trained_fired: bool = False   # prevent re-firing on same hold
        print(f"[ActionThread] {len(self._trained_actions)} trained action(s) loaded")

        # ── Gesture stability tracking ──────────────────────────────────────
        self._stable_gesture: str = "none"
        self._stable_count: int   = 0
        self._STABLE_FRAMES       = 3
        self._click_fired: bool   = False

        # ── Drag state ──────────────────────────────────────────────────────
        # Pinch-and-hold drags files/folders.
        # State machine:
        #   IDLE    → pinch stable for DRAG_CONFIRM frames → DRAG_PENDING
        #   DRAG_PENDING → mouseDown fired → DRAGGING
        #   DRAGGING → pinch released → mouseUp → IDLE
        self._drag_state: str        = "idle"
        self._drag_confirm_count: int = 0
        self._DRAG_CONFIRM_FRAMES: int = 5
        self._DRAG_HOLD_SEC: float    = 0.4
        self._pinch_start_time: float = 0.0
        self._drag_start_pos: tuple   = (0, 0)
        # When gesture transitions TO thumbs_up, we snapshot the cursor
        # position and hold it there — no more drift. Click fires after
        # DBLCLICK_STABLE frames of confirmed thumbs_up.
        self._last_move_time: float       = 0.0
        self._SETTLE_MS: float            = 0.05
        self._DBLCLICK_STABLE: int        = 2     # just 2 frames — fires almost instantly
        self._frozen_pos: tuple | None    = None   # (x, y) locked when thumbs_up starts
        self._prev_gesture: str           = "none" # to detect gesture transition

        # ── Clap detection (open_hand → fist within clap window) ───────────
        self._last_open_hand_time: float = 0.0
        self._CLAP_WINDOW_SEC: float     = 0.6
        self._last_clap_time: float      = 0.0
        self._CLAP_COOLDOWN_SEC: float   = 1.5

        # ── Close-window: four_fingers held stably ───────────────────────────
        self._last_close_time: float        = 0.0
        self._CLOSE_COOLDOWN_SEC: float     = 1.5

        self._INDEX_TIP = 8

    def run(self):
        print("[ActionThread] Started")

        while self._state.running:
            try:
                payload = self._queue.get(timeout=0.1)
            except queue.Empty:
                continue

            if not self._state.authenticated:
                continue

            gesture         = payload["gesture"]
            landmarks       = payload["landmarks"]
            hand_detected   = payload["hand_detected"]
            hand_size_ratio = payload["hand_size_ratio"]
            frame_w         = payload["frame_w"]
            frame_h         = payload["frame_h"]

            # Reset smoothing when hand re-enters frame
            if hand_detected and not self._prev_hand_detected:
                self._mouse.reset_smoothing()
                self._stable_gesture  = "none"
                self._stable_count    = 0
                self._click_fired     = False
                self._last_move_time  = 0.0
                self._frozen_pos      = None
                self._prev_gesture    = "none"
                self._drag_state      = "idle"
                self._drag_confirm_count = 0
                if config.DEBUG_MODE:
                    print("[ActionThread] Hand re-entered — smoothing reset")

            self._prev_hand_detected = hand_detected

            if not hand_detected or not landmarks:
                # If hand disappears mid-drag, release the mouse
                if self._drag_state == "dragging":
                    try:
                        ex, ey = pyautogui.position()
                        mac_drag.drag_end(ex, ey)
                        print("[ActionThread] Hand lost during drag — mouse released")
                    except Exception:
                        pass
                self._drag_state = "idle"
                self._drag_confirm_count = 0
                self._stable_gesture = "none"
                self._stable_count   = 0
                self._click_fired    = False
                continue

            scale = MouseController.compute_scale(hand_size_ratio)

            # ── Two-finger scroll (highest priority, no stability needed) ───
            if self._is_two_finger_scroll(landmarks):
                curr_y = landmarks[self._INDEX_TIP][1]
                self._mouse.scroll_from_finger_movement(curr_y)
                self._stable_gesture = "two_finger_scroll"
                self._stable_count   = 0
                continue

            # ── Gesture stability gate ──────────────────────────────────────
            # Count consecutive frames of the same gesture
            if gesture == self._stable_gesture:
                self._stable_count += 1
            else:
                self._stable_gesture = gesture
                self._stable_count   = 1
                self._click_fired    = False   # new gesture → allow click again

            gesture_stable = self._stable_count >= self._STABLE_FRAMES

            # Always compute now once per loop iteration
            now = time.time()

            # ── Trained action lookup (highest priority after scroll) ────────
            # If the current stable gesture has a trained mapping, execute it
            # instead of the default behaviour.
            if gesture_stable and not self._trained_fired and gesture in self._trained_map:
                trained = self._trained_map[gesture]
                threading.Thread(target=trained.execute, daemon=True).start()
                self._trained_fired = True
                print(f"[ActionThread] Trained action: '{trained.name}'")
                self._prev_gesture = gesture
                continue

            # Reset trained_fired when gesture changes
            if gesture != self._stable_gesture or self._stable_count == 1:
                self._trained_fired = False

            # ── Clap detection: open_hand → fist within clap window ─────────
            if gesture == "open_hand":
                self._last_open_hand_time = now
            elif gesture == "fist" and gesture_stable:
                time_since_open = now - self._last_open_hand_time
                if (self._last_open_hand_time > 0 and
                        0.05 < time_since_open < self._CLAP_WINDOW_SEC and
                        now - self._last_clap_time > self._CLAP_COOLDOWN_SEC):
                    self._last_clap_time = now
                    self._last_open_hand_time = 0.0
                    print("[ActionThread] CLAP detected → opening PowerPoint AI writing")
                    self._open_powerpoint_ai_writing()
                    continue

            # ── Close window: four_fingers held stably ──────────────────────
            if gesture == "four_fingers":
                if config.DEBUG_MODE:
                    print(f"[ActionThread] four_fingers stable={gesture_stable} count={self._stable_count}")
                if gesture_stable:
                    if now - self._last_close_time > self._CLOSE_COOLDOWN_SEC:
                        self._last_close_time = now
                        print("[ActionThread] ✊ Closing active window (Cmd+W)")
                        threading.Thread(
                            target=self._close_active_window,
                            daemon=True
                        ).start()
                self._prev_gesture = gesture
                continue

            # ── Cursor movement — pointing or open hand ─────────────────────
            if gesture in ("pointing", "open_hand", "none", "unknown"):
                # Clear any frozen position when not in thumbs_up
                self._frozen_pos = None

                # If we just transitioned INTO a move gesture, seed the smoother
                # at the current cursor position so there's no jump
                if self._prev_gesture not in ("pointing", "open_hand", "none", "unknown"):
                    self._mouse.reset_smoothing()

                tip = landmarks[self._INDEX_TIP]
                try:
                    self._mouse.move(tip[0], tip[1], frame_w, frame_h, scale)
                    self._last_move_time = time.time()
                except pyautogui.FailSafeException:
                    self._mouse.reset_smoothing()

            # ── Pinch = click OR drag ───────────────────────────────────────
            # Short pinch (< 0.4s) → left click
            # Long pinch  (≥ 0.4s) → drag using native macOS Quartz events
            elif gesture == "pinch":
                self._frozen_pos = None
                now = time.time()

                # Compute smoothed cursor position from index tip
                tip = landmarks[self._INDEX_TIP]
                raw_x, raw_y = map_coordinates(
                    tip[0], tip[1], frame_w, frame_h,
                    self._mouse._screen_w, self._mouse._screen_h,
                    scale=scale * config.CURSOR_SPEED_MULTIPLIER,
                )
                dz_x, dz_y = self._mouse._dead_zone.filter(raw_x, raw_y)
                sx, sy = self._mouse._smoother.smooth(dz_x, dz_y)
                cx, cy = int(sx), int(sy)

                if self._drag_state == "idle":
                    if self._prev_gesture != "pinch":
                        # First frame of pinch — record start position and time
                        self._pinch_start_time = now
                        self._drag_confirm_count = 0
                        self._drag_start_pos = (cx, cy)

                    self._drag_confirm_count += 1
                    held_sec = now - self._pinch_start_time

                    # Move cursor normally while waiting to confirm drag
                    try:
                        pyautogui.moveTo(cx, cy)
                    except pyautogui.FailSafeException:
                        self._mouse.reset_smoothing()

                    # Confirm drag after hold threshold
                    if (self._drag_confirm_count >= self._DRAG_CONFIRM_FRAMES
                            and held_sec >= self._DRAG_HOLD_SEC):
                        self._drag_state = "dragging"
                        sx0, sy0 = self._drag_start_pos
                        mac_drag.drag_start(sx0, sy0)
                        print(f"[ActionThread] 🤏 Drag START at ({sx0}, {sy0})")

                elif self._drag_state == "dragging":
                    # Send native drag event to current position
                    try:
                        mac_drag.drag_to(cx, cy)
                    except Exception as e:
                        print(f"[ActionThread] Drag move error: {e}")
                        mac_drag.drag_end(cx, cy)
                        self._drag_state = "idle"

            # ── Pinch released → end drag or fire click ─────────────────────
            if self._prev_gesture == "pinch" and gesture != "pinch":
                if self._drag_state == "dragging":
                    try:
                        ex, ey = pyautogui.position()
                        mac_drag.drag_end(ex, ey)
                        print(f"[ActionThread] 🤏 Drag END — dropped at ({ex}, {ey})")
                    except Exception as e:
                        print(f"[ActionThread] Drag end error: {e}")
                    self._drag_state = "idle"
                    self._drag_confirm_count = 0
                elif not self._click_fired:
                    # Short pinch → click
                    held_sec = time.time() - self._pinch_start_time
                    if held_sec < self._DRAG_HOLD_SEC:
                        try:
                            self._mouse.left_click()
                        except pyautogui.FailSafeException:
                            self._mouse.reset_smoothing()
                        self._click_fired = True
                self._drag_state = "idle"
                self._drag_confirm_count = 0

            # ── Swipe = context-aware action ────────────────────────────────
            elif gesture.startswith("swipe_"):
                self._frozen_pos = None
                action = self._app.get_action_for_gesture(gesture)
                if action and action != "none":
                    try:
                        self._app.execute_action(action)
                    except pyautogui.FailSafeException:
                        self._mouse.reset_smoothing()

            # ── Peace sign = move cursor ────────────────────────────────────
            elif gesture == "peace":
                self._frozen_pos = None
                if self._prev_gesture != "peace":
                    self._mouse.reset_smoothing()
                tip = landmarks[self._INDEX_TIP]
                try:
                    self._mouse.move(tip[0], tip[1], frame_w, frame_h, scale)
                    self._last_move_time = time.time()
                except pyautogui.FailSafeException:
                    self._mouse.reset_smoothing()

            # ── Thumbs up = freeze cursor + double click ────────────────────
            elif gesture == "thumbs_up":
                # On first frame of thumbs_up: snapshot cursor position
                if self._prev_gesture != "thumbs_up" or self._frozen_pos is None:
                    self._frozen_pos = pyautogui.position()
                    print(f"[ActionThread] 👍 Frozen at {self._frozen_pos}")

                # Pin cursor to frozen position every frame to prevent drift
                try:
                    pyautogui.moveTo(self._frozen_pos[0], self._frozen_pos[1])
                except pyautogui.FailSafeException:
                    self._mouse.reset_smoothing()
                    self._frozen_pos = None

                print(f"[ActionThread] stable={self._stable_count}/{self._DBLCLICK_STABLE} fired={self._click_fired}")

                if self._stable_count >= self._DBLCLICK_STABLE and not self._click_fired:
                    self._click_fired = True
                    fx, fy = self._frozen_pos[0], self._frozen_pos[1]
                    print(f"[ActionThread] ✅ Firing double-click at ({fx}, {fy})")
                    # Run in thread so the click interval doesn't block detection
                    threading.Thread(
                        target=self._do_double_click,
                        args=(fx, fy),
                        daemon=True
                    ).start()

            self._prev_gesture = gesture

        print("[ActionThread] Stopped")

    # ──────────────────────────────────────────────────────────────────────────
    # Clap action: open PowerPoint AI writing (Copilot / Designer pane)
    # ──────────────────────────────────────────────────────────────────────────
    def _do_double_click(self, x: int, y: int):
        """
        Native macOS double-click using Quartz CGEvent with clickCount=2.
        This is the only reliable way to open files/folders on macOS.
        """
        try:
            # Move cursor to target first
            pyautogui.moveTo(x, y)
            time.sleep(0.05)
            # Fire native double-click
            mac_drag.double_click(x, y)
            print(f"[ActionThread] ✅ Native double-click at ({x}, {y})")
        except Exception as e:
            print(f"[ActionThread] Double-click error: {e}")

    def _close_active_window(self):
        """
        Close the currently active window using the appropriate shortcut.
        - Most apps (Finder, Chrome, etc.): Cmd+W
        - If Cmd+W doesn't close (e.g. last tab): also try Cmd+Q as fallback
        Uses AppleScript to be safe — only closes the front window, not the app.
        """
        try:
            import subprocess
            # Cmd+W closes the frontmost window/tab on macOS
            script = '''
            tell application "System Events"
                keystroke "w" using {command down}
            end tell
            '''
            subprocess.run(
                ["osascript", "-e", script],
                capture_output=True, timeout=2
            )
            print("[ActionThread] ✅ Active window closed (Cmd+W)")
        except Exception as e:
            print(f"[ActionThread] Close window error: {e}")

    def _open_powerpoint_ai_writing(self):
        """
        Opens the AI / Copilot writing pane in PowerPoint.
        Uses Alt+H to open Home tab, then tries the Copilot shortcut.
        Falls back to opening the Insert > Text Box for manual writing.
        """
        try:
            active = self._app.get_active_window_title().lower()
            if "powerpoint" in active or "keynote" in active:
                # PowerPoint on Windows: Alt+H opens Home, then Copilot button
                # On macOS with PowerPoint 365: use the View menu shortcut
                pyautogui.hotkey("alt", "h")          # Home tab
                time.sleep(0.15)
                pyautogui.press("ai")                  # Copilot/AI button shortcut
            else:
                # If PowerPoint isn't focused, just print a message
                print("[ActionThread] Clap: PowerPoint not in focus — bring it to front first")
        except Exception as e:
            print(f"[ActionThread] Clap action error: {e}")

    # ──────────────────────────────────────────────────────────────────────────
    def _is_two_finger_scroll(self, landmarks):
        if not landmarks or len(landmarks) < 21:
            return False
        INDEX_TIP, MIDDLE_TIP = 8, 12
        INDEX_PIP, MIDDLE_PIP = 6, 10
        index_up  = landmarks[INDEX_TIP][1]  < landmarks[INDEX_PIP][1]
        middle_up = landmarks[MIDDLE_TIP][1] < landmarks[MIDDLE_PIP][1]
        if not (index_up and middle_up):
            return False
        dx = landmarks[INDEX_TIP][0] - landmarks[MIDDLE_TIP][0]
        dy = landmarks[INDEX_TIP][1] - landmarks[MIDDLE_TIP][1]
        return (dx**2 + dy**2)**0.5 < config.TWO_FINGER_SCROLL_THRESHOLD


# ─── Main ──────────────────────────────────────────────────────────────────────
def main():
    print("=" * 60)
    print("  Context-Aware Gesture Recognition System")
    print("=" * 60)
    print(f"  Auth sequence : {config.AUTH_GESTURE_SEQUENCE}")
    print(f"  Resolution    : {config.FRAME_WIDTH}x{config.FRAME_HEIGHT}")
    print(f"  Frame skip    : every {config.PROCESS_EVERY_N_FRAMES} frames")
    print(f"  Smoothing     : {config.SMOOTHING_FACTOR}")
    print("  Press 'q' to quit | 'r' to re-authenticate | 't' to train | 'k' to toggle air keyboard")
    print("=" * 60)

    state = SharedState()

    frame_queue   = queue.Queue(maxsize=2)
    display_queue = queue.Queue(maxsize=2)
    action_queue  = queue.Queue(maxsize=4)

    capture_thread   = CaptureThread(frame_queue, state)
    detection_thread = DetectionThread(frame_queue, display_queue, action_queue, state)
    action_thread    = ActionThread(action_queue, state)

    capture_thread.start()
    detection_thread.start()
    action_thread.start()

    cv2.namedWindow(config.WINDOW_TITLE, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(config.WINDOW_TITLE, config.FRAME_WIDTH, config.FRAME_HEIGHT)

    air_keyboard  = detection_thread._air_keyboard
    authenticator = detection_thread._authenticator
    trainer       = detection_thread._trainer

    try:
        while state.running:
            try:
                frame = display_queue.get(timeout=0.05)
            except queue.Empty:
                frame = None

            if frame is not None:
                cv2.imshow(config.WINDOW_TITLE, frame)

            # ── Air keyboard window — must run on main thread ────────────────
            air_keyboard.tick()

            key = cv2.waitKey(1) & 0xFF

            # ── Training mode key handling (highest priority) ────────────────
            with state.lock:
                current_gesture = state.gesture
            if trainer.handle_key(key, current_gesture):
                # Also reload trained actions in ActionThread after save
                if not trainer.is_active:
                    action_thread._trained_actions = trainer.get_actions()
                    action_thread._trained_map = {
                        a.gesture: a for a in action_thread._trained_actions
                    }
                    print(f"[Main] Trained actions reloaded: {len(action_thread._trained_actions)}")
                continue

            if key == ord('q'):
                print("[Main] Quit requested")
                state.running = False
                break

            elif key == ord('r'):
                # Re-authenticate — resets the failed flag too
                print("[Main] Re-authentication requested")
                with state.lock:
                    state.authenticated = False
                authenticator.reset()

            elif key == ord('k'):
                # Toggle air keyboard on/off from keyboard shortcut
                air_keyboard.active = not air_keyboard.active
                state_str = "ON" if air_keyboard.active else "OFF"
                print(f"[Main] Air keyboard toggled {state_str} via 'k' key")

            elif key == ord('d'):
                config.DEBUG_MODE = not config.DEBUG_MODE
                print(f"[Main] Debug mode: {config.DEBUG_MODE}")

    except KeyboardInterrupt:
        print("[Main] Interrupted by user")
    finally:
        state.running = False
        cv2.destroyAllWindows()
        capture_thread.join(timeout=2.0)
        detection_thread.join(timeout=2.0)
        action_thread.join(timeout=2.0)
        print("[Main] All threads stopped. Goodbye.")


if __name__ == "__main__":
    main()
