# training/trainer.py - Gesture-to-action training system
#
# Lets the user record custom gesture → screen position/action mappings.
# Trained mappings are saved to training/trained_actions.json and loaded
# at startup by the ActionThread.
#
# Training flow:
#   1. Press 't' in the main window to open training mode
#   2. Move your REAL mouse cursor to the target position (button, icon, etc.)
#   3. Hold the gesture you want to trigger that action
#   4. Press SPACE to record the mapping
#   5. Give it a name (shown in terminal)
#   6. Press 's' to save, 'q' to cancel
#
# Recorded entry format:
#   {
#     "name": "open_chrome",
#     "gesture": "thumbs_up",
#     "action_type": "click",        # click | double_click | hotkey | shell
#     "x": 145,
#     "y": 32,
#     "hotkey": null,
#     "shell_cmd": null,
#     "description": "Click Chrome in dock"
#   }

import json
import os
import time
import threading
import pyautogui
import cv2
import numpy as np

_SAVE_PATH = os.path.join(os.path.dirname(__file__), "trained_actions.json")


# ─── Data model ────────────────────────────────────────────────────────────────

class TrainedAction:
    """One recorded gesture → action mapping."""

    ACTION_CLICK        = "click"
    ACTION_DOUBLE_CLICK = "double_click"
    ACTION_HOTKEY       = "hotkey"
    ACTION_SHELL        = "shell"

    def __init__(self, name: str, gesture: str, action_type: str,
                 x: int = 0, y: int = 0,
                 hotkey: list = None, shell_cmd: str = None,
                 description: str = ""):
        self.name        = name
        self.gesture     = gesture
        self.action_type = action_type
        self.x           = x
        self.y           = y
        self.hotkey      = hotkey or []
        self.shell_cmd   = shell_cmd or ""
        self.description = description

    def to_dict(self) -> dict:
        return {
            "name":        self.name,
            "gesture":     self.gesture,
            "action_type": self.action_type,
            "x":           self.x,
            "y":           self.y,
            "hotkey":      self.hotkey,
            "shell_cmd":   self.shell_cmd,
            "description": self.description,
        }

    @staticmethod
    def from_dict(d: dict) -> "TrainedAction":
        return TrainedAction(
            name        = d.get("name", ""),
            gesture     = d.get("gesture", ""),
            action_type = d.get("action_type", "click"),
            x           = d.get("x", 0),
            y           = d.get("y", 0),
            hotkey      = d.get("hotkey", []),
            shell_cmd   = d.get("shell_cmd", ""),
            description = d.get("description", ""),
        )

    def execute(self):
        """Run this trained action."""
        try:
            if self.action_type == self.ACTION_CLICK:
                pyautogui.moveTo(self.x, self.y)
                time.sleep(0.05)
                from utils.mac_drag import click as mac_click
                mac_click(self.x, self.y)
                print(f"[Trainer] Click at ({self.x}, {self.y}) — {self.name}")

            elif self.action_type == self.ACTION_DOUBLE_CLICK:
                pyautogui.moveTo(self.x, self.y)
                time.sleep(0.05)
                from utils.mac_drag import double_click as mac_dbl
                mac_dbl(self.x, self.y)
                print(f"[Trainer] Double-click at ({self.x}, {self.y}) — {self.name}")

            elif self.action_type == self.ACTION_HOTKEY:
                pyautogui.hotkey(*self.hotkey)
                print(f"[Trainer] Hotkey {self.hotkey} — {self.name}")

            elif self.action_type == self.ACTION_SHELL:
                import subprocess
                subprocess.Popen(self.shell_cmd, shell=True)
                print(f"[Trainer] Shell: {self.shell_cmd} — {self.name}")

        except pyautogui.FailSafeException:
            print(f"[Trainer] FailSafe during '{self.name}'")
        except Exception as e:
            print(f"[Trainer] Execute error for '{self.name}': {e}")


# ─── Storage ───────────────────────────────────────────────────────────────────

def load_trained_actions() -> list[TrainedAction]:
    """Load saved trained actions from JSON file."""
    if not os.path.exists(_SAVE_PATH):
        return []
    try:
        with open(_SAVE_PATH, "r") as f:
            data = json.load(f)
        actions = [TrainedAction.from_dict(d) for d in data]
        print(f"[Trainer] Loaded {len(actions)} trained action(s) from {_SAVE_PATH}")
        return actions
    except Exception as e:
        print(f"[Trainer] Load error: {e}")
        return []


def save_trained_actions(actions: list[TrainedAction]):
    """Save trained actions to JSON file."""
    os.makedirs(os.path.dirname(_SAVE_PATH), exist_ok=True)
    try:
        with open(_SAVE_PATH, "w") as f:
            json.dump([a.to_dict() for a in actions], f, indent=2)
        print(f"[Trainer] Saved {len(actions)} action(s) to {_SAVE_PATH}")
    except Exception as e:
        print(f"[Trainer] Save error: {e}")


# ─── Training UI ───────────────────────────────────────────────────────────────

class TrainingSession:
    """
    Interactive training session.
    Shown as an overlay on the camera frame when training mode is active.

    States:
        IDLE         → press T to start
        WAITING      → move cursor to target, hold gesture, press SPACE
        NAMING       → type a name for this action in terminal
        CONFIRM      → press S to save or D to discard
    """

    STATE_IDLE    = "idle"
    STATE_WAITING = "waiting"
    STATE_NAMING  = "naming"
    STATE_CONFIRM = "confirm"

    # Action type cycle: click → double_click → hotkey → shell → click
    _ACTION_TYPES = [
        TrainedAction.ACTION_CLICK,
        TrainedAction.ACTION_DOUBLE_CLICK,
        TrainedAction.ACTION_HOTKEY,
        TrainedAction.ACTION_SHELL,
    ]

    def __init__(self):
        self._state          = self.STATE_IDLE
        self._actions        = load_trained_actions()
        self._pending        = None          # TrainedAction being built
        self._action_type_idx = 0
        self._gesture_buffer = []            # recent gestures for stability
        self._GESTURE_STABLE = 8             # frames to confirm gesture

        # Hotkey / shell input collected in terminal thread
        self._input_value    = ""
        self._input_ready    = False
        self._input_thread   = None

        # Feedback message shown on overlay
        self._msg            = "Press 'T' to start training"
        self._msg_color      = (200, 200, 200)

        print("[Trainer] Training session ready")
        print(f"[Trainer] {len(self._actions)} existing trained action(s)")

    # ──────────────────────────────────────────────────────────────────────────
    # Public API — called from main loop
    # ──────────────────────────────────────────────────────────────────────────

    @property
    def is_active(self) -> bool:
        """True when training mode is open (blocks normal gesture actions)."""
        return self._state != self.STATE_IDLE

    def handle_key(self, key: int, current_gesture: str) -> bool:
        """
        Process a keypress during training.
        Returns True if the key was consumed by training.
        """
        if key == ord('t') or key == ord('T'):
            if self._state == self.STATE_IDLE:
                self._start()
                return True

        if self._state == self.STATE_WAITING:
            if key == ord(' '):                      # SPACE = record current state
                self._record(current_gesture)
                return True
            elif key == ord('a') or key == ord('A'): # cycle action type
                self._cycle_action_type()
                return True
            elif key == 27:                          # ESC = cancel
                self._cancel()
                return True

        if self._state == self.STATE_CONFIRM:
            if key == ord('s') or key == ord('S'):   # save
                self._save_pending()
                return True
            elif key == ord('d') or key == ord('D'): # discard
                self._cancel()
                return True
            elif key == 27:
                self._cancel()
                return True

        return False

    def update_gesture(self, gesture: str):
        """Call every frame with the current gesture to track stability."""
        self._gesture_buffer.append(gesture)
        if len(self._gesture_buffer) > self._GESTURE_STABLE:
            self._gesture_buffer.pop(0)

    def get_stable_gesture(self) -> str:
        """Return gesture if it has been held for GESTURE_STABLE frames."""
        if len(self._gesture_buffer) < self._GESTURE_STABLE:
            return "none"
        if len(set(self._gesture_buffer)) == 1:
            return self._gesture_buffer[0]
        return "none"

    def draw_overlay(self, frame: np.ndarray) -> np.ndarray:
        """Draw training UI on the camera frame."""
        if self._state == self.STATE_IDLE:
            return frame

        h, w = frame.shape[:2]

        # Dark overlay background
        overlay = frame.copy()
        cv2.rectangle(overlay, (0, 0), (w, h), (0, 0, 0), -1)
        cv2.addWeighted(overlay, 0.45, frame, 0.55, 0, frame)

        # Title bar
        cv2.rectangle(frame, (0, 0), (w, 50), (30, 30, 80), -1)
        cv2.putText(frame, "TRAINING MODE",
                    (w // 2 - 90, 33),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (100, 200, 255), 2)

        # Current cursor position
        cx, cy = pyautogui.position()
        cv2.putText(frame, f"Cursor: ({cx}, {cy})",
                    (10, 75), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (200, 255, 200), 1)

        # Action type
        atype = self._ACTION_TYPES[self._action_type_idx]
        cv2.putText(frame, f"Action type: {atype}  [A to cycle]",
                    (10, 100), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 200, 100), 1)

        # Stable gesture
        sg = self.get_stable_gesture()
        sg_color = (0, 255, 100) if sg != "none" else (100, 100, 100)
        cv2.putText(frame, f"Gesture: {sg}",
                    (10, 125), cv2.FONT_HERSHEY_SIMPLEX, 0.6, sg_color, 2)

        # Gesture stability bar
        count = sum(1 for g in self._gesture_buffer
                    if g == self._gesture_buffer[-1]) if self._gesture_buffer else 0
        bar_w = int((count / self._GESTURE_STABLE) * (w - 20))
        cv2.rectangle(frame, (10, 135), (w - 10, 148), (50, 50, 50), -1)
        cv2.rectangle(frame, (10, 135), (10 + bar_w, 148), (0, 200, 100), -1)

        # Instructions
        instructions = [
            "1. Move REAL mouse to target position",
            "2. Hold the gesture you want to assign",
            "3. Press SPACE to record",
            "4. Press S to save  |  D to discard  |  ESC to cancel",
        ]
        for i, line in enumerate(instructions):
            cv2.putText(frame, line,
                        (10, 175 + i * 22),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.48, (200, 200, 200), 1)

        # Pending action preview
        if self._pending:
            cv2.rectangle(frame, (0, h - 90), (w, h), (20, 40, 20), -1)
            cv2.putText(frame, f"Recorded: '{self._pending.name}'",
                        (10, h - 65),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (100, 255, 100), 1)
            cv2.putText(frame,
                        f"  {self._pending.action_type} @ ({self._pending.x}, {self._pending.y})  gesture={self._pending.gesture}",
                        (10, h - 42),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.48, (180, 255, 180), 1)
            cv2.putText(frame, "Press S to SAVE  |  D to DISCARD",
                        (10, h - 18),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.52, (0, 220, 255), 1)

        # Status message
        cv2.putText(frame, self._msg,
                    (10, h - (100 if self._pending else 15)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, self._msg_color, 1)

        # Saved actions list (right side)
        cv2.putText(frame, f"Saved ({len(self._actions)}):",
                    (w - 220, 75), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (180, 180, 255), 1)
        for i, act in enumerate(self._actions[-8:]):   # show last 8
            cv2.putText(frame,
                        f"  {act.gesture[:10]} → {act.name[:14]}",
                        (w - 220, 95 + i * 18),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.38, (160, 160, 220), 1)

        return frame

    def get_actions(self) -> list[TrainedAction]:
        """Return all saved trained actions."""
        return list(self._actions)

    def delete_action(self, name: str):
        """Remove a trained action by name."""
        before = len(self._actions)
        self._actions = [a for a in self._actions if a.name != name]
        if len(self._actions) < before:
            save_trained_actions(self._actions)
            print(f"[Trainer] Deleted '{name}'")

    # ──────────────────────────────────────────────────────────────────────────
    # Private helpers
    # ──────────────────────────────────────────────────────────────────────────

    def _start(self):
        self._state = self.STATE_WAITING
        self._pending = None
        self._gesture_buffer.clear()
        self._msg = "Move cursor to target, hold gesture, press SPACE"
        self._msg_color = (0, 220, 255)
        print("\n[Trainer] ── Training started ──")
        print("[Trainer] Move your REAL mouse cursor to the target position")
        print("[Trainer] Hold the gesture you want, then press SPACE")
        print("[Trainer] Press A to cycle action type | ESC to cancel")

    def _cycle_action_type(self):
        self._action_type_idx = (self._action_type_idx + 1) % len(self._ACTION_TYPES)
        atype = self._ACTION_TYPES[self._action_type_idx]
        self._msg = f"Action type: {atype}"
        print(f"[Trainer] Action type → {atype}")

    def _record(self, current_gesture: str):
        """Snapshot cursor position + stable gesture and build a pending action."""
        stable = self.get_stable_gesture()
        gesture = stable if stable != "none" else current_gesture

        if gesture in ("none", "unknown"):
            self._msg = "No stable gesture detected — hold a gesture first"
            self._msg_color = (0, 100, 255)
            print("[Trainer] No stable gesture — try again")
            return

        cx, cy = pyautogui.position()
        atype  = self._ACTION_TYPES[self._action_type_idx]

        # Ask for name in a background thread (non-blocking)
        self._pending = TrainedAction(
            name        = "",
            gesture     = gesture,
            action_type = atype,
            x           = cx,
            y           = cy,
        )

        self._state = self.STATE_NAMING
        self._msg   = "Type a name in the terminal, then press Enter"
        self._msg_color = (255, 200, 0)

        self._input_ready = False
        self._input_thread = threading.Thread(
            target=self._collect_name,
            daemon=True
        )
        self._input_thread.start()

    def _collect_name(self):
        """Run in background thread — reads name from terminal."""
        print(f"\n[Trainer] Gesture '{self._pending.gesture}' at ({self._pending.x}, {self._pending.y})")
        print(f"[Trainer] Action type: {self._pending.action_type}")

        name = input("[Trainer] Enter a name for this action: ").strip()
        if not name:
            name = f"{self._pending.gesture}_{self._pending.x}_{self._pending.y}"

        self._pending.name = name

        # For hotkey type, also collect the keys
        if self._pending.action_type == TrainedAction.ACTION_HOTKEY:
            keys_str = input("[Trainer] Enter hotkey keys comma-separated (e.g. ctrl,c): ").strip()
            self._pending.hotkey = [k.strip() for k in keys_str.split(",") if k.strip()]

        # For shell type, collect the command
        elif self._pending.action_type == TrainedAction.ACTION_SHELL:
            cmd = input("[Trainer] Enter shell command: ").strip()
            self._pending.shell_cmd = cmd

        desc = input("[Trainer] Description (optional, press Enter to skip): ").strip()
        self._pending.description = desc

        self._input_ready = True
        self._state = self.STATE_CONFIRM
        self._msg   = f"Ready to save '{name}' — press S to save, D to discard"
        self._msg_color = (100, 255, 100)
        print(f"[Trainer] Ready — press S in the camera window to save, D to discard")

    def _save_pending(self):
        if not self._pending or not self._pending.name:
            return

        # Replace existing action with same name
        self._actions = [a for a in self._actions if a.name != self._pending.name]
        self._actions.append(self._pending)
        save_trained_actions(self._actions)

        print(f"[Trainer] ✅ Saved: '{self._pending.name}' ({self._pending.gesture} → {self._pending.action_type})")
        self._pending = None
        self._state   = self.STATE_WAITING
        self._msg     = "Saved! Move cursor to next target or ESC to exit"
        self._msg_color = (0, 255, 100)

    def _cancel(self):
        self._pending = None
        self._state   = self.STATE_IDLE
        self._gesture_buffer.clear()
        self._msg     = "Training cancelled"
        self._msg_color = (100, 100, 100)
        print("[Trainer] Training cancelled")
