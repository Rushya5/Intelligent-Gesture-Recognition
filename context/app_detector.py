# context/app_detector.py - Detect active application and map gestures to actions

import time
import pyautogui
import subprocess
import sys
import config

# pygetwindow is Windows-only; on macOS/Linux we use a fallback
try:
    import pygetwindow as gw
    _GW_AVAILABLE = True
except Exception:
    _GW_AVAILABLE = False


class AppDetector:
    """
    Detects the currently focused application window title and maps
    gestures to context-specific actions.

    On macOS, uses AppleScript via subprocess as pygetwindow is not supported.
    On Windows, uses pygetwindow.
    On Linux, uses xdotool (if available).
    """

    def __init__(self):
        self._cached_title: str = ""
        self._last_check_time: float = 0.0
        self._CHECK_INTERVAL = 0.5          # Seconds between window title polls
        self._platform = sys.platform

        print(f"[AppDetector] Platform: {self._platform}, pygetwindow: {_GW_AVAILABLE}")

    # ──────────────────────────────────────────────────────────────────────────
    # Public API
    # ──────────────────────────────────────────────────────────────────────────

    def get_active_window_title(self) -> str:
        """
        Return the title of the currently focused window.
        Cached for CHECK_INTERVAL seconds to avoid repeated system calls.
        """
        now = time.time()
        if now - self._last_check_time < self._CHECK_INTERVAL:
            return self._cached_title

        self._last_check_time = now
        title = self._fetch_title()
        if title != self._cached_title:
            print(f"[AppDetector] Active window: '{title}'")
        self._cached_title = title
        return title

    def get_action_for_gesture(self, gesture: str) -> str:
        """
        Look up the action for `gesture` given the current active application.

        Returns an action string from CONTEXT_GESTURE_MAP, or "none".
        """
        title = self.get_active_window_title().lower()
        gesture_map = config.CONTEXT_GESTURE_MAP

        # Find the best matching app keyword
        matched_app = "default"
        for keyword in gesture_map:
            if keyword == "default":
                continue
            if keyword in title:
                matched_app = keyword
                break

        app_gestures = gesture_map.get(matched_app, gesture_map["default"])
        action = app_gestures.get(gesture, "none")

        if action != "none":
            print(f"[AppDetector] App='{matched_app}' | Gesture='{gesture}' → Action='{action}'")

        return action

    def execute_action(self, action: str):
        """
        Execute a context-aware action using PyAutoGUI keyboard shortcuts.
        """
        ACTION_MAP = {
            # Browser
            "browser_back":        lambda: pyautogui.hotkey("alt", "left"),
            "browser_forward":     lambda: pyautogui.hotkey("alt", "right"),
            "zoom_in":             lambda: pyautogui.hotkey("ctrl", "equal"),
            "zoom_out":            lambda: pyautogui.hotkey("ctrl", "minus"),

            # Scroll
            "scroll_up":           lambda: pyautogui.scroll(5),
            "scroll_down":         lambda: pyautogui.scroll(-5),
            # hscroll is Windows-only; fall back to regular scroll on macOS/Linux
            "scroll_left":         lambda: pyautogui.scroll(-3),
            "scroll_right":        lambda: pyautogui.scroll(3),

            # Media (VLC)
            "media_play_pause":    lambda: pyautogui.press("space"),
            "media_next":          lambda: pyautogui.hotkey("shift", "right"),
            "media_prev":          lambda: pyautogui.hotkey("shift", "left"),
            "volume_up":           lambda: pyautogui.hotkey("ctrl", "up"),
            "volume_down":         lambda: pyautogui.hotkey("ctrl", "down"),

            # PowerPoint
            "slide_next":          lambda: pyautogui.press("right"),
            "slide_prev":          lambda: pyautogui.press("left"),
            "presentation_start":  lambda: pyautogui.press("f5"),
            "presentation_end":    lambda: pyautogui.press("escape"),

            # Editor (VS Code)
            "editor_undo":         lambda: pyautogui.hotkey("ctrl", "z"),
            "editor_redo":         lambda: pyautogui.hotkey("ctrl", "y"),

            # Generic
            "left_click":          lambda: pyautogui.click(),
            "none":                lambda: None,
        }

        fn = ACTION_MAP.get(action)
        if fn:
            try:
                fn()
            except Exception as e:
                print(f"[AppDetector] Action '{action}' failed: {e}")
        else:
            print(f"[AppDetector] Unknown action: '{action}'")

    # ──────────────────────────────────────────────────────────────────────────
    # Platform-specific window title fetching
    # ──────────────────────────────────────────────────────────────────────────

    def _fetch_title(self) -> str:
        """Fetch active window title using the best available method."""
        try:
            if self._platform == "darwin":
                return self._fetch_title_macos()
            elif self._platform == "win32" and _GW_AVAILABLE:
                return self._fetch_title_windows()
            elif self._platform.startswith("linux"):
                return self._fetch_title_linux()
        except Exception as e:
            print(f"[AppDetector] Title fetch error: {e}")
        return ""

    def _fetch_title_macos(self) -> str:
        """Use AppleScript to get the frontmost application name + window title."""
        script = (
            'tell application "System Events" to get name of first application process '
            'whose frontmost is true'
        )
        result = subprocess.run(
            ["osascript", "-e", script],
            capture_output=True, text=True, timeout=1.0
        )
        return result.stdout.strip()

    def _fetch_title_windows(self) -> str:
        """Use pygetwindow to get the active window title."""
        win = gw.getActiveWindow()
        return win.title if win else ""

    def _fetch_title_linux(self) -> str:
        """Use xdotool to get the active window title on Linux."""
        result = subprocess.run(
            ["xdotool", "getactivewindow", "getwindowname"],
            capture_output=True, text=True, timeout=1.0
        )
        return result.stdout.strip()
