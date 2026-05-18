# config.py - Central configuration for the Gesture Recognition System

# ─── Camera Settings ───────────────────────────────────────────────────────────
CAMERA_INDEX = 0
FRAME_WIDTH = 640
FRAME_HEIGHT = 480
TARGET_FPS = 30
PROCESS_EVERY_N_FRAMES = 2          # Frame skipping: process every 2nd frame

# ─── MediaPipe Hand Tracking ───────────────────────────────────────────────────
MAX_HANDS = 1
DETECTION_CONFIDENCE = 0.7
TRACKING_CONFIDENCE = 0.6

# ─── Mouse Control ─────────────────────────────────────────────────────────────
SMOOTHING_FACTOR = 0.12             # Lower = smoother, less jitter (was 0.35)
DEAD_ZONE_PIXELS = 18               # Bigger dead zone = more stable on small targets (was 8)
CURSOR_SPEED_MULTIPLIER = 0.9       # Slower cursor — easier to hit small buttons (was 1.5)
SCROLL_SENSITIVITY = 3              # Lines scrolled per gesture tick
CLICK_COOLDOWN_SEC = 0.4            # Minimum seconds between clicks

# ─── Gesture Thresholds ────────────────────────────────────────────────────────
PINCH_THRESHOLD = 0.06              # Normalized distance for pinch detection
SWIPE_MIN_DISTANCE = 80             # Pixels required to register a swipe
SWIPE_MAX_TIME_SEC = 0.8            # Max seconds for a swipe gesture
TWO_FINGER_SCROLL_THRESHOLD = 0.12  # Normalized distance between index & middle

# ─── Long-Range Detection ──────────────────────────────────────────────────────
# Hand bounding-box width as fraction of frame width
NEAR_HAND_RATIO = 0.35              # Hand is "close" if bbox > 35% of frame
FAR_HAND_RATIO = 0.12               # Hand is "far" if bbox < 12% of frame
NEAR_SCALE = 1.0                    # Cursor scale at close range
FAR_SCALE = 2.8                     # Cursor scale at far range

# ─── Air Writing ───────────────────────────────────────────────────────────────
AIR_WRITE_MAX_POINTS = 1500         # Cap stored trajectory points
AIR_WRITE_IDLE_FRAMES = 45          # Frames of no movement before OCR triggers
AIR_WRITE_MIN_POINTS = 20           # Minimum points before attempting OCR
AIR_CANVAS_SIZE = (400, 200)        # (width, height) of OCR canvas

# ─── Authentication ────────────────────────────────────────────────────────────
# Predefined unlock sequence: list of gesture names in order
AUTH_GESTURE_SEQUENCE = ["open_hand", "fist"]
AUTH_TIMEOUT_SEC = 20.0             # Seconds to complete the full sequence
AUTH_HOLD_FRAMES = 8                # Frames a gesture must be held to register
AUTH_INTER_GESTURE_GAP = 0.2        # Min seconds between sequence steps

# ─── Low-Light Enhancement ─────────────────────────────────────────────────────
ENABLE_LOW_LIGHT_ENHANCEMENT = True
CLAHE_CLIP_LIMIT = 2.0
CLAHE_TILE_GRID = (8, 8)

# ─── Context-Aware Gesture Mapping ─────────────────────────────────────────────
# Format: { "window_keyword": { "gesture": "action" } }
# Window keywords are matched case-insensitively against the active window title.
CONTEXT_GESTURE_MAP = {
    "chrome": {
        "swipe_left":  "browser_back",
        "swipe_right": "browser_forward",
        "swipe_up":    "scroll_up",
        "swipe_down":  "scroll_down",
        "pinch":       "zoom_in",
    },
    "firefox": {
        "swipe_left":  "browser_back",
        "swipe_right": "browser_forward",
        "swipe_up":    "scroll_up",
        "swipe_down":  "scroll_down",
    },
    "vlc": {
        "swipe_left":  "media_prev",
        "swipe_right": "media_next",
        "swipe_up":    "volume_up",
        "swipe_down":  "volume_down",
        "pinch":       "media_play_pause",
    },
    "powerpoint": {
        "swipe_left":  "slide_prev",
        "swipe_right": "slide_next",
        "swipe_up":    "presentation_start",
        "swipe_down":  "presentation_end",
    },
    "code": {                        # VS Code
        "swipe_left":  "editor_undo",
        "swipe_right": "editor_redo",
        "swipe_up":    "scroll_up",
        "swipe_down":  "scroll_down",
    },
    "default": {
        "swipe_left":  "scroll_left",
        "swipe_right": "scroll_right",
        "swipe_up":    "scroll_up",
        "swipe_down":  "scroll_down",
        "pinch":       "left_click",
    },
}

# ─── Air Keyboard ──────────────────────────────────────────────────────────────
# Hold "three_fingers" for this many consecutive frames to toggle the keyboard.
AIR_KB_ACTIVATE_FRAMES = 20         # ~0.7s at 30 fps
# Minimum seconds between two presses of the same key (prevents key repeat).
AIR_KB_KEY_COOLDOWN = 0.6
# Seconds to hover over a key before it fires (dwell-to-press).
AIR_KB_DWELL_SEC = 0.8

# ─── Debug / UI ────────────────────────────────────────────────────────────────
DEBUG_MODE = True                   # Show landmark overlays and FPS
SHOW_GESTURE_LABEL = True           # Overlay current gesture name on frame
WINDOW_TITLE = "Gesture Control System"
