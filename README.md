# Context-Aware Intelligent Gesture Recognition System

A real-time gesture control system for macOS that lets you control your computer entirely with hand gestures — virtual mouse, air keyboard, secure authentication, and context-aware actions.

---

## Features

| Feature | Details |
|---|---|
| Virtual Mouse | Index finger moves cursor, pinch = click/drag, two fingers = scroll |
| Air Keyboard | Floating on-screen keyboard — hover over a key to type (dwell-to-press) |
| Context-Aware Gestures | Same swipe does different things in Chrome, VLC, PowerPoint, etc. |
| Secure Authentication | Gesture sequence lock at startup — must unlock before use |
| Long-Range Detection | Cursor scales up automatically when hand is far from camera |
| Low-Light Robustness | CLAHE histogram equalisation on every frame |
| Gesture Training | Record custom gesture → action mappings at runtime |
| Multi-threaded | Capture / Detection / Action run on separate threads for low latency |

---

## Project Structure

```
project/
├── main.py                    # Entry point, thread orchestration
├── config.py                  # All tunable parameters
├── requirements.txt
├── README.md
├── hand_landmarker.task       # MediaPipe hand landmark model
├── hand_tracking/
│   └── detector.py            # MediaPipe wrapper + ROI tracking + low-light
├── gesture/
│   └── recognizer.py          # Rule-based gesture classification + swipe detection
├── mouse/
│   └── controller.py          # Cursor movement + click + scroll + drag
├── air_keyboard/
│   └── keyboard.py            # Floating on-screen keyboard (dwell-to-press)
├── context/
│   └── app_detector.py        # Active window detection + context action dispatch
├── authentication/
│   └── auth.py                # Gesture sequence authenticator
├── training/
│   └── trainer.py             # Record custom gesture → action mappings
└── utils/
    ├── smoothing.py            # Exponential smoother, dead-zone, coord mapping
    └── mac_drag.py             # Native macOS drag via Quartz CGEvents
```

---

## Setup

### 1. Prerequisites

- Python 3.10+ 
- macOS (primary platform — uses Quartz for native mouse events)
- A webcam

### 2. Create a virtual environment

```bash
cd project
python3 -m venv venv
source venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Grant camera permission

System Settings → Privacy & Security → Camera → enable your terminal app.

### 5. Run

```bash
python3 main.py
```

---

## Authentication

The system starts **LOCKED**. Perform the gesture sequence to unlock:

```
open_hand  →  fist
```

- Hold each gesture steady for ~8 frames (~0.3s)
- You have **20 seconds** to complete the sequence
- Press `r` to retry if it times out

To change the sequence, edit `config.py`:
```python
AUTH_GESTURE_SEQUENCE = ["open_hand", "fist"]
```

---

## Gesture Reference

| Gesture | How to make it | Action |
|---|---|---|
| `pointing` | Only index finger up | Move cursor |
| `open_hand` | All 5 fingers spread up (thumb out) | Move cursor / Auth step |
| `fist` | All fingers curled | Auth step |
| `pinch` | Thumb + index tips close together | Click (short) / Drag (hold) |
| `thumbs_up` | Only thumb up | Double click at frozen position |
| `peace` | Index + middle up (V sign) | Move cursor |
| `two_fingers` | Index + middle up and close together | Scroll |
| `three_fingers` | Index + middle + ring up | Toggle air keyboard |
| `four_fingers` | Index + middle + ring + pinky up, thumb tucked | Close active window (Cmd+W) |
| `swipe_left/right/up/down` | Fast directional movement while pointing | Context-dependent |

---

## Air Keyboard

A floating QWERTY keyboard window appears on screen (separate from the camera feed).

**Activation:**
- Hold `three_fingers` gesture for ~0.7 seconds to toggle on/off
- Press `k` on your physical keyboard to toggle
- Automatically activates when PowerPoint or Keynote is the active window

**How to type:**
- Point your index finger at a key
- Hold it there — a progress bar fills up on the key
- Key fires automatically after **0.8 seconds** of hovering (dwell-to-press)
- No tap or click gesture needed

**Special keys:**

| Key shown | Function |
|---|---|
| `DEL` | Backspace |
| `ENT` | Enter |
| `SHF` | Shift (auto-releases after one character) |
| `SPACE` | Space |

**Tuning** (in `config.py`):
```python
AIR_KB_DWELL_SEC    = 0.8   # reduce for faster typing, increase to avoid accidents
AIR_KB_KEY_COOLDOWN = 0.6   # gap before same key can fire again
```

---

## Context-Aware Gesture Map

| App | swipe_left | swipe_right | swipe_up | swipe_down |
|---|---|---|---|---|
| Chrome / Firefox | Browser back | Browser forward | Scroll up | Scroll down |
| VLC | Previous track | Next track | Volume up | Volume down |
| PowerPoint | Previous slide | Next slide | Start presentation | End presentation |
| VS Code | Undo | Redo | Scroll up | Scroll down |
| Default | Scroll left | Scroll right | Scroll up | Scroll down |

To add a new app, edit `CONTEXT_GESTURE_MAP` in `config.py`.

---

## Gesture Training

Record custom gesture → action mappings at runtime:

1. Press `t` to open training mode
2. Move your real mouse cursor to the target position (button, icon, etc.)
3. Hold the gesture you want to assign
4. Press `Space` to record — type a name in the terminal
5. Press `s` to save or `d` to discard
6. Press `a` to cycle action type: `click → double_click → hotkey → shell`

Saved mappings are stored in `training/trained_actions.json` and loaded automatically on next run.

---

## Keyboard Shortcuts (while running)

| Key | Action |
|---|---|
| `q` | Quit |
| `r` | Re-authenticate (re-lock system) |
| `k` | Toggle air keyboard on/off |
| `t` | Open gesture training mode |
| `d` | Toggle debug overlay (FPS, latency, gesture label) |

---

## Architecture

```
Camera
  │
  ▼
CaptureThread ──(frame queue)──► DetectionThread
                                      │
                                 HandDetector
                                 (MediaPipe + ROI + CLAHE)
                                      │
                                 GestureRecognizer
                                 (rule-based classification + swipe)
                                      │
                                 GestureAuthenticator
                                      │
                                 AirKeyboard.update()
                                 (dwell detection — no GUI)
                                      │
                                 TrainingSession
                                      │
                                 (action queue)
                                      │
                                      ▼
                                 ActionThread
                                      │
                              ┌───────┴────────┐
                         MouseController   AppDetector
                         (smooth cursor,   (context-aware
                          click, drag)      action dispatch)

Main Thread (GUI only)
  ├── cv2.imshow — camera feed
  └── AirKeyboard.tick() — keyboard window open/close/render
```

---

## Performance Tuning

All parameters are in `config.py`:

| Parameter | Default | Effect |
|---|---|---|
| `PROCESS_EVERY_N_FRAMES` | `2` | Higher = faster but less responsive |
| `SMOOTHING_FACTOR` | `0.12` | Lower = smoother, higher = more responsive |
| `DEAD_ZONE_PIXELS` | `18` | Higher = more stable cursor |
| `DETECTION_CONFIDENCE` | `0.7` | Lower = detects more, more false positives |
| `ENABLE_LOW_LIGHT_ENHANCEMENT` | `True` | Disable for slight speed gain in good light |
| `AIR_KB_DWELL_SEC` | `0.8` | Hover time to press a key |

---

## Troubleshooting

**Camera not opening**
- Check `CAMERA_INDEX` in `config.py` (try `0`, `1`, `2`)
- Grant camera permission to Terminal in System Settings

**Authentication keeps timing out**
- Increase `AUTH_TIMEOUT_SEC` in `config.py`
- Make sure you're showing a flat open palm (all 5 fingers spread) for `open_hand`
- For `fist`, curl all fingers fully — thumb tucked in

**Four fingers not closing window**
- Tuck your thumb in toward your palm
- Keep the other 4 fingers straight up
- If open hand is being detected instead, your thumb is too spread — bring it closer to your palm

**Cursor jitter**
- Decrease `SMOOTHING_FACTOR` (e.g. `0.08`)
- Increase `DEAD_ZONE_PIXELS` (e.g. `25`)

**High latency**
- Increase `PROCESS_EVERY_N_FRAMES` to `3`
- Set `ENABLE_LOW_LIGHT_ENHANCEMENT = False`

**Air keyboard not appearing**
- Hold `three_fingers` (index + middle + ring up) steady for ~0.7 seconds
- Or press `k` on your keyboard
- The keyboard window opens at the bottom-centre of your screen

---

## License

MIT License — free to use and modify.
