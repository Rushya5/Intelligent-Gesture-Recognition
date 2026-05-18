# utils/mac_drag.py - Low-level macOS mouse drag using Quartz Core Graphics
#
# pyautogui.mouseDown/mouseUp does NOT reliably trigger drag on macOS because
# macOS requires a proper CGEvent sequence with kCGEventLeftMouseDragged.
# This module sends the correct native events directly.

import time

try:
    import Quartz
    _QUARTZ_AVAILABLE = True
except ImportError:
    _QUARTZ_AVAILABLE = False
    print("[MacDrag] WARNING: Quartz not available — drag will fall back to pyautogui")


def _post_mouse_event(event_type, x: int, y: int, button: int = 0):
    """Post a single low-level CGEvent mouse event."""
    event = Quartz.CGEventCreateMouseEvent(
        None,           # event source (None = default)
        event_type,     # event type
        (x, y),         # position
        button,         # mouse button (0 = left)
    )
    Quartz.CGEventPost(Quartz.kCGHIDEventTap, event)


def mouse_down(x: int, y: int):
    """Press left mouse button at (x, y) — macOS native."""
    if not _QUARTZ_AVAILABLE:
        import pyautogui
        pyautogui.mouseDown(x=x, y=y, button='left')
        return
    _post_mouse_event(Quartz.kCGEventLeftMouseDown, x, y)


def mouse_drag(x: int, y: int):
    """
    Send a drag event to (x, y) while left button is held.
    Must be called AFTER mouse_down() and BEFORE mouse_up().
    macOS only registers a drag when it receives kCGEventLeftMouseDragged.
    """
    if not _QUARTZ_AVAILABLE:
        import pyautogui
        pyautogui.moveTo(x, y)
        return
    _post_mouse_event(Quartz.kCGEventLeftMouseDragged, x, y)


def mouse_up(x: int, y: int):
    """Release left mouse button at (x, y) — macOS native."""
    if not _QUARTZ_AVAILABLE:
        import pyautogui
        pyautogui.mouseUp(x=x, y=y, button='left')
        return
    _post_mouse_event(Quartz.kCGEventLeftMouseUp, x, y)


def click(x: int, y: int):
    """Single left click at (x, y) using native Quartz events."""
    if not _QUARTZ_AVAILABLE:
        import pyautogui
        pyautogui.click(x, y)
        return
    _post_mouse_event(Quartz.kCGEventLeftMouseDown, x, y)
    time.sleep(0.05)
    _post_mouse_event(Quartz.kCGEventLeftMouseUp, x, y)


def double_click(x: int, y: int):
    """
    Native macOS double-click at (x, y).

    macOS requires the clickCount field to be set on the second
    click event — otherwise it registers as two separate single clicks
    and Finder/Desktop won't open the file.
    """
    if not _QUARTZ_AVAILABLE:
        import pyautogui
        pyautogui.click(x, y)
        time.sleep(0.1)
        pyautogui.click(x, y)
        return

    # First click (clickCount = 1)
    ev_down1 = Quartz.CGEventCreateMouseEvent(
        None, Quartz.kCGEventLeftMouseDown, (x, y), 0)
    Quartz.CGEventSetIntegerValueField(
        ev_down1, Quartz.kCGMouseEventClickState, 1)
    Quartz.CGEventPost(Quartz.kCGHIDEventTap, ev_down1)

    ev_up1 = Quartz.CGEventCreateMouseEvent(
        None, Quartz.kCGEventLeftMouseUp, (x, y), 0)
    Quartz.CGEventSetIntegerValueField(
        ev_up1, Quartz.kCGMouseEventClickState, 1)
    Quartz.CGEventPost(Quartz.kCGHIDEventTap, ev_up1)

    time.sleep(0.08)   # within macOS double-click interval (~500ms default)

    # Second click (clickCount = 2 — this is what makes it a double-click)
    ev_down2 = Quartz.CGEventCreateMouseEvent(
        None, Quartz.kCGEventLeftMouseDown, (x, y), 0)
    Quartz.CGEventSetIntegerValueField(
        ev_down2, Quartz.kCGMouseEventClickState, 2)
    Quartz.CGEventPost(Quartz.kCGHIDEventTap, ev_down2)

    ev_up2 = Quartz.CGEventCreateMouseEvent(
        None, Quartz.kCGEventLeftMouseUp, (x, y), 0)
    Quartz.CGEventSetIntegerValueField(
        ev_up2, Quartz.kCGMouseEventClickState, 2)
    Quartz.CGEventPost(Quartz.kCGHIDEventTap, ev_up2)


def drag_start(x: int, y: int):
    """
    Initiate a drag at (x, y).
    Sends mouseDown then a tiny drag nudge so macOS registers drag intent.
    """
    mouse_down(x, y)
    time.sleep(0.05)   # let macOS process the down event
    # Nudge 1px to trigger drag recognition
    mouse_drag(x + 1, y + 1)
    time.sleep(0.02)
    mouse_drag(x, y)   # nudge back


def drag_to(x: int, y: int):
    """Move the drag to (x, y) — call repeatedly while dragging."""
    mouse_drag(x, y)


def drag_end(x: int, y: int):
    """Drop the item at (x, y)."""
    mouse_drag(x, y)
    time.sleep(0.02)
    mouse_up(x, y)
