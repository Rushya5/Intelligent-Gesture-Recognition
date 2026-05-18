# utils/smoothing.py - Smoothing filters and coordinate utilities

import numpy as np
import config


class ExponentialSmoother:
    """
    Applies exponential moving average to (x, y) coordinates.
    Formula: pos = prev + (new - prev) * factor
    Lower factor = smoother but more lag.
    Higher factor = more responsive but jittery.
    """

    def __init__(self, factor: float = None):
        self.factor = factor if factor is not None else config.SMOOTHING_FACTOR
        self._prev_x: float | None = None
        self._prev_y: float | None = None

    def smooth(self, x: float, y: float) -> tuple[float, float]:
        """Return smoothed (x, y). Initialises on first call."""
        if self._prev_x is None:
            self._prev_x, self._prev_y = x, y
            return x, y

        sx = self._prev_x + (x - self._prev_x) * self.factor
        sy = self._prev_y + (y - self._prev_y) * self.factor
        self._prev_x, self._prev_y = sx, sy
        return sx, sy

    def reset(self):
        """Reset smoother state (e.g. when hand re-enters frame)."""
        self._prev_x = None
        self._prev_y = None


class DeadZoneFilter:
    """
    Suppresses micro-jitter by ignoring movements smaller than `threshold` pixels.
    Only passes through movement when displacement exceeds the dead zone.
    """

    def __init__(self, threshold: int = None):
        self.threshold = threshold if threshold is not None else config.DEAD_ZONE_PIXELS
        self._locked_x: float | None = None
        self._locked_y: float | None = None

    def filter(self, x: float, y: float) -> tuple[float, float]:
        """Return (x, y) after dead-zone filtering."""
        if self._locked_x is None:
            self._locked_x, self._locked_y = x, y
            return x, y

        dx = x - self._locked_x
        dy = y - self._locked_y
        dist = (dx ** 2 + dy ** 2) ** 0.5

        if dist > self.threshold:
            self._locked_x, self._locked_y = x, y
            return x, y

        # Movement is within dead zone — return last locked position
        return self._locked_x, self._locked_y

    def reset(self):
        self._locked_x = None
        self._locked_y = None


def map_coordinates(
    hand_x: float,
    hand_y: float,
    frame_w: int,
    frame_h: int,
    screen_w: int,
    screen_h: int,
    scale: float = 1.0,
) -> tuple[int, int]:
    """
    Map normalised hand landmark coordinates (0-1) to screen pixel coordinates.

    Args:
        hand_x, hand_y : normalised landmark position (0.0 – 1.0)
        frame_w, frame_h: camera frame dimensions
        screen_w, screen_h: monitor resolution
        scale: long-range scaling factor (>1 amplifies movement for far hands)

    Returns:
        (screen_x, screen_y) clamped to screen bounds
    """
    # Convert normalised → frame pixels
    fx = hand_x * frame_w
    fy = hand_y * frame_h

    # Centre of frame
    cx, cy = frame_w / 2.0, frame_h / 2.0

    # Amplify displacement from centre by scale factor
    fx = cx + (fx - cx) * scale
    fy = cy + (fy - cy) * scale

    # Map frame pixels → screen pixels using linear interpolation
    sx = np.interp(fx, [0, frame_w], [0, screen_w])
    sy = np.interp(fy, [0, frame_h], [0, screen_h])

    # Clamp to screen bounds
    sx = int(np.clip(sx, 0, screen_w - 1))
    sy = int(np.clip(sy, 0, screen_h - 1))
    return sx, sy


def euclidean_distance(p1: tuple, p2: tuple) -> float:
    """Return Euclidean distance between two (x, y) points."""
    return ((p1[0] - p2[0]) ** 2 + (p1[1] - p2[1]) ** 2) ** 0.5


def normalised_distance(lm1, lm2) -> float:
    """
    Return Euclidean distance between two MediaPipe NormalizedLandmark objects.
    Coordinates are in [0, 1] space.
    """
    return ((lm1.x - lm2.x) ** 2 + (lm1.y - lm2.y) ** 2) ** 0.5
