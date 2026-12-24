"""Raw circular-motion detection on a tracked point. Pure logic: no camera, no MediaPipe.

No arming, pose gate, hold time or cooldown. Feed it a point and a timestamp each frame;
it emits a "circle_cw" / "circle_ccw" tick for every `tick_deg` of consistent rotation.

Clockwise and counter-clockwise are as seen on screen, when the point comes from the
mirrored preview frame (image y points down, so a growing angle is clockwise).
"""

import math
from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass, field
from itertools import pairwise

import numpy as np

Point = tuple[float, float, float]

INDEX_TIP = 8


def tip_and_size(lm: Sequence[Point], aspect: float) -> tuple[tuple[float, float], float]:
    """Index fingertip and hand size (wrist to middle knuckle), in square units.

    MediaPipe's x and y are normalized separately to the frame's width and height. Multiplying
    x by the aspect ratio (width / height) makes distances equal in both directions, so a
    circle stays a circle.
    """

    def sq(p: Point) -> tuple[float, float]:
        return p[0] * aspect, p[1]

    tip, wrist, knuckle = sq(lm[INDEX_TIP]), sq(lm[0]), sq(lm[9])
    return tip, math.hypot(wrist[0] - knuckle[0], wrist[1] - knuckle[1])


def _fit_circle(pts: list[tuple[float, float]], max_rel_residual: float = 0.35):
    """Least-squares circle through points (Kasa fit). Returns (cx, cy, radius), or None.

    Unlike the mean of the points, this finds the right centre from a partial arc, so a circle
    is recognized from its first quarter turn. Points that don't lie near a circle are rejected.
    """
    a = np.array(pts, dtype=float)
    # x^2 + y^2 = 2*cx*x + 2*cy*y + c  ->  solve for (cx, cy, c)
    design = np.column_stack([2 * a[:, 0], 2 * a[:, 1], np.ones(len(a))])
    target = (a**2).sum(axis=1)
    try:
        (cx, cy, c), *_ = np.linalg.lstsq(design, target, rcond=None)
    except np.linalg.LinAlgError:
        return None
    r2 = c + cx * cx + cy * cy
    if not np.isfinite(r2) or r2 <= 0:
        return None
    r = math.sqrt(r2)
    dist = np.hypot(a[:, 0] - cx, a[:, 1] - cy)
    if r > 0 and float(np.sqrt(np.mean((dist - r) ** 2))) / r > max_rel_residual:
        return None
    return float(cx), float(cy), r


@dataclass
class CircleDetector:
    window_s: float = 1.5  # how much recent path is used to find the circle's centre
    min_radius: float = 0.25  # in hand sizes; smaller loops are jitter, not a circle
    max_radius: float = 2.0  # bigger fitted circles are really straight-ish motion
    min_points: int = 8  # frames needed before a circle can be fitted
    min_consistency: float = 0.75  # share of the window's rotation that must go the same way
    tick_deg: float = 45.0  # one event per this much consistent rotation
    max_step_deg: float = (
        60.0  # a bigger jump between frames is not a circle (e.g. a straight line)
    )
    max_gap_s: float = 0.3  # no data for this long starts over

    _pts: deque = field(default_factory=deque, repr=False)  # (t, x, y)
    _accum: float = 0.0
    radius: float = 0.0  # latest radius, in hand sizes (for display)

    @property
    def angle(self) -> float:
        """Rotation accumulated toward the next tick, in degrees. Positive = clockwise."""
        return self._accum

    def reset(self) -> None:
        self._pts.clear()
        self._accum = 0.0
        self.radius = 0.0

    def update(self, point: tuple[float, float] | None, size: float, t: float) -> list[str]:
        """Feed one frame. Pass point=None when the hand is not visible. Returns new events."""
        if point is None or size <= 1e-6:
            self.reset()
            return []
        if self._pts and t - self._pts[-1][0] > self.max_gap_s:
            self.reset()

        # Work in hand-size units so the result doesn't depend on distance to the camera.
        self._pts.append((t, point[0] / size, point[1] / size))
        while self._pts and t - self._pts[0][0] > self.window_s:
            self._pts.popleft()
        if len(self._pts) < self.min_points:
            return []

        fit = _fit_circle([(p[1], p[2]) for p in self._pts])
        if fit is None:
            self.radius = 0.0
            self._accum = 0.0
            return []
        cx, cy, self.radius = fit
        if not self.min_radius <= self.radius <= self.max_radius:
            self._accum = 0.0  # jitter (too small) or a near-straight path (too big)
            return []

        # Angle steps between frames, around the fitted centre.
        angles = [math.atan2(p[2] - cy, p[1] - cx) for p in self._pts]
        steps = [math.degrees(b - a) for a, b in pairwise(angles)]
        steps = [(s + 180.0) % 360.0 - 180.0 for s in steps]  # wrap to [-180, 180)
        if max(abs(s) for s in steps) > self.max_step_deg:
            self._accum = 0.0  # jumped across the centre: not a circle
            return []
        # A circle sweeps one way round. A back-and-forth line keeps reversing, so its steps cancel.
        total_abs = sum(abs(s) for s in steps)
        if total_abs < 1e-9 or abs(sum(steps)) / total_abs < self.min_consistency:
            self._accum = 0.0
            return []
        step = steps[-1]

        if self._accum and (step > 0) != (self._accum > 0):
            self._accum = 0.0  # direction reversed: start counting again
        self._accum += step

        events = []
        while abs(self._accum) >= self.tick_deg:
            sign = 1 if self._accum > 0 else -1
            events.append("circle_cw" if sign > 0 else "circle_ccw")
            self._accum -= sign * self.tick_deg
        return events
