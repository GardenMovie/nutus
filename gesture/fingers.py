"""Finger up/down from hand landmarks. Pure logic: no camera, no MediaPipe.

Fingers are numbered 1-5: thumb, index, middle, ring, pinky.
"""

import math
from collections.abc import Sequence

Point = tuple[float, float, float]

FINGER_NAMES = ("thumb", "index", "middle", "ring", "pinky")

WRIST = 0
PINKY_MCP = 17
# (joint, tip) landmark indices. The joint is the thumb's IP and the other fingers' PIP.
_JOINT_TIP = ((3, 4), (6, 8), (10, 12), (14, 16), (18, 20))


def _dist(a: Point, b: Point) -> float:
    # x/y only: MediaPipe's z is a rough estimate and noisy.
    return math.hypot(a[0] - b[0], a[1] - b[1])


def finger_ratios(lm: Sequence[Point]) -> list[float]:
    """How far out each finger's tip is, relative to its middle joint.

    Four fingers: wrist-to-tip over wrist-to-PIP. A straight finger is well above 1
    and a curled one is below it. The thumb is measured from the base of the pinky
    instead, because the thumb folds sideways across the palm, not toward the wrist.
    Both are ratios, so they don't depend on hand size or distance to the camera.
    """
    ratios = []
    for i, (joint, tip) in enumerate(_JOINT_TIP):
        origin = lm[PINKY_MCP] if i == 0 else lm[WRIST]
        base = _dist(origin, lm[joint])
        ratios.append(_dist(origin, lm[tip]) / base if base > 1e-6 else 1.0)
    return ratios


def thumb_spread(lm: Sequence[Point]) -> float:
    """Candidate thumb metric: thumb tip to index knuckle, over palm size (wrist to middle knuckle).

    Large when the thumb sticks out away from the hand, small when it is tucked against it.
    """
    palm = _dist(lm[WRIST], lm[9])
    return _dist(lm[4], lm[5]) / palm if palm > 1e-6 else 0.0


class FingerState:
    """Up/down per finger with hysteresis, so a ratio hovering near the line doesn't flicker."""

    # The thumb has its own thresholds: measured on a real hand, its ratio is about 1.1 when
    # relaxed or stuck out and 0.6-0.7 when tucked or in a fist, so it never reaches the 1.2
    # that the other fingers need.
    def __init__(
        self,
        up_at: float = 1.2,
        down_at: float = 1.0,
        thumb_up_at: float = 0.98,
        thumb_down_at: float = 0.82,
    ):
        self.up_at = [thumb_up_at] + [up_at] * 4
        self.down_at = [thumb_down_at] + [down_at] * 4
        self.up: list[bool | None] = [None] * 5

    def update(self, lm: Sequence[Point]) -> list[bool]:
        """Returns a list of five booleans, True = finger up."""
        for i, r in enumerate(finger_ratios(lm)):
            if self.up[i] is None:
                self.up[i] = r >= (self.up_at[i] + self.down_at[i]) / 2
            elif self.up[i] and r < self.down_at[i]:
                self.up[i] = False
            elif not self.up[i] and r >= self.up_at[i]:
                self.up[i] = True
        return [bool(u) for u in self.up]


class FingerTracker:
    """Keeps one FingerState per hand label ("Left" / "Right")."""

    def __init__(self, **kwargs):
        self._kwargs = kwargs
        self._states: dict[str, FingerState] = {}

    def update(self, hands) -> dict[str, list[bool]]:
        """hands: objects with .label and .landmarks. Returns {label: [five booleans]}."""
        result = {}
        for hand in hands:
            state = self._states.setdefault(hand.label, FingerState(**self._kwargs))
            result[hand.label] = state.update(hand.landmarks)
        for label in list(self._states):  # a hand that left the frame starts fresh
            if label not in result:
                del self._states[label]
        return result


def down_fingers(fingers: dict[str, list[bool]]) -> list[str]:
    """Labels like "FINGER 1L" for every finger that is down."""
    out = []
    for label in ("Left", "Right"):
        for i, up in enumerate(fingers.get(label, [])):
            if not up:
                out.append(f"FINGER {i + 1}{label[0]}")
    return out
