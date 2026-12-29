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
    """Thumb tip to index knuckle, over palm size (wrist to middle knuckle).

    Large when the thumb sticks out away from the hand, small when it is moved in over the palm,
    whether it curls or stays straight.
    """
    palm = _dist(lm[WRIST], lm[9])
    return _dist(lm[4], lm[5]) / palm if palm > 1e-6 else 0.0


def palm_facing(lm: Sequence[Point], label: str, aspect: float = 1.0) -> bool:
    """Whether the palm, not the back of the hand, is toward the camera.

    Seen from the front, the index and pinky knuckles go round the wrist in opposite directions
    for the two sides of a hand, whichever way the hand is rotated. Assumes a mirrored frame and
    labels from the user's point of view. An edge-on hand counts as not facing.
    """
    ax, ay = lm[5][0] - lm[WRIST][0], (lm[5][1] - lm[WRIST][1]) / aspect
    bx, by = lm[PINKY_MCP][0] - lm[WRIST][0], (lm[PINKY_MCP][1] - lm[WRIST][1]) / aspect
    size = math.hypot(ax, ay) * math.hypot(bx, by)
    if size < 1e-9:
        return False
    turn = (ax * by - ay * bx) / size  # sine of the angle from the index to the pinky knuckle
    return (-turn if label == "Right" else turn) > 0.2


class FingerState:
    """Up/down per finger with hysteresis, so a ratio hovering near the line doesn't flicker."""

    # The thumb is judged by thumb_spread, not its ratio, because it moves in over the palm without
    # curling much. Measured on a real hand: 0.38 and up in an open palm, 0.28-0.38 tucked behind
    # four fingers, 0.25-0.30 tucked in a peace sign, 0.10-0.15 in a fist.
    def __init__(
        self,
        up_at: float = 1.2,
        down_at: float = 1.0,
        thumb_up_at: float = 0.38,
        thumb_down_at: float = 0.34,
    ):
        self.up_at = [thumb_up_at] + [up_at] * 4
        self.down_at = [thumb_down_at] + [down_at] * 4
        self.up: list[bool | None] = [None] * 5

    def update(self, lm: Sequence[Point]) -> list[bool]:
        """Returns a list of five booleans, True = finger up."""
        values = [thumb_spread(lm), *finger_ratios(lm)[1:]]
        for i, r in enumerate(values):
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
