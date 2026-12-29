"""Pinch-and-drag controls. Pure logic: no camera, no MediaPipe, no audio.

Hold a thumb-to-index pinch with the other three fingers closed. Where it was first held is the
anchor. The first clear movement picks the control for the rest of that pinch:

- Sideways: the volume follows the horizontal distance from the anchor, like pulling a string.
  Right is louder, left is quieter, back at the anchor is where it started.
- Down: asks for play/pause, once.

Opening the pinch ends it and keeps the last volume.
"""

import math
from collections.abc import Callable
from dataclasses import dataclass

from gesture.fingers import FingerTracker, finger_ratios

WRIST, THUMB_TIP, INDEX_TIP, MIDDLE_MCP = 0, 4, 8, 9


def pinch_gap(lm, aspect: float) -> float:
    """Thumb tip to index tip, in palm lengths (wrist to middle knuckle)."""

    def dist(a: int, b: int) -> float:
        return math.hypot((lm[a][0] - lm[b][0]) * aspect, lm[a][1] - lm[b][1])

    palm = dist(WRIST, MIDDLE_MCP)
    return dist(THUMB_TIP, INDEX_TIP) / palm if palm > 1e-6 else math.inf


@dataclass
class Drag:
    """An engaged pinch. Positions are normalized frame coordinates."""

    hand: str
    anchor: tuple[float, float]
    point: tuple[float, float]
    palm: float  # palm length at engage, as a share of frame width
    start_volume: int
    volume: int
    last_seen: float
    mode: str | None = None  # "volume" or "play_pause", once the movement is clear


class PinchControl:
    def __init__(
        self,
        read_volume: Callable[[], int | None],
        hold_ms: int = 250,
        close_at: float = 0.25,
        open_at: float = 0.4,
        min_index_ratio: float = 0.9,  # a fist also brings the tips together, with a curled index
        points_per_palm: float = 40.0,
        max_volume: int = 200,
        dead_zone: float = 0.25,  # palm lengths of sideways movement before the volume moves
        pull_down: float = 0.8,  # palm lengths downward for play/pause
        lost_ms: int = 300,
    ):
        self.read_volume = read_volume
        self.hold = hold_ms / 1000
        self.close_at = close_at
        self.open_at = open_at
        self.min_index_ratio = min_index_ratio
        self.points_per_palm = points_per_palm
        self.max_volume = max_volume
        self.dead_zone = dead_zone
        self.pull_down = pull_down
        self.lost = lost_ms / 1000
        self.drag: Drag | None = None
        self._fingers = FingerTracker()
        self._since: dict[str, float] = {}  # hand -> when its pinch was first seen

    def update(self, hands, now: float, aspect: float) -> set[str]:
        """Feed one frame. aspect is width / height.

        Returns the labels of hands that are pinching, which should not count as finger poses.
        """
        fingers = self._fingers.update(hands)
        if self.drag:
            self._follow(hands, now, aspect)
            if self.drag:
                return {self.drag.hand}

        pinching = {}
        for hand in hands:
            lm = hand.landmarks
            if (
                pinch_gap(lm, aspect) <= self.close_at
                and not any(fingers[hand.label][2:])
                and finger_ratios(lm)[1] >= self.min_index_ratio
            ):
                pinching[hand.label] = hand
        self._since = {label: self._since.get(label, now) for label in pinching}

        for label, hand in pinching.items():
            if now - self._since[label] >= self.hold:
                self._engage(hand, now, aspect)
                break
        return set(pinching)

    def _engage(self, hand, now: float, aspect: float) -> None:
        volume = self.read_volume()
        if volume is None:
            return
        lm = hand.landmarks
        palm = math.hypot(
            lm[WRIST][0] - lm[MIDDLE_MCP][0], (lm[WRIST][1] - lm[MIDDLE_MCP][1]) / aspect
        )
        point = _midpoint(lm)
        self.drag = Drag(hand.label, point, point, palm, volume, volume, now)
        self._since = {}

    def _follow(self, hands, now: float, aspect: float) -> None:
        drag = self.drag
        assert drag
        hand = next((h for h in hands if h.label == drag.hand), None)
        if hand is None:
            if now - drag.last_seen > self.lost:
                self.drag = None
            return
        drag.last_seen = now
        gap = pinch_gap(hand.landmarks, aspect)
        if gap > self.open_at:
            self.drag = None
            return
        if gap > self.close_at:
            return  # opening: hold the value, so letting go doesn't nudge it
        x, y = _midpoint(hand.landmarks)
        # Light smoothing against landmark jitter.
        drag.point = ((drag.point[0] + x) / 2, (drag.point[1] + y) / 2)
        dx = (drag.point[0] - drag.anchor[0]) / drag.palm
        dy = (drag.point[1] - drag.anchor[1]) / aspect / drag.palm  # positive = down
        if drag.mode is None:
            if abs(dx) > self.dead_zone and abs(dx) > abs(dy):
                drag.mode = "volume"
            elif dy >= self.pull_down and dy > abs(dx):
                drag.mode = "play_pause"
        if drag.mode != "volume":
            return
        # Measured from the edge of the dead zone, so the volume doesn't jump on leaving it.
        offset = math.copysign(max(abs(dx) - self.dead_zone, 0.0), dx)
        volume = round(drag.start_volume + offset * self.points_per_palm)
        drag.volume = max(0, min(self.max_volume, volume))


def _midpoint(lm) -> tuple[float, float]:
    a, b = lm[THUMB_TIP], lm[INDEX_TIP]
    return (a[0] + b[0]) / 2, (a[1] + b[1]) / 2
