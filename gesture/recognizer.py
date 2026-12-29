"""One-shot arming, hold and release on top of finger counts. Pure logic: no camera, no MediaPipe.

Open palm (five fingers up, palm toward the camera) held for `arm_hold_ms` arms the recognizer
for `armed_window_ms`.
While armed, holding 1-5 fingers up for `pose_hold_ms` fires "fingers_<n>" and disarms. With no
gesture in the window it disarms by itself. A fist (zero) does nothing. A pose that has armed or
fired must be released before it counts again, so "fingers_5" needs the palm to be closed or
changed and then opened again.
"""

from dataclasses import dataclass

from gesture.fingers import FingerTracker, palm_facing

PALM = 5


@dataclass(frozen=True)
class Record:
    """One log entry. status is "armed", "fired" or "suppressed"."""

    ts: float
    event: str
    status: str
    source: str  # "left_hand" / "right_hand"
    confidence: float
    reason: str | None = None


@dataclass
class _Pose:
    """What one hand is showing and since when."""

    count: int
    since: float
    facing: bool = True  # palm toward the camera; only tracked for an open hand
    reported: str | None = None  # last thing logged for this pose, so it isn't logged every frame


class Recognizer:
    def __init__(
        self,
        arm_hold_ms: int = 500,
        armed_window_ms: int = 2500,
        pose_hold_ms: int = 250,
        release_ms: int = 150,
    ):
        self.arm_hold = arm_hold_ms / 1000
        self.armed_window = armed_window_ms / 1000
        self.pose_hold = pose_hold_ms / 1000
        self.release = release_ms / 1000
        self._fingers = FingerTracker()
        self._poses: dict[str, _Pose] = {}
        self._armed_until = 0.0
        self._armed_hand: str | None = None
        # Poses that must be released first: (hand, count) -> when it was last seen.
        self._locked: dict[tuple[str, int], float] = {}
        self.fingers: dict[str, list[bool]] = {}  # latest finger states, for display

    def state(self, now: float) -> str:
        """ "armed" or "idle"."""
        return "armed" if now < self._armed_until else "idle"

    def remaining(self, now: float) -> float:
        """Seconds left to make a gesture, 0 when idle."""
        return max(self._armed_until - now, 0.0)

    def disarm(self) -> None:
        self._armed_until = 0.0

    def update(self, hands, now: float, aspect: float = 1.0) -> list[Record]:
        """Feed one frame. hands: objects with .label, .score and .landmarks. now: seconds.
        aspect: frame width / height."""
        self.fingers = self._fingers.update(hands)
        counts = {label: sum(up) for label, up in self.fingers.items()}
        self._release(counts, now)
        for label in list(self._poses):
            if label not in counts:
                del self._poses[label]

        records = []
        for hand in hands:
            count = counts[hand.label]
            facing = count != PALM or palm_facing(hand.landmarks, hand.label, aspect)
            pose = self._poses.get(hand.label)
            # Turning an open hand over restarts the hold.
            if pose is None or pose.count != count or pose.facing != facing:
                pose = self._poses[hand.label] = _Pose(count, now, facing)
            record = self._check(hand, pose, now)
            if record:
                records.append(record)
        return records

    def _release(self, counts: dict[str, int], now: float) -> None:
        """Unlock poses that have been gone for `release_ms`, so one bad frame doesn't count."""
        for (label, count), last_seen in list(self._locked.items()):
            if counts.get(label) == count:
                self._locked[label, count] = now
            elif now - last_seen >= self.release:
                del self._locked[label, count]

    def _check(self, hand, pose: _Pose, now: float) -> Record | None:
        if pose.count == 0:
            return None
        held = now - pose.since
        event = "open_palm" if pose.count == PALM else f"fingers_{pose.count}"

        def record(status: str, name: str = event, reason: str | None = None) -> Record | None:
            key = f"{status}:{reason}"
            if pose.reported == key:
                return None
            pose.reported = key
            source = f"{hand.label.lower()}_hand"
            return Record(now, name, status, source, round(hand.score, 2), reason)

        if held < self.pose_hold:
            return None
        if (hand.label, pose.count) in self._locked:
            # Silent while the pose that just armed or fired is simply still being held.
            if pose.reported is None:
                return record("suppressed", reason="not_released")
            return None

        if self.state(now) == "idle":
            if pose.count != PALM:
                return record("suppressed", reason="not_armed")
            if not pose.facing:
                return record("suppressed", reason="back_of_hand")
            if held < self.arm_hold:
                return None
            self._armed_until = now + self.armed_window
            self._armed_hand = hand.label
            self._locked[hand.label, PALM] = now
            return record("armed")

        if hand.label != self._armed_hand:
            return record("suppressed", reason="other_hand_armed")
        self._armed_until = 0.0  # one shot
        self._locked[hand.label, pose.count] = now
        return record("fired", name=f"fingers_{pose.count}")
