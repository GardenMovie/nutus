from dataclasses import dataclass

from test_fingers import make_hand

from gesture.recognizer import Recognizer


@dataclass
class FakeHand:
    landmarks: list
    label: str = "Right"
    score: float = 0.9


def hand(count, label="Right", back=False):
    """A hand with `count` fingers up, raised in the order index..pinky, then the thumb."""
    up = {name: i < count for i, name in enumerate(("index", "middle", "ring", "pinky"))}
    lm = make_hand(thumb_up=count == 5, **up)
    # As built, the thumb is on the left: a left palm. Mirror it for a right palm.
    if (label == "Right") != back:
        lm = [(1 - x, y, z) for x, y, z in lm]
    return FakeHand(lm, label)


class Clock:
    """Feeds a recognizer at 30 fps and collects what it logs."""

    def __init__(self):
        self.rec = Recognizer()
        self.t = 100.0

    def show(self, seconds, *hands):
        out = []
        for _ in range(round(seconds * 30)):
            out += self.rec.update(list(hands), self.t)
            self.t += 1 / 30
        return out


def summary(records):
    return [(r.event, r.status, r.reason) for r in records]


def test_nothing_fires_without_arming():
    c = Clock()
    assert summary(c.show(2, hand(2))) == [("fingers_2", "suppressed", "not_armed")]


def test_palm_arms_once():
    c = Clock()
    assert summary(c.show(1.5, hand(5))) == [("open_palm", "armed", None)]
    assert c.rec.state(c.t) == "armed"


def test_back_of_the_hand_does_not_arm():
    for label in ("Right", "Left"):
        c = Clock()
        records = c.show(1.5, hand(5, label, back=True))
        assert summary(records) == [("open_palm", "suppressed", "back_of_hand")]
        assert c.rec.state(c.t) == "idle"


def test_turning_the_hand_over_restarts_the_hold():
    c = Clock()
    c.show(1, hand(5, back=True))
    assert c.show(0.4, hand(5)) == []
    assert summary(c.show(0.3, hand(5))) == [("open_palm", "armed", None)]


def test_short_palm_does_not_arm():
    c = Clock()
    assert c.show(0.4, hand(5)) == []
    assert c.rec.state(c.t) == "idle"


def test_each_count_fires_exactly_once():
    for n in (1, 2, 3, 4):
        c = Clock()
        c.show(0.7, hand(5))
        assert summary(c.show(3, hand(n)))[:1] == [(f"fingers_{n}", "fired", None)]
        assert not [r for r in c.show(1, hand(n)) if r.status == "fired"]


def test_five_needs_the_palm_to_be_released():
    c = Clock()
    c.show(0.7, hand(5))
    c.show(0.3, hand(0))
    assert summary(c.show(1, hand(5))) == [("fingers_5", "fired", None)]


def test_one_bad_frame_does_not_release_the_palm():
    c = Clock()
    c.show(0.7, hand(5))
    c.show(1 / 30, hand(0))
    assert not [r for r in c.show(1, hand(5)) if r.status == "fired"]


def test_fist_does_nothing():
    c = Clock()
    c.show(0.7, hand(5))
    assert c.show(1, hand(0)) == []


def test_one_gesture_disarms():
    c = Clock()
    c.show(0.7, hand(5))
    assert summary(c.show(0.3, hand(1))) == [("fingers_1", "fired", None)]
    assert c.rec.state(c.t) == "idle"
    assert summary(c.show(0.5, hand(2))) == [("fingers_2", "suppressed", "not_armed")]


def test_palm_again_rearms_after_a_gesture():
    c = Clock()
    c.show(0.7, hand(5))
    c.show(0.3, hand(1))
    assert summary(c.show(0.7, hand(5))) == [("open_palm", "armed", None)]


def test_gesture_late_in_the_window_still_fires():
    c = Clock()
    c.show(0.7, hand(5))
    c.show(1.8, hand(0))
    assert summary(c.show(0.3, hand(3))) == [("fingers_3", "fired", None)]


def test_arming_expires():
    c = Clock()
    c.show(0.7, hand(5))
    c.show(2.5, hand(0))
    assert c.rec.state(c.t) == "idle"
    assert summary(c.show(1, hand(3))) == [("fingers_3", "suppressed", "not_armed")]


def test_other_hand_cannot_fire():
    c = Clock()
    c.show(0.7, hand(5, "Right"))
    records = c.show(0.5, hand(0, "Right"), hand(2, "Left"))
    assert summary(records) == [("fingers_2", "suppressed", "other_hand_armed")]
