from dataclasses import dataclass

from test_fingers import make_hand

from gesture.recognizer import Recognizer


@dataclass
class FakeHand:
    landmarks: list
    label: str = "Right"
    score: float = 0.9


def hand(count, label="Right"):
    """A hand with `count` fingers up, raised in the order index..pinky, then the thumb."""
    up = {name: i < count for i, name in enumerate(("index", "middle", "ring", "pinky"))}
    return FakeHand(make_hand(thumb_up=count == 5, **up), label)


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


def test_cooldown_suppresses_the_next_pose():
    c = Clock()
    c.show(0.7, hand(5))
    c.show(0.3, hand(1))
    assert summary(c.show(0.4, hand(2))) == [("fingers_2", "suppressed", "cooldown")]
    # Still held once the cooldown ends, and the arm window is still open.
    assert summary(c.show(0.5, hand(2))) == [("fingers_2", "fired", None)]


def test_arming_expires():
    c = Clock()
    c.show(0.7, hand(5))
    c.show(2.5, hand(0))
    assert summary(c.show(1, hand(3))) == [("fingers_3", "suppressed", "not_armed")]


def test_other_hand_cannot_fire():
    c = Clock()
    c.show(0.7, hand(5, "Right"))
    records = c.show(0.5, hand(0, "Right"), hand(2, "Left"))
    assert summary(records) == [("fingers_2", "suppressed", "other_hand_armed")]
