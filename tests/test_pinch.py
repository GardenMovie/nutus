from dataclasses import dataclass

from test_fingers import make_hand

from gesture.pinch import PinchControl


@dataclass
class FakeHand:
    landmarks: list
    label: str = "Right"


def pinch(dx=0.0, gap=0.0, dy=0.0):
    """Thumb and index tips together, other three closed. The palm is 0.25 long."""
    lm = make_hand(middle=False, ring=False, pinky=False)
    lm[8] = (0.40, 0.50, 0.0)
    lm[4] = (0.40 - gap * 0.25, 0.50, 0.0)
    return FakeHand([(x + dx, y + dy, z) for x, y, z in lm])


class Clock:
    def __init__(self, volume=50):
        self.control = PinchControl(lambda: volume)
        self.t = 0.0

    def show(self, seconds, *hands):
        pinching = set()
        for _ in range(round(seconds * 30)):
            pinching = self.control.update(list(hands), self.t, aspect=1.0)
            self.t += 1 / 30
        return pinching

    @property
    def volume(self):
        assert self.control.drag
        return self.control.drag.volume


def test_engages_after_hold_at_the_current_volume():
    c = Clock()
    assert c.show(0.07, pinch()) == {"Right"}
    assert c.control.drag is None
    c.show(0.2, pinch())
    assert c.volume == 50


def test_volume_is_absolute_from_the_anchor():
    c = Clock()
    c.show(0.5, pinch())
    c.show(0.5, pinch(dx=0.25))  # one palm to the right
    assert c.volume == 80  # the first quarter palm is the dead zone
    c.show(0.5, pinch(dx=0.25))  # holding there adds nothing
    assert c.volume == 80
    c.show(0.5, pinch(dx=-0.25))
    assert c.volume == 20
    c.show(0.5, pinch())
    assert c.volume == 50


def test_volume_is_clamped():
    c = Clock(volume=190)
    c.show(0.5, pinch())
    c.show(0.5, pinch(dx=0.3))
    assert c.volume == 200
    c.show(0.5, pinch(dx=-3))
    assert c.volume == 0


def test_opening_ends_the_drag_without_nudging_it():
    c = Clock()
    c.show(0.5, pinch())
    c.show(0.5, pinch(dx=0.25))
    c.show(0.2, pinch(dx=0.4, gap=0.33))  # in between: frozen
    assert c.volume == 80
    c.show(0.1, pinch(gap=0.8))
    assert c.control.drag is None


def test_pulling_down_asks_for_play_pause_without_touching_the_volume():
    c = Clock()
    c.show(0.5, pinch())
    c.show(0.5, pinch(dx=0.03, dy=0.3))
    assert c.control.drag and c.control.drag.mode == "play_pause"
    c.show(0.5, pinch(dx=0.3, dy=0.3))  # sideways afterwards does nothing
    assert c.control.drag.mode == "play_pause"
    assert c.volume == 50


def test_sideways_first_locks_out_play_pause():
    c = Clock()
    c.show(0.5, pinch())
    c.show(0.5, pinch(dx=0.25))
    c.show(0.5, pinch(dx=0.25, dy=0.4))
    assert c.control.drag and c.control.drag.mode == "volume"
    assert c.volume == 80


def test_a_small_dip_or_pulling_up_does_nothing():
    for dy in (0.05, -0.4):
        c = Clock()
        c.show(0.5, pinch())
        c.show(0.5, pinch(dy=dy))
        assert c.control.drag and c.control.drag.mode is None
        assert c.volume == 50


def test_fist_and_open_hand_are_not_pinches():
    fist = FakeHand(make_hand(thumb_up=False, index=False, middle=False, ring=False, pinky=False))
    fist.landmarks[4] = fist.landmarks[8]
    for hand in (fist, FakeHand(make_hand())):
        c = Clock()
        assert c.show(1, hand) == set()
        assert c.control.drag is None


def test_lost_hand_ends_the_drag_after_a_moment():
    c = Clock()
    c.show(0.5, pinch())
    c.show(0.1)
    assert c.control.drag
    c.show(0.4)
    assert c.control.drag is None
