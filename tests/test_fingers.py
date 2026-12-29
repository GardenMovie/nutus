from dataclasses import dataclass

from gesture.fingers import (
    FingerState,
    FingerTracker,
    down_fingers,
    finger_ratios,
    thumb_spread,
)

# Synthetic right-hand-ish layout in normalized image coords, wrist at the bottom, fingers pointing up.
_MCP_X = {"index": 0.45, "middle": 0.50, "ring": 0.55, "pinky": 0.60}
_FINGER_IDX = {"index": 5, "middle": 9, "ring": 13, "pinky": 17}


def make_hand(thumb_up=True, **up):
    """Landmarks for a hand. Keyword args index/middle/ring/pinky default to up (True)."""
    lm = [(0.5, 0.9, 0.0)] * 21
    lm = list(lm)
    for name, base in _FINGER_IDX.items():
        x = _MCP_X[name]
        is_up = up.get(name, True)
        lm[base] = (x, 0.65, 0.0)  # MCP
        lm[base + 1] = (x, 0.55, 0.0)  # PIP
        if is_up:
            lm[base + 2] = (x, 0.47, 0.0)  # DIP
            lm[base + 3] = (x, 0.40, 0.0)  # TIP
        else:
            lm[base + 2] = (x, 0.62, 0.0)  # curled back toward the palm
            lm[base + 3] = (x, 0.68, 0.0)
    lm[1], lm[2] = (0.40, 0.85, 0.0), (0.35, 0.78, 0.0)
    lm[3] = (0.30, 0.72, 0.0)
    lm[4] = (0.22, 0.62, 0.0) if thumb_up else (0.50, 0.69, 0.0)  # moved in over the palm
    return lm


def test_open_hand_all_up():
    assert FingerState().update(make_hand()) == [True] * 5


def test_fist_all_down():
    lm = make_hand(thumb_up=False, index=False, middle=False, ring=False, pinky=False)
    assert FingerState().update(lm) == [False] * 5


def test_single_finger_down():
    assert FingerState().update(make_hand(ring=False)) == [True, True, True, False, True]


def test_ratio_ignores_hand_size():
    lm = make_hand(middle=False)
    small = [(0.5 + (x - 0.5) * 0.3, 0.5 + (y - 0.5) * 0.3, z) for x, y, z in lm]
    for a, b in zip(finger_ratios(lm), finger_ratios(small)):
        assert abs(a - b) < 1e-6


def test_hysteresis_no_flicker_near_threshold():
    s = FingerState(up_at=1.2, down_at=1.0)
    lm = make_hand()
    assert s.update(lm)[1] is True
    # Pull the index tip in until its ratio sits between the thresholds: it must stay up.
    lm[8] = (0.45, 0.52, 0.0)
    assert 1.0 <= finger_ratios(lm)[1] < 1.2
    assert s.update(lm)[1] is True
    # Curl it fully: goes down. Back to the in-between zone: stays down.
    lm[8] = (0.45, 0.68, 0.0)
    assert s.update(lm)[1] is False
    lm[8] = (0.45, 0.52, 0.0)
    assert s.update(lm)[1] is False


def test_thumb_matches_measured_real_hand_values():
    # Real spread readings: 0.38+ open palm, 0.25-0.30 tucked in a peace sign, 0.10-0.15 fist.
    # The index knuckle is at (0.45, 0.65) and the palm is 0.25 long.
    def spread_hand(spread):
        lm = make_hand()
        lm[4] = (0.45 - spread * 0.25, 0.65, 0.0)
        assert abs(thumb_spread(lm) - spread) < 1e-6
        return lm

    assert FingerState().update(spread_hand(0.45))[0] is True
    assert FingerState().update(spread_hand(0.30))[0] is False
    assert FingerState().update(spread_hand(0.12))[0] is False
    # Hysteresis: a reading between the thresholds keeps the previous state.
    s = FingerState()
    assert s.update(spread_hand(0.45))[0] is True
    assert s.update(spread_hand(0.36))[0] is True
    assert s.update(spread_hand(0.32))[0] is False
    assert s.update(spread_hand(0.36))[0] is False


@dataclass
class FakeHand:
    label: str
    landmarks: list


def test_down_fingers_labels_only_down_ones():
    tracker = FingerTracker()
    hands = [
        FakeHand("Left", make_hand(thumb_up=False)),
        FakeHand("Right", make_hand(pinky=False, index=False)),
    ]
    out = down_fingers(tracker.update(hands))
    assert out == ["FINGER 1L", "FINGER 2R", "FINGER 5R"]


def test_all_up_lists_nothing():
    assert down_fingers(FingerTracker().update([FakeHand("Left", make_hand())])) == []


def test_hand_that_leaves_starts_fresh():
    tracker = FingerTracker()
    tracker.update([FakeHand("Left", make_hand(index=False))])
    tracker.update([])
    assert tracker._states == {}
