from dataclasses import dataclass

from gesture.fingers import FingerState, FingerTracker, down_fingers, finger_ratios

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
    lm[4] = (0.22, 0.62, 0.0) if thumb_up else (0.52, 0.70, 0.0)  # folded across the palm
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
    # Real readings: ratio ~1.1 relaxed or stuck out, 0.6 tucked, 0.69 in a fist.
    # With the pinky base at (0.6, 0.65) and the thumb IP at (0.30, 0.72), the tip's x sets the ratio.
    def thumb_ratio_hand(ratio):
        lm = make_hand()
        base = ((0.6 - 0.30) ** 2 + (0.65 - 0.72) ** 2) ** 0.5
        lm[4] = (0.6 - ratio * base, 0.65, 0.0)
        assert abs(finger_ratios(lm)[0] - ratio) < 0.01
        return lm

    assert FingerState().update(thumb_ratio_hand(1.1))[0] is True
    assert FingerState().update(thumb_ratio_hand(0.69))[0] is False
    assert FingerState().update(thumb_ratio_hand(0.6))[0] is False
    # And it flips with the thumb's own hysteresis: 1.1 up, 0.9 (in between) stays up.
    s = FingerState()
    assert s.update(thumb_ratio_hand(1.1))[0] is True
    assert s.update(thumb_ratio_hand(0.9))[0] is True
    assert s.update(thumb_ratio_hand(0.7))[0] is False
    assert s.update(thumb_ratio_hand(0.9))[0] is False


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
