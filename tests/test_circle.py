import math

from gesture.circle import CircleDetector, tip_and_size


def run_circle(
    det, revs, *, clockwise=True, radius=0.5, size=1.0, fps=30, rev_per_s=1.0, center=(3.0, 2.0)
):
    """Drive the detector around a circle; radius is in hand sizes. Returns all events.

    Image y points down, so a growing angle goes right -> down -> left -> up: clockwise on screen.
    """
    events = []
    frames = int(revs * fps / rev_per_s)
    sign = 1 if clockwise else -1
    for i in range(frames):
        t = i / fps
        a = sign * 2 * math.pi * rev_per_s * t
        point = (center[0] + radius * size * math.cos(a), center[1] + radius * size * math.sin(a))
        events += det.update(point, size, t)
    return events


def test_clockwise_circle_gives_cw_ticks():
    ev = run_circle(CircleDetector(), 2, clockwise=True)
    assert set(ev) == {"circle_cw"}
    assert 14 <= len(ev) <= 16  # 2 turns / 45 deg = 16 ticks, minus warm-up


def test_counter_clockwise_circle_gives_ccw_ticks():
    ev = run_circle(CircleDetector(), 2, clockwise=False)
    assert set(ev) == {"circle_ccw"}
    assert 14 <= len(ev) <= 16


def test_independent_of_hand_size_and_position():
    small = run_circle(CircleDetector(), 2, size=0.05, center=(0.3, 0.4))
    big = run_circle(CircleDetector(), 2, size=0.4, center=(0.6, 0.5))
    assert len(small) == len(big)


def test_slow_circle_still_counts():
    ev = run_circle(CircleDetector(), 1, rev_per_s=0.5)
    assert len(ev) >= 6


def test_tiny_circle_is_jitter():
    assert run_circle(CircleDetector(), 3, radius=0.05) == []


def test_straight_line_back_and_forth_gives_nothing():
    det = CircleDetector()
    ev = []
    for i in range(150):
        x = 0.5 * math.sin(2 * math.pi * i / 30)  # side to side, once a second
        ev += det.update((x + 3, 2.0), 1.0, i / 30)
    assert ev == []


def test_direction_change_counts_the_new_direction():
    det = CircleDetector()
    cw = run_circle(det, 1, clockwise=True)
    assert cw and set(cw) == {"circle_cw"}
    # Carry on in the opposite direction without resetting: ccw ticks appear, no stale cw ones.
    ccw = []
    for i in range(60):
        t = 100 + i / 30  # fresh timestamps
        a = -2 * math.pi * t
        ccw += det.update((3 + 0.5 * math.cos(a), 2 + 0.5 * math.sin(a)), 1.0, t)
    assert "circle_ccw" in ccw
    assert ccw.index("circle_ccw") == 0


def noisy(det, path, sigma, frames=150, seed=0):
    import random

    rng = random.Random(seed)
    ev = []
    for i in range(frames):
        x, y = path(i / 30)
        ev += det.update((x + rng.gauss(0, sigma), y + rng.gauss(0, sigma)), 1.0, i / 30)
    return ev


def test_noisy_circle_still_detected():
    path = lambda t: (3 + 0.6 * math.cos(2 * math.pi * t), 2 + 0.6 * math.sin(2 * math.pi * t))
    ev = noisy(CircleDetector(), path, sigma=0.03)
    assert len(ev) >= 20 and set(ev) == {"circle_cw"}


def test_elliptical_circle_detected():
    path = lambda t: (3 + 0.9 * math.cos(2 * math.pi * t), 2 + 0.6 * math.sin(2 * math.pi * t))
    ev = noisy(CircleDetector(), path, sigma=0.0)
    assert len(ev) >= 20 and set(ev) == {"circle_cw"}


def test_noisy_straight_line_gives_nothing():
    path = lambda t: (3 + 0.6 * math.sin(2 * math.pi * t), 2.0)
    assert noisy(CircleDetector(), path, sigma=0.03) == []


def test_still_hand_with_jitter_gives_nothing():
    assert noisy(CircleDetector(), lambda t: (3.0, 2.0), sigma=0.03) == []


def test_hand_lost_resets():
    det = CircleDetector()
    run_circle(det, 0.3)
    assert det.angle != 0
    det.update(None, 1.0, 10.0)
    assert det.angle == 0


def test_gap_in_data_starts_over():
    det = CircleDetector()
    run_circle(det, 0.3)
    det.update((3.0, 2.0), 1.0, 99.0)  # long silence, then a single point
    assert det.angle == 0


def test_tip_and_size_squares_the_axes():
    lm = [(0.0, 0.0, 0.0)] * 21
    lm = list(lm)
    lm[0] = (0.5, 0.9, 0.0)  # wrist
    lm[9] = (0.5, 0.6, 0.0)  # middle knuckle, straight above the wrist
    lm[8] = (0.5, 0.3, 0.0)
    tip, size = tip_and_size(lm, aspect=16 / 9)
    assert abs(size - 0.3) < 1e-9
    assert abs(tip[0] - 0.5 * 16 / 9) < 1e-9
    # Horizontal wrist-to-knuckle distance is scaled by the aspect ratio too.
    lm[9] = (0.6, 0.9, 0.0)
    _, size = tip_and_size(lm, aspect=2.0)
    assert abs(size - 0.2) < 1e-9
