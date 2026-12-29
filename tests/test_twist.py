import math

from gesture.twist import twist_angle


def hand(deg, axis="x"):
    """A hand twisted by `deg`, fingers pointing along the image x axis or up (-y)."""
    c, s = math.cos(math.radians(deg)), math.sin(math.radians(deg))
    lm = [(0.0, 0.0, 0.0)] * 21
    if axis == "x":
        lm[9] = (0.09, 0.0, 0.0)
        lm[5], lm[17] = (0.09, -0.03 * c, -0.03 * s), (0.09, 0.03 * c, 0.03 * s)
    else:
        lm[9] = (0.0, -0.09, 0.0)
        lm[5], lm[17] = (-0.03 * c, -0.09, -0.03 * s), (0.03 * c, -0.09, 0.03 * s)
    return lm


def test_angle_follows_the_twist():
    for axis in ("x", "y"):
        base = twist_angle(hand(0, axis))
        assert base is not None
        for deg in (-60, -30, 30, 60):
            turned = twist_angle(hand(deg, axis))
            assert turned is not None
            assert abs((turned - base + 180) % 360 - 180 - deg) < 1e-6


def test_fingers_pointing_at_the_camera_give_nothing():
    lm = [(0.0, 0.0, 0.0)] * 21
    lm[9] = (0.0, 0.0, -0.09)
    assert twist_angle(lm) is None
