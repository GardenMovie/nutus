from gesture.duck import HeadDuck


class Audio:
    def __init__(self, volume=90):
        self.volume = volume
        self.duck = HeadDuck(lambda: self.volume, self.set)
        self.t = 0.0

    def set(self, volume):
        self.volume = volume

    def look(self, seconds, yaw):
        for _ in range(round(seconds * 30)):
            self.duck.update(yaw, self.t)
            self.t += 1 / 30


def test_turning_away_lowers_and_turning_back_restores():
    a = Audio()
    a.look(1, 45)
    assert a.volume == 18
    a.look(1, 0)
    assert a.volume == 90


def test_a_glance_does_nothing():
    a = Audio()
    a.look(0.15, 45)
    a.look(1, 0)
    assert a.volume == 90


def test_only_positive_yaw_counts():
    a = Audio()
    a.look(1, -45)
    assert a.volume == 90


def test_no_face_keeps_the_current_state():
    a = Audio()
    a.look(1, None)
    assert a.volume == 90
    a.look(1, 45)
    a.look(2, None)
    assert a.volume == 18


def test_a_manual_change_while_away_is_kept():
    a = Audio()
    a.look(1, 45)
    a.volume = 50
    a.look(1, 0)
    assert a.volume == 50


def test_restore_on_exit():
    a = Audio()
    a.look(1, 45)
    a.duck.restore()
    assert a.volume == 90
