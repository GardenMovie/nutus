"""Lower the volume while the head is turned away. Pure logic: audio is passed in as functions.

Past `yaw_limit` the current volume is saved and set to `share` of it. Coming back under the limit
restores it. Each change needs the head to stay on that side for `hold_ms`, so a yaw hovering at
the limit doesn't flap. With no face in view, nothing changes.
"""

from collections.abc import Callable


class HeadDuck:
    def __init__(
        self,
        read_volume: Callable[[], int | None],
        set_volume: Callable[[int], None],
        yaw_limit: float = 30.0,
        share: float = 0.2,
        hold_ms: int = 500,
    ):
        self.read_volume = read_volume
        self.set_volume = set_volume
        self.yaw_limit = yaw_limit
        self.share = share
        self.hold = hold_ms / 1000
        self.saved: int | None = None  # volume to go back to, while ducked
        self._lowered = 0
        self._away = False  # debounced side of the limit
        self._since: float | None = None  # when the head was first seen on the other side

    def update(self, yaw: float | None, now: float) -> None:
        """Feed one frame. yaw=None means no face."""
        if yaw is None or (yaw > self.yaw_limit) == self._away:
            self._since = None
            return
        if self._since is None:
            self._since = now
        if now - self._since < self.hold:
            return
        self._away = not self._away
        self._since = None
        if self._away:
            self._duck()
        else:
            self.restore()

    def _duck(self) -> None:
        volume = self.read_volume()
        if volume is None:
            return
        self.saved = volume
        self._lowered = round(volume * self.share)
        self.set_volume(self._lowered)

    def restore(self) -> None:
        """Put the saved volume back, unless something else has changed the volume since."""
        if self.saved is not None and self.read_volume() == self._lowered:
            self.set_volume(self.saved)
        self.saved = None

    def forget(self) -> None:
        """Keep whatever the volume is now, such as after the user sets it by hand."""
        self.saved = None
