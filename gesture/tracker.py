"""MediaPipe hand tracking. Turns a BGR frame into plain landmark data."""

from dataclasses import dataclass, field
from pathlib import Path

import cv2
import mediapipe as mp
from mediapipe.tasks.python import BaseOptions
from mediapipe.tasks.python.vision import (
    HandLandmarker,
    HandLandmarkerOptions,
    HandLandmarksConnections,
    RunningMode,
)

MODEL_PATH = Path(__file__).resolve().parent.parent / "models" / "hand_landmarker.task"

# (start, end) index pairs for drawing the hand skeleton.
HAND_CONNECTIONS = [(c.start, c.end) for c in HandLandmarksConnections.HAND_CONNECTIONS]


@dataclass
class Hand:
    """One tracked hand. Landmarks are 21 normalized (x, y, z) points."""

    label: str  # "Left" / "Right", from the user's point of view
    score: float
    landmarks: list[tuple[float, float, float]]
    # The same 21 points in metres around the hand's centre, for measuring angles in 3D.
    world: list[tuple[float, float, float]] = field(default_factory=list)


class HandTracker:
    def __init__(self, num_hands: int = 2, model_path: Path = MODEL_PATH):
        if not model_path.exists():
            raise FileNotFoundError(f"Hand model not found at {model_path}")
        options = HandLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(model_path)),
            running_mode=RunningMode.VIDEO,
            num_hands=num_hands,
            min_hand_detection_confidence=0.6,
            min_hand_presence_confidence=0.6,
        )
        self._landmarker = HandLandmarker.create_from_options(options)

    def process(self, frame_bgr, timestamp_ms: int) -> list[Hand]:
        """Track hands in a frame. The frame should already be mirrored (selfie view),
        which is what MediaPipe's handedness labels assume."""
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        result = self._landmarker.detect_for_video(image, timestamp_ms)
        hands = []
        for lms, world, handed in zip(
            result.hand_landmarks, result.hand_world_landmarks, result.handedness
        ):
            hands.append(
                Hand(
                    label=handed[0].category_name,
                    score=handed[0].score,
                    landmarks=[(p.x, p.y, p.z) for p in lms],
                    world=[(p.x, p.y, p.z) for p in world],
                )
            )
        return hands

    def close(self) -> None:
        self._landmarker.close()
