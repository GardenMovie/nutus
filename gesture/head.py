"""MediaPipe face tracking, reduced to head pose (yaw/pitch/roll)."""

import math
from dataclasses import dataclass
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks.python import BaseOptions
from mediapipe.tasks.python.vision import (
    FaceLandmarker,
    FaceLandmarkerOptions,
    FaceLandmarksConnections,
    RunningMode,
)

MODEL_PATH = Path(__file__).resolve().parent.parent / "models" / "face_landmarker.task"

FACE_OVAL = [(c.start, c.end) for c in FaceLandmarksConnections.FACE_LANDMARKS_FACE_OVAL]
NOSE_TIP = 1


@dataclass
class Head:
    """Head pose in degrees, on the mirrored (selfie) frame.

    yaw: positive = turned toward the right of the screen. pitch: positive = looking up.
    roll: positive = tilted clockwise on screen.
    """

    yaw: float
    pitch: float
    roll: float
    landmarks: list[tuple[float, float, float]]  # 478 normalized points
    # Eye closure, 0 = open, 1 = closed. Left/right are the user's own eyes.
    blink_left: float = 0.0
    blink_right: float = 0.0


class EyeState:
    """Debounces blink scores into open/closed with hysteresis, and times closures."""

    def __init__(self, close_at: float = 0.6, open_at: float = 0.4):
        self.close_at = close_at
        self.open_at = open_at
        self.closed = False
        self._closed_since: float | None = None

    def update(self, head: Head | None, now: float) -> bool:
        """Feed the latest head (None = no face). Returns True while eyes are closed."""
        if head is None:
            self.closed, self._closed_since = False, None
            return False
        score = (head.blink_left + head.blink_right) / 2  # both eyes must close
        if not self.closed and score >= self.close_at:
            self.closed, self._closed_since = True, now
        elif self.closed and score <= self.open_at:
            self.closed, self._closed_since = False, None
        return self.closed

    def closed_for(self, now: float) -> float:
        """Seconds the eyes have been closed, 0 if open."""
        return 0.0 if self._closed_since is None else now - self._closed_since


def pose_from_matrix(m: np.ndarray) -> tuple[float, float, float]:
    """Yaw, pitch, roll in degrees from MediaPipe's 4x4 face transformation matrix."""
    r = np.array(m, dtype=float)[:3, :3]
    r = r / np.linalg.norm(r, axis=0)  # drop any scale
    yaw = math.degrees(math.atan2(r[0, 2], r[2, 2]))
    pitch = math.degrees(math.asin(max(-1.0, min(1.0, r[1, 2]))))
    roll = math.degrees(math.atan2(r[1, 0], r[1, 1]))
    return yaw, pitch, roll


class HeadTracker:
    def __init__(self, model_path: Path = MODEL_PATH):
        if not model_path.exists():
            raise FileNotFoundError(f"Face model not found at {model_path}")
        options = FaceLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(model_path)),
            running_mode=RunningMode.VIDEO,
            num_faces=1,
            output_facial_transformation_matrixes=True,
            output_face_blendshapes=True,
        )
        self._landmarker = FaceLandmarker.create_from_options(options)

    def process(self, frame_bgr, timestamp_ms: int) -> Head | None:
        """Track the head in a mirrored frame. Returns None if no face is found."""
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        result = self._landmarker.detect_for_video(image, timestamp_ms)
        if not result.face_landmarks:
            return None
        yaw, pitch, roll = pose_from_matrix(result.facial_transformation_matrixes[0])
        lms = [(p.x, p.y, p.z) for p in result.face_landmarks[0]]
        shapes = {c.category_name: c.score for c in result.face_blendshapes[0]}
        return Head(
            yaw=yaw,
            pitch=pitch,
            roll=roll,
            landmarks=lms,
            blink_left=shapes.get("eyeBlinkLeft", 0.0),
            blink_right=shapes.get("eyeBlinkRight", 0.0),
        )

    def close(self) -> None:
        self._landmarker.close()
