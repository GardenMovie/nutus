"""Wrist twist (doorknob turn) from 3D hand landmarks. Pure logic: no camera, no MediaPipe."""

import math
from collections.abc import Sequence

import numpy as np

WRIST, INDEX_MCP, MIDDLE_MCP, PINKY_MCP = 0, 5, 9, 17


def twist_angle(world: Sequence[tuple[float, float, float]]) -> float | None:
    """Rotation of the knuckle line around the wrist-to-middle-knuckle axis, in degrees.

    0 or 180 means the knuckle line lies flat to the camera (palm or back facing it), and
    +-90 means it points along the view (hand seen edge-on). Takes 3D "world" landmarks, so
    the frame's aspect ratio doesn't matter. Returns None when the fingers point at the camera,
    where the angle is undefined.
    """
    p = np.array(world, dtype=float)
    axis = p[MIDDLE_MCP] - p[WRIST]
    length = np.linalg.norm(axis)
    if length < 1e-6:
        return None
    axis /= length
    flat = np.cross((0.0, 0.0, 1.0), axis)  # across the hand, parallel to the image plane
    if np.linalg.norm(flat) < 0.2:
        return None
    flat /= np.linalg.norm(flat)
    depth = np.cross(axis, flat)
    knuckles = p[PINKY_MCP] - p[INDEX_MCP]
    return math.degrees(math.atan2(knuckles @ depth, knuckles @ flat))
