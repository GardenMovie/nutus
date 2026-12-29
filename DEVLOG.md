# Devlog

What failed and how it was fixed. Newest first.

## 2026-12-29: Scratching my nose armed the system

- **What went wrong:** the back of a hand with all five fingers out counted as an open palm.
- **Fix:** arming now needs the palm toward the camera, worked out from handedness and which way the index and pinky knuckles sit around the wrist. Not yet confirmed on camera.

## 2026-12-29: Wrist twist for volume failed edge-on

- **Tried:** a doorknob twist to control volume, measuring the knuckle line's angle from MediaPipe's 3D world landmarks.
- **What went wrong:** tracking broke down when the hand was seen edge-on.
- **Fix:** dropped rotation. Volume now follows a thumb-and-index pinch dragged left or right, which keeps the hand facing the camera.

## 2026-12-29: A thumb moved inward still counted as up

- **What went wrong:** the thumb was judged by how much it curled, but it mostly moves toward the center of the palm while staying straight.
- **Fix:** judge it by the distance from thumb tip to index knuckle, relative to palm size.

## 2026-12-21: Dropped uv for a plain venv

- uv was chosen so the project could run on Python 3.12, on the assumption that MediaPipe might not support the system's 3.14.
- MediaPipe 1.4.0 works on 3.14.10: tests pass and both landmarker models load and run.
- Tried a plain `venv` with `requirements.txt`, then went back to uv the same day: that setup pinned only direct dependencies and couldn't pin the Python version. uv does both (`uv.lock`, `.python-version`).
- The project stays pinned to Python 3.12.

## 2026-12-15: Glasses break eye open/closed detection

- **Tried:** MediaPipe face blendshapes (`eyeBlinkLeft` / `eyeBlinkRight`) to tell whether the eyes are open or closed, with a 0.6 close / 0.4 reopen hysteresis (`EyeState` in `gesture/head.py`).
- **What went wrong:** with glasses on, the user reports the readings are unreliable. With eyes open, the scores sat at about 0.17-0.23 (median) instead of near 0, and peaks reached 0.62-0.68 in 5 seconds, so thresholds tuned on them would misfire.
- **Status:** not fixed. The preview still shows the raw scores and the open/closed state.
- **Ideas to try:**
  - Per-user calibration: measure the open-eye baseline for a few seconds and set thresholds relative to it.
  - Eye aspect ratio from landmarks (option 2) and compare it against the blendshapes with glasses on.
  - Treat eyes as a weak signal only, never as the sole trigger. Head yaw is the main pause signal for Milestone 5.
  - Test without glasses, to separate "glasses" from "camera angle / looking down".

## 2026-12-15: Setup notes

- `uv init --python 3.12` still built the venv on the system Python 3.14. Fixed with `uv python pin 3.12` and rebuilding `.venv`.
- MediaPipe 1.4.0 has no `mp.solutions`, only the Tasks API. It needs model files, which are downloaded into `models/` (`hand_landmarker.task`, `face_landmarker.task`) and are not part of the pip package.
- Measured cost at 1280x720, 30 fps, CPU only: hands about 0.7 cores, face about 0.6 cores, both together about 1.4 cores.
