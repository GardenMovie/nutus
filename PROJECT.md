# Gesture control for Linux

Use a webcam to detect hand and head movements, turn them into events, and map those events to any command (switch workspaces, open apps, and so on).

## Goals

- Reliable enough for daily use. Few false triggers matters more than many gestures.
- Recognition and actions are decoupled: the recognizer knows nothing about what an event does.
- Bindings are changed by editing a config file, not code.
- Everything runs locally. No frames leave the machine or get saved unless recording is explicitly turned on.

## Non-goals (for now)

- Mouse cursor control
- Training custom gesture models
- Support for compositors other than Hyprland (commands live in config, so others can work later)

## Environment

| Item | Value |
|---|---|
| OS | Linux (zen kernel), `pacman`-style system assumed, verify |
| Session | Wayland, Hyprland |
| CPU | AMD Ryzen 7 5800X3D |
| GPU | AMD Radeon RX 7600 series. Target CPU inference. |
| System Python | 3.14 |
| Installed | `v4l2-ctl`, `hyprctl`, `ydotool`, `xdotool` |
| Not found | `uv`, any `/dev/video*` camera device |

Check before writing code:

1. A camera shows up in `v4l2-ctl --list-devices`. If not, stop and ask the user.
2. Which Python versions the current MediaPipe release supports. The expectation is to use `uv` with Python 3.12.
3. The Hyprland version and config format, which determine the `hyprctl dispatch` syntax.

Ask before installing system packages.

## Stack

- Python, managed with `uv`
- MediaPipe for hand and face landmarks
- OpenCV for capture and the preview window
- TOML for config, JSON lines over a Unix socket for events
- `pytest` for tests

## Project management

| Concern | Choice | Status |
|---|---|---|
| Python version and dependencies | `uv`, with `.python-version` and a committed `uv.lock` | In place |
| Linting and formatting | `ruff` | In place |
| Type checking | `mypy` | In place |
| Tests | `pytest`, using synthetic landmarks so no camera is needed | In place |
| CI | GitHub Actions running lint, type checks and tests on each pull request | Written, not yet run on GitHub |
| Packaging | An installable package with `nutus` commands, so the systemd units don't depend on the source folder | Milestone 6 |
| Changes | Short branches and pull requests, even when working alone | To adopt |
| Docs | `README.md` for setup and usage, alongside `PROJECT.md` and `DEVLOG.md` | `README.md` to add |

## Architecture

```
camera -> tracker -> recognizer -> event socket -> dispatcher -> commands
```

Two processes:

- **Daemon:** capture, tracking and recognition. Publishes events on a Unix socket in `$XDG_RUNTIME_DIR`, readable only by the user. Supports several subscribers.
- **Dispatcher:** subscribes, looks up each event in the config and runs the bound command without blocking.

The recognizer takes landmarks and timestamps as input, with no camera or MediaPipe dependency, so it can be tested with recorded or synthetic data.

### Event format

One JSON object per line:

```json
{"ts": 1790000000.0, "event": "swipe_left", "source": "right_hand", "confidence": 0.93}
```

### Config

Illustrative only. Verify the command syntax against the installed Hyprland.

```toml
[camera]
device = 0

[recognizer]
arm_hold_ms = 500
armed_window_ms = 2500
pose_hold_ms = 250

[bindings]
swipe_left  = "hyprctl dispatch workspace e+1"
swipe_right = "hyprctl dispatch workspace e-1"
victory     = "firefox"
```

The timing values are starting points to tune.

## Gestures

| Event | Type | Notes |
|---|---|---|
| `open_palm` held | Static | Arms the system, only with the palm toward the camera. Does not run a command. |
| `fingers_1` to `fingers_5` | Static | Milestone 2. Number of fingers up. |
| Pinch and drag | Continuous | Thumb and index pinched, other three closed. Right raises the volume, left lowers it, measured from where the pinch started. Pulling down instead plays or pauses. Needs no arming. |
| `swipe_left`, `swipe_right` | Motion | Milestone 4. Directions are from the user's point of view, so account for camera mirroring. |
| Head facing away | Head pose | Milestone 5. Pauses recognition. |

## False trigger rules

- Commands fire only while armed. The exception is pinch-and-drag, which must be held before it engages.
- A static pose must be stable for `pose_hold_ms`.
- Arming is one shot: one gesture within `armed_window_ms` fires and disarms. With no gesture, it disarms.
- A pose that armed or fired must be released before it counts again.
- Measure distances relative to hand size so behavior doesn't depend on distance from the camera.
- Head movement arms or pauses, and does not run commands. The exception is lowering the volume to 20% while the head is turned past +40 yaw, restored on return.

## Milestones

Finish and demonstrate each one before starting the next.

1. **Preview:** window showing the camera feed, landmarks and frame rate.
   Done when hands are tracked at the user's normal sitting position.
2. **Static poses:** recognizer with arming, hold and release, printing events.
   Done when each pose emits exactly one event per deliberate gesture.
3. **Dispatcher:** event socket, config file and command execution, with a `--dry-run` flag.
   Done when a pose switches a workspace and another opens an app.
4. **Swipes.**
   Done when swipes work in both directions and returning the hand doesn't fire the opposite one.
5. **Head pose** pause.
6. **Service:** systemd user units, and a command to toggle the camera that can be bound to a Hyprland hotkey. Off means the camera is released.

## Logging and testing

- From milestone 2, log every event with a timestamp, and whether it was armed, fired or suppressed (with the reason).
- Provide a way to save landmark sequences (not video) and replay them through the recognizer.
- Unit test the arming, hold and release logic with synthetic input.
- Real-camera behavior needs the user to check it. Say what to try and what should happen, and don't report it as working until the user confirms.

## Content series

The user plans to post about this build on LinkedIn, so:

- The preview window should look clear on video: landmarks, current state (idle, armed) and the last event.
- Keep notes in `DEVLOG.md` on what failed and how it was fixed.
- At each milestone, remind the user to record a clip, including the failures.
