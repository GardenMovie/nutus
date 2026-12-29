# nutus

Control your computer with hand gestures and head movement, using a webcam.

> **Work in progress.** This is an early project. Gestures, options and behavior may change,
> and some things will be rough. Right now everything runs through a preview window.

## What it does

| Input | Result | Needs |
| --- | --- | --- |
| Hold an open palm, facing the camera | Arms the recognizer for a short window | |
| While armed, hold up 1 to 5 fingers | Prints a `fingers_<n>` event | |
| The same, with `--switch` | Also switches to Hyprland workspace 1 to 5 | `hyprctl` |
| Pinch and drag sideways, with `--volume` | Changes the volume (up to 200%) | `wpctl` |
| Pinch and pull down, with `--volume` | Play/pause | `playerctl` |
| Turn your head well to the right, with `--duck` | Lowers the volume until you turn back | `wpctl` |

For a pinch, touch your thumb to your index finger and keep the other three fingers closed.

## Privacy

**Your camera is on and in use the whole time the program is running**, including while the
recognizer is idle. It is released when you quit (press `q` or `Esc` in the preview window).

- Camera frames are processed on your machine. This project's code does not upload them or save
  them to disk.
- Events are printed to the terminal as JSON lines. They are not written to a file unless you
  redirect the output yourself.
- **MediaPipe, the Google library used for hand and face tracking, sends usage and performance
  metrics to Google.** Its
  [privacy notice](https://developers.google.com/edge/mediapipe/solutions/privacy) says that
  images and video stay on the device, but the metrics are still sent. This project does not turn
  that off, and I know of no documented setting that does. If it matters to you, block the
  program's network access with a firewall.

## Setup

### Requirements

- Linux (the camera is opened through V4L2)
- A webcam
- [uv](https://docs.astral.sh/uv/)
- Optional, depending on the options you use: Hyprland (`hyprctl`, with its Lua config),
  WirePlumber (`wpctl`) and `playerctl`

### Install

```sh
git clone https://github.com/GardenMovie/nutus.git
cd nutus
uv sync
```

uv installs Python 3.12 and the dependencies.

### Download the models

The MediaPipe model files are not in the repo. Download them into `models/`:

```sh
mkdir -p models
curl -fL -o models/hand_landmarker.task \
  https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task
curl -fL -o models/face_landmarker.task \
  https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task
```

The face model is not needed if you always run with `--no-head`.

### Run

```sh
uv run python -m gesture.preview
```

With no options it only shows the preview and prints events. Add options to let it act:

```sh
uv run python -m gesture.preview --volume --switch --duck
```

| Option | Effect |
| --- | --- |
| `--device N` | Use a different camera (default 0) |
| `--width`, `--height` | Capture size (default 1280x720) |
| `--volume` | Pinch controls: volume and play/pause |
| `--switch` | Switch Hyprland workspaces on finger events |
| `--duck` | Lower the volume while your head is turned to the right |
| `--no-head` | Skip head tracking |
| `--head-every N` | Run head tracking every N frames |
| `--debug` | Show raw finger measurements |

## Development

```sh
uv run pytest
uv run ruff check .
uv run ruff format --check .
uv run mypy
```

The tests use synthetic landmarks, so they need no camera or models.

## License

[GPL-3.0-or-later](LICENSE)
