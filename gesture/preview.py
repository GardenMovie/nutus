"""Camera preview with hand landmarks, recognizer state and frame rate.

Open palm arms, then 1-5 fingers up fires an event. A held pinch drags the volume left or right.
Events are printed as JSON lines.

Run: uv run python -m gesture.preview [--device 0] [--width 1280 --height 720]
Press q or Esc in the window to quit.
"""

import argparse
import json
import subprocess
import time
from dataclasses import asdict, replace

import cv2

from gesture.duck import HeadDuck
from gesture.fingers import down_fingers, finger_ratios, palm_facing, thumb_spread
from gesture.head import FACE_OVAL, NOSE_TIP, Head, HeadTracker
from gesture.pinch import Drag, PinchControl, pinch_gap
from gesture.recognizer import Recognizer
from gesture.tracker import HAND_CONNECTIONS, Hand, HandTracker

HEAD = (255, 200, 80)
BONE = (255, 255, 255)
JOINT = (80, 220, 120)
TIP = (60, 60, 255)
FINGERTIPS = {4, 8, 12, 16, 20}


def put_text(
    frame,
    text: str,
    org: tuple[int, int],
    scale: float,
    color: tuple[int, int, int],
    shade: float = 0.2,
) -> None:
    """Outlined text on a black box (`shade` opaque), readable over a bright background."""
    x, y = org
    (tw, th), base = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, 2)
    h, w = frame.shape[:2]
    x0, x1 = max(x - 6, 0), min(x + tw + 6, w)
    y0, y1 = max(y - th - 6, 0), min(y + base + 2, h)
    if x0 < x1 and y0 < y1:
        box = frame[y0:y1, x0:x1]
        box[:] = cv2.convertScaleAbs(box, alpha=1 - shade)
    cv2.putText(frame, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), 4, cv2.LINE_AA)
    cv2.putText(frame, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, 2, cv2.LINE_AA)


def draw_hand(frame, hand: Hand) -> None:
    h, w = frame.shape[:2]
    pts = [(int(x * w), int(y * h)) for x, y, _ in hand.landmarks]
    for a, b in HAND_CONNECTIONS:
        cv2.line(frame, pts[a], pts[b], BONE, 2, cv2.LINE_AA)
    for i, p in enumerate(pts):
        cv2.circle(
            frame,
            p,
            6 if i in FINGERTIPS else 4,
            TIP if i in FINGERTIPS else JOINT,
            -1,
            cv2.LINE_AA,
        )
    # Label above the wrist.
    wx, wy = pts[0]
    put_text(frame, f"{hand.label} {hand.score:.0%}", (wx - 40, wy + 30), 0.7, (255, 255, 255))


def draw_head(frame, head: Head) -> None:
    h, w = frame.shape[:2]
    pts = [(int(x * w), int(y * h)) for x, y, _ in head.landmarks]
    for a, b in FACE_OVAL:
        cv2.line(frame, pts[a], pts[b], HEAD, 2, cv2.LINE_AA)
    cv2.circle(frame, pts[NOSE_TIP], 6, HEAD, -1, cv2.LINE_AA)


def draw_debug(frame, hands: list[Hand]) -> None:
    """Raw finger metrics per hand, for tuning: five ratios (thumb..pinky) and the thumb spread."""
    h = frame.shape[0]
    for i, hand in enumerate(hands):
        r = finger_ratios(hand.landmarks)
        text = (
            f"{hand.label[0]} "
            + " ".join(f"{v:.2f}" for v in r)
            + f" | spread {thumb_spread(hand.landmarks):.2f}"
            + f" | pinch {pinch_gap(hand.landmarks, frame.shape[1] / h):.2f}"
            + (
                " | palm"
                if palm_facing(hand.landmarks, hand.label, frame.shape[1] / h)
                else " | back"
            )
        )
        put_text(frame, text, (14, h - 20 - i * 32), 0.8, (0, 255, 255))


def draw_down_fingers(frame, labels: list[str]) -> None:
    """Only fingers that are down are listed, top right."""
    w = frame.shape[1]
    for i, text in enumerate(labels):
        y = 32 + i * 32
        x = w - 14 - cv2.getTextSize(f"{text} down", cv2.FONT_HERSHEY_SIMPLEX, 0.9, 2)[0][0]
        put_text(frame, f"{text} down", (x, y), 0.9, (80, 80, 255))


def draw_hud(frame, fps: float, hands: int, head: Head | None, head_enabled: bool) -> None:
    lines = [f"FPS {fps:4.1f}", f"Hands {hands}"]
    if head_enabled:
        if head:
            lines.append(
                f"Head yaw {head.yaw:+4.0f}  pitch {head.pitch:+4.0f}  roll {head.roll:+4.0f}"
            )
        else:
            lines.append("Head: no face")
    for i, line in enumerate(lines):
        put_text(frame, line, (14, 32 + i * 32), 0.9, (255, 255, 255))


STATE_COLORS = {"idle": (255, 255, 255), "armed": (80, 220, 120)}


def draw_state(frame, state: str, remaining: float, last_event: str) -> None:
    """Recognizer state and last event, large and centred at the top so it reads on video."""
    w = frame.shape[1]
    title = state.upper() if state == "idle" else f"{state.upper()} {remaining:.1f}s"
    lines = [
        (title, 1.4, STATE_COLORS[state], 0.6),  # darker box: the state has to read on a phone
        (f"Last: {last_event}", 0.9, (255, 255, 255), 0.2),
    ]
    y = 48
    for text, scale, color, shade in lines:
        tw = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, 2)[0][0]
        put_text(frame, text, ((w - tw) // 2, y), scale, color, shade)
        y += 44


def switch_workspace(n: int) -> None:
    """Crude stand-in for the dispatcher. The syntax is for Hyprland's Lua config."""
    cmd = ["hyprctl", "dispatch", f"hl.dsp.focus({{ workspace = {n} }})"]
    try:
        result = subprocess.run(cmd, check=False, capture_output=True, text=True, timeout=1)
    except (OSError, subprocess.TimeoutExpired) as e:
        print(f"Workspace switch failed: {e}", flush=True)
        return
    if result.stdout.strip() != "ok":
        print(f"Workspace switch failed: {(result.stdout + result.stderr).strip()}", flush=True)


SINK = "@DEFAULT_AUDIO_SINK@"


def read_volume() -> int | None:
    """Current volume in percent, or None if it can't be read."""
    try:
        out = subprocess.run(
            ["wpctl", "get-volume", SINK], check=True, capture_output=True, text=True, timeout=1
        ).stdout
        return round(float(out.split()[1]) * 100)  # "Volume: 0.45"
    except (OSError, subprocess.SubprocessError, IndexError, ValueError) as e:
        print(f"Could not read the volume: {e}", flush=True)
        return None


def set_volume(percent: int) -> None:
    cmd = ["wpctl", "set-volume", SINK, f"{percent}%"]
    try:
        subprocess.run(cmd, check=True, capture_output=True, timeout=1)
    except (OSError, subprocess.SubprocessError) as e:
        print(f"Could not set the volume: {e}", flush=True)


def play_pause() -> None:
    try:
        subprocess.run(["playerctl", "play-pause"], check=True, capture_output=True, timeout=1)
    except (OSError, subprocess.SubprocessError) as e:
        print(f"Could not play or pause: {e}", flush=True)


def draw_drag(frame, drag: Drag, max_volume: int) -> None:
    """The string from the anchor to the pinch, and a volume bar unless it was pulled down."""
    h, w = frame.shape[:2]
    ax, ay = int(drag.anchor[0] * w), int(drag.anchor[1] * h)
    px, py = int(drag.point[0] * w), int(drag.point[1] * h)
    color = (0, 220, 255)
    if drag.mode == "play_pause":
        cv2.line(frame, (ax - 30, ay), (ax + 30, ay), (255, 255, 255), 3, cv2.LINE_AA)
        cv2.line(frame, (ax, ay), (ax, py), color, 4, cv2.LINE_AA)
        cv2.circle(frame, (ax, py), 12, color, -1, cv2.LINE_AA)
        put_text(frame, "PLAY / PAUSE", (ax + 24, py + 8), 0.9, color)
        return
    cv2.line(frame, (ax, ay - 30), (ax, ay + 30), (255, 255, 255), 3, cv2.LINE_AA)  # anchor
    cv2.line(frame, (ax, ay), (px, ay), color, 4, cv2.LINE_AA)
    cv2.circle(frame, (px, ay), 12, color, -1, cv2.LINE_AA)
    put_text(frame, f"{drag.volume - drag.start_volume:+d}", (px - 20, ay - 24), 0.8, color)

    x0, x1, y = w // 4, 3 * w // 4, h - 100
    fill = x0 + (x1 - x0) * drag.volume // max_volume
    full = x0 + (x1 - x0) * 100 // max_volume
    cv2.rectangle(frame, (x0, y), (x1, y + 20), (40, 40, 40), -1)
    cv2.rectangle(frame, (x0, y), (fill, y + 20), color, -1)
    cv2.line(frame, (full, y - 6), (full, y + 26), (255, 255, 255), 2)  # 100% mark
    put_text(frame, f"Volume {drag.volume}%", (x0, y - 14), 0.9, (255, 255, 255))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--height", type=int, default=720)
    parser.add_argument(
        "--debug", action="store_true", help="show raw finger metrics at the bottom"
    )
    parser.add_argument(
        "--switch", action="store_true", help="switch to Hyprland workspace 1-5 on fired events"
    )
    parser.add_argument(
        "--volume", action="store_true", help="turn on pinch controls: volume and play/pause"
    )
    parser.add_argument(
        "--duck",
        action="store_true",
        help="lower the volume while your head is turned past +40 yaw",
    )
    parser.add_argument("--no-head", action="store_true", help="skip head tracking")
    parser.add_argument(
        "--head-every", type=int, default=1, help="run head tracking every N frames"
    )
    args = parser.parse_args()
    if args.duck and args.no_head:
        parser.error("--duck needs head tracking, so it can't be used with --no-head")

    cap = cv2.VideoCapture(args.device, cv2.CAP_V4L2)
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter.fourcc(*"MJPG"))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)
    cap.set(cv2.CAP_PROP_FPS, 30)
    if not cap.isOpened():
        raise SystemExit(f"Could not open camera device {args.device}")

    tracker = HandTracker()
    head_tracker = None if args.no_head else HeadTracker()
    head: Head | None = None
    recognizer = Recognizer()
    last_event = "-"
    pinch = PinchControl(read_volume)
    sent_volume: int | None = None
    duck = HeadDuck(read_volume, set_volume) if args.duck else None
    frame_no = 0
    start = time.monotonic()
    fps, last = 0.0, start
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                print("Camera read failed, stopping")
                break
            frame = cv2.flip(frame, 1)  # mirror, so on-screen motion matches the user's
            now = time.monotonic()
            ts = int((now - start) * 1000)
            hands = tracker.process(frame, ts)
            if head_tracker and frame_no % args.head_every == 0:
                head = head_tracker.process(frame, ts)
            frame_no += 1

            dt = now - last
            last = now
            if dt > 0:
                fps = 0.9 * fps + 0.1 / dt if fps else 1 / dt  # smoothed

            if duck and not pinch.drag:
                duck.update(head.yaw if head else None, now)
            was_dragging = pinch.drag
            was_mode = was_dragging.mode if was_dragging else None
            pinching = (
                pinch.update(hands, now, frame.shape[1] / frame.shape[0]) if args.volume else set()
            )
            drag = pinch.drag
            if drag and not was_dragging:
                recognizer.disarm()
                sent_volume = drag.volume
                last_event = "pinch"
                print(json.dumps({"ts": round(time.time(), 3), "event": "pinch_start"}), flush=True)
            if drag and drag.volume != sent_volume:
                set_volume(drag.volume)
                sent_volume = drag.volume
                if duck:
                    duck.forget()  # a volume set by hand replaces the saved one
            if drag and drag.mode == "play_pause" and was_mode != "play_pause":
                last_event = "play_pause"
                print(json.dumps({"ts": round(time.time(), 3), "event": "play_pause"}), flush=True)
                play_pause()
            if was_dragging and not drag:
                end = {"ts": round(time.time(), 3), "event": "pinch_end"}
                print(json.dumps(end | {"volume": was_dragging.volume}), flush=True)

            # A pinching hand is not a finger count.
            posing = [hand for hand in hands if hand.label not in pinching]
            for record in recognizer.update(posing, now, frame.shape[1] / frame.shape[0]):
                # The recognizer runs on the monotonic clock; the log uses wall-clock time.
                print(json.dumps(asdict(replace(record, ts=round(time.time(), 3)))), flush=True)
                if record.status != "suppressed":
                    last_event = f"{record.event} ({record.status})"
                if args.switch and record.status == "fired":
                    switch_workspace(int(record.event.removeprefix("fingers_")))

            for hand in hands:
                draw_hand(frame, hand)
            if head:
                draw_head(frame, head)
            draw_down_fingers(frame, down_fingers(recognizer.fingers))
            draw_state(frame, recognizer.state(now), recognizer.remaining(now), last_event)
            if drag:
                draw_drag(frame, drag, pinch.max_volume)
            if duck and duck.saved is not None:
                text = f"Looking away: volume lowered from {duck.saved}%"
                put_text(frame, text, (14, 140), 0.9, (0, 220, 255))
            if args.debug:
                draw_debug(frame, hands)
            draw_hud(frame, fps, len(hands), head, head_tracker is not None)
            cv2.imshow("gesture preview", frame)
            if cv2.waitKey(1) & 0xFF in (ord("q"), 27):
                break
    finally:
        if duck:
            duck.restore()  # don't leave the volume low after quitting
        tracker.close()
        if head_tracker:
            head_tracker.close()
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
