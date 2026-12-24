"""Milestone 1: camera preview with hand landmarks and frame rate.

Run: uv run python -m gesture.preview [--device 0] [--width 1280 --height 720]
Press q or Esc in the window to quit.
"""

import argparse
import time

import cv2

from gesture.circle import CircleDetector, tip_and_size
from gesture.fingers import FingerTracker, down_fingers, finger_ratios, thumb_spread
from gesture.head import FACE_OVAL, NOSE_TIP, Head, HeadTracker
from gesture.tracker import HAND_CONNECTIONS, Hand, HandTracker

HEAD = (255, 200, 80)
BONE = (255, 255, 255)
JOINT = (80, 220, 120)
TIP = (60, 60, 255)
FINGERTIPS = {4, 8, 12, 16, 20}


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
    text = f"{hand.label} {hand.score:.0%}"
    cv2.putText(
        frame, text, (wx - 40, wy + 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 4, cv2.LINE_AA
    )
    cv2.putText(
        frame,
        text,
        (wx - 40, wy + 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )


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
        )
        y = h - 20 - i * 32
        cv2.putText(frame, text, (14, y), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 4, cv2.LINE_AA)
        cv2.putText(
            frame, text, (14, y), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2, cv2.LINE_AA
        )


def draw_down_fingers(frame, labels: list[str]) -> None:
    """Only fingers that are down are listed, top right."""
    w = frame.shape[1]
    for i, text in enumerate(labels):
        y = 32 + i * 32
        x = w - 14 - cv2.getTextSize(f"{text} down", cv2.FONT_HERSHEY_SIMPLEX, 0.9, 2)[0][0]
        cv2.putText(
            frame, f"{text} down", (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 0), 5, cv2.LINE_AA
        )
        cv2.putText(
            frame,
            f"{text} down",
            (x, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.9,
            (80, 80, 255),
            2,
            cv2.LINE_AA,
        )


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
        y = 32 + i * 32
        cv2.putText(frame, line, (14, y), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 0), 5, cv2.LINE_AA)
        cv2.putText(
            frame, line, (14, y), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2, cv2.LINE_AA
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--height", type=int, default=720)
    parser.add_argument(
        "--debug", action="store_true", help="show raw finger metrics at the bottom"
    )
    parser.add_argument("--no-head", action="store_true", help="skip head tracking")
    parser.add_argument(
        "--head-every", type=int, default=1, help="run head tracking every N frames"
    )
    args = parser.parse_args()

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
    fingers = FingerTracker()
    circle = CircleDetector()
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

            # Raw circle detection on the first tracked hand's index fingertip. No arming, no gating.
            fh, fw = frame.shape[:2]
            if hands:
                tip, size = tip_and_size(hands[0].landmarks, fw / fh)
                events = circle.update(tip, size, now)
            else:
                events = circle.update(None, 0.0, now)
            for ev in events:
                print(f"{time.time():.3f} {ev}", flush=True)

            for hand in hands:
                draw_hand(frame, hand)
            if head:
                draw_head(frame, head)
            draw_down_fingers(frame, down_fingers(fingers.update(hands)))
            if args.debug:
                draw_debug(frame, hands)
            draw_hud(frame, fps, len(hands), head, head_tracker is not None)
            cv2.imshow("gesture preview", frame)
            if cv2.waitKey(1) & 0xFF in (ord("q"), 27):
                break
    finally:
        tracker.close()
        if head_tracker:
            head_tracker.close()
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
