"""
Live test for vision_detector.py.

Run from the project folder (venv active):
    python tests\test_vision_live.py --source videos\test1.mp4
    python tests\test_vision_live.py --source 0 --model yolo26n.pt --imgsz 640   (camera)
    python tests\test_vision_live.py --source videos\test1.mp4 --model yolo26m.pt --save

Keys in the video window:  q = quit   p = pause / resume   f = full screen on / off
"""
import argparse
import logging
import sys
import time
from collections import Counter
from pathlib import Path

# Let this file (inside tests/) import the project modules one folder up.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import cv2

from vision_detector import (CONF_THRESHOLD, IMAGE_SIZE, MODEL_NAME,
                             VisionDetector, draw_detections)

MAX_DISPLAY_WIDTH = 1920      # shrink huge videos on screen (does not affect detection)
WINDOW = "Violation reporter - vision test"


def parse_args():
    p = argparse.ArgumentParser(description="YOLO vehicle + traffic light live test")
    p.add_argument("--source", required=True, help="video file path, or a camera number (0, 1, 2...)")
    p.add_argument("--model", default=MODEL_NAME)
    p.add_argument("--conf", type=float, default=CONF_THRESHOLD)
    p.add_argument("--imgsz", type=int, default=IMAGE_SIZE)
    p.add_argument("--save", action="store_true", help="save the annotated video in output/")
    return p.parse_args()


def main():
    args = parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(levelname)s  %(message)s")

    # A number means a camera, anything else is a video file path or a stream address.
    source = int(args.source) if args.source.isdigit() else args.source
    if isinstance(source, int):
        cap = cv2.VideoCapture(source, cv2.CAP_DSHOW)   # more reliable for USB cameras on Windows
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)         # ask for a sharper picture
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    else:
        cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        raise SystemExit(f"Cannot open source: {args.source}")

    fps_in = cap.get(cv2.CAP_PROP_FPS) or 30
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    print(f"Source: {width}x{height} @ {fps_in:.1f} fps")

    detector = VisionDetector(args.model, args.conf, args.imgsz)

    writer = None
    if args.save:
        out_dir = Path("output")
        out_dir.mkdir(exist_ok=True)
        name = "camera" if isinstance(source, int) else Path(source).stem
        out_path = out_dir / f"{name}_{Path(args.model).stem}.mp4"
        writer = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*"mp4v"),
                                 fps_in, (width, height))

    totals = Counter()
    times_ms = []
    frames = 0
    paused = False
    shown = None

    cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)    # resizable window
    cv2.resizeWindow(WINDOW, 1280, 720)           # starting size
    fullscreen = False

    while True:
        if not paused:
            ok, frame = cap.read()
            if not ok:
                break

            t0 = time.perf_counter()
            detections = detector.detect(frame)
            ms = (time.perf_counter() - t0) * 1000
            times_ms.append(ms)
            frames += 1

            counts = Counter(d.label for d in detections)
            totals.update(counts)

            draw_detections(frame, detections)
            summary = "  ".join(f"{k}:{v}" for k, v in sorted(counts.items())) or "nothing"
            cv2.putText(frame, f"{Path(args.model).stem}  {ms:.0f} ms ({1000 / ms:.1f} FPS)",
                        (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2, cv2.LINE_AA)
            cv2.putText(frame, summary, (10, 58),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)
            if writer:
                writer.write(frame)

            shown = frame
            if width > MAX_DISPLAY_WIDTH:
                scale = MAX_DISPLAY_WIDTH / width
                shown = cv2.resize(frame, None, fx=scale, fy=scale)

        cv2.imshow(WINDOW, shown)
        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        if key == ord("p"):
            paused = not paused
        if key == ord("f"):
            fullscreen = not fullscreen
            cv2.setWindowProperty(
                WINDOW, cv2.WND_PROP_FULLSCREEN,
                cv2.WINDOW_FULLSCREEN if fullscreen else cv2.WINDOW_NORMAL)

    cap.release()
    if writer:
        writer.release()
    cv2.destroyAllWindows()

    if times_ms:
        avg = sum(times_ms) / len(times_ms)
        print("\n=== Summary ===")
        print(f"Model            : {args.model}  (imgsz={args.imgsz}, conf={args.conf})")
        print(f"Frames processed : {frames}")
        print(f"Avg inference    : {avg:.1f} ms/frame  (~{1000 / avg:.1f} FPS)")
        for label, n in totals.most_common():
            print(f"  {label:14s} {n} detections in total")


if __name__ == "__main__":
    main()