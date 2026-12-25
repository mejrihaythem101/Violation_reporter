"""Draw car/truck boxes on a saved clip.
Usage: python detect_video.py [video.mp4]   (no argument = newest clip)"""
import glob
import os
import sys

import cv2
from ultralytics import YOLO

MODEL = "yolo26n.pt"     # change to your model file

WANTED = {"car", "truck"}


def newest_clip():
    clips = [p for p in glob.glob("output/*.mp4") if not p.endswith("_detected.mp4")]
    if not clips:
        raise SystemExit("No clips found in output/")
    return max(clips, key=os.path.getmtime)


def detect(path):
    model = YOLO(MODEL)
    ids = [i for i, name in model.names.items() if name in WANTED]
    if not ids:
        raise SystemExit(f"No car/truck classes in this model: {model.names}")

    video = cv2.VideoCapture(path)
    fps = video.get(cv2.CAP_PROP_FPS)
    size = (int(video.get(cv2.CAP_PROP_FRAME_WIDTH)),
            int(video.get(cv2.CAP_PROP_FRAME_HEIGHT)))
    result_path = os.path.splitext(path)[0] + "_detected.mp4"
    out = cv2.VideoWriter(result_path, cv2.VideoWriter_fourcc(*"mp4v"), fps, size)

    while True:
        ok, frame = video.read()
        if not ok:
            break
        result = model(frame, classes=ids, verbose=False)[0]
        out.write(result.plot())

    video.release()
    out.release()
    print("Detection saved:", result_path)


if __name__ == "__main__":
    detect(sys.argv[1] if len(sys.argv) > 1 else newest_clip())
