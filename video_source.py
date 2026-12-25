"""
video_source.py
---------------
ONE way to open "something that gives frames": a video FILE or a live CAMERA.

Everything else (the viewer, the recorder, later the rolling buffer) uses this,
so going from a test video to the real camera means changing ONE value:

    "videos/road.mp4"  -> a file
    "1"  or  1         -> camera number 1
"""
import sys
from pathlib import Path

import cv2

import config


def parse_source(value):
    """'1' -> 1 (a camera number). 'videos/road.mp4' stays text (a file path)."""
    if isinstance(value, int):
        return value
    text = str(value).strip()
    return int(text) if text.isdigit() else text


def is_camera(source) -> bool:
    return isinstance(parse_source(source), int)


def open_source(source, width=None, height=None, fps=None) -> "cv2.VideoCapture":
    """
    Open a camera or a video file and return an OpenCV VideoCapture.
    Raises RuntimeError with a human explanation if it can't be opened.
    """
    source = parse_source(source)

    # ---------------- live camera ----------------
    if isinstance(source, int):
        # On Windows, DirectShow opens USB cameras faster and more reliably.
        backend = cv2.CAP_DSHOW if sys.platform.startswith("win") else cv2.CAP_ANY
        cap = cv2.VideoCapture(source, backend)
        if not cap.isOpened():
            cap.release()
            raise RuntimeError(
                f"Camera {source} could not be opened. Check: (1) the camera number "
                f"(run: python -m tests.find_cameras), (2) no other app is using it "
                f"(Zoom, Teams, Windows Camera...), (3) Windows Settings > Privacy > "
                f"Camera allows desktop apps.")
        # MJPG = compressed video from the camera. It allows HD at 30 fps over USB.
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, width or config.CAMERA_WIDTH)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height or config.CAMERA_HEIGHT)
        cap.set(cv2.CAP_PROP_FPS, fps or config.CAMERA_FPS)
        return cap

    # ---------------- video file ----------------
    path = Path(source)
    if not path.is_file():
        alt = config.VIDEOS_DIR / source          # also look inside videos/
        if alt.is_file():
            path = alt
        else:
            raise FileNotFoundError(
                f"Video not found: {source}\n"
                f"Put your video inside the folder: {config.VIDEOS_DIR}")
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        cap.release()
        raise RuntimeError(f"OpenCV could not read the video file: {path}")
    return cap


def describe(cap) -> tuple:
    """(width, height, fps) of an opened source. fps falls back to 30 if unknown."""
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    if not fps or fps < 1 or fps > 240:
        fps = 30.0
    return width, height, float(fps)
