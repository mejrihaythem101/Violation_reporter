"""
Record real road footage from your camera into the videos/ folder.

    python -m tests.record_road_video --camera 1

Why record instead of only running detection live?
  * You can replay the SAME footage again and again at home, trying other
    models and settings. Live, every test would need another drive.
  * Recording is light work: it never fails because the PC is too slow.

Options:
    --camera N      camera number (find it with: python -m tests.find_cameras)
    --width / --height / --fps    default: values from config.py
    --name TEXT     file name prefix (default: road)
    --no-preview    no window (the recording still works)

Press q or Esc in the window to stop. Ctrl+C also stops it safely.
"""
import argparse
import time
from datetime import datetime

import cv2

import config
from video_source import describe, open_source

SETTLE_S = 0.5     # let the camera adjust exposure before measuring
MEASURE_S = 1.5    # measure the REAL frame rate of the camera


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Record road footage.")
    ap.add_argument("--camera", default=str(config.CAMERA_INDEX))
    ap.add_argument("--width", type=int, default=None)
    ap.add_argument("--height", type=int, default=None)
    ap.add_argument("--fps", type=int, default=None)
    ap.add_argument("--name", default="road")
    ap.add_argument("--no-preview", action="store_true")
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    cap = open_source(args.camera, args.width, args.height, args.fps)
    width, height, _ = describe(cap)

    # --- measure the real frame rate (cameras often give less than they promise) ---
    t_end = time.time() + SETTLE_S
    while time.time() < t_end:
        cap.read()
    warmup = []
    t0 = time.time()
    while time.time() - t0 < MEASURE_S:
        ok, frame = cap.read()
        if not ok:
            raise RuntimeError("The camera is not sending images.")
        warmup.append(frame)
    real_fps = max(5.0, min(60.0, len(warmup) / (time.time() - t0)))
    height, width = warmup[0].shape[:2]

    config.VIDEOS_DIR.mkdir(parents=True, exist_ok=True)
    path = config.VIDEOS_DIR / f"{args.name}_{datetime.now():%Y%m%d_%H%M%S}.mp4"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"),
                             real_fps, (width, height))
    if not writer.isOpened():
        raise RuntimeError(f"Could not create the video file: {path}")

    print(f"\nRecording {width}x{height} at {real_fps:.0f} fps -> {path}")
    print("Press q (or Esc) in the window to stop.\n")

    frames = 0
    start = time.time()
    try:
        for frame in warmup:                       # don't lose the measured frames
            writer.write(frame)
            frames += 1
        while True:
            ok, frame = cap.read()
            if not ok:
                print("The camera stopped sending images (or the video ended).")
                break
            writer.write(frame)
            frames += 1

            if not args.no_preview:
                view = frame.copy()
                elapsed = time.time() - start
                label = f"REC {int(elapsed // 60):02d}:{int(elapsed % 60):02d}"
                cv2.circle(view, (30, 30), 10, (0, 0, 255), -1)
                cv2.putText(view, label, (50, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.9,
                            (255, 255, 255), 2, cv2.LINE_AA)
                if view.shape[1] > config.DISPLAY_MAX_WIDTH:
                    scale = config.DISPLAY_MAX_WIDTH / view.shape[1]
                    view = cv2.resize(view, None, fx=scale, fy=scale)
                cv2.imshow("Recording (q = stop)", view)
                if cv2.waitKey(1) & 0xFF in (ord("q"), 27):
                    break
    except KeyboardInterrupt:
        print("\nStopped by the user.")
    finally:
        cap.release()
        writer.release()                           # finalises the file: always runs
        cv2.destroyAllWindows()

    duration = time.time() - start + MEASURE_S
    actual = frames / duration if duration > 0 else 0
    size_mb = path.stat().st_size / 1_000_000 if path.exists() else 0
    print("\n================ RECORDING DONE ================")
    print(f"File     : {path}")
    print(f"Length   : {duration:.0f} s   ({frames} frames, {size_mb:.0f} MB)")
    print(f"Real fps : {actual:.1f}   (file was written as {real_fps:.0f} fps)")
    if abs(actual - real_fps) / real_fps > 0.15:
        print("WARNING: the frame rate changed during the recording (low light makes many "
              "cameras slow down). The video may play slightly too fast or too slow.")
    print("================================================")


if __name__ == "__main__":
    main()
