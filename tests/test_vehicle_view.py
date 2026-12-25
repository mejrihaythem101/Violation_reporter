"""
Step 3 test: detect + track vehicles on a VIDEO FILE or on the LIVE CAMERA.

Run from the project root:

    python -m tests.test_vehicle_view --source road.mp4          (looks in videos/)
    python -m tests.test_vehicle_view --source videos/road.mp4 --save
    python -m tests.test_vehicle_view --source 1                 (live camera number 1)

Useful options:
    --save         also write the annotated video into output/
    --model X      try another model, e.g.  --model yolo26n.pt
    --imgsz N      detection size, e.g. 960 to see distant cars better
    --stride N     analyse only every Nth frame (simulates a slower Raspberry Pi)
    --no-window    don't open a window (just print the summary / save the video)

Keys in the window:   q or Esc = quit      space = pause
"""
import argparse
import logging
import statistics
import time
from collections import Counter

import cv2

import config
from drawing import draw_hud, draw_vehicle
from video_source import describe, is_camera, open_source
from vehicle_tracker import VehicleTracker

WINDOW = "Vehicle detection (q = quit, space = pause)"


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Detect and track vehicles.")
    ap.add_argument("--source", default=str(config.CAMERA_INDEX),
                    help="video file (or file name inside videos/) or camera number")
    ap.add_argument("--model", default=None, help="YOLO weights name, e.g. yolo26n.pt")
    ap.add_argument("--imgsz", type=int, default=None, help="detection image size")
    ap.add_argument("--stride", type=int, default=None, help="analyse every Nth frame")
    ap.add_argument("--save", action="store_true", help="save the annotated video")
    ap.add_argument("--no-window", action="store_true", help="no preview window")
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(levelname)s  %(message)s")

    if args.imgsz:
        config.YOLO_IMAGE_SIZE = args.imgsz
    stride = max(1, args.stride or config.PROCESS_EVERY_N_FRAMES)
    model_name = args.model or config.YOLO_MODEL

    cap = open_source(args.source)
    width, height, src_fps = describe(cap)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) if not is_camera(args.source) else 0
    print(f"\nSource: {args.source}   {width}x{height} @ {src_fps:.0f} fps"
          + (f"   {total} frames" if total else "   (live)"))

    tracker = VehicleTracker(model_name)

    writer = None
    if args.save:
        config.OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        out_path = config.OUTPUT_DIR / f"tracked_{int(time.time())}.mp4"
        writer = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*"mp4v"),
                                 src_fps, (width, height))
        print(f"Saving annotated video to: {out_path}")

    if not args.no_window:
        cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)

    vehicles = []                 # last detections (reused on skipped frames)
    seen = {}                     # track_id -> class, for the final summary
    times_ms = []                 # time YOLO needed per analysed frame
    fps_smooth = 0.0
    frame_index = 0
    paused = False
    shown = None

    print("Running... press q (or Esc) in the window to stop.\n")
    try:
        while True:
            if not paused:
                ok, frame = cap.read()
                if not ok:
                    print("End of video." if not is_camera(args.source)
                          else "The camera stopped sending frames.")
                    break

                if frame_index % stride == 0:
                    t0 = time.perf_counter()
                    vehicles = tracker.track(frame)
                    dt = time.perf_counter() - t0
                    times_ms.append(dt * 1000)
                    fps_now = 1.0 / dt if dt > 0 else 0.0
                    fps_smooth = fps_now if fps_smooth == 0 else 0.9 * fps_smooth + 0.1 * fps_now
                    for v in vehicles:
                        if v.track_id >= 0:
                            seen[v.track_id] = v.vehicle_class

                for v in vehicles:
                    draw_vehicle(frame, v)

                counts = Counter(v.vehicle_class for v in vehicles)
                hud = [f"{model_name}  size {config.YOLO_IMAGE_SIZE}  stride {stride}",
                       f"Detection speed: {fps_smooth:.1f} FPS",
                       "In view: " + (", ".join(f"{n} {c}" for c, n in counts.items()) or "none"),
                       f"Different vehicles seen: {len(seen)}"]
                if total:
                    hud.append(f"Frame {frame_index + 1} / {total}")
                draw_hud(frame, hud)

                if writer is not None:
                    writer.write(frame)
                shown = frame
                frame_index += 1

            if not args.no_window and shown is not None:
                view = shown
                if view.shape[1] > config.DISPLAY_MAX_WIDTH:
                    scale = config.DISPLAY_MAX_WIDTH / view.shape[1]
                    view = cv2.resize(view, None, fx=scale, fy=scale)
                cv2.imshow(WINDOW, view)
                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), 27):
                    break
                if key == ord(" "):
                    paused = not paused
    except KeyboardInterrupt:
        print("\nStopped by the user.")
    finally:
        cap.release()
        if writer is not None:
            writer.release()
        cv2.destroyAllWindows()

    # ---------------- summary ----------------
    print("\n================ SUMMARY ================")
    print(f"Frames shown            : {frame_index}")
    if times_ms:
        print(f"Frames analysed         : {len(times_ms)}")
        print(f"Time per analysed frame : {statistics.mean(times_ms):.0f} ms average, "
              f"{statistics.median(times_ms):.0f} ms median")
        print(f"=> speed                : {1000 / statistics.mean(times_ms):.1f} FPS")
    print(f"Different vehicles seen : {len(seen)}  {dict(Counter(seen.values()))}")
    print("=========================================")
    print("Write the 'speed' number down: it decides which model the Raspberry Pi can use.")


if __name__ == "__main__":
    main()
