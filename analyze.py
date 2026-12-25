"""
analyze.py
----------
Runs YOLO on a SAVED incident and draws the boxes. main.py starts it
automatically in the background; you can also run it again by hand:

    python analyze.py output/incidents/20261225_120000
    python analyze.py output/incidents/20261225_120000 --car 7   (you choose the car)

Creates annotated.mp4 (all vehicles boxed, the violating one in red) and
car.jpg, and updates report.json.
"""
import argparse
import json
import logging
import sys
from pathlib import Path

import cv2

import config
from drawing import VIOLATION_RED, draw_vehicle
from recorder import add_voice
from target_selector import TrackStats, select
from vehicle_tracker import VehicleTracker


def analyze(folder: Path, forced_id=None, tracker=None) -> dict:
    report_path = folder / "report.json"
    report = json.loads(report_path.read_text(encoding="utf-8"))
    cap = cv2.VideoCapture(str(folder / "road.mp4"))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open {folder / 'road.mp4'}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 20.0
    stride = max(1, config.PROCESS_EVERY_N_FRAMES)
    tracker = tracker or VehicleTracker()

    # Pass 1: find and follow every vehicle
    stats, detections, vehicles, index = TrackStats(), [], [], 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if index % stride == 0:
            vehicles = tracker.track(frame)
            stats.add(frame, vehicles, index / fps)
        detections.append(vehicles)
        index += 1

    # Which one did the driver describe?
    trigger_s = report["trigger_time"] - report["files"]["video_start_time"]
    details = {k: v for k, v in (report.get("parsed") or {}).items() if v}
    chosen, result = select(stats, details, trigger_s)
    if forced_id is not None:
        if forced_id not in stats.tracks:
            raise SystemExit(f"No car #{forced_id}. Available: {sorted(stats.tracks)}")
        chosen = forced_id
        result["note"] = "Chosen by the driver"

    # Pass 2: draw
    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
    silent = folder / "annotated_silent.mp4"
    writer, best_crop, best_area = None, None, 0
    for vehicles in detections:
        ok, frame = cap.read()
        if not ok:
            break
        if writer is None:
            h, w = frame.shape[:2]
            writer = cv2.VideoWriter(str(silent), cv2.VideoWriter_fourcc(*"mp4v"),
                                     fps, (w, h))
        for v in vehicles:
            if v.track_id == chosen and v.area > best_area:
                x1, y1, x2, y2 = v.box
                best_crop, best_area = frame[max(0, y1):y2, max(0, x1):x2].copy(), v.area
        for v in vehicles:
            if v.track_id == chosen:
                draw_vehicle(frame, v, color=VIOLATION_RED,
                             label=f"VIOLATING #{v.track_id}", thickness=4)
            else:
                draw_vehicle(frame, v)
        writer.write(frame)
    cap.release()
    if writer is None:
        raise RuntimeError("The video has no frames")
    writer.release()
    add_voice(silent, folder / "voice.wav", folder / "annotated.mp4")

    crop_name = None
    if best_crop is not None and best_crop.size:
        cv2.imwrite(str(folder / "car.jpg"), best_crop)
        crop_name = "car.jpg"
    scores = {c["track_id"]: c["score"] for c in result["candidates"]}
    report.update(
        selected_track_id=chosen,
        match_confidence=None if forced_id is not None else scores.get(chosen),
        annotated_video_path="annotated.mp4",
        crop_path=crop_name,
        analysis={"status": "done", "vehicles_seen": len(stats.tracks), **result},
    )
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False),
                           encoding="utf-8")
    return report


def main() -> None:
    ap = argparse.ArgumentParser(description="Box the vehicles in a saved incident")
    ap.add_argument("folder", type=Path)
    ap.add_argument("--car", type=int, default=None, help="force this ID to be the red one")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="[analysis] %(message)s")
    print(f"[analysis] working on {args.folder.name} (this can take a few minutes)")
    report = analyze(args.folder, args.car)
    print(f"[analysis] DONE: {report['analysis']['note']} "
          f"(car #{report['selected_track_id']}) -> {args.folder / 'annotated.mp4'}")


if __name__ == "__main__":
    sys.exit(main())
