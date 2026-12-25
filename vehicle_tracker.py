"""
vehicle_tracker.py
------------------
Wraps the YOLO model. You give it a video frame, it gives you the list of
vehicles in that frame, each one with a STABLE ID:

    tracker = VehicleTracker()
    vehicles = tracker.track(frame)        # list of TrackedVehicle

Two jobs happen inside:
  1. DETECTION (YOLO): "there is a car at this position".
  2. TRACKING (ByteTrack, built into Ultralytics): "this is the SAME car as in
     the previous frame, so it keeps its ID".

The IDs matter: later, target_selector.py will pick ONE track ID as the
violating car, and that single ID lets us draw its red box on every frame.

This module only SEES vehicles. Deciding which one is guilty is
target_selector.py's job (next step).
"""
import logging
from typing import List, Optional

from ultralytics import YOLO

import config
from schemas import TrackedVehicle

log = logging.getLogger(__name__)


class VehicleTracker:
    def __init__(self, model_name: Optional[str] = None) -> None:
        name = model_name or config.YOLO_MODEL
        config.MODELS_DIR.mkdir(parents=True, exist_ok=True)
        weights = config.MODELS_DIR / name      # an absolute path in `name` also works

        log.info("Loading YOLO model '%s' (the first run downloads it)...", name)
        self._model = YOLO(str(weights))
        self._class_ids = list(config.VEHICLE_CLASSES)
        self._frame_index = 0
        log.info("YOLO ready.")

    def track(self, frame) -> List[TrackedVehicle]:
        """Detect + track vehicles in ONE frame (a numpy image from OpenCV)."""
        options = dict(
            persist=True,                       # remember the previous frames
            tracker=config.TRACKER_CONFIG,
            classes=self._class_ids,            # only car, motorcycle, bus, truck
            conf=config.YOLO_CONFIDENCE,
            imgsz=config.YOLO_IMAGE_SIZE,
            verbose=False,
        )
        if config.YOLO_DEVICE is not None:
            options["device"] = config.YOLO_DEVICE

        result = self._model.track(frame, **options)[0]

        vehicles: List[TrackedVehicle] = []
        boxes = result.boxes
        if boxes is not None and len(boxes) > 0:
            xyxy = boxes.xyxy.cpu().numpy()
            classes = boxes.cls.cpu().numpy().astype(int)
            scores = boxes.conf.cpu().numpy()
            # `boxes.id` is None until the tracker has confirmed at least one track
            if boxes.id is not None:
                ids = boxes.id.cpu().numpy().astype(int)
            else:
                ids = [-1] * len(xyxy)

            for box, cls, score, track_id in zip(xyxy, classes, scores, ids):
                vehicles.append(TrackedVehicle(
                    track_id=int(track_id),
                    vehicle_class=config.VEHICLE_CLASSES.get(int(cls), str(cls)),
                    confidence=float(score),
                    box=tuple(int(v) for v in box),
                    frame_index=self._frame_index,
                ))

        self._frame_index += 1
        return vehicles

    def reset(self) -> None:
        """
        Forget all tracks. Call this before starting a NEW video, otherwise
        IDs from the previous clip could leak into the new one.
        """
        self._model.predictor = None
        self._frame_index = 0
