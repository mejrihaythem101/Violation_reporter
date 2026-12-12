"""
vision_detector.py
------------------
Finds vehicles and traffic lights in ONE video frame with a pretrained YOLO model.

    frame (numpy image)  ->  VisionDetector.detect()  ->  list of Detection
                                                           .label      "car", "traffic light"...
                                                           .confidence 0.0 - 1.0
                                                           .box        (x1, y1, x2, y2) in pixels

This module ONLY does object detection ("what is where in this frame").
It does NOT track vehicles over time, read the color of a traffic light, or
decide that a violation happened. Those are separate modules that will use
the Detection objects produced here.

The model is a COCO-pretrained Ultralytics YOLO. No training is needed to start.
Settings are read from config.py when they exist there, otherwise the defaults
below are used, so this file works as soon as you copy it into the project.
"""
import logging
from dataclasses import dataclass
from typing import List, Tuple

import cv2
import numpy as np
from ultralytics import YOLO

import config

log = logging.getLogger(__name__)

# ----------------------------------------------------------------------
# Settings (override any of these by adding the same name to config.py)
# ----------------------------------------------------------------------
MODEL_NAME = getattr(config, "VISION_MODEL", "yolo26s.pt")   # PC: s or m. Raspberry Pi: n
CONF_THRESHOLD = getattr(config, "VISION_CONF", 0.25)       # minimum confidence kept
IMAGE_SIZE = getattr(config, "VISION_IMGSZ", 960)           # bigger = better for small lights

# COCO class ids (0-based) we care about. The model knows 80 classes; we keep 5.
CLASS_NAMES = {
    2: "car",
    3: "motorcycle",
    5: "bus",
    7: "truck",
    9: "traffic light",
}
VEHICLE_LABELS = {"car", "motorcycle", "bus", "truck"}

# Colors are BGR (OpenCV order, not RGB).
COLORS = {
    "car": (0, 200, 0),
    "motorcycle": (255, 0, 255),
    "bus": (255, 128, 0),
    "truck": (0, 165, 255),
    "traffic light": (0, 0, 255),
}


@dataclass
class Detection:
    """One detected object in one frame."""
    label: str
    class_id: int
    confidence: float
    box: Tuple[int, int, int, int]      # x1, y1, x2, y2 (pixels)

    @property
    def is_vehicle(self) -> bool:
        return self.label in VEHICLE_LABELS

    @property
    def is_traffic_light(self) -> bool:
        return self.label == "traffic light"

    @property
    def bottom_center(self) -> Tuple[int, int]:
        """Where the vehicle touches the road. Used later for the stop line."""
        x1, y1, x2, y2 = self.box
        return ((x1 + x2) // 2, y2)


class VisionDetector:
    def __init__(self, model_name: str = MODEL_NAME,
                 conf: float = CONF_THRESHOLD,
                 imgsz: int = IMAGE_SIZE) -> None:
        self.model_name = model_name
        self.conf = conf
        self.imgsz = imgsz
        log.info("Loading YOLO model '%s' (first run downloads it)...", model_name)
        self._model = YOLO(model_name)
        log.info("Model ready.")

    def detect(self, frame: np.ndarray) -> List[Detection]:
        """Run YOLO on one BGR frame and return only vehicles + traffic lights."""
        results = self._model.predict(
            frame,
            conf=self.conf,
            imgsz=self.imgsz,
            classes=list(CLASS_NAMES),     # ignore the other 75 classes
            verbose=False,
        )
        boxes = results[0].boxes
        detections: List[Detection] = []
        for xyxy, score, cls_id in zip(boxes.xyxy.tolist(),
                                       boxes.conf.tolist(),
                                       boxes.cls.tolist()):
            cls_id = int(cls_id)
            x1, y1, x2, y2 = (int(v) for v in xyxy)
            detections.append(Detection(
                label=CLASS_NAMES[cls_id],
                class_id=cls_id,
                confidence=float(score),
                box=(x1, y1, x2, y2),
            ))
        return detections


# ----------------------------------------------------------------------
# Drawing helper (only for display / debugging, not part of detection)
# ----------------------------------------------------------------------
def draw_detections(frame: np.ndarray, detections: List[Detection]) -> np.ndarray:
    """Draw boxes, class names and confidence scores on the frame (in place)."""
    for det in detections:
        x1, y1, x2, y2 = det.box
        color = COLORS[det.label]
        thickness = 3 if det.is_traffic_light else 2
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, thickness)

        text = f"{det.label} {det.confidence:.2f}"
        (tw, th), base = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)
        top = max(y1 - th - base - 4, 0)
        cv2.rectangle(frame, (x1, top), (x1 + tw + 6, top + th + base + 4), color, -1)
        cv2.putText(frame, text, (x1 + 3, top + th + 1),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
    return frame