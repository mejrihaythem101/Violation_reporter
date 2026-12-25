"""
target_selector.py
------------------
Picks WHICH tracked vehicle matches the driver's description.
The driver decides there is a violation; this only finds the car they meant.

It uses:  color (measured from the pixels), position (left / right / ahead),
          vehicle type (YOLO class).
It does NOT use make or model: the standard YOLO model cannot tell a Kia
from a Toyota.
"""
from collections import Counter

import cv2
import numpy as np

import config

# what the driver calls it -> what YOLO may call it
TYPE_TO_YOLO = {
    "car": {"car"}, "suv": {"car", "truck"}, "van": {"car", "truck", "bus"},
    "pickup": {"truck", "car"}, "truck": {"truck"}, "bus": {"bus"},
    "motorcycle": {"motorcycle"},
}
# how much of the body must show the color to count as a full match
FULL_MATCH = {"white": 0.40, "black": 0.60, "grey": 0.45, "silver": 0.45}


def color_fractions(crop) -> dict:
    """Share of each color in the middle of a vehicle box (the body, not the road)."""
    h, w = crop.shape[:2]
    body = crop[int(h * 0.30):int(h * 0.80), int(w * 0.15):int(w * 0.85)]
    if body.size == 0:
        return {}
    hsv = cv2.cvtColor(body, cv2.COLOR_BGR2HSV)
    hue, sat, val = (hsv[..., i].astype(int) for i in range(3))
    colorful = (sat >= 70) & (val >= 50)
    masks = {
        "black": ~colorful & (val < 70),
        "white": ~colorful & (val >= 165) & (sat < 50),
        "grey": ~colorful & (val >= 70) & (val < 165),
        "red": colorful & ((hue < 9) | (hue >= 170)),
        "orange": colorful & (hue >= 9) & (hue < 22) & (val >= 150),
        "brown": colorful & (hue >= 5) & (hue < 25) & (val < 150),
        "yellow": colorful & (hue >= 22) & (hue < 36),
        "green": colorful & (hue >= 36) & (hue < 85),
        "blue": colorful & (hue >= 85) & (hue < 132),
        "purple": colorful & (hue >= 132) & (hue < 170),
    }
    fractions = {name: float(mask.mean()) for name, mask in masks.items()}
    fractions["silver"] = min(1.0, fractions["grey"] + 0.5 * fractions["white"])
    light_brown = (hue >= 10) & (hue < 35) & (sat >= 30) & (sat < 130) & (val >= 100)
    fractions["beige"] = fractions["gold"] = float(light_brown.mean())
    return fractions


class TrackStats:
    """Everything seen about each track ID over the whole clip."""

    def __init__(self) -> None:
        self.tracks: dict = {}

    def add(self, frame, vehicles, t: float) -> None:
        height, width = frame.shape[:2]
        for v in vehicles:
            if v.track_id < 0:
                continue
            s = self.tracks.setdefault(v.track_id, {"seen": [], "classes": Counter(),
                                                    "colors": []})
            s["classes"][v.vehicle_class] += 1
            s["seen"].append((t, v.center[0] / width))
            x1, y1, x2, y2 = v.box
            colors = color_fractions(frame[max(0, y1):y2, max(0, x1):x2])
            if colors:
                s["colors"].append(colors)


def _clamp(value: float) -> float:
    return max(0.0, min(1.0, value))


def _position_score(position: str, x: float) -> float:
    """x = horizontal centre of the car: 0 = far left of the picture, 1 = far right."""
    if position.startswith("left") or position == "oncoming":
        return _clamp((0.60 - x) / 0.30)
    if position.startswith("right"):
        return _clamp((x - 0.40) / 0.30)
    if position in ("ahead", "center_lane"):
        return _clamp(1.0 - abs(x - 0.5) * 3)
    if position == "shoulder":                      # side unknown: near either edge
        return _clamp(abs(x - 0.5) * 3)
    return 0.5


def select(stats: TrackStats, details: dict, trigger_s: float):
    """
    Returns (track_id or None, result). `trigger_s` is when, inside the clip,
    the driver said "take a photo".
    """
    color = details.get("color")
    position = details.get("position")
    wanted = TYPE_TO_YOLO.get(details.get("vehicle_type"))
    if not (color or position or wanted):
        return None, {"note": "No color, position or vehicle type was understood",
                      "candidates": []}

    ranking = []
    for track_id, s in stats.tracks.items():
        if len(s["seen"]) < config.MATCH_MIN_FRAMES:
            continue                                # a flicker, not a real vehicle
        near = [x for t, x in s["seen"] if abs(t - trigger_s) <= config.MATCH_WINDOW_S]
        xs = near or [x for _, x in s["seen"]]
        parts = []                                  # (score, weight)
        if color:
            share = float(np.mean([c.get(color, 0) for c in s["colors"]] or [0]))
            parts.append((_clamp(share / FULL_MATCH.get(color, 0.35)), 0.6))
        if position:
            parts.append((_position_score(position, float(np.median(xs))), 0.4))
        score = (sum(a * w for a, w in parts) / sum(w for _, w in parts)
                 if parts else 0.6)
        yolo_class = s["classes"].most_common(1)[0][0]
        if wanted and yolo_class not in wanted:
            score *= 0.3
        if not near:
            score *= 0.7                            # not visible when you spoke
        ranking.append({"track_id": int(track_id), "class": yolo_class,
                        "score": round(score, 3), "frames": len(s["seen"])})

    ranking.sort(key=lambda r: (-r["score"], -r["frames"]))
    result = {"candidates": ranking[:5]}
    if not ranking or ranking[0]["score"] < config.MATCH_MIN_SCORE:
        result["note"] = "No vehicle matched the description well enough"
        return None, result
    result["ambiguous"] = len(ranking) > 1 and ranking[0]["score"] - ranking[1]["score"] < 0.10
    result["note"] = ("Several vehicles fit: please check" if result["ambiguous"]
                      else "Matched from the driver's description")
    return ranking[0]["track_id"], result
