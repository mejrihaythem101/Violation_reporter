"""
drawing.py
----------
Everything that PAINTS on a video frame lives here, so the logic modules never
deal with colors or fonts. Colors in OpenCV are (Blue, Green, Red).

RED is reserved for the violating car (used later by target_selector.py).
Normal vehicles never use it.
"""
import cv2

CLASS_COLORS = {
    "car": (0, 190, 0),          # green
    "motorcycle": (255, 130, 0), # blue-ish
    "bus": (0, 190, 255),        # amber
    "truck": (200, 0, 200),      # purple
}
DEFAULT_COLOR = (180, 180, 180)
VIOLATION_RED = (0, 0, 255)
WHITE = (255, 255, 255)


def _text_scale(frame) -> float:
    """Make text readable on both small and HD frames."""
    return max(0.5, frame.shape[1] / 1700)


def _put_label(frame, text: str, x: int, y: int, color) -> None:
    """Text on a filled background, sitting on top of (x, y)."""
    scale = _text_scale(frame)
    thick = 1 if scale < 0.9 else 2
    (tw, th), base = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, thick)
    top = max(0, y - th - base - 4)                 # keep the label inside the frame
    cv2.rectangle(frame, (x, top), (x + tw + 6, top + th + base + 4), color, -1)
    cv2.putText(frame, text, (x + 3, top + th + 1), cv2.FONT_HERSHEY_SIMPLEX,
                scale, WHITE, thick, cv2.LINE_AA)


def draw_vehicle(frame, vehicle, color=None, label=None, thickness=2) -> None:
    """Draw one vehicle's box + label directly on the frame."""
    x1, y1, x2, y2 = vehicle.box
    color = color or CLASS_COLORS.get(vehicle.vehicle_class, DEFAULT_COLOR)
    if label is None:
        tag = f"#{vehicle.track_id} " if vehicle.track_id >= 0 else ""
        label = f"{tag}{vehicle.vehicle_class} {vehicle.confidence:.2f}"
    cv2.rectangle(frame, (x1, y1), (x2, y2), color, thickness)
    _put_label(frame, label, x1, y1, color)


def draw_hud(frame, lines) -> None:
    """A small info panel (FPS, counts...) in the top-left corner."""
    scale = _text_scale(frame) * 0.9
    thick = 1 if scale < 0.9 else 2
    y = int(28 * scale / 0.5 * 0.6) + 6
    step = int(30 * scale / 0.5 * 0.6)
    widest = max(cv2.getTextSize(t, cv2.FONT_HERSHEY_SIMPLEX, scale, thick)[0][0]
                 for t in lines)
    overlay = frame.copy()
    cv2.rectangle(overlay, (4, 4), (widest + 20, 12 + step * len(lines)), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.55, frame, 0.45, 0, frame)      # semi-transparent
    for text in lines:
        cv2.putText(frame, text, (12, y), cv2.FONT_HERSHEY_SIMPLEX, scale, WHITE,
                    thick, cv2.LINE_AA)
        y += step
