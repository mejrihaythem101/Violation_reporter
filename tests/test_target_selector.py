"""
Does the description pick the right car? Uses a drawn picture, no YOLO needed.

    python -m tests.test_target_selector
"""
import numpy as np

from schemas import TrackedVehicle
from target_selector import TrackStats, select


def scene() -> TrackStats:
    """A blue car on the left (#1) and a white car on the right (#2)."""
    frame = np.full((360, 640, 3), 100, np.uint8)
    frame[150:250, 60:200] = (200, 60, 20)       # blue (B, G, R)
    frame[150:250, 440:580] = (240, 240, 240)    # white
    cars = [TrackedVehicle(1, "car", 0.9, (60, 150, 200, 250)),
            TrackedVehicle(2, "car", 0.9, (440, 150, 580, 250))]
    stats = TrackStats()
    for i in range(10):
        stats.add(frame, cars, i * 0.1)
    return stats


def main() -> None:
    cases = [({"color": "blue"}, 1), ({"color": "white"}, 2),
             ({"position": "left_shoulder"}, 1), ({"position": "right"}, 2),
             ({"color": "white", "position": "right_lane"}, 2),
             ({"color": "green"}, None), ({}, None)]
    passed = 0
    for details, expected in cases:
        chosen, _ = select(scene(), details, 0.5)
        passed += chosen == expected
        print(f"{'ok  ' if chosen == expected else 'FAIL'}  {details} -> {chosen}")
    print(f"\n{passed}/{len(cases)} tests passed.")


if __name__ == "__main__":
    main()
