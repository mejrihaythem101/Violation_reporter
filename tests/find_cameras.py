"""
Which camera number is my USB camera?

    python -m tests.find_cameras

It tries camera numbers 0 to 5. For each one that works, a window opens so you
can SEE which camera it is (laptop webcam? USB camera?).
Press any key in the window to go to the next camera.
Use the number of your USB camera in the other scripts (--source / --camera).
"""
import cv2

from video_source import open_source


def main() -> None:
    found = []
    for index in range(6):
        try:
            cap = open_source(index)
        except RuntimeError:
            print(f"Camera {index}: not available")
            continue

        ok, frame = cap.read()
        if not ok:
            print(f"Camera {index}: opens but sends no image")
            cap.release()
            continue

        height, width = frame.shape[:2]
        print(f"Camera {index}: WORKING  ({width}x{height})  -> press any key in the window")
        found.append(index)
        title = f"Camera {index} - press any key for the next one"
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            cv2.imshow(title, frame)
            if cv2.waitKey(1) != -1:
                break
        cv2.destroyAllWindows()
        cap.release()

    print(f"\nWorking cameras: {found if found else 'none found'}")
    if found:
        print("Your USB camera is usually the HIGHEST number "
              "(0 is typically the laptop's built-in webcam).")


if __name__ == "__main__":
    main()
