"""Live test: say "take a photo" to save 10 s before + 20 s after. Press q to quit."""
import logging
import os
import queue
import subprocess
import sys
import threading
import time
from collections import deque
from datetime import datetime

import cv2

from speech_to_text import SpeechToText

PRE_S, POST_S = 10, 20
SLACK_S = 15        # extra history, because transcription takes a few seconds
CAMERA = 0          # change if the wrong camera opens

triggers = queue.Queue()    # times at which "take a photo" was spoken


def listen(stt, stop):
    for utterance in stt.listen(stop):
        print("Heard:", utterance.text)
        text = "".join(c for c in utterance.text.lower() if c.isalnum() or c == " ")
        if "take a photo" in text or "take photo" in text:
            triggers.put(utterance.started_at)


def save(frames):
    os.makedirs("output", exist_ok=True)
    path = f"output/violation_{datetime.now():%Y%m%d_%H%M%S}.mp4"
    fps = (len(frames) - 1) / (frames[-1][0] - frames[0][0])   # real speed
    h, w = frames[0][1].shape[:2]
    out = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    for _, frame in frames:
        out.write(frame)
    out.release()
    print("Saved:", path)
    subprocess.Popen([sys.executable, "detect_video.py", path])   # runs in background


def main():
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    stt = SpeechToText()
    cam = cv2.VideoCapture(CAMERA)
    if not cam.isOpened():
        raise SystemExit("Camera not found. Try CAMERA = 1.")

    stop = threading.Event()
    threading.Thread(target=listen, args=(stt, stop), daemon=True).start()
    print("Stay quiet until you see 'Listening...'. Press q in the video window to quit.")
    buffer, clip, end = deque(), None, 0
    while True:
        ok, frame = cam.read()
        if not ok:
            print("Camera stopped sending frames.")
            break
        now = time.time()

        if clip is None:
            buffer.append((now, frame.copy()))
            while now - buffer[0][0] > PRE_S + SLACK_S:
                buffer.popleft()
            if not triggers.empty():
                spoken = triggers.get()
                clip = [f for f in buffer if f[0] >= spoken - PRE_S]
                end = spoken + POST_S
                print("RECORDING...")
            label = "READY"
        else:
            clip.append((now, frame.copy()))
            label = f"RECORDING {int(end - now)}s"
            if now >= end:
                save(clip)
                clip = None
                buffer.clear()
                while not triggers.empty():
                    triggers.get()      # ignore repeats during a clip

        cv2.putText(frame, label, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
        cv2.imshow("Dashcam", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            if clip:
                save(clip)
            break

    stop.set()
    cam.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
