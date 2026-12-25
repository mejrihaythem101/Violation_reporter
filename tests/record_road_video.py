"""Record camera incidents with a rolling pre-event buffer.

Run from the project folder:
    python tests\\record_road_video.py --source 0

Say "take a photo" to start an incident clip. Click the stop button to finish
and save it. Press Q to quit.
"""
import argparse
import math
from pathlib import Path
import queue
import sys
import threading

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2

from command_parser import CommandParser
import config
from speech_to_text import SpeechToText
from video_recorder import IncidentRecorder


def is_video_trigger(parser: CommandParser, text: str) -> bool:
    return parser.parse(text).trigger_phrase == config.VIDEO_TRIGGER_PHRASE


def listen_for_trigger(events: queue.Queue, stop_event: threading.Event) -> None:
    try:
        speech_to_text = SpeechToText()
        parser = CommandParser()
        for utterance in speech_to_text.listen(stop_event):
            events.put(("heard", utterance.text))
            if is_video_trigger(parser, utterance.text):
                events.put(("trigger", utterance.text))
    except Exception as error:
        events.put(("error", error))


def parse_args():
    parser = argparse.ArgumentParser(description="Record road-violation video clips")
    parser.add_argument(
        "--source", default="0",
        help="camera number or video file path (default: camera 0)")
    parser.add_argument("--output", type=Path, default=config.OUTPUT_DIR)
    parser.add_argument("--pre-roll", type=float, default=config.VIDEO_PRE_ROLL_SECONDS,
                        help="seconds of video to keep before the voice trigger")
    return parser.parse_args()


def main():
    args = parse_args()
    if not math.isfinite(args.pre_roll) or args.pre_roll <= 0:
        raise SystemExit("--pre-roll must be a finite value greater than zero")
    source = int(args.source) if args.source.isdigit() else args.source
    if isinstance(source, int):
        capture = cv2.VideoCapture(source, cv2.CAP_DSHOW)
        capture.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        capture.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    else:
        capture = cv2.VideoCapture(source)
    if not capture.isOpened():
        capture.release()
        raise SystemExit(f"Cannot open source: {args.source}")

    fps = capture.get(cv2.CAP_PROP_FPS)
    if not math.isfinite(fps) or fps <= 0:
        fps = 30.0
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))

    recorder = IncidentRecorder(
        args.output, fps, (width, height), pre_roll_seconds=args.pre_roll)
    window = "Road video - say 'take a photo' to mark an incident"
    cv2.namedWindow(window, cv2.WINDOW_NORMAL)
    ui_scale = min(width / 640, 1.0)
    button_left = int(12 * ui_scale)
    button_top = int(56 * ui_scale)
    button_right = min(width - button_left, int(292 * ui_scale))
    button_bottom = button_top + int(52 * ui_scale)
    controls = {
        "clicked": False,
        "bounds": (button_left, button_top, button_right, button_bottom),
    }
    speech_events = queue.Queue()
    stop_speech = threading.Event()
    speech_thread = threading.Thread(
        target=listen_for_trigger, args=(speech_events, stop_speech), daemon=True)

    def on_mouse(event, x, y, flags, state):
        left, top, right, bottom = state["bounds"]
        if (event == cv2.EVENT_LBUTTONUP
                and left <= x <= right and top <= y <= bottom):
            state["clicked"] = True

    cv2.setMouseCallback(window, on_mouse, controls)

    try:
        speech_thread.start()
        while True:
            while True:
                try:
                    event, value = speech_events.get_nowait()
                except queue.Empty:
                    break
                if event == "error":
                    raise RuntimeError("Voice trigger listener failed") from value
                if event == "heard":
                    print(f'Heard: "{value}"')
                elif event == "trigger":
                    if recorder.is_recording:
                        print("Incident is already recording.")
                    else:
                        print(f"Voice trigger detected; recording: "
                              f"{recorder.start_incident()}")

            ok, frame = capture.read()
            if not ok:
                break

            recorder.add_frame(frame)
            preview = frame.copy()
            if recorder.is_recording:
                status = "RECORDING INCIDENT"
                color = (0, 0, 255)
            else:
                status = (f"Buffer: {recorder.buffered_seconds:.1f}/"
                          f"{args.pre_roll:g}s - say 'take a photo'")
                color = (0, 255, 0)
            cv2.putText(preview, status, (button_left, int(30 * ui_scale)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7 * ui_scale, color,
                        max(1, int(2 * ui_scale)), cv2.LINE_AA)
            if recorder.is_recording:
                cv2.rectangle(preview, (button_left, button_top),
                              (button_right, button_bottom), color, -1)
                cv2.putText(
                    preview, "STOP & SAVE", (button_left + int(10 * ui_scale),
                                             button_top + int(34 * ui_scale)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6 * ui_scale, (255, 255, 255),
                    max(1, int(2 * ui_scale)), cv2.LINE_AA)
            cv2.imshow(window, preview)

            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            if controls["clicked"]:
                controls["clicked"] = False
                if recorder.is_recording:
                    print(f"Saved incident: {recorder.stop_incident()}")
    finally:
        stop_speech.set()
        if speech_thread.is_alive():
            speech_thread.join(timeout=2.0)
        if recorder.is_recording:
            print(f"Saved incident: {recorder.stop_incident()}")
        capture.release()
        recorder.close()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
