"""
main.py
-------
The entry point: it CONNECTS the modules.

    camera + microphone -> recorder (rolling buffer)
    microphone -> speech_to_text -> (queue) -> IncidentBuilder
    incident finished -> save road.mp4 + report.json -> analyze.py (YOLO, background)

Run from the project root:

    python main.py                              voice mode + live camera
    python main.py --text                       type the sentences (no voice recorded)
    python main.py --source videos/road.mp4     use a video file as the camera

Press q in the video window to stop.
"""
import argparse
import dataclasses
import json
import logging
import queue
import subprocess
import sys
import threading
import time

import cv2

import config
from command_parser import CommandParser
from drawing import draw_hud
from incident_builder import IncidentBuilder
from recorder import Recorder, save_clip
from video_source import describe, is_camera, open_source
from schemas import Incident, Utterance


# ----------------------------------------------------------------------------
# What happens at the two plug-in points (this is where the next steps go)
# ----------------------------------------------------------------------------
def beep() -> None:
    """A confirmation sound: the driver cannot look at the screen."""
    try:
        import winsound                      # Windows only
        winsound.Beep(1000, 150)
    except Exception:
        print("\a", end="", flush=True)      # other systems: the terminal bell


recorder = Recorder()
to_save: queue.Queue = queue.Queue()
to_analyze: queue.Queue = queue.Queue()
current: list = []                  # the incident being recorded (for the screen)


def on_trigger(incident: Incident) -> None:
    recorder.start(incident.incident_id, incident.trigger_time)
    current[:] = [incident]
    beep()
    print(f"\n>>> INCIDENT {incident.incident_id} STARTED. "
          f"Describe the car now ({config.DESCRIPTION_WINDOW_S:.0f} s).")


def on_ready(incident: Incident) -> None:
    current.clear()
    to_save.put((incident, recorder.stop(incident.incident_id)))


def write_report(folder, data) -> None:
    (folder / "report.json").write_text(
        json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")


def save_worker() -> None:
    """Writes files in the background so the live screen never freezes."""
    while (job := to_save.get()) is not None:
        incident, clip = job
        folder = config.OUTPUT_DIR / "incidents" / incident.incident_id
        try:
            folder.mkdir(parents=True, exist_ok=True)
            files = save_clip(clip, folder)
            incident.video_path = files["video"]
            incident.report_dir = str(folder)
            data = dataclasses.asdict(incident)
            data["files"] = files
            data["analysis"] = {"status": "pending"}
            write_report(folder, data)
            print(f"\n=== INCIDENT {incident.incident_id} SAVED ===")
            print(f"    details : {incident.parsed.details() or 'none given'}")
            print(f"    folder  : {folder}")
            to_analyze.put(folder)
        except Exception:
            logging.exception("Could not save incident %s", incident.incident_id)
    to_analyze.put(None)


def analysis_worker() -> None:
    """One YOLO job at a time, in a separate process."""
    while (folder := to_analyze.get()) is not None:
        result = subprocess.run(
            [sys.executable, str(config.BASE_DIR / "analyze.py"), str(folder)])
        if result.returncode != 0:
            print(f"Analysis failed. Retry with:  python analyze.py \"{folder}\"")


# ----------------------------------------------------------------------------
# Background workers: each one turns "something the driver said" into an
# Utterance and puts it in the queue.
# ----------------------------------------------------------------------------
def voice_worker(inbox: queue.Queue) -> None:
    try:
        # Imported here: typing mode must work without the audio libraries.
        from speech_to_text import SpeechToText
        stt = SpeechToText()
        stt.on_audio = recorder.add_audio    # same microphone also feeds the recording
        for utterance in stt.listen():
            inbox.put(utterance)
    except Exception as exc:                 # e.g. no microphone: report it, don't die silently
        inbox.put(exc)


def keyboard_worker(inbox: queue.Queue) -> None:
    try:
        while True:
            line = input().strip()
            if line:
                now = time.time()
                inbox.put(Utterance(text=line, started_at=now, ended_at=now))
    except EOFError:
        pass


# ----------------------------------------------------------------------------
def main() -> None:
    ap = argparse.ArgumentParser(description="Voice-assisted violation reporter")
    ap.add_argument("--text", action="store_true",
                    help="type the sentences instead of speaking")
    ap.add_argument("--source", default=str(config.CAMERA_INDEX),
                    help="camera number or video file")
    args = ap.parse_args()

    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s  %(levelname)s  %(message)s")

    cap = open_source(args.source)           # fails early if the camera is wrong
    live = is_camera(args.source)
    frame_time = 1.0 / describe(cap)[2]

    builder = IncidentBuilder(CommandParser(), on_trigger=on_trigger, on_ready=on_ready)
    inbox: queue.Queue = queue.Queue()
    worker = keyboard_worker if args.text else voice_worker
    threading.Thread(target=worker, args=(inbox,), daemon=True).start()
    saver = threading.Thread(target=save_worker, daemon=True)
    analyzer = threading.Thread(target=analysis_worker, daemon=True)
    saver.start()
    analyzer.start()

    if args.text:
        print("\nTyping mode. Type:  take a photo   then describe the car.")
    else:
        print("\nVoice mode. Wait for 'Listening...', then say:  take a photo")
    print("Press q in the video window to quit.\n")

    window = "Violation reporter (q = quit)"
    cv2.namedWindow(window, cv2.WINDOW_NORMAL)
    try:
        while True:
            loop_start = time.time()
            ok, frame = cap.read()
            if not ok:
                if live:
                    print("The camera stopped sending frames.")
                    break
                cap.set(cv2.CAP_PROP_POS_FRAMES, 0)      # replay the test video
                ok, frame = cap.read()
                if not ok:
                    break
            recorder.add_frame(frame, time.time())

            while not inbox.empty():
                item = inbox.get()
                if isinstance(item, Exception):
                    raise item                   # a worker failed: show the real error
                builder.feed(item)
            builder.tick()                       # closes incidents whose time is up

            view = frame.copy()
            if current:
                incident = current[0]
                heard = ", ".join(incident.parsed.details().values()) or "describe the car"
                lines = [f"RECORDING  {time.time() - incident.trigger_time:.0f} s", heard]
            else:
                lines = ["LISTENING  -  say: take a photo"]
            draw_hud(view, lines)
            cv2.imshow(window, view)
            if cv2.waitKey(1) & 0xFF in (ord("q"), 27):
                break
            if not live:                         # play a file at its real speed
                time.sleep(max(0.0, frame_time - (time.time() - loop_start)))
    except KeyboardInterrupt:
        print("\nStopping...")
    finally:
        builder.flush()
        cap.release()
        cv2.destroyAllWindows()
        to_save.put(None)
        print("Finishing saving and analysis, please wait (Ctrl+C to skip)...")
        while analyzer.is_alive():
            analyzer.join(0.5)
        print(f"{len(builder.finished)} incident(s) in {config.OUTPUT_DIR / 'incidents'}")


if __name__ == "__main__":
    main()
