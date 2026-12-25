"""
main.py
-------
The entry point: it CONNECTS the modules. It contains no real logic of its own.

    microphone -> speech_to_text -> (queue) -> IncidentBuilder -> callbacks
                                                    |
                                          uses command_parser

Run from the project root:

    python main.py            voice mode: speak into the microphone
    python main.py --text     typing mode: type the sentences instead of speaking
                              (no microphone needed: useful to test and rehearse)

Stop with Ctrl+C.

WHY A THREAD?  Listening and transcribing can take a second or two. If the
main program waited for them, it could not check the clock. So the listening
runs in the background and drops each sentence into a queue; the main loop
takes sentences from the queue AND keeps ticking, so an incident closes on
time even when the driver says nothing more.
"""
import argparse
import dataclasses
import json
import logging
import queue
import threading
import time

import config
from command_parser import CommandParser
from incident_builder import IncidentBuilder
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


def on_trigger(incident: Incident) -> None:
    beep()
    print(f"\n>>> INCIDENT {incident.incident_id} STARTED. "
          f"Describe the car now ({config.DESCRIPTION_WINDOW_S:.0f} s).")
    # NEXT STEP (video buffer): tell the recorder to keep the 5 s before
    # incident.trigger_time and the 10 s after it.


def on_ready(incident: Incident) -> None:
    folder = config.OUTPUT_DIR / "incidents" / incident.incident_id
    folder.mkdir(parents=True, exist_ok=True)
    data = dataclasses.asdict(incident)
    (folder / "incident.json").write_text(
        json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")

    details = incident.parsed.details()
    print(f"\n=== INCIDENT {incident.incident_id} READY ===")
    print(f"    heard   : {incident.trigger_text!r} + {incident.description_text!r}")
    print(f"    details : {details or 'none given'}")
    print(f"    missing : {incident.parsed.missing()}")
    print(f"    saved   : {folder}")
    print("=" * 44)
    # NEXT STEP (vision): run YOLO on the saved clip, choose the violating car
    # that matches `details`, draw the red box, then write the final report.


# ----------------------------------------------------------------------------
# Background workers: each one turns "something the driver said" into an
# Utterance and puts it in the queue.
# ----------------------------------------------------------------------------
def voice_worker(inbox: queue.Queue) -> None:
    try:
        # Imported here: typing mode must work without the audio libraries.
        from speech_to_text import SpeechToText
        stt = SpeechToText()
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
    args = ap.parse_args()

    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s  %(levelname)s  %(message)s")

    builder = IncidentBuilder(CommandParser(), on_trigger=on_trigger, on_ready=on_ready)
    inbox: queue.Queue = queue.Queue()
    worker = keyboard_worker if args.text else voice_worker
    threading.Thread(target=worker, args=(inbox,), daemon=True).start()

    if args.text:
        print("\nTyping mode. Type a sentence and press Enter, e.g.:  take a photo")
        print("then:  blue Kia on the left shoulder, speeding      (Ctrl+C to stop)\n")
    else:
        print("\nVoice mode. Wait for 'Listening...', then say:  take a photo")
        print("then describe the car.   (Ctrl+C to stop)\n")

    try:
        while True:
            try:
                item = inbox.get(timeout=0.2)
            except queue.Empty:
                item = None
            if isinstance(item, Exception):
                raise item                   # a worker failed: show the real error
            if item is not None:
                builder.feed(item)
            builder.tick()                   # closes incidents whose time is up
    except KeyboardInterrupt:
        print("\nStopping...")
    finally:
        builder.flush()
        print(f"{len(builder.finished)} incident(s) captured in "
              f"{config.OUTPUT_DIR / 'incidents'}")


if __name__ == "__main__":
    main()
