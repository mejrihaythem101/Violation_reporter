# Violation Reporter

A voice-assisted road-violation reporter for a dashcam (Embedded Systems mini-project).
The driver says **"take a photo"** and describes the car ("blue Kia, left shoulder,
speeding"). The system turns the speech into text, understands the details, keeps
the video around that moment, finds the vehicle with YOLO and builds a report.

The human decides what is a violation; the software documents it.

## Status

| Part | File(s) | State |
|---|---|---|
| Speech to text (faster-whisper) | `speech_to_text.py` | done, tested |
| Command parser (rules + fuzzy matching) | `command_parser.py`, `vocabulary.py` | done, 28 tests |
| Link speech -> parser -> incident | `incident_builder.py`, `main.py` | done, 9 tests |
| Vehicle detection + tracking (YOLO26) | `vehicle_tracker.py`, `video_source.py`, `drawing.py` | done, viewer tested |
| Video buffer / clip saving (with voice) | `recorder.py` | done |
| Target selection (red box) | `target_selector.py`, `analyze.py` | done, tune on real footage |
| Incident report (folder + spreadsheet) | `incident_report.py` | in progress |

## Setup (Windows, Python 3.12 64-bit)

```
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Models (Whisper, YOLO) download automatically on first use (internet needed) into `models/`.
After every `git pull`, run the last command again (new libraries may have been added).

## Run

```
.\.venv\Scripts\python.exe main.py            # voice mode (microphone)
.\.venv\Scripts\python.exe main.py --text     # type the sentences instead of speaking
```

## Tests (run from the project root)

```
python -m tests.test_parser             # parser, no hardware needed
python -m tests.test_incident_builder   # speech/parser link, no hardware needed
python -m tests.test_mic_levels         # microphone check
python -m tests.test_speech_live        # live speech to text
python -m tests.find_cameras            # which camera number is my USB camera?
python -m tests.test_vehicle_view --source road.mp4   # YOLO on a video in videos/
python -m tests.record_road_video --camera 1          # record road footage
```

## Structure

```
config.py           every setting in one place
schemas.py          shared data containers (Utterance, ParsedCommand, Incident, TrackedVehicle)
speech_to_text.py   microphone -> text
command_parser.py   text -> structured details (color, make, model, position...)
vocabulary.py       the words the parser knows
incident_builder.py links speech and parser, opens/closes incidents, plug-in callbacks
main.py             entry point
vehicle_tracker.py  YOLO detection + tracking
video_source.py     video file or live camera, same interface
drawing.py          boxes, labels, overlay
tests/              one small script per module
```
