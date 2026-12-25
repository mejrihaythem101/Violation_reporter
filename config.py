"""
config.py
---------
ONE place for every setting of the project.
Nothing else in the project should contain "magic numbers": if you want to
change a behaviour (model size, microphone, sensitivity...), you change it here.

Moving from your PC to the Raspberry Pi should mostly mean editing this file.
"""
from pathlib import Path

# ----------------------------------------------------------------------------
# Paths
# ----------------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent
MODELS_DIR = BASE_DIR / "models"            # Whisper (and later YOLO) weights
OUTPUT_DIR = BASE_DIR / "output"            # incident folders will go here
DEBUG_AUDIO_DIR = OUTPUT_DIR / "debug_audio"

# ----------------------------------------------------------------------------
# Microphone / audio input
# ----------------------------------------------------------------------------
SAMPLE_RATE = 16000     # Whisper expects 16 kHz mono. Do not change.
BLOCK_MS = 30           # audio is processed in blocks of 30 ms
MIC_DEVICE = None       # None = system default (auto-detect if unavailable);
                        # otherwise set the input device number.

# ----------------------------------------------------------------------------
# Whisper (faster-whisper)
# ----------------------------------------------------------------------------
# PC:            "base.en" (good balance) or "small.en" (more accurate, slower)
# Raspberry Pi:  "tiny.en"
WHISPER_MODEL = "base.en"
WHISPER_DEVICE = "cpu"
WHISPER_COMPUTE_TYPE = "int8"   # int8 = fastest on CPU, tiny accuracy loss
WHISPER_BEAM_SIZE = 1           # 1 = fastest. 5 = slightly more accurate.

# A "hint" that nudges Whisper toward the words we expect (brands, positions).
# If you ever see this text appear in the output when nobody spoke, shorten it.
INITIAL_PROMPT = (
    "Driver report about a road violation. Examples: take a photo, "
    "report violation, blue Kia Rio, white Toyota Yaris, black Hyundai Accent, "
    "red Peugeot 208, grey Renault Clio, left shoulder, right shoulder, speeding."
)

# Whisper sometimes "invents" short texts from pure noise. Ignore these.
IGNORED_TEXTS = {"", "you", "thank you", "thanks for watching", "bye"}

# ----------------------------------------------------------------------------
# Voice activity detection (decides WHEN the driver is speaking)
# ----------------------------------------------------------------------------
VAD_CALIBRATION_S = 1.5     # at startup: stay quiet so we measure background noise
VAD_NOISE_MULTIPLIER = 3.0  # speech = louder than (noise level x this)
VAD_MIN_THRESHOLD = 0.01    # never go below this loudness threshold
VAD_START_MS = 120          # must be loud for this long to count as speech start
VAD_END_SILENCE_MS = 800    # this much silence = the sentence is finished
PRE_ROLL_MS = 300           # keep this much audio BEFORE speech start (first syllable)
MIN_UTTERANCE_S = 0.5       # ignore anything shorter (clicks, coughs)
MAX_UTTERANCE_S = 12.0      # safety cap for a single utterance

# ----------------------------------------------------------------------------
# Debugging
# ----------------------------------------------------------------------------
SAVE_DEBUG_AUDIO = True     # save each utterance as .wav so you can listen to it

# ----------------------------------------------------------------------------
# Command parser
# ----------------------------------------------------------------------------
# Any of these (even slightly mis-transcribed) starts an incident.
TRIGGER_PHRASES = [
    "take a photo",
    "take photo",
    "take a picture",
    "take a pic",
    "take the photo",
    "report violation",
    "report a violation",
    "mark incident",
]
TRIGGER_MIN_SCORE = 85      # 0-100. Lower = catches more mis-hearings, more false triggers
FUZZY_MIN_SCORE = 85        # 0-100. How close a mis-written brand/model must be
FUZZY_MIN_WORD_LEN = 5      # fuzzy matching only for words at least this long

# ----------------------------------------------------------------------------
# Linking speech and parser (incident_builder.py)
# ----------------------------------------------------------------------------
DESCRIPTION_WINDOW_S = 15.0   # after the trigger, the driver has this long to describe the car
DESCRIPTION_GRACE_S = 4.0     # extra wait so the last sentence can finish being transcribed

# ----------------------------------------------------------------------------
# Video buffer (recorder.py)
# ----------------------------------------------------------------------------
PRE_EVENT_S = 5.0        # seconds kept from BEFORE you say the trigger
BUFFER_SLACK_S = 25.0    # extra history, because transcription takes a moment
JPEG_QUALITY = 90        # quality of the frames held in memory

# ----------------------------------------------------------------------------
# Choosing the violating car (target_selector.py)
# ----------------------------------------------------------------------------
MATCH_MIN_SCORE = 0.45   # below this, no car is marked red
MATCH_MIN_FRAMES = 5     # ignore vehicles seen in fewer frames
MATCH_WINDOW_S = 4.0     # position is judged this close to the trigger moment

# ----------------------------------------------------------------------------
# Computer vision (YOLO) and video input
# ----------------------------------------------------------------------------
# YOLO26 sizes:  n (nano) < s (small) < m (medium) < l (large) < x (extra large)
#   PC:              "yolo26s.pt"  (try "yolo26m.pt" if you have an NVIDIA GPU)
#   Raspberry Pi 4: "yolo26n.pt"
YOLO_MODEL = "yolo26s.pt"
YOLO_IMAGE_SIZE = 640       # bigger (960, 1280) sees distant cars better but is slower
YOLO_CONFIDENCE = 0.30      # lower = more detections (and more false ones)
YOLO_DEVICE = None          # None = automatic (NVIDIA GPU if available, else CPU)
TRACKER_CONFIG = "bytetrack.yaml"   # gives every vehicle a stable ID
PROCESS_EVERY_N_FRAMES = 1  # 1 = every frame. On the Raspberry Pi try 2 or 3.

# COCO class numbers we care about. Everything else YOLO knows (people,
# traffic lights...) is ignored.
VEHICLE_CLASSES = {2: "car", 3: "motorcycle", 5: "bus", 7: "truck"}

# Video input (test videos or the live camera)
VIDEOS_DIR = BASE_DIR / "videos"
CAMERA_INDEX = 0            # 0 = usually the laptop webcam, 1 = your USB camera
CAMERA_WIDTH = 1280
CAMERA_HEIGHT = 720
CAMERA_FPS = 30
DISPLAY_MAX_WIDTH = 1280    # only affects the preview window, not the processing
