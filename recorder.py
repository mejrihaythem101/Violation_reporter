"""
recorder.py
-----------
The rolling buffer: ALWAYS remembers the last few seconds of camera and
microphone. When an incident starts, those seconds are copied into a clip,
and the clip keeps growing until the incident is finished.

Frames are kept as JPEG in memory (about 10x smaller than raw images).
"""
import logging
import subprocess
import threading
import time
import wave
from collections import deque
from pathlib import Path

import cv2
import numpy as np

import config

log = logging.getLogger(__name__)


class Recorder:
    def __init__(self) -> None:
        self._lock = threading.Lock()        # audio arrives from another thread
        self._frames: deque = deque()        # (time, jpeg)
        self._audio: deque = deque()         # (time, samples, sample_rate)
        self._clips: dict = {}               # incident_id -> clip being recorded
        # History must cover the 5 s PLUS the time Whisper needs to hear the trigger
        self._keep_s = config.PRE_EVENT_S + config.BUFFER_SLACK_S

    def add_frame(self, frame, t: float) -> None:
        ok, jpeg = cv2.imencode(".jpg", frame,
                                [cv2.IMWRITE_JPEG_QUALITY, config.JPEG_QUALITY])
        if ok:
            self._add("frames", (t, jpeg))

    def add_audio(self, t: float, samples, sample_rate: int) -> None:
        self._add("audio", (t, samples, sample_rate))

    def _add(self, kind: str, item) -> None:
        with self._lock:
            buffer = self._frames if kind == "frames" else self._audio
            buffer.append(item)
            while item[0] - buffer[0][0] > self._keep_s:
                buffer.popleft()
            for clip in self._clips.values():
                clip[kind].append(item)

    def start(self, clip_id: str, trigger_time: float) -> None:
        since = trigger_time - config.PRE_EVENT_S
        with self._lock:
            self._clips[clip_id] = {
                "frames": [f for f in self._frames if f[0] >= since],
                "audio": [a for a in self._audio if a[0] >= since],
            }

    def stop(self, clip_id: str):
        with self._lock:
            return self._clips.pop(clip_id, None)


def add_voice(silent_video: Path, wav: Path, output: Path) -> bool:
    """Put the sound into the video (ffmpeg comes with the imageio-ffmpeg package)."""
    try:
        import imageio_ffmpeg
        command = [imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error",
                   "-i", str(silent_video)]
        if wav and wav.is_file():
            command += ["-i", str(wav), "-c:a", "aac"]
        command += ["-c:v", "libx264", "-preset", "veryfast", "-pix_fmt", "yuv420p",
                    "-vf", "scale=trunc(iw/2)*2:trunc(ih/2)*2", str(output)]
        subprocess.run(command, check=True)
        silent_video.unlink()
        return True
    except Exception:
        log.exception("Could not add the sound; keeping a silent video")
        silent_video.replace(output)
        return False


def save_clip(clip: dict, folder: Path) -> dict:
    """Write road.mp4 (raw road + your voice) and voice.wav. Returns what was saved."""
    folder.mkdir(parents=True, exist_ok=True)
    frames = clip["frames"]
    if not frames:
        raise RuntimeError("No camera frames were recorded for this incident")

    start, end = frames[0][0], frames[-1][0]
    duration = end - start
    fps = (len(frames) - 1) / duration if duration > 0 else 20.0
    fps = max(5.0, min(60.0, fps))

    # --- voice ---
    wav_path = None
    audio = [a for a in clip["audio"] if start <= a[0] <= end]
    if audio:
        rate = audio[0][2]
        silence = np.zeros(int(max(0.0, audio[0][0] - start) * rate), dtype=np.float32)
        samples = np.concatenate([silence] + [a[1] for a in audio])
        wav_path = folder / "voice.wav"
        with wave.open(str(wav_path), "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(rate)
            wf.writeframes((np.clip(samples, -1, 1) * 32767).astype(np.int16).tobytes())

    # --- video: pick frames by their real time, so it stays in sync with the voice ---
    first = cv2.imdecode(frames[0][1], cv2.IMREAD_COLOR)
    height, width = first.shape[:2]
    silent = folder / "road_silent.mp4"
    writer = cv2.VideoWriter(str(silent), cv2.VideoWriter_fourcc(*"mp4v"),
                             fps, (width, height))
    index, image = 0, first
    for k in range(int(duration * fps) + 1):
        t = start + k / fps
        previous = index
        while index + 1 < len(frames) and frames[index + 1][0] <= t:
            index += 1
        if index != previous:
            image = cv2.imdecode(frames[index][1], cv2.IMREAD_COLOR)
        writer.write(image)
    writer.release()
    add_voice(silent, wav_path, folder / "road.mp4")

    return {"video": "road.mp4", "voice": wav_path.name if wav_path else None,
            "video_start_time": start, "duration_s": round(duration, 1)}
