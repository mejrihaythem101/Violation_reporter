"""Rolling video buffer and incident clip recording."""
from datetime import datetime
import math
from pathlib import Path
import tempfile
import time
from typing import Optional

import cv2

import config


class IncidentRecorder:
    """Keep a short rolling buffer and save it with footage recorded after a trigger."""

    def __init__(self, output_dir: Path, fps: float, frame_size: tuple,
                 pre_roll_seconds: float = config.VIDEO_PRE_ROLL_SECONDS,
                 segment_seconds: float = config.VIDEO_SEGMENT_SECONDS):
        if not math.isfinite(fps) or fps <= 0:
            raise ValueError("fps must be a finite value greater than zero")
        if len(frame_size) != 2 or min(frame_size) <= 0:
            raise ValueError("frame_size must be (width, height) with positive values")
        if (not math.isfinite(pre_roll_seconds) or not math.isfinite(segment_seconds)
                or pre_roll_seconds <= 0 or segment_seconds <= 0):
            raise ValueError("buffer and segment durations must be greater than zero")

        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.fps = fps
        self.frame_size = tuple(frame_size)
        self.pre_roll_seconds = pre_roll_seconds
        self.segment_seconds = segment_seconds

        self._buffer_dir = tempfile.TemporaryDirectory(
            prefix=".video-buffer-", dir=str(self.output_dir))
        self._segments = []
        self._segment_writer = None
        self._segment_path = None
        self._segment_start = None
        self._segment_end = None
        self._segment_number = 0
        self._incident_writer = None
        self._incident_path = None
        self._last_timestamp = None
        self._closed = False

    @property
    def is_recording(self) -> bool:
        return self._incident_writer is not None

    @property
    def incident_path(self) -> Optional[Path]:
        return self._incident_path

    @property
    def buffered_seconds(self) -> float:
        if self.is_recording or self._last_timestamp is None:
            return 0.0
        starts = [segment[1] for segment in self._segments]
        if self._segment_start is not None:
            starts.append(self._segment_start)
        if not starts:
            return 0.0
        return min(self.pre_roll_seconds, self._last_timestamp - min(starts))

    def add_frame(self, frame, timestamp: Optional[float] = None) -> None:
        if self._closed:
            raise RuntimeError("recorder is closed")
        if frame.shape[:2] != (self.frame_size[1], self.frame_size[0]):
            raise ValueError("frame dimensions do not match frame_size")
        if len(frame.shape) != 3 or frame.shape[2] != 3:
            raise ValueError("frame must be a three-channel BGR image")

        timestamp = time.monotonic() if timestamp is None else timestamp
        if self._last_timestamp is not None and timestamp < self._last_timestamp:
            raise ValueError("frame timestamps must be nondecreasing")
        self._last_timestamp = timestamp

        if self.is_recording:
            self._incident_writer.write(frame)
            return

        if (self._segment_writer is not None
                and timestamp - self._segment_start >= self.segment_seconds):
            self._finish_segment()

        if self._segment_writer is None:
            self._start_segment(timestamp)
        self._segment_writer.write(frame)
        self._segment_end = timestamp
        self._prune_segments(timestamp - self.pre_roll_seconds)

    def start_incident(self, timestamp: Optional[float] = None) -> Path:
        if self._closed:
            raise RuntimeError("recorder is closed")
        if self.is_recording:
            raise RuntimeError("an incident is already being recorded")

        timestamp = time.monotonic() if timestamp is None else timestamp
        self._finish_segment()
        cutoff = timestamp - self.pre_roll_seconds
        segments = [segment for segment in self._segments if segment[2] >= cutoff]
        if not segments:
            raise RuntimeError("no buffered frames are available to save")

        path = self.output_dir / (
            f"incident_{datetime.now().strftime('%Y%m%d_%H%M%S_%f')}.mp4")
        writer = self._open_writer(path)
        copied = False
        try:
            for segment_path, _, _ in segments:
                self._copy_segment(segment_path, writer)
            copied = True
        finally:
            if not copied:
                writer.release()
                if path.exists():
                    path.unlink()

        self._incident_writer = writer
        self._incident_path = path
        self._clear_segments()
        return path

    def stop_incident(self) -> Path:
        if not self.is_recording:
            raise RuntimeError("no incident is being recorded")
        self._incident_writer.release()
        self._incident_writer = None
        return self._incident_path

    def close(self) -> None:
        if self._closed:
            return
        self._finish_segment()
        if self._incident_writer is not None:
            self._incident_writer.release()
            self._incident_writer = None
        self._buffer_dir.cleanup()
        self._closed = True

    def _start_segment(self, timestamp: float) -> None:
        path = Path(self._buffer_dir.name) / f"segment_{self._segment_number:06d}.mp4"
        self._segment_number += 1
        self._segment_writer = self._open_writer(path)
        self._segment_path = path
        self._segment_start = timestamp
        self._segment_end = timestamp

    def _finish_segment(self) -> None:
        if self._segment_writer is None:
            return
        self._segment_writer.release()
        self._segments.append(
            (self._segment_path, self._segment_start, self._segment_end))
        self._segment_writer = None
        self._segment_path = None
        self._segment_start = None
        self._segment_end = None

    def _prune_segments(self, cutoff: float) -> None:
        retained = []
        for path, start, end in self._segments:
            if end >= cutoff:
                retained.append((path, start, end))
            elif path.exists():
                path.unlink()
        self._segments = retained

    def _clear_segments(self) -> None:
        for path, _, _ in self._segments:
            if path.exists():
                path.unlink()
        self._segments.clear()

    def _open_writer(self, path: Path):
        writer = cv2.VideoWriter(
            str(path), cv2.VideoWriter_fourcc(*"mp4v"), self.fps, self.frame_size)
        if not writer.isOpened():
            writer.release()
            raise RuntimeError(f"could not open video writer for {path}")
        return writer

    @staticmethod
    def _copy_segment(path: Path, writer) -> None:
        capture = cv2.VideoCapture(str(path))
        if not capture.isOpened():
            capture.release()
            raise RuntimeError(f"could not read buffered video segment {path}")
        try:
            copied_frames = 0
            while True:
                ok, frame = capture.read()
                if not ok:
                    break
                writer.write(frame)
                copied_frames += 1
            if copied_frames == 0:
                raise RuntimeError(f"buffered video segment contains no frames: {path}")
        finally:
            capture.release()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.close()
