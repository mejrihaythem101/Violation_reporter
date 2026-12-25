"""Tests for rolling pre-event and incident video recording."""
from pathlib import Path
import queue
import tempfile
import threading
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import cv2
import numpy as np

from command_parser import CommandParser
from tests.record_road_video import is_video_trigger, listen_for_trigger
from video_recorder import IncidentRecorder


class VideoTriggerTests(unittest.TestCase):
    def test_only_take_a_photo_starts_video_recording(self):
        parser = CommandParser()

        self.assertTrue(is_video_trigger(parser, "Take a photo!"))
        self.assertTrue(is_video_trigger(parser, "Take a foto"))
        self.assertFalse(is_video_trigger(parser, "take photo"))
        self.assertFalse(is_video_trigger(parser, "report violation"))
        self.assertFalse(is_video_trigger(parser, "blue car"))

    def test_speech_listener_emits_only_the_video_trigger(self):
        stop_event = threading.Event()
        speech_to_text = Mock()
        speech_to_text.listen.return_value = iter([
            SimpleNamespace(text="take a photo"),
            SimpleNamespace(text="report violation"),
        ])
        events = queue.Queue()

        with patch("tests.record_road_video.SpeechToText",
                   return_value=speech_to_text):
            listen_for_trigger(events, stop_event)

        speech_to_text.listen.assert_called_once_with(stop_event)
        self.assertEqual(
            [events.get_nowait(), events.get_nowait(), events.get_nowait()],
            [("heard", "take a photo"), ("trigger", "take a photo"),
             ("heard", "report violation")],
        )


class IncidentRecorderTests(unittest.TestCase):
    def test_incident_contains_recent_preroll_and_frames_after_trigger(self):
        with tempfile.TemporaryDirectory() as output_dir:
            recorder = IncidentRecorder(
                Path(output_dir), fps=10, frame_size=(64, 48),
                pre_roll_seconds=0.5, segment_seconds=0.2)
            try:
                for index in range(20):
                    frame = np.full((48, 64, 3), index * 10, dtype=np.uint8)
                    recorder.add_frame(frame, timestamp=index / 10)

                self.assertAlmostEqual(recorder.buffered_seconds, 0.5)
                path = recorder.start_incident(timestamp=1.9)
                self.assertTrue(recorder.is_recording)
                recorder.add_frame(np.full((48, 64, 3), 200, dtype=np.uint8),
                                   timestamp=2.0)
                recorder.add_frame(np.full((48, 64, 3), 220, dtype=np.uint8),
                                   timestamp=2.1)
                self.assertEqual(recorder.stop_incident(), path)
                self.assertFalse(recorder.is_recording)

                capture = cv2.VideoCapture(str(path))
                self.assertTrue(capture.isOpened())
                means = []
                while True:
                    ok, frame = capture.read()
                    if not ok:
                        break
                    means.append(float(frame.mean()))
                capture.release()

                self.assertGreaterEqual(len(means), 7)
                self.assertLessEqual(len(means), 10)
                self.assertGreater(means[0], 125)
                self.assertGreater(means[-1], 180)
            finally:
                recorder.close()


if __name__ == "__main__":
    unittest.main()
