"""
incident_builder.py
-------------------
THE LINK between speech_to_text.py and command_parser.py.

It receives every sentence the driver says (an Utterance), asks the parser what
it means, and decides what to do. It is a tiny state machine with two states:

    IDLE  --driver says the trigger phrase-->  OPEN (collecting details)
    OPEN  --time is up / new trigger-------->  IDLE  (incident finished)

While OPEN, every new sentence is parsed and its details are MERGED into the
incident. So the driver can say everything in one sentence:

    "take a photo, blue Kia on the left shoulder"

or in two:

    "take a photo"   ...then...   "blue Kia on the left shoulder, speeding"

Two CALLBACKS are the plug-in points for the rest of the project:
    on_trigger(incident)  -> a trigger was heard: start keeping the video clip
    on_ready(incident)    -> details are complete: analyse the clip with YOLO,
                             pick the violating car, write the report

This module knows nothing about microphones, video or YOLO. It only turns
sentences into Incident objects, which makes it easy to test with fake sentences.
"""
import logging
import time
from datetime import datetime
from typing import Callable, List, Optional

import config
from command_parser import CommandParser
from schemas import Incident, Utterance

log = logging.getLogger(__name__)

Callback = Optional[Callable[[Incident], None]]


class IncidentBuilder:
    def __init__(self, parser: CommandParser,
                 on_trigger: Callback = None,
                 on_ready: Callback = None,
                 window_s: Optional[float] = None,
                 grace_s: Optional[float] = None) -> None:
        self._parser = parser
        self._on_trigger = on_trigger
        self._on_ready = on_ready
        self._window_s = config.DESCRIPTION_WINDOW_S if window_s is None else window_s
        self._grace_s = config.DESCRIPTION_GRACE_S if grace_s is None else grace_s

        self._open: Optional[Incident] = None   # the incident being collected (or None)
        self._opened_at = 0.0                   # when the trigger sentence ENDED
        self._used_ids: set = set()
        self.finished: List[Incident] = []      # everything completed so far

    @property
    def is_open(self) -> bool:
        return self._open is not None

    # ------------------------------------------------------------------
    # 1. Feed it every sentence the driver says
    # ------------------------------------------------------------------
    def feed(self, utt: Utterance) -> None:
        parsed = self._parser.parse(utt.text)

        # This sentence started AFTER the description window: the open
        # incident is already complete, and this sentence is not part of it.
        if self._open and utt.started_at - self._opened_at > self._window_s:
            self._finish("description window ended")

        # A trigger phrase always starts a NEW incident.
        if parsed.is_trigger:
            if self._open:
                self._finish("a new trigger was heard")
            self._start(utt, parsed)
            return

        # No trigger: the sentence only matters if an incident is open.
        if self._open:
            self._open.description_text = f"{self._open.description_text} {utt.text}".strip()
            self._open.parsed.merge(parsed)
            log.info("Details added -> %s | still missing: %s",
                     self._open.parsed.details() or "-", self._open.parsed.missing())
        else:
            log.info("Ignored (no trigger phrase, no incident open): %r", utt.text)

    # ------------------------------------------------------------------
    # 2. Call it a few times per second so incidents close ON TIME
    # ------------------------------------------------------------------
    def tick(self, now: Optional[float] = None) -> None:
        """
        Closes the open incident once its time is up, even if the driver says
        nothing more. The grace time covers the last sentence still being
        transcribed (Whisper needs a second or two).
        """
        now = time.time() if now is None else now
        if self._open and now - self._opened_at > self._window_s + self._grace_s:
            self._finish("description window ended")

    def flush(self) -> None:
        """Finish whatever is still open (used when the program stops)."""
        if self._open:
            self._finish("program stopped")

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------
    def _start(self, utt: Utterance, parsed) -> None:
        incident = Incident(
            incident_id=self._new_id(utt.started_at),
            trigger_time=utt.started_at,   # when the driver STARTED speaking: used to cut the video
            trigger_text=utt.text,
            parsed=parsed,
        )
        self._open = incident
        self._opened_at = utt.ended_at
        log.info("TRIGGER %r -> incident %s opened. Details so far: %s",
                 utt.text, incident.incident_id, parsed.details() or "-")
        self._call(self._on_trigger, incident)

    def _finish(self, reason: str) -> None:
        incident, self._open = self._open, None
        self.finished.append(incident)
        log.info("Incident %s finished (%s): %s", incident.incident_id, reason,
                 incident.parsed.details() or "no details given")
        self._call(self._on_ready, incident)

    def _new_id(self, timestamp: float) -> str:
        """Readable and unique: 20261224_231502 (adds _2, _3... if needed)."""
        base = datetime.fromtimestamp(timestamp).strftime("%Y%m%d_%H%M%S")
        candidate, n = base, 1
        while candidate in self._used_ids:
            n += 1
            candidate = f"{base}_{n}"
        self._used_ids.add(candidate)
        return candidate

    @staticmethod
    def _call(callback: Callback, incident: Incident) -> None:
        """A bug in a callback must never stop the program from listening."""
        if callback is None:
            return
        try:
            callback(incident)
        except Exception:
            log.exception("A callback failed (the program keeps running)")
