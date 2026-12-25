"""
Step 3 test: does the link between speech and parser behave correctly?
No microphone needed: we feed FAKE sentences with FAKE times.

    python -m tests.test_incident_builder
"""
import logging

from command_parser import CommandParser
from incident_builder import IncidentBuilder
from schemas import Utterance

WINDOW, GRACE = 15.0, 4.0
PARSER = CommandParser()


def say(text: str, at: float, length: float = 1.5) -> Utterance:
    """A fake sentence spoken at time `at` (seconds)."""
    return Utterance(text=text, started_at=at, ended_at=at + length)


def make():
    """A builder that records its callbacks in two lists."""
    triggered, ready = [], []
    builder = IncidentBuilder(PARSER, on_trigger=triggered.append, on_ready=ready.append,
                              window_s=WINDOW, grace_s=GRACE)
    return builder, triggered, ready


def test_two_sentences_are_merged():
    b, trig, ready = make()
    b.feed(say("take a photo", 100))
    b.feed(say("blue Kia on the left shoulder, speeding", 104))
    b.flush()
    inc = ready[0]
    assert len(trig) == 1 and len(ready) == 1
    assert inc.parsed.details() == {"color": "blue", "make": "Kia",
                                    "position": "left_shoulder", "violation": "speeding"}
    assert inc.trigger_time == 100 and inc.trigger_text == "take a photo"
    assert "blue Kia" in inc.description_text


def test_everything_in_one_sentence():
    b, trig, ready = make()
    b.feed(say("Take a photo, white Toyota Yaris right shoulder", 200))
    b.flush()
    d = ready[0].parsed.details()
    assert d["make"] == "Toyota" and d["model"] == "Yaris" and d["position"] == "right_shoulder"


def test_chatter_without_trigger_is_ignored():
    b, trig, ready = make()
    b.feed(say("what a nice day", 300))
    b.feed(say("blue Kia", 302))
    b.flush()
    assert trig == [] and ready == [] and not b.is_open


def test_late_description_is_not_added():
    b, trig, ready = make()
    b.feed(say("take a photo", 400))
    b.feed(say("red Peugeot 208", 400 + 1.5 + WINDOW + 1))   # after the window
    assert len(ready) == 1 and ready[0].parsed.color is None
    assert not b.is_open


def test_timer_closes_the_incident_on_time():
    b, trig, ready = make()
    b.feed(say("take a photo", 500))                          # sentence ends at 501.5
    b.tick(now=501.5 + WINDOW)                                # window over, grace not yet
    assert b.is_open and ready == []
    b.tick(now=501.5 + WINDOW + GRACE + 0.1)                  # grace over too
    assert not b.is_open and len(ready) == 1


def test_description_still_accepted_during_transcription_delay():
    # The driver STARTED the description inside the window; it only reaches us
    # during the grace time. It must still count.
    b, trig, ready = make()
    b.feed(say("take a photo", 600))
    b.tick(now=601.5 + WINDOW + 1)                            # still open (grace)
    b.feed(say("grey Hyundai i10", 601.5 + WINDOW - 0.5))     # started inside the window
    b.flush()
    assert ready[0].parsed.make == "Hyundai" and ready[0].parsed.model == "i10"


def test_a_second_trigger_starts_a_second_incident():
    b, trig, ready = make()
    b.feed(say("take a photo, black Audi", 700))
    b.feed(say("take a photo, grey Renault Clio", 705))
    b.flush()
    assert [i.parsed.make for i in ready] == ["Audi", "Renault"]
    assert len({i.incident_id for i in ready}) == 2


def test_ids_are_unique_even_in_the_same_second():
    b, trig, ready = make()
    b.feed(say("take a photo", 800.1, 0.1))
    b.feed(say("take a photo", 800.6, 0.1))
    b.flush()
    assert len({i.incident_id for i in ready}) == 2


def test_a_crashing_callback_does_not_stop_the_builder():
    def boom(_):
        raise RuntimeError("bug in my callback")
    b = IncidentBuilder(PARSER, on_trigger=boom, on_ready=boom, window_s=WINDOW, grace_s=GRACE)
    b.feed(say("take a photo", 900))          # on_trigger raises: must be swallowed
    b.flush()                                  # on_ready raises: must be swallowed
    assert len(b.finished) == 1


def main() -> None:
    logging.disable(logging.CRITICAL)          # keep the output clean
    tests = [(n, f) for n, f in sorted(globals().items())
             if n.startswith("test_") and callable(f)]
    passed = 0
    for name, fn in tests:
        try:
            fn()
            passed += 1
            print(f"ok    {name}")
        except AssertionError as exc:
            print(f"FAIL  {name}  {exc!r}")
    print(f"\n{passed}/{len(tests)} tests passed.")


if __name__ == "__main__":
    main()
