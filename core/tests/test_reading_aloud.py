"""What Core reads aloud itself: reminders, updates, and answers that came after a conversation ended."""
from __future__ import annotations

import asyncio
import json
import time

import pytest

from franklin.board import AgentBoard
from test_server_regressions import FakeProvider, FakeWS, make_session

SECOND = b"\x01\x00" * 16000


async def eventually(check, timeout=5.0):
    async with asyncio.timeout(timeout):
        while not check():
            await asyncio.sleep(0.01)


class Voice:
    """Says each text as so many seconds of audio, marked with which text it is."""

    def __init__(self, seconds: float = 0.6):
        self.seconds, self.said = seconds, []

    async def synthesize_stream(self, text: str):
        self.said.append(text)
        mark = len(self.said)
        for _ in range(int(self.seconds * 10)):
            await asyncio.sleep(0)
            yield bytes([mark, 0]) * 1600


class PacedWS(FakeWS):
    """Takes audio at speaking pace, as the USB link does."""

    async def send(self, item):
        await super().send(item)
        if isinstance(item, bytes):
            await asyncio.sleep(len(item) / 32000)


def session_reading(voice, ws=None):
    session = make_session(speech=voice)
    if ws is not None:
        session.ws = ws
    return session


def audio(session) -> list[int]:
    """Which text each piece of audio sent to T2 belongs to."""
    return [item[0] for item in session.ws.sent if isinstance(item, bytes)]


def states(session) -> list[str]:
    return [m["state"] for m in session.ws.json_sent("state")]


@pytest.mark.asyncio
@pytest.mark.parametrize("ws", [None, PacedWS])
async def test_a_tap_on_action_stops_what_is_being_read(ws):
    voice = Voice(5.0)
    session = session_reading(voice, ws() if ws else None)
    reading = asyncio.create_task(session._speak_classic("a long status report"))
    await eventually(lambda: len(audio(session)) > 2)
    await session.handle_json({"type": "stop", "cancel_all": False})
    sent = len(audio(session))
    assert await asyncio.wait_for(reading, 1.0) is True         # they chose not to hear the rest
    await asyncio.sleep(0.15)
    assert len(audio(session)) <= sent + 1
    assert session._state == "idle"


@pytest.mark.asyncio
async def test_updates_are_read_without_holding_up_t2s_messages(monkeypatch):
    session = session_reading(Voice(5.0), PacedWS())
    monkeypatch.setattr(type(session), "board", AgentBoard())
    session._hold_note("Codex is done.", "codex", False)
    began = time.monotonic()
    await session.handle_json({"type": "read_held"})
    assert time.monotonic() - began < 0.2                       # it used to return only once all was said
    await eventually(lambda: audio(session))
    await session.handle_json({"type": "stop", "cancel_all": False})
    sent = len(audio(session))
    await asyncio.sleep(0.2)
    assert len(audio(session)) <= sent + 1


@pytest.mark.asyncio
async def test_a_second_tap_does_not_read_the_updates_twice(monkeypatch):
    voice = Voice(0.2)
    session = session_reading(voice)
    monkeypatch.setattr(type(session), "board", AgentBoard())
    session._hold_note("Codex is done.", "codex", False)
    for _ in range(3):
        await session.handle_json({"type": "read_held"})
    await eventually(lambda: "idle" in states(session))
    await asyncio.sleep(0.05)
    assert voice.said == ["Codex is done."]


@pytest.mark.asyncio
async def test_two_things_are_read_one_after_the_other():
    session = session_reading(Voice(0.4))
    await asyncio.gather(session._speak_classic("first"), session._speak_classic("second"))
    heard = audio(session)
    assert heard == sorted(heard) and set(heard) == {1, 2}      # never mixed up
    assert states(session) == ["speaking", "idle", "speaking", "idle"]


@pytest.mark.asyncio
async def test_lights_stay_on_speaking_until_t2_has_said_it_all():
    session = session_reading(Voice(0.5))
    began = time.monotonic()
    await session._speak_classic("hello")
    assert time.monotonic() - began >= 0.45                     # the audio itself is sent at once


@pytest.mark.asyncio
async def test_a_long_reading_is_not_sent_faster_than_t2_can_hold(monkeypatch):
    monkeypatch.setattr("franklin.server.READ_AHEAD_S", 0.5)
    session = session_reading(Voice(10.0))
    reading = asyncio.create_task(session._speak_classic("a very long answer"))
    await asyncio.sleep(0.3)
    sent_s = sum(len(item) for item in session.ws.sent if isinstance(item, bytes)) / 32000
    assert 0.5 <= sent_s <= 1.0
    await session.handle_json({"type": "stop", "cancel_all": False})
    await reading


@pytest.mark.asyncio
async def test_a_new_conversation_ends_what_was_being_read():
    provider = FakeProvider()
    session = make_session(mode="duplex", speech=Voice(5.0), providers=[provider])
    reading = asyncio.create_task(session._speak_classic("an answer from before"))
    await eventually(lambda: len(audio(session)) > 2)
    await session.handle_json({"type": "wake", "source": "button", "barge_in": False, "preroll_ms": 0})
    await eventually(lambda: session._provider is provider)
    sent = len(audio(session))
    await asyncio.wait_for(reading, 1.0)
    await asyncio.sleep(0.1)
    assert len(audio(session)) == sent
    assert states(session)[-1] != "idle"                        # the old reading mustn't end the new one's lights
    await session._close_duplex("test", enter_standby=False)


@pytest.mark.asyncio
async def test_a_reminder_talked_over_at_once_is_said_again():
    session = make_session(mode="duplex", speech=Voice(5.0), providers=[FakeProvider()])
    session.schedule = None
    task = asyncio.create_task(session._say_due(7, "reminder", "call mom", 0))
    await eventually(lambda: audio(session), timeout=3.0)
    await session.handle_json({"type": "wake", "source": "button", "preroll_ms": 0})
    await task
    assert session.ws.json_sent("reminder_done") == []
    await session._close_duplex("test", enter_standby=False)


@pytest.mark.asyncio
async def test_a_reminder_the_user_stopped_is_done():
    session = session_reading(Voice(5.0))
    task = asyncio.create_task(session._say_due(7, "reminder", "call mom", 0))
    await eventually(lambda: audio(session), timeout=3.0)
    await session.handle_json({"type": "stop", "cancel_all": False})
    await task
    assert session.ws.json_sent("reminder_done") == [{"type": "reminder_done", "id": 7}]


@pytest.mark.asyncio
async def test_cancel_everything_drops_what_is_still_to_be_read():
    voice = Voice(5.0)
    session = session_reading(voice)
    readings = [asyncio.create_task(session._speak_classic(text)) for text in ("one", "two")]
    await eventually(lambda: audio(session))
    await session.handle_json({"type": "stop", "cancel_all": True})
    await asyncio.wait_for(asyncio.gather(*readings), 1.0)
    assert voice.said == ["one"]


@pytest.mark.asyncio
async def test_a_late_answer_waits_for_the_conversation_that_is_open_now():
    voice, old, new = Voice(0.2), FakeProvider(), FakeProvider()
    session = make_session(mode="duplex", speech=voice)
    asked = asyncio.Event()

    class Agent:
        about_user = ""

        async def ask(self, *args, **kwargs):
            asked.set()
            await answered.wait()
            return "Your meeting is at three."

    answered = asyncio.Event()
    session.agent = Agent()
    session._provider = old
    session._job_session["job"] = old
    session._active_jobs["job"] = job = asyncio.create_task(
        session._run_delegated_job(old, "call", "ask_agent", {"request": "when is my meeting?"}, "job"))
    await asked.wait()
    session._provider = new                                     # they hung up, then started talking again
    assert not session._asked_here(session._active_jobs) and not session._asked_here(session._ring_jobs)
    answered.set()
    await job
    await asyncio.sleep(0.4)
    assert voice.said == []
    session._provider = None
    await eventually(lambda: voice.said)
    assert voice.said == ["Your meeting is at three."]
    assert old.tool_results == new.tool_results == []


@pytest.mark.asyncio
async def test_a_failure_after_hanging_up_is_still_told():
    voice, provider = Voice(0.2), FakeProvider()
    session = make_session(mode="duplex", speech=voice)

    class Agent:
        about_user = ""

        async def ask(self, *args, **kwargs):
            session._provider = None
            raise RuntimeError("Hermes HTTP 429: usage limit")

    session.agent = Agent()
    session._provider = provider
    await session._run_delegated_job(provider, "call", "ask_agent", {"request": "when is my meeting?"}, "job")
    await eventually(lambda: voice.said)
    assert "out of usage" in voice.said[0]
    assert provider.tool_results == []


@pytest.mark.asyncio
async def test_an_answer_after_hanging_up_is_kept_in_quiet_mode():
    voice, provider = Voice(0.2), FakeProvider()
    session = make_session(mode="duplex", speech=voice)
    session.quiet_mode = True

    class Agent:
        about_user = ""

        async def ask(self, *args, **kwargs):
            session._provider = None
            return "Three o'clock."

    session.agent = Agent()
    session._provider = provider
    await session._run_delegated_job(provider, "call", "ask_agent", {"request": "when is my meeting?"}, "job")
    await asyncio.sleep(0.4)
    assert voice.said == [] and session._held_results == ["Three o'clock."]
    assert json.loads(session.ws.sent[-1]).get("type") in ("task", "state")
