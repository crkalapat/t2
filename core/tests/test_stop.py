""""Franklin, stop": T2 goes quiet or an agent's task is stopped, without a word. And not saying things twice."""

import asyncio
import json
import time

import httpx
import pytest

from franklin import server
from franklin.board import AgentBoard
from franklin.config import JuntoCfg
from franklin.duplex import DuplexEvent
from franklin.junto import JuntoClient, Sent
from franklin.server import stop_word
from test_server_regressions import FakeProvider, FakeWS, dispose, eventually, make_session

PCM = b"\x01\x00" * 1600


@pytest.fixture(autouse=True)
def fresh(monkeypatch):
    monkeypatch.setattr(JuntoClient, "sent", [])
    monkeypatch.setattr(JuntoClient, "_held", [])
    monkeypatch.setattr(server.T2DeviceSession, "board", AgentBoard())


@pytest.mark.parametrize("said,word", [
    ("Franklin, stop.", "stop"), ("Stop it, please.", "stop"), ("Okay, that's enough.", "stop"), ("stop stop stop", "stop"),
    ("Franklin, be quiet.", "stop"), ("Never mind.", "never"), ("forget it", "never"), ("cancel that", "cancel"),
    ("Stop the pasta timer.", ""), ("Tell Codex to stop.", ""), ("Don't stop.", ""), ("stop using tabs in my code", ""), ("", "")])
def test_what_counts_as_just_stop(said, word):
    assert stop_word(said) == word


class Talk:
    """A conversation that's open, and Junto on the other end"""

    def __init__(self, stops=("codex",)):
        self.ws, self.provider, self.asked = FakeWS(), FakeProvider(), []
        self.session = make_session(self.ws)
        self.session._provider = self.provider
        self.stops = list(stops)
        self.client = JuntoClient(JuntoCfg(url="http://junto"), transport=httpx.MockTransport(self.hub))

    def hub(self, request):
        self.asked.append((request.url.path, json.loads(request.content or b"{}")))
        return httpx.Response(200, json={"stopped": self.stops})

    def gave(self, key, ago=60.0, coding=True):
        sent = Sent(key, key.capitalize(), coding, f"m-{key}", f"r-{key}", self.client, time.monotonic() - ago)
        JuntoClient.sent.append(sent)
        if coding:
            self.session.board.start(key, sent.name, "voice")
        return sent

    async def says(self, text):
        await self.session._handle_duplex_event(self.provider, DuplexEvent(kind="transcript", role="user", text=text), [False])

    async def model_talks(self, seconds=0.1):
        if self.session._provider is not self.provider:
            return                      # hung up on: the reader drops what it still says
        await self.session._handle_duplex_event(self.provider, DuplexEvent(kind="audio", audio_pcm16=PCM * round(seconds * 10)), [False])

    @property
    def audio(self):
        return [m for m in self.ws.sent if isinstance(m, bytes)]


@pytest.mark.asyncio
async def test_stop_while_t2_talks_only_ends_the_talking():
    t = Talk()
    t.gave("codex")
    await t.model_talks(5)
    t.session._cut_reply()              # it heard its name and went quiet
    before = len(t.audio)
    await t.says("Franklin, ")
    await t.says("stop.")
    await t.model_talks()               # "Okay!"
    assert len(t.audio) == before and t.session._provider is None
    assert not t.asked and t.session.board.is_open("codex")
    await dispose(t.session)


@pytest.mark.asyncio
async def test_stop_in_silence_stops_the_one_task_there_is():
    t = Talk()
    t.gave("codex")
    await t.says("Franklin, stop.")
    await eventually(lambda: t.asked)
    assert t.asked == [("/api/v1/messages/m-codex/stop", {})]
    await eventually(lambda: not t.session.board.is_open("codex"))
    assert not t.audio and t.session._provider is None
    assert not t.session._tasks_out()
    await dispose(t.session)


@pytest.mark.asyncio
@pytest.mark.parametrize("answer,stopped", [("Codex.", ["codex"]), ("the kodak one", ["codex"]), ("both", ["codex", "claude"]),
                                            ("what's the weather", []),
                                            ("tell codex to add a test for that", [])])
async def test_which_of_two_is_asked(answer, stopped):
    t = Talk()
    t.gave("codex", ago=300)
    t.gave("claude", ago=200)
    said = []

    async def speak(text, tint="none"):
        said.append(text)
        return True
    t.session._speak_classic = speak
    await t.says("Franklin, stop.")
    await t.model_talks()               # "Understood."
    await eventually(lambda: said)
    assert said == ["Stop which one: Codex or Claude?"] and not t.asked and not t.audio
    t.session._heard_words_at -= 5
    await t.says(answer)
    if stopped:                         # it takes the name for a new request
        await t.session._handle_duplex_event(
            t.provider, DuplexEvent(kind="tool_call", call_id="c", tool_name="ask_agent", tool_args={"request": answer}), [False])
        assert not t.session._active_jobs
    await t.model_talks()
    assert [path for path, _ in t.asked] == [f"/api/v1/messages/m-{key}/stop" for key in stopped]
    assert bool(t.audio) is not bool(stopped)       # anything else is for the voice model
    await dispose(t.session)


@pytest.mark.asyncio
async def test_the_voice_model_can_stop_one_by_name():
    t = Talk()
    t.gave("codex", ago=300)
    t.gave("claude", ago=200)
    await t.session._stop_tool(t.provider, "c1", "")
    assert "Codex or Claude" in t.provider.tool_results[0][2]
    await t.session._stop_tool(t.provider, "c2", "Claude")
    assert t.asked == [("/api/v1/messages/m-claude/stop", {})] and t.session.board.is_open("codex")
    await dispose(t.session)


@pytest.mark.asyncio
async def test_the_one_just_sent_is_the_one_they_mean():
    t = Talk()
    t.gave("codex", ago=300)
    t.gave("fx", ago=5)
    await t.model_talks(1)              # "fx is on it"
    await t.says("no, stop")
    await eventually(lambda: t.asked)
    assert t.asked[0][0] == "/api/v1/messages/m-fx/stop" and t.session.board.is_open("codex")
    await dispose(t.session)


@pytest.mark.asyncio
async def test_stopping_an_alarm_leaves_the_agents_alone():
    t = Talk()
    t.gave("codex")
    t.session.schedule = server.Schedule()
    alarm = {"id": 1, "kind": "alarm", "label": "Alarm", "at": time.time()}
    await t.session.handle_json({"type": "timers", "items": [{**alarm, "ringing": True}]})
    await t.session.handle_json({"type": "timers", "items": []})
    await t.says("Franklin, stop.")
    await eventually(lambda: t.session._provider is None)
    assert not t.asked and t.session.board.is_open("codex")
    await dispose(t.session)


@pytest.mark.asyncio
async def test_cancel_that_without_a_recent_task_is_for_the_voice_model():
    t = Talk()
    t.gave("codex", ago=600)
    await t.says("cancel that")
    await t.model_talks()
    assert t.audio and not t.asked and t.session._provider is t.provider
    await t.says("never mind")          # an old task isn't what they mean
    await eventually(lambda: t.session._provider is None)
    assert not t.asked
    await dispose(t.session)


@pytest.mark.asyncio
async def test_an_agent_junto_cant_stop_is_told_and_its_answer_dropped():
    t = Talk(stops=())
    sent = t.gave("dot", ago=40, coding=False)
    sent.late = asyncio.create_task(asyncio.sleep(60))
    await t.says("stop")
    await eventually(lambda: len(t.asked) == 2)
    assert t.asked[1][0] == "/api/v1/rooms/r-dot/messages" and "stop" in t.asked[1][1]["body"]
    await asyncio.sleep(0)
    assert sent.late.cancelled()
    await dispose(t.session)


@pytest.mark.asyncio
async def test_t2_says_so_when_it_couldnt_stop_it():
    t = Talk(stops=())
    t.gave("codex")
    t.session.board.start("codex", "Codex", "junto:1")
    said = []

    async def speak(text, tint="none"):
        said.append(text)
        return True
    t.session._speak_classic = speak
    await t.says("stop")
    await eventually(lambda: said)
    assert "couldn't stop Codex" in said[0]
    await dispose(t.session)


@pytest.mark.asyncio
async def test_a_waiting_job_is_cancelled_without_a_red_light():
    t = Talk()
    job = asyncio.create_task(asyncio.sleep(60))
    t.session._active_jobs["j"] = job
    t.session._asked["j"] = ("hermes", "Hermes", time.monotonic() - 50)
    await t.says("stop")
    await eventually(job.cancelled)
    assert server.how_it_ended(asyncio.CancelledError()) == "idle" and server.how_it_ended(RuntimeError()) == "failed"
    t.session._asked.clear()
    await dispose(t.session)


@pytest.mark.asyncio
@pytest.mark.parametrize("before,result,heard", [
    (True, "Timer set for 5 minutes.", False),              # it said "five minutes" already
    (False, "Timer set for 5 minutes.", True),
    (True, "NOT SET: that time has passed.", True),         # the opposite of what it said
])
async def test_one_confirmation_is_enough(before, result, heard):
    t = Talk()
    await t.says("set a timer")
    if before:
        t.provider.marks_reply_end = True
        await t.model_talks()
    count = len(t.audio)
    await t.session._confirm(t.provider, "c", "set_timer", result)
    if before:                          # the end of what it was saying is still played
        await t.model_talks()
        assert len(t.audio) > count
        count = len(t.audio)
        await t.session._handle_duplex_event(t.provider, DuplexEvent(kind="reply_end"), [False])
    await t.model_talks()
    assert (len(t.audio) > count) is heard
    count = len(t.audio)
    await t.says("what's the weather")  # the next thing is answered as usual
    await t.model_talks()
    assert len(t.audio) > count
    await dispose(t.session)
