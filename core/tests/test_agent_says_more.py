"""An agent says "checking the chapters", then its answer, then one more thing. The user should hear all of it, and hear
something right after asking. (2026-12-28: 28 seconds of nothing, then only Dot's first line and a green light.)"""
import asyncio
import json
import time

import httpx
import pytest

from franklin import junto, server
from franklin.config import CoreConfig, JuntoCfg
from franklin.duplex.base import DuplexEvent
from franklin.junto import Hears, JuntoClient, Told
from test_junto import DOT, ROOM, _late_answers  # noqa: F401
from test_unspoken_answer import FakeProvider, FakeWs

LINE = "Checking the chapter list for the parts that directly apply to T2."
ANSWER = "I'd start with chapter three for your build plan. " * 5
SOUND = DuplexEvent(kind="audio", audio_pcm16=b"\x01\x02" * 160)


@pytest.fixture(autouse=True)
def fresh():
    def clear():
        JuntoClient._waiting_in, JuntoClient._heard, JuntoClient._late, JuntoClient.sent = {}, {}, set(), []
        JuntoClient.on_late_answer = JuntoClient.on_answer_later = None
    clear()
    yield
    clear()


class Hub:
    """Junto with one chat. `script`: at each look for messages, what's new and whether Dot is still busy."""

    def __init__(self, monkeypatch, *script, runs=True):
        monkeypatch.setenv("JUNTO_TOKEN", "tok")
        self.script, self.messages, self.busy, self.looks, self.runs = script, [], True, 0, runs
        self.client = JuntoClient(JuntoCfg(), transport=httpx.MockTransport(self.handle), poll_s=0.01, settle_s=0.03)

    def handle(self, request):
        path = request.url.path
        if path == "/api/v1/rooms":
            return httpx.Response(200, json=[ROOM])
        if path == "/api/v1/agents/a-dot" and self.runs:
            return httpx.Response(200, json={"recent_runs": [{"room_id": ROOM["id"], "ended_at": None if self.busy else 1}]})
        if request.method == "POST":
            return httpx.Response(201, json={"seq": 10, "id": "m-10"})
        if not path.endswith("/messages"):
            return httpx.Response(404, json={})
        self.looks += 1
        for look, text, busy in self.script:
            if look == self.looks:
                self.busy = busy
                if text:
                    ack = text.startswith("ack:")
                    self.messages.append({"seq": 11 + len(self.messages), "sender_type": "agent", "sender_agent_id": "a-dot",
                                          "body": text.removeprefix("ack:"), "streaming": False, "meta": {"ack": True} if ack else {}})
        return httpx.Response(200, json=self.messages)


def listener(heard=True):
    said = []

    async def note(text, only_on_it):
        said.append(("ack" if only_on_it else "note", text))
        return heard

    async def more(text):
        said.append(("more", text))
    return Hears(note, more), said


@pytest.mark.asyncio
@pytest.mark.parametrize("first, kind", [(LINE, "note"), (f"ack:{LINE}", "ack")])
async def test_the_first_line_is_passed_on_and_the_answer_waited_for(monkeypatch, first, kind):
    hub = Hub(monkeypatch, (2, first, True), (12, ANSWER, False))
    hears, said = listener()
    assert await hub.client.ask_agent_dm(DOT, "What should I read?", hears=hears) == ANSWER.strip()
    assert said == [(kind, LINE)] and not hears.more_coming


@pytest.mark.asyncio
async def test_a_first_line_nobody_heard_comes_with_the_answer(monkeypatch):
    hub = Hub(monkeypatch, (2, LINE, True), (12, ANSWER, False))
    assert await hub.client.ask_agent_dm(DOT, "What should I read?") == f"{LINE}\n\n{ANSWER.strip()}"
    hub = Hub(monkeypatch, (2, LINE, True), (12, ANSWER, False))
    assert (await hub.client.ask_agent_dm(DOT, "And?", hears=listener(False)[0])).endswith(ANSWER.strip())


@pytest.mark.asyncio
async def test_a_short_answer_isnt_said_twice(monkeypatch):
    hub = Hub(monkeypatch, (2, "Friday at 8.", True), (12, "", False))
    hears, said = listener()
    answer = await hub.client.ask_agent_dm(DOT, "When?", hears=hears)
    assert answer == "Friday at 8." and isinstance(answer, Told) and said == [("note", "Friday at 8.")]


@pytest.mark.asyncio
async def test_an_agent_that_never_says_its_done_is_not_waited_for_forever(monkeypatch):
    monkeypatch.setattr(junto, "NOTE_WAIT_S", 0.15)
    hub = Hub(monkeypatch, (2, "Friday at 8.", True))
    assert isinstance(await hub.client.ask_agent_dm(DOT, "When?", hears=listener()[0]), Told)


@pytest.mark.asyncio
async def test_a_finished_agent_is_read_out_without_waiting(monkeypatch):
    hub = Hub(monkeypatch, (2, "Friday at 8.", False))
    hub.client._settle_s = 5.0
    began = time.monotonic()
    answer = await hub.client.ask_agent_dm(DOT, "When?", hears=listener()[0])
    assert answer == "Friday at 8." and not isinstance(answer, Told) and time.monotonic() - began < 1


@pytest.mark.asyncio
async def test_what_comes_after_the_answer_is_passed_on(monkeypatch):
    hub = Hub(monkeypatch, (2, ANSWER, True), (15, "It's on your reading list too.", True), (18, "ack:Hm", True), (22, "Done.", False))
    hears, said = listener()
    assert await hub.client.ask_agent_dm(DOT, "What should I read?", hears=hears) == ANSWER.strip()
    assert hears.more_coming
    for _ in range(100):
        await asyncio.sleep(0.01)
        if not JuntoClient._late:
            break
    assert said == [("more", "It's on your reading list too."), ("more", "Done.")] and not JuntoClient._late


@pytest.mark.asyncio
async def test_a_junto_that_cant_say_who_is_busy_still_works(monkeypatch):
    hub = Hub(monkeypatch, (2, LINE, True), runs=False)
    hears, said = listener()
    assert await hub.client.ask_agent_dm(DOT, "When?", hears=hears) == LINE and not said


class Voice(FakeProvider):
    """A voice model that can be told things about a running request, and says them."""
    speaks = True

    def __init__(self):
        super().__init__()
        self.updates, self.ended = [], 0

    async def _say(self):
        if self.speaks:
            await self.session._handle_duplex_event(self, SOUND, [False])

    async def send_tool_update(self, call_id, name, text):
        self.updates.append(text)
        await self._say()
        return True

    async def send_tool_result(self, call_id, name, text):
        self.results.append(text)
        await self._say()

    async def end_tool(self, *a):
        self.ended += 1


@pytest.fixture
def talk(monkeypatch):
    for name, value in {"ON_IT_AFTER_S": 0.05, "ON_IT_START_S": 0.1, "ANSWER_START_S": 0.2, "ANSWER_GAP_S": 0.01}.items():
        monkeypatch.setattr(server, name, value)
    monkeypatch.setattr(JuntoClient, "enabled", property(lambda self: True))
    monkeypatch.setattr(JuntoClient, "_t2", {})

    def make(ask):
        s = server.T2DeviceSession(FakeWs(), CoreConfig())
        s.read, s.later = [], []

        async def classic(text, tint="none"):
            s.read.append(text)
            return True
        s._speak_classic, s._answer_afterwards = classic, lambda text, **kw: s.later.append(text)
        s.junto.default_agent, s.junto.ask_agent_dm = lambda: DOT, ask
        s._provider = p = Voice()
        p.session = s

        async def go():
            await s._handle_duplex_event(p, DuplexEvent(kind="tool_call", call_id="c1", tool_name="ask_agent",
                                                        tool_args={"request": "What should I read?"}), [False])
            await s._active_jobs["c1"]
        return s, p, go
    return make


@pytest.mark.asyncio
@pytest.mark.parametrize("speaks", [True, False])
async def test_t2_says_something_right_after_asking(talk, speaks):
    async def ask(agent, request, on_progress=None, hears=None):
        await asyncio.sleep(0.3)
        return "Friday at 8."
    s, p, go = talk(ask)
    p.speaks = speaks
    await go()
    assert len(p.updates) == 1 and "On it." in p.updates[0]
    assert s.read == ([] if speaks else ["On it.", "Friday at 8."])


@pytest.mark.asyncio
@pytest.mark.parametrize("how", ["said it already", "quick answer"])
async def test_t2_says_on_it_only_once(talk, how):
    async def ask(agent, request, on_progress=None, hears=None):
        await asyncio.sleep(0.2 if how == "said it already" else 0)
        return "Friday at 8."
    s, p, go = talk(ask)
    if how == "said it already":
        s._voice_at = time.monotonic()
        await s._handle_duplex_event(p, SOUND, [False])
    await go()
    await asyncio.sleep(0.1)
    assert not p.updates and p.results == ["Friday at 8."] and not s.read


@pytest.mark.asyncio
@pytest.mark.parametrize("still_talking", [True, False])
async def test_everything_dot_says_is_heard_in_order(talk, still_talking):
    after = asyncio.Event()

    async def ask(agent, request, on_progress=None, hears=None):
        assert await hears.note(LINE, True)
        hears.more_coming = True

        async def later():
            await hears.more("It's on your reading list.")
            after.set()
        s._run_light_task(later())
        await asyncio.sleep(0)
        return ANSWER
    s, p, go = talk(ask)
    if not still_talking:
        spoken = s._deliver_answer

        async def then_hang_up(*a, **k):
            heard = await spoken(*a, **k)
            await s._close_duplex("idle_linger", enter_standby=False)
            return heard
        s._deliver_answer = then_hang_up
    await go()
    await asyncio.wait_for(after.wait(), 2)
    assert LINE in p.updates[0] and p.updates[1] == ANSWER and not p.results and not s.read
    assert (len(p.updates), s.later) == ((3, []) if still_talking else (2, ["Dot adds: It's on your reading list."]))


@pytest.mark.asyncio
async def test_an_answer_heard_as_it_came_is_not_read_again(talk):
    async def ask(agent, request, on_progress=None, hears=None):
        await hears.note("Friday at 8.", False)
        return Told("Friday at 8.")
    s, p, go = talk(ask)
    await go()
    assert len(p.updates) == 1 and p.ended == 1 and not (p.results or s.read or s.later)


@pytest.mark.asyncio
async def test_gemini_can_be_told_more_than_once_about_one_request():
    from franklin.config import DuplexCfg
    from franklin.duplex.gemini_live import GeminiLiveProvider
    sent = []

    class Ws:
        async def send(self, raw):
            sent.append(json.loads(raw)["toolResponse"]["functionResponses"][0])
    p = GeminiLiveProvider(DuplexCfg().gemini_live)
    assert not await p.send_tool_update("c1", "ask_agent", "early")
    p._ws, p._ready = Ws(), True
    assert await p.send_tool_update("c1", "ask_agent", "checking")
    await p.end_tool("c1", "ask_agent")
    assert [(r["id"], r["scheduling"], r.get("willContinue")) for r in sent] == [("c1", "WHEN_IDLE", True), ("c1", "SILENT", None)]


@pytest.mark.asyncio
@pytest.mark.parametrize("minutes", [2, 20])
async def test_a_late_answer_is_read_out_if_the_question_was_recent(monkeypatch, minutes):
    late = _late_answers(monkeypatch)
    monkeypatch.setattr(junto, "CHAT_PATIENCE_S", 0.05)
    hub = Hub(monkeypatch, (20, "Six o'clock.", False))
    assert "still working" in await hub.client.ask_agent_dm(DOT, "Check the seats")
    JuntoClient.sent[-1].at -= minutes * 60
    for _ in range(200):
        await asyncio.sleep(0.01)
        if late:
            break
    assert late == [("Dot", "Six o'clock.")] and isinstance(late[0][1], junto.Awaited) is (minutes == 2)
