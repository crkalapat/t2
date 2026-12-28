"""An agent's answer must be heard even when the voice model drops the request that asked for it."""
import asyncio
import json
import time
import types

import pytest

from franklin import server
from franklin.config import CoreConfig
from franklin.duplex.base import DuplexEvent


class FakeWs:
    remote_address = ("127.0.0.1", 1)

    def __init__(self):
        self.sent = []

    async def send(self, m):
        self.sent.append(m if isinstance(m, bytes) else json.loads(m))


class FakeProvider:
    name = "fake"

    def __init__(self, on_result=None):
        self.results, self.closed, self.on_result = [], "", on_result

    async def send_tool_result(self, call_id, name, text):
        self.results.append(text)
        if self.on_result:
            await self.on_result()

    async def send_progress(self, *a):
        pass

    async def send_tool_update(self, *a):
        return False

    async def close(self, reason=""):
        self.closed = reason


def _run(monkeypatch, cancelled=False, speaks=False, stops=False):
    monkeypatch.setattr(server, "ANSWER_START_S", 0.4)

    async def go():
        cfg = CoreConfig()
        cfg.junto.enabled = False
        s = server.T2DeviceSession(FakeWs(), cfg)
        spoken = []

        async def ask(*a, **k):
            return "Your morning is free."

        async def classic(text, tint="none"):
            spoken.append(text)

        async def no_skill(*a, **k):
            return types.SimpleNamespace(handled=False)

        s.agent.ask, s._speak_classic, s.skills.try_match_text = ask, classic, no_skill

        async def on_result():
            if speaks:
                await s._handle_duplex_event(p, DuplexEvent(kind="audio", audio_pcm16=b"\x01\x02" * 160), [False])
            if stops:
                await s._close_duplex("user_stop", enter_standby=False)

        p = FakeProvider(on_result)
        s._provider = p
        if cancelled:
            await s._handle_duplex_event(p, DuplexEvent(kind="tool_cancelled", call_id="c1"), [False])
        await s._run_delegated_job(p, "c1", "ask_agent", {"request": "is my morning free"}, "c1")
        return spoken, p.closed

    return asyncio.run(asyncio.wait_for(go(), 10))


def test_dropped_request_is_spoken_by_core(monkeypatch):
    assert _run(monkeypatch, cancelled=True) == (["Your morning is free."], "answer_unspoken")


def test_silent_model_is_spoken_by_core(monkeypatch):
    assert _run(monkeypatch) == (["Your morning is free."], "answer_unspoken")


def test_answer_is_not_said_twice(monkeypatch):
    assert _run(monkeypatch, speaks=True) == ([], "")


def test_stop_button_keeps_it_quiet(monkeypatch):
    assert _run(monkeypatch, stops=True) == ([], "user_stop")


def test_gemini_reports_a_dropped_request():
    from franklin.config import DuplexCfg
    from franklin.duplex.gemini_live import GeminiLiveProvider

    class Upstream:
        async def __aiter__(self):
            yield json.dumps({"toolCallCancellation": {"ids": ["c1", "c2"]}})

    async def go():
        provider = GeminiLiveProvider(DuplexCfg())
        provider._ws = Upstream()
        return [(ev.kind, ev.call_id) async for ev in provider.events()]

    assert asyncio.run(go()) == [("tool_cancelled", "c1"), ("tool_cancelled", "c2")]


def test_lights_follow_a_name_said_while_an_agent_works():
    """T2 turns blue by itself when it hears its name. Core didn't know, and it stayed blue until Dot had answered."""
    async def go():
        from test_mute import _talking
        from test_server_regressions import dispose
        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(server, "CALLED_S", 0.2, raising=False)
            s, _ = await _talking(patch)
            s._strip_jobs["c1"] = "dot"
            await s._sync_live_state(time.monotonic())
            assert s._state == "idle"
            sent = len(s.ws.sent)
            await s._begin_confirmed_turn(follow_up=False)
            await s._sync_live_state(time.monotonic())
            assert s._state == "listening"
            await asyncio.sleep(0.25)
            await s._sync_live_state(time.monotonic())
            states = [m for m in map(str, s.ws.sent[sent:]) if '"state": "idle"' in m or "'state': 'idle'" in m]
            await dispose(s)
            return states

    assert asyncio.run(go())


def test_the_voice_model_is_told_every_agent_is_an_it_and_not_to_ask_again():
    """2026-12-27: "Since you mentioned Dot, I'll grab her attention. What would you like me to ask her?", with Dot at work."""
    from franklin.duplex.base import SessionContext, build_system_instructions
    ctx = SessionContext(assistant_name="Franklin", agent_name="Hermes", now_str="now", junto_agent="Dot",
                         other_agents=["Claude Code", "Duet"])
    told = build_system_instructions(ctx)
    assert "every AI agent (Dot, Hermes, fx, Claude Code, Duet, and any other) by name or as 'it'" in told
    assert "never as 'he', 'him', 'his', 'she' or 'her'" in told
    assert "never ask what to ask that agent" in told
    ctx.talks_while_working = False         # it can't hear anything while a tool runs
    assert "never ask what to ask that agent" not in build_system_instructions(ctx)


@pytest.mark.parametrize("cancelled", [True, False])
def test_an_answer_waits_until_t2_has_finished_talking(cancelled):
    """The user asked for a status report while Dot worked. Dot's answer hung up on it halfway (2026-12-27)."""
    async def go():
        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(server, "ANSWER_START_S", 0.3)
            patch.setattr(server, "ANSWER_GAP_S", 0.1, raising=False)
            cfg = CoreConfig()
            cfg.junto.enabled = False
            s = server.T2DeviceSession(FakeWs(), cfg)
            read = []

            async def classic(text, tint="none"):
                read.append((text, time.monotonic()))
            s._speak_classic = classic
            p = FakeProvider()
            p.marks_reply_end = True
            s._provider = p
            if cancelled:
                await s._handle_duplex_event(p, DuplexEvent(kind="tool_cancelled", call_id="c1"), [False])
            second = DuplexEvent(kind="audio", audio_pcm16=b"\x01\x02" * 16000)
            await s._handle_duplex_event(p, second, [False])            # the report: 1 s now, 1 s that's still to come
            job = asyncio.create_task(s._deliver_answer(p, "c1", "ask_dot", "January 21."))
            await asyncio.sleep(0.3)
            assert not p.results and not p.closed and not read
            await s._handle_duplex_event(p, second, [False])
            await s._handle_duplex_event(p, DuplexEvent(kind="reply_end"), [False])
            ends = s._play_end
            await job
            assert [text for text, _ in read] == ["January 21."] and read[0][1] > ends

    asyncio.run(asyncio.wait_for(go(), 10))


def test_an_answer_isnt_lost_when_the_conversation_ends_while_it_waits():
    async def go():
        cfg = CoreConfig()
        cfg.junto.enabled = False
        s = server.T2DeviceSession(FakeWs(), cfg)
        later, p = [], FakeProvider()
        s._answer_afterwards = lambda text, **kw: later.append(text)
        s._provider = p
        s._play_end = time.monotonic() + 5
        job = asyncio.create_task(s._deliver_answer(p, "c1", "ask_dot", "January 21."))
        await asyncio.sleep(0.1)
        await s._close_duplex("user_stop", enter_standby=False)
        await job
        assert later == ["January 21."] and not p.results

    asyncio.run(asyncio.wait_for(go(), 10))
