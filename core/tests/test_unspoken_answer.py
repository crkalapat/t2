"""An agent's answer must be heard even when the voice model drops the request that asked for it."""
import asyncio
import json
import types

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
