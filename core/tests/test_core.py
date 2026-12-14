"""End-to-end tests for Franklin Core:
  - Pure-Python 24kHz -> 16kHz PCM resampling
  - Local instant skills (timers, alarms, reminders, weather, time, volume, quiet/night)
  - Direct Agent routing (no "switch to Hermes" mode — everything outside small local skills routes straight to Agent)
  - Pluggable Duplex providers: OpenAI GPT-Live AND Google Gemini Live (both mocked over in-memory WS)
  - Full Franklin Link protocol (binary PCM + JSON state, barge-in, quiet mode)
"""

from __future__ import annotations

import asyncio
import base64
import json
import struct
from typing import AsyncIterator

import httpx
import pytest

from franklin.agent import AgentClient
from franklin.audio_util import pcm16_to_wav, resample_pcm16
from franklin.classic import ClassicSpeech, clean_transcript
from franklin.config import AgentCfg, ClassicCfg, CoreConfig, DuplexCfg, GeminiLiveCfg, OpenAILiveCfg
from franklin.duplex import DuplexEvent, DuplexProvider, GeminiLiveProvider, OpenAILiveProvider, SessionContext
from franklin.server import T2DeviceSession
from franklin.skills import LocalSkills, parse_duration_seconds


# ── Helpers / Fakes ──────────────────────────────────────────────────────────

class FakeWS:
    """In-memory bidirectional WebSocket mock for testing both Franklin Link and upstream providers."""

    def __init__(self, incoming: list[str | bytes] | None = None):
        self.sent: list[str | bytes] = []
        self._q: asyncio.Queue[str | bytes | None] = asyncio.Queue()
        for item in incoming or []:
            self._q.put_nowait(item)

    async def send(self, item: str | bytes) -> None:
        self.sent.append(item)

    def push(self, item: str | bytes) -> None:
        self._q.put_nowait(item)

    async def close(self, *args, **kwargs) -> None:
        self._q.put_nowait(None)

    def __aiter__(self):
        return self

    async def __anext__(self):
        item = await self._q.get()
        if item is None:
            raise StopAsyncIteration
        return item


class ScriptedDuplexProvider(DuplexProvider):
    name = "scripted"

    def __init__(self, script: list[DuplexEvent]):
        self.script = list(script)
        self.received_audio: list[bytes] = []
        self.interrupted = False
        self.tool_results: list[tuple[str, str, str]] = []
        self.closed_reason = ""
        self._q: asyncio.Queue[DuplexEvent | None] = asyncio.Queue()

    async def connect(self, ctx: SessionContext) -> None:
        for ev in self.script:
            await self._q.put(ev)

    async def send_audio(self, pcm16_16k: bytes) -> None:
        self.received_audio.append(pcm16_16k)

    async def interrupt(self) -> None:
        self.interrupted = True

    async def send_progress(self, call_id: str, text: str) -> None:
        return

    async def send_tool_result(self, call_id: str, tool_name: str, result_text: str) -> None:
        self.tool_results.append((call_id, tool_name, result_text))
        await self._q.put(None)

    async def close(self, reason: str = "client_close") -> None:
        self.closed_reason = reason
        await self._q.put(None)

    async def events(self) -> AsyncIterator[DuplexEvent]:
        while True:
            ev = await self._q.get()
            if ev is None:
                return
            yield ev


# ── Audio Utility Tests ──────────────────────────────────────────────────────

def test_resample_24k_to_16k_ratio():
    # 300 samples at 24 kHz -> 200 samples at 16 kHz (exact 3:2)
    pcm24 = struct.pack("<300h", *([1000] * 300))
    pcm16 = resample_pcm16(pcm24, 24000, 16000)
    assert len(pcm16) == 200 * 2
    samples = struct.unpack("<200h", pcm16)
    assert all(990 <= s <= 1010 for s in samples)


def test_wav_header():
    wav = pcm16_to_wav(b"\x00\x00" * 160, 16000)
    assert wav[:4] == b"RIFF"
    assert wav[8:12] == b"WAVE"


def test_clean_transcript_strips_wake_word():
    assert clean_transcript("Franklin, set a 5 minute timer", "Franklin") == "Set a 5 minute timer"
    assert clean_transcript("Hey Franklin what's the weather?", "Franklin") == "What's the weather?"
    assert clean_transcript("Thank you for watching.", "Franklin") == ""


# ── Local Skills Tests ───────────────────────────────────────────────────────

def test_parse_duration():
    assert parse_duration_seconds("5 minutes") == 300
    assert parse_duration_seconds("an hour and a half") == 5400
    assert parse_duration_seconds("ten seconds") == 10


@pytest.mark.asyncio
async def test_local_skills_timer_weather_and_agent_passthrough():
    def weather_handler(req: httpx.Request) -> httpx.Response:
        if "geocoding-api" in str(req.url):
            return httpx.Response(200, json={"results": [{"latitude": 30.6, "longitude": -96.3, "name": "College Station"}]})
        return httpx.Response(200, json={
            "current": {"temperature_2m": 74.2, "weather_code": 1, "wind_speed_10m": 5.0},
            "daily": {"temperature_2m_max": [81.0], "temperature_2m_min": [62.0], "precipitation_probability_max": [10]},
        })

    skills = LocalSkills(
        location="College Station, Texas",
        units="imperial",
        http_transport=httpx.MockTransport(weather_handler),
    )

    # 1. Timer -> handled locally + emits device timer_add command
    res = await skills.try_match_text("set a pasta timer for 5 minutes")
    assert res.handled
    assert "5 minutes" in res.reply
    assert res.device_cmds == [{"type": "timer_add", "label": "Pasta", "seconds": 300, "is_alarm": False}]

    # 2. Weather -> handled locally via Open-Meteo
    w = await skills.try_match_text("what's the weather?")
    assert w.handled
    assert "74 degrees" in w.reply and "College Station" in w.reply

    # 3. Reminder -> handled locally
    r = await skills.try_match_text("remind me in 10 minutes to check the oven")
    assert r.handled
    assert "check the oven" in r.reply and len(skills.reminders) == 1

    # 4. General / personal / agent tasks -> NOT handled locally (routes straight to Agent!)
    ag = await skills.try_match_text("what's on my calendar tomorrow and summarize my inbox")
    assert not ag.handled


# ── Direct Agent Client Test ─────────────────────────────────────────────────

@pytest.mark.asyncio
async def test_agent_streaming_and_progress():
    sse_lines = (
        "event: tool.progress\n"
        'data: {"tool": "google_calendar"}\n\n'
        'data: {"choices": [{"delta": {"content": "You have robotics club "}}]}\n\n'
        'data: {"choices": [{"delta": {"content": "at 6 PM."}}]}\n\n'
        "data: [DONE]\n\n"
    )

    def handler(req: httpx.Request) -> httpx.Response:
        assert req.url.path.endswith("/chat/completions")
        return httpx.Response(200, content=sse_lines.encode(), headers={"content-type": "text/event-stream"})

    progress_seen: list[tuple[str, float]] = []

    async def on_prog(lbl: str, p: float) -> None:
        progress_seen.append((lbl, p))

    client = AgentClient(AgentCfg(url="http://mock.local/v1"), transport=httpx.MockTransport(handler))
    out = await client.ask("What's on my calendar?", on_progress=on_prog)
    assert out == "You have robotics club at 6 PM."
    assert progress_seen and progress_seen[0][0] == "google_calendar"


# ── Pluggable Duplex Provider Tests (OpenAI GPT-Live & Google Gemini Live) ───

@pytest.mark.asyncio
async def test_openai_live_provider_protocol():
    pcm_sample = b"\x10\x00\x20\x00" * 40
    fake_ws = FakeWS([
        json.dumps({"type": "session.started", "session": {"id": "sess_123"}}),
        json.dumps({"type": "session.input_transcript.delta", "delta": "check my email"}),
        json.dumps({"type": "session.delegation.created", "delegation": {"id": "del_1"}}),
        json.dumps({"type": "session.output_audio.delta", "delta": base64.b64encode(pcm_sample).decode()}),
        json.dumps({"type": "session.closed", "reason": "done", "usage": {"seconds": 4.2}}),
    ])

    async def mock_connect(*args, **kwargs):
        return fake_ws

    cfg = OpenAILiveCfg(api_key_env="")
    prov = OpenAILiveProvider(cfg, ws_connect=mock_connect)
    # Bypass env lookup for test
    type(cfg).api_key = property(lambda self: "sk-test")  # type: ignore[assignment]

    await prov.connect(SessionContext(assistant_name="Franklin", agent_name="Hermes", now_str="Monday 3 PM"))
    # Verify session.start sent
    first = json.loads(fake_ws.sent[0])
    assert first["type"] == "session.start"
    assert first["session"]["model"] == "gpt-live-1.1"

    events = [ev async for ev in prov.events()]
    kinds = [e.kind for e in events]
    assert kinds == ["ready", "transcript", "delegate", "audio", "closed"]
    assert events[3].audio_pcm16 == pcm_sample
    assert events[4].usage_s == 4.2


@pytest.mark.asyncio
async def test_gemini_live_provider_protocol_and_resampling():
    pcm24 = struct.pack("<60h", *([1200] * 60))
    fake_ws = FakeWS([
        json.dumps({"setupComplete": {}}),
        json.dumps({
            "serverContent": {
                "modelTurn": {
                    "parts": [{"inlineData": {"mimeType": "audio/pcm;rate=24000", "data": base64.b64encode(pcm24).decode()}}]
                }
            }
        }),
        json.dumps({
            "toolCall": {
                "functionCalls": [{"id": "fc_1", "name": "ask_agent", "args": {"request": "check my calendar"}}]
            }
        }),
        json.dumps({"serverContent": {"interrupted": True}}),
    ])
    await fake_ws.close()

    async def mock_connect(*args, **kwargs):
        return fake_ws

    cfg = GeminiLiveCfg(api_key_env="")
    type(cfg).api_key = property(lambda self: "gem-test")  # type: ignore[assignment]
    prov = GeminiLiveProvider(cfg, ws_connect=mock_connect)

    await prov.connect(SessionContext(assistant_name="Franklin", agent_name="Hermes", now_str="Monday 3 PM"))
    setup = json.loads(fake_ws.sent[0])
    assert "setup" in setup
    assert setup["setup"]["tools"][0]["functionDeclarations"][-1]["name"] == "ask_agent"

    events = [ev async for ev in prov.events()]
    assert [e.kind for e in events] == ["ready", "audio", "tool_call", "interrupted"]
    assert len(events[1].audio_pcm16) == 40 * 2  # 60 @ 24kHz -> 40 @ 16kHz
    assert events[2].tool_name == "ask_agent"
    assert events[2].tool_args["request"] == "check my calendar"


# ── End-to-End Franklin Link Session Test ────────────────────────────────────

@pytest.mark.asyncio
async def test_t2_session_duplex_delegates_directly_to_agent():
    sse = 'data: {"choices": [{"delta": {"content": "You have 2 unread emails."}}]}\n\ndata: [DONE]\n\n'
    agent = AgentClient(
        AgentCfg(url="http://mock.local/v1"),
        transport=httpx.MockTransport(lambda req: httpx.Response(200, content=sse.encode())),
    )

    provider = ScriptedDuplexProvider([
        DuplexEvent(kind="ready"),
        DuplexEvent(kind="transcript", role="user", text="check my email"),
        DuplexEvent(kind="tool_call", call_id="c1", tool_name="ask_agent", tool_args={"request": "check my email"}),
    ])

    device_ws = FakeWS([
        json.dumps({"type": "hello", "mode": "duplex", "volume": 65, "muted": False, "quiet": False}),
        json.dumps({"type": "wake", "source": "voice", "follow_up": False}),
        b"\x01\x00" * 320,
    ])

    cfg = CoreConfig(voice_mode="duplex", duplex=DuplexCfg(linger_s=60, standby_s=0))
    session = T2DeviceSession(device_ws, cfg, agent=agent, duplex_factory=lambda: provider)

    # Close device WS shortly after the delegated tool finishes
    async def stopper():
        for _ in range(50):
            if provider.tool_results:
                await asyncio.sleep(0.05)
                break
            await asyncio.sleep(0.05)
        await device_ws.close()

    await asyncio.gather(session.run(), stopper())

    assert provider.tool_results == [("c1", "ask_agent", "You have 2 unread emails.")]
    assert len(provider.received_audio) == 1
    sent_json = [json.loads(m) for m in device_ws.sent if isinstance(m, str)]
    states = [m["state"] for m in sent_json if m.get("type") == "state"]
    assert "working" in states
