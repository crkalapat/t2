import asyncio
import base64
import math
import struct

import httpx
import pytest

from franklin.audio_util import StreamingPCM16Resampler
from franklin.classic import ClassicSpeech
from franklin.config import (
    ClassicCfg,
    CoreConfig,
    GeminiLiveCfg,
    OpenAILiveCfg,
)
from franklin.duplex import GeminiLiveProvider, OpenAILiveProvider, SessionContext
from franklin.server import T2DeviceSession
from franklin.skills import LocalSkills
from franklin.usb_bridge import UsbAutoConnector


@pytest.mark.asyncio
async def test_classic_tts_matches_one_continuous_resampler(monkeypatch):
    monkeypatch.setenv("TEST_TTS_KEY", "key")
    samples = [round(10_000 * math.sin(2 * math.pi * 1000 * i / 24_000)) for i in range(7200)]
    pcm24 = struct.pack(f"<{len(samples)}h", *samples)
    transport = httpx.MockTransport(lambda request: httpx.Response(200, content=pcm24))
    speech = ClassicSpeech(ClassicCfg(api_key_env="TEST_TTS_KEY"), transport=transport)

    streamed = b"".join([chunk async for chunk in speech.synthesize_stream("hello")])
    expected = StreamingPCM16Resampler(24_000, 16_000).process(pcm24)
    assert streamed == expected


class _FailingSpeech:
    async def synthesize_stream(self, text):
        raise RuntimeError("TTS unavailable")
        yield b""


class _SendingWS:
    def __init__(self):
        self.sent = []

    async def send(self, item):
        self.sent.append(item)


@pytest.mark.asyncio
async def test_real_tts_failure_keeps_reminder_queued():
    session = T2DeviceSession(_SendingWS(), CoreConfig(), speech=_FailingSpeech())
    skills = LocalSkills(on_reminder=session._on_reminder)
    skills.set_reminder("check the oven", 0.001)
    skills.start()
    try:
        await asyncio.sleep(1.1)
        assert len(skills.reminders) == 1
        assert not skills.reminders[0].fired
    finally:
        task = skills._reminder_task
        skills.stop()
        if task:
            await asyncio.gather(task, return_exceptions=True)


@pytest.mark.asyncio
async def test_usb_owner_cancellation_stops_shared_reminder_scheduler():
    connector = UsbAutoConnector(CoreConfig())
    connector.skills.start()
    task = connector.skills._reminder_task

    async def discover_and_stop():
        connector._stop.set()
        return []

    connector.refresh_agents = discover_and_stop
    await connector.run()
    assert connector.skills._reminder_task is None
    assert task is not None and task.done()


class _BlockingAudioWS:
    def __init__(self, incoming, extract_audio):
        self.incoming = incoming
        self.extract_audio = extract_audio
        self.sent = []
        self.audio = []
        self.blocked = asyncio.Event()
        self.release = asyncio.Event()

    async def send(self, item):
        self.sent.append(item)
        audio = self.extract_audio(item)
        if audio is not None:
            self.audio.append(audio)
            if audio == b"old1":
                self.blocked.set()
                await self.release.wait()

    def __aiter__(self):
        return self

    async def __anext__(self):
        if self.incoming:
            return self.incoming.pop(0)
        raise StopAsyncIteration

    async def close(self):
        return


def _openai_audio(item):
    import json
    event = json.loads(item)
    return base64.b64decode(event["audio"]) if event.get("type") == "session.input_audio.append" else None


def _gemini_audio(item):
    import json
    event = json.loads(item)
    audio = event.get("realtimeInput", {}).get("audio")
    return base64.b64decode(audio["data"]) if audio else None


@pytest.mark.asyncio
async def test_openai_audio_arriving_during_pending_flush_stays_ordered(monkeypatch):
    monkeypatch.setenv("TEST_OPENAI_KEY", "key")
    ws = _BlockingAudioWS(['{"type":"session.started"}'], _openai_audio)

    async def connect(*args, **kwargs):
        return ws

    provider = OpenAILiveProvider(OpenAILiveCfg(api_key_env="TEST_OPENAI_KEY"), ws_connect=connect)
    await provider.connect(SessionContext(assistant_name="Franklin", agent_name="Hermes", now_str="now"))
    await provider.send_audio(b"old1")
    await provider.send_audio(b"old2")
    events = provider.events()
    ready = asyncio.create_task(anext(events))
    await ws.blocked.wait()
    await provider.send_audio(b"new")
    ws.release.set()
    assert (await ready).kind == "ready"
    assert ws.audio == [b"old1", b"old2", b"new"]
    await provider.close()


@pytest.mark.asyncio
async def test_gemini_audio_arriving_during_pending_flush_stays_ordered(monkeypatch):
    monkeypatch.setenv("TEST_GEMINI_KEY", "key")
    ws = _BlockingAudioWS(['{"setupComplete":{}}'], _gemini_audio)

    async def connect(*args, **kwargs):
        return ws

    provider = GeminiLiveProvider(GeminiLiveCfg(api_key_env="TEST_GEMINI_KEY"), ws_connect=connect)
    await provider.connect(SessionContext(assistant_name="Franklin", agent_name="Hermes", now_str="now"))
    await provider.send_audio(b"old1")
    await provider.send_audio(b"old2")
    events = provider.events()
    ready = asyncio.create_task(anext(events))
    await ws.blocked.wait()
    await provider.send_audio(b"new")
    ws.release.set()
    assert (await ready).kind == "ready"
    assert ws.audio == [b"old1", b"old2", b"new"]
    await provider.close()
