"""Regressions for duplex provider lifecycle, audio ordering, and PCM streaming."""

from __future__ import annotations

import asyncio
import base64
import json
import math
import struct

import pytest

from franklin.agent import VOICE_AGENT_SYSTEM
from franklin.audio_util import StreamingPCM16Resampler, resample_pcm16
from franklin.config import GeminiLiveCfg, OpenAILiveCfg
from franklin.duplex import GeminiLiveProvider, OpenAILiveProvider, SessionContext
from franklin.duplex.base import build_system_instructions


class FakeWS:
    def __init__(self, incoming: list[str] | None = None, fail_send: bool = False):
        self.sent: list[str] = []
        self.close_calls = 0
        self.fail_send = fail_send
        self._q: asyncio.Queue[str | None] = asyncio.Queue()
        for item in incoming or []:
            self._q.put_nowait(item)
        self._q.put_nowait(None)

    async def send(self, item: str) -> None:
        self.sent.append(item)
        if self.fail_send:
            raise RuntimeError("setup send failed")

    async def close(self) -> None:
        self.close_calls += 1
        self._q.put_nowait(None)

    def __aiter__(self):
        return self

    async def __anext__(self):
        item = await self._q.get()
        if item is None:
            raise StopAsyncIteration
        return item


def _context() -> SessionContext:
    return SessionContext(assistant_name="Franklin", agent_name="Hermes", now_str="Monday 3 PM")


def test_franklin_prompts_give_agents_no_gender():
    ctx = SessionContext(
        assistant_name="Franklin", agent_name="Hermes", now_str="Monday 3 PM", junto_agent="Dot",
    )
    instructions = build_system_instructions(ctx)
    assert "it knows their ChatGPT" in instructions
    assert "its answer back" in instructions
    assert "by name or as 'it', never as 'he'" in instructions
    assert "call them by name or 'it', never 'he' or 'she'" in VOICE_AGENT_SYSTEM


def test_franklin_prompt_answers_time_from_the_clock_line():
    instructions = build_system_instructions(_context())

    assert "It is Monday 3 PM." in instructions
    assert "For a current time or date question, answer right away" in instructions
    assert "never call ask_agent or another tool for it" in instructions


def _provider(kind: str, ws: FakeWS, monkeypatch: pytest.MonkeyPatch):
    async def mock_connect(*args, **kwargs):
        return ws

    if kind == "openai":
        monkeypatch.setenv("OPENAI_API_KEY", "test-key")
        return OpenAILiveProvider(OpenAILiveCfg(), ws_connect=mock_connect)
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    return GeminiLiveProvider(GeminiLiveCfg(), ws_connect=mock_connect)


def _ready_message(kind: str) -> str:
    return json.dumps({"type": "session.started"} if kind == "openai" else {"setupComplete": {}})


def _sent_audio(kind: str, sent: list[str]) -> list[bytes]:
    chunks = []
    for raw in sent:
        message = json.loads(raw)
        if kind == "openai" and message["type"] == "session.input_audio.append":
            chunks.append(base64.b64decode(message["audio"]))
        elif kind == "gemini" and "realtimeInput" in message:
            chunks.append(base64.b64decode(message["realtimeInput"]["audio"]["data"]))
    return chunks


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", ["openai", "gemini"])
async def test_buffered_audio_precedes_new_audio_on_ready(kind, monkeypatch):
    ws = FakeWS([_ready_message(kind)])
    provider = _provider(kind, ws, monkeypatch)
    await provider.connect(_context())
    ws.sent.clear()

    old_chunks = [b"\x01\x00", b"\x02\x00"]
    for chunk in old_chunks:
        await provider.send_audio(chunk)

    event_iterator = provider.events()
    assert (await anext(event_iterator)).kind == "ready"
    assert _sent_audio(kind, ws.sent) == old_chunks

    new_chunk = b"\x03\x00"
    await provider.send_audio(new_chunk)
    assert _sent_audio(kind, ws.sent) == old_chunks + [new_chunk]

    await event_iterator.aclose()
    await provider.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", ["openai", "gemini"])
async def test_provider_close_closes_socket_after_events_exit(kind, monkeypatch):
    incoming = [_ready_message(kind)]
    if kind == "openai":
        incoming.append(json.dumps({"type": "session.closed", "reason": "done"}))
    ws = FakeWS(incoming)
    provider = _provider(kind, ws, monkeypatch)
    await provider.connect(_context())

    _ = [event async for event in provider.events()]
    await provider.close()

    assert ws.close_calls == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", ["openai", "gemini"])
async def test_setup_failure_closes_already_open_socket(kind, monkeypatch):
    ws = FakeWS(fail_send=True)
    provider = _provider(kind, ws, monkeypatch)

    with pytest.raises(RuntimeError, match="setup send failed"):
        await provider.connect(_context())

    assert ws.close_calls == 1


def _pcm16(samples: list[int]) -> bytes:
    return struct.pack(f"<{len(samples)}h", *samples)


def _samples(pcm: bytes) -> tuple[int, ...]:
    return struct.unpack(f"<{len(pcm) // 2}h", pcm)


def test_streaming_resampler_identical_across_byte_splits():
    pcm = _pcm16([
        round(
            7000 * math.sin(2 * math.pi * 700 * i / 24000)
            + 3000 * math.sin(2 * math.pi * 3500 * i / 24000)
        )
        for i in range(301)
    ])
    expected = resample_pcm16(pcm, 24000, 16000)

    for split_size in (1, 2, 3, 5, 7, 31, len(pcm) - 1, len(pcm)):
        resampler = StreamingPCM16Resampler()
        actual = b"".join(
            resampler.process(pcm[start:start + split_size])
            for start in range(0, len(pcm), split_size)
        ) + resampler.flush()
        assert actual == expected, f"split size {split_size}"


def test_resampling_lengths_and_odd_bytes():
    for input_samples in range(16):
        pcm = _pcm16([1000] * input_samples)
        expected_samples = max(1, input_samples * 2 // 3) if input_samples else 0
        assert len(resample_pcm16(pcm, 24000, 16000)) == expected_samples * 2
        assert resample_pcm16(pcm + b"\xff", 24000, 16000) == resample_pcm16(pcm, 24000, 16000)

    # Classic passes complete groups of three input samples; each stateless call
    # must therefore retain its exact two-sample output boundary.
    pcm = _pcm16(list(range(300)))
    classic_chunks = [resample_pcm16(pcm[start:start + 6], 24000, 16000)
                      for start in range(0, len(pcm), 6)]
    assert all(len(chunk) == 4 for chunk in classic_chunks)
    assert sum(map(len, classic_chunks)) == 400


def test_polyphase_resampling_suppresses_aliases_and_preserves_dc():
    alias_input = [round(12000 * math.sin(2 * math.pi * 11000 * i / 24000)) for i in range(2400)]
    alias_output = _samples(resample_pcm16(_pcm16(alias_input), 24000, 16000))
    input_rms = math.sqrt(math.fsum(s * s for s in alias_input[96:]) / len(alias_input[96:]))
    stable_output = alias_output[64:]
    output_rms = math.sqrt(math.fsum(s * s for s in stable_output) / len(stable_output))
    assert output_rms / input_rms < 0.01

    constant_output = _samples(resample_pcm16(_pcm16([1000] * 300), 24000, 16000))
    assert len(constant_output) == 200
    assert set(constant_output) == {1000}


@pytest.mark.asyncio
async def test_gemini_events_share_resampler_state_across_audio_parts(monkeypatch):
    pcm = _pcm16([round(10000 * math.sin(2 * math.pi * 900 * i / 24000)) for i in range(127)])
    byte_chunks = [pcm[:1], pcm[1:5], pcm[5:6], pcm[6:29], pcm[29:]]
    incoming = [_ready_message("gemini")]
    incoming.extend(json.dumps({
        "serverContent": {
            "modelTurn": {
                "parts": [{"inlineData": {
                    "mimeType": "audio/pcm;rate=24000",
                    "data": base64.b64encode(chunk).decode("ascii"),
                }}]
            }
        }
    }) for chunk in byte_chunks)
    ws = FakeWS(incoming)
    provider = _provider("gemini", ws, monkeypatch)
    await provider.connect(_context())

    emitted = [event async for event in provider.events()]
    actual = b"".join(event.audio_pcm16 for event in emitted if event.kind == "audio")

    assert actual == resample_pcm16(pcm, 24000, 16000)
    await provider.close()
