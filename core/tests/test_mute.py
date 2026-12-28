"""Muting T2 turns its microphone off and nothing else (2026-12-26: it used to end the conversation, mid-sentence)."""
import asyncio
import time

import httpx
import pytest

from franklin import server
from franklin.duplex.base import DuplexEvent
from franklin.junto import JuntoClient, Kept
from test_server_regressions import FakeWS, ImmediateConfirmer, dispose, make_session
from test_turn import QUIET, TALK, Provider, watcher

MUTE, UNMUTE = {"type": "mute", "muted": True}, {"type": "mute", "muted": False}
SPEECH = b"\x01\x02" * 1600           # 0.1 s


async def _talking(monkeypatch):
    monkeypatch.setattr(server, "COMMAND_LINGER_S", 0.1)
    monkeypatch.setattr(server, "MUTED_WAIT_S", 1.0)
    provider, confirmer, ws = Provider(), ImmediateConfirmer(), FakeWS()
    confirmer.turn_watcher = lambda pause_s: watcher(0.99, 0.99)
    session = make_session(ws, mode="duplex", wake_confirmer=confirmer, providers=[provider])
    session.cfg.duplex.mic_gain_db = 0.0
    await session.handle_json({"type": "wake", "source": "button", "preroll_ms": 0})
    async with asyncio.timeout(1):
        while session._provider is not provider or session._opening:
            await asyncio.sleep(0.01)
    return session, provider


async def _closes(provider, within: float) -> str:
    async with asyncio.timeout(within):
        await provider.closed.wait()
    return provider.close_reasons[0]


@pytest.mark.asyncio
async def test_a_reply_carries_on_after_muting(monkeypatch):
    session, provider = await _talking(monkeypatch)
    cut = []
    monkeypatch.setattr(session, "_cut_reply", lambda: cut.append(True))
    await session._handle_duplex_event(provider, DuplexEvent(kind="audio", audio_pcm16=SPEECH * 8), [False])
    ends = session._play_end
    await session.handle_json(MUTE)
    await session._handle_duplex_event(provider, DuplexEvent(kind="audio", audio_pcm16=SPEECH * 8), [False])
    assert session._play_end > ends + 0.7       # what comes after muting is played too
    assert not cut and not provider.closed.is_set() and provider.ended == 0
    assert await _closes(provider, 4) == "muted"
    assert time.monotonic() >= session._play_end
    await dispose(session)


@pytest.mark.asyncio
async def test_what_was_said_before_muting_gets_an_answer(monkeypatch):
    session, provider = await _talking(monkeypatch)
    for chunk in [TALK] * 20:
        await session.handle_audio(chunk)
    await session.handle_json(MUTE)
    assert provider.ended == 1 and not provider.closed.is_set()
    assert session._state != "listening"
    await session._handle_duplex_event(provider, DuplexEvent(kind="audio", audio_pcm16=SPEECH), [False])
    assert await _closes(provider, 3) == "muted"
    await dispose(session)


@pytest.mark.asyncio
async def test_muting_without_having_said_anything_just_ends(monkeypatch):
    session, provider = await _talking(monkeypatch)
    await session.handle_audio(QUIET)
    await session.handle_json(MUTE)
    assert provider.ended == 0
    assert await _closes(provider, 3) == "muted"
    await dispose(session)


@pytest.mark.asyncio
async def test_muted_t2_still_waits_for_the_agent(monkeypatch):
    session, provider = await _talking(monkeypatch)
    release = asyncio.Event()
    job = asyncio.create_task(release.wait())
    session._active_jobs["j"], session._job_session["j"] = job, provider
    await session.handle_json(MUTE)
    await asyncio.sleep(1.8)
    assert not provider.closed.is_set()
    release.set()
    session._active_jobs.clear()
    assert await _closes(provider, 3) == "muted"
    await dispose(session)


@pytest.mark.asyncio
async def test_unmuting_goes_back_to_listening(monkeypatch):
    session, provider = await _talking(monkeypatch)
    await session.handle_json(MUTE)
    await session.handle_json(UNMUTE)
    await asyncio.sleep(1.6)
    assert not provider.closed.is_set() and session._state == "listening"
    await dispose(session)


# ── An agent that can't be reached ───────────────────────────────────────────

async def _ask_dot(monkeypatch, outcome):
    session, provider = await _talking(monkeypatch)
    monkeypatch.setattr(server, "ANSWER_START_S", 1.0)
    monkeypatch.setattr(server, "TASK_FAILED_PULSE_S", 0.01)
    monkeypatch.setattr(server, "FIRST_ASK_S", 0.0)     # the conversation is older than that
    monkeypatch.setattr(JuntoClient, "enabled", True)
    session.voice_log.leave_out = lambda: None

    async def ask(request, on_progress=None, hears=None):
        session._last_activity = session._heard_words_at = time.monotonic() - 60     # a long wait
        session._play_end = time.monotonic() - 60
        session._model_replied = True
        if isinstance(outcome, Exception):
            raise outcome
        return outcome

    monkeypatch.setattr(session.junto, "ask", ask)
    session._job_session["c1"] = provider
    session._active_jobs["c1"] = asyncio.create_task(
        session._run_delegated_job(provider, "c1", "ask_dot", {"request": "Ask Dot when the show is"}, "c1"))
    async with asyncio.timeout(3):
        while not provider.tool_results:
            await asyncio.sleep(0.01)
    return session, provider


@pytest.mark.asyncio
@pytest.mark.parametrize("outcome", [httpx.ConnectError("no"), Kept("Dot can't be reached yet.")])
async def test_the_bad_news_is_said_before_hanging_up(monkeypatch, outcome):
    """After a 32 s wait the conversation counted as over, and closed 0.06 s after the model got the bad news."""
    session, provider = await _ask_dot(monkeypatch, outcome)
    await asyncio.sleep(0.7)                    # the model takes a moment to start
    assert not provider.closed.is_set()
    await session._handle_duplex_event(provider, DuplexEvent(kind="audio", audio_pcm16=SPEECH), [False])
    await asyncio.wait_for(asyncio.gather(*session._active_jobs.values()), 3)
    assert not provider.closed.is_set()
    await dispose(session)
