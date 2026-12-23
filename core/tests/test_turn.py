"""Knowing when the user is done talking (franklin/turn.py)."""
import asyncio
from types import SimpleNamespace

import pytest

from franklin.duplex.base import DuplexEvent
from franklin.duplex.gemini_live import PATIENT_MS, GeminiLiveProvider
from franklin.config import GeminiLiveCfg
from franklin.turn import TurnEnd, TurnWatcher
from test_server_regressions import FakeProvider, ImmediateConfirmer, dispose, make_session

TALK, QUIET = b"\x01" * 1024, bytes(1024)       # 32 ms each


def watcher(*scores, pause_s=1.5):
    left = list(scores)
    end = SimpleNamespace(finished=lambda said: left.pop(0))
    return TurnWatcher(lambda chunk, state: (1.0 if chunk == TALK else 0.0, state), end, pause_s)


def quiet_until_over(turn, limit_s=4.0):
    """Seconds of quiet until the turn is over."""
    for n in range(1, int(limit_s / 0.032)):
        what = turn.hear(QUIET)
        if what == "over" or what == "look" and turn.look():
            return n * 0.032
    return None


def say(turn, seconds=1.0):
    for _ in range(int(seconds / 0.032)):
        assert turn.hear(TALK) == ""


@pytest.mark.parametrize("scores,after", [
    ((0.97, 0.98), 0.6),        # sounds finished, twice
    ((0.97, 0.60), 1.5),        # not so sure: wait as long as before
    ((0.50, 0.98), 1.5),
    ((0.02, 0.01), 2.5),        # "the story of the, uh..."
])
def test_how_long_it_waits_depends_on_how_it_sounded(scores, after):
    turn = watcher(*scores)
    say(turn)
    assert quiet_until_over(turn) == pytest.approx(after, abs=0.04)


def test_talking_again_starts_the_wait_over():
    turn = watcher(0.01, 0.99, 0.99)
    say(turn)
    for _ in range(int(0.5 / 0.032)):
        if turn.hear(QUIET) == "look":
            assert not turn.look()
    say(turn, 0.5)
    assert quiet_until_over(turn) == pytest.approx(0.6, abs=0.04)


def test_the_name_alone_is_not_a_turn():
    turn = watcher(0.99, 0.99)
    turn.before(TALK * 20)
    assert quiet_until_over(turn) is None


class Provider(FakeProvider):
    can_end_turn = True

    def __init__(self):
        super().__init__()
        self.ended = 0

    async def end_turn(self):
        self.ended += 1


@pytest.mark.asyncio
@pytest.mark.parametrize("has_model", [True, False])
async def test_core_tells_the_model_when_the_user_is_done(has_model):
    provider, confirmer = Provider(), ImmediateConfirmer()
    turn = watcher(0.99, 0.99)
    confirmer.turn_watcher = lambda pause_s: turn if has_model else None
    session = make_session(mode="duplex", wake_confirmer=confirmer, providers=[provider])
    session.cfg.duplex.mic_gain_db = 0.0
    await session.handle_json({"type": "wake", "source": "button", "preroll_ms": 0})
    async with asyncio.timeout(1):
        while session._provider is not provider or session._opening:
            await asyncio.sleep(0.01)
    assert provider.patient is has_model        # without it the model keeps its own, shorter pause
    for chunk in [TALK] * 20 + [QUIET] * 40:
        await session.handle_audio(chunk)
    assert provider.ended == (1 if has_model else 0)
    await dispose(session)


@pytest.mark.asyncio
@pytest.mark.parametrize("patient,wait", [(True, PATIENT_MS), (False, 1500)])
async def test_gemini_waits_for_core(monkeypatch, patient, wait):
    sent = []
    provider = GeminiLiveProvider(GeminiLiveCfg())

    async def send(message):
        sent.append(message)
        raise RuntimeError("enough")

    async def ws(*args, **kwargs):
        async def close(*a, **k): ...
        return SimpleNamespace(close=close)

    monkeypatch.setenv("GEMINI_API_KEY", "x")
    provider._ws_connect, provider._send, provider.patient = ws, send, patient
    from test_duplex_regressions import _context
    with pytest.raises(RuntimeError):
        await provider.connect(_context())
    detection = sent[0]["setup"]["realtimeInputConfig"]["automaticActivityDetection"]
    assert detection["silenceDurationMs"] == wait


def test_the_real_model_loads_and_judges():
    end = TurnEnd("models")
    if not end.ready:
        pytest.skip("needs the Smart Turn model")
    assert 0.0 <= end.finished(bytes(32000)) <= 1.0
