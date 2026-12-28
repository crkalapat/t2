"""What the user says must reach the voice model loud enough, and as English. 2026-12-28: "what time is it?" from across the
room arrived at -39 dBFS and became "¿cuántos años tienes?"."""
import json
import math
import random
import struct

import pytest

from franklin.audio_util import VoiceLevel, pcm16_dbfs
from franklin.config import CoreConfig, GeminiLiveCfg
from franklin.duplex.base import SessionContext
from franklin.duplex.gemini_live import GeminiLiveProvider

from test_server_regressions import FakeProvider, dispose, make_session


def sound(db, seconds, seed=1):
    r = random.Random(seed)
    return struct.pack(f"<{int(seconds * 16000)}h", *(
        max(-32768, min(32767, round(r.gauss(0, 32768 * 10 ** (db / 20))))) for _ in range(int(seconds * 16000))))


def fed(level, pcm):
    return b"".join(level.feed(pcm[i:i + 640]) for i in range(0, len(pcm), 640))


@pytest.mark.parametrize("loud", [-57, -50, -42, -30])
def test_near_and_far_reach_the_model_equally_loud(loud):
    level = VoiceLevel()
    first = level.start(sound(-75, 0.8) + sound(loud, 0.6))             # "Franklin"
    assert pcm16_dbfs(first[-12800:]) == pytest.approx(-21, abs=2.5)
    assert pcm16_dbfs(fed(level, sound(loud, 1, 2))) == pytest.approx(-21, abs=2.5)


def test_a_silence_doesnt_bring_up_the_room():
    level = VoiceLevel()
    level.start(sound(-75, 0.8) + sound(-50, 0.6))
    gain = level.gain_db
    fed(level, sound(-75, 10))
    assert level.gain_db == gain
    fed(level, bytes(32000))
    assert level.gain_db == gain


def test_a_noisy_room_isnt_brought_up_to_a_voice():
    level = VoiceLevel()
    level.start(sound(-60, 0.8) + sound(-50, 0.6))
    assert pcm16_dbfs(fed(level, sound(-60, 1))) < -34


def test_it_follows_whoever_talks_now():
    level = VoiceLevel()
    level.start(sound(-75, 0.8) + sound(-55, 0.6))
    fed(level, sound(-35, 0.5))
    assert level.gain_db < 17                   # someone close: quickly down, so it isn't distorted
    fed(level, sound(-75, 1) + sound(-50, 6))
    assert level.gain_db > 26                   # and back up while the quieter one talks


def test_a_button_press_starts_without_a_name():
    level = VoiceLevel()
    assert math.isclose(level.gain_db, 30.0) and level.start(b"") == b""


@pytest.mark.asyncio
async def test_a_conversation_levels_the_voice_unless_a_gain_is_set():
    for fixed in (None, 0.0):
        session = make_session(mode="duplex")
        session.cfg.duplex.mic_gain_db = fixed
        session._provider = provider = FakeProvider()
        said = sound(-50, 1)
        await session.handle_audio(said)
        assert provider.audio and (provider.audio[-1] == said) is (fixed == 0.0)
        await dispose(session)


@pytest.mark.asyncio
@pytest.mark.parametrize("language", ["en-US", ""])
async def test_gemini_is_told_the_language_and_the_names(language):
    sent = []

    class Ws:
        async def send(self, raw):
            sent.append(json.loads(raw))

    async def connect(*a, **k):
        return Ws()
    cfg = GeminiLiveCfg(language=language)
    type(cfg).api_key = property(lambda self: "k")
    p = GeminiLiveProvider(cfg, ws_connect=connect)
    await p.connect(SessionContext(assistant_name="Franklin", agent_name="Hermes", now_str="now", junto_agent="Dot",
                                   other_agents=["Dot", "Codex"], team_room="The Arena"))
    setup = sent[0]["setup"]
    hear, told = setup["inputAudioTranscription"], setup["systemInstruction"]["parts"][0]["text"]
    assert hear.get("languageCodes") == ([language] if language else None)
    assert hear["customVocabulary"] == ["Franklin", "Junto", "T2", "Dot", "fx", "Hermes", "Codex", "The Arena"]
    assert ("talks to you in English" in told) is bool(language)


@pytest.mark.asyncio
async def test_t2_doesnt_turn_down_for_noises_unless_asked_to():
    from types import SimpleNamespace
    assert CoreConfig().duplex.talk_over is False
    for on in (False, True):
        session = make_session(mode="duplex")
        session.wake_confirmer = SimpleNamespace(ready=True, speech_over_reply=object)
        session.cfg.duplex.talk_over = on
        await session.handle_json({"type": "hello", "mode": "duplex", "duck": True})
        assert (session._over_listener is not None) is on
        await dispose(session)
