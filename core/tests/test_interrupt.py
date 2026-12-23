"""Nothing the user says is lost around a wake, and an interrupted reply stays interrupted."""
import asyncio
import re
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import t2_bench
from franklin import server
from franklin.duplex.base import DuplexEvent, SessionContext, build_system_instructions
from franklin.duplex.gemini_live import _tool_declarations
from test_server_regressions import FakeProvider, ImmediateConfirmer, dispose, eventually, make_session

FRAME = 1024                    # 32 ms


def frame(n: int) -> bytes:
    return bytes([n, 0]) * (FRAME // 2)


class Provider(FakeProvider):
    marks_reply_end = True

    def __init__(self, connect_s=0.0):
        super().__init__()
        self.connect_s = connect_s

    async def connect(self, ctx):
        await asyncio.sleep(self.connect_s)


class SlowConfirmer(ImmediateConfirmer):
    def __init__(self, accepted=True):
        super().__init__()
        self.accepted, self.asked = accepted, []

    def verify(self, preroll, barge_in):
        self.asked.append(len(preroll))
        time.sleep(0.1)
        return SimpleNamespace(accepted=self.accepted)


def types(session):
    import json
    return [json.loads(m)["type"] for m in session.ws.sent if isinstance(m, str)]


@pytest.fixture(autouse=True)
def _no_gain(monkeypatch):
    monkeypatch.setattr(server, "apply_gain_pcm16", lambda pcm, db: pcm)


async def start(provider, confirmer=None):
    session = make_session(mode="duplex", wake_confirmer=confirmer or ImmediateConfirmer(), providers=[provider])
    await session.handle_json({"type": "wake", "source": "button", "preroll_ms": 0})
    await eventually(lambda: session._provider is provider)
    return session


@pytest.mark.asyncio
async def test_words_said_while_the_wake_is_checked_reach_the_model_in_order():
    provider, confirmer = Provider(connect_s=0.1), SlowConfirmer()
    session = make_session(mode="duplex", wake_confirmer=confirmer, providers=[provider])
    await session.handle_json({"type": "wake", "source": "voice", "preroll_ms": 320})
    sent = [frame(n) for n in range(1, 31)]
    for pcm in sent[:10]:
        await session.handle_audio(pcm)                 # the preroll arrives at once
    for pcm in sent[10:]:
        await session.handle_audio(pcm)
        await asyncio.sleep(0.015)
    await eventually(lambda: not session._opening)
    assert b"".join(provider.audio) == b"".join(sent)
    assert confirmer.asked == [10 * FRAME]              # Stage-2 still hears only the preroll
    await dispose(session)


@pytest.mark.asyncio
async def test_a_false_wake_mid_conversation_loses_nothing():
    provider = Provider()
    session = await start(provider, SlowConfirmer(accepted=False))
    await session.handle_json({"type": "wake", "source": "voice", "preroll_ms": 320})
    await session.handle_audio(frame(1) * 10)           # heard already, before the false wake
    for n in (2, 3):
        await session.handle_audio(frame(n))
    async with asyncio.timeout(1):
        while "wake_reject" not in types(session):
            await asyncio.sleep(0.01)
    await session.handle_audio(frame(4))
    assert b"".join(provider.audio) == frame(2) + frame(3) + frame(4)
    await dispose(session)


@pytest.mark.asyncio
async def test_talking_over_a_reply_stops_all_of_it_and_the_words_count():
    provider = Provider()
    session = await start(provider)
    say = DuplexEvent(kind="audio", audio_pcm16=b"\x01\x02" * 16000)
    await session._handle_duplex_event(provider, say, [False])
    await session.handle_audio(frame(5))
    assert provider.audio == [bytes(FRAME)]             # while T2 talks the model hears silence
    await session.handle_json({"type": "barge_in", "source": "voice"})
    assert types(session)[-1] == "audio_stop" and provider.audio[-1] == frame(5)
    played = len(session.ws.sent)
    await session._handle_duplex_event(provider, say, [False])          # the rest of the same reply
    assert len(session.ws.sent) == played
    await session.handle_audio(frame(6))
    assert provider.audio[-1] == frame(6)               # and the mic is live again
    await session._handle_duplex_event(provider, DuplexEvent(kind="reply_end"), [False])
    await session._handle_duplex_event(provider, say, [False])          # the next one plays
    assert len(session.ws.sent) > played
    await dispose(session)


@pytest.mark.asyncio
async def test_a_reply_already_sent_in_full_doesnt_silence_the_next(monkeypatch):
    provider = Provider()
    session = await start(provider)
    say = DuplexEvent(kind="audio", audio_pcm16=b"\x01\x02" * 16000)
    await session._handle_duplex_event(provider, say, [False])
    await session._handle_duplex_event(provider, DuplexEvent(kind="reply_end"), [False])
    await session.handle_json({"type": "barge_in", "source": "voice"})
    played = len(session.ws.sent)
    await session._handle_duplex_event(provider, say, [False])
    assert len(session.ws.sent) > played
    await dispose(session)


@pytest.mark.asyncio
@pytest.mark.parametrize("heard", [
    [DuplexEvent(kind="user_activity", text="start"), DuplexEvent(kind="user_activity", text="end")],
    [DuplexEvent(kind="transcript", role="user", text="Wait, what?")],
    [DuplexEvent(kind="interrupted")],
])
async def test_a_quick_answer_to_an_interruption_is_played(heard):
    """Gemini often doesn't say it was interrupted; its answer was taken for the old reply and dropped."""
    provider = Provider()
    session = await start(provider)
    say = DuplexEvent(kind="audio", audio_pcm16=b"\x01\x02" * 1600)
    await session._handle_duplex_event(provider, say, [False])
    await session.handle_json({"type": "barge_in", "source": "voice"})
    await session._handle_duplex_event(provider, say, [False])          # still the old one
    for ev in heard:
        await session._handle_duplex_event(provider, ev, [False])
    played = len(session.ws.sent)
    await session._handle_duplex_event(provider, say, [False])
    assert sum(len(m) for m in session.ws.sent[played:] if isinstance(m, bytes)) == 3200
    await dispose(session)


@pytest.mark.asyncio
@pytest.mark.parametrize("finished", [False, True])
async def test_a_reply_goes_on_when_the_model_heard_nobody(monkeypatch, finished):
    monkeypatch.setattr(server, "CUT_UNHEARD_S", 0.0 if not finished else 60.0)
    provider = Provider()
    session = await start(provider)
    say = DuplexEvent(kind="audio", audio_pcm16=b"\x01\x02" * 1600)
    await session._handle_duplex_event(provider, say, [False])
    await session.handle_json({"type": "barge_in", "source": "voice"})
    played = len(session.ws.sent)
    await session._handle_duplex_event(provider, say, [False])
    if finished:
        assert len(session.ws.sent) == played           # might yet hear them
        await session._handle_duplex_event(provider, DuplexEvent(kind="reply_end"), [False])
    assert sum(len(m) for m in session.ws.sent[played:] if isinstance(m, bytes)) == 3200
    await dispose(session)


@pytest.mark.asyncio
async def test_after_an_interruption_it_waits_like_after_the_name():
    provider = Provider()
    session = await start(provider)
    session._model_replied = True                       # which closes the session after linger_s
    session._last_activity = 0.0
    await session.handle_json({"type": "barge_in", "source": "voice"})
    assert not session._model_replied and session._last_activity > 0.0
    await dispose(session)


@pytest.mark.asyncio
async def test_a_rejected_name_lets_the_reply_go_on():
    provider = Provider()
    session = await start(provider, SlowConfirmer(accepted=False))
    say = DuplexEvent(kind="audio", audio_pcm16=b"\x01\x02" * 16000)
    await session._handle_duplex_event(provider, say, [False])
    ends = session._play_end
    await session.handle_json({"type": "wake", "source": "voice", "barge_in": True, "preroll_ms": 320})
    await session.handle_audio(frame(1) * 10)
    async with asyncio.timeout(1):
        while "wake_reject" not in types(session):
            await asyncio.sleep(0.01)
    assert session._play_end == ends and not session._cut_at    # its echo still stays out of the model
    await dispose(session)


def test_franklin_is_one_assistant():
    text = build_system_instructions(SessionContext(assistant_name="Franklin", agent_name="Hermes", now_str="today"))
    assert "route straight to Hermes" not in text
    assert "Never mention Hermes" in text and "Never say you can't do something" in text
    assert "someone else, believe them" in text


def test_no_agent_is_given_a_gender():
    """Outside the rule itself, nothing T2's models are told may call an agent he or she."""
    ctx = SessionContext(assistant_name="Franklin", agent_name="Hermes", now_str="today", junto_agent="Dot",
                         other_agents=["fx", "Dot"], team_room="T2")
    text = build_system_instructions(ctx) + str(_tool_declarations("Hermes", "Dot", ["fx", "Dot"], "fx", "T2"))
    text = text.replace("never 'he' or 'she'", "")
    assert not re.search(r"\b(he|him|his|she|her|hers)\b", text, re.IGNORECASE)


@pytest.mark.parametrize("error,says", [
    ("Hermes HTTP 429: b'usage limit reached'", "out of usage"),
    ("Hermes HTTP 401: b'no'", "key"),
    ("All connection attempts failed", "Check that it's running"),
    ("something odd", "Try again"),
])
def test_failures_say_what_would_fix_them(error, says):
    said = server.plain_failure(RuntimeError(error))
    assert says in said and "Hermes" not in said and "HTTP" not in said


def test_timings_are_summarized():
    table = t2_bench.timings([
        "x INFO franklin.server: TIMING wake_to_ready=300 ms",
        "x INFO franklin.server: TIMING wake_to_ready=500 ms",
        "x INFO franklin.server: TIMING interrupt_to_silence=420 ms (talking, volume 60%)",
        "x INFO franklin.server: something else",
    ])
    assert "wake_to_ready" in table and "400 ms" in table
    assert "interrupt_to_silence (talking, 60%)" in table
    assert "No TIMING" in t2_bench.timings([])


async def after_a_reply(monkeypatch):
    """A conversation where Franklin has answered once and finished talking, on a fast clock."""
    monkeypatch.setattr(server, "FIRST_ASK_S", 0.0)
    monkeypatch.setattr(server, "FOLLOW_UP_PAUSE_S", 1.2)
    monkeypatch.setattr(server, "ECHO_TAIL_S", 0.0)
    provider = Provider()
    session = await start(provider)
    session.cfg.duplex.linger_s = 0.4
    await session._handle_duplex_event(provider, DuplexEvent(kind="audio", audio_pcm16=b"\x01\x02" * 160), [False])
    await asyncio.sleep(0.05)
    return provider, session


async def stays_open(session, seconds):
    end = time.monotonic() + seconds
    while time.monotonic() < end and session._provider is not None:
        await asyncio.sleep(0.05)
    return session._provider is not None


@pytest.mark.asyncio
async def test_a_long_follow_up_isnt_cut_off(monkeypatch):
    """The model sends no words until the user stops, so its "someone is talking" has to be enough."""
    provider, session = await after_a_reply(monkeypatch)
    await session._handle_duplex_event(provider, DuplexEvent(kind="user_activity", text="start"), [False])
    await session.handle_json({"type": "vad", "speech": True})
    await session.handle_json({"type": "vad", "speech": False})         # "the story of the, uh..."
    assert await stays_open(session, 2.0)
    await dispose(session)


@pytest.mark.asyncio
async def test_a_loud_voice_the_model_hasnt_noticed_keeps_it_open(monkeypatch):
    provider, session = await after_a_reply(monkeypatch)
    await session.handle_json({"type": "vad", "speech": True})
    for _ in range(30):
        await session.handle_audio(b"\x00\x08\x00\xf8" * 256)
        await asyncio.sleep(0.05)
    assert session._provider is not None
    assert not await stays_open(session, 3.0)                           # and closes once they stop
    await dispose(session)


@pytest.mark.asyncio
async def test_room_noise_doesnt_keep_it_open(monkeypatch):
    provider, session = await after_a_reply(monkeypatch)
    await session.handle_json({"type": "vad", "speech": True})          # stuck on, but the mic is quiet
    assert not await stays_open(session, 2.0)
    await dispose(session)


@pytest.mark.asyncio
async def test_a_tv_doesnt_keep_it_open_for_minutes(monkeypatch):
    monkeypatch.setattr(server, "FOLLOW_UP_MAX_S", 0.8)
    provider, session = await after_a_reply(monkeypatch)
    await session._handle_duplex_event(provider, DuplexEvent(kind="user_activity", text="start"), [False])
    assert not await stays_open(session, 3.0)
    await dispose(session)


@pytest.mark.asyncio
async def test_a_missed_interruption_leaves_its_reasons_in_the_log(caplog):
    session = make_session()
    with caplog.at_level("INFO", logger="franklin.server"):
        await session.handle_json({"type": "timing", "what": "talk_over", "leak_db": -8.0, "dips": 1, "stops": 0,
                                   "ref_db": -55, "loud_ms": 640, "voice_ms": 96, "over_ms": 64, "dip_talk_ms": 32})
    assert "loud 640 ms, voice 96 ms, over the echo 64 ms, last dip heard 32 ms" in caplog.text
    await dispose(session)
