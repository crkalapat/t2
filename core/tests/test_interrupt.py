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
from franklin.duplex.gemini_live import tool_declarations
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
    session.cfg.duplex.mic_gain_db = 18.0
    await session.handle_json({"type": "wake", "source": "button", "preroll_ms": 0})
    await eventually(lambda: session._provider is provider)
    return session


@pytest.mark.asyncio
async def test_words_said_while_the_wake_is_checked_reach_the_model_in_order():
    provider, confirmer = Provider(connect_s=0.1), SlowConfirmer()
    session = make_session(mode="duplex", wake_confirmer=confirmer, providers=[provider])
    session.cfg.duplex.mic_gain_db = 18.0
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
    text = build_system_instructions(ctx) + str(tool_declarations("Hermes", "Dot", ["fx", "Dot"], "fx", "T2"))
    text = text.replace("never 'he' or 'she'", "")
    text = text.replace("never as 'he', 'him', 'his', 'she' or 'her'", "")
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
@pytest.mark.parametrize("asked_db,open_", [(-24.0, True), (-10.0, False), (None, True)])
async def test_the_user_can_explain_for_as_long_as_they_like(monkeypatch, asked_db, open_):
    """Cut off after exactly 20 s of explaining (2026-12-24). A voice much quieter than theirs is still the TV."""
    monkeypatch.setattr(server, "FOLLOW_UP_MAX_S", 0.8)
    provider, session = await after_a_reply(monkeypatch)
    session._asked_db = asked_db
    await session._handle_duplex_event(provider, DuplexEvent(kind="user_activity", text="start"), [False])
    for _ in range(60):
        await session.handle_audio(b"\x00\x08\x00\xf8" * 256)          # -24 dBFS
        await asyncio.sleep(0.04)
    assert (session._provider is not None) == open_
    await dispose(session)


@pytest.mark.asyncio
async def test_a_missed_interruption_leaves_its_reasons_in_the_log(caplog):
    session = make_session()
    with caplog.at_level("INFO", logger="franklin.server"):
        await session.handle_json({"type": "timing", "what": "talk_over", "leak_db": -8.0, "dips": 1, "stops": 0,
                                   "ref_db": -55, "loud_ms": 640, "voice_ms": 96, "over_ms": 64, "dip_talk_ms": 32})
    assert "loud 640 ms, voice 96 ms, over the echo 64 ms, last dip heard 32 ms" in caplog.text
    await dispose(session)


class Listener:
    """Says what it was told to about each mic frame T2 sends while it talks."""

    def __init__(self, sure):
        self.sure, self.resets = sure, 0

    def reset(self):
        self.resets += 1

    def feed(self, pcm):
        return self.sure, self.sure


LOUD = b"\x00\x02\x00\xfe" * 256        # -36 dBFS, 32 ms


async def talking_t2(monkeypatch, sure):
    monkeypatch.setattr(server, "OVER_START_S", 0.0)
    monkeypatch.setattr(server, "OVER_SETTLE_S", 0.05)
    monkeypatch.setattr(server, "OVER_CHECK_S", 0.2)
    monkeypatch.setattr(server, "OVER_SILENT_S", 0.15)
    provider = Provider()
    session = await start(provider)
    session._over_listener = Listener(sure)
    session._talked_s = 60.0
    await session._handle_duplex_event(provider, DuplexEvent(kind="audio", audio_pcm16=b"\x01\x02" * 80000), [False])
    provider.audio.clear()
    return provider, session


def ducks(session):
    import json
    return [m["on"] for m in map(json.loads, (m for m in session.ws.sent if isinstance(m, str))) if m["type"] == "duck"]


async def hear(session, pcm, frames, gap=0.02):
    for _ in range(frames):
        await session.handle_audio(pcm)
        await asyncio.sleep(gap)


@pytest.mark.asyncio
async def test_core_hears_someone_t2_didnt_and_stops_it(monkeypatch):
    provider, session = await talking_t2(monkeypatch, 0.97)
    await hear(session, LOUD, 12)
    assert ducks(session) == [True]
    assert "audio_stop" in types(session) and session._play_end == 0.0
    assert any(chunk.strip(b"\x00") for chunk in provider.audio)        # and the model got their words
    await dispose(session)


@pytest.mark.asyncio
async def test_its_own_echo_only_turns_it_down_for_a_moment(monkeypatch):
    provider, session = await talking_t2(monkeypatch, 0.97)
    await hear(session, LOUD, 1)
    session._over_listener.sure = 0.1                   # gone once T2 is quieter
    await hear(session, LOUD, 14)
    assert ducks(session) == [True, False] and "audio_stop" not in types(session)
    assert not any(chunk.strip(b"\x00") for chunk in provider.audio)
    await dispose(session)


@pytest.mark.asyncio
async def test_someone_much_quieter_than_the_user_doesnt_stop_it(monkeypatch):
    provider, session = await talking_t2(monkeypatch, 0.97)
    session._user_db = -20.0
    await hear(session, LOUD, 14)
    assert ducks(session)[:2] == [True, False] and "audio_stop" not in types(session)
    await dispose(session)


@pytest.mark.asyncio
@pytest.mark.parametrize("can_duck", [True, False])
async def test_only_a_t2_that_can_turn_down_is_listened_to(can_duck):
    confirmer = ImmediateConfirmer()
    confirmer.speech_over_reply = lambda: Listener(0.0)
    session = make_session(mode="duplex", wake_confirmer=confirmer)
    session.cfg.duplex.mic_gain_db = 18.0
    session.cfg.duplex.talk_over = True
    await session.handle_json({"type": "hello", "mode": "duplex", **({"duck": True} if can_duck else {})})
    assert (session._over_listener is not None) is can_duck
    await dispose(session)


@pytest.mark.asyncio
async def test_a_reply_cut_off_while_its_being_sent_stops_there():
    session = make_session()
    send = session.ws.send

    async def send_then_cut(item):
        await send(item)
        session._cut_reply()

    session.ws.send = send_then_cut
    await session.send_audio(bytes(2048 * 5))
    assert sum(isinstance(m, bytes) for m in session.ws.sent) == 1
    await dispose(session)


@pytest.mark.asyncio
async def test_a_sound_that_fades_along_with_t2_is_its_own_echo(monkeypatch):
    """Just after a restart the echo is so loud that even turned down it sounds like someone talking."""
    provider, session = await talking_t2(monkeypatch, 0.97)
    await hear(session, LOUD, 1)
    assert ducks(session) == [True]
    await hear(session, b"\x60\x00\xa0\xff" * 256, 14)                # 14.5 dB quieter: -51 dBFS
    assert ducks(session)[:2] == [True, False] and "audio_stop" not in types(session)
    await dispose(session)


@pytest.mark.asyncio
async def test_core_leaves_loud_playback_to_t2(monkeypatch):
    provider, session = await talking_t2(monkeypatch, 0.97)
    session.volume_pct = 85
    await hear(session, LOUD, 6)
    assert ducks(session) == []
    await dispose(session)


@pytest.mark.asyncio
async def test_the_next_conversation_knows_what_the_user_said():
    provider = Provider()
    session = await start(provider)
    for role, text in (("user", "What's the tallest"), ("user", " mountain?"), ("assistant", "Everest.")):
        await session._handle_duplex_event(provider, DuplexEvent(kind="transcript", role=role, text=text), [False])
    await session._close_duplex("done", enter_standby=False)
    assert session.memory.turns == [("user", "What's the tallest mountain?"), ("assistant", "Everest.")]
    await dispose(session)


@pytest.mark.asyncio
async def test_background_talk_in_a_noisy_room_doesnt_make_it_dip(monkeypatch):
    provider, session = await talking_t2(monkeypatch, 0.97)
    await session.handle_json({"type": "timing", "what": "talk_over", "room_db": -40})      # LOUD is -36
    await hear(session, LOUD, 14)
    assert ducks(session) == []
    await dispose(session)


@pytest.mark.asyncio
async def test_after_a_false_alarm_it_waits_longer_before_the_next(monkeypatch):
    monkeypatch.setattr(server, "OVER_REST_S", 0.05)
    provider, session = await talking_t2(monkeypatch, 0.97)
    rests = []
    for _ in range(3):
        session._over_rest_until, session._over_listener.sure = 0.0, 0.97
        await hear(session, LOUD, 1)
        session._over_listener.sure = 0.1
        await hear(session, LOUD, 12)
        rests.append(session._over_rest_until - time.monotonic())
    assert ducks(session) == [True, False] * 3
    assert rests[2] > rests[1] > rests[0]
    await dispose(session)


@pytest.mark.asyncio
async def test_core_waits_for_t2_to_learn_its_echo_after_a_restart(monkeypatch):
    provider, session = await talking_t2(monkeypatch, 0.97)
    session._talked_s = session._play_end - time.monotonic()        # only this reply, just begun
    await hear(session, LOUD, 6)
    assert ducks(session) == []
    await dispose(session)


class QuietTalker:
    """A turn watcher that hears a voice in everything."""
    talking, quiet_s, score = True, 0.0, 0.0

    def hear(self, pcm16):
        return ""

    def reset(self):
        pass


@pytest.mark.asyncio
@pytest.mark.parametrize("sample,open_", [(b"\x28\x00\xd8\xff", True), (b"\x05\x00\xfb\xff", False)])
async def test_a_quiet_follow_up_isnt_hung_up_on(monkeypatch, sample, open_):
    """-58 dBFS in a -65 dBFS room (2026-12-24): too close to the room's noise to count by loudness alone."""
    provider, session = await after_a_reply(monkeypatch)
    session._mic_floor_db, session._turn = -65.0, QuietTalker()
    for _ in range(30):
        await session.handle_audio(sample * 256)
        await asyncio.sleep(0.05)
    assert (session._provider is not None) == open_
    if open_:
        session._turn.talking = False
        assert not await stays_open(session, 3.0)                      # and closes once they stop
    await dispose(session)


@pytest.mark.asyncio
async def test_a_near_miss_is_logged(caplog):
    session = make_session()
    with caplog.at_level("INFO", logger="franklin.server"):
        await session.handle_json({"type": "timing", "what": "near_miss", "how": "name", "ms": 41})
    assert "nearly heard its name (41% sure)" in caplog.text
    await dispose(session)
