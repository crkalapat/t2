"""Things found by reading Core end to end (2026-12-24): each of these did the wrong thing before."""
from __future__ import annotations

import asyncio
import datetime as dt
import time
from types import SimpleNamespace

import httpx
import pytest

from franklin import skills as skills_module
from franklin.duplex import DuplexEvent
from franklin.duplex.base import closed_because
from franklin.server import number, voice_failure
from franklin.skills import LocalSkills, day_in, place_in
from test_reading_aloud import Voice, eventually
from test_server_regressions import FakeProvider, make_session


@pytest.fixture
def friday(monkeypatch):
    monkeypatch.setattr(skills_module, "local_now", lambda: dt.datetime(2026, 12, 25, 9, 0, tzinfo=dt.timezone.utc))


def forecast(days: int, asked: list | None = None):
    def answer(request: httpx.Request) -> httpx.Response:
        if "geocoding" in request.url.host:
            name = request.url.params["name"]
            if asked is not None:
                asked.append(name)
            return httpx.Response(200, json={"results": [{"latitude": 1, "longitude": 2, "name": name}]})
        n = int(request.url.params["forecast_days"])
        assert n == days
        return httpx.Response(200, json={
            "current": {"temperature_2m": 31.2, "weather_code": 85},
            "daily": {"weather_code": [85, 66, 0][:n], "temperature_2m_max": [35, 41, 60][:n], "temperature_2m_min": [20, 30, 45][:n],
                      "precipitation_probability_max": [80, 40, 0][:n]}})
    return httpx.MockTransport(answer)


@pytest.mark.asyncio
@pytest.mark.parametrize("said, days, reply", [
    ("What's the weather?", 1, "It's 31 degrees with snow showers in Dallas, with a high of 35 and a low of 20. About an 80 percent chance of snow."),
    ("What's the weather tomorrow?", 2, "Tomorrow in Dallas: light freezing rain, with a high of 41 and a low of 30. About a 40 percent chance of rain."),
    ("Weather for Sunday?", 3, "Sunday in Dallas: clear, with a high of 60 and a low of 45."),
])
async def test_weather_is_for_the_day_asked(friday, said, days, reply):
    skills = LocalSkills(location="Dallas", http_transport=forecast(days))
    assert (await skills.try_match_text(said)).reply == reply


@pytest.mark.asyncio
async def test_a_time_of_day_is_not_a_city(friday):
    asked: list[str] = []
    skills = LocalSkills(location="Dallas", http_transport=forecast(1, asked))
    for said in ("Will it rain in the morning?", "Is it going to rain in an hour?", "How cold is it going to be tonight? Weather please"):
        assert (await skills.try_match_text(said)).handled
    assert set(asked) == {"Dallas"}
    assert place_in("will it rain in the morning in austin") == "austin"
    assert day_in("next friday") == "2027-01-01" and day_in("on friday") == "" and day_in("this weekend") == "2026-12-26"


@pytest.mark.asyncio
@pytest.mark.parametrize("said", [
    "Turn up the brightness", "Make the header text softer", "Fix the weather page", "What temperature should I cook chicken to?",
    "Email Sam the weather forecast", "Turn down the lights",
])
async def test_other_requests_are_not_taken_for_a_small_command(said):
    assert not (await LocalSkills(location="Dallas").try_match_text(said)).handled


@pytest.mark.asyncio
@pytest.mark.parametrize("said, pct", [
    ("Franklin, turn it up a bit please", 65), ("quieter", 35), ("Set the volume to 5%", 5), ("volume 5", 50), ("volume to 70", 70),
])
async def test_volume_by_voice(said, pct):
    assert (await LocalSkills().try_match_text(said, current_volume=50)).device_cmds == [{"type": "set_volume", "pct": pct}]


def test_numbers_from_the_voice_model():
    assert [number(v) for v in (300, "300", "300 seconds", 12.5, None, "a while", float("nan"))] == [300, 300, 300, 12.5, 0, 0, 0]
    assert number("70%", 50) == 70 and number(None, 50) == 50


@pytest.mark.asyncio
async def test_work_for_a_named_agent_is_never_a_small_command():
    session = make_session(mode="duplex")
    tried, asked = [], []

    class Agent:
        about_user = ""

        async def ask(self, request, **kwargs):
            asked.append(request)
            return "Done."

    async def match(text):
        tried.append(text)
        return SimpleNamespace(handled=False)

    session.agent, session._match_skill = Agent(), match
    provider = session._provider = FakeProvider()
    args = {"agent": "Hermes", "request": "set a timer in the kitchen app for ten minutes"}
    task = asyncio.create_task(session._run_delegated_job(provider, "call", "ask_agent", args, "job"))
    await eventually(lambda: asked)
    assert tried == []
    task.cancel()


@pytest.mark.asyncio
async def test_classic_ends_a_turn_that_was_over_before_it_began(monkeypatch):
    """The user said it all while the voice model failed to connect: T2 has nothing more to report."""
    session = make_session(mode="classic")
    session.cfg.classic.end_silence_s = 0.05
    ended = asyncio.Event()

    async def finish():
        ended.set()

    session._finish_classic_turn = finish
    session._wake_at = time.monotonic()
    await session.handle_json({"type": "vad", "speech": True})
    await session.handle_json({"type": "vad", "speech": False})
    await session._begin_confirmed_turn(follow_up=False, preroll=b"\x01\x00" * 1600)
    await asyncio.wait_for(ended.wait(), 1.0)


@pytest.mark.asyncio
async def test_the_user_hears_that_the_voice_service_failed():
    voice, provider = Voice(0.1), FakeProvider()
    session = make_session(mode="duplex", speech=voice, providers=[provider])
    assert await session._start_duplex(follow_up=False)
    provider._events.put_nowait(DuplexEvent(kind="closed", reason="1011 You exceeded your current quota"))
    provider._events.put_nowait(None)
    await eventually(lambda: voice.said)
    assert "out of usage" in voice.said[0] and session._provider is None


@pytest.mark.asyncio
async def test_a_conversation_that_just_ends_says_nothing():
    voice, provider = Voice(0.1), FakeProvider()
    session = make_session(mode="duplex", speech=voice, providers=[provider])
    assert await session._start_duplex(follow_up=False)
    session._model_replied = True
    provider._events.put_nowait(None)
    await eventually(lambda: session._provider is None)
    await asyncio.sleep(0.05)
    assert voice.said == []
    session._standby_task and session._standby_task.cancel()


def test_why_the_voice_service_hung_up():
    assert closed_because(SimpleNamespace(rcvd=SimpleNamespace(code=1008, reason="API key not valid."))) == "1008 API key not valid."
    assert closed_because(SimpleNamespace(rcvd=None)) == "the connection was lost"
    assert "key" in voice_failure("1008 API key not valid.") and "Ask me again" in voice_failure("the connection was lost")


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["quiet_mode", "night_mode", None])
async def test_no_chime_in_quiet_or_night_mode(mode):
    session = make_session()
    if mode:
        setattr(session, mode, True)
    await session._announce_finish("done", "codex")
    assert session.ws.json_sent("sound") == ([] if mode else [{"type": "sound", "id": "done", "unasked": True}])


def test_a_long_reminder_is_cut_between_letters():
    from franklin.schedule import MAX_LABEL, Schedule
    text = "call the dentist’s office about moving Friday’s appointment to the week after New Year’s, if they’re open"
    [cmd] = Schedule().add("reminder", text, seconds=60).device_cmds
    assert len(cmd["label"].encode()) <= MAX_LABEL
    assert cmd["label"].endswith("...") and text.startswith(cmd["label"][:-3])
    assert Schedule().add("reminder", "call mom", seconds=60).device_cmds[0]["label"] == "call mom"
    assert len(Schedule().add("reminder", "’" * 60, seconds=60).device_cmds[0]["label"].encode()) <= MAX_LABEL


@pytest.mark.asyncio
async def test_a_conversation_started_while_the_last_one_hangs_up_is_left_alone():
    """Hanging up can take two seconds. It used to end the new conversation's lights, mic and reader too."""
    class SlowToHangUp(FakeProvider):
        async def close(self, reason: str = "client_close") -> None:
            hanging_up.set()
            await let_go.wait()
            await super().close(reason)

    hanging_up, let_go = asyncio.Event(), asyncio.Event()
    old, new = SlowToHangUp(), FakeProvider()
    session = make_session(mode="duplex", providers=[old, new])
    assert await session._start_duplex(follow_up=False)
    closing = asyncio.create_task(session._close_duplex("idle_linger", enter_standby=False))
    await hanging_up.wait()
    assert await session._start_duplex(follow_up=False)
    await session.set_state("listening")
    old._events.put_nowait(DuplexEvent(kind="audio", audio_pcm16=b"\x01\x00" * 1600))    # the last of its reply
    sent = len(session.ws.sent)
    let_go.set()
    await closing
    await asyncio.sleep(0.05)
    assert session._provider is new and not session._provider_task.done() and not session._linger_task.done()
    assert session.ws.sent[sent:] == [] and session._state == "listening"
    new._events.put_nowait(DuplexEvent(kind="transcript", role="user", text="hello"))
    await eventually(lambda: session.memory.latest_user() == "hello")
    await session._close_duplex("test", enter_standby=False)


@pytest.mark.asyncio
async def test_t2_is_attached_again_right_after_the_computer_wakes(monkeypatch):
    from franklin import usb_bridge

    class Port:
        port, closed = "/dev/t2", False

        def read(self, n):
            time.sleep(0.005)
            return b""

        def write(self, data):
            return len(data)

        def close(self):
            self.closed = True

    clock = time.time()
    monkeypatch.setattr(usb_bridge.time, "time", lambda: clock)
    port = Port()
    link = usb_bridge.UsbLinkTransport(port, asyncio.get_running_loop(), heartbeat_interval_s=0.02)
    link.start()
    await asyncio.sleep(0.05)
    assert not port.closed
    clock += 600                                        # ten minutes with the lid closed
    await eventually(lambda: port.closed, timeout=0.5)
    with pytest.raises(StopAsyncIteration):
        await anext(link)


@pytest.mark.asyncio
async def test_plugging_t2_into_a_computer_ends_the_conversation_here():
    """Its mic goes to that computer's Core, so this one would talk on to nobody and then switch T2's mic off."""
    provider = FakeProvider()
    session = make_session(mode="duplex", providers=[provider])
    assert await session._start_duplex(follow_up=False)
    await session.handle_json({"type": "elsewhere"})
    assert session._provider is None and provider.close_reasons == ["elsewhere"]
    assert session.ws.json_sent("live")[-1]["active"] is False


@pytest.mark.asyncio
async def test_a_hello_from_a_t2_that_is_elsewhere_starts_nothing():
    session = make_session()
    await session.handle_json({"type": "hello", "mode": "duplex", "volume": 60, "schedule": True, "elsewhere": True})
    assert session._elsewhere and session.ws.sent == [] and session.volume_pct == 60
    await session.handle_json({"type": "hello", "mode": "duplex", "volume": 60, "schedule": True})
    assert not session._elsewhere and session.ws.json_sent("time") and session.ws.json_sent("strips")
