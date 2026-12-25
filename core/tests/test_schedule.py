"""Timers, alarms and reminders that T2 keeps itself (franklin/schedule.py, firmware/main/t2_timers.c)."""

import asyncio
import datetime as dt
import json
from zoneinfo import ZoneInfo

import httpx
import pytest

from franklin import clock, schedule
from franklin.schedule import Schedule, day_mask, next_time, say_due
from franklin.skills import LocalSkills
from test_server_regressions import FakeWS, dispose, make_session

CHICAGO = ZoneInfo("America/Chicago")


@pytest.fixture
def at(monkeypatch):
    """Pretend it's this local time in Chicago"""
    monkeypatch.setattr(clock, "_tz", CHICAGO)

    def freeze(*when) -> dt.datetime:
        now = dt.datetime(*when, tzinfo=CHICAGO)
        monkeypatch.setattr("franklin.schedule.local_now", lambda: now)
        monkeypatch.setattr("franklin.skills.local_now", lambda: now)
        monkeypatch.setattr(schedule.time, "time", now.timestamp)
        return now
    freeze(2026, 12, 24, 8, 0)
    return freeze


def local(ts: float) -> str:
    return dt.datetime.fromtimestamp(ts, CHICAGO).strftime("%a %Y-%m-%d %H:%M")


@pytest.mark.parametrize("clock_time,date,days,want", [
    ("09:30", "", 0, "Thu 2026-12-24 09:30"),
    ("07:00", "", 0, "Fri 2026-12-25 07:00"),               # passed already: tomorrow
    ("07:00", "2027-01-02", 0, "Sat 2027-01-02 07:00"),
    ("07:00", "", day_mask("weekdays"), "Fri 2026-12-25 07:00"),
    ("07:00", "", day_mask(["monday", "wednesday"]), "Mon 2026-12-28 07:00"),
])
def test_next_time(at, clock_time, date, days, want):
    assert local(next_time(clock_time, date, days)) == want


@pytest.mark.parametrize("clock_time,date", [("25:00", ""), ("soon", ""), ("07:00", "2026-12-24"), ("07:00", "friday")])
def test_a_time_that_cant_be_is_refused(at, clock_time, date):
    assert next_time(clock_time, date) is None
    result = Schedule().add("alarm", clock=clock_time, date=date)
    assert not result.device_cmds and "NOT SET" in result.reply


def test_an_alarm_keeps_its_clock_time_when_the_clocks_change(at):
    now = at(2027, 3, 13, 22, 0)                            # they go forward that night
    ts = next_time("07:00")
    assert local(ts) == "Sun 2027-03-14 07:00" and ts - now.timestamp() == 8 * 3600


@pytest.mark.parametrize("words,mask", [
    ("daily", 127), ("weekdays", 62), (["weekends"], 65), (["sunday"], 1), ("mon, wed", 10), (None, 0), ([], 0)])
def test_day_mask(words, mask):
    assert day_mask(words) == mask


@pytest.mark.asyncio
@pytest.mark.parametrize("said,kind,label,when", [
    ("set an alarm for 7 am", "alarm", "Alarm", "Fri 2026-12-25 07:00"),
    ("wake me up at 6:30 tomorrow", "alarm", "Alarm", "Fri 2026-12-25 06:30"),
    ("wake me up at 7", "alarm", "Alarm", "Fri 2026-12-25 07:00"),
    ("remind me to call mom at 5 pm", "reminder", "call mom", "Thu 2026-12-24 17:00"),
    ("remind me tomorrow at 3 to email sam", "reminder", "email sam", "Fri 2026-12-25 15:00"),
    ("remind me in 10 minutes to check the oven", "reminder", "check the oven", "Thu 2026-12-24 08:10"),
])
async def test_plain_words(at, said, kind, label, when):
    result = await LocalSkills().try_match_text(said, schedule=Schedule())
    [cmd] = result.device_cmds
    assert (cmd["kind"], cmd["label"], local(cmd["at"])) == (kind, label, when)


@pytest.mark.asyncio
async def test_plain_words_that_repeat_or_arent_for_t2(at):
    skills = LocalSkills()
    result = await skills.try_match_text("remind me to take my pills every day at 9 am", schedule=Schedule())
    assert result.device_cmds[0]["days"] == 127 and result.device_cmds[0]["label"] == "take my pills"
    assert result.reply == "Got it. I'll remind you to take my pills every day at 9 AM."
    for said in ("what is the best alarm clock", "remind me next friday to pay rent"):
        assert not (await skills.try_match_text(said, schedule=Schedule())).handled


def listed(now: float) -> list[dict]:
    return [{"id": 3, "kind": "alarm", "label": "Alarm", "at": now + 23 * 3600, "days": 62},
            {"id": 1, "kind": "timer", "label": "Pasta", "at": now + 300, "days": 0},
            {"id": 2, "kind": "reminder", "label": "call mom", "at": now + 9 * 3600, "days": 0},
            {"id": "bad"}, {"id": 9, "kind": "party", "at": 1}]


def test_list_and_cancel(at):
    now = at(2026, 12, 24, 8, 0).timestamp()
    s = Schedule()
    s.update(listed(now))
    assert s.describe() == ("There are the Pasta timer with 5 minutes left, the reminder to call mom today at 5 PM "
                            "and the alarm every weekday at 7 AM.")
    assert s.describe("alarm") == "There is the alarm every weekday at 7 AM."
    assert s.cancel("alarm", "7 AM").device_cmds == [{"type": "timer_cancel", "id": 3}]
    assert s.cancel("reminder", "mom").device_cmds == [{"type": "timer_cancel", "id": 2}]
    assert s.cancel("timer").device_cmds == [{"type": "timer_cancel", "id": 1}]
    assert len(s.cancel("all").device_cmds) == 3
    missing = s.cancel("timer", "eggs")
    assert not missing.device_cmds and "no timer called eggs" in missing.reply


def test_a_full_t2_says_so(at):
    s = Schedule()
    s.update([{"id": i, "kind": "alarm", "label": "x", "at": 2e9} for i in range(16)])
    result = s.add("timer", seconds=60)
    assert not result.device_cmds and "NOT SET" in result.reply


def test_what_t2_says_when_its_due(at):
    assert say_due("reminder", "call mom", 1) == "Reminder: call mom."
    assert say_due("reminder", "call mom", 7200) == \
        "I was off or offline for this one. Your reminder for today at 6 AM: call mom."
    assert say_due("alarm", "Alarm", 3600) == "You missed your alarm for today at 7 AM. I was off at the time."


@pytest.mark.asyncio
async def test_a_cloud_server_on_utc_uses_the_users_time_zone(monkeypatch):
    def answer(request):
        found = request.url.params["name"] == "College Station"
        return httpx.Response(200, json={"results": [{"timezone": "America/Chicago", "latitude": 30.63, "longitude": -96.33}]} if found else {})
    monkeypatch.setattr(clock, "_tz", None)
    monkeypatch.setattr(clock, "_place", None)
    monkeypatch.setattr(clock, "_computer_timezone", lambda: "Etc/UTC")
    assert not await clock.find_timezone("", "")
    assert await clock.find_timezone("", "College Station, Texas", httpx.MockTransport(answer))
    assert clock.local_now().tzinfo == CHICAGO and clock.posix_tz() == "CST6CDT,M3.2.0,M11.1.0"
    assert await clock.find_timezone("Europe/Paris", "College Station, Texas")
    assert clock.posix_tz().startswith("CET-1CEST")


def sent(ws, kind: str) -> list[dict]:
    return [m for m in (json.loads(x) for x in ws.sent if isinstance(x, str)) if m["type"] == kind]


@pytest.mark.asyncio
async def test_t2_gets_the_time_and_sets_alarms_itself(at):
    ws = FakeWS()
    session = make_session(ws)
    try:
        await session.handle_json({"type": "hello", "schedule": True})
        assert sent(ws, "time") == [{"type": "time", "unix": round(schedule.time.time()), "tz": "CST6CDT,M3.2.0,M11.1.0"}]
        result = await session._exec_named_skill("set_alarm", {"time": "07:30", "repeat": ["weekdays"], "label": "Gym"})
        assert result.reply == "Gym alarm set for every weekday at 7:30 AM."
        await session.apply_skill_result(result)
        assert sent(ws, "timer_add")[0]["days"] == 62
        await session.handle_json({"type": "timers", "items": listed(schedule.time.time())})
        assert "Pasta" in (await session._exec_named_skill("list_timers", {})).reply
        assert (await session._exec_named_skill("cancel_timer", {"kind": "alarm"})).device_cmds[0]["id"] == 3
    finally:
        await dispose(session)


@pytest.mark.asyncio
async def test_a_due_reminder_waits_for_the_conversation_then_is_said_once():
    ws = FakeWS()
    session = make_session(ws)
    said = []

    async def speak(text, tint="none"):
        said.append(text)
        return True
    session._speak_classic = speak
    due = {"type": "reminder_due", "id": 7, "kind": "reminder", "label": "call mom", "late_s": 0}
    try:
        await session.handle_json({"type": "hello", "schedule": True})
        session._classic_listening = True
        await session.handle_json(due)
        await session.handle_json(due)                      # T2 asks again while it waits
        await asyncio.sleep(0.3)
        assert not said
        session._classic_listening = False
        await asyncio.sleep(1.0)
        assert said == ["Reminder: call mom."] and sent(ws, "reminder_done") == [{"type": "reminder_done", "id": 7}]
    finally:
        await dispose(session)


@pytest.mark.asyncio
async def test_a_reminder_that_couldnt_be_said_stays_with_t2():
    ws = FakeWS()
    session = make_session(ws)

    async def fail(text, tint="none"):
        return False
    session._speak_classic = fail
    try:
        await session.handle_json({"type": "hello", "schedule": True})
        await session.handle_json({"type": "reminder_due", "id": 7, "label": "call mom"})
        await asyncio.sleep(0.8)
        assert not sent(ws, "reminder_done") and not session._saying
    finally:
        await dispose(session)


@pytest.mark.asyncio
async def test_older_firmware_still_counts_down(at):
    session = make_session()
    session.skills = LocalSkills()
    try:
        await session.handle_json({"type": "hello"})
        result = await session._exec_named_skill("set_alarm", {"time": "09:00"})
        assert result.device_cmds == [{"type": "timer_add", "label": "Alarm", "seconds": 3600, "is_alarm": True}]
        await session._exec_named_skill("set_reminder", {"text": "call mom", "in_seconds": 60})
        assert session.skills.reminders[0].text == "call mom"
    finally:
        await dispose(session)


@pytest.mark.parametrize("now,want", [
    ((2026, 12, 24, 23, 30), "Fri 2026-12-25 07:2"),        # sunrise
    ((2026, 12, 25, 1, 0), "Fri 2026-12-25 07:2"),
    ((2026, 12, 25, 7, 0), "Sat 2026-12-26 07:2"),          # not 20 minutes later
    ((2026, 6, 20, 23, 0), "Sun 2026-06-21 06:2"),
    ((2026, 3, 1, 23, 0), "Mon 2026-03-02 06:5"),
])
def test_lights_come_back_at_sunrise(monkeypatch, at, now, want):
    monkeypatch.setattr(clock, "_place", (30.63, -96.33))   # College Station
    frozen = at(*now)
    monkeypatch.setattr(clock, "local_now", lambda: frozen)
    assert local(clock.next_morning().timestamp()).startswith(want)


@pytest.mark.parametrize("place", [None, (51.5, -96.3), (80.0, -96.3)])
def test_but_never_before_six(monkeypatch, at, place):
    monkeypatch.setattr(clock, "_place", place)             # unknown, an early summer sunrise, and midnight sun
    frozen = at(2026, 6, 20, 23, 0)
    monkeypatch.setattr(clock, "local_now", lambda: frozen)
    assert local(clock.next_morning().timestamp()) == "Sun 2026-06-21 06:00"


@pytest.mark.asyncio
@pytest.mark.parametrize("lights,replied,back_on", [(False, True, True), (True, True, False), (False, False, False)])
async def test_asking_something_turns_the_lights_back_on(lights, replied, back_on):
    ws = FakeWS()
    session = make_session(ws)

    class Provider:
        async def close(self, reason):
            pass
    try:
        await session.handle_json({"type": "hello", "lights": "off"})
        session._provider, session._model_replied, session._lights_asked = Provider(), replied, lights
        await session._close_duplex("idle_linger")
        assert bool(sent(ws, "set_lights")) == back_on
        assert not back_on or sent(ws, "set_lights")[0]["if_off"]
    finally:
        await dispose(session)


@pytest.mark.asyncio
@pytest.mark.parametrize("hour,args,for_tonight", [
    (0, {"pct": 5}, True), (21, {"pct": 20}, True), (14, {"pct": 5}, False),
    (22, {"pct": 100}, False), (22, {"pct": 20, "keep": True}, False),
])
async def test_dimming_at_night_ends_in_the_morning(monkeypatch, at, hour, args, for_tonight):
    monkeypatch.setattr(clock, "_place", None)
    monkeypatch.setattr(clock, "local_now", lambda: at(2026, 12, 25, hour, 36))
    ws = FakeWS()
    session = make_session(ws)
    told = []

    class Provider:
        async def send_tool_result(self, call_id, name, text):
            told.append(text)

        async def close(self, reason):
            pass
    try:
        session._provider = provider = Provider()
        await session._run_delegated_job(provider, "c1", "set_brightness", args, "k")
        cmd, = sent(ws, "set_brightness")
        assert cmd["pct"] == args["pct"] and ("until" in cmd) == for_tonight == ("morning" in told[0])
        if for_tonight:
            assert local(cmd["until"]).endswith("06:00")
    finally:
        await dispose(session)
