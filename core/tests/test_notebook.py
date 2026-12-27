"""Lists, routines, sleep sounds and changing a running timer (franklin/notebook.py, schedule.py, firmware t2_ambient.c)."""

import asyncio
import json
import time

import httpx
import pytest

from franklin import server
from franklin.config import JuntoCfg
from franklin.duplex import DuplexEvent, SessionContext
from franklin.duplex.base import build_system_instructions
from franklin.duplex import gemini_live
from franklin.duplex.gemini_live import GeminiLiveProvider, tool_declarations
from franklin.duplex.turns import TurnsProvider
from franklin.junto import JuntoClient
from franklin.notebook import Notebook, list_name
from franklin.schedule import Schedule
from franklin.skills import LocalSkills
from test_server_regressions import FakeProvider, FakeWS, dispose, eventually, make_session


def session_with(ws=None, **kwargs):
    session = make_session(ws, **kwargs)
    session.notebook = Notebook()
    session.skills = LocalSkills()
    session.schedule = Schedule()
    session._can_play = True
    return session


# ── Lists ────────────────────────────────────────────────────────────────────

def test_a_list_from_adding_to_checking_off():
    book = Notebook()
    assert book.change_list("grocery list", add=["Milk", "two avocados", "milk"]) == "Added Milk and two avocados to your shopping list."
    assert book.change_list("shopping", add=["eggs", "the milk"]) == "Added eggs to your shopping list. the milk was already on it."
    assert book.read_list() == "On your shopping list: Milk, two avocados and eggs."
    assert book.change_list("", check_off=["egg"]) == "Checked eggs off your shopping list. Still on it: Milk and two avocados."
    assert book.change_list("", remove=["avocado", "bread"]) == (
        "Took two avocados off your shopping list. bread isn't on your shopping list. Still on it: Milk.")
    assert book.read_list("shopping") == "On your shopping list: Milk."
    assert book.items("shopping", done=True)[0]["text"] == "eggs"
    book.change_list("to do", add=["call mom"])
    assert book.read_list() == "You have 1 on your shopping list and 1 on your to-do list."
    assert "empty now" in book.change_list("shopping", clear=True)
    assert book.read_list("shopping") == "There's nothing on your shopping list."


def test_which_of_two_is_for_the_user_to_say():
    book = Notebook()
    book.change_list(add=["oat milk", "soy milk"])
    assert "Ask which one" in book.change_list(remove=["milk"]) and len(book.items("shopping")) == 2
    assert "oat milk" in book.change_list(remove=["oat milk"]) and len(book.items("shopping")) == 1


@pytest.mark.parametrize("said,name", [("my groceries", "shopping"), ("To Do List", "to-do"), ("", "shopping"),
                                       ("Party supplies list", "party supplies"), ("list", "shopping")])
def test_list_names(said, name):
    assert list_name(said) == name


def test_two_copies_end_up_the_same(monkeypatch):
    now = [1_800_000_000.0]
    monkeypatch.setattr("franklin.notebook.time.time", lambda: now[0])
    mac, cloud = Notebook(), Notebook()
    mac.change_list(add=["milk", "eggs"])
    cloud.merge(mac.entries())
    now[0] += 10
    cloud.change_list(remove=["milk"])
    now[0] += 10
    mac.change_list(add=["bread"])
    mac.merge(cloud.entries())
    cloud.merge(mac.entries())
    assert mac.read_list() == cloud.read_list() == "On your shopping list: eggs and bread."
    assert mac.merge(cloud.entries()) == 0
    now[0] += 61 * 24 * 3600
    assert all(not e.get("gone") for e in mac.entries())


def test_the_lists_survive_a_restart_and_a_broken_file(tmp_path):
    file = tmp_path / "notebook.json"
    Notebook(file).change_list(add=["milk"])
    assert Notebook(file).read_list() == "On your shopping list: milk."
    assert file.stat().st_mode & 0o077 == 0
    file.write_text("{half a fi")
    assert Notebook(file).entries() == [] and (tmp_path / "notebook.json.bad").exists()


def test_nonsense_from_another_copy_is_ignored():
    book = Notebook()
    assert book.merge([{"id": "a"}, 5, {"id": "b", "kind": "item", "at": "soon", "text": "x"},
                       {"id": "c", "kind": "spell", "at": 1, "text": "x"}, {"id": "d", "kind": "item", "at": 1, "text": " "}]) == 0
    assert book.merge("no") == 0


@pytest.mark.asyncio
async def test_syncing_with_junto():
    book_there = Notebook()
    book_there.change_list(add=["bread"])
    asked = []

    def hub(request: httpx.Request) -> httpx.Response:
        asked.append(request.url.path)
        book_there.merge(json.loads(request.content)["entries"])
        return httpx.Response(200, json={"entries": book_there.entries()})

    client = JuntoClient(JuntoCfg(url="http://junto", token_env="X_TEST_JUNTO"), transport=httpx.MockTransport(hub))
    from franklin import junto
    old, junto.NOTEBOOK = junto.NOTEBOOK, Notebook()
    try:
        import os
        os.environ["X_TEST_JUNTO"] = "t"
        junto.NOTEBOOK.change_list(add=["milk"])
        await client.sync_notebook()
        assert asked == ["/api/v1/t2/notebook"] and not junto.NOTEBOOK.changed
        assert set(e["text"] for e in junto.NOTEBOOK.entries()) == {"milk", "bread"} == set(e["text"] for e in book_there.entries())
    finally:
        os.environ.pop("X_TEST_JUNTO")
        junto.NOTEBOOK = old


# ── Routines ─────────────────────────────────────────────────────────────────

@pytest.mark.asyncio
async def test_a_routine_is_saved_run_and_deleted():
    session = session_with()
    saved = await session._exec_named_skill("save_routine", {"name": "Movie time routine", "steps": "dim the lights"})
    assert "Movie time" in saved.reply and not saved.device_cmds
    assert "Movie time" in build_system_instructions(session._context())
    ran = await session._exec_named_skill("run_routine", {"name": "movie time"})
    assert "dim the lights" in ran.reply
    await session._exec_named_skill("save_routine", {"name": "movie time", "steps": "lights off"})
    assert [r["steps"] for r in session.notebook.routines()] == ["lights off"]
    assert "no routine" in (await session._exec_named_skill("run_routine", {"name": "bedtime"})).reply
    assert "Deleted" in (await session._exec_named_skill("delete_routine", {"name": "movie time"})).reply
    assert not session.notebook.routines()
    await dispose(session)


@pytest.mark.asyncio
async def test_a_routine_with_a_time_is_kept_by_t2():
    session = session_with()
    args = {"name": "good morning", "steps": "tell me the weather", "time": "07:00", "repeat": ["weekdays"]}
    result = await session._exec_named_skill("save_routine", args)
    [cmd] = result.device_cmds
    assert cmd["type"] == "timer_add" and cmd["kind"] == "reminder" and cmd["label"] == "Routine: good morning" and cmd["days"] == 62
    assert "every weekday at 7 AM" in result.reply
    session.schedule.update([{"id": 4, "kind": "reminder", "label": cmd["label"], "at": cmd["at"], "days": 62}])
    assert "the good morning routine every weekday at 7 AM" in session.schedule.describe()
    # Another time takes the place of the old one; other steps leave it alone
    moved = await session._exec_named_skill("save_routine", {**args, "time": "08:00"})
    assert [c["type"] for c in moved.device_cmds] == ["timer_cancel", "timer_add"] and moved.device_cmds[0]["id"] == 4
    assert not (await session._exec_named_skill("save_routine", {"name": "good morning", "steps": "a joke"})).device_cmds
    assert session.notebook.routines()[0]["when"] == "every weekday at 8 AM"
    only_time = await session._exec_named_skill("delete_routine", {"name": "good morning", "keep_name": True})
    assert only_time.device_cmds == [{"type": "timer_cancel", "id": 4}] and session.notebook.routines()[0]["when"] == ""
    bad = await session._exec_named_skill("save_routine", {**args, "time": "25:00"})
    assert "NOT SET" in bad.reply and not bad.device_cmds
    await dispose(session)


class Alone(FakeProvider):
    """What a routine runs with: records the task, asks for a tool, then talks"""
    made: list = []

    def __init__(self, cfg, speech, alone=""):
        super().__init__()
        self.alone = alone
        Alone.made.append(self)


@pytest.mark.asyncio
async def test_a_due_routine_runs_without_listening(monkeypatch):
    Alone.made = []
    monkeypatch.setattr(server, "TurnsProvider", Alone)
    ws = FakeWS()
    session = session_with(ws, mode="duplex")
    session._turns_factory = lambda: None
    session.notebook.save_routine("good morning", "tell me the weather")
    await session._say_due(7, "reminder", "Routine: good morning", 1.0)
    assert "tell me the weather" in Alone.made[0].alone and session._alone
    sent = [json.loads(m) for m in ws.sent if isinstance(m, str)]
    assert {"type": "reminder_done", "id": 7} in sent
    assert not any(m["type"] == "live" and m["active"] for m in sent)       # the mic stays off
    # Saying "Franklin" meanwhile starts a conversation that does listen
    session._duplex_factory = FakeProvider
    await session.handle_json({"type": "wake", "source": "button"})
    assert not session._alone and session._provider is not Alone.made[0] and session._provider is not None
    await dispose(session)


@pytest.mark.asyncio
async def test_a_routine_deleted_in_the_app_isnt_mentioned():
    ws = FakeWS()
    session = session_with(ws)
    await session._say_due(7, "reminder", "Routine: gone", 1.0)
    sent = [json.loads(m) for m in ws.sent if isinstance(m, str)]
    assert {"type": "timer_cancel", "id": 7} in sent and not any(m["type"] == "sound" for m in sent)
    await dispose(session)


@pytest.mark.asyncio
async def test_a_routine_may_use_the_agents_it_names():
    session = session_with()
    session.memory.add("user", "ship it")
    session._routine_steps = "ask Codex to run the tests"
    assert "Codex" in session._said_lately()
    await session._close_duplex("test", enter_standby=False)
    assert "Codex" not in session._said_lately()
    await dispose(session)


@pytest.mark.asyncio
async def test_the_model_that_runs_a_routine_never_hears_anything(monkeypatch):
    from franklin.config import CoreConfig
    from test_turns import Ears, Speech
    monkeypatch.setenv("GEMINI_API_KEY", "key")
    bodies = []

    def gemini(request):
        bodies.append(json.loads(request.content))
        data = {"candidates": [{"content": {"parts": [{"text": "Good morning. It's sunny."}]}}]}
        return httpx.Response(200, text=f"data: {json.dumps(data)}\n\n")

    ears, speech = Ears(), Speech()
    provider = TurnsProvider(CoreConfig(), speech, ears=ears, transport=httpx.MockTransport(gemini), alone="(Do this: the weather)")
    await provider.connect(SessionContext(assistant_name="Franklin", agent_name="Hermes", now_str="now"))
    kinds = []
    async with asyncio.timeout(2):
        async for event in provider.events():
            kinds.append(event.kind)
            if event.kind == "reply_end":
                break
    await provider.send_audio(b"\x01\x00" * 100)
    await provider.end_turn()
    assert not ears.heard and not ears.finished and "ready" not in kinds and "audio" in kinds
    assert bodies[0]["contents"][0]["parts"][0]["text"] == "(Do this: the weather)"
    await provider.close()


# ── Timers and sounds ────────────────────────────────────────────────────────

def running(*timers) -> Schedule:
    schedule = Schedule()
    schedule.update([{"id": i, "kind": "timer", "label": label, "at": time.time() + left, **more}
                     for i, (label, left, more) in enumerate(timers, 1)])
    return schedule


def test_pausing_and_changing_a_timer():
    schedule = running(("Pasta", 300, {}))
    paused = schedule.change_timer(action="pause")
    assert paused.device_cmds == [{"type": "timer_change", "id": 1, "paused": True}] and "5 minutes" in paused.reply
    more = schedule.change_timer("pasta", add_s=120)
    assert more.device_cmds == [{"type": "timer_change", "id": 1, "seconds": 420}] and "7 minutes" in more.reply
    assert schedule.change_timer(set_s=60).device_cmds[0]["seconds"] == 60
    assert not schedule.change_timer(add_s=-600).device_cmds
    assert "no timer" in Schedule().change_timer(action="pause").reply

    schedule = running(("Pasta", 0, {"at": 0, "paused": True, "left_s": 90}), ("Tea", 60, {}))
    assert "paused with 1 minute and 30 seconds left" in schedule.describe("timer")
    assert schedule.change_timer(action="resume").device_cmds == [{"type": "timer_change", "id": 1, "paused": False}]
    assert schedule.change_timer(action="pause").device_cmds[0]["id"] == 2
    assert "Ask which one" in schedule.change_timer(add_s=60).reply


@pytest.mark.asyncio
async def test_sleep_sounds_and_do_not_disturb():
    ws = FakeWS()
    session = session_with(ws)
    rain = await session._exec_named_skill("play_sound", {"sound": "rain", "minutes": 45})
    assert rain.device_cmds == [{"type": "ambient", "sound": "rain", "seconds": 2700}]
    assert "NOT PLAYING" in (await session._exec_named_skill("play_sound", {"sound": "jazz"})).reply
    await session.handle_json({"type": "ambient", "sound": "rain", "left_s": 2700})
    assert "rain sound" in build_system_instructions(session._context())
    await session.handle_json({"type": "ambient", "sound": "off", "left_s": 0})
    assert "sound in the background" not in build_system_instructions(session._context())
    await session.apply_skill_result(await session._exec_named_skill("do_not_disturb", {"on": True}))
    assert session.quiet_mode
    session._can_play = False
    assert "too old" in (await session._exec_named_skill("play_sound", {"sound": "rain"})).reply
    await dispose(session)


@pytest.mark.asyncio
@pytest.mark.parametrize("said,cmd", [
    ("play rain sounds for an hour", {"type": "ambient", "sound": "rain", "seconds": 3600}),
    ("play some white noise", {"type": "ambient", "sound": "white"}),
    ("stop the rain", {"type": "ambient", "sound": "off"}),
    ("turn off the white noise", {"type": "ambient", "sound": "off"}),
    ("turn on do not disturb", {"type": "set_quiet", "quiet": True}),
    ("turn off do not disturb", {"type": "set_quiet", "quiet": False}),
    ("write a story about the rain", None),
    ("what does a fan cost", None),
])
async def test_plain_words_for_sounds(said, cmd):
    result = await LocalSkills().try_match_text(said, schedule=Schedule())
    assert result.device_cmds == ([cmd] if cmd else []) and result.handled == bool(cmd)


@pytest.mark.asyncio
async def test_more_about_the_weather_only_for_a_voice_model():
    def answer(request):
        if "geocoding" in request.url.host:
            return httpx.Response(200, json={"results": [{"latitude": 1, "longitude": 2, "name": "Austin"}]})
        return httpx.Response(200, json={
            "current": {"time": "2026-12-27T13:15", "temperature_2m": 50, "weather_code": 0, "wind_speed_10m": 9.6, "apparent_temperature": 44},
            "daily": {"time": ["2026-12-27"], "temperature_2m_max": [55], "temperature_2m_min": [40], "sunrise": ["2026-12-27T07:26"],
                      "sunset": ["2026-12-27T17:38"], "precipitation_probability_max": [60]},
            "hourly": {"time": [f"2026-12-27T{h:02}:00" for h in range(24)], "precipitation_probability": [90] * 3 + [0] * 13 + [60] * 2 + [0] * 6}})
    skills = LocalSkills(location="Austin", http_transport=httpx.MockTransport(answer))
    more = (await skills.get_weather(more=True)).reply
    for fact in ("feels like 44", "wind 10 mph now", "sunset 5:38 PM", "between 4:00 PM and 6:00 PM"):
        assert fact in more
    assert "sunset" not in (await skills.get_weather()).reply


def test_the_tools_core_can_run_are_the_ones_the_model_is_told_about():
    names = {tool["name"] for tool in tool_declarations("Hermes")[0]["functionDeclarations"]}
    assert {"change_timer", "change_list", "read_list", "save_routine", "run_routine", "list_routines", "delete_routine",
            "play_sound", "do_not_disturb"} <= names


@pytest.mark.parametrize("said,off", [
    ("Franklin, stop.", True), ("Franklin, turn off the rain, please.", True), ("That's enough.", True), ("stop playing the white noise", True),
    ("Franklin, stop the pasta timer.", False), ("Don't stop.", False), ("Is the rain going to stop?", False), ("", False)])
def test_when_stop_means_the_sleep_sound(said, off):
    assert server.wants_sound_off(said) is off


@pytest.mark.asyncio
async def test_stop_stops_the_sound_even_if_the_model_only_says_so():
    ws, provider = FakeWS(), FakeProvider()
    session = session_with(ws)
    session.playing = "rain"
    for event in (DuplexEvent(kind="transcript", role="user", text="Franklin, "), DuplexEvent(kind="transcript", role="user", text="stop."),
                  DuplexEvent(kind="audio", audio_pcm16=b"\x01\x00" * 160), DuplexEvent(kind="reply_end")):
        await session._handle_duplex_event(provider, event, [False])
    sent = [json.loads(m) for m in ws.sent if isinstance(m, str)]
    assert [m for m in sent if m["type"] == "ambient"] == [{"type": "ambient", "sound": "off"}]
    await dispose(session)


@pytest.mark.asyncio
async def test_results_of_tools_called_together_go_back_together():
    provider, sent = GeminiLiveProvider(gemini_live.GeminiLiveCfg()), []

    async def send(payload):
        sent.append([r["id"] for r in payload["toolResponse"]["functionResponses"]])

    async def call(name):
        provider._calls[name] = time.monotonic()

    provider._send, provider._ready = send, True
    # Answered at once, and the second call comes just after that
    await call("a")
    await provider.send_tool_result("a", "set_brightness", "ok")
    await asyncio.sleep(0.03)
    await call("b")
    await asyncio.sleep(0.15)
    assert not sent
    await provider.send_tool_result("b", "do_not_disturb", "ok")
    await eventually(lambda: sent == [["a", "b"]])
    # An agent takes a while: the quick one doesn't wait for it, and its own answer goes straight on
    await call("timer")
    await call("dot")
    await provider.send_tool_result("timer", "set_timer", "ok")
    await eventually(lambda: sent[1:] == [["timer"]])
    provider._calls["dot"] -= 5
    await provider.send_tool_result("dot", "ask_dot", "ok")
    await asyncio.sleep(0)
    await asyncio.sleep(0)
    assert sent[2:] == [["dot"]]
    await provider.close()
