import asyncio
import json

import httpx
import pytest

from franklin.config import JuntoCfg
from franklin.junto import JuntoClient, JuntoError, Kept
from franklin.server import plain_failure


@pytest.fixture(autouse=True)
def _reset_junto_state():
    JuntoClient._t2 = {}
    JuntoClient._recent = []
    JuntoClient._reporter = None
    JuntoClient.status_provider = None
    JuntoClient.on_settings = None
    JuntoClient.on_late_answer = JuntoClient.on_answer_later = None
    JuntoClient._waiting_in, JuntoClient._heard = {}, {}
    JuntoClient._held, JuntoClient.held_file, JuntoClient._holder = [], None, None
    yield
    JuntoClient._t2 = {}
    JuntoClient._recent = []
    JuntoClient._reporter = None
    JuntoClient.status_provider = None
    JuntoClient.on_settings = None
    JuntoClient.on_late_answer = JuntoClient.on_answer_later = None
    JuntoClient._waiting_in, JuntoClient._heard = {}, {}
    JuntoClient._held, JuntoClient.held_file, JuntoClient._holder = [], None, None

ROOM = {"id": "r1", "kind": "dm", "archived_at": None,
        "members": [{"agent": {"id": "a-dot", "handle": "dot"}}]}


def _hub(replies_after_polls: int, reply_bodies: list[str]):
    """A fake Junto hub: the Dot's replies appear after a few polls."""
    state = {"polls": 0, "posted": None}

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.headers["Authorization"] == "Bearer tok"
        if request.method == "GET" and request.url.path == "/api/v1/rooms":
            return httpx.Response(200, json=[{"id": "r0", "kind": "group", "members": []}, ROOM])
        if request.method == "POST" and request.url.path == "/api/v1/rooms/r1/messages":
            state["posted"] = json.loads(request.content)["body"]
            return httpx.Response(201, json={"seq": 10, "id": "m-10"})
        if request.method == "GET" and request.url.path == "/api/v1/rooms/r1/messages":
            state["polls"] += 1
            msgs = [{"seq": 9, "sender_type": "agent", "sender_agent_id": "a-dot", "body": "old", "streaming": False},
                    {"seq": 10, "sender_type": "user", "body": state["posted"], "streaming": False}]
            if state["polls"] >= replies_after_polls:
                for i, b in enumerate(reply_bodies):
                    msgs.append({"seq": 11 + i, "sender_type": "agent", "sender_agent_id": "a-dot",
                                 "body": b, "streaming": False})
            return httpx.Response(200, json=msgs)
        return httpx.Response(404)

    return httpx.MockTransport(handler), state


@pytest.mark.asyncio
async def test_asks_the_dot_and_returns_its_new_replies(monkeypatch):
    monkeypatch.setenv("JUNTO_TOKEN", "tok")
    transport, state = _hub(2, ["Friday at 8.", "At the H-E-B stage."])
    client = JuntoClient(JuntoCfg(), transport=transport, poll_s=0.01, settle_s=0.03)
    assert client.enabled
    answer = await client.ask("When is the choreopop show?")
    assert answer == "Friday at 8.\n\nAt the H-E-B stage."
    assert state["posted"].startswith("When is the choreopop show?")


@pytest.mark.asyncio
async def test_an_on_it_line_is_not_the_answer(monkeypatch):
    """Junto's personal agents say they got it first. T2 keeps waiting for the answer, and says what they're doing."""
    monkeypatch.setenv("JUNTO_TOKEN", "tok")
    state = {"polls": 0, "posted": None}

    def handler(request: httpx.Request) -> httpx.Response:
        if request.method == "GET" and request.url.path == "/api/v1/rooms":
            return httpx.Response(200, json=[ROOM])
        if request.method == "POST":
            state["posted"] = json.loads(request.content)["body"]
            return httpx.Response(201, json={"seq": 10, "id": "m-10"})
        state["polls"] += 1
        msgs = [{"seq": 10, "sender_type": "user", "body": state["posted"], "streaming": False}]
        if state["polls"] >= 2:
            msgs.append({"seq": 11, "sender_type": "agent", "sender_agent_id": "a-dot", "body": "On it, checking your calendar.",
                         "streaming": False, "meta": {"ack": True}})
        if state["polls"] >= 12:
            msgs.append({"seq": 12, "sender_type": "agent", "sender_agent_id": "a-dot", "body": "Friday at 8.", "streaming": False, "meta": {}})
        return httpx.Response(200, json=msgs)

    labels: list[str] = []

    async def progress(label: str, _: float) -> None:
        labels.append(label)

    client = JuntoClient(JuntoCfg(), transport=httpx.MockTransport(handler), poll_s=0.01, settle_s=0.03)
    assert await client.ask("When is the show?", on_progress=progress) == "Friday at 8."
    assert "dot: On it, checking your calendar." in labels


@pytest.mark.asyncio
async def test_times_out_without_a_reply(monkeypatch):
    monkeypatch.setenv("JUNTO_TOKEN", "tok")
    transport, _ = _hub(10**9, [])
    client = JuntoClient(JuntoCfg(timeout_s=0.1), transport=transport, poll_s=0.01, settle_s=0.01)
    with pytest.raises(JuntoError):
        await client.ask("hello?")


def test_disabled_without_a_token(monkeypatch):
    monkeypatch.delenv("JUNTO_TOKEN", raising=False)
    assert not JuntoClient(JuntoCfg()).enabled


def test_mic_gain_boosts_and_soft_limits():
    import array
    from franklin.audio_util import apply_gain_pcm16
    quiet = array.array("h", [100, -100, 0]).tobytes()
    out = array.array("h"); out.frombytes(apply_gain_pcm16(quiet, 20.0))
    assert list(out) == [1000, -1000, 0]
    loud = array.array("h", [20000, -32768]).tobytes()
    out = array.array("h"); out.frombytes(apply_gain_pcm16(loud, 18.0))
    assert 16384 < out[0] < 32767 and -32767 < out[1] < -16384


def test_pcm16_dbfs():
    import array
    from franklin.audio_util import pcm16_dbfs
    assert pcm16_dbfs(bytes(64)) == -120.0
    full = array.array("h", [32767, -32767] * 50).tobytes()
    assert abs(pcm16_dbfs(full)) < 0.01
    quiet = array.array("h", [104, -104] * 50).tobytes()      # about -50 dBFS
    assert -51 < pcm16_dbfs(quiet) < -49


@pytest.mark.asyncio
async def test_tell_posts_without_waiting(monkeypatch):
    monkeypatch.setenv("JUNTO_TOKEN", "tok")
    transport, state = _hub(10**9, [])
    client = JuntoClient(JuntoCfg(), transport=transport)
    await client.tell("Actually, don't use Hermes for the calendar.")
    assert state["posted"] == "Actually, don't use Hermes for the calendar."


def _agents():
    return [
        {"id": "a-claude", "handle": "claude-code", "name": "Claude Code", "kind": "claude-code"},
        {"id": "a-fx", "handle": "fx", "name": "fx", "kind": "fx"},
        {"id": "a-dot", "handle": "dot", "name": "Dot", "kind": "dot"},
    ]


def test_agent_settings_filter_allowed_and_pick_coding_default(monkeypatch):
    JuntoClient._t2 = {
        "default_agent": "dot",
        "default_coding_agent": "fx",
        "agents_allowed": ["dot", "fx"],
        "agents": _agents(),
    }
    client = JuntoClient(JuntoCfg())
    assert client.agent_names() == ["fx", "Dot"]
    assert client.find_agent("Claude Code") is None
    assert client.find_agent("fx")["handle"] == "fx"
    assert client.default_agent()["handle"] == "dot"
    assert client.default_coding_agent()["handle"] == "fx"
    # Turning fx off removes both the named lookup and the coding default.
    JuntoClient._t2 = {**JuntoClient._t2, "agents_allowed": ["dot"]}
    assert client.find_agent("fx") is None
    assert client.default_coding_agent() is None


def test_team_room_and_coder_come_from_junto_settings(monkeypatch):
    monkeypatch.setenv("JUNTO_TEAM_ROOM", "Env Room")
    monkeypatch.setenv("JUNTO_CODER", "envcoder")
    JuntoClient._t2 = {
        "default_coding_agent": "claude-code",
        "team_room": "Build Room",
        "agents_allowed": ["claude-code"],
        "agents": _agents(),
    }
    client = JuntoClient(JuntoCfg())
    assert client.team_room() == "Build Room"
    assert client.team_coder() == "claude-code"
    # Without a Default coding agent in Junto, Core falls back to its env/default.
    JuntoClient._t2 = {**JuntoClient._t2, "default_coding_agent": None, "team_room": None}
    assert client.team_room() == "Env Room"
    # ...if that one is in Junto and T2 may talk to it; else a coding agent that is
    assert client.team_coder() == "claude-code"
    monkeypatch.setenv("JUNTO_CODER", "fx")
    assert client.team_coder() == "claude-code"
    JuntoClient._t2 = {**JuntoClient._t2, "agents_allowed": None}
    assert client.team_coder() == "fx"


@pytest.mark.asyncio
async def test_report_sends_status_and_recent_conversations(monkeypatch):
    monkeypatch.setenv("JUNTO_TOKEN", "tok")
    reports = []

    def handler(request: httpx.Request) -> httpx.Response:
        if request.method == "POST" and request.url.path == "/api/v1/t2/core":
            reports.append(json.loads(request.content))
            return httpx.Response(200, json={"ok": True})
        return httpx.Response(404)

    JuntoClient.status_provider = lambda: {"voice_mode": "duplex", "device_count": 1, "transports": ["usb"]}
    client = JuntoClient(JuntoCfg(), transport=httpx.MockTransport(handler))
    JuntoClient.record("agent", request="what's due?", reply="Nothing today.",
                       agent={"name": "Dot", "handle": "dot"}, status="done")
    await client.report()
    assert len(reports) == 1
    assert reports[0]["status"] == {"voice_mode": "duplex", "device_count": 1, "transports": ["usb"]}
    [entry] = reports[0]["conversations"]
    assert entry["kind"] == "agent"
    assert entry["request"] == "what's due?"
    assert entry["reply"] == "Nothing today."
    assert entry["agent"] == {"name": "Dot", "handle": "dot"}
    assert entry["status"] == "done"
    assert isinstance(entry["at"], int) and entry["id"]


def test_light_strips_settings_and_agent_matching(monkeypatch):
    JuntoClient._t2 = {
        "light_strips": [
            {"slot": 2, "handle": "dot", "name": "Dot", "color": "#6D45D8"},
            {"slot": 0, "handle": "fx", "name": "fx", "color": "#3B82F6"},
            {"slot": 0, "handle": "echo", "name": "Echo", "color": "#000000"},   # duplicate slot ignored
        ],
    }
    client = JuntoClient(JuntoCfg())
    strips = client.light_strips()
    assert [(s["slot"], s["handle"]) for s in strips] == [(0, "fx"), (2, "dot")]
    assert client.strip_slot_for("fx") == 0
    assert client.strip_slot_for("Claude Code") is None
    assert client.strip_slot_for("Dot") == 2
    assert JuntoClient.strip_rgb("#3B82F6") == (59, 130, 246)
    assert JuntoClient.strip_rgb("not-a-color") == (91, 100, 114)


def test_light_strip_prefers_exact_agent_over_prefix(monkeypatch):
    monkeypatch.setattr(JuntoClient, "_t2", {"light_strips": [
        {"slot": 0, "handle": "codex"},
        {"slot": 1, "handle": "codex-mini"},
    ]})
    client = JuntoClient(JuntoCfg())
    assert client.strip_slot_for("Codex Mini") == 1
    assert client.strip_slot_for("Codex") == 0
    assert client.strip_slot_for("Code") is None


@pytest.mark.asyncio
async def test_settings_poll_calls_the_strips_hook(monkeypatch):
    monkeypatch.setenv("JUNTO_TOKEN", "tok")
    calls: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/v1/t2":
            return httpx.Response(200, json={"light_strips": [{"slot": 1, "handle": "fx"}]})
        return httpx.Response(200, json={"ok": True})

    async def hook() -> None:
        calls.append(dict(JuntoClient._t2))

    JuntoClient.on_settings = hook
    client = JuntoClient(JuntoCfg(), transport=httpx.MockTransport(handler))
    await client._refresh_settings_once()
    assert calls and calls[0]["light_strips"][0]["handle"] == "fx"
    # The same settings again are not a change, so the hook isn't called twice.
    await client._refresh_settings_once()
    assert len(calls) == 1


@pytest.mark.asyncio
async def test_ask_records_the_conversation(monkeypatch):
    monkeypatch.setenv("JUNTO_TOKEN", "tok")
    transport, _ = _hub(1, ["Friday at 8."])
    client = JuntoClient(JuntoCfg(), transport=transport, poll_s=0.01, settle_s=0.01)
    await client.ask("When is the show?")
    [entry] = JuntoClient._recent
    assert entry["request"] == "When is the show?"
    assert entry["reply"] == "Friday at 8."
    assert entry["agent"] == {"name": "Dot", "handle": "dot"}
    assert entry["status"] == "done"
    assert entry["room_id"] == "r1"
    assert entry["message_id"] == "m-10"


@pytest.mark.asyncio
async def test_ask_team_falls_back_to_direct_messages_when_team_room_is_missing(monkeypatch):
    monkeypatch.setenv("JUNTO_TOKEN", "tok")
    posts: list[tuple[str, str]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        if request.method == "GET" and request.url.path == "/api/v1/rooms":
            return httpx.Response(200, json=[
                {"id": "dm-fx", "kind": "dm", "archived_at": None,
                 "members": [{"agent": {"id": "a-fx", "handle": "fx"}}]},
                {"id": "dm-dot", "kind": "dm", "archived_at": None,
                 "members": [{"agent": {"id": "a-dot", "handle": "dot"}}]},
            ])
        if request.method == "POST":
            posts.append((request.url.path, json.loads(request.content)["body"]))
            return httpx.Response(201, json={"seq": 7 + len(posts), "id": f"m-{len(posts)}"})
        if request.method == "GET" and request.url.path.endswith("/messages"):
            return httpx.Response(200, json=[{
                "seq": 20, "sender_type": "agent", "sender_agent_id": "a-dot",
                "body": "Nothing due today.", "streaming": False,
            }])
        return httpx.Response(404)

    client = JuntoClient(JuntoCfg(), transport=httpx.MockTransport(handler), poll_s=0.01, settle_s=0.01)
    answer = await client.ask_team("fix the tests", "what is due?")
    assert "Nothing due today." in answer
    paths = [path for path, _ in posts]
    assert "/api/v1/rooms/dm-fx/messages" in paths
    assert "/api/v1/rooms/dm-dot/messages" in paths
    [entry] = [e for e in JuntoClient._recent if e["kind"] == "team"]
    assert entry["room_id"] in ("dm-fx", "dm-dot")
    assert entry["message_id"] in ("m-1", "m-2")


@pytest.mark.asyncio
@pytest.mark.parametrize("coding, dot, own_chats, went_to", [
    ("fix the tests", "", True, ["dm-fx"]),
    ("", "what is due?", True, ["dm-dot"]),
    ("fix the tests", "what is due?", True, ["demo"]),       # for both: the room they share
    ("fix the tests", "", False, ["demo"]),                  # no chat of its own to use
])
async def test_work_for_one_agent_goes_to_its_own_chat(monkeypatch, coding, dot, own_chats, went_to):
    monkeypatch.setenv("JUNTO_TOKEN", "tok")
    monkeypatch.setattr(JuntoClient, "_t2", {"team_room": "Demo"})
    fx, dotty = {"agent": {"id": "a-fx", "handle": "fx"}}, {"agent": {"id": "a-dot", "handle": "dot"}}
    rooms = [{"id": "demo", "kind": "group", "name": "Demo", "archived_at": None, "members": [fx, dotty]}]
    if own_chats:
        rooms += [{"id": "dm-fx", "kind": "dm", "archived_at": None, "members": [fx]},
                  {"id": "dm-dot", "kind": "dm", "archived_at": None, "members": [dotty]}]
    posts: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        if request.method == "POST":
            posts.append(request.url.path.split("/")[-2])
            return httpx.Response(201, json={"seq": 7, "id": "m-1"})
        if request.url.path == "/api/v1/rooms":
            return httpx.Response(200, json=rooms)
        return httpx.Response(200, json=[{"seq": 20, "sender_type": "agent", "sender_agent_id": "a-dot",
                                          "body": "Nothing due today.", "streaming": False}])

    client = JuntoClient(JuntoCfg(), transport=httpx.MockTransport(handler), poll_s=0.01, settle_s=0.01)
    answer = await client.ask_team(coding, dot)
    assert posts == went_to
    assert ("Nothing due today." in answer) is bool(dot)
    assert JuntoClient._recent[-1]["room_id"] == went_to[0]


def test_a_reply_with_a_picture_is_said_out_loud():
    shot = {"mime": "image/png"}
    assert JuntoClient._spoken({"body": "Done.", "attachments": []}) == "Done."
    assert JuntoClient._spoken({"body": "", "attachments": [shot]}) == "There is a picture in Junto."
    assert JuntoClient._spoken({"body": "Your week", "attachments": [shot, shot]}) == "Your week\n\nThere are 2 pictures in Junto."
    assert JuntoClient._spoken({"body": None}) == ""


def test_claude_means_the_agent_called_claude_when_there_is_one(monkeypatch):
    client = JuntoClient.__new__(JuntoClient)
    code = {"handle": "claude", "name": "Claude Code", "kind": "claude-code"}
    claude = {"handle": "claude-app", "name": "Claude", "kind": "claude"}
    monkeypatch.setattr(JuntoClient, "_allowed_agents", lambda self=None: [code, claude])
    assert client.find_agent("Claude") is claude
    assert client.find_agent("Claude Code") is code
    monkeypatch.setattr(JuntoClient, "_allowed_agents", lambda self=None: [code])
    assert client.find_agent("Claude") is code


def _slow_hub(reach: str, answer_after_polls: int):
    state = {"polls": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if path == "/api/v1/rooms":
            return httpx.Response(200, json=[{"id": "r9", "kind": "dm", "members": [{"agent": {"id": "a-in", "handle": "instinct"}}]}])
        if path == "/api/v1/agents/a-in/chatgpt":
            return httpx.Response(200, json={"reach": reach})
        if request.method == "POST":
            return httpx.Response(201, json={"seq": 5, "id": "m-5"})
        state["polls"] += 1
        done = state["polls"] >= answer_after_polls
        return httpx.Response(200, json=[{"seq": 6, "sender_type": "agent", "sender_agent_id": "a-in", "body": "Table at 7."}] if done else [])

    return httpx.MockTransport(handler), state


INSTINCT = {"id": "a-in", "handle": "instinct", "name": "Instinct", "kind": "instinct"}


@pytest.mark.asyncio
@pytest.mark.parametrize("reach,said,polls", [("wake", "hasn't answered yet", 8), ("later", "isn't looking at Junto", 2)])
async def test_a_slow_agent_is_not_waited_for_and_its_answer_is_told_later(monkeypatch, reach, said, polls):
    monkeypatch.setattr("franklin.junto.PATIENCE_S", 0.03)
    transport, state = _slow_hub(reach, polls)
    client = JuntoClient(JuntoCfg(), transport=transport, poll_s=0.01, settle_s=0.0)
    late: list[tuple[str, str]] = []

    async def tell(name: str, answer: str) -> None:
        late.append((name, answer))

    monkeypatch.setattr(JuntoClient, "on_late_answer", staticmethod(tell))
    reply = await client.ask_agent_dm(INSTINCT, "Book dinner")
    assert said in reply and late == []
    assert JuntoClient._recent[-1]["status"] == "handoff"
    if reach == "later":
        assert state["polls"] == 0                      # not one second of waiting
    await asyncio.gather(*JuntoClient._late)
    assert late == [("Instinct", "Table at 7.")]
    assert JuntoClient._recent[-1]["reply"] == "Table at 7." and JuntoClient._recent[-1]["status"] == "done"


@pytest.mark.asyncio
async def test_a_slow_agent_that_answers_in_time_is_read_out_as_usual(monkeypatch):
    transport, _ = _slow_hub("now", 1)
    client = JuntoClient(JuntoCfg(), transport=transport, poll_s=0.01, settle_s=0.0)

    async def tell(name: str, answer: str) -> None:
        raise AssertionError("already heard")

    monkeypatch.setattr(JuntoClient, "on_late_answer", staticmethod(tell))
    assert await client.ask_agent_dm(INSTINCT, "Book dinner") == "Table at 7."
    assert not JuntoClient._late


@pytest.mark.asyncio
@pytest.mark.parametrize("detail,result", [("Ready", "done"), ("Stopped", "idle"), ("Hasn't seen your message yet", "idle"), ("May have missed your message", "idle")])
async def test_an_agent_that_never_got_to_the_message_is_not_shown_as_done(monkeypatch, detail, result):
    monkeypatch.setattr("franklin.junto.STATUS_SETTLE_S", 0.0)
    JuntoClient._t2 = {"agents": [INSTINCT]}
    client = JuntoClient.__new__(JuntoClient)
    seen: list[str] = []

    async def on_status(agent: dict, status: str) -> None:
        seen.append(status)

    settling: dict = {}
    for status, said in (("working", "Reading your message"), ("online", detail)):
        await client._follow_status(json.dumps({"t": "agent.status", "agentId": "a-in", "status": status, "detail": said}), settling, on_status)
    await asyncio.gather(*settling.values())
    assert seen == ["started", result]


def _late_answers(monkeypatch) -> list[tuple[str, str]]:
    late: list[tuple[str, str]] = []

    async def tell(name: str, answer: str) -> None:
        late.append((name, answer))

    monkeypatch.setattr(JuntoClient, "on_late_answer", staticmethod(tell))
    monkeypatch.setattr("franklin.junto.CHAT_PATIENCE_S", 0.05)
    return late


DOT = {"id": "a-dot", "handle": "dot", "name": "Dot", "kind": "dot"}


@pytest.mark.asyncio
@pytest.mark.parametrize("how", ["default agent", "ask_dot", "team"])
async def test_dot_taking_minutes_is_not_a_failure(monkeypatch, how):
    """2026-12-24: Dot checked four showings for 3 minutes; T2 said it failed at 2, and never read the answer."""
    monkeypatch.setenv("JUNTO_TOKEN", "tok")
    late = _late_answers(monkeypatch)
    transport, _ = _hub(15, ["Six o'clock is wide open."])
    client = JuntoClient(JuntoCfg(timeout_s=0.02), transport=transport, poll_s=0.01, settle_s=0.0)
    said = await {"default agent": lambda: client.ask_agent_dm(DOT, "Check the seats"),
                  "ask_dot": lambda: client.ask("Check the seats"),
                  "team": lambda: client.ask_team("", "Check the seats")}[how]()
    assert "still working on it" in said and late == []
    assert JuntoClient._recent[-1]["status"] == "handoff"
    await asyncio.gather(*JuntoClient._late)
    assert late == [("Dot", "Six o'clock is wide open.")]
    assert JuntoClient._recent[-1]["status"] == "done"


@pytest.mark.asyncio
@pytest.mark.parametrize("ends", ["answered late", "read out to a second request", "gave up"])
async def test_t2_knows_an_agent_it_stopped_waiting_for_is_still_working(monkeypatch, ends):
    monkeypatch.setenv("JUNTO_TOKEN", "tok")
    late, later = _late_answers(monkeypatch), []
    monkeypatch.setattr(JuntoClient, "on_answer_later", staticmethod(lambda name, on: later.append((name.lower(), on))))
    transport, _ = _hub(12, ["Six o'clock."])
    client = JuntoClient(JuntoCfg(), transport=transport, poll_s=0.01, settle_s=0.0)
    if ends == "gave up":
        monkeypatch.setattr("franklin.junto.LATE_ANSWER_S", 0.02)
    await client.ask_agent_dm(DOT, "Check the seats")
    assert later == [("dot", True)]
    if ends == "read out to a second request":
        monkeypatch.setattr("franklin.junto.CHAT_PATIENCE_S", 5.0)
        assert await client.ask_agent_dm(DOT, "Well?") == "Six o'clock."
        assert later[-1] == ("dot", False) and late == []
    else:
        await asyncio.gather(*JuntoClient._late)
        assert (late, later[1:]) == (([("Dot", "Six o'clock.")], []) if ends == "answered late" else ([], [("dot", False)]))
    for task in JuntoClient._late:
        task.cancel()


@pytest.mark.asyncio
async def test_a_late_answer_read_out_to_a_second_request_is_not_told_again(monkeypatch):
    monkeypatch.setenv("JUNTO_TOKEN", "tok")
    late = _late_answers(monkeypatch)
    transport, _ = _hub(12, ["Six o'clock."])
    client = JuntoClient(JuntoCfg(), transport=transport, poll_s=0.01, settle_s=0.0)
    await client.ask_agent_dm(DOT, "Check the seats")
    monkeypatch.setattr("franklin.junto.CHAT_PATIENCE_S", 5.0)
    assert await client.ask_agent_dm(DOT, "Well?") == "Six o'clock."
    await asyncio.sleep(0.1)
    assert late == []
    for task in JuntoClient._late:
        task.cancel()


@pytest.mark.asyncio
async def test_a_request_waits_for_a_mac_that_just_woke_up(monkeypatch):
    monkeypatch.setenv("JUNTO_TOKEN", "tok")
    hub, _ = _hub(1, ["Friday."])
    down = {"left": 3}

    def handler(request: httpx.Request) -> httpx.Response:
        if down["left"]:
            down["left"] -= 1
            raise httpx.ConnectError("All connection attempts failed")
        return hub.handler(request)

    client = JuntoClient(JuntoCfg(), transport=httpx.MockTransport(handler), poll_s=0.01, settle_s=0.0)
    assert await client.ask_agent_dm(DOT, "When is the show?") == "Friday."
    down["left"] = 10**9
    monkeypatch.setattr("franklin.junto.REACH_FOR_S", 0.03)
    with pytest.raises(JuntoError) as failed:
        await client.ask_agent_dm(DOT, "When is the show?")
    assert "Junto on your computer" in plain_failure(failed.value)


@pytest.mark.asyncio
async def test_a_late_answer_survives_the_mac_sleeping(monkeypatch):
    monkeypatch.setenv("JUNTO_TOKEN", "tok")
    late = _late_answers(monkeypatch)
    hub, state = _hub(12, ["Done."])
    asleep = {"polls": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        if state["polls"] >= 8 and asleep["polls"] < 3:
            asleep["polls"] += 1
            raise httpx.ConnectError("asleep")
        return hub.handler(request)

    client = JuntoClient(JuntoCfg(), transport=httpx.MockTransport(handler), poll_s=0.01, settle_s=0.0)
    assert "still working" in await client.ask_agent_dm(DOT, "Look it up")
    await asyncio.gather(*JuntoClient._late)
    assert late == [("Dot", "Done.")]


# ── Found by reading it end to end (2026-12-24) ──────────────────────────────

@pytest.mark.asyncio
@pytest.mark.parametrize("body, spoken", [("", "There is a picture in Junto."),
                                          ("Here it is.", "Here it is.\n\nThere is a picture in Junto.")])
async def test_dot_answering_with_a_picture_is_an_answer(monkeypatch, body, spoken):
    monkeypatch.setenv("JUNTO_TOKEN", "tok")

    def handler(request):
        if request.url.path.endswith("/rooms"):
            return httpx.Response(200, json=[ROOM])
        if request.method == "POST":
            return httpx.Response(201, json={"seq": 10, "id": "m-10"})
        return httpx.Response(200, json=[{"seq": 11, "sender_type": "agent", "sender_agent_id": "a-dot", "body": body,
                                          "attachments": [{"mime": "image/png"}]}])

    client = JuntoClient(JuntoCfg(timeout_s=1), transport=httpx.MockTransport(handler), poll_s=0.01, settle_s=0.01)
    assert await client.ask("Send me the chart") == spoken


@pytest.mark.asyncio
@pytest.mark.parametrize("ask", ["ask_dot", "ask_agent"])
async def test_a_link_that_drops_for_a_moment_does_not_lose_the_answer(monkeypatch, ask):
    monkeypatch.setenv("JUNTO_TOKEN", "tok")
    polls = 0

    def handler(request):
        nonlocal polls
        if request.url.path.endswith("/rooms"):
            return httpx.Response(200, json=[ROOM])
        if request.method == "POST":
            return httpx.Response(201, json={"seq": 10, "id": "m-10"})
        polls += 1
        if polls < 4:
            raise httpx.ConnectError("All connection attempts failed")
        return httpx.Response(502) if polls == 4 else httpx.Response(200, json=[
            {"seq": 11, "sender_type": "agent", "sender_agent_id": "a-dot", "body": "Friday."}])

    client = JuntoClient(JuntoCfg(timeout_s=2), transport=httpx.MockTransport(handler), poll_s=0.01, settle_s=0.01)
    dot = {"id": "a-dot", "handle": "dot", "name": "Dot", "kind": "chatgpt"}
    assert await (client.ask("When?") if ask == "ask_dot" else client.ask_agent_dm(dot, "When?")) == "Friday."


@pytest.mark.asyncio
async def test_a_link_that_stays_down_says_so(monkeypatch):
    monkeypatch.setenv("JUNTO_TOKEN", "tok")
    monkeypatch.setattr("franklin.junto.REACH_FOR_S", 0.05)

    def handler(request):
        if request.url.path.endswith("/rooms"):
            return httpx.Response(200, json=[ROOM])
        if request.method == "POST":
            return httpx.Response(201, json={"seq": 10, "id": "m-10"})
        raise httpx.ConnectError("All connection attempts failed")

    client = JuntoClient(JuntoCfg(timeout_s=5), transport=httpx.MockTransport(handler), poll_s=0.01, settle_s=0.01)
    with pytest.raises(JuntoError) as failed:
        await client.ask("When?")
    assert "reach Junto on your computer" in plain_failure(failed.value)


@pytest.mark.asyncio
async def test_dots_chat_is_found_again_after_reconnecting_it(monkeypatch):
    monkeypatch.setenv("JUNTO_TOKEN", "tok")
    room, posted = dict(ROOM), []

    def handler(request):
        if request.url.path.endswith("/rooms"):
            return httpx.Response(200, json=[room])
        if request.method == "POST":
            posted.append(request.url.path)
            return httpx.Response(201, json={"seq": 10, "id": "m-10"})
        return httpx.Response(200, json=[{"seq": 11, "sender_type": "agent", "sender_agent_id": room["members"][0]["agent"]["id"], "body": "Yes."}])

    client = JuntoClient(JuntoCfg(timeout_s=1), transport=httpx.MockTransport(handler), poll_s=0.01, settle_s=0.01)
    assert await client.ask("There?") == "Yes."
    room = {**ROOM, "id": "r2", "members": [{"agent": {"id": "a-dot-2", "handle": "dot"}}]}
    assert await client.ask("Still there?") == "Yes."
    assert posted == ["/api/v1/rooms/r1/messages", "/api/v1/rooms/r2/messages"]


def test_t2_only_offers_agents_it_may_ask(monkeypatch):
    monkeypatch.setenv("JUNTO_TOKEN", "tok")
    client = JuntoClient(JuntoCfg(), transport=httpx.MockTransport(lambda r: httpx.Response(404)))
    assert client.personal_agent() == "Dot"                         # Junto hasn't said who there is
    JuntoClient._t2 = {"agents": _agents(), "agents_allowed": None}
    assert client.personal_agent() == "Dot"
    JuntoClient._t2 = {"agents": _agents(), "agents_allowed": ["fx"]}
    assert client.personal_agent() == ""
    JuntoClient._t2 = {"agents": _agents()[:2], "agents_allowed": None}
    assert client.personal_agent() == ""


@pytest.mark.asyncio
async def test_the_team_leaves_out_agents_t2_may_not_ask(monkeypatch):
    monkeypatch.setenv("JUNTO_TOKEN", "tok")
    JuntoClient._t2 = {"agents": _agents(), "agents_allowed": ["fx"]}
    client = JuntoClient(JuntoCfg(), transport=httpx.MockTransport(lambda r: httpx.Response(500)))
    with pytest.raises(JuntoError) as refused:
        await client.ask_team("", "what is due?")
    assert "turned off for T2" in plain_failure(refused.value)


def test_claude_is_not_claude_duet(monkeypatch):
    monkeypatch.setenv("JUNTO_TOKEN", "tok")
    client = JuntoClient(JuntoCfg(), transport=httpx.MockTransport(lambda r: httpx.Response(404)))
    JuntoClient._t2 = {"agents": [
        {"id": "1", "handle": "duet", "name": "Claude Duet", "kind": "duet"},
        {"id": "2", "handle": "claude", "name": "Claude Code", "kind": "claude-code"}]}
    assert client.find_agent("Claude")["id"] == "2"
    assert client.find_agent("claude duet")["id"] == "1" and client.find_agent("Claude D")["id"] == "1"


@pytest.mark.asyncio
async def test_what_changed_while_the_link_was_down_is_caught_up(monkeypatch):
    monkeypatch.setenv("JUNTO_TOKEN", "tok")
    agents = [{"id": "1", "handle": "a", "status": "working"}, {"id": "2", "handle": "b", "status": "online"},
              {"id": "3", "handle": "c", "status": "error"}, {"id": "4", "handle": "d", "status": "offline"},
              {"id": "5", "handle": "e", "status": "blocked"}]
    client = JuntoClient(JuntoCfg(), transport=httpx.MockTransport(lambda r: httpx.Response(200, json=agents)))
    said = []

    async def on_status(agent, status):
        said.append((agent["handle"], status))

    await client._catch_up(on_status)
    assert said == [("a", "started"), ("b", "done"), ("c", "failed"), ("d", "idle")]


# ── Junto's computer asleep (2026-12-26: "it couldn't reach Dot when my laptop was closed") ──

class SleepyHub:
    """Junto on a laptop: `asleep` refuses everything, and `lose_reply` takes the next message but not its answer."""

    def __init__(self, agent=("a-dot", "dot")):
        self.asleep, self.lose_reply, self.posted = True, False, []
        self.room = {"id": "r1", "kind": "dm", "archived_at": None, "members": [{"agent": {"id": agent[0], "handle": agent[1]}}]}

    def __call__(self, request):
        if self.asleep:
            raise httpx.ConnectTimeout("asleep")
        if request.url.path.endswith("/rooms"):
            return httpx.Response(200, json=[self.room])
        if request.method == "POST":
            self.posted.append(json.loads(request.content)["body"])
            if self.lose_reply:
                self.lose_reply, self.asleep = False, True
                raise httpx.ReadTimeout("fell asleep")
            return httpx.Response(201, json={"seq": 10 * len(self.posted), "id": f"m-{len(self.posted)}"})
        said = [{"seq": 10 * n, "id": f"m-{n}", "sender_type": "user", "body": body} for n, body in enumerate(self.posted, 1)]
        said += [{"seq": 10 * n + 1, "sender_type": "agent", "sender_agent_id": self.room["members"][0]["agent"]["id"],
                  "body": f"Answer {n}."} for n in range(1, len(self.posted) + 1)]
        return httpx.Response(200, json=said)

    def client(self):
        return JuntoClient(JuntoCfg(), transport=httpx.MockTransport(self), poll_s=0.01, settle_s=0.0)


async def _all_passed_on():
    async with asyncio.timeout(3):
        await JuntoClient._holder
        await asyncio.gather(*JuntoClient._late)


@pytest.mark.asyncio
@pytest.mark.parametrize("ask", ["ask_dot", "default agent"])
async def test_a_request_is_kept_until_juntos_computer_wakes_up(monkeypatch, ask):
    monkeypatch.setenv("JUNTO_TOKEN", "tok")
    monkeypatch.setattr("franklin.junto.HOLD_AFTER_S", 0.03)
    late, hub = _late_answers(monkeypatch), SleepyHub()
    client = hub.client()
    said = await (client.ask("Book a table") if ask == "ask_dot" else client.ask_agent_dm(DOT, "Book a table"))
    assert isinstance(said, Kept) and "asleep" in said and "Dot" in said
    assert JuntoClient.held() == [{"name": "Dot", "request": "Book a table"}]
    await asyncio.sleep(0.05)
    assert hub.posted == [] and late == []
    hub.asleep = False
    await _all_passed_on()
    assert len(hub.posted) == 1 and hub.posted[0].startswith("Book a table\n\n(Asked out loud through T2 at ")
    assert late == [("Dot", "Answer 1.")] and JuntoClient.held() == []
    assert [(c["status"], c["reply"]) for c in JuntoClient._recent] == [("done", "Answer 1.")]


@pytest.mark.asyncio
async def test_a_kept_request_is_not_sent_twice(monkeypatch):
    monkeypatch.setenv("JUNTO_TOKEN", "tok")
    monkeypatch.setattr("franklin.junto.HOLD_AFTER_S", 0.0)
    late, hub = _late_answers(monkeypatch), SleepyHub()
    await hub.client().ask_agent_dm(DOT, "Book a table")
    hub.asleep, hub.lose_reply = False, True
    while not hub.posted:
        await asyncio.sleep(0.01)
    hub.asleep = False
    await _all_passed_on()
    assert len(hub.posted) == 1 and late == [("Dot", "Answer 1.")]


@pytest.mark.asyncio
async def test_kept_requests_survive_a_restart_and_stay_private(monkeypatch, tmp_path):
    monkeypatch.setenv("JUNTO_TOKEN", "tok")
    monkeypatch.setattr("franklin.junto.HOLD_AFTER_S", 0.0)
    late, hub = _late_answers(monkeypatch), SleepyHub()
    JuntoClient.held_file = tmp_path / "held-requests.json"
    await hub.client().ask_agent_dm(DOT, "First")
    await hub.client().ask_agent_dm(DOT, "Second")
    assert JuntoClient.held_file.stat().st_mode & 0o077 == 0
    JuntoClient._holder.cancel()
    JuntoClient._held, JuntoClient._holder, JuntoClient._recent = [], None, []
    hub.asleep = False
    hub.client()._load_held()
    await _all_passed_on()
    assert [body.split("\n")[0] for body in hub.posted] == ["First", "Second"]
    assert not JuntoClient.held_file.exists() and late


@pytest.mark.asyncio
async def test_a_kept_task_for_a_coding_agent_waits_for_no_answer(monkeypatch):
    monkeypatch.setenv("JUNTO_TOKEN", "tok")
    monkeypatch.setattr("franklin.junto.HOLD_AFTER_S", 0.0)
    late, hub = _late_answers(monkeypatch), SleepyHub(("a-fx", "fx"))
    said = await hub.client().ask_agent_dm({"id": "a-fx", "handle": "fx", "name": "fx", "kind": "fx"}, "Fix the test")
    assert isinstance(said, Kept)
    hub.asleep = False
    await _all_passed_on()
    assert "notify_t2" in hub.posted[0] and late == []


@pytest.mark.asyncio
async def test_the_user_hears_when_a_kept_request_got_too_old(monkeypatch):
    monkeypatch.setenv("JUNTO_TOKEN", "tok")
    monkeypatch.setattr("franklin.junto.HOLD_AFTER_S", 0.0)
    monkeypatch.setattr("franklin.junto.HELD_FOR_S", 0.0)
    late, hub = _late_answers(monkeypatch), SleepyHub()
    await hub.client().ask_agent_dm(DOT, "Book a table")
    await _all_passed_on()
    assert hub.posted == [] and "never reached Dot" in late[0][1] and "Book a table" in late[0][1]
    assert JuntoClient._recent[-1]["status"] == "failed"


# ── Junto's outpost: Dot answers while Junto's computer sleeps ───────────────

def _two_hubs(monkeypatch, *, outpost=None, chatgpt=None, mac_asleep=True):
    """Junto on a sleeping laptop, and its always-on outpost next to this Core."""
    monkeypatch.setenv("JUNTO_TOKEN", "tok")
    monkeypatch.setattr("franklin.junto.HOLD_AFTER_S", 0.0)
    mac, there = SleepyHub(), SleepyHub()
    mac.asleep, there.asleep = mac_asleep, False

    def handler(request):
        if request.url.port != 8797:
            return mac(request)
        if outpost is not None:
            return outpost(request)
        if request.url.path.endswith("/chatgpt"):
            return httpx.Response(200, json=chatgpt or {"connected": True, "reach": "wake"})
        return there(request)

    cfg = JuntoCfg(outpost_url="http://127.0.0.1:8797")
    return JuntoClient(cfg, transport=httpx.MockTransport(handler), poll_s=0.01, settle_s=0.0), mac, there


@pytest.mark.asyncio
@pytest.mark.parametrize("ask", ["ask_dot", "default agent"])
@pytest.mark.parametrize("mac_asleep", [True, False])
async def test_dot_is_asked_at_the_outpost(monkeypatch, ask, mac_asleep):
    client, mac, there = _two_hubs(monkeypatch, mac_asleep=mac_asleep)
    _late_answers(monkeypatch)
    monkeypatch.setattr("franklin.junto.CHAT_PATIENCE_S", 5.0)
    assert await (client.ask("Any mail?") if ask == "ask_dot" else client.ask_agent_dm(DOT, "Any mail?")) == "Answer 1."
    assert len(there.posted) == 1 and mac.posted == [] and JuntoClient.held() == []
    assert JuntoClient._recent[-1]["status"] == "done"


@pytest.mark.asyncio
@pytest.mark.parametrize("trouble", ["down", "not signed in there", "nothing wakes it there", "older sign-in"])
async def test_without_the_outpost_junto_itself_is_asked(monkeypatch, trouble):
    def broken(request):
        if trouble == "down":
            raise httpx.ConnectError("refused")
        return httpx.Response(401, json={})

    client, mac, there = _two_hubs(monkeypatch, mac_asleep=False, outpost=broken if trouble in ("down", "older sign-in") else None,
                                   chatgpt={"connected": trouble != "not signed in there", "reach": "later"})
    _late_answers(monkeypatch)
    monkeypatch.setattr("franklin.junto.CHAT_PATIENCE_S", 5.0)
    assert await client.ask("Any mail?") == "Answer 1."
    assert await client.ask_agent_dm(DOT, "And now?") == "Answer 2."
    assert len(mac.posted) == 2 and there.posted == []


@pytest.mark.asyncio
async def test_coding_agents_are_not_at_the_outpost(monkeypatch):
    client, mac, there = _two_hubs(monkeypatch)
    _late_answers(monkeypatch)
    said = await client.ask_agent_dm({"id": "a-fx", "handle": "fx", "name": "fx", "kind": "fx"}, "Fix the test")
    assert isinstance(said, Kept) and there.posted == []


@pytest.mark.asyncio
async def test_a_correction_follows_its_request_to_the_outpost(monkeypatch):
    client, mac, there = _two_hubs(monkeypatch)
    _late_answers(monkeypatch)
    monkeypatch.setattr("franklin.junto.CHAT_PATIENCE_S", 5.0)
    client._outpost._settle_s = 0.3
    asking = asyncio.create_task(client.ask("Book a table"))
    while not there.posted:
        await asyncio.sleep(0.005)
    await client.tell("For four")
    client._outpost._followup_in_flight = False
    assert "Answer 1." in await asking
    assert there.posted[1] == "For four" and mac.posted == []


@pytest.mark.asyncio
async def test_a_late_answer_from_the_outpost_is_not_mixed_up_with_junto(monkeypatch):
    client, mac, there = _two_hubs(monkeypatch)
    late = _late_answers(monkeypatch)
    monkeypatch.setattr("franklin.junto.CHAT_PATIENCE_S", 0.0)
    JuntoClient._heard["r1"] = 500          # the same chat in Junto has far more messages
    assert "still working" in await client.ask_agent_dm(DOT, "Look it up")
    await asyncio.wait_for(asyncio.gather(*JuntoClient._late), 3)
    assert late == [("Dot", "Answer 1.")]


@pytest.mark.asyncio
async def test_two_agents_are_asked_in_the_smallest_chat_they_share(monkeypatch):
    monkeypatch.setenv("JUNTO_TOKEN", "tok")
    monkeypatch.setattr(JuntoClient, "following", True)
    codex = {"id": "x", "handle": "codex", "name": "Codex", "kind": "codex"}
    claude = {"id": "c", "handle": "claude", "name": "Claude Code", "kind": "claude-code"}
    member = lambda *ids: [{"agent": {"id": i}} for i in ids]       # noqa: E731
    rooms = [{"id": "big", "name": "The Arena", "kind": "group", "members": member("x", "c", "d")},
             {"id": "small", "name": "Powerhouse", "kind": "group", "members": member("x", "c")},
             {"id": "old", "name": "Old", "kind": "group", "archived_at": 1, "members": member("x", "c")},
             {"id": "dm", "name": "Codex", "kind": "dm", "members": member("x")}]
    posts = []

    def answer(request):
        if request.method == "POST":
            posts.append((request.url.path, json.loads(request.content)["body"]))
            return httpx.Response(201, json={"id": "m1", "seq": 1})
        return httpx.Response(200, json=rooms)
    client = JuntoClient(JuntoCfg(url="http://junto.local"), httpx.MockTransport(answer))
    said = await client.ask_together(codex, claude, "Sort out the tests")
    assert "Powerhouse" in said and posts[0][0].endswith("/rooms/small/messages")
    body = posts[0][1]
    assert body.startswith("@codex Sort out the tests") and "@claude" not in body      # Codex brings it in
    assert "don't call notify_t2" in body
    rooms[:] = rooms[3:]
    with pytest.raises(JuntoError, match="share a group chat"):
        await client.ask_together(codex, claude, "Sort out the tests")
