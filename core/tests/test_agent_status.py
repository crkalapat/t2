"""Agents show on T2's lights when they start and finish work, whoever gave them the work."""
from __future__ import annotations

import asyncio
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
from websockets.asyncio.client import connect
from websockets.asyncio.server import serve

from franklin import junto, notify_mcp, server
from franklin.board import AgentBoard, HOOK_MAX_S, VOICE_MAX_S
from franklin.config import CoreConfig
from franklin.junto import JuntoClient
from test_server_regressions import FakeWS, ImmediateConfirmer, dispose, make_session

CORE = Path(__file__).resolve().parent.parent
T2 = {
    "agents": [
        {"id": "a1", "handle": "claude", "name": "Claude Code", "kind": "claude-code"},
        {"id": "a2", "handle": "codex", "name": "Codex", "kind": "codex"},
        {"id": "a3", "handle": "dot", "name": "Dot", "kind": "dot"},
    ],
    "light_strips": [{"slot": 1, "handle": "claude", "name": "Claude Code", "color": "#B95700"}],
}


@pytest.fixture(autouse=True)
def _junto(monkeypatch):
    monkeypatch.setattr(JuntoClient, "_t2", json.loads(json.dumps(T2)))
    monkeypatch.setattr(JuntoClient, "_reporter", None)
    monkeypatch.setattr(server, "MIN_SPIN_S", 0.0)


class Clock:
    now = 1000.0

    def __call__(self) -> float:
        return self.now


# ── The board: what counts as working ────────────────────────────────────────

def test_an_agent_works_until_its_last_task_ends():
    clock = Clock()
    board = AgentBoard(clock)
    assert board.start("claude", "Claude Code", "hook:a").status == "started"
    board.start("claude", "Claude Code", "junto:a1")
    clock.now += 30
    assert board.finish("claude", "Claude Code", "junto:a1") is None       # its hooks haven't finished
    clock.now += 5
    done = board.finish("claude", "Claude Code", "hook:a", where="t2")
    assert (done.status, done.elapsed, done.where, done.still_working) == ("done", 35, "t2", False)
    assert board.working() == []


def test_a_message_and_the_hook_behind_it_announce_one_finish():
    board = AgentBoard(Clock())
    board.start("claude", "Claude Code", "hook:a")
    said = board.finish("claude", "Claude Code", "mcp:x", message="tests pass", auto=False)
    assert said.message == "tests pass" and not said.still_working
    assert board.finish("claude", "Claude Code", "hook:a") is None


def test_a_message_from_one_of_two_sessions_leaves_the_agent_working():
    board = AgentBoard(Clock())
    board.start("claude", "Claude Code", "hook:a")
    board.start("claude", "Claude Code", "hook:b")
    assert board.finish("claude", "Claude Code", "mcp:x", message="one down", auto=False).still_working
    assert board.working() == [("claude", "Claude Code")]


def test_a_forgotten_voice_or_mcp_task_ends_with_the_run():
    board = AgentBoard(Clock())
    board.start("claude", "Claude Code", "voice")
    board.start("claude", "Claude Code", "mcp:x")
    board.start("claude", "Claude Code", "junto:a1")
    done = board.finish("claude", "Claude Code", "junto:a1")
    assert done.status == "done" and not done.auto         # asked for out loud, so T2 chimes
    assert board.working() == []


def test_a_run_seen_by_junto_and_hooks_is_announced_once():
    board = AgentBoard(Clock())
    for task in ("voice", "junto:a1", "hook:a"):
        board.start("claude", "Claude Code", task)
    assert not board.finish("claude", "Claude Code", "mcp:x", message="ok", auto=False).still_working
    assert board.finish("claude", "Claude Code", "hook:a") is None
    assert board.finish("claude", "Claude Code", "junto:a1") is None


def test_late_start_interruption_expiry_and_junto_going_away():
    clock = Clock()
    board = AgentBoard(clock)
    assert board.finish("codex", "Codex", "hook:q", at=2000).status == "done"
    assert board.start("codex", "Codex", "hook:q", at=1900) is None        # sent first, arrived last
    assert board.start("codex", "Codex", "hook:q", at=2100).status == "started"
    assert board.stop("codex", "Codex", "hook:q").status == "idle"
    assert board.stop("codex", "Codex", "hook:q") is None
    assert board.finish("dot", "Dot", "junto:a3") is None                  # was never seen working

    board.start("fx", "fx", "voice")
    board.start("codex", "Codex", "hook:q")
    board.start("dot", "Dot", "junto:a3")
    clock.now += VOICE_MAX_S
    assert [c.key for c in board.expire()] == ["fx"]
    clock.now += HOOK_MAX_S
    assert [c.key for c in board.expire()] == ["codex"]
    assert [c.key for c in board.drop_junto()] == ["dot"]


def test_reports_about_one_agent_share_a_key():
    assert JuntoClient.identify("Claude Code") == ("claude", "Claude Code")
    assert JuntoClient.identify("claude-code") == ("claude", "Claude Code")
    assert JuntoClient.identify("codex-mcp-client") == ("codex", "Codex")
    assert JuntoClient.identify("Backup script") == ("backup script", "Backup script")
    assert not JuntoClient.knows("Backup script") and not JuntoClient.knows("d")


# ── What T2 shows ────────────────────────────────────────────────────────────

def strip_states(session, slot=1):
    return [m["state"] for m in session.ws.json_sent("strip_state") if m["slot"] == slot]


def ring_states(session):
    return [m["state"] for m in session.ws.json_sent("task")]


async def eventually(check, timeout=5.0):
    async with asyncio.timeout(timeout):
        while not check():
            await asyncio.sleep(0.02)


@pytest.mark.asyncio
async def test_assigned_agent_uses_only_its_side():
    session, board = make_session(), AgentBoard()
    await session.show_agent_change(board.start("claude", "Claude Code", "hook:a"))
    change = board.finish("claude", "Claude Code", "hook:a", where="t2")
    change.elapsed = 60.0
    await session.show_agent_change(change)
    await eventually(lambda: strip_states(session) == ["working", "done"])
    assert ring_states(session) == []
    assert session.ws.json_sent("sound") == []             # lights only: the user didn't ask T2
    assert session._held_results == ["Claude Code is done in t2."]

    # The next task replaces the green glow and its note
    await session.show_agent_change(board.start("claude", "Claude Code", "hook:a"))
    assert strip_states(session)[-1] == "working" and session._held_results == []
    await session.show_agent_change(board.stop("claude", "Claude Code", "hook:a"))
    assert strip_states(session)[-1] == "idle"
    await dispose(session)


@pytest.mark.asyncio
async def test_quick_task_glows_briefly_without_a_chime(monkeypatch):
    monkeypatch.setattr(server, "QUICK_DONE_S", 0.1)
    session, board = make_session(), AgentBoard()
    for key, states in (("claude", strip_states), ("codex", ring_states)):
        await session.show_agent_change(board.start(key, key, "hook:a"))
        await session.show_agent_change(board.finish(key, key, "hook:a"))
        rest = "idle" if key == "claude" else "none"
        await eventually(lambda: states(session)[-1] == rest)
        assert states(session) == [states(session)[0], "done" if key == "claude" else "ready", rest]
    assert session.ws.json_sent("sound") == [] and session._held_results == []
    await dispose(session)


@pytest.mark.asyncio
async def test_unassigned_agents_share_the_ring():
    session, board = make_session(), AgentBoard()
    await session.show_agent_change(board.start("codex", "Codex", "hook:a"))
    await session.show_agent_change(board.start("dot", "Dot", "junto:a3"))
    change = board.finish("codex", "Codex", "hook:a")
    change.elapsed = 60.0
    await session.show_agent_change(change)
    await eventually(lambda: "codex" in session._finished)
    assert ring_states(session)[-1] == "waiting"           # Dot is still going
    await session.show_agent_change(board.stop("dot", "Dot", "junto:a3"))
    assert ring_states(session)[-1] == "ready"             # Codex's finish is still unheard
    await session.handle_json({"type": "read_held"})
    await eventually(lambda: ring_states(session)[-1] == "none")
    await dispose(session)


@pytest.mark.asyncio
async def test_starting_work_never_disturbs_a_conversation():
    session, board = make_session(), AgentBoard()
    session._provider, session._state = object(), "listening"
    await session.show_agent_change(board.start("claude", "Claude Code", "hook:a"))
    await session.show_agent_change(board.start("codex", "Codex", "hook:b"))
    assert session.ws.json_sent("state") == [] and session.ws.json_sent("sound") == []
    session._provider = None
    await dispose(session)


@pytest.mark.asyncio
async def test_reconnecting_t2_gets_its_lights_and_updates_back(monkeypatch):
    board = AgentBoard()
    monkeypatch.setattr(server.T2DeviceSession, "board", board)
    first = make_session()
    await first.show_agent_change(board.start("claude", "Claude Code", "hook:a"))
    await first.notify_agent("done", "Codex", "fixed it")
    await eventually(lambda: ring_states(first)[-1:] == ["ready"])
    first._leave_on_board()
    await dispose(first)

    second = make_session()
    await second.handle_json({"type": "hello", "mode": "duplex", "volume": 60})
    assert strip_states(second)[-1] == "working" and ring_states(second)[-1] == "ready"
    assert second._held_results == ["Codex is done: fixed it."]
    assert board.held is None
    await dispose(second)


@pytest.mark.asyncio
async def test_t2_back_from_usb_drops_glows_it_showed_there(monkeypatch):
    board = AgentBoard()
    monkeypatch.setattr(server.T2DeviceSession, "board", board)
    session = make_session()
    hello = {"type": "hello", "mode": "duplex", "volume": 60}
    await session.handle_json(hello)
    await session.show_agent_change(board.start("claude", "Claude Code", "hook:a"))
    change = board.finish("claude", "Claude Code", "hook:a")
    change.elapsed = 60.0
    await session.show_agent_change(change)
    await session.notify_agent("done", "Codex", "fixed it")
    await eventually(lambda: strip_states(session)[-1] == "done" and "codex" in session._finished)
    sent = len(session.ws.sent)
    await session.handle_json(hello)
    again = [json.loads(m) for m in session.ws.sent[sent:]]
    assert not [m for m in again if m["type"] == "strip_state"]             # already seen over USB
    assert [m["state"] for m in again if m["type"] == "task"] == ["ready"]  # a message still waits
    assert session._held_results == ["Codex is done: fixed it."]
    await dispose(session)


# ── The agent's side ─────────────────────────────────────────────────────────

def test_hook_events_become_statuses():
    def report(**event):
        return notify_mcp.hook_report({"session_id": "s1", "cwd": "/work/t2", **event}, "Claude Code")

    started = report(hook_event_name="UserPromptSubmit", prompt="Fix it")
    assert started == {"status": "started", "source": "Claude Code", "task": "hook:s1", "detail": "Fix it."}
    done = report(hook_event_name="Stop", last_assistant_message="Fixed.")
    assert done == {"status": "done", "source": "Claude Code", "task": "hook:s1", "where": "t2", "detail": "Fixed."}
    assert report(hook_event_name="StopFailure", error="rate_limit")["message"] == "rate limit"
    assert report(hook_event_name="Interrupt")["status"] == "idle"
    assert report(hook_event_name="PreToolUse") is None
    assert report(hook_event_name="Stop", agent_id="sub") is None
    assert report(hook_event_name="Stop", background_tasks=[{"type": "subagent", "status": "running"}]) is None
    assert report(hook_event_name="Stop", background_tasks=[{"type": "shell", "status": "running"}])["status"] == "done"


@pytest.mark.parametrize("fmt,name", [("claude-hooks", "Claude Code"), ("codex-hooks", "Codex")])
def test_printed_hooks_run_from_a_path_with_spaces(capsys, fmt, name):
    import shlex
    notify_mcp.print_config(fmt)
    hooks = json.loads(capsys.readouterr().out)["hooks"]
    assert {"UserPromptSubmit", "Stop", "Interrupt"} <= set(hooks)
    command = hooks["Stop"][0]["hooks"][0]["command"]
    assert shlex.split(command) == [str(CORE / "t2-notify-mcp"), "--hook", name]


def test_mcp_offers_both_tools_and_reports_status(monkeypatch):
    sent = []
    monkeypatch.setattr(notify_mcp, "send_status", lambda *a, **k: sent.append(a) or {"ok": True, "delivered": 1})
    listed = notify_mcp._handle({"id": 1, "method": "tools/list"})["result"]["tools"]
    assert [t["name"] for t in listed] == ["notify_t2", "update_t2_status"]
    reply = notify_mcp._handle({"id": 2, "method": "tools/call", "params": {
        "name": "update_t2_status", "arguments": {"status": "started", "source": "Codex"}}})
    assert not reply["result"]["isError"]
    assert sent[0][:2] == ("started", "Codex") and sent[0][2].startswith("mcp:")
    notify_mcp._open_source = None


# ── End to end: the real server, a stand-in T2 and Junto, and the real hook command ──

@pytest.mark.asyncio
async def test_hooks_and_junto_light_a_connected_t2(monkeypatch, unused_tcp_port_factory):
    core_port, hub_port = unused_tcp_port_factory(), unused_tcp_port_factory()
    monkeypatch.setenv("T2_STATUS_TEST_CORE", "core-token")
    monkeypatch.setenv("T2_STATUS_TEST_JUNTO", "junto-token")
    monkeypatch.setattr(junto, "STATUS_SETTLE_S", 0.1)
    hub: list = []

    async def fake_hub(ws):
        assert ws.request.path == "/api/v1/ws"
        assert ws.request.headers["Authorization"] == "Bearer junto-token"
        hub.append(ws)
        await ws.wait_closed()

    async def no_poll(self):
        return None

    monkeypatch.setattr(JuntoClient, "_refresh_settings_once", no_poll)
    monkeypatch.setattr(JuntoClient, "report", no_poll)
    cfg = CoreConfig(host="127.0.0.1", port=core_port, token_env="T2_STATUS_TEST_CORE")
    cfg.junto.url, cfg.junto.token_env = f"http://127.0.0.1:{hub_port}", "T2_STATUS_TEST_JUNTO"
    env = dict(os.environ, T2_NOTIFY_URL=f"ws://127.0.0.1:9,ws://127.0.0.1:{core_port}",
               T2_NOTIFY_TOKEN="core-token")

    async def hook(event: str) -> None:
        proc = await asyncio.create_subprocess_exec(
            sys.executable, "-m", "franklin.notify_mcp", "--hook", "Claude Code", cwd=CORE, env=env,
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        out, err = await proc.communicate(json.dumps(
            {"hook_event_name": event, "session_id": "s1", "cwd": "/work/t2"}).encode())
        assert (proc.returncode, out, err) == (0, b"", b"")

    async def junto_says(status: str, detail: str = "") -> None:
        await hub[0].send(json.dumps({"t": "agent.status", "agentId": "a2", "status": status, "detail": detail}))

    got: list[dict] = []
    async with serve(fake_hub, "127.0.0.1", hub_port):
        running = asyncio.create_task(server.run_server(cfg, wake_confirmer=ImmediateConfirmer(ready=False)))
        try:
            await eventually(lambda: hub)
            async with connect(f"ws://127.0.0.1:{core_port}/",
                               additional_headers={"Authorization": "Bearer core-token"}) as t2:
                async def listen():
                    async for raw in t2:
                        got.append(json.loads(raw))

                listener = asyncio.create_task(listen())
                await t2.send(json.dumps({"type": "hello", "mode": "duplex", "volume": 60}))
                await eventually(lambda: any(m["type"] == "strips" for m in got))
                got.clear()

                await hook("UserPromptSubmit")
                await eventually(lambda: got)
                await hook("Stop")
                await eventually(lambda: len(got) >= 2)
                assert got == [{"type": "strip_state", "slot": 1, "state": "working"},
                               {"type": "strip_state", "slot": 1, "state": "done"}]
                got.clear()

                await junto_says("working", "Reading files")
                await junto_says("working", "Editing")
                await eventually(lambda: got)
                await junto_says("online")          # its next run follows at once: not finished
                await junto_says("working")
                await asyncio.sleep(0.3)
                assert [m["state"] for m in got] == ["waiting"]
                await junto_says("blocked", "Waiting for approval")
                await junto_says("online", "Ready")
                await eventually(lambda: len(got) >= 2)
                assert got[1]["state"] == "ready"
                listener.cancel()
        finally:
            running.cancel()
            await asyncio.gather(running, return_exceptions=True)


@pytest.mark.asyncio
async def test_t2_says_codex_is_done_though_codex_never_did(monkeypatch):
    """Codex's approval settings blocked notify_t2, so nothing but Junto said that it was done (2026-12-27)."""
    board = AgentBoard()
    ws = FakeWS()
    session = make_session(ws)
    monkeypatch.setattr(type(session), "board", board)
    monkeypatch.setattr(server, "MIN_SPIN_S", 0.0)
    try:
        await session._agent_started("codex")
        assert board.start("codex", "Codex", "junto:a3")
        change = board.finish("codex", "Codex", "junto:a3")
        assert change and change.status == "done" and not change.auto
        await session.show_agent_change(change)
        sent = lambda: [json.loads(m) for m in ws.sent if isinstance(m, str)]       # noqa: E731
        await eventually(lambda: {"type": "sound", "id": "done", "unasked": True} in sent())
    finally:
        await dispose(session)
