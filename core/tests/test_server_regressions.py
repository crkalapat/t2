"""Focused regressions for Franklin Link session lifecycle and input handling."""

from __future__ import annotations

import asyncio
import json
import threading
import time
import wave
from types import SimpleNamespace

import pytest

from franklin import awake, server as server_module
from franklin.config import CoreConfig, DuplexCfg
from franklin.duplex import DuplexEvent
from franklin.server import T2DeviceSession, run_server
from franklin.skills import SkillResult


class FakeWS:
    def __init__(self, incoming: list[str | bytes] | None = None):
        self.sent: list[str | bytes] = []
        self._q: asyncio.Queue[str | bytes | None] = asyncio.Queue()
        for item in incoming or []:
            self._q.put_nowait(item)

    async def send(self, item: str | bytes) -> None:
        self.sent.append(item)

    def push(self, item: str | bytes) -> None:
        self._q.put_nowait(item)

    async def close(self) -> None:
        self._q.put_nowait(None)

    def __aiter__(self):
        return self

    async def __anext__(self):
        item = await self._q.get()
        if item is None:
            raise StopAsyncIteration
        return item

    def json_sent(self, message_type: str) -> list[dict]:
        return [
            obj for raw in self.sent if isinstance(raw, str)
            if (obj := json.loads(raw)).get("type") == message_type
        ]


class FakeAgent:
    def __init__(self):
        self.reset_calls = 0

    def reset_session(self) -> None:
        self.reset_calls += 1


class FailingAgent(FakeAgent):
    async def ask(self, *args, **kwargs):
        raise RuntimeError("agent backend down")


class TranscribingSpeech:
    async def transcribe(self, pcm: bytes, wake_name: str = "") -> str:
        return "do the thing"

    async def synthesize_stream(self, text: str):
        yield b"\x00\x00" * 160


class FakeSkills:
    def __init__(self):
        self.started = False
        self.stopped = False

    def start(self) -> None:
        self.started = True

    def stop(self) -> None:
        self.stopped = True

    async def try_match_text(self, text: str, current_volume: int = 60) -> SkillResult:
        return SkillResult(False)

    def set_volume(self, pct: int) -> SkillResult:
        return SkillResult(
            True, reply=f"Volume {pct}", device_cmds=[{"type": "set_volume", "pct": pct}]
        )


class FakeSpeech:
    async def synthesize_stream(self, text: str):
        if False:
            yield b""


class FakeProvider:
    def __init__(self, connect_started: asyncio.Event | None = None):
        self.connect_started = connect_started
        self.connect_release = asyncio.Event()
        self.closed = asyncio.Event()
        self.close_reasons: list[str] = []
        self.audio: list[bytes] = []
        self.tool_results: list[tuple[str, str, str]] = []
        self._events: asyncio.Queue[DuplexEvent | None] = asyncio.Queue()

    async def connect(self, ctx) -> None:
        if self.connect_started is not None:
            self.connect_started.set()
            await self.connect_release.wait()

    async def events(self):
        while True:
            ev = await self._events.get()
            if ev is None:
                return
            yield ev

    async def send_audio(self, pcm: bytes) -> None:
        self.audio.append(pcm)

    async def send_tool_result(self, call_id: str, tool_name: str, text: str) -> None:
        self.tool_results.append((call_id, tool_name, text))

    async def send_progress(self, call_id: str, text: str) -> None:
        return

    async def send_tool_update(self, call_id: str, tool_name: str, text: str) -> bool:
        return False

    async def interrupt(self) -> None:
        return

    async def close(self, reason: str = "client_close") -> None:
        self.close_reasons.append(reason)
        self.closed.set()
        self._events.put_nowait(None)


class BlockingConfirmer:
    ready = True

    def __init__(self, *, raises: bool = False):
        self.entered = threading.Event()
        self.release = threading.Event()
        self.raises = raises

    def verify(self, preroll: bytes, barge_in: bool):
        self.entered.set()
        assert self.release.wait(timeout=2)
        if self.raises:
            raise RuntimeError("verifier exploded")
        return SimpleNamespace(accepted=True)


class ImmediateConfirmer:
    def __init__(self, ready: bool = True, *, raises: bool = False):
        self.ready = ready
        self.raises = raises

    def verify(self, preroll: bytes, barge_in: bool):
        if self.raises:
            raise RuntimeError("verifier exploded")
        return SimpleNamespace(accepted=True)


def make_session(
    ws: FakeWS | None = None,
    *,
    mode: str = "classic",
    wake_confirmer=None,
    providers: list[FakeProvider] | None = None,
    agent=None,
    speech=None,
    transport_kind: str = "wifi",
) -> T2DeviceSession:
    cfg = CoreConfig(voice_mode=mode, duplex=DuplexCfg(linger_s=60, standby_s=30))
    provider_iter = iter(providers or [])

    def duplex_factory():
        return next(provider_iter)

    return T2DeviceSession(
        ws or FakeWS(), cfg, agent=agent or FakeAgent(), skills=FakeSkills(),
        speech=speech or FakeSpeech(), duplex_factory=duplex_factory,
        wake_confirmer=wake_confirmer, transport_kind=transport_kind,
    )


async def eventually(predicate) -> None:
    async with asyncio.timeout(1):
        while not predicate():
            await asyncio.sleep(0)


async def sleeper(started: asyncio.Event | None = None) -> None:
    if started is not None:
        started.set()
    await asyncio.Event().wait()


async def dispose(session: T2DeviceSession) -> None:
    session._invalidate_pending_wake()
    tasks = session._cancel_classic_tasks()
    for task in session._active_jobs.values():
        task.cancel()
    session._active_jobs.clear()
    for attr in ("_pending_wake_timer", "_pending_wake_finalize_task", "_provider_task", "_linger_task", "_standby_task", "_task_clear_task"):
        task = getattr(session, attr)
        if task is not None:
            task.cancel()
            tasks.append(task)
    await session._close_duplex("test_cleanup", enter_standby=False)
    await asyncio.gather(*tasks, return_exceptions=True)


UNCERTAIN_WAKE = {"type": "wake", "source": "voice", "follow_up": False, "preroll_ms": 300}
PREROLL_300MS = b"\x01\x00" * 4800


@pytest.mark.asyncio
@pytest.mark.parametrize("cancel_all", [False, True])
async def test_stop_and_cancel_all_cancel_classic_turn(cancel_all: bool):
    session = make_session()
    started = asyncio.Event()
    task = asyncio.create_task(sleeper(started))
    session._classic_turn_task = task
    await started.wait()

    await session.handle_json({"type": "stop", "cancel_all": cancel_all})
    await asyncio.gather(task, return_exceptions=True)

    assert task.cancelled()
    assert session._classic_turn_task is None
    assert not session._classic_listening


@pytest.mark.asyncio
async def test_new_wake_cancels_previous_classic_turn():
    session = make_session()
    started = asyncio.Event()
    task = asyncio.create_task(sleeper(started))
    session._classic_turn_task = task
    await started.wait()

    await session.handle_json({"type": "wake", "source": "button", "preroll_ms": 0})
    await asyncio.gather(task, return_exceptions=True)

    assert task.cancelled()
    assert session._classic_listening
    assert len(session.ws.json_sent("wake_accept")) == 1


@pytest.mark.asyncio
async def test_beginning_turn_cancels_old_silence_task():
    session = make_session()
    started = asyncio.Event()
    task = asyncio.create_task(sleeper(started))
    session._classic_silence_task = task
    await started.wait()

    await session._begin_confirmed_turn(follow_up=False)
    await asyncio.gather(task, return_exceptions=True)

    assert task.cancelled()
    assert session._classic_silence_task is not task        # the new turn has its own


@pytest.mark.asyncio
@pytest.mark.parametrize("invalidator", ["stop", "new_wake"])
async def test_pending_verification_is_invalidated_by_stop_or_new_wake(invalidator: str):
    confirmer = BlockingConfirmer()
    session = make_session(wake_confirmer=confirmer)
    factory_calls = 0

    def factory():
        nonlocal factory_calls
        factory_calls += 1
        return FakeProvider()

    session._duplex_factory = factory
    await session.handle_json(UNCERTAIN_WAKE)
    await session.handle_audio(PREROLL_300MS)
    finalize_task = session._pending_wake_finalize_task
    assert finalize_task is not None
    await eventually(confirmer.entered.is_set)

    if invalidator == "stop":
        await session.handle_json({"type": "stop"})
        expected_accepts = 0
    else:
        await session.handle_json({"type": "wake", "source": "button", "preroll_ms": 0})
        expected_accepts = 1
    confirmer.release.set()
    await asyncio.gather(finalize_task, return_exceptions=True)
    await dispose(session)

    assert factory_calls == 0
    assert len(session.ws.json_sent("wake_accept")) == expected_accepts
    assert not session._pending_wake_active
    assert not session._pending_wake_buf


@pytest.mark.asyncio
@pytest.mark.parametrize("invalidator", ["stop", "new_wake"])
async def test_connect_in_progress_cannot_survive_stop_or_new_wake(invalidator: str):
    connecting = asyncio.Event()
    provider = FakeProvider(connect_started=connecting)
    session = make_session(mode="duplex", wake_confirmer=ImmediateConfirmer(), providers=[provider])
    await session.handle_json(UNCERTAIN_WAKE)
    await session.handle_audio(PREROLL_300MS)
    finalize_task = session._pending_wake_finalize_task
    await connecting.wait()

    if invalidator == "stop":
        await session.handle_json({"type": "stop"})
    else:
        await session.handle_json(UNCERTAIN_WAKE)
    await asyncio.gather(finalize_task, return_exceptions=True)

    assert finalize_task.cancelled()
    assert provider.closed.is_set()
    assert session._provider is None
    assert session._provider_task is None
    await dispose(session)


@pytest.mark.asyncio
async def test_disconnect_interrupts_pending_provider_connect_and_cleans_up():
    connecting = asyncio.Event()
    provider = FakeProvider(connect_started=connecting)
    ws = FakeWS([json.dumps(UNCERTAIN_WAKE), PREROLL_300MS])
    session = make_session(ws, mode="duplex", wake_confirmer=ImmediateConfirmer(), providers=[provider])
    run_task = asyncio.create_task(session.run())
    await connecting.wait()

    await ws.close()
    await asyncio.wait_for(run_task, timeout=1)

    assert provider.closed.is_set()
    assert session._provider is None
    assert session._pending_wake_finalize_task is None
    assert session._provider_task is None
    assert session._linger_task is None
    assert session.skills.stopped


@pytest.mark.asyncio
@pytest.mark.parametrize("confirmer", [None, ImmediateConfirmer(ready=False)])
async def test_uncertain_voice_wake_rejected_without_ready_verifier(confirmer):
    session = make_session(mode="duplex", wake_confirmer=confirmer)

    await session.handle_json(UNCERTAIN_WAKE)

    assert len(session.ws.json_sent("wake_reject")) == 1
    assert session.ws.json_sent("wake_accept") == []
    assert session._provider is None
    assert session._pending_wake_timer is None
    assert not session._classic_listening


@pytest.mark.asyncio
async def test_verifier_exception_rejects_wake_without_ending_session():
    ws = FakeWS([json.dumps(UNCERTAIN_WAKE), PREROLL_300MS])
    session = make_session(ws, wake_confirmer=ImmediateConfirmer(raises=True))
    run_task = asyncio.create_task(session.run())
    await eventually(lambda: bool(ws.json_sent("wake_reject")))

    ws.push(json.dumps({"type": "volume", "pct": 42}))
    await eventually(lambda: session.volume_pct == 42)
    await ws.close()
    await asyncio.wait_for(run_task, timeout=1)

    assert ws.json_sent("wake_accept") == []
    assert len(ws.json_sent("wake_reject")) == 1
    assert session.volume_pct == 42
    assert session.skills.started and session.skills.stopped


@pytest.mark.asyncio
async def test_missing_call_id_uses_same_job_registration_and_cleanup_key():
    provider = FakeProvider()
    session = make_session(mode="duplex")
    session._provider = provider

    await session._handle_duplex_event(
        provider,
        DuplexEvent(kind="tool_call", call_id="", tool_name="set_volume", tool_args={"pct": 33}),
        speaking_ref=[False],
    )
    assert len(session._active_jobs) == 1
    key, task = next(iter(session._active_jobs.items()))
    assert key.startswith("tool-")
    await task

    assert session._active_jobs == {}
    assert provider.tool_results == [("", "set_volume", "Volume 33")]
    await dispose(session)


@pytest.mark.asyncio
async def test_concurrent_wifi_scans_are_serialized_and_match_their_responses():
    session = make_session()

    first = asyncio.create_task(session.request_wifi_scan(timeout_s=0.05))
    await eventually(lambda: len(session.ws.json_sent("wifi_scan")) == 1)
    second = asyncio.create_task(session.request_wifi_scan(timeout_s=1))
    await asyncio.sleep(0)
    assert len(session.ws.json_sent("wifi_scan")) == 1

    await session.handle_json({"type": "wifi_scan_result", "data": {"networks": [{"ssid": "first"}]}})
    assert await first == [{"ssid": "first"}]
    await eventually(lambda: len(session.ws.json_sent("wifi_scan")) == 2)
    await session.handle_json({"type": "wifi_scan_result", "data": {"networks": [{"ssid": "second"}]}})

    assert await second == [{"ssid": "second"}]
    assert session._scan_fut is None


@pytest.mark.asyncio
async def test_concurrent_config_updates_are_serialized_and_match_their_responses():
    session = make_session()

    first = asyncio.create_task(session.push_config_update({"wifi_ssid": "first"}, timeout_s=0.05))
    await eventually(lambda: len(session.ws.json_sent("config_update")) == 1)
    second = asyncio.create_task(session.push_config_update({"wifi_ssid": "second"}, timeout_s=1))
    await asyncio.sleep(0)
    assert len(session.ws.json_sent("config_update")) == 1

    await session.handle_json({"type": "config_saved", "ok": True})
    assert await first is True
    await eventually(lambda: len(session.ws.json_sent("config_update")) == 2)
    await session.handle_json({"type": "config_saved", "ok": False})

    assert await second is False
    assert session._cfg_fut is None


@pytest.mark.asyncio
async def test_a_voice_mode_saved_on_t2_counts_from_the_next_conversation():
    """T2 only says its mode when it connects, so choosing one in Junto did nothing until then."""
    session = make_session()
    session.cfg.voice_mode = session.mode = "duplex"
    for mode, saved, expected in (("classic", False, "duplex"), ("classic", True, "classic"), ("duplex", True, "duplex")):
        change = asyncio.create_task(session.push_config_update({"mode": mode}, timeout_s=1))
        await eventually(lambda: session._cfg_fut is not None)
        await session.handle_json({"type": "config_saved", "ok": saved})
        assert await change is saved
        assert session.mode == expected


@pytest.mark.asyncio
async def test_nonobjects_malformed_json_and_bad_fields_do_not_disconnect(caplog):
    inputs: list[str | bytes] = [
        "[]", "42", '"valid JSON string"', "{bad json",
        json.dumps({"type": "volume", "pct": "not-a-number"}),
        json.dumps({"type": "wake", "preroll_ms": None}),
        json.dumps({"type": "hello", "volume": []}),
        json.dumps({"type": "wifi_scan_result", "data": []}),
        json.dumps({"type": "hello", "mode": "classic", "volume": 71}),
        json.dumps({"type": "volume", "pct": 73}),
    ]
    ws = FakeWS(inputs)
    await ws.close()
    session = make_session(ws)

    with caplog.at_level("WARNING", logger="franklin.server"):
        await asyncio.wait_for(session.run(), timeout=1)

    assert session.volume_pct == 73
    assert len(ws.json_sent("state")) >= 1
    assert session.skills.started and session.skills.stopped
    assert "non-object JSON" in caplog.text
    assert "Ignoring invalid" in caplog.text


@pytest.mark.asyncio
async def test_disconnect_cancels_and_awaits_every_owned_task():
    ws = FakeWS()
    session = make_session(ws, mode="duplex")
    run_task = asyncio.create_task(session.run())
    await eventually(lambda: session.skills.started)

    classic_turn = asyncio.create_task(sleeper())
    silence = asyncio.create_task(sleeper())
    pending_timer = asyncio.create_task(sleeper())
    pending_finalize = asyncio.create_task(sleeper())
    active_job = asyncio.create_task(sleeper())
    standby = asyncio.create_task(sleeper())
    provider = FakeProvider()
    session._classic_turn_task = classic_turn
    session._classic_silence_task = silence
    session._pending_wake_timer = pending_timer
    session._pending_wake_finalize_task = pending_finalize
    session._active_jobs["job-without-call-id"] = active_job
    session._standby_task = standby
    session._provider = provider
    reader = asyncio.create_task(session._duplex_reader(provider))
    watchdog = asyncio.create_task(session._duplex_watchdog())
    session._provider_task = reader
    session._linger_task = watchdog
    owned = [classic_turn, silence, pending_timer, pending_finalize, active_job, standby, reader, watchdog]

    await ws.close()
    await asyncio.wait_for(run_task, timeout=1)

    assert all(task.done() for task in owned)
    assert provider.closed.is_set()
    for attr in (
        "_pending_wake_timer", "_pending_wake_finalize_task", "_classic_silence_task",
        "_classic_turn_task", "_provider_task", "_linger_task", "_standby_task",
    ):
        assert getattr(session, attr) is None
    assert session._active_jobs == {}
    assert session.skills.stopped


@pytest.mark.asyncio
async def test_strip_chime_gates_on_duration():
    from franklin.junto import JuntoClient

    JuntoClient._t2 = {
        "light_strips": [{"slot": 0, "handle": "fx", "name": "fx", "color": "#3B82F6"}],
        "agents": [],
    }
    try:
        session = make_session()

        def chimes() -> list[dict]:
            return [m for m in session.ws.json_sent("sound") if m.get("id") in ("done", "error")]

        await session._announce_finish("done", "fx", elapsed=4.0)
        assert chimes() == []                       # finished quickly: green, no chime
        assert session.ws.json_sent("strip_state")[-1]["state"] == "done"
        await session._announce_finish("done", "fx", elapsed=12.0)
        assert [m["id"] for m in chimes()] == ["done"]  # over 10 s: chime

        started = await session._start_strip("fx")
        assert session.ws.json_sent("strip_state")[-1]["state"] == "working"
        await session._finish_strip("fx", started, "done")
        assert [m["id"] for m in chimes()] == ["done"]  # immediate finish: no extra chime
        await session._finish_strip("fx", started - 11.0, "done")
        assert [m["id"] for m in chimes()] == ["done", "done"]
        await dispose(session)
    finally:
        JuntoClient._t2 = {}


@pytest.mark.asyncio
@pytest.mark.parametrize("tool_name", ["ask_agent", "ask_dot"])
@pytest.mark.parametrize("assigned", [True, False])
@pytest.mark.parametrize("quiet", [False, True])
async def test_dot_reply_only_shows_completion_light_when_held(monkeypatch, tool_name, assigned, quiet):
    from franklin.junto import JuntoClient

    JuntoClient._t2 = {
        "light_strips": [{"slot": 0, "handle": "dot", "name": "Dot", "color": "#6D45D8"}] if assigned else [],
        "agents": [],
    }
    try:
        provider = FakeProvider()
        session = make_session(mode="duplex")
        monkeypatch.setattr(JuntoClient, "enabled", property(lambda self: True))
        session._provider = provider
        session._state = "listening"
        session.quiet_mode = quiet
        agent = {"id": "a-dot", "handle": "dot", "name": "Dot", "kind": "dot"}
        session.junto.default_agent = lambda: agent

        async def ask(agent, request, on_progress=None, hears=None):
            await on_progress("Waiting", 0.5)
            await session._sync_live_state(time.monotonic())
            assert session._state == ("idle" if assigned else "working")
            return "Friday at 8."

        session.junto.ask_agent_dm = ask
        session.junto.ask = lambda request, on_progress=None, hears=None: ask(agent, request, on_progress)
        await session._handle_duplex_event(provider, DuplexEvent(
            kind="tool_call", call_id="call-1", tool_name=tool_name, tool_args={"request": "when?"},
        ), speaking_ref=[False])
        await session._active_jobs["call-1"]

        states = [m["state"] for m in session.ws.json_sent("strip_state")]
        if assigned:
            assert states == ["working", "done" if quiet else "idle"]
            assert session.ws.json_sent("task") == []
            assert all(m["state"] != "working" for m in session.ws.json_sent("state"))
        else:
            assert states == []
            assert [m["state"] for m in session.ws.json_sent("task")] == [
                "running", "running", "ready" if quiet else "none",
            ]
        assert [m for m in session.ws.json_sent("sound") if m.get("id") in ("done", "error")] == []
        expected_reply = "Done. Result saved in quiet mode." if quiet else "Friday at 8."
        assert provider.tool_results == [("call-1", tool_name, expected_reply)]
        assert session._held_results == (["Friday at 8."] if quiet else [])
        await dispose(session)
    finally:
        JuntoClient._t2 = {}


@pytest.mark.asyncio
async def test_an_agent_t2_stopped_waiting_for_keeps_its_light(monkeypatch):
    """2026-12-25: Dot's side went dark at "Dot hasn't answered yet", while Dot was still on it."""
    from franklin.board import AgentBoard
    from franklin.junto import JuntoClient

    monkeypatch.setattr(JuntoClient, "_t2", {"light_strips": [{"slot": 2, "handle": "dot"}]})
    monkeypatch.setattr(JuntoClient, "enabled", property(lambda self: True))
    session = make_session(mode="duplex")
    session.board = AgentBoard()
    provider = session._provider = FakeProvider()

    async def ask(request, on_progress=None, hears=None):
        session.board.start("dot", "Dot", "voice")
        return "Dot hasn't answered yet; it's still working on it."

    session.junto.ask = ask
    await session._run_delegated_job(provider, "call", "ask_dot", {"request": "when?"}, "job")
    assert {m["state"] for m in session.ws.json_sent("strip_state")} == {"working"}

    session._provider = None
    monkeypatch.setattr("franklin.server.MIN_SPIN_S", 0.0)
    await session.show_agent_change(session.board.finish("dot", "Dot", "", "done", "Friday at 8.", auto=False))
    await eventually(lambda: session.ws.json_sent("strip_state")[-1]["state"] == "done")
    await dispose(session)


@pytest.mark.asyncio
@pytest.mark.parametrize("args, was, now", [({"change": "louder"}, 60, 75), ({"change": "quieter"}, 60, 45),
                                            ({"change": "louder"}, 95, 100), ({"pct": 30}, 60, 30), ({}, 60, 60)])
async def test_louder_is_a_step_from_the_volume_now(args, was, now):
    """2026-12-25: nobody told the voice model the volume, so "louder" went from 60 to 75 to 95."""
    from franklin.skills import LocalSkills

    session = make_session(mode="duplex")
    session.skills, session.volume_pct = LocalSkills(), was
    res = await session._exec_named_skill("set_volume", args)
    assert res.device_cmds == [{"type": "set_volume", "pct": now}]
    assert ("Action button" in res.reply) is (was <= 65 < now)
    await dispose(session)


@pytest.mark.asyncio
async def test_dot_reply_after_conversation_closes_shows_completion_light(monkeypatch):
    from franklin.junto import JuntoClient

    monkeypatch.setattr(JuntoClient, "_t2", {"light_strips": [{"slot": 2, "handle": "dot"}]})
    session = make_session(mode="duplex")
    monkeypatch.setattr(JuntoClient, "enabled", property(lambda self: True))
    provider = FakeProvider()
    session._provider = provider

    async def ask(request, on_progress=None, hears=None):
        await session._close_duplex("user_stop", enter_standby=False)
        return "Friday at 8."

    spoken = []

    async def speak(text, tint="none"):
        spoken.append(text)
        return True

    session.junto.ask = ask
    session._speak_classic = speak
    await session._run_delegated_job(provider, "call", "ask_dot", {"request": "when?"}, "job")

    assert [m["state"] for m in session.ws.json_sent("strip_state")] == ["working", "done"]
    assert provider.tool_results == []
    await eventually(lambda: spoken)
    assert spoken == ["Friday at 8."]
    await dispose(session)


@pytest.mark.asyncio
async def test_strip_assignment_lights_only_that_agents_side():
    from franklin.junto import JuntoClient

    JuntoClient._t2 = {
        "light_strips": [{"slot": 0, "handle": "fx", "name": "fx", "color": "#3B82F6"}],
        "agents": [],
    }
    try:
        session = make_session()
        await session.send_strip_config()
        assert session.ws.json_sent("strips")[-1]["slots"] == [{"slot": 0, "r": 59, "g": 130, "b": 246}]

        await session._agent_started("fx")
        assert session.ws.json_sent("strip_state")[-1] == {"type": "strip_state", "slot": 0, "state": "working"}
        assert session.ws.json_sent("task") == []

        await session._announce_finish("done", "fx")
        assert session.ws.json_sent("strip_state")[-1]["state"] == "done"
        assert session.ws.json_sent("task") == []

        # Clearing the global task while a strip-assigned coder works must not revive
        # the whole-device waiting animation.
        await session.send_json({"type": "task", "state": "none", "progress": 0.0})
        assert session.ws.json_sent("task")[-1]["state"] == "none"

        # An unassigned agent keeps the existing whole-ring completion glow.
        await session._announce_finish("done", "Dot")
        assert session.ws.json_sent("task")[-1]["state"] == "ready"

        await session.handle_json({"type": "read_held"})
        await eventually(lambda: session.ws.json_sent("strips_clear"))
        await session.handle_json({"type": "hello", "mode": "duplex", "volume": 60})
        assert session.ws.json_sent("strips")[-1]["slots"]
        await dispose(session)
    finally:
        JuntoClient._t2 = {}


@pytest.mark.asyncio
async def test_assigned_coder_handoff_keeps_working_on_its_side(monkeypatch):
    from franklin.junto import JuntoClient

    monkeypatch.setattr(JuntoClient, "_t2", {"light_strips": [
        {"slot": 1, "handle": "codex", "name": "Codex"},
        {"slot": 2, "handle": "dot", "name": "Dot"},
    ]})
    monkeypatch.setattr("franklin.server.MIN_SPIN_S", 0.0)
    session = make_session(mode="duplex")
    monkeypatch.setattr(JuntoClient, "enabled", property(lambda self: True))
    monkeypatch.setattr(JuntoClient, "_reporter", None)
    provider = FakeProvider()
    session._provider = provider
    session.junto.default_agent = lambda: {"handle": "codex", "name": "Codex", "kind": "codex"}

    async def ask(agent, request, on_progress=None, hears=None):
        assert session.ws.json_sent("strip_state")[-1] == {"type": "strip_state", "slot": 1, "state": "working"}
        await session._sync_live_state(time.monotonic())
        assert session._state == "idle"
        return "Codex is on it."

    session.junto.ask_agent_dm = ask
    await session._run_delegated_job(provider, "call", "ask_agent", {"request": "fix the bug"}, "job")
    await session._close_duplex("command_done", enter_standby=False)
    await session.handle_json({"type": "read_held"})
    await eventually(lambda: session.ws.json_sent("strips_clear") and session.ws.json_sent("strip_state")[-1]["state"] == "working")
    assert session.ws.json_sent("task")[-1]["state"] == "none"

    await session.notify_agent("done", "Codex", "Fixed it.")
    await eventually(lambda: session.ws.json_sent("strip_state")[-1]["state"] == "done")
    assert {m["slot"] for m in session.ws.json_sent("strip_state")} == {1}
    assert all(m["state"] != "working" for m in session.ws.json_sent("state"))
    assert all(m["state"] == "none" for m in session.ws.json_sent("task"))
    await dispose(session)


@pytest.mark.asyncio
async def test_a_coder_whose_task_waits_for_its_computer_does_not_look_busy(monkeypatch):
    from franklin.junto import JuntoClient, Kept

    monkeypatch.setattr(JuntoClient, "_t2", {"light_strips": [{"slot": 1, "handle": "codex", "name": "Codex"}]})
    monkeypatch.setattr("franklin.server.MIN_SPIN_S", 0.0)
    monkeypatch.setattr("franklin.server.ANSWER_START_S", 0.1)
    session = make_session(mode="duplex")
    monkeypatch.setattr(JuntoClient, "enabled", property(lambda self: True))
    monkeypatch.setattr(JuntoClient, "_reporter", None)
    provider = session._provider = FakeProvider()
    session.junto.default_agent = lambda: {"handle": "codex", "name": "Codex", "kind": "codex"}

    async def ask(agent, request, on_progress=None, hears=None):
        return Kept("Codex can't be reached yet.")

    async def classic(text, tint="none"): ...

    session.junto.ask_agent_dm, session._speak_classic = ask, classic
    await session._run_delegated_job(provider, "call", "ask_agent", {"request": "fix the bug"}, "job")
    assert provider.tool_results[-1][2] == "Codex can't be reached yet."
    assert not session._agents_working
    await eventually(lambda: session.ws.json_sent("strip_state")[-1]["state"] not in ("working", "done"))
    await dispose(session)


@pytest.mark.asyncio
@pytest.mark.parametrize("dot_request,dot_assigned", [
    ("", True), ("check my calendar", True), ("check my calendar", False),
])
async def test_assigned_team_agents_only_use_their_strips(monkeypatch, dot_request, dot_assigned):
    from franklin.junto import JuntoClient

    strips = [{"slot": 0, "handle": "codex", "name": "Codex"}]
    if dot_assigned:
        strips.append({"slot": 2, "handle": "dot", "name": "Dot"})
    monkeypatch.setattr(JuntoClient, "_t2", {"light_strips": strips})
    monkeypatch.setattr(JuntoClient, "team_coder", lambda self: "codex")
    session = make_session(mode="duplex")
    monkeypatch.setattr(JuntoClient, "enabled", property(lambda self: True))
    provider = FakeProvider()
    session.memory.add("user", "Have codex fix it")
    session._provider = provider
    session._state = "listening"

    async def ask_team(coding, dot, on_progress=None, hears=None):
        await on_progress("Waiting", 0.5)
        await session._sync_live_state(time.monotonic())
        assert session._state == "idle"
        return "On it."

    session.junto.ask_team = ask_team
    await session._handle_duplex_event(provider, DuplexEvent(
        kind="tool_call", call_id="team", tool_name="ask_team",
        tool_args={"coding_request": "fix the bug", "dot_request": dot_request},
    ), speaking_ref=[False])
    await session._active_jobs["team"]

    working_slots = {m["slot"] for m in session.ws.json_sent("strip_state") if m["state"] == "working"}
    assert working_slots == ({0, 2} if dot_request and dot_assigned else {0})
    assert [m["state"] for m in session.ws.json_sent("strip_state") if m["slot"] == 0] == ["working"]
    if dot_request and dot_assigned:
        assert [m["state"] for m in session.ws.json_sent("strip_state") if m["slot"] == 2] == ["working", "idle"]
    assert provider.tool_results == [("team", "ask_team", "On it.")]
    assert session._held_results == []
    assert all(m["state"] == "none" for m in session.ws.json_sent("task"))
    assert all(m["state"] != "working" for m in session.ws.json_sent("state"))
    await dispose(session)


@pytest.mark.asyncio
async def test_record_wake_words_requires_usb_link(tmp_path):
    provider = FakeProvider()
    session = make_session(mode="duplex")
    session.cfg.wake.recordings_dir = str(tmp_path)

    await session._handle_record_wake_request(provider, "call-1", "record_wake_words")

    assert len(provider.tool_results) == 1
    assert "can't save" in provider.tool_results[0][2].lower()
    assert session.ws.json_sent("record_ctrl") == []
    assert list(tmp_path.iterdir()) == []


@pytest.mark.asyncio
async def test_record_wake_words_writes_wav_over_usb(tmp_path):
    provider = FakeProvider()
    session = make_session(mode="duplex", transport_kind="usb")
    session._provider = provider
    session.cfg.wake.recordings_dir = str(tmp_path)
    pcm = b"\x10\x00" * 1600

    task = asyncio.create_task(session._record_wake_words(seconds=0.08))
    await eventually(lambda: session._recording_active)
    await session.handle_audio(pcm)
    await asyncio.wait_for(task, timeout=2)

    records = session.ws.json_sent("record_ctrl")
    assert records and records[0]["recording"] is True
    assert records[-1]["recording"] is False
    assert provider.audio == []
    files = list(tmp_path.glob("wake-words-*.wav"))
    assert len(files) == 1
    with wave.open(str(files[0]), "rb") as w:
        assert (w.getframerate(), w.getnchannels(), w.getsampwidth()) == (16000, 1, 2)
        assert pcm in w.readframes(w.getnframes())


@pytest.mark.asyncio
async def test_delegated_record_wake_words_refuses_without_usb(tmp_path):
    provider = FakeProvider()
    session = make_session(mode="duplex")
    session.cfg.wake.recordings_dir = str(tmp_path)
    session._provider = provider

    await session._run_delegated_job(provider, "call-2", "record_wake_words", {}, "job-2")

    assert provider.tool_results and "can't save" in provider.tool_results[0][2].lower()
    assert session.ws.json_sent("record_ctrl") == []
    assert list(tmp_path.iterdir()) == []


def test_record_wake_command_phrases():
    session = make_session()
    for text in ("record wake words", "record wake-word samples",
                 "start a wake word recording", "record my voice", "record some training audio"):
        assert session._is_wake_recording_request(text), text
    assert not session._is_wake_recording_request("what time is it?")


@pytest.mark.asyncio
async def test_hello_clears_stale_task_animation():
    session = make_session()
    await session.handle_json({
        "type": "hello", "mode": "duplex", "volume": 60, "muted": False, "quiet": False,
    })

    assert [m["state"] for m in session.ws.json_sent("task")] == ["none"]
    assert session.ws.json_sent("state")[-1]["state"] == "idle"


@pytest.mark.asyncio
async def test_classic_agent_failure_clears_failed_task_after_speaking():
    session = make_session(agent=FailingAgent(), speech=TranscribingSpeech())
    session._classic_buf.extend(b"\x00\x00" * 2000)

    await session._finish_classic_turn()

    states = [m["state"] for m in session.ws.json_sent("task")]
    assert "failed" in states
    assert states[-1] == "none"
    assert session.ws.json_sent("state")[-1]["state"] == "idle"
    assert session._task_clear_task is None


@pytest.mark.asyncio
async def test_delegated_agent_failure_clears_failed_task_after_pulse(monkeypatch):
    monkeypatch.setattr("franklin.server.TASK_FAILED_PULSE_S", 0.01)
    provider = FakeProvider()
    session = make_session(mode="duplex", agent=FailingAgent())
    session._provider = provider

    await session._run_delegated_job(provider, "call-1", "ask_agent", {"request": "hello"}, "job-1")

    states = [m["state"] for m in session.ws.json_sent("task")]
    assert "failed" in states
    assert "Try again" in provider.tool_results[0][2]
    await asyncio.sleep(0.05)
    states = [m["state"] for m in session.ws.json_sent("task")]
    assert states[-1] == "none"
    assert session._task_clear_task is None
    await dispose(session)


@pytest.mark.asyncio
async def test_delegated_failure_clear_does_not_overwrite_newer_task_state(monkeypatch):
    monkeypatch.setattr("franklin.server.TASK_FAILED_PULSE_S", 0.05)
    provider = FakeProvider()
    session = make_session(mode="duplex", agent=FailingAgent())
    session._provider = provider

    await session._run_delegated_job(provider, "call-1", "ask_agent", {"request": "hello"}, "job-1")
    await session.send_json({"type": "task", "state": "waiting", "progress": 0.0})
    await asyncio.sleep(0.1)

    states = [m["state"] for m in session.ws.json_sent("task")]
    assert states[-1] == "waiting"
    await dispose(session)


@pytest.mark.asyncio
@pytest.mark.parametrize("host", ["0.0.0.0", "::", "192.168.1.20"])
async def test_non_loopback_server_requires_token(host: str, monkeypatch):
    monkeypatch.delenv("T2_TEST_CORE_TOKEN", raising=False)
    cfg = CoreConfig(host=host, token_env="T2_TEST_CORE_TOKEN")

    with pytest.raises(RuntimeError, match="T2_TEST_CORE_TOKEN"):
        await run_server(cfg, wake_confirmer=ImmediateConfirmer(ready=False))


@pytest.mark.asyncio
@pytest.mark.parametrize("host", ["127.0.0.1", "localhost", "::1"])
async def test_loopback_server_allows_empty_token(host: str, monkeypatch):
    class ServeReached(Exception):
        pass

    def fake_serve(*args, **kwargs):
        raise ServeReached

    monkeypatch.delenv("T2_TEST_CORE_TOKEN", raising=False)
    monkeypatch.setattr("franklin.server.serve", fake_serve)
    cfg = CoreConfig(host=host, token_env="T2_TEST_CORE_TOKEN")

    with pytest.raises(ServeReached):
        await run_server(cfg, wake_confirmer=ImmediateConfirmer(ready=False))


@pytest.mark.asyncio
@pytest.mark.parametrize("stalls", [False, True])
async def test_franklin_over_slow_wifi_is_waited_for(monkeypatch, stalls):
    """It gave up after 1.5 s with half of the word's audio there, while the rest was on its way (2026-12-26)."""
    monkeypatch.setattr(server_module, "PREROLL_WAIT_S", 0.06)
    heard = []
    confirmer = SimpleNamespace(ready=True, verify=lambda preroll, barge_in: heard.append(len(preroll)) or SimpleNamespace(accepted=False))
    session = make_session(wake_confirmer=confirmer)
    await session.handle_json(UNCERTAIN_WAKE)
    for n in range(8):                                  # 8 pieces, much slower than the wait for any one of them
        if not (stalls and n > 3):
            await session.handle_audio(PREROLL_300MS[n * 1200:(n + 1) * 1200])
        await asyncio.sleep(0.03)
    await eventually(lambda: heard)
    assert heard == [4800 if stalls else 9600]
    await dispose(session)


@pytest.mark.asyncio
async def test_the_mac_stays_awake_while_someone_talks_to_t2(monkeypatch):
    """It fell asleep 8 seconds into a question (2026-12-26)."""
    running = []

    class Caffeinate:
        def __init__(self, cmd, **_kwargs):
            assert cmd[:2] == ["/usr/bin/caffeinate", "-i"]
            running.append(self)

        def terminate(self):
            running.remove(self)

        def wait(self, timeout):
            return 0

    monkeypatch.setattr(awake.sys, "platform", "darwin")
    monkeypatch.setattr(awake.subprocess, "Popen", Caffeinate)
    session = make_session(mode="duplex", wake_confirmer=ImmediateConfirmer(), providers=[FakeProvider()])
    await session.handle_json({"type": "wake", "source": "button", "preroll_ms": 0})
    await eventually(lambda: session._provider is not None and not session._opening)
    assert len(running) == 1
    session._awake._since -= 40                         # a long conversation renews it
    session._awake.hold()
    session._awake.hold()
    assert len(running) == 1
    await session._close_duplex("idle_linger", enter_standby=False)
    assert running == []
    await dispose(session)
