"""Franklin Link WebSocket Server — bridges T2 (ESP32-S3) to pluggable Duplex
models (GPT-Live / Gemini Live), local skills, and direct Agent routing.
"""

from __future__ import annotations

import asyncio
import os
import datetime as dt
import hmac
import json
import re
import logging
import time
from typing import Callable

from websockets.asyncio.server import ServerConnection, serve
from websockets.exceptions import ConnectionClosed

from .agent import AgentClient
from .classic import ClassicSpeech
from .config import CoreConfig
from .duplex import DuplexEvent, DuplexProvider, SessionContext, create_duplex_provider
from .skills import LocalSkills, SkillResult
from .audio_util import apply_gain_pcm16, pcm16_dbfs
from .junto import JuntoClient, CODING_KINDS
from .wake_confirm import WakeConfirmer

log = logging.getLogger("franklin.server")

# How long after T2 finishes playing to keep its echo out of the model's input (room tail)
ECHO_TAIL_S = 0.3
# Silence allowed after a wake before the user's first request is answered (thinking pauses)
FIRST_ASK_S = 8.0
WORKING_MAX_S = 20 * 60      # stop T2's working animation if a coding agent never pings
MIN_SPIN_S = 2.0             # show the working animation at least this long before "done"
# One-shot device commands: a turn that only used these closes right after the short reply,
# with no follow-up window ("turn the lights down" needs nobody listening afterwards)
COMMAND_TOOLS = {"set_lights", "set_brightness", "set_volume", "set_timer", "cancel_timer", "set_alarm", "set_reminder"}
COMMAND_LINGER_S = 1.2       # after the reply ends: room for "...and also" to keep it open
COMMAND_SILENT_S = 4.0       # if the model never answers the command, close this long after it
# Uplink chunks this loud (and this far over the noise floor) count as the user talking
MIC_SPEECH_MIN_DB = -60.0
MIC_SPEECH_OVER_FLOOR_DB = 10.0
WORDS_HOLD_S = 2.5            # after a reply, user speech holds the session this long past their last word


class ConversationMemory:
    def __init__(self, max_age_min: float = 10.0):
        self.max_age_s = max_age_min * 60.0
        self.turns: list[tuple[str, str]] = []
        self.last_ts = 0.0

    def reset(self) -> None:
        self.turns.clear()
        self.last_ts = 0.0

    def add(self, role: str, delta: str) -> None:
        now = time.monotonic()
        if self.last_ts and (now - self.last_ts > self.max_age_s):
            self.turns.clear()
        self.last_ts = now
        if self.turns and self.turns[-1][0] == role:
            self.turns[-1] = (role, self.turns[-1][1] + delta)
        else:
            self.turns.append((role, delta))
        if len(self.turns) > 40:
            self.turns = self.turns[-40:]

    def latest_user(self) -> str:
        for role, text in reversed(self.turns):
            if role == "user" and text.strip():
                return text.strip()
        return ""


class T2DeviceSession:
    """Handles one connected T2 ESP32-S3 unit over Franklin Link."""

    def __init__(
        self,
        ws: ServerConnection,
        cfg: CoreConfig,
        agent: AgentClient | None = None,
        skills: LocalSkills | None = None,
        speech: ClassicSpeech | None = None,
        duplex_factory: Callable[[], DuplexProvider] | None = None,
        wake_confirmer: WakeConfirmer | None = None,
    ):
        self.ws = ws
        self.cfg = cfg
        self.agent = agent or AgentClient(cfg.agent, assistant_name=cfg.name)
        self.junto = JuntoClient(cfg.junto)
        self._junto_busy = False
        self.skills = skills or LocalSkills(location=cfg.location, units=cfg.units, on_reminder=self._on_reminder)
        self.speech = speech or ClassicSpeech(cfg.classic)
        self._duplex_factory = duplex_factory or (lambda: create_duplex_provider(cfg.duplex))
        self.wake_confirmer = wake_confirmer

        self.memory = ConversationMemory(cfg.duplex.context_minutes)
        self.mode = cfg.voice_mode
        self.volume_pct = 60
        self.quiet_mode = False
        self.muted = False

        # Stage-2 wake confirmation buffer (collects T2's preroll burst ~15-40 ms before verifying)
        self._pending_wake_buf = bytearray()
        self._pending_wake_target_bytes = 0
        self._pending_wake_barge = False
        self._pending_wake_active = False
        self._pending_wake_timer: asyncio.Task | None = None

        # Duplex state
        self._provider: DuplexProvider | None = None
        self._provider_task: asyncio.Task | None = None
        self._linger_task: asyncio.Task | None = None
        self._standby_task: asyncio.Task | None = None
        self._last_activity = 0.0
        self._activity_src = ""                 # what last reset the idle timer (for the log)
        self._state = "idle"                    # last state sent to T2
        self._model_replied = False             # has the model said anything yet this session?
        self._command_turn = False              # only one-shot commands so far: close right after
        self._conversational = False            # a question or agent request: normal linger
        self._cmd_at = 0.0
        self._mic_floor_db = -70.0              # running noise floor of T2's uplink
        self._play_end = 0.0                    # when T2 will finish playing the audio sent so far
        self._user_speaking = False             # T2's voice activity: never hang up mid-sentence
        self._heard_words_at = 0.0              # last time the model transcribed the user's words
        self._vad_at = 0.0
        self._active_jobs: dict[str, asyncio.Task] = {}
        self._held_results: list[str] = []      # Quiet mode waiting announcements
        self._agents_working: dict[str, float] = {}   # coding agents on a task -> when they started
        self._session_closed_at = 0.0           # the working animation only shows once a session closes

        # Classic turn state
        self._classic_buf = bytearray()
        self._classic_listening = False
        self._classic_silence_task: asyncio.Task | None = None
        self._classic_turn_task: asyncio.Task | None = None

        # Live setup RPC futures (used by local Setup UI / Desktop App over active USB Link)
        self._scan_fut: asyncio.Future[list[dict]] | None = None
        self._cfg_fut: asyncio.Future[bool] | None = None

    # ── Franklin Link framing ────────────────────────────────────────────────

    async def send_json(self, obj: dict) -> None:
        if (obj.get("type") == "task" and obj.get("state") == "none" and self._agents_working):
            # A coding agent is still on a task: keep T2's working animation instead of clearing it
            obj = {"type": "task", "state": "waiting", "progress": 0.0}
        try:
            await self.ws.send(json.dumps(obj))
        except ConnectionClosed:
            pass

    async def send_audio(self, pcm16_16k: bytes) -> None:
        if not pcm16_16k:
            return
        try:
            # Chunk into <= 2048 bytes (~64 ms) to match ESP32 WS RX buffer cleanly
            for i in range(0, len(pcm16_16k), 2048):
                await self.ws.send(pcm16_16k[i : i + 2048])
        except ConnectionClosed:
            pass

    async def set_state(self, state: str, tint: str = "none") -> None:
        self._state = state
        await self.send_json({"type": "state", "state": state, "tint": tint})

    async def _sync_live_state(self, now: float) -> None:
        """Keep T2's lights on what the live session is doing: talking, waiting on the agent,
        or listening. Each change is otherwise only sent once, so a reply after an agent job
        left T2 on "working" until the session closed."""
        playing = now < self._play_end
        if (not playing and self._command_turn and self._agents_working
                and self._play_end > self._cmd_at):
            # Handed off to a coding agent and Franklin said so: show the working spin for the
            # moment before the session closes, not the listening lights
            want = "idle"
        else:
            want = "speaking" if playing else ("working" if self._active_jobs else "listening")
        if self._state in ("speaking", "working", "listening", "idle") and self._state != want:
            await self.set_state(want)

    async def request_wifi_scan(self, timeout_s: float = 8.0) -> list[dict]:
        loop = asyncio.get_running_loop()
        self._scan_fut = loop.create_future()
        await self.send_json({"type": "wifi_scan"})
        try:
            return await asyncio.wait_for(self._scan_fut, timeout=timeout_s)
        except asyncio.TimeoutError:
            return []
        finally:
            self._scan_fut = None

    async def push_config_update(self, fields: dict, timeout_s: float = 4.0) -> bool:
        loop = asyncio.get_running_loop()
        self._cfg_fut = loop.create_future()
        payload = {"type": "config_update"}
        for k in ("wifi_ssid", "wifi_pass", "core_url", "core_token", "mode"):
            if k in fields and fields[k] is not None:
                payload[k] = fields[k]
        await self.send_json(payload)
        try:
            return await asyncio.wait_for(self._cfg_fut, timeout=timeout_s)
        except asyncio.TimeoutError:
            return False
        finally:
            self._cfg_fut = None

    async def apply_skill_result(self, res: SkillResult) -> None:
        for cmd in res.device_cmds:
            await self.send_json(cmd)
            if cmd.get("type") == "set_volume":
                self.volume_pct = int(cmd["pct"])
            elif cmd.get("type") == "set_quiet":
                self.quiet_mode = bool(cmd["quiet"])

    async def _agent_started(self, name: str) -> None:
        """A coding agent took a task: T2 shows its working animation until the agent pings back
        (or WORKING_MAX_S passes, in case it never does)."""
        key = name.strip().lower() or "agent"
        started = time.monotonic()
        self._agents_working[key] = started
        await self.send_json({"type": "task", "state": "waiting", "progress": 0.0})

        async def expire() -> None:
            await asyncio.sleep(WORKING_MAX_S)
            if self._agents_working.get(key) == started:
                del self._agents_working[key]
                log.info("%s never pinged T2; clearing its working animation", name)
                await self.send_json({"type": "task", "state": "none", "progress": 0.0})
        asyncio.create_task(expire())

    def _working_key(self, source: str) -> str | None:
        key = source.strip().lower()
        if key in self._agents_working:
            return key
        if len(self._agents_working) == 1:
            return next(iter(self._agents_working))   # it named itself differently ("Claude Code")
        return None

    async def _finish_after_spin(self, key: str, status: str) -> None:
        """Let the working animation show for MIN_SPIN_S before "done": a quick agent otherwise
        finished while the session was still closing, and the spin never showed."""
        started = self._agents_working.get(key, time.monotonic())
        deadline = time.monotonic() + 30.0
        while self._provider is not None and time.monotonic() < deadline:
            await asyncio.sleep(0.2)
        wait = MIN_SPIN_S - (time.monotonic() - max(started, self._session_closed_at))
        if wait > 0:
            await asyncio.sleep(wait)
        self._agents_working.pop(key, None)
        await self._announce_finish(status)

    async def _announce_finish(self, status: str) -> None:
        if status == "failed":
            await self.send_json({"type": "sound", "id": "error"})
            if self._provider is None and self._state == "idle":
                await self.set_state("error")
                await asyncio.sleep(1.6)
                if self._state == "error":
                    await self.set_state("idle")
        else:
            await self.send_json({"type": "sound", "id": "done"})
        await self.send_json({"type": "task", "state": "ready", "progress": 1.0})

    async def notify_agent(self, status: str, source: str, message: str) -> None:
        """An outside agent (through the T2 MCP tool) says it finished. T2 chimes and the ring
        breathes green until the user taps Action, which reads the note aloud. A failure flashes
        red first. Nothing is spoken unasked, so it never talks over a conversation."""
        if status == "failed":
            note = f"{source} ran into a problem" + (f": {message}" if message else ".")
        else:
            note = f"{source} is done" + (f": {message}" if message else ".")
        if not note.endswith((".", "!", "?")):
            note += "."
        self._held_results.append(note)
        key = self._working_key(source)
        if key is not None:
            # Return now (the agent's tool call is waiting); chime once the spin has shown
            asyncio.create_task(self._finish_after_spin(key, status))
            return
        await self._announce_finish(status)

    async def _speak_classic(self, text: str, tint: str = "none") -> None:
        if not text.strip():
            return
        await self.set_state("speaking", tint=tint)
        try:
            async for pcm in self.speech.synthesize_stream(text):
                await self.send_audio(pcm)
        except Exception as e:
            log.warning("TTS failed (%s): %s", type(e).__name__, e)
            await self.send_json({"type": "sound", "id": "error"})
        finally:
            await self.set_state("idle")

    async def _on_reminder(self, text: str) -> None:
        await self.send_json({"type": "sound", "id": "timer"})
        await self._speak_classic(f"Reminder: {text}", tint="done")

    # ── Duplex Realtime Session (GPT-Live / Gemini Live) ─────────────────────

    async def _start_duplex(self, follow_up: bool) -> bool:
        if self._provider is not None:
            return True

        if self._standby_task:
            self._standby_task.cancel()
            self._standby_task = None

        ctx = SessionContext(
            assistant_name=self.cfg.name,
            agent_name=(self.junto.default_agent() or {}).get("name") or self.cfg.agent.name,
            now_str=dt.datetime.now().strftime("%A, %B %d, %Y, %I:%M %p"),
            location=self.cfg.location,
            units=self.cfg.units,
            extra_instructions=self.cfg.extra_instructions,
            follow_up=follow_up,
            history=list(self.memory.turns),
            junto_agent=self.cfg.junto.agent_name if self.junto.enabled else "",
            other_agents=([self.cfg.agent.name] + self.junto.agent_names()) if self.junto.enabled else [],
        )
        try:
            provider = self._duplex_factory()
            await provider.connect(ctx)
        except Exception as e:
            log.warning("Duplex provider (%s) failed to connect: %s — falling back to classic",
                        self.cfg.duplex.provider, e)
            return False

        self._provider = provider
        self._last_activity = time.monotonic()
        self._play_end = 0.0
        self._model_replied = False
        self._heard_words_at = 0.0
        self._command_turn = self._conversational = False
        self._cmd_at = 0.0
        await self.send_json({"type": "live", "active": True, "standby": False})
        self._provider_task = asyncio.create_task(self._duplex_reader(provider))
        self._linger_task = asyncio.create_task(self._duplex_watchdog())
        return True

    async def _close_duplex(self, reason: str, enter_standby: bool = True) -> None:
        if self._provider is not None:
            log.info("Duplex session closing (%s)", reason)
        provider, self._provider = self._provider, None
        self._session_closed_at = time.monotonic()
        # The watchdog itself calls this on idle: cancelling the running task would abort the
        # close at its next await, before T2 is told the session ended (its lights stayed on).
        if self._linger_task and self._linger_task is not asyncio.current_task():
            self._linger_task.cancel()
        self._linger_task = None
        if provider is not None:
            await provider.close(reason)
        if self._provider_task and self._provider_task is not asyncio.current_task():
            self._provider_task.cancel()
            self._provider_task = None

        standby = enter_standby and self.cfg.duplex.standby_s > 0
        await self.send_json({"type": "live", "active": False, "standby": standby})
        await self.set_state("idle")

        if standby:
            if self._standby_task:
                self._standby_task.cancel()
            self._standby_task = asyncio.create_task(self._standby_timer())

    async def _standby_timer(self) -> None:
        try:
            await asyncio.sleep(self.cfg.duplex.standby_s)
            await self.send_json({"type": "live", "active": False, "standby": False})
        except asyncio.CancelledError:
            pass

    async def _duplex_watchdog(self) -> None:
        started = time.monotonic()
        next_report = started + 5.0
        try:
            while self._provider is not None:
                await asyncio.sleep(0.5)
                now = time.monotonic()
                await self._sync_live_state(now)
                if now >= next_report:
                    next_report = now + 5.0
                    log.info("Session still open %.0f s: quiet %.1f s (last: %s), user speaking=%s, jobs=%d",
                             now - started, now - max(self._last_activity, self._play_end),
                             self._activity_src or "-", self._user_speaking, len(self._active_jobs))
                if now - started >= self.cfg.duplex.max_session_s:
                    await self._close_duplex("max_session", enter_standby=False)
                    return
                # Count the quiet from when T2 finishes playing, not from when the audio arrived:
                # the model streams a reply faster than real time.
                quiet_since = max(self._last_activity, self._play_end)
                # A lost "speech ended" message must not hold the session open forever
                speaking = self._user_speaking and (now - self._vad_at) < 20.0
                if self._model_replied:
                    # After a reply, room noise (a fan, a TV, someone across the room) trips T2's
                    # VAD and kept sessions open for minutes. Only words the model transcribed
                    # count as the user still talking.
                    speaking = speaking and (now - self._heard_words_at) < WORDS_HOLD_S
                # Until the model has answered, the user may still be finding their words
                # ("Franklin... uh... what's..."), so allow a thinking pause; once it has replied,
                # close the configured linger after its reply ends.
                # A reply to the bare name ("Yeah?") must not start the short close either, so the
                # session also stays open at least FIRST_ASK_S from the wake.
                if self._command_turn and not self._active_jobs and not speaking:
                    replied = self._play_end > self._cmd_at
                    if ((replied and now - quiet_since >= COMMAND_LINGER_S)
                            or (not replied and now - self._cmd_at >= COMMAND_SILENT_S
                                and now - self._last_activity >= COMMAND_LINGER_S)):
                        await self._close_duplex("command_done", enter_standby=False)
                        return
                limit = self.cfg.duplex.linger_s if self._model_replied else max(self.cfg.duplex.linger_s, FIRST_ASK_S)
                if (not self._active_jobs and not speaking
                        and (now - started) >= FIRST_ASK_S
                        and (now - quiet_since) >= limit):
                    await self._close_duplex("idle_linger", enter_standby=True)
                    return
        except asyncio.CancelledError:
            pass

    async def _duplex_reader(self, provider: DuplexProvider) -> None:
        speaking = False
        try:
            async for ev in provider.events():
                await self._handle_duplex_event(provider, ev, speaking_ref=[speaking])
                if ev.kind == "audio" and ev.audio_pcm16.strip(b"\x00"):
                    speaking = True
                elif ev.kind in ("interrupted", "closed"):
                    speaking = False
        except asyncio.CancelledError:
            pass
        except Exception as e:
            log.warning("Duplex reader error: %s", e)
        finally:
            if self._provider is provider:
                await self._close_duplex("provider_ended", enter_standby=True)

    async def _handle_duplex_event(self, provider: DuplexProvider, ev: DuplexEvent, speaking_ref: list[bool]) -> None:
        if ev.kind == "ready":
            log.info("Duplex session ready (%s)", provider.name)
            await self.set_state("listening")

        elif ev.kind == "audio":
            now = time.monotonic()
            self._play_end = max(self._play_end, now) + len(ev.audio_pcm16) / 2 / 16000
            if ev.audio_pcm16.strip(b"\x00"):
                self._last_activity = now
                self._activity_src = "model audio"
                self._model_replied = True
                if self._state != "speaking":
                    await self.set_state("speaking")
            await self.send_audio(ev.audio_pcm16)

        elif ev.kind == "transcript":
            self._last_activity = time.monotonic()
            self._activity_src = f"transcript {ev.role}: {ev.text[:40]!r}"
            if ev.role == "user":
                # Streamed in word-sized pieces: a sign they're talking, not a memory entry
                if ev.text.strip():
                    self._heard_words_at = self._last_activity
            else:
                self.memory.add(ev.role or "assistant", ev.text)

        elif ev.kind == "user_activity":
            # The model heard the user start or stop talking. T2 only reports speech edges, so
            # speech that began before the wake (one breath: "Franklin, ask...") never shows there.
            self._user_speaking = ev.text == "start"
            if self._user_speaking and self._command_turn and time.monotonic() - self._cmd_at > 1.0:
                self._command_turn = False      # They kept talking after the command: a conversation
                self._conversational = True
            self._vad_at = self._last_activity = time.monotonic()
            self._activity_src = f"model heard speech {ev.text}"

        elif ev.kind == "interrupted":
            log.info("Model reply interrupted (it heard speech over its own voice)")
            self._last_activity = time.monotonic()
            self._play_end = 0.0
            await self.send_json({"type": "audio_stop"})
            await self.set_state("listening")

        elif ev.kind == "delegate":
            # OpenAI GPT-Live client delegation -> try fast local skill first, else straight to Agent!
            self._last_activity = time.monotonic()
            task = asyncio.create_task(self._run_delegated_job(provider, ev.call_id, "", {}))
            self._active_jobs[ev.call_id or f"job-{id(task)}"] = task

        elif ev.kind == "tool_call":
            # Gemini Live native function call -> local skill or ask_agent!
            if ev.tool_name in COMMAND_TOOLS and not self._conversational:
                self._command_turn = True
                self._cmd_at = time.monotonic()
            else:
                self._command_turn = False
                self._conversational = True
            self._last_activity = time.monotonic()
            task = asyncio.create_task(self._run_delegated_job(provider, ev.call_id, ev.tool_name, ev.tool_args))
            self._active_jobs[ev.call_id or f"tool-{id(task)}"] = task

        elif ev.kind == "error":
            log.warning("Duplex error: %s", ev.text)
            if ev.fatal:
                await self.send_json({"type": "sound", "id": "error"})
                await self.set_state("error")

    async def _run_delegated_job(
        self, provider: DuplexProvider, call_id: str, tool_name: str, tool_args: dict
    ) -> None:
        key = call_id or f"job-{time.monotonic_ns()}"
        target = self.cfg.agent.name
        try:
            junto_tool = f"ask_{self.cfg.junto.agent_handle.lower()}"
            to_junto = bool(tool_name) and tool_name == junto_tool and self.junto.enabled
            if to_junto:
                target = self.cfg.junto.agent_name

            # 0b. One request for the team room: fx codes (and pings T2 itself), Dot answers
            if tool_name == "ask_team" and self.junto.enabled:
                coding = str((tool_args or {}).get("coding_request", "")).strip()
                dot_req = str((tool_args or {}).get("dot_request", "")).strip()
                if not coding and not dot_req:
                    await provider.send_tool_result(call_id, tool_name, "I didn't catch the request.")
                    return
                await self.send_json({"type": "task", "state": "running", "progress": 0.12})
                await self.set_state("working")

                async def team_progress(label: str, prog: float) -> None:
                    self._last_activity = time.monotonic()
                    await self.send_json({"type": "task", "state": "running", "progress": round(prog, 2)})
                    await provider.send_progress(call_id, label)

                log.info("Asking the team in Junto (code=%s, dot=%s)", bool(coding), bool(dot_req))
                result = await self.junto.ask_team(coding, dot_req, on_progress=team_progress)
                self._last_activity = time.monotonic()
                if coding:
                    await self._agent_started(os.environ.get("JUNTO_CODER", "fx"))
                await self.send_json({"type": "task", "state": "none", "progress": 0.0})
                if self._provider is provider:
                    await provider.send_tool_result(call_id, tool_name, result)
                else:                            # The conversation ended while Dot worked
                    await self.send_json({"type": "sound", "id": "done"})
                    await self._speak_classic(result, tint="done")
                return

            # 0a. Night light, "good night" (slow fade to off), lights on / off
            if tool_name == "set_lights":
                mode = str(tool_args.get("mode", "on")).lower()
                gentle = bool(tool_args.get("gentle", False))
                fw_mode = {"night_light": "night", "night": "night", "off": "off"}.get(mode, "on")
                fade_s = 12.0 if (fw_mode == "off" and gentle) else (1.5 if fw_mode != "off" else 0.3)
                await self.send_json({"type": "set_lights", "mode": fw_mode, "fade_s": fade_s})
                log.info("Lights: %s (fade %.1f s) by voice", fw_mode, fade_s)
                done = {"night": "The night light is on.",
                        "on": "The lights are back to the normal glow.",
                        "off": "The lights are fading out." if gentle else "The lights are off."}[fw_mode]
                await provider.send_tool_result(call_id, tool_name, done)
                return

            # 0b. "Brightness to max" / "dim the lights": T2 saves it, still within its power cap
            if tool_name == "set_brightness":
                try:
                    pct = max(5, min(100, int(round(float(tool_args.get("pct", 100))))))
                except (TypeError, ValueError):
                    pct = 100
                await self.send_json({"type": "set_brightness", "pct": pct})
                log.info("Brightness set to %d%% by voice", pct)
                await provider.send_tool_result(call_id, tool_name, f"Light brightness set to {pct} percent.")
                return

            # 0. "What happened?" / "status report": read waiting agent notes and clear T2's glow
            if tool_name == "get_agent_updates":
                notes, self._held_results = self._held_results, []
                if notes:
                    await self.send_json({"type": "task", "state": "none", "progress": 0.0})
                log.info("Agent updates read in conversation (%d)", len(notes))
                await provider.send_tool_result(
                    call_id, tool_name, " ".join(notes) if notes else "No new updates from the user's agents.")
                return

            # 1. Explicit local tool call from Gemini Live
            if tool_name and tool_name != "ask_agent" and not to_junto:
                res = await self._exec_named_skill(tool_name, tool_args)
                await self.apply_skill_result(res)
                await provider.send_tool_result(call_id, tool_name, res.reply)
                return

            # 2. Extract request text (either explicit ask_agent arg or latest user transcript)
            request = str(tool_args.get("request", "")).strip() if tool_args else ""
            if not request:
                await asyncio.sleep(0.25)  # let final transcript delta settle
                request = self.memory.latest_user()
            if not request:
                await provider.send_tool_result(call_id, tool_name or "agent", "I didn't catch the request.")
                return

            # 3. Check fast local skills first (weather, timer, alarm, reminder, volume, quiet/night)
            local = SkillResult(False) if to_junto else await self.skills.try_match_text(request, current_volume=self.volume_pct)
            if local.handled:
                await self.apply_skill_result(local)
                await provider.send_tool_result(call_id, tool_name or "local", local.reply)
                return

            # 4. Route EVERYTHING ELSE directly to the Agent (Hermes / OpenAI-compatible)!
            await self.send_json({"type": "task", "state": "running", "progress": 0.12})
            await self.set_state("working")

            async def on_progress(label: str, prog: float) -> None:
                self._last_activity = time.monotonic()
                await self.send_json({"type": "task", "state": "running", "progress": round(prog, 2)})
                await provider.send_progress(call_id, label)

            # T2's default agent, chosen in Junto, takes the general requests Hermes would get
            handed_off = False
            # "Ask Claude Code ..." goes to that agent, "ask Hermes ..." to Franklin's own, and
            # anything else to T2's default agent from Junto
            named = str((tool_args or {}).get("agent", "")).strip() if tool_name in ("", "ask_agent") else ""
            own = re.sub(r"[^a-z0-9]", "", named.lower()) in {
                re.sub(r"[^a-z0-9]", "", self.cfg.agent.name.lower()), "franklin"}
            default = (None if own or to_junto or not self.junto.enabled or tool_name not in ("", "ask_agent")
                       else (self.junto.find_agent(named) if named else None) or self.junto.default_agent())
            if default:
                target = str(default.get("name", "agent"))
                log.info("Asking T2's default agent %s in Junto", target)
                result = await self.junto.ask_agent_dm(default, request, on_progress=on_progress)
                if default.get("kind") in CODING_KINDS:
                    handed_off = True
                    await self._agent_started(target)
                    # Nothing left to talk about: close right after "fx is on it", so the
                    # working animation shows instead of T2 listening
                    self._command_turn, self._conversational = True, False
                    self._cmd_at = time.monotonic()
            elif to_junto and self._junto_busy:
                # A second request while one is out is usually a correction ("don't have Hermes do
                # the calendar"): pass it along, but let the first wait read the answer, or both
                # waits pick up the same reply and it gets read twice.
                await self.junto.tell(request)
                log.info("Passed a follow-up to %s", self.cfg.junto.agent_name)
                result = (f"Passed that along to {self.cfg.junto.agent_name}; its answer to both is "
                          f"still on the way.")
            elif to_junto:
                log.info("Asking %s in Junto", self.cfg.junto.agent_name)
                self._junto_busy = True
                try:
                    result = await self.junto.ask(request, on_progress=on_progress)
                finally:
                    self._junto_busy = False
                log.info("%s answered (%d chars)", self.cfg.junto.agent_name, len(result))
            else:
                result = await self.agent.ask(request, recent_turns=self.memory.turns, on_progress=on_progress)
            self._last_activity = time.monotonic()

            if self.quiet_mode:
                self._held_results.append(result)
                await self.send_json({"type": "task", "state": "ready", "progress": 1.0})
                await self.set_state("idle")
                await provider.send_tool_result(call_id, tool_name or "ask_agent",
                                                "Done. Result saved in quiet mode.")
            elif self._provider is provider and handed_off:
                # It only took the task: the working animation runs until it pings T2
                await provider.send_tool_result(call_id, tool_name or "ask_agent", result)
            elif self._provider is provider:
                await self.send_json({"type": "task", "state": "done", "progress": 1.0})
                await provider.send_tool_result(call_id, tool_name or "ask_agent", result)
                await asyncio.sleep(4.0)
                await self.send_json({"type": "task", "state": "none", "progress": 0.0})
            else:
                # Session closed while agent worked -> announce via classic TTS!
                await self.send_json({"type": "sound", "id": "done"})
                await self._speak_classic(result, tint="done")
                await self.send_json({"type": "task", "state": "none", "progress": 0.0})

        except asyncio.CancelledError:
            await self.send_json({"type": "task", "state": "none", "progress": 0.0})
            raise
        except Exception as e:
            log.warning("Agent job failed: %s", e)
            await self.send_json({"type": "task", "state": "failed", "progress": 0.0})
            await provider.send_tool_result(call_id, tool_name or "ask_agent",
                                            f"I couldn't reach {target}: {e}")
        finally:
            self._active_jobs.pop(key, None)

    async def _exec_named_skill(self, name: str, args: dict) -> SkillResult:
        if name == "get_weather":
            return await self.skills.get_weather(str(args.get("location", "")))
        if name == "set_timer":
            return self.skills.set_timer(int(args.get("seconds", 0)), str(args.get("label", "Timer")))
        if name == "cancel_timer":
            return self.skills.cancel_timer(str(args.get("label", "")))
        if name == "set_alarm":
            return self.skills.set_alarm(
                int(args.get("seconds_from_now", 0)),
                str(args.get("display_time", "")),
                str(args.get("label", "Alarm")),
            )
        if name == "set_reminder":
            return self.skills.set_reminder(str(args.get("text", "")), int(args.get("seconds_from_now", 0)))
        if name == "set_volume":
            return self.skills.set_volume(int(args.get("pct", self.volume_pct)))
        return SkillResult(False)

    # ── Classic Turn-Based Pipeline ──────────────────────────────────────────

    async def _finish_classic_turn(self) -> None:
        self._classic_listening = False
        await self.send_json({"type": "stream_ctrl", "streaming": False})
        pcm = bytes(self._classic_buf)
        self._classic_buf.clear()
        if len(pcm) < 3200:  # < 100 ms
            await self.set_state("idle")
            return

        await self.set_state("transcribing")
        try:
            text = await self.speech.transcribe(pcm, wake_name=self.cfg.name)
        except Exception as e:
            log.warning("Classic STT error: %s", e)
            await self.send_json({"type": "sound", "id": "error"})
            await self.set_state("error")
            await asyncio.sleep(1.2)
            await self.set_state("idle")
            return

        if not text:
            await self.set_state("idle")
            return

        log.info("Classic heard: %r", text)
        self.memory.add("user", text)

        # 1. Small known local tasks (weather, timers, alarms, reminders, volume, time, quiet/night)
        local = await self.skills.try_match_text(text, current_volume=self.volume_pct)
        if local.handled:
            await self.apply_skill_result(local)
            self.memory.add("assistant", local.reply)
            await self._speak_classic(local.reply)
            return

        # 2. Everything else -> straight to Agent!
        await self.set_state("working")
        await self.send_json({"type": "task", "state": "running", "progress": 0.15})

        async def on_progress(label: str, prog: float) -> None:
            await self.send_json({"type": "task", "state": "running", "progress": round(prog, 2)})

        try:
            reply = await self.agent.ask(text, recent_turns=self.memory.turns, on_progress=on_progress)
            self.memory.add("assistant", reply)
            if self.quiet_mode:
                self._held_results.append(reply)
                await self.send_json({"type": "task", "state": "ready", "progress": 1.0})
                await self.set_state("idle")
            else:
                await self.send_json({"type": "task", "state": "none", "progress": 0.0})
                await self._speak_classic(reply, tint="done")
        except Exception as e:
            log.warning("Agent failed: %s", e)
            await self.send_json({"type": "task", "state": "failed", "progress": 0.0})
            await self.send_json({"type": "sound", "id": "error"})
            await self._speak_classic(f"Sorry, I couldn't reach {self.cfg.agent.name}.", tint="failed")

    async def _begin_confirmed_turn(self, follow_up: bool, preroll: bytes = b"") -> None:
        # T2 holds back the chime and lights for a wake its less certain detector made, until Core
        # agrees it was "Franklin"; this tells it so (T2 ignores it when no such wake is pending).
        await self.send_json({"type": "wake_accept"})
        if self.mode == "duplex":
            ok = await self._start_duplex(follow_up=follow_up)
            if ok:
                if preroll and self._provider is not None:
                    await self._provider.send_audio(apply_gain_pcm16(preroll, self.cfg.duplex.mic_gain_db))
                return
        # Classic mode (or automatic duplex fallback)
        self._classic_buf.clear()
        if preroll:
            self._classic_buf.extend(preroll)
        self._classic_listening = True
        await self.set_state("listening")

    async def _finalize_stage2_wake(self) -> None:
        if not self._pending_wake_active:
            return
        self._pending_wake_active = False
        if self._pending_wake_timer and self._pending_wake_timer is not asyncio.current_task():
            self._pending_wake_timer.cancel()
        self._pending_wake_timer = None

        preroll = bytes(self._pending_wake_buf)
        self._pending_wake_buf.clear()
        barge_in = self._pending_wake_barge
        if len(preroll) < self._pending_wake_target_bytes:
            # The preroll is oldest-first, so a cut-off one is missing the wake word itself
            log.warning("Stage-2 preroll cut short: %d of %d bytes arrived in time",
                        len(preroll), self._pending_wake_target_bytes)

        if self.wake_confirmer and self.wake_confirmer.ready:
            loop = asyncio.get_running_loop()
            res = await loop.run_in_executor(None, self.wake_confirmer.verify, preroll, barge_in)
            if not res.accepted:
                await self.send_json({"type": "wake_reject"})
                return

        await self._begin_confirmed_turn(follow_up=False, preroll=preroll)

    # ── Incoming WebSocket message router ────────────────────────────────────

    async def handle_json(self, msg: dict) -> None:
        t = msg.get("type", "")

        if t == "hello":
            self.mode = msg.get("mode", self.cfg.voice_mode)
            self.volume_pct = int(msg.get("volume", 60))
            self.quiet_mode = bool(msg.get("quiet", False))
            self.muted = bool(msg.get("muted", False))
            log.info("T2 hello: mode=%s vol=%d%% muted=%s quiet=%s stage2=%s",
                     self.mode, self.volume_pct, self.muted, self.quiet_mode,
                     bool(self.wake_confirmer and self.wake_confirmer.ready))
            await self.set_state("idle")

        elif t == "wake":
            source = str(msg.get("source", "voice"))
            follow_up = bool(msg.get("follow_up", False))
            barge_in = bool(msg.get("barge_in", False))
            if barge_in:
                self._play_end = 0.0    # T2 stopped playing for the new wake
            preroll_ms = int(msg.get("preroll_ms", 1400))

            # Button taps & standby follow-ups skip Stage-2 (always instant & 100% intentional)
            need_stage2 = (
                source == "voice"
                and not follow_up
                and preroll_ms >= 300
                and self.wake_confirmer is not None
                and self.wake_confirmer.ready
            )
            if need_stage2:
                self._pending_wake_buf.clear()
                self._pending_wake_target_bytes = int(preroll_ms * 16000 / 1000) * 2
                self._pending_wake_barge = barge_in
                self._pending_wake_active = True
                if self._pending_wake_timer:
                    self._pending_wake_timer.cancel()

                async def _timeout_stage2() -> None:
                    # Normally the whole preroll lands in tens of ms and finalizes on its own;
                    # this only bounds a slow link. Too short a wait cuts off the end of the
                    # preroll, which is where the wake word is.
                    await asyncio.sleep(1.5)
                    if self._pending_wake_active:
                        await self._finalize_stage2_wake()

                self._pending_wake_timer = asyncio.create_task(_timeout_stage2())
                return

            await self._begin_confirmed_turn(follow_up=follow_up)

        elif t == "barge_in":
            log.info("T2 barge-in (%s): it stopped playback", msg.get("source", "?"))
            self._last_activity = time.monotonic()
            self._play_end = 0.0    # T2 stopped playing: let the mic through to the model again
            if self._provider is not None:
                await self._provider.interrupt()
            elif self._classic_turn_task and not self._classic_turn_task.done():
                self._classic_turn_task.cancel()
                self._classic_buf.clear()
                self._classic_listening = True

        elif t == "vad":
            speech = bool(msg.get("speech", False))
            self._user_speaking = speech
            self._vad_at = self._last_activity = time.monotonic()
            self._activity_src = f"T2 vad speech={speech}"
            if self._classic_listening:
                if speech:
                    if self._classic_silence_task:
                        self._classic_silence_task.cancel()
                        self._classic_silence_task = None
                else:
                    if self._classic_silence_task:
                        self._classic_silence_task.cancel()

                    async def _end_after_silence() -> None:
                        await asyncio.sleep(self.cfg.classic.end_silence_s)
                        if self._classic_listening:
                            self._classic_turn_task = asyncio.create_task(self._finish_classic_turn())

                    self._classic_silence_task = asyncio.create_task(_end_after_silence())

        elif t == "stop":
            cancel_all = bool(msg.get("cancel_all", False))
            self._classic_listening = False
            if self._classic_silence_task:
                self._classic_silence_task.cancel()
            if cancel_all:
                for task in list(self._active_jobs.values()):
                    task.cancel()
                self._active_jobs.clear()
                self.memory.reset()
                self.agent.reset_session()
                await self._close_duplex("user_cancel_all", enter_standby=False)
            elif self._provider is not None:
                await self._close_duplex("user_stop", enter_standby=False)

        elif t == "volume":
            self.volume_pct = int(msg.get("pct", self.volume_pct))

        elif t == "mute":
            self.muted = bool(msg.get("muted", False))
            if self.muted and self._provider is not None:
                await self._close_duplex("hw_muted", enter_standby=False)

        elif t == "read_held":
            texts, self._held_results = self._held_results, []
            await self.send_json({"type": "task", "state": "none", "progress": 0.0})
            if texts:
                await self._speak_classic(" ".join(texts), tint="done")

        elif t == "wifi_scan_result":
            if self._scan_fut and not self._scan_fut.done():
                nets = (msg.get("data") or {}).get("networks") or []
                self._scan_fut.set_result(nets)

        elif t == "config_saved":
            if self._cfg_fut and not self._cfg_fut.done():
                self._cfg_fut.set_result(bool(msg.get("ok", True)))

    def _note_mic_level(self, pcm16: bytes) -> None:
        """Count the user's voice in T2's uplink as activity, so a session can't close while they
        talk. Speech is anything well above a slowly tracked noise floor (T2's room noise sits near
        -70 dBFS and speech near -50 dBFS)."""
        now = time.monotonic()
        if now < self._play_end + ECHO_TAIL_S:
            return                              # T2 is talking: that's its own echo
        db = pcm16_dbfs(pcm16)
        floor = self._mic_floor_db
        # The floor follows quiet chunks down at once and drifts up slowly through sustained sound
        self._mic_floor_db = db if db < floor else floor + 0.002 * (db - floor)
        if self._model_replied:
            return                              # after a reply only transcribed words count
        if db > max(MIC_SPEECH_MIN_DB, floor + MIC_SPEECH_OVER_FLOOR_DB):
            self._last_activity = now
            self._activity_src = f"mic speech ({db:.0f} dBFS)"

    async def handle_audio(self, pcm16: bytes) -> None:
        if self._pending_wake_active:
            self._pending_wake_buf.extend(pcm16)
            if len(self._pending_wake_buf) >= self._pending_wake_target_bytes:
                await self._finalize_stage2_wake()
            return
        if self._provider is not None:
            self._note_mic_level(pcm16)
            # T2 streams the mic the whole time a session is open, silence included, so incoming
            # audio is not activity (that kept the session open until max_session_s). Speech is
            # tracked by T2's "vad" messages instead.
            if time.monotonic() < self._play_end + ECHO_TAIL_S:
                # While T2 plays the reply, its own voice leaks into the mic and the model takes it
                # for the user talking over it, cutting itself off. Send silence instead (keeping
                # the stream's timing); "Franklin" or the Action button still interrupt.
                pcm16 = bytes(len(pcm16))
            else:
                pcm16 = apply_gain_pcm16(pcm16, self.cfg.duplex.mic_gain_db)
            await self._provider.send_audio(pcm16)
        elif self._classic_listening:
            if len(self._classic_buf) < 16000 * 2 * 60:  # 60 s cap
                self._classic_buf.extend(pcm16)

    async def run(self) -> None:
        self.skills.start()
        try:
            async for raw in self.ws:
                if isinstance(raw, bytes):
                    await self.handle_audio(raw)
                else:
                    try:
                        await self.handle_json(json.loads(raw))
                    except json.JSONDecodeError:
                        log.warning("Ignoring malformed JSON from T2")
        except ConnectionClosed:
            pass
        finally:
            self.skills.stop()
            for task in list(self._active_jobs.values()):
                task.cancel()
            await self._close_duplex("device_disconnected", enter_standby=False)


async def run_server(cfg: CoreConfig, wake_confirmer: WakeConfirmer | None = None,
                     shared_sessions: set | None = None) -> None:
    """shared_sessions: the live T2 sessions, shared with the USB bridge so agent notifications
    also reach a T2 plugged into this computer."""
    confirmer = wake_confirmer if wake_confirmer is not None else WakeConfirmer(cfg.wake, wake_word=cfg.name)
    sessions: set[T2DeviceSession] = shared_sessions if shared_sessions is not None else set()

    pending_notes: list[tuple[str, str, str]] = []   # Notifications that arrived with no T2 online

    async def handle_notifier(ws: ServerConnection) -> None:
        """One agent notification: {"type":"notify","status":"done|failed","source":..,"message":..}"""
        try:
            msg = json.loads(await asyncio.wait_for(ws.recv(), timeout=10))
            if not isinstance(msg, dict) or msg.get("type") != "notify":
                raise ValueError("not a notify message")
        except (asyncio.TimeoutError, ValueError, TypeError, ConnectionClosed):
            await ws.close(4400, "Expected one notify message")
            return
        status = "failed" if str(msg.get("status", "")).lower() == "failed" else "done"
        source = " ".join(str(msg.get("source") or "Your agent").split())[:60] or "Your agent"
        message = " ".join(str(msg.get("message") or "").split())[:500]
        live = list(sessions)
        if live:
            await asyncio.gather(*(s.notify_agent(status, source, message) for s in live),
                                 return_exceptions=True)
        elif msg.get("queue") is False:
            # The sender tries another Core next (T2 may be on Wi-Fi there): don't hold a copy here
            log.info("Agent notification from %s: no T2 here, not queued", source)
            await ws.send(json.dumps({"ok": True, "delivered": 0, "queued": False}))
            await ws.close()
            return
        else:
            pending_notes.append((status, source, message))
            del pending_notes[:-10]
        log.info("Agent notification from %s (%s): %s", source, status,
                 f"sent to {len(live)} T2" if live else "queued until T2 connects")
        try:
            await ws.send(json.dumps({"ok": True, "delivered": len(live), "queued": not live}))
            await ws.close()
        except ConnectionClosed:
            pass

    async def deliver_pending(session: T2DeviceSession) -> None:
        await asyncio.sleep(3.0)                 # Let T2's hello land first
        while pending_notes and session in sessions:
            await session.notify_agent(*pending_notes.pop(0))

    async def handler(ws: ServerConnection) -> None:
        if cfg.token:
            auth = ws.request.headers.get("Authorization", "") if ws.request else ""
            expected = f"Bearer {cfg.token}"
            if not hmac.compare_digest(auth, expected):
                await ws.close(4401, "Unauthorized")
                return
        if ws.request and ws.request.path.split("?")[0].rstrip("/") == "/notify":
            await handle_notifier(ws)
            return
        log.info("T2 connected from %s", ws.remote_address)
        session = T2DeviceSession(ws, cfg, wake_confirmer=confirmer)
        sessions.add(session)
        if pending_notes:
            asyncio.create_task(deliver_pending(session))
        try:
            await session.run()
        finally:
            sessions.discard(session)
        log.info("T2 disconnected")

    log.info("Franklin Core listening on ws://%s:%d (mode=%s, duplex=%s, agent=%s, stage2=%s)",
             cfg.host, cfg.port, cfg.voice_mode, cfg.duplex.provider, cfg.agent.name, confirmer.ready)
    async with serve(handler, cfg.host, cfg.port, max_size=None, ping_interval=20, ping_timeout=15):
        await asyncio.Future()
