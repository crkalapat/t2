"""Franklin Link WebSocket Server — bridges T2 (ESP32-S3) to pluggable Duplex
models (GPT-Live / Gemini Live), local skills, and direct Agent routing.
"""

from __future__ import annotations

import asyncio
import datetime as dt
import hmac
import json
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
from .junto import JuntoClient
from .wake_confirm import WakeConfirmer

log = logging.getLogger("franklin.server")

# How long after T2 finishes playing to keep its echo out of the model's input (room tail)
ECHO_TAIL_S = 0.3
# Silence allowed after a wake before the user's first request is answered (thinking pauses)
FIRST_ASK_S = 8.0
# Uplink chunks this loud (and this far over the noise floor) count as the user talking
MIC_SPEECH_MIN_DB = -60.0
MIC_SPEECH_OVER_FLOOR_DB = 10.0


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
        self._mic_floor_db = -70.0              # running noise floor of T2's uplink
        self._play_end = 0.0                    # when T2 will finish playing the audio sent so far
        self._user_speaking = False             # T2's voice activity: never hang up mid-sentence
        self._vad_at = 0.0
        self._active_jobs: dict[str, asyncio.Task] = {}
        self._held_results: list[str] = []      # Quiet mode waiting announcements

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
        want = "speaking" if playing else ("working" if self._active_jobs else "listening")
        if self._state in ("speaking", "working", "listening") and self._state != want:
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
            agent_name=self.cfg.agent.name,
            now_str=dt.datetime.now().strftime("%A, %B %d, %Y, %I:%M %p"),
            location=self.cfg.location,
            units=self.cfg.units,
            extra_instructions=self.cfg.extra_instructions,
            follow_up=follow_up,
            history=list(self.memory.turns),
            junto_agent=self.cfg.junto.agent_name if self.junto.enabled else "",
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
        await self.send_json({"type": "live", "active": True, "standby": False})
        self._provider_task = asyncio.create_task(self._duplex_reader(provider))
        self._linger_task = asyncio.create_task(self._duplex_watchdog())
        return True

    async def _close_duplex(self, reason: str, enter_standby: bool = True) -> None:
        if self._provider is not None:
            log.info("Duplex session closing (%s)", reason)
        provider, self._provider = self._provider, None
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
                # Until the model has answered, the user may still be finding their words
                # ("Franklin... uh... what's..."), so allow a thinking pause; once it has replied,
                # close the configured linger after its reply ends.
                # A reply to the bare name ("Yeah?") must not start the short close either, so the
                # session also stays open at least FIRST_ASK_S from the wake.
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
            self.memory.add(ev.role or "assistant", ev.text)

        elif ev.kind == "user_activity":
            # The model heard the user start or stop talking. T2 only reports speech edges, so
            # speech that began before the wake (one breath: "Franklin, ask...") never shows there.
            self._user_speaking = ev.text == "start"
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

            if to_junto and self._junto_busy:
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
            if self._held_results:
                text = self._held_results.pop(0)
                if not self._held_results:
                    await self.send_json({"type": "task", "state": "none", "progress": 0.0})
                await self._speak_classic(text, tint="done")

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


async def run_server(cfg: CoreConfig, wake_confirmer: WakeConfirmer | None = None) -> None:
    confirmer = wake_confirmer if wake_confirmer is not None else WakeConfirmer(cfg.wake, wake_word=cfg.name)

    async def handler(ws: ServerConnection) -> None:
        if cfg.token:
            auth = ws.request.headers.get("Authorization", "") if ws.request else ""
            expected = f"Bearer {cfg.token}"
            if not hmac.compare_digest(auth, expected):
                await ws.close(4401, "Unauthorized")
                return
        log.info("T2 connected from %s", ws.remote_address)
        session = T2DeviceSession(ws, cfg, wake_confirmer=confirmer)
        await session.run()
        log.info("T2 disconnected")

    log.info("Franklin Core listening on ws://%s:%d (mode=%s, duplex=%s, agent=%s, stage2=%s)",
             cfg.host, cfg.port, cfg.voice_mode, cfg.duplex.provider, cfg.agent.name, confirmer.ready)
    async with serve(handler, cfg.host, cfg.port, max_size=None, ping_interval=20, ping_timeout=15):
        await asyncio.Future()
