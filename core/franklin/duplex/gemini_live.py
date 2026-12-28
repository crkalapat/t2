"""Google Gemini Live API (BidiGenerateContent) full-duplex provider.

Streams 16 kHz mono PCM16 directly to Gemini Live, receives 24 kHz PCM audio and
resamples cleanly to 16 kHz for T2, supports native barge-in (`interrupted`), and
declares function tools for local skills + direct agent delegation (`ask_agent`).
"""

from __future__ import annotations

import asyncio
import base64
import json
import logging
import time
from typing import AsyncIterator

from websockets.asyncio.client import connect
from websockets.exceptions import ConnectionClosed

from ..audio_util import StreamingPCM16Resampler
from ..config import GeminiLiveCfg
from ..live_io import GEMINI_WS_BASE
from .base import DuplexEvent, DuplexProvider, SessionContext, build_system_instructions, closed_because

log = logging.getLogger("franklin.duplex.gemini_live")

def _request_tools(memory_files: list[str] | None = None) -> list[dict]:
    """Answering the user's agents in Junto."""
    def tool(name: str, description: str, required: tuple = (), **fields: str) -> dict:
        return {"name": name, "description": description, "parameters": {
            "type": "OBJECT", "properties": {k: {"type": "STRING", "description": v} for k, v in fields.items()},
            **({"required": list(required)} if required else {})}}

    who = "The agent the user named, if any"
    return [
        tool("whats_waiting", "What the user's agents need from them: approvals and questions. For \"what needs me?\", "
             "\"does anyone need me?\", \"what does it want?\" and when the user approves something you haven't described."),
        {"name": "decide_request", "description": "The user just said to approve or deny what an agent asked for.",
         "parameters": {"type": "OBJECT", "properties": {
             "decision": {"type": "STRING", "enum": ["approve", "deny"]},
             "agent": {"type": "STRING", "description": who}}, "required": ["decision"]}},
        tool("answer_request", "The user just answered a question an agent asked them. Their own words are sent.", agent=who),
        tool("whats_everyone_doing", "What each of the user's agents is doing right now. For \"what's everyone doing?\"."),
        tool("post_to_room", "Post a message from the user to a group room, as in \"tell the build room to ship it\".",
             ("room", "message"), room="The room they named", message="What to say there, in the user's words"),
        tool("last_reply", "The last thing an agent wrote, for \"what did Codex say?\". If it's long, give the short version.",
             ("agent",), agent="The agent they named"),
        {"name": "remember", "description": "Save one fact to the memory the user shares with all their agents, when they ask you to.",
         "parameters": {"type": "OBJECT", "properties": {
             "text": {"type": "STRING", "description": "One short fact, in the user's words"},
             "file": {"type": "STRING", "enum": memory_files or ["about-me", "preferences", "goals", "projects", "people"]}},
             "required": ["text", "file"]}},
        tool("forget", "Take something out of that memory, when the user asks you to.", ("about",), about="What to forget"),
        tool("recall", "Look something up in that memory, for \"what do you know about...?\"", about="What about; empty for everything"),
        {"name": "propose_goals", "description": "End of a check-in: prepare a change to the user's goals. Read them what it returns.",
         "parameters": {"type": "OBJECT", "properties": {
             "add": {"type": "ARRAY", "items": {"type": "STRING"}, "description": "New goals, in their words"},
             "remove": {"type": "ARRAY", "items": {"type": "STRING"}, "description": "Goals to take out, as written"}}}},
        tool("review_memories", "What the user's other AIs would like to add to that memory, one at a time. For \"any new memories?\"."),
        {"name": "decide_memory", "description": "The user just said to keep or skip the memory you read them.",
         "parameters": {"type": "OBJECT", "properties": {"keep": {"type": "BOOLEAN"}}, "required": ["keep"]}},
        tool("save_goals", "The user just said yes to the change propose_goals described."),
    ]


def tool_declarations(agent_name: str, junto_agent: str = "", other_agents: list[str] | None = None,
                      coding_agent: str = "fx", team_room: str = "", can_decide: bool = False,
                      talks_while_working: bool = True, memory_files: list[str] | None = None) -> list[dict]:
    named = ", ".join(other_agents or [])
    room = f" '{team_room}'" if team_room else ""
    coder = coding_agent or "fx"
    extra = [{
        "name": f"ask_{junto_agent.lower()}",
        "description": (
            f"Hand a request to {junto_agent}, the user's personal ChatGPT agent, when they ask for "
            f"{junto_agent} or ChatGPT by name. Its answer takes 15 to 60 seconds."
        ),
        "parameters": {
            "type": "OBJECT",
            "properties": {
                "request": {"type": "STRING", "description": f"The full request for {junto_agent}"},
            },
            "required": ["request"],
        },
    }] if junto_agent else []
    return [{
        "functionDeclarations": extra + (_request_tools(memory_files) if can_decide else []) + [
            {
                "name": "get_weather",
                "description": "The weather right now and today, or the forecast for one day up to two weeks ahead, in a city (or the user's own), with sunrise and sunset.",
                "parameters": {
                    "type": "OBJECT",
                    "properties": {
                        "location": {"type": "STRING", "description": "City name, empty for the user's own"},
                        "date": {"type": "STRING", "description": "YYYY-MM-DD, only for another day than today"},
                    },
                },
            },
            {
                "name": "set_timer",
                "description": "Set a countdown timer on the T2 speaker.",
                "parameters": {
                    "type": "OBJECT",
                    "properties": {
                        "seconds": {"type": "INTEGER", "description": "Duration in seconds"},
                        "label": {"type": "STRING", "description": "Optional label such as Pasta"},
                    },
                    "required": ["seconds"],
                },
            },
            {
                "name": "cancel_timer",
                "description": "Cancel timers, alarms or reminders.",
                "parameters": {
                    "type": "OBJECT",
                    "properties": {
                        "kind": {"type": "STRING", "enum": ["timer", "alarm", "reminder", "all"]},
                        "label": {"type": "STRING", "description": "Which one: its name, what it's about, or its time like 7 AM. Empty cancels every one of that kind."},
                    },
                    "required": ["kind"],
                },
            },
            {
                "name": "change_timer",
                "description": "Pause a running timer, go on with it, or change its time: \"pause the timer\", \"add five minutes to the pasta timer\".",
                "parameters": {
                    "type": "OBJECT",
                    "properties": {
                        "action": {"type": "STRING", "enum": ["pause", "resume"], "description": "Only to pause or go on"},
                        "add_seconds": {"type": "INTEGER", "description": "Time to add; negative takes time off"},
                        "set_seconds": {"type": "INTEGER", "description": "Instead: how much it should have left from now"},
                        "label": {"type": "STRING", "description": "Which one, if they said"},
                    },
                },
            },
            {
                "name": "list_timers",
                "description": "The timers, alarms and reminders that are set, with the time left or when they go off.",
                "parameters": {
                    "type": "OBJECT",
                    "properties": {"kind": {"type": "STRING", "enum": ["timer", "alarm", "reminder", "all"]}},
                },
            },
            {
                "name": "set_alarm",
                "description": "Set an alarm on the T2 speaker. Give time or in_seconds. For \"snooze\", set one 10 minutes from now unless they say how long.",
                "parameters": {
                    "type": "OBJECT",
                    "properties": {
                        "time": {"type": "STRING", "description": "Clock time as 24-hour HH:MM in the user's time zone, like 07:30 or 19:00. If they don't say AM or PM, use the next one that makes sense."},
                        "date": {"type": "STRING", "description": "YYYY-MM-DD, only if it's for a certain day"},
                        "in_seconds": {"type": "INTEGER", "description": "Instead of time, for \"in 20 minutes\""},
                        "repeat": {"type": "ARRAY", "items": {"type": "STRING", "enum": ["daily", "weekdays", "weekends", "sunday", "monday", "tuesday", "wednesday", "thursday", "friday", "saturday"]}, "description": "Only if it should repeat"},
                        "label": {"type": "STRING", "description": "Only if they named it"},
                    },
                },
            },
            {
                "name": "set_reminder",
                "description": "Say something out loud later: \"remind me to...\". Give time or in_seconds.",
                "parameters": {
                    "type": "OBJECT",
                    "properties": {
                        "text": {"type": "STRING", "description": "What to remind them to do, like \"check the oven\""},
                        "time": {"type": "STRING", "description": "Clock time as 24-hour HH:MM in the user's time zone, like 07:30 or 19:00. If they don't say AM or PM, use the next one that makes sense."},
                        "date": {"type": "STRING", "description": "YYYY-MM-DD, only if it's for a certain day"},
                        "in_seconds": {"type": "INTEGER", "description": "Instead of time, for \"in 20 minutes\""},
                        "repeat": {"type": "ARRAY", "items": {"type": "STRING", "enum": ["daily", "weekdays", "weekends", "sunday", "monday", "tuesday", "wednesday", "thursday", "friday", "saturday"]}, "description": "Only if it should repeat"},
                    },
                    "required": ["text"],
                },
            },
            {
                "name": "save_routine",
                "description": "Make or change a routine: something the user can say, and what you then do. \"When I say movie time, dim the lights and turn on do not disturb\", \"every weekday at 7, tell me the weather\".",
                "parameters": {
                    "type": "OBJECT",
                    "properties": {
                        "name": {"type": "STRING", "description": "What they'll say to start it. If they didn't choose one, a short name that fits"},
                        "steps": {"type": "STRING", "description": "Everything it should do, in order, in plain words"},
                        "time": {"type": "STRING", "description": "Only if it should also start by itself: 24-hour HH:MM in the user's time zone"},
                        "repeat": {"type": "ARRAY", "items": {"type": "STRING", "enum": ["daily", "weekdays", "weekends", "sunday", "monday", "tuesday", "wednesday", "thursday", "friday", "saturday"]}, "description": "With time: which days"},
                    },
                    "required": ["name", "steps"],
                },
            },
            {
                "name": "run_routine",
                "description": "Start one of the user's routines. It returns what to do.",
                "parameters": {"type": "OBJECT", "properties": {"name": {"type": "STRING"}}, "required": ["name"]},
            },
            {
                "name": "list_routines",
                "description": "The user's routines and what each one does.",
                "parameters": {"type": "OBJECT", "properties": {}},
            },
            {
                "name": "delete_routine",
                "description": "Delete one of the user's routines, or with keep_name true only stop it from starting by itself.",
                "parameters": {"type": "OBJECT", "properties": {
                    "name": {"type": "STRING"}, "keep_name": {"type": "BOOLEAN"}}, "required": ["name"]},
            },
            {
                "name": "stop_task",
                "description": "Make an agent stop working on what the user gave it: \"stop\", \"tell Codex to stop\", \"cancel what Dot is doing\". Not for timers.",
                "parameters": {"type": "OBJECT", "properties": {
                    "agent": {"type": "STRING", "description": "Only the agent they named. Empty if they didn't"}}},
            },
            {
                "name": "do_not_disturb",
                "description": "Turn do not disturb (quiet mode) on or off. While it's on, finished agents and notifications only show as lights. Alarms, timers and reminders still sound.",
                "parameters": {"type": "OBJECT", "properties": {"on": {"type": "BOOLEAN"}}, "required": ["on"]},
            },
            {
                "name": "set_volume",
                "description": "Change how loud T2 is, only when the user asks. For \"louder\", \"turn it up\" or \"turn it down a bit\" use change; it knows the volume now. Use pct only when they say a number, \"max\" or \"half\".",
                "parameters": {
                    "type": "OBJECT",
                    "properties": {
                        "change": {"type": "STRING", "enum": ["louder", "quieter"]},
                        "pct": {"type": "INTEGER", "description": "0-100"},
                    },
                },
            },
            {
                "name": "ask_team",
                "description": (
                    f"Hand work to the user's agents in Junto in one go: a coding task for {coder} "
                    f"(their default coding agent) and/or a request for {junto_agent or 'their personal agent'} "
                    f"(their personal agent: calendar, email, web, personal stuff). Use it whenever the user "
                    f"mentions {coder} or 'my coding agent', or asks for {coder} and "
                    f"{junto_agent or 'their personal agent'} together. A request for one goes to its own chat, "
                    f"for both to their team room{room}. {coder} pings T2 when its code "
                    f"is done; the other answer comes back here in 15 to 60 seconds."
                ),
                "parameters": {
                    "type": "OBJECT",
                    "properties": {
                        "coding_request": {"type": "STRING", "description": f"The full coding task for {coder}, or empty"},
                        "dot_request": {"type": "STRING", "description": f"The full request for {junto_agent or 'their personal agent'}, or empty"},
                    },
                },
            },
            {
                "name": "set_lights",
                "description": (
                    "Control T2's own light. mode night_light: a bright warm yellow night light. "
                    "mode on: back to the normal soft white glow (\"turn on the lights\"). mode off: "
                    "lights off (\"turn off the lights\"). Set gentle true to fade out slowly: always "
                    "for good night (including when the user says good night before your name, as in "
                    "\"good night Franklin\") and for \"turn off the night light\". For good night, "
                    "call this with mode off and gentle true, then just say good night briefly."
                ),
                "parameters": {
                    "type": "OBJECT",
                    "properties": {
                        "mode": {"type": "STRING", "enum": ["night_light", "on", "off"]},
                        "gentle": {"type": "BOOLEAN", "description": "Fade out slowly (good night)"},
                    },
                    "required": ["mode"],
                },
            },
            {
                "name": "set_brightness",
                "description": (
                    "Set the brightness of T2's light ring, 5 to 100 percent. Use 100 for max or "
                    "brightest, about 20 for dim. For brighter or dimmer without a number, change it "
                    "by about 25 points."
                ),
                "parameters": {
                    "type": "OBJECT",
                    "properties": {
                        "pct": {"type": "INTEGER", "description": "Brightness percent, 5-100"},
                        "keep": {"type": "BOOLEAN", "description": "Only if they say always or from now on: "
                                                                   "dimming at night otherwise ends in the morning"},
                    },
                    "required": ["pct"],
                },
            },
            {
                "name": "get_agent_updates",
                "description": (
                    "A status report: what the user's AI agents finished and what came of it, what they are "
                    "working on, and what needs the user. Call this whenever the user asks what happened, what's the status, "
                    "for a status report, what changed, any updates, or whether an agent is done, or for a short request that sounds like \"status report\" "
                    "(\"crime stats report\", \"stats report\", \"status of court\"); then "
                    "tell them the updates briefly. Calling it clears T2's waiting light."
                ),
                "parameters": {"type": "OBJECT", "properties": {}},
            },
            {
                "name": "record_wake_words",
                "description": (
                    "Record 30 seconds of T2's microphone to a WAV file on the user's laptop for "
                    "wake-word training. Only works when T2 is connected to the laptop over USB; "
                    "otherwise say you can't save the recording. Use this when the user asks to "
                    "record wake words, record wake-word training samples, or record themselves "
                    "saying Franklin. During the 30 seconds they should say Franklin about eight times."
                ),
                "parameters": {"type": "OBJECT", "properties": {}},
            },
            {
                "name": "ask_agent",
                "description": (
                    f"Route any personal, web-search, calendar, email, notes, to-do, smart-home, "
                    f"coding, or multi-step task to the user's agent."
                    + (" Say \"On it\" first, without naming who does it unless the user did." if talks_while_working else "")
                    + (f" If the user names one of their agents ({named}), put that name in agent; "
                       f"otherwise leave agent empty." if named else "")
                ),
                "parameters": {
                    "type": "OBJECT",
                    "properties": {
                        "request": {"type": "STRING", "description": "The full user request to hand to the agent"},
                        "agent": {"type": "STRING", "description": "Only an agent whose name the user just said. Never one you mentioned yourself, such as in a status report. Otherwise leave it empty."},
                        "with_agent": {"type": "STRING", "description": "Only when the user wants two agents to work on it together, or one to talk to the other (\"have Codex and Claude Code sort it out\"): the second one they named."},
                    },
                    "required": ["request"],
                },
            },
        ]
    }]


ENGLISH = ("\n\nThe user talks to you in English, often from across the room. If you seem to hear another language, or words that "
           "make no sense here, you misheard: take it as the English request that sounds most like it and fits the conversation, "
           "or if you can't tell, ask \"Sorry, say that again?\" Never answer the wrong words as if they were meant.")


def names_to_know(ctx: SessionContext) -> list[str]:
    """What the user says that no dictionary has."""
    names = [ctx.assistant_name, "Junto", "T2", ctx.junto_agent, ctx.coding_agent, ctx.agent_name, *ctx.other_agents, ctx.team_room]
    return list(dict.fromkeys(name.strip()[:60] for name in names if name and name.strip()))[:50]


MORE_CALLS_S = 0.12      # after a tool call, for the next one it makes along with it
TOGETHER_S = 0.5         # ...and for the results of those, so they go back together
PATIENT_MS = 2800        # longer than Core ever waits (franklin/turn.py), so Core decides


class GeminiLiveProvider(DuplexProvider):
    name = "gemini_live"
    marks_reply_end = True
    can_end_turn = True

    def __init__(self, cfg: GeminiLiveCfg, ws_connect=None):
        self.cfg = cfg
        self._ws_connect = ws_connect or connect
        self._ws = None
        self._ready = False
        self._closing = False
        self._pending_audio: list[bytes] = []
        self._resampler = StreamingPCM16Resampler(24000, 16000)
        self._calls: dict[str, float] = {}          # called and not answered yet: when
        self._results: list[dict] = []              # waiting for the others called with them
        self._results_task: asyncio.Task | None = None

    async def _send(self, payload: dict) -> None:
        if self._ws is None:
            return
        try:
            await self._ws.send(json.dumps(payload))
        except ConnectionClosed:
            pass

    async def connect(self, ctx: SessionContext) -> None:
        if not self.cfg.api_key:
            raise RuntimeError(f"Missing {self.cfg.api_key_env} for Gemini Live")

        url = f"{GEMINI_WS_BASE}?key={self.cfg.api_key}"
        self._ws = await self._ws_connect(
            url,
            max_size=None,
            open_timeout=10,
            ping_interval=20,
            close_timeout=3,
        )

        try:
            model_name = self.cfg.model
            if not model_name.startswith("models/"):
                model_name = f"models/{model_name}"

            setup_msg = {
                "setup": {
                    "model": model_name,
                    "generationConfig": {
                        "responseModalities": ["AUDIO"],
                        "speechConfig": {
                            "voiceConfig": {
                                "prebuiltVoiceConfig": {"voiceName": self.cfg.voice}
                            }
                        },
                    },
                    "systemInstruction": {
                        "parts": [{"text": build_system_instructions(ctx) + (ENGLISH if self.cfg.language.startswith("en") else "")}]
                    },
                    "tools": tool_declarations(ctx.agent_name, ctx.junto_agent, ctx.other_agents,
                                               ctx.coding_agent, ctx.team_room, ctx.can_decide,
                                               memory_files=ctx.memory_files),
                    # Transcribe the user: words, unlike mic level or T2's VAD, mean they were
                    # really talking. They only arrive once the user stops.
                    # The language and the names also steer what it understands: see tests/test_hearing.py
                    "inputAudioTranscription": {
                        **({"languageCodes": [self.cfg.language]} if self.cfg.language else {}),
                        "customVocabulary": names_to_know(ctx),
                    },
                    # Its default gives up on "the story of the, uh..." after about a second
                    "realtimeInputConfig": {
                        "automaticActivityDetection": {
                            "endOfSpeechSensitivity": "END_SENSITIVITY_LOW",
                            "silenceDurationMs": max(self.cfg.end_silence_ms, PATIENT_MS if self.patient else 0),
                        }
                    },
                }
            }
            await self._send(setup_msg)

            # Seed brief conversation history after setup when resuming a follow-up
            if ctx.history:
                turns = []
                for role, text in ctx.history[-12:]:
                    if text.strip():
                        turns.append({
                            "role": "user" if role == "user" else "model",
                            "parts": [{"text": text.strip()}],
                        })
                if turns:
                    await self._send({"clientContent": {"turns": turns, "turnComplete": False}})
        except BaseException:
            # Setup errors happen after ws_connect has returned a live socket.
            await self.close("connect_failed")
            raise

    async def send_audio(self, pcm16_16k: bytes) -> None:
        if self._closing or not pcm16_16k:
            return
        if not self._ready:
            if len(self._pending_audio) < 400:
                self._pending_audio.append(pcm16_16k)
            return
        # "audio", not the old "mediaChunks": current Live models ignore mediaChunks without an
        # error, so the session opens but never hears anything.
        await self._send_audio_now(pcm16_16k)

    async def _send_audio_now(self, pcm16_16k: bytes) -> None:
        await self._send({
            "realtimeInput": {
                "audio": {
                    "mimeType": "audio/pcm;rate=16000",
                    "data": base64.b64encode(pcm16_16k).decode("ascii"),
                }
            }
        })

    async def end_turn(self) -> None:
        if self._ready and not self._closing:
            await self._send({"realtimeInput": {"audioStreamEnd": True}})     # audio may simply follow again

    async def interrupt(self) -> None:
        # Gemini Live detects barge-in automatically on incoming user audio frames.
        return

    async def send_progress(self, call_id: str, text: str) -> None:
        # Gemini Live waits for toolResponse; silent progress is shown on T2's gold LED ring.
        return

    async def send_tool_result(self, call_id: str, tool_name: str, result_text: str) -> None:
        if not self._ready or self._closing:
            return
        self._results.append({"id": call_id, "name": tool_name or "ask_agent", "response": {"result": result_text}})
        called = self._calls.pop(call_id, None)
        if self._results_task is None:
            self._results_task = asyncio.create_task(self._send_results(called or 0.0))

    async def send_tool_update(self, call_id: str, tool_name: str, text: str) -> bool:
        # A call can have several responses. It says each one as soon as it isn't talking (tried 2026-12-28)
        return await self._respond(call_id, tool_name, text, scheduling="WHEN_IDLE", willContinue=True)

    async def end_tool(self, call_id: str, tool_name: str) -> None:
        await self._respond(call_id, tool_name, "Done. The user has heard it all.", scheduling="SILENT")

    async def _respond(self, call_id: str, tool_name: str, text: str, **how) -> bool:
        if not self._ready or self._closing or not call_id:
            return False
        self._calls.pop(call_id, None)              # the results of others needn't wait for this one
        await self._send({"toolResponse": {"functionResponses": [
            {"id": call_id, "name": tool_name or "ask_agent", "response": {"result": text}, **how}]}})
        return True

    async def _send_results(self, called: float) -> None:
        """It makes several calls a few hundredths of a second apart, and talks after each message with results. So
        wait a moment for more calls, and a little longer for the results of those."""
        now = time.monotonic
        while now() - called < MORE_CALLS_S or (
                now() - called < TOGETHER_S and any(abs(called - at) < TOGETHER_S for at in self._calls.values())):
            await asyncio.sleep(0.02)
        self._results_task = None
        results, self._results = self._results, []
        if results and not self._closing:
            await self._send({"toolResponse": {"functionResponses": results}})

    async def close(self, reason: str = "client_close") -> None:
        if self._closing:
            return
        self._closing = True
        if self._results_task is not None:
            self._results_task.cancel()
        if self._ws is not None:
            try:
                await asyncio.wait_for(self._ws.close(), timeout=2.0)
            except Exception:
                pass

    async def events(self) -> AsyncIterator[DuplexEvent]:
        assert self._ws is not None
        try:
            async for raw in self._ws:
                ev = json.loads(raw)

                if "setupComplete" in ev:
                    # Drain at the direct-send layer while _ready stays false. Audio arriving
                    # during an awaited write is appended and handled in FIFO order by the loop.
                    while self._pending_audio:
                        pending, self._pending_audio = self._pending_audio, []
                        for chunk in pending:
                            await self._send_audio_now(chunk)
                    self._ready = True
                    yield DuplexEvent(kind="ready")
                    continue

                # Gemini's own speech detector: the user started or stopped talking
                va = ev.get("voiceActivity")
                if va and va.get("type") in ("ACTIVITY_START", "ACTIVITY_END"):
                    yield DuplexEvent(kind="user_activity", text="start" if va["type"] == "ACTIVITY_START" else "end")

                sc = ev.get("serverContent")
                if sc:
                    if sc.get("interrupted"):
                        yield DuplexEvent(kind="interrupted")

                    in_tr = sc.get("inputTranscription", {}).get("text")
                    if in_tr:
                        yield DuplexEvent(kind="transcript", role="user", text=in_tr)
                    out_tr = sc.get("outputTranscription", {}).get("text")
                    if out_tr:
                        yield DuplexEvent(kind="transcript", role="assistant", text=out_tr)

                    mt = sc.get("modelTurn") or {}
                    for part in mt.get("parts", []):
                        inline = part.get("inlineData")
                        if inline and str(inline.get("mimeType", "")).startswith("audio/pcm"):
                            pcm24 = base64.b64decode(inline.get("data", ""))
                            if pcm24:
                                pcm16 = self._resampler.process(pcm24)
                                if pcm16:
                                    yield DuplexEvent(kind="audio", audio_pcm16=pcm16)
                        elif part.get("text"):
                            yield DuplexEvent(kind="transcript", role="assistant", text=part["text"])

                    if sc.get("generationComplete") or sc.get("turnComplete"):
                        yield DuplexEvent(kind="reply_end")

                tc = ev.get("toolCall")
                if tc:
                    self._calls.update({str(fc.get("id", "")): time.monotonic() for fc in tc.get("functionCalls", [])})
                    for fc in tc.get("functionCalls", []):
                        yield DuplexEvent(
                            kind="tool_call",
                            call_id=fc.get("id", ""),
                            tool_name=fc.get("name", ""),
                            tool_args=fc.get("args") or {},
                        )

                # Speech during a pending tool call makes Gemini drop it and ignore the late result
                for cid in (ev.get("toolCallCancellation") or {}).get("ids") or []:
                    self._calls.pop(str(cid), None)
                    yield DuplexEvent(kind="tool_cancelled", call_id=str(cid))

        except ConnectionClosed as e:
            if not self._closing:
                yield DuplexEvent(kind="closed", reason=closed_because(e))
        finally:
            self._ready = False
            # Do not mark the provider closed before the server's close() call.
