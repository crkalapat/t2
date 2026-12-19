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
from typing import AsyncIterator

from websockets.asyncio.client import connect
from websockets.exceptions import ConnectionClosed

from ..audio_util import resample_pcm16
from ..config import GeminiLiveCfg
from .base import DuplexEvent, DuplexProvider, SessionContext, build_system_instructions

log = logging.getLogger("franklin.duplex.gemini_live")

GEMINI_WS_BASE = (
    "wss://generativelanguage.googleapis.com/ws/"
    "google.ai.generativelanguage.v1beta.GenerativeService.BidiGenerateContent"
)


def _tool_declarations(agent_name: str, junto_agent: str = "", other_agents: list[str] | None = None) -> list[dict]:
    named = ", ".join(other_agents or [])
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
        "functionDeclarations": extra + [
            {
                "name": "get_weather",
                "description": "Get current weather and today's forecast for a city (or the user's default city).",
                "parameters": {
                    "type": "OBJECT",
                    "properties": {"location": {"type": "STRING", "description": "City name, empty for default"}},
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
                "description": "Cancel active timer(s).",
                "parameters": {
                    "type": "OBJECT",
                    "properties": {"label": {"type": "STRING", "description": "Optional timer label; empty cancels all"}},
                },
            },
            {
                "name": "set_alarm",
                "description": "Set an alarm on the T2 speaker.",
                "parameters": {
                    "type": "OBJECT",
                    "properties": {
                        "seconds_from_now": {"type": "INTEGER"},
                        "display_time": {"type": "STRING", "description": "Human readable time like 7:30 AM"},
                        "label": {"type": "STRING"},
                    },
                    "required": ["seconds_from_now", "display_time"],
                },
            },
            {
                "name": "set_reminder",
                "description": "Schedule a spoken reminder after a delay.",
                "parameters": {
                    "type": "OBJECT",
                    "properties": {
                        "text": {"type": "STRING"},
                        "seconds_from_now": {"type": "INTEGER"},
                    },
                    "required": ["text", "seconds_from_now"],
                },
            },
            {
                "name": "set_volume",
                "description": "Set T2 speaker volume percentage (0-100).",
                "parameters": {
                    "type": "OBJECT",
                    "properties": {"pct": {"type": "INTEGER"}},
                    "required": ["pct"],
                },
            },
            {
                "name": "ask_team",
                "description": (
                    "Hand work to the user's team room in Junto in one go: a coding task for fx (their "
                    "fast coding agent, working in the T2 project) and/or a request for Dot (their "
                    "ChatGPT agent: calendar, email, web, personal stuff). Use it whenever the user "
                    "mentions fx or 'my coding agent', or asks for fx and Dot together. fx pings T2 "
                    "itself when its code is done; Dot's answer comes back here in 15 to 60 seconds. "
                    "Say a quick 'on it' first."
                ),
                "parameters": {
                    "type": "OBJECT",
                    "properties": {
                        "coding_request": {"type": "STRING", "description": "The full coding task for fx, or empty"},
                        "dot_request": {"type": "STRING", "description": "The full request for Dot, or empty"},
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
                    "properties": {"pct": {"type": "INTEGER", "description": "Brightness percent, 5-100"}},
                    "required": ["pct"],
                },
            },
            {
                "name": "get_agent_updates",
                "description": (
                    "Get the waiting updates from the user's AI agents (finished or failed tasks they "
                    "reported to T2). Call this whenever the user asks what happened, what's the status, "
                    "for a status report, what changed, any updates, or whether an agent is done; then "
                    "tell them the updates briefly. Calling it clears T2's waiting light."
                ),
                "parameters": {"type": "OBJECT", "properties": {}},
            },
            {
                "name": "ask_agent",
                "description": (
                    f"Route any personal, web-search, calendar, email, notes, to-do, smart-home, "
                    f"coding, or multi-step task straight to {agent_name}."
                    + (f" If the user names one of their agents ({named}), put that name in agent; "
                       f"otherwise leave agent empty." if named else "")
                ),
                "parameters": {
                    "type": "OBJECT",
                    "properties": {
                        "request": {"type": "STRING", "description": "The full user request to hand to the agent"},
                        "agent": {"type": "STRING", "description": "The agent the user named, if any"},
                    },
                    "required": ["request"],
                },
            },
        ]
    }]


class GeminiLiveProvider(DuplexProvider):
    name = "gemini_live"

    def __init__(self, cfg: GeminiLiveCfg, ws_connect=None):
        self.cfg = cfg
        self._ws_connect = ws_connect or connect
        self._ws = None
        self._ready = False
        self._closing = False
        self._pending_audio: list[bytes] = []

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
                    "parts": [{"text": build_system_instructions(ctx)}]
                },
                "tools": _tool_declarations(ctx.agent_name, ctx.junto_agent, ctx.other_agents),
                # Transcribe the user: words, unlike mic level or T2's VAD, mean they are
                # really talking (Core holds the session open on them)
                "inputAudioTranscription": {},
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

    async def send_audio(self, pcm16_16k: bytes) -> None:
        if self._closing or not pcm16_16k:
            return
        if not self._ready:
            if len(self._pending_audio) < 400:
                self._pending_audio.append(pcm16_16k)
            return
        # "audio", not the old "mediaChunks": current Live models ignore mediaChunks without an
        # error, so the session opens but never hears anything.
        await self._send({
            "realtimeInput": {
                "audio": {
                    "mimeType": "audio/pcm;rate=16000",
                    "data": base64.b64encode(pcm16_16k).decode("ascii"),
                }
            }
        })

    async def interrupt(self) -> None:
        # Gemini Live detects barge-in automatically on incoming user audio frames.
        return

    async def send_progress(self, call_id: str, text: str) -> None:
        # Gemini Live waits for toolResponse; silent progress is shown on T2's gold LED ring.
        return

    async def send_tool_result(self, call_id: str, tool_name: str, result_text: str) -> None:
        if not self._ready or self._closing:
            return
        await self._send({
            "toolResponse": {
                "functionResponses": [{
                    "id": call_id,
                    "name": tool_name or "ask_agent",
                    "response": {"result": result_text},
                }]
            }
        })

    async def close(self, reason: str = "client_close") -> None:
        if self._closing:
            return
        self._closing = True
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
                    self._ready = True
                    yield DuplexEvent(kind="ready")
                    pending, self._pending_audio = self._pending_audio, []
                    for chunk in pending:
                        await self.send_audio(chunk)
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
                                pcm16 = resample_pcm16(pcm24, 24000, 16000)
                                yield DuplexEvent(kind="audio", audio_pcm16=pcm16)
                        elif part.get("text"):
                            yield DuplexEvent(kind="transcript", role="assistant", text=part["text"])

                tc = ev.get("toolCall")
                if tc:
                    for fc in tc.get("functionCalls", []):
                        yield DuplexEvent(
                            kind="tool_call",
                            call_id=fc.get("id", ""),
                            tool_name=fc.get("name", ""),
                            tool_args=fc.get("args") or {},
                        )

        except ConnectionClosed as e:
            if not self._closing:
                yield DuplexEvent(kind="closed", reason=f"connection_closed:{e.code}")
        finally:
            self._ready = False
            self._closing = True
