"""OpenAI GPT-Live (gpt-live-1.1) full-duplex provider.

Follows the exact OpenAI Live WebSocket protocol used in Tesseract v1's live_broker.py:
  - session.start / session.started / session.close / session.closed
  - session.input_audio.append / session.output_audio.delta (native 16 kHz PCM!)
  - session.input_transcript.delta / session.output_transcript.delta
  - session.delegation.created -> session.thinking.append / session.commentary.append
  - session.usage.updated
"""

from __future__ import annotations

import asyncio
import base64
import json
import logging
import uuid
from typing import AsyncIterator

from websockets.asyncio.client import connect
from websockets.exceptions import ConnectionClosed

from ..config import OpenAILiveCfg
from .base import DuplexEvent, DuplexProvider, SessionContext, build_system_instructions, closed_because

log = logging.getLogger("franklin.duplex.openai_live")

FOLLOW_UP_NOTE = (
    "The user continued speaking shortly after the last turn without saying your wake word. "
    "If it is addressed to you, continue the conversation; if it is background speech not meant for you, stay silent."
)


def _eid() -> str:
    return "evt_" + uuid.uuid4().hex[:20]


class OpenAILiveProvider(DuplexProvider):
    name = "openai_live"

    def __init__(self, cfg: OpenAILiveCfg, ws_connect=None):
        self.cfg = cfg
        self._ws_connect = ws_connect or connect
        self._ws = None
        self._ready = False
        self._closing = False
        self._pending_audio: list[bytes] = []

    async def _send(self, payload: dict) -> None:
        if self._ws is None:
            return
        payload.setdefault("event_id", _eid())
        try:
            await self._ws.send(json.dumps(payload))
        except ConnectionClosed:
            pass

    async def connect(self, ctx: SessionContext) -> None:
        if not self.cfg.api_key:
            raise RuntimeError(f"Missing {self.cfg.api_key_env} for OpenAI GPT-Live")

        self._ws = await self._ws_connect(
            self.cfg.url,
            additional_headers={"Authorization": f"Bearer {self.cfg.api_key}"},
            max_size=None,
            open_timeout=10,
            ping_interval=20,
            close_timeout=3,
        )

        try:
            items: list[dict] = []
            for role, text in ctx.history[-24:]:
                if not text.strip():
                    continue
                part_type = "input_text" if role == "user" else "output_text"
                items.append({
                    "type": "message",
                    "role": "user" if role == "user" else "assistant",
                    "content": [{"type": part_type, "text": text.strip()}],
                })
            if ctx.follow_up:
                items.append({
                    "type": "message",
                    "role": "developer",
                    "content": [{"type": "input_text", "text": FOLLOW_UP_NOTE}],
                })

            session_cfg: dict = {
                "model": self.cfg.model,
                "instructions": build_system_instructions(ctx),
                "audio": {
                    "format": {"type": "audio/pcm", "rate": 16000},
                    "output": {"voice": self.cfg.voice},
                },
                "delegation": {"type": "client", "acknowledgement_delay_ms": self.cfg.ack_delay_ms},
                "store": False,
                "safety_identifier": "t2-voice-puck",
            }
            if items:
                session_cfg["input"] = items

            await self._send({"type": "session.start", "session": session_cfg})
        except BaseException:
            # A socket opened before setup failed must not be leaked to the OS.
            await self.close("connect_failed")
            raise

    async def send_audio(self, pcm16_16k: bytes) -> None:
        if self._closing or not pcm16_16k:
            return
        if not self._ready:
            if len(self._pending_audio) < 400:
                self._pending_audio.append(pcm16_16k)
            return
        await self._send_audio_now(pcm16_16k)

    async def _send_audio_now(self, pcm16_16k: bytes) -> None:
        await self._send({
            "type": "session.input_audio.append",
            "audio": base64.b64encode(pcm16_16k).decode("ascii"),
        })

    async def interrupt(self) -> None:
        # GPT-Live automatically yields when user voice arrives; no extra event required.
        return

    async def send_progress(self, call_id: str, text: str) -> None:
        if self._ready and not self._closing:
            await self._send({
                "type": "session.thinking.append",
                "delegation_id": call_id,
                "content": text[:400],
            })

    async def send_tool_result(self, call_id: str, tool_name: str, result_text: str) -> None:
        if self._ready and not self._closing:
            await self._send({
                "type": "session.commentary.append",
                "delegation_id": call_id,
                "content": result_text[:1600],
            })

    async def close(self, reason: str = "client_close") -> None:
        if self._closing:
            return
        self._closing = True
        if self._ws is not None:
            if self._ready:
                await self._send({"type": "session.close"})
            try:
                await asyncio.wait_for(self._ws.close(), timeout=2.0)
            except Exception:
                pass

    async def events(self) -> AsyncIterator[DuplexEvent]:
        assert self._ws is not None
        try:
            async for raw in self._ws:
                ev = json.loads(raw)
                t = ev.get("type", "")

                if t == "session.started":
                    # Keep send_audio() buffering while each pending drain awaits. New chunks
                    # join _pending_audio, and the loop sends them after all older audio. There
                    # is no await between the final empty check and publishing readiness.
                    while self._pending_audio:
                        pending, self._pending_audio = self._pending_audio, []
                        for chunk in pending:
                            await self._send_audio_now(chunk)
                    self._ready = True
                    yield DuplexEvent(kind="ready")

                elif t == "session.output_audio.delta":
                    pcm = base64.b64decode(ev.get("delta", ""))
                    if pcm:
                        yield DuplexEvent(kind="audio", audio_pcm16=pcm)

                elif t in ("session.input_transcript.delta", "session.output_transcript.delta"):
                    role = "user" if t.startswith("session.input") else "assistant"
                    delta = ev.get("delta", "")
                    if delta:
                        yield DuplexEvent(kind="transcript", role=role, text=delta)

                elif t == "session.delegation.created":
                    d = ev.get("delegation", {})
                    yield DuplexEvent(kind="delegate", call_id=d.get("id", ""))

                elif t == "session.usage.updated":
                    secs = ev.get("usage", {}).get("seconds")
                    if secs is not None:
                        yield DuplexEvent(kind="usage", usage_s=float(secs))

                elif t == "session.closed":
                    secs = ev.get("usage", {}).get("seconds")
                    yield DuplexEvent(
                        kind="closed",
                        reason=ev.get("reason", "closed"),
                        usage_s=float(secs) if secs is not None else None,
                    )
                    return

                elif t == "error":
                    err = ev.get("error", {})
                    yield DuplexEvent(
                        kind="error",
                        text=err.get("message", "OpenAI Live error"),
                        fatal=not self._ready,
                    )
        except ConnectionClosed as e:
            if not self._closing:
                yield DuplexEvent(kind="closed", reason=closed_because(e))
        finally:
            self._ready = False
            # The server calls close() after the reader exits; leave the socket
            # closable instead of making close() return early here.
