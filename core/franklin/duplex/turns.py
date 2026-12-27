"""Turn by turn: hear the whole request, think, then talk. This is `[voice] mode = "classic"`, and what takes over when
the live voice model can't be reached.

It looks like any other voice model to the rest of Core, so follow-ups, interrupting, T2's lights, timers and the
user's agents all work the same. Each step is a small Gemini model that is free with the key Gemini Live uses:

    hearing    a live transcription model, so the words are there 0.3 s after the user stops
    thinking   Flash-Lite, with the same tools as the live model
    talking    ClassicSpeech, which has several voices to fall back on

An answer starts about two seconds after the user stops talking; the live model takes about one.
"""

from __future__ import annotations

import asyncio
import itertools
import json
import logging
import re
import time
from contextlib import aclosing
from dataclasses import dataclass, field, replace
from typing import AsyncIterator

import httpx

from ..classic import GEMINI_BASE, ClassicSpeech, clean_transcript, error_text
from ..config import CoreConfig
from ..live_io import LiveEars, Resting
from .base import DuplexEvent, DuplexProvider, SessionContext, build_system_instructions
from .gemini_live import PATIENT_MS, tool_declarations

log = logging.getLogger("franklin.duplex.turns")

THINK_MODELS = ("gemini-3.1-flash-lite", "gemini-3.5-flash-lite", "gemini-flash-lite-latest")
FIRST_PART = 400            # a long answer starts being read once this much of it is there, at the end of a sentence
                            # (each part adds a pause of half a second, and most answers are shorter than this)
MAX_CLIP_S = 60.0
ACK_AFTER_S = 1.2           # an agent takes a while: say so, unless it was quick
# These answer in words meant for the user already. Asking the model to put them differently costs a second.
SAYS_IT_ITSELF = {"set_timer", "cancel_timer", "list_timers", "set_alarm", "set_reminder", "set_volume",
                  "set_brightness", "set_lights", "change_timer", "do_not_disturb"}
HOW_TO_WRITE = (
    "\n\nWhat you write is read aloud by a speech engine: plain sentences, no emoji, no lists, no stage directions. "
    "What the user said comes from a transcriber and can have wrong words that sound alike. When you call a tool, write "
    "nothing with it: T2 says \"on it\" by itself."
)


@dataclass
class _Call:
    name: str
    args: dict
    id: str | None              # the model's own, if it gave one
    result: str | None = None

    @property
    def says_it_itself(self) -> bool:
        return (self.name in SAYS_IT_ITSELF and not self.args.get("gentle")         # "good night" deserves better
                and self.result is not None and not re.search(r"\bNOT [A-Z]{2}", self.result))


@dataclass
class _Clip:
    """Hearing without a live model: keep the recording, and have it written down once the user is done."""
    speech: ClassicSpeech
    pcm: bytearray = field(default_factory=bytearray)
    out: asyncio.Queue = field(default_factory=asyncio.Queue)

    async def hear(self, pcm16_16k: bytes) -> None:
        self.pcm += pcm16_16k
        del self.pcm[: -int(MAX_CLIP_S * 32000)]

    async def finish(self) -> None:
        clip, self.pcm = bytes(self.pcm), bytearray()
        self.out.put_nowait(("said", await self.speech.transcribe(clip, wake_name="")))

    async def events(self) -> AsyncIterator[tuple[str, str]]:
        while True:
            yield await self.out.get()

    async def close(self) -> None:
        pass


class TurnsProvider(DuplexProvider):
    name = "turns"
    marks_reply_end = True
    can_end_turn = True
    answer_start_s = 10.0       # it has to think and find its voice again after a tool's result

    def __init__(self, cfg: CoreConfig, speech: ClassicSpeech, ears: LiveEars | None = None,
                 transport: httpx.AsyncBaseTransport | None = None, alone: str = ""):
        self._alone = alone                         # what to do without anyone talking to it: a routine whose time it is
        self.cfg = cfg
        self._key = cfg.duplex.gemini_live.api_key
        self._speech = speech
        self._ears = ears
        self._transport = transport
        self._http: httpx.AsyncClient | None = None
        self._out: asyncio.Queue[DuplexEvent | None] = asyncio.Queue()
        self._system = ""
        self._tools: list[dict] = []
        self._contents: list[dict] = []             # the conversation, as Gemini wants it
        self._to_say: asyncio.Queue[str | None] = asyncio.Queue()
        self._said = ""                             # of the reply being said now
        self._talking = False
        self._thinking: asyncio.Task | None = None
        self._writing: asyncio.Task | None = None   # a recording being written down
        self._tasks: list[asyncio.Task] = []
        self._talker: asyncio.Task | None = None
        self._ack: asyncio.Task | None = None
        self._waiting: dict[str, _Call] = {}        # what the model asked for and needs before it goes on
        self._later: dict[str, _Call] = {}          # ...and what the user moved on from meanwhile
        self._news: list[str] = []
        self._ids = itertools.count(1)
        self._ended_at = self._heard_at = 0.0       # for the timing log
        self._closing = False

    # ── The conversation ─────────────────────────────────────────────────────

    async def connect(self, ctx: SessionContext) -> None:
        if not self._key:
            raise RuntimeError(f"Missing {self.cfg.duplex.gemini_live.api_key_env} for turn by turn")
        ctx = replace(ctx, talks_while_working=False)
        self._system = build_system_instructions(ctx) + HOW_TO_WRITE
        self._tools = tool_declarations(ctx.agent_name, ctx.junto_agent, ctx.other_agents, ctx.coding_agent,
                                        ctx.team_room, ctx.can_decide, talks_while_working=False,
                                        memory_files=ctx.memory_files)
        for role, text in ctx.history[-12:]:
            if text.strip() and (self._contents or role == "user"):
                self._contents.append(_words("user" if role == "user" else "model", text.strip()))
        self._http = httpx.AsyncClient(base_url=GEMINI_BASE, headers={"x-goog-api-key": self._key},
                                       transport=self._transport, timeout=httpx.Timeout(20.0, connect=4.0))
        if self._alone:
            self._contents.append(_words("user", self._alone))
            self._talker = asyncio.create_task(self._talk())
            self._think()
            return
        try:
            if self._ears is None:
                self._ears = LiveEars(self._key, max(self.cfg.duplex.gemini_live.end_silence_ms,
                                                     PATIENT_MS if self.patient else 0))
            try:
                await self._ears.open()
            except Exception:
                if not self.patient:
                    raise                           # nothing else here notices when the user is done
                self._ears = _Clip(self._speech)
        except BaseException:
            await self.close("connect_failed")
            raise
        self._talker = asyncio.create_task(self._talk())
        self._tasks = [asyncio.create_task(self._listen()), asyncio.create_task(self._speech.get_ready())]
        self._out.put_nowait(DuplexEvent(kind="ready"))

    async def events(self) -> AsyncIterator[DuplexEvent]:
        while (event := await self._out.get()) is not None:
            yield event

    @property
    def busy(self) -> bool:
        """Hearing, thinking or talking: the conversation isn't idle, though T2 hears nothing yet."""
        return (self._talking or not self._to_say.empty()
                or any(task is not None and not task.done() for task in (self._thinking, self._writing)))

    async def close(self, reason: str = "client_close") -> None:
        if self._closing:
            return
        self._closing = True
        for task in (*self._tasks, self._talker, self._thinking, self._writing, self._ack):
            if task is not None and task is not asyncio.current_task():
                task.cancel()
        self._out.put_nowait(None)
        await self._speech.rest()
        if self._ears is not None:
            await self._ears.close()
        if self._http is not None:
            await self._http.aclose()

    def _give_up(self, e: Exception) -> None:
        log.warning("Turn by turn can't go on: %s", e or type(e).__name__)
        self._out.put_nowait(DuplexEvent(kind="closed", reason=str(e) or type(e).__name__))
        self._out.put_nowait(None)

    # ── Hearing ──────────────────────────────────────────────────────────────

    async def send_audio(self, pcm16_16k: bytes) -> None:
        if self._closing or self._alone or not pcm16_16k.strip(b"\0"):     # silence stands for the mic while T2 talks
            return
        try:
            await self._ears.hear(pcm16_16k)
        except Exception as e:  # noqa: BLE001 - see _listen
            log.debug("Lost what the user said: %s", e)

    async def end_turn(self) -> None:
        if self._closing or self._alone:
            return
        self._ended_at = time.monotonic()
        if isinstance(self._ears, _Clip):           # takes about a second: T2's next messages mustn't wait
            self._writing = asyncio.create_task(self._finish())
        else:
            await self._finish()

    async def _finish(self) -> None:
        try:
            await self._ears.finish()
        except Exception as e:  # noqa: BLE001 - _listen notices a lost connection too
            log.warning("Couldn't write down what the user said: %s", e or type(e).__name__)
            if isinstance(self._ears, _Clip):
                self._give_up(e)

    async def _listen(self) -> None:
        while not self._closing:
            try:
                async for kind, text in self._ears.events():
                    self._heard(kind, text)
            except asyncio.CancelledError:
                raise
            except Exception as e:  # noqa: BLE001 - the connection was lost
                log.warning("Lost the transcriber: %s", e or type(e).__name__)
            if self._closing:
                return
            if not self.patient:
                self._give_up(RuntimeError("the transcriber hung up"))
                return
            self._ears = _Clip(self._speech)

    def _heard(self, kind: str, text: str) -> None:
        if kind in ("start", "end"):
            self._out.put_nowait(DuplexEvent(kind="user_activity", text=kind))
        elif kind == "words":
            if self.busy:
                self._stop_talking()                # they weren't done, or are talking over the answer
                self._out.put_nowait(DuplexEvent(kind="interrupted"))
        elif clean_transcript(text, self.cfg.name):     # (just "Franklin": wait for the request)
            self._out.put_nowait(DuplexEvent(kind="transcript", role="user", text=text))
            self._heard_at = time.monotonic()
            if self._ended_at:
                log.info("TIMING done_to_words=%d ms", (self._heard_at - self._ended_at) * 1000)
            self._ended_at = 0.0
            self._move_on()
            self._contents.append(_words("user", text))
            self._think()

    def _move_on(self) -> None:
        """The user says something else while an agent is still busy: the model has to get an answer to what it asked
        for before it can go on, so this is it. The real one is told when it comes."""
        self._cancel_ack()
        if self._waiting:
            self._answer_calls({key: _Call(c.name, c.args, c.id, c.result or "Still working on it. The answer comes later.")
                                for key, c in self._waiting.items()})
            self._later.update({key: c for key, c in self._waiting.items() if c.result is None})
            self._waiting = {}

    # ── Thinking ─────────────────────────────────────────────────────────────

    def _think(self) -> None:
        if self._thinking is not None and not self._thinking.done():
            self._thinking.cancel()
        self._thinking = asyncio.create_task(self._answer())

    async def _answer(self) -> None:
        unsaid, parts, calls = "", [], []
        try:
            async with aclosing(self._ask_model()) as stream:
                async for part in stream:
                    parts.append(part)
                    if "functionCall" in part:
                        calls.append(part["functionCall"])
                    elif part.get("text") and not part.get("thought"):
                        unsaid += part["text"]
                        first, rest = first_part(unsaid)
                        if first:
                            self._to_say.put_nowait(first)
                            unsaid = rest
        except Exception as e:  # noqa: BLE001 - every model failed, or the connection broke halfway
            self._give_up(e)
            return
        self._contents.append({"role": "model", "parts": _joined(parts)})
        if self._heard_at:
            log.info("TIMING words_to_answer=%d ms", (time.monotonic() - self._heard_at) * 1000)
        if unsaid.strip():
            self._to_say.put_nowait(unsaid.strip())
        if not calls:
            self._to_say.put_nowait(None)
            return
        for call in calls:
            key = str(call.get("id") or f"turn-{next(self._ids)}")
            self._waiting[key] = _Call(str(call.get("name", "")), dict(call.get("args") or {}), call.get("id"))
        silent = not any(p.get("text") and not p.get("thought") for p in parts)
        if silent and any(c.name.startswith("ask_") and c.name != "ask_team" for c in self._waiting.values()):
            self._ack = asyncio.create_task(self._say_on_it())
        for key, call in list(self._waiting.items()):
            self._out.put_nowait(DuplexEvent(kind="tool_call", call_id=key, tool_name=call.name, tool_args=call.args))

    async def _ask_model(self) -> AsyncIterator[dict]:
        body = {
            "systemInstruction": {"parts": [{"text": self._system}]},
            "tools": self._tools,
            "contents": self._contents,
            "generationConfig": {"maxOutputTokens": 1500},
        }
        last: Exception | None = None
        for model in Resting.pick(list(THINK_MODELS)):
            began = False
            try:
                async with self._http.stream("POST", f"/models/{model}:streamGenerateContent",
                                             params={"alt": "sse"}, json=body) as r:
                    if r.status_code != 200:
                        raise RuntimeError(error_text(r.status_code, (await r.aread()).decode(errors="replace")))
                    async for line in r.aiter_lines():
                        if not line.startswith("data:"):
                            continue
                        for candidate in json.loads(line[5:]).get("candidates") or []:
                            for part in (candidate.get("content") or {}).get("parts") or []:
                                began = True
                                yield part
                if began:
                    return
                raise RuntimeError("it answered with nothing")
            except Exception as e:  # noqa: BLE001
                if began:
                    raise
                log.warning("%s can't think right now (%s)", model, e or type(e).__name__)
                Resting.rest(model, e)
                last = e
        raise last or RuntimeError("no model to think with")

    # ── What the model asked for ─────────────────────────────────────────────

    async def send_tool_result(self, call_id: str, tool_name: str, result_text: str) -> None:
        if self._closing:
            return
        if call_id in self._waiting:
            self._waiting[call_id].result = result_text
            if any(c.result is None for c in self._waiting.values()):
                return
            calls, self._waiting = self._waiting, {}
            self._cancel_ack()
            self._answer_calls(calls)
            if all(c.says_it_itself for c in calls.values()):
                text = " ".join(c.result for c in calls.values())
                self._contents.append(_words("model", text))
                self._to_say.put_nowait(text)
                self._to_say.put_nowait(None)
            else:
                self._think()
        elif call := self._later.pop(call_id, None):
            self._news.append(f"(The answer from {call.name} just came: {result_text}\nTell the user, briefly.)")
            self._tell_news()

    def _answer_calls(self, calls: dict[str, _Call]) -> None:
        self._contents.append({"role": "user", "parts": [
            {"functionResponse": {**({"id": c.id} if c.id else {}), "name": c.name, "response": {"result": c.result}}}
            for c in calls.values()]})

    def _tell_news(self) -> None:
        if self._news and not self.busy and not self._waiting:
            self._contents.append(_words("user", "\n".join(self._news)))
            self._news.clear()
            self._think()

    async def _say_on_it(self) -> None:
        await asyncio.sleep(ACK_AFTER_S)
        self._to_say.put_nowait("On it.")

    def _cancel_ack(self) -> None:
        if self._ack is not None:
            self._ack.cancel()
            self._ack = None

    async def send_progress(self, call_id: str, text: str) -> None:
        return

    # ── Talking ──────────────────────────────────────────────────────────────

    async def _talk(self) -> None:
        while True:
            text = await self._to_say.get()
            if text is None:
                self._said = ""
                self._out.put_nowait(DuplexEvent(kind="reply_end"))
                self._tell_news()
                continue
            self._talking = True
            self._said += text + " "
            self._out.put_nowait(DuplexEvent(kind="transcript", role="assistant", text=text + " "))
            began = time.monotonic()
            try:
                async with aclosing(self._speech.synthesize_stream(text)) as pieces:
                    async for pcm in pieces:
                        if began:
                            log.info("TIMING answer_to_voice=%d ms", (time.monotonic() - began) * 1000)
                            began = 0.0
                        self._out.put_nowait(DuplexEvent(kind="audio", audio_pcm16=pcm))
            except Exception as e:  # noqa: BLE001 - every voice failed
                self._give_up(e)
                return
            finally:
                if self._talker is asyncio.current_task():      # else this reply was cut off, and the next has begun
                    self._talking = False

    async def interrupt(self) -> None:
        if not self._closing and self.busy:
            self._stop_talking()

    def _stop_talking(self) -> None:
        """The user talks over the answer, or goes on after a pause: drop what's left of it."""
        cut_thinking = self._thinking is not None and not self._thinking.done()
        if cut_thinking:
            self._thinking.cancel()
        self._cancel_ack()
        if self._talker is not None:
            self._talker.cancel()
        while not self._to_say.empty():
            self._to_say.get_nowait()
        kept = []
        while not self._out.empty():
            event = self._out.get_nowait()
            if event is None or event.kind not in ("audio", "reply_end"):
                kept.append(event)
        for event in kept:
            self._out.put_nowait(event)
        if self._said:
            if cut_thinking:                    # else the whole answer is in there already
                self._contents.append(_words("model", self._said.strip()))
            self._contents.append(_words("user", "(I cut you off there.)"))
        self._said, self._talking = "", False
        self._out.put_nowait(DuplexEvent(kind="reply_end"))
        self._talker = asyncio.create_task(self._talk())


def _words(role: str, text: str) -> dict:
    return {"role": role, "parts": [{"text": text}]}


def _joined(parts: list[dict]) -> list[dict]:
    """The model's own words back to it, with streamed text put together. Anything signed goes back untouched, or the
    API refuses it."""
    out: list[dict] = []
    for part in parts:
        if out and set(part) == {"text"} == set(out[-1]):
            out[-1] = {"text": out[-1]["text"] + part["text"]}
        else:
            out.append(dict(part))
    return out


def first_part(text: str) -> tuple[str, str]:
    """(what can be read already, the rest) of an answer that's still being written"""
    if len(text) < FIRST_PART:
        return "", text
    ends = [m.end() for m in re.finditer(r"[.!?][\"')\]]*\s+(?=[A-Z0-9\"'(])", text) if m.end() >= FIRST_PART // 2]
    return (text[:ends[-1]].strip(), text[ends[-1]:]) if ends else ("", text)
