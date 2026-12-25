"""Speech for everything outside a live conversation: what Core reads aloud (reminders, updates, late answers), and
the turn-by-turn mode's hearing and voice (duplex/turns.py).

There is a chain of ways to do each. One that has run out for now is skipped for a while, so a used up free quota
costs a different voice, not the reminder.
"""

from __future__ import annotations

import asyncio
import base64
import io
import json
import logging
import os
import shutil
import tempfile
import wave
import re
from contextlib import aclosing
from pathlib import Path
from typing import AsyncIterator, Callable

import httpx

from .audio_util import StreamingPCM16Resampler, pcm16_to_wav
from .config import ClassicCfg, GeminiLiveCfg
from .live_io import LiveVoice, Resting

log = logging.getLogger("franklin.classic")

OPENROUTER_BASE = "https://openrouter.ai/api/v1"
GEMINI_BASE = "https://generativelanguage.googleapis.com/v1beta"
GEMINI_TTS_MODEL = "gemini-3.8-flash-lite-tts"       # 10 requests a day on the free tier
GEMINI_STT_MODELS = ("gemini-3.1-flash-lite", "gemini-3.5-flash-lite")
OPENAI_BASE = "https://api.openai.com/v1"
OPENAI_TTS_MODEL = "gpt-4o-mini-tts"
OPENAI_TTS_VOICE = "ash"
OPENAI_STT_MODEL = "gpt-4o-mini-transcribe"
WRITE_DOWN = ("Write down exactly what is said in this recording, with punctuation. If nobody says anything, answer "
              "with nothing at all.")
_GHOST_TAGS = re.compile(r"\*[^*]*\*|\[[^\]]*\]|\([^)]*\)")
_GHOSTS = {
    "you", "thank you for watching", "thanks for watching",
    "please subscribe", "subtitles by the amaraorg community",
}


def clean_transcript(text: str, wake_name: str = "Franklin") -> str:
    t = _GHOST_TAGS.sub(" ", text)
    t = re.sub(r"\s+", " ", t).strip().lstrip(".,;:!?- ").strip()
    if t.lower().rstrip(".!") in _GHOSTS:
        return ""
    if wake_name:
        m = re.match(rf"^(?:(?:hey|ok|okay)[\s,]+)?{re.escape(wake_name)}\b[\s,.!?;:\-–—]*", t, re.I)
        if m:
            rest = t[m.end():].strip()
            t = rest[:1].upper() + rest[1:] if rest else ""
    return t


def clean_for_speech(text: str) -> str:
    """Strip markdown / raw URLs so T2 speaks cleanly."""
    t = re.sub(r"```.*?```", " ", text, flags=re.S)
    t = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", t)
    t = re.sub(r"https?://\S+", "", t)
    t = re.sub(r"[*_`#>]+", "", t)
    return re.sub(r"\s+", " ", t).strip()


def error_text(status: int, body: str) -> str:
    """Google's and OpenAI's errors, short: "HTTP 429 out of requests for today" instead of a page of JSON."""
    if "PerDay" in body:
        return f"HTTP {status} out of requests for today"
    try:
        found = json.loads(body)
        found = found[0] if isinstance(found, list) else found
        body = str(found["error"]["message"])
    except (ValueError, KeyError, TypeError, IndexError):
        pass
    return f"HTTP {status} {' '.join(body.split())[:160]}"


class ClassicSpeech:
    """Speech to text for one recording, and text to speech."""

    def __init__(self, cfg: ClassicCfg, transport: httpx.AsyncBaseTransport | None = None,
                 gemini: GeminiLiveCfg | None = None, ws_connect=None):
        self.cfg = cfg
        self.gemini = gemini or GeminiLiveCfg()
        self._transport = transport
        self._ws_connect = ws_connect
        self._live: LiveVoice | None = None
        self.keep_ready = False                 # a conversation is going on: don't hang up after each reply

    def _headers(self) -> dict[str, str]:
        return {
            "Authorization": f"Bearer {self.cfg.api_key}",
            "HTTP-Referer": "https://github.com/crkalapat/t2",
            "X-Title": "T2 Franklin Core",
        }

    # ── Hearing ──────────────────────────────────────────────────────────────

    async def transcribe(self, pcm16_16k: bytes, wake_name: str = "Franklin") -> str:
        ways: dict[str, Callable] = {}
        if self.cfg.api_key:
            ways["OpenRouter hearing"] = self._openrouter_stt
        if self.gemini.api_key:
            for model in GEMINI_STT_MODELS:
                ways[model] = lambda wav, model=model: self._gemini_stt(wav, model)
        elif os.environ.get("OPENAI_API_KEY", "").strip():
            ways["OpenAI hearing"] = self._openai_stt
        if not ways:
            raise RuntimeError(f"Missing {self.cfg.api_key_env} or {self.gemini.api_key_env}: nothing to listen with")
        wav = pcm16_to_wav(pcm16_16k, 16000)
        last: Exception | None = None
        for name in Resting.pick(list(ways)):
            try:
                return clean_transcript(await ways[name](wav), wake_name=wake_name)
            except (httpx.HTTPError, RuntimeError, KeyError, ValueError) as e:
                log.warning("%s didn't work (%s)", name, e or type(e).__name__)
                Resting.rest(name, e)
                last = e
        raise last or RuntimeError("nothing to listen with")

    def _client(self, base_url: str, headers: dict, read_s: float) -> httpx.AsyncClient:
        return httpx.AsyncClient(base_url=base_url, headers=headers, transport=self._transport,
                                 timeout=httpx.Timeout(read_s, connect=4.0))

    async def _openrouter_stt(self, wav: bytes) -> str:
        body: dict = {
            "model": self.cfg.stt_model,
            "input_audio": {"data": base64.b64encode(wav).decode("ascii"), "format": "wav"},
            "language": "en",
        }
        if self.cfg.stt_provider_order:
            body["provider"] = {"order": self.cfg.stt_provider_order, "allow_fallbacks": True}
        async with self._client(OPENROUTER_BASE, self._headers(), 12.0) as client:
            r = await client.post("/audio/transcriptions", json=body)
        if r.status_code != 200:
            raise RuntimeError(f"STT {error_text(r.status_code, r.text)}")
        return r.json().get("text", "")

    async def _gemini_stt(self, wav: bytes, model: str) -> str:
        body = {
            "contents": [{"parts": [{"text": WRITE_DOWN},
                                    {"inlineData": {"mimeType": "audio/wav", "data": base64.b64encode(wav).decode("ascii")}}]}],
            "generationConfig": {"temperature": 0, "maxOutputTokens": 500},
        }
        async with self._client(GEMINI_BASE, {"x-goog-api-key": self.gemini.api_key}, 12.0) as client:
            r = await client.post(f"/models/{model}:generateContent", json=body)
        if r.status_code != 200:
            raise RuntimeError(f"STT {error_text(r.status_code, r.text)}")
        candidates = r.json().get("candidates") or [{}]
        return "".join(p.get("text", "") for p in (candidates[0].get("content") or {}).get("parts", []))

    async def _openai_stt(self, wav: bytes) -> str:
        headers = {"Authorization": f"Bearer {os.environ['OPENAI_API_KEY'].strip()}"}
        async with self._client(OPENAI_BASE, headers, 12.0) as client:
            r = await client.post("/audio/transcriptions", data={"model": OPENAI_STT_MODEL, "language": "en"},
                                  files={"file": ("speech.wav", wav, "audio/wav")})
        if r.status_code != 200:
            raise RuntimeError(f"STT {error_text(r.status_code, r.text)}")
        return r.json().get("text", "")

    # ── Talking ──────────────────────────────────────────────────────────────

    def _voices(self) -> dict[str, Callable[[str], AsyncIterator[bytes]]]:
        """The ways to say something, best first."""
        ways: dict[str, Callable[[str], AsyncIterator[bytes]]] = {}
        if self.cfg.api_key:
            ways["OpenRouter voice"] = lambda text: self._speech_api(
                text, OPENROUTER_BASE, self._headers(), self.cfg.tts_model, self.cfg.tts_voice)
        if self.gemini.api_key:
            ways["Gemini live voice"] = self._live_voice
            ways[GEMINI_TTS_MODEL] = self._gemini_tts
        elif os.environ.get("OPENAI_API_KEY", "").strip() and not self.cfg.api_key:
            headers = {"Authorization": f"Bearer {os.environ['OPENAI_API_KEY'].strip()}"}
            ways["OpenAI voice"] = lambda text: self._speech_api(text, OPENAI_BASE, headers, OPENAI_TTS_MODEL, OPENAI_TTS_VOICE)
        if ways and self._transport is None and shutil.which("say"):
            ways["this Mac's voice"] = self._mac_voice      # not pretty, but it works without the internet
        return ways

    async def synthesize_stream(self, text: str) -> AsyncIterator[bytes]:
        """Yield 16 kHz mono signed 16-bit PCM chunks suitable for direct binary WS push to T2."""
        clean = clean_for_speech(text)
        if not clean:
            return
        ways = self._voices()
        if not ways:
            raise RuntimeError(f"Missing {self.cfg.api_key_env}, {self.gemini.api_key_env} or OPENAI_API_KEY: no voice to talk with")
        last: Exception | None = None
        for name in Resting.pick(list(ways)):
            talking = False
            try:
                async with aclosing(ways[name](clean)) as pieces:
                    async for pcm in pieces:
                        talking = True
                        yield pcm
                if talking:
                    return
                raise RuntimeError("it made no sound")
            except Exception as e:  # noqa: BLE001 - whatever is wrong with this one, the next may work
                Resting.rest(name, e)
                if talking:
                    raise               # half of it was heard: don't say it all again in another voice
                log.warning("%s can't talk right now (%s)", name, e or type(e).__name__)
                last = e
        raise last or RuntimeError("no voice to talk with")

    async def get_ready(self) -> None:
        """A conversation is starting: connect the voice, so the first reply doesn't wait for that."""
        self.keep_ready = True
        if self.gemini.api_key and not self.cfg.api_key and Resting.awake("Gemini live voice"):
            try:
                await self._live_model().open()
            except Exception as e:  # noqa: BLE001 - it's tried again, or replaced, when there's something to say
                log.debug("Live voice not ready: %s", e)

    async def rest(self) -> None:
        self.keep_ready = False
        live, self._live = self._live, None
        if live is not None:
            await live.close()

    def _live_model(self) -> LiveVoice:
        if self._live is None:
            self._live = LiveVoice(self.gemini.api_key, self.gemini.model, self.gemini.voice, self._ws_connect)
        return self._live

    async def _live_voice(self, text: str) -> AsyncIterator[bytes]:
        live = self._live_model()
        try:
            async with aclosing(live.say(text)) as pieces:
                async for pcm in pieces:
                    yield pcm
        finally:
            if not self.keep_ready:
                self._live = None
                await live.close()

    async def _gemini_tts(self, text: str) -> AsyncIterator[bytes]:
        body = {
            "contents": [{"parts": [{"text": text}]}],
            "generationConfig": {
                "responseModalities": ["AUDIO"],
                "speechConfig": {"voiceConfig": {"prebuiltVoiceConfig": {"voiceName": self.gemini.voice}}},
            },
        }
        resampler: StreamingPCM16Resampler | None = None
        async with self._client(GEMINI_BASE, {"x-goog-api-key": self.gemini.api_key}, 45.0) as client:
            async with client.stream("POST", f"/models/{GEMINI_TTS_MODEL}:streamGenerateContent",
                                     params={"alt": "sse"}, json=body) as r:
                if r.status_code != 200:
                    raise RuntimeError(f"TTS {error_text(r.status_code, (await r.aread()).decode(errors='replace'))}")
                async for line in r.aiter_lines():
                    if not line.startswith("data:"):
                        continue
                    for candidate in json.loads(line[5:]).get("candidates") or []:
                        for part in (candidate.get("content") or {}).get("parts") or []:
                            data = part.get("inlineData")
                            if not data:
                                continue
                            rate, pcm = _pcm_in(base64.b64decode(data["data"]), str(data.get("mimeType", "")))
                            resampler = resampler or StreamingPCM16Resampler(rate, 16000)
                            for i in range(0, len(pcm), 9600):          # 200 ms at 24 kHz
                                yield resampler.process(pcm[i:i + 9600]) if rate != 16000 else pcm[i:i + 9600]

    async def _mac_voice(self, text: str) -> AsyncIterator[bytes]:
        with tempfile.TemporaryDirectory(prefix="t2-say-") as folder:
            path = Path(folder) / "speech.wav"
            process = await asyncio.create_subprocess_exec(
                "say", "-o", str(path), "--data-format=LEI16@16000", "--", text,
                stdout=asyncio.subprocess.DEVNULL, stderr=asyncio.subprocess.DEVNULL)
            if await process.wait() != 0:
                raise RuntimeError(f"say exited with {process.returncode}")
            _, pcm = _pcm_in(path.read_bytes(), "")
        for i in range(0, len(pcm), 6400):
            yield pcm[i:i + 6400]

    async def _speech_api(self, text: str, base_url: str, headers: dict, model: str, voice: str) -> AsyncIterator[bytes]:
        """OpenAI's speech API, which OpenRouter speaks too."""
        body = {"model": model, "voice": voice, "input": text, "response_format": "pcm"}
        resampler = StreamingPCM16Resampler(self.cfg.tts_sample_rate, 16000)
        async with self._client(base_url, headers, 30.0) as client:
            async with client.stream("POST", "/audio/speech", json=body) as resp:
                if resp.status_code != 200:
                    raise RuntimeError(f"TTS {error_text(resp.status_code, (await resp.aread()).decode(errors='replace'))}")
                async for chunk in resp.aiter_bytes(chunk_size=4800):
                    pcm = resampler.process(chunk)
                    if pcm:
                        yield pcm


def _pcm_in(audio: bytes, mime: str) -> tuple[int, bytes]:
    """(sample rate, PCM16) from a WAV file or raw audio like "audio/L16;rate=24000"."""
    if audio[:4] == b"RIFF":
        with wave.open(io.BytesIO(audio)) as w:
            return w.getframerate(), w.readframes(w.getnframes())
    rate = re.search(r"rate=(\d+)", mime)
    return int(rate[1]) if rate else 24000, audio[: len(audio) // 2 * 2]
