"""Classic turn-based voice pipeline (OpenRouter Whisper STT + local skills / direct Agent + streamed TTS).

Used when `[voice] mode = "classic"` OR automatically as a fallback if the duplex
realtime provider is unreachable or unconfigured.
"""

from __future__ import annotations

import base64
import io
import logging
import os
import wave
import re
from typing import AsyncIterator

import httpx

from .audio_util import resample_pcm16, StreamingPCM16Resampler, pcm16_to_wav
from .config import ClassicCfg

log = logging.getLogger("franklin.classic")

OPENROUTER_BASE = "https://openrouter.ai/api/v1"
# Speech without an OpenRouter key: Gemini first (the same voice as Gemini Live), then OpenAI
GEMINI_BASE = "https://generativelanguage.googleapis.com/v1beta"
GEMINI_TTS_MODEL = "gemini-3.8-flash-lite-tts"
GEMINI_TTS_VOICE = "en-us-cruz"
OPENAI_BASE = "https://api.openai.com/v1"
OPENAI_TTS_MODEL = "gpt-4o-mini-tts"
OPENAI_TTS_VOICE = "ash"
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


class ClassicSpeech:
    """OpenRouter STT + streaming PCM TTS client."""

    def __init__(self, cfg: ClassicCfg, transport: httpx.AsyncBaseTransport | None = None):
        self.cfg = cfg
        self._transport = transport

    def _headers(self) -> dict[str, str]:
        return {
            "Authorization": f"Bearer {self.cfg.api_key}",
            "HTTP-Referer": "https://github.com/crkalapat/t2",
            "X-Title": "T2 Franklin Core",
        }

    async def transcribe(self, pcm16_16k: bytes, wake_name: str = "Franklin") -> str:
        if not self.cfg.api_key:
            raise RuntimeError(f"Missing {self.cfg.api_key_env} for Classic STT")
        wav_bytes = pcm16_to_wav(pcm16_16k, 16000)
        body: dict = {
            "model": self.cfg.stt_model,
            "input_audio": {"data": base64.b64encode(wav_bytes).decode("ascii"), "format": "wav"},
            "language": "en",
        }
        if self.cfg.stt_provider_order:
            body["provider"] = {"order": self.cfg.stt_provider_order, "allow_fallbacks": True}

        async with httpx.AsyncClient(
            base_url=OPENROUTER_BASE,
            headers=self._headers(),
            transport=self._transport,
            timeout=httpx.Timeout(12.0, connect=4.0),
        ) as client:
            r = await client.post("/audio/transcriptions", json=body)
            if r.status_code != 200:
                raise RuntimeError(f"STT HTTP {r.status_code}: {r.text[:200]}")
            raw_text = r.json().get("text", "")
            return clean_transcript(raw_text, wake_name=wake_name)

    async def _gemini_tts(self, text: str, key: str) -> AsyncIterator[bytes]:
        """Gemini TTS answers in one piece (about 2 s for a sentence), as WAV or raw 16-bit PCM."""
        body = {
            "contents": [{"parts": [{"text": text}]}],
            "generationConfig": {
                "responseModalities": ["AUDIO"],
                "speechConfig": {"voiceConfig": {"prebuiltVoiceConfig": {"voiceName": GEMINI_TTS_VOICE}}},
            },
        }
        async with httpx.AsyncClient(base_url=GEMINI_BASE, headers={"x-goog-api-key": key},
                                     transport=self._transport,
                                     timeout=httpx.Timeout(45.0, connect=4.0)) as client:
            r = await client.post(f"/models/{GEMINI_TTS_MODEL}:generateContent", json=body)
        if r.status_code != 200:
            raise RuntimeError(f"Gemini TTS HTTP {r.status_code}: {r.text[:200]}")
        part = r.json()["candidates"][0]["content"]["parts"][0]["inlineData"]
        audio, mime = base64.b64decode(part["data"]), part.get("mimeType", "")
        if audio[:4] == b"RIFF":
            with wave.open(io.BytesIO(audio)) as w:
                rate, pcm = w.getframerate(), w.readframes(w.getnframes())
        else:                                   # audio/L16;rate=24000
            rate = int(mime.split("rate=")[1].split(";")[0]) if "rate=" in mime else 24000
            pcm = audio
        pcm = pcm[: len(pcm) // 2 * 2]
        out = resample_pcm16(pcm, rate, 16000) if rate != 16000 else pcm
        for i in range(0, len(out), 6400):     # 200 ms chunks
            yield out[i:i + 6400]

    async def synthesize_stream(self, text: str) -> AsyncIterator[bytes]:
        """Yield 16 kHz mono signed 16-bit PCM chunks suitable for direct binary WS push to T2."""
        clean = clean_for_speech(text)
        if not clean:
            return
        gemini_key = os.environ.get("GEMINI_API_KEY", "").strip()
        if not self.cfg.api_key and gemini_key:
            async for pcm in self._gemini_tts(clean, gemini_key):
                yield pcm
            return
        base_url, headers = OPENROUTER_BASE, None
        model, voice = self.cfg.tts_model, self.cfg.tts_voice
        if not self.cfg.api_key:
            openai_key = os.environ.get("OPENAI_API_KEY", "").strip()
            if not openai_key:
                raise RuntimeError(f"Missing {self.cfg.api_key_env} (or OPENAI_API_KEY) for Classic TTS")
            base_url, headers = OPENAI_BASE, {"Authorization": f"Bearer {openai_key}"}
            model, voice = OPENAI_TTS_MODEL, OPENAI_TTS_VOICE

        body = {
            "model": model,
            "voice": voice,
            "input": clean,
            "response_format": "pcm",
        }
        resampler = StreamingPCM16Resampler(self.cfg.tts_sample_rate, 16000)
        async with httpx.AsyncClient(
            base_url=base_url,
            headers=headers or self._headers(),
            transport=self._transport,
            timeout=httpx.Timeout(30.0, connect=4.0),
        ) as client:
            async with client.stream("POST", "/audio/speech", json=body) as resp:
                if resp.status_code != 200:
                    err = (await resp.aread())[:200]
                    raise RuntimeError(f"TTS HTTP {resp.status_code}: {err!r}")
                rem = b""
                async for chunk in resp.aiter_bytes(chunk_size=4800):
                    data = rem + chunk
                    # Keep aligned to 6-byte boundaries (3 samples @ 24 kHz -> 2 samples @ 16 kHz)
                    keep = (len(data) // 6) * 6
                    rem = data[keep:]
                    if keep > 0:
                        yield resampler.process(data[:keep])
                if len(rem) >= 2:
                    yield resampler.process(rem[: (len(rem) // 2) * 2])
                tail = resampler.flush()
                if tail:
                    yield tail
