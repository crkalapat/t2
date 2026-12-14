"""Classic turn-based voice pipeline (OpenRouter Whisper STT + local skills / direct Agent + streamed TTS).

Used when `[voice] mode = "classic"` OR automatically as a fallback if the duplex
realtime provider is unreachable or unconfigured.
"""

from __future__ import annotations

import base64
import logging
import re
from typing import AsyncIterator

import httpx

from .audio_util import pcm16_to_wav, resample_pcm16
from .config import ClassicCfg

log = logging.getLogger("franklin.classic")

OPENROUTER_BASE = "https://openrouter.ai/api/v1"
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

    async def synthesize_stream(self, text: str) -> AsyncIterator[bytes]:
        """Yield 16 kHz mono signed 16-bit PCM chunks suitable for direct binary WS push to T2."""
        clean = clean_for_speech(text)
        if not clean:
            return
        if not self.cfg.api_key:
            raise RuntimeError(f"Missing {self.cfg.api_key_env} for Classic TTS")

        body = {
            "model": self.cfg.tts_model,
            "voice": self.cfg.tts_voice,
            "input": clean,
            "response_format": "pcm",
        }
        async with httpx.AsyncClient(
            base_url=OPENROUTER_BASE,
            headers=self._headers(),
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
                        yield resample_pcm16(data[:keep], self.cfg.tts_sample_rate, 16000)
                if len(rem) >= 2:
                    yield resample_pcm16(rem[: (len(rem) // 2) * 2], self.cfg.tts_sample_rate, 16000)
