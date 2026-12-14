"""Pure-Python PCM16 utilities: fast 24kHz->16kHz resampling and WAV wrapping."""

from __future__ import annotations

import array
import io
import sys
import wave


def resample_pcm16(pcm: bytes, src_rate: int, dst_rate: int) -> bytes:
    """Resample mono signed 16-bit little-endian PCM using fast linear interpolation.
    Optimized special-case for 24 kHz -> 16 kHz (3:2 ratio, used by Gemini Live & OpenRouter TTS).
    """
    if not pcm or src_rate == dst_rate:
        return pcm

    n_in = len(pcm) // 2
    if n_in < 2:
        return pcm

    src = array.array("h")
    src.frombytes(pcm[: n_in * 2])
    if sys.byteorder != "little":
        src.byteswap()

    out = array.array("h")
    if src_rate == 24000 and dst_rate == 16000:
        # Exact 3 -> 2 sample conversion with 2-tap anti-alias smoothing
        i = 0
        while i + 2 < n_in:
            s0 = src[i]
            s1 = src[i + 1]
            s2 = src[i + 2]
            out.append((s0 * 3 + s1) >> 2)
            out.append((s1 + s2 * 3) >> 2)
            i += 3
    else:
        ratio = src_rate / dst_rate
        n_out = max(1, int(n_in / ratio))
        for j in range(n_out):
            pos = j * ratio
            idx = int(pos)
            frac = pos - idx
            if idx + 1 < n_in:
                val = int(src[idx] * (1.0 - frac) + src[idx + 1] * frac)
            else:
                val = src[-1]
            out.append(max(-32768, min(32767, val)))

    if sys.byteorder != "little":
        out.byteswap()
    return out.tobytes()


def pcm16_to_wav(pcm: bytes, sample_rate: int = 16000) -> bytes:
    """Wrap raw 16-bit mono PCM bytes into an in-memory WAV container for Whisper STT."""
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm)
    return buf.getvalue()
