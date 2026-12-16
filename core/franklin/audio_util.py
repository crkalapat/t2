"""Pure-Python PCM16 utilities: fast 24kHz->16kHz resampling and WAV wrapping."""

from __future__ import annotations

import array
import io
import math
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


def apply_gain_pcm16(pcm: bytes, gain_db: float, knee: int = 16384) -> bytes:
    """Amplify mono PCM16 by gain_db, softly limiting peaks above `knee` so loud speech bends
    toward full scale instead of clipping."""
    if not pcm or gain_db == 0.0:
        return pcm
    g = 10.0 ** (gain_db / 20.0)
    n = len(pcm) // 2
    src = array.array("h")
    src.frombytes(pcm[: n * 2])
    if sys.byteorder != "little":
        src.byteswap()
    head = 32767 - knee
    out = array.array("h", bytes(2 * n))
    for i, s in enumerate(src):
        y = s * g
        a = -y if y < 0 else y
        if a > knee:
            over = a - knee
            a = knee + over / (1.0 + over / head)
        out[i] = int(-a if y < 0 else a)
    if sys.byteorder != "little":
        out.byteswap()
    return out.tobytes()


def pcm16_dbfs(pcm: bytes) -> float:
    """RMS level of mono PCM16 in dBFS (-120 for silence)."""
    n = len(pcm) // 2
    if n == 0:
        return -120.0
    a = array.array("h")
    a.frombytes(pcm[: n * 2])
    if sys.byteorder != "little":
        a.byteswap()
    sq = sum(v * v for v in a) / n
    return -120.0 if sq <= 0 else max(-120.0, 10.0 * math.log10(sq / (32768.0 * 32768.0)))
