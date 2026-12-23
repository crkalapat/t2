"""Pure-Python PCM16 utilities: fast 24kHz->16kHz resampling and WAV wrapping."""

from __future__ import annotations

import array
from collections import deque
import io
import math
import sys
import wave


class StreamingPCM16Resampler:
    """Stateful polyphase PCM16 resampler for a continuous mono stream.

    The causal Blackman-windowed sinc filter runs in the upsampled domain. Each
    output phase is normalized for unity DC gain, and the first sample is used
    for left-edge extension so a stream does not begin with an artificial fade.
    Incomplete trailing bytes are carried into the next call.
    """

    def __init__(self, src_rate: int = 24000, dst_rate: int = 16000):
        if src_rate <= 0 or dst_rate <= 0:
            raise ValueError("sample rates must be positive")
        divisor = math.gcd(src_rate, dst_rate)
        self._up = dst_rate // divisor
        self._down = src_rate // divisor

        # The tap count scales with the rate ratio (49 taps at 3:2), giving a
        # practical transition band and strong stop-band rejection in stdlib.
        max_rate_ratio = max(self._up, self._down)
        n_intervals = 16 * max_rate_ratio
        center = n_intervals / 2.0
        cutoff = 1.0 / max_rate_ratio
        coefficients = []
        for k in range(n_intervals + 1):
            offset = k - center
            sinc = 1.0 if offset == 0 else math.sin(math.pi * cutoff * offset) / (math.pi * cutoff * offset)
            window = (
                0.42
                - 0.5 * math.cos(2.0 * math.pi * k / n_intervals)
                + 0.08 * math.cos(4.0 * math.pi * k / n_intervals)
            )
            coefficients.append(self._up * cutoff * sinc * window)

        self._phases: list[tuple[tuple[int, float], ...]] = []
        max_delay = 0
        for phase in range(self._up):
            taps = [(delay, coefficients[phase + delay * self._up])
                    for delay in range((n_intervals - phase) // self._up + 1)]
            norm = math.fsum(coefficient for _, coefficient in taps)
            self._phases.append(tuple((delay, coefficient / norm) for delay, coefficient in taps))
            max_delay = max(max_delay, taps[-1][0])

        self._history: deque[int] = deque(maxlen=max_delay + 1)
        self._first_sample = 0
        self._input_count = 0
        self._output_count = 0
        self._odd_byte = b""

    def process(self, pcm: bytes) -> bytes:
        """Consume arbitrary byte chunks and return every newly available output sample."""
        if not pcm:
            return b""
        data = self._odd_byte + pcm
        complete = len(data) & ~1
        self._odd_byte = data[complete:]
        if not complete:
            return b""

        src = array.array("h")
        src.frombytes(data[:complete])
        if sys.byteorder != "little":
            src.byteswap()

        out = array.array("h")
        for sample in src:
            if not self._history:
                self._first_sample = sample
            self._history.append(sample)
            self._input_count += 1

            # Match the utility's historical floor(length * ratio), while still
            # returning one sample for a one-sample final/standalone chunk.
            target = max(1, self._input_count * self._up // self._down)
            while self._output_count < target:
                output_index = self._output_count
                upsampled_index = output_index * self._down
                phase = upsampled_index % self._up
                input_index = upsampled_index // self._up
                history_start = self._input_count - len(self._history)
                value = 0.0
                for delay, coefficient in self._phases[phase]:
                    index = input_index - delay
                    if index < 0:
                        source_sample = self._first_sample
                    else:
                        source_sample = self._history[index - history_start]
                    value += source_sample * coefficient
                out.append(max(-32768, min(32767, round(value))))
                self._output_count += 1

        if sys.byteorder != "little":
            out.byteswap()
        return out.tobytes()

    def flush(self) -> bytes:
        """Finish a stream; no samples are delayed by this causal implementation."""
        self._odd_byte = b""
        return b""


def resample_pcm16(pcm: bytes, src_rate: int, dst_rate: int) -> bytes:
    """Resample mono signed 16-bit little-endian PCM.

    The 24 kHz -> 16 kHz path uses the same anti-aliased polyphase filter as the
    streaming helper; other ratios retain the original linear interpolation.
    """
    if not pcm or src_rate == dst_rate:
        return pcm

    if src_rate == 24000 and dst_rate == 16000:
        resampler = StreamingPCM16Resampler(src_rate, dst_rate)
        return resampler.process(pcm) + resampler.flush()

    n_in = len(pcm) // 2
    if n_in < 2:
        return pcm[: n_in * 2]

    src = array.array("h")
    src.frombytes(pcm[: n_in * 2])
    if sys.byteorder != "little":
        src.byteswap()

    out = array.array("h")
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
