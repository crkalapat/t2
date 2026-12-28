"""PCM16 utilities: 24kHz->16kHz resampling, gain, loudness and WAV wrapping.

With numpy they take about a millisecond per second of audio. The plain Python versions sound the same (at most
one rounding step apart), but a minute-long answer held up everything else in Core for five seconds on a small server.
"""

from __future__ import annotations

import array
from collections import deque
import io
import math
import sys
import wave

try:
    import numpy as np
except ImportError:                     # only the wake word models need it
    np = None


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

        # An output sample can be due a sample or two after its newest input one, and needs max_delay before that
        keep = max_delay + self._down // self._up + 2
        self._history: deque[int] = deque(maxlen=keep)
        self._first_sample = 0
        self._input_count = 0
        self._output_count = 0
        self._odd_byte = b""
        if np is not None:
            self._taps = [np.array([coefficient for _, coefficient in taps]) for taps in self._phases]
            self._recent = None         # the last samples, as in _history
            self._keep = keep

    def process(self, pcm: bytes) -> bytes:
        """Consume arbitrary byte chunks and return every newly available output sample."""
        if not pcm:
            return b""
        data = self._odd_byte + pcm
        complete = len(data) & ~1
        self._odd_byte = data[complete:]
        if not complete:
            return b""
        if np is not None:
            return self._process_fast(np.frombuffer(data, dtype="<i2", count=complete // 2).astype(np.float64))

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

    def _process_fast(self, src) -> bytes:
        """The same sums as above, all at once"""
        if self._recent is None:
            self._recent = np.full(self._keep, src[0])
        x = np.concatenate((self._recent, src))
        base = self._input_count - self._keep               # which input sample x starts at
        self._input_count += len(src)
        self._recent = x[-self._keep:]
        target = max(1, self._input_count * self._up // self._down)
        at = np.arange(self._output_count, target) * self._down
        self._output_count = max(self._output_count, target)
        out = np.empty(len(at))
        for phase, taps in enumerate(self._taps):
            here = at % self._up == phase
            newest = at[here] // self._up - base
            out[here] = x[newest[:, None] - np.arange(len(taps))] @ taps
        return np.clip(np.rint(out), -32768, 32767).astype("<i2").tobytes()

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
    if np is not None:
        y = np.frombuffer(pcm, dtype="<i2", count=n) * g
        a = np.abs(y)
        over = np.maximum(a - knee, 0.0)
        a = np.where(a > knee, knee + over / (1.0 + over / (32767 - knee)), a)
        return np.copysign(a, y).astype("<i2").tobytes()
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


class VoiceLevel:
    """Brings the user's voice to the same loudness wherever they stand.

    From across a room T2 hears them at about -57 dBFS. With a fixed gain that reached the voice model at -39, which it
    mostly didn't understand: "what time is it?" became "¿cuántos años tienes?" (2026-12-28). The level comes from the
    loudest speech so far, starting with the "Franklin" that opened the conversation, and stays put while nobody talks,
    so a silence doesn't bring up the room."""
    TARGET_DB = -21.0
    MIN_DB, MAX_DB = 6.0, 36.0
    ROOM_DB = -36.0             # the room's own noise isn't brought up past this
    STEP_MS = 32
    OVER_ROOM_DB = 8.0          # quieter than this over the room's noise isn't the user
    FALL_DB_S = 6.0             # how fast it forgets a louder voice, while someone quieter talks

    def __init__(self, start_db: float = 30.0):
        self.gain_db = start_db
        self._loud: float | None = None
        self._room: float | None = None

    def _levels(self, pcm: bytes) -> list[float]:
        step = 32 * self.STEP_MS
        return [pcm16_dbfs(pcm[i:i + step]) for i in range(0, max(1, len(pcm) - step // 2), step)]

    def _listen(self, pcm: bytes) -> None:
        for db in self._levels(pcm):
            if db <= -100.0:
                continue                                    # digital silence, which T2 sends while it can't listen
            self._room = db if self._room is None or db < self._room else self._room + 0.001 * (db - self._room)
            if db < self._room + self.OVER_ROOM_DB:
                continue
            if self._loud is None or db > self._loud:
                self._loud = db if self._loud is None else self._loud + 0.5 * (db - self._loud)     # (a click isn't a voice)
            else:
                self._loud -= min(self.FALL_DB_S * self.STEP_MS / 1000, self._loud - db)
        self._fit()

    def _fit(self) -> None:
        if self._loud is not None:
            room = self.ROOM_DB - (self._room if self._room is not None else -96.0)
            self.gain_db = max(self.MIN_DB, min(self.MAX_DB, room, self.TARGET_DB - self._loud))

    def start(self, pcm: bytes) -> bytes:
        """The recording with the name in it: all of it gets the gain that fits it."""
        levels = sorted(db for db in self._levels(pcm) if db > -100.0)
        if levels:
            self._room = levels[len(levels) // 10]
            loud = levels[int(len(levels) * 0.9)]
            if loud > self._room + self.OVER_ROOM_DB:
                self._loud = loud
                self._fit()
        return apply_gain_pcm16(pcm, self.gain_db)

    def feed(self, pcm: bytes) -> bytes:
        self._listen(pcm)
        return apply_gain_pcm16(pcm, self.gain_db)


def pcm16_dbfs(pcm: bytes) -> float:
    """RMS level of mono PCM16 in dBFS (-120 for silence)."""
    n = len(pcm) // 2
    if n == 0:
        return -120.0
    if np is not None:
        x = np.frombuffer(pcm, dtype="<i2", count=n).astype(np.float64)
        sq = float(x @ x) / n
        return -120.0 if sq <= 0 else max(-120.0, 10.0 * math.log10(sq / (32768.0 * 32768.0)))
    a = array.array("h")
    a.frombytes(pcm[: n * 2])
    if sys.byteorder != "little":
        a.byteswap()
    sq = sum(v * v for v in a) / n
    return -120.0 if sq <= 0 else max(-120.0, 10.0 * math.log10(sq / (32768.0 * 32768.0)))
