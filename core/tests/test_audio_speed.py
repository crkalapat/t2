"""The numpy versions of Core's audio code must give what the plain Python ones do, to the last rounding step."""
import random
import time

import pytest

from franklin import audio_util
from franklin.audio_util import StreamingPCM16Resampler, apply_gain_pcm16, pcm16_dbfs, resample_pcm16

np = pytest.importorskip("numpy")


def noise(seconds: float, loud: float = 1.0) -> bytes:
    return (np.random.default_rng(7).uniform(-32768, 32767, int(24000 * seconds)) * loud).astype("<i2").tobytes()


def same(a: bytes, b: bytes) -> None:
    assert len(a) == len(b)
    assert np.abs(np.frombuffer(a, "<i2").astype(int) - np.frombuffer(b, "<i2").astype(int)).max() <= 1


@pytest.mark.parametrize("rates", [(24000, 16000), (48000, 16000), (22050, 16000), (16000, 24000)])
def test_resampling_is_the_same_whatever_the_chunks(monkeypatch, rates):
    pcm = noise(0.2)
    pick = random.Random(3)
    chunks, at = [], 0
    while at < len(pcm):
        n = pick.choice([1, 2, 3, 7, 200, 1001])
        chunks.append(pcm[at:at + n])
        at += n
    fast = StreamingPCM16Resampler(*rates)
    got = b"".join(fast.process(c) for c in chunks)
    same(got, StreamingPCM16Resampler(*rates).process(pcm))
    monkeypatch.setattr(audio_util, "np", None)
    same(got, StreamingPCM16Resampler(*rates).process(pcm))


def test_gain_and_loudness_are_the_same(monkeypatch):
    clips = [noise(0.05, loud) for loud in (1.0, 0.3, 0.01)] + [b"\x00\x80\xff\x7f\x00\x00\x01\x00", bytes(64)]
    fast = [(apply_gain_pcm16(c, g), pcm16_dbfs(c)) for c in clips for g in (18.0, -6.0, 40.0)]
    monkeypatch.setattr(audio_util, "np", None)
    plain = [(apply_gain_pcm16(c, g), pcm16_dbfs(c)) for c in clips for g in (18.0, -6.0, 40.0)]
    for f, p in zip(fast, plain):
        same(f[0], p[0])
    assert [f[1] for f in fast] == pytest.approx([p[1] for p in plain], abs=1e-9)


def test_a_minute_of_speech_takes_no_time():
    pcm = noise(60.0, 0.3)
    began = time.perf_counter()
    assert len(resample_pcm16(pcm, 24000, 16000)) == 60 * 32000
    assert time.perf_counter() - began < 1.0            # was 2.4 s on a fast laptop, 5 s on the server
