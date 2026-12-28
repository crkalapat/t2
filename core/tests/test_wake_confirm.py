"""Real-audio tests for Stage-2 wake word confirmation (`franklin.onnx` + Sherpa KWS + Silero VAD)
and end-to-end `wake_reject` handling in Franklin Link.
"""

from __future__ import annotations

import asyncio
import json
import math
import shutil
import struct
import subprocess
import tempfile
import wave
from pathlib import Path

import pytest

from franklin.config import CoreConfig, DuplexCfg, WakeCfg
from franklin.duplex import DuplexEvent, DuplexProvider, SessionContext
from franklin.server import T2DeviceSession
from franklin.wake_confirm import WakeConfirmer

MODELS_DIR = Path(__file__).resolve().parent.parent / "models"


def _synth_macos_pcm16(phrase: str, voice: str = "Samantha") -> bytes:
    """Synthesize a real spoken 16 kHz mono PCM16 clip directly using macOS `say`."""
    with tempfile.TemporaryDirectory() as td:
        wav = Path(td) / "clip.wav"
        cmd = ["say", "-v", voice, "--file-format=WAVE", "--data-format=LEI16@16000", "-o", str(wav), phrase]
        # `say` normally takes under a second but now and then hangs for good: start it again
        for attempt in range(4):
            try:
                subprocess.run(cmd, check=True, timeout=6)
                break
            except subprocess.TimeoutExpired:
                if attempt == 3:
                    raise
        with wave.open(str(wav), "rb") as wf:
            return wf.readframes(wf.getnframes())


def _noise_pcm16(seconds: float = 1.4, amplitude: int = 900) -> bytes:
    """Deterministic pseudo-fan/hum noise with zero speech."""
    n = int(16000 * seconds)
    samples = [
        int(amplitude * (0.6 * math.sin(2 * math.pi * 120 * i / 16000)
                         + 0.4 * math.sin(2 * math.pi * 240 * i / 16000)))
        for i in range(n)
    ]
    return struct.pack(f"<{n}h", *samples)


@pytest.mark.skipif(not (MODELS_DIR / "franklin.onnx").is_file(), reason="Stage-2 models not present")
@pytest.mark.skipif(shutil.which("say") is None or shutil.which("afconvert") is None, reason="macOS say required")
def test_stage2_real_audio_positives_and_negatives():
    confirmer = WakeConfirmer(WakeCfg(models_dir=str(MODELS_DIR)), wake_word="Franklin")
    assert confirmer.ready

    # 1. Real spoken positives across voices MUST pass Stage-2
    for phrase, voice in [
        ("Franklin", "Samantha"),
        ("Franklin, what's the weather?", "Daniel"),
        ("Hey Franklin, set a five minute timer", "Samantha"),
    ]:
        clip = _synth_macos_pcm16(phrase, voice=voice)
        res = confirmer.verify(clip, barge_in=False)
        assert res.accepted, f"Missed real positive {phrase!r} ({voice}): {res}"
        assert res.elapsed_ms < 500

    # 2. Pure hum/fan noise MUST be rejected immediately by Silero VAD
    noise_res = confirmer.verify(_noise_pcm16(1.4), barge_in=False)
    assert not noise_res.accepted
    assert noise_res.reason == "no_speech"

    # 3. Unrelated speech & sound-alikes MUST be rejected
    for neg in ["Good morning, how are you doing today?", "Frankly, I don't think that's right."]:
        clip = _synth_macos_pcm16(neg, voice="Samantha")
        res = confirmer.verify(clip, barge_in=False)
        assert not res.accepted, f"False wake on negative {neg!r}: {res}"


class _TrackingDuplex(DuplexProvider):
    name = "tracking"

    def __init__(self):
        self.connected = False
        self.audio_chunks: list[bytes] = []

    async def connect(self, ctx: SessionContext) -> None:
        self.connected = True

    async def send_audio(self, pcm16_16k: bytes) -> None:
        self.audio_chunks.append(pcm16_16k)

    async def interrupt(self) -> None:
        return

    async def send_progress(self, call_id: str, text: str) -> None:
        return

    async def send_tool_result(self, call_id: str, tool_name: str, result_text: str) -> None:
        return

    async def close(self, reason: str = "close") -> None:
        return

    async def events(self):
        yield DuplexEvent(kind="ready")
        await asyncio.sleep(0.05)


class _MemWS:
    def __init__(self, msgs, wait_for=None):
        self.sent: list[str | bytes] = []
        self._msgs = list(msgs)
        self._wait_for = wait_for

    async def send(self, item):
        self.sent.append(item)

    def __aiter__(self):
        return self

    async def __anext__(self):
        if not self._msgs:
            if self._wait_for is None:
                await asyncio.sleep(0.05)
            else:
                for _ in range(500):
                    if self._wait_for():
                        break
                    await asyncio.sleep(0.01)
            raise StopAsyncIteration
        return self._msgs.pop(0)


@pytest.mark.skipif(not (MODELS_DIR / "franklin.onnx").is_file(), reason="Stage-2 models not present")
@pytest.mark.skipif(shutil.which("say") is None, reason="macOS say required")
@pytest.mark.asyncio
async def test_session_stage2_rejects_false_wake_without_billing():
    confirmer = WakeConfirmer(WakeCfg(models_dir=str(MODELS_DIR)), wake_word="Franklin")
    duplex = _TrackingDuplex()
    noise = _noise_pcm16(1.4)

    ws = _MemWS([
        json.dumps({"type": "hello", "mode": "duplex"}),
        json.dumps({"type": "wake", "source": "voice", "follow_up": False, "barge_in": False, "preroll_ms": 1400}),
        noise,
    ], wait_for=lambda: any(isinstance(m, str) and "wake_reject" in m for m in ws.sent))
    cfg = CoreConfig(voice_mode="duplex", duplex=DuplexCfg(linger_s=60, standby_s=0))
    session = T2DeviceSession(ws, cfg, duplex_factory=lambda: duplex, wake_confirmer=confirmer)
    await session.run()

    # False wake MUST send wake_reject to T2 and NEVER open the billed duplex provider!
    assert not duplex.connected
    sent_types = [json.loads(m).get("type") for m in ws.sent if isinstance(m, str)]
    assert "wake_reject" in sent_types


@pytest.mark.skipif(not (MODELS_DIR / "franklin.onnx").is_file(), reason="Stage-2 models not present")
@pytest.mark.skipif(shutil.which("say") is None, reason="macOS say required")
@pytest.mark.asyncio
async def test_session_stage2_accepts_real_franklin_and_forwards_preroll():
    confirmer = WakeConfirmer(WakeCfg(models_dir=str(MODELS_DIR)), wake_word="Franklin")
    duplex = _TrackingDuplex()
    clip = _synth_macos_pcm16("Franklin, what's the weather?", voice="Daniel")
    preroll_ms = int(len(clip) / 2 / 16)

    ws = _MemWS([
        json.dumps({"type": "hello", "mode": "duplex"}),
        json.dumps({"type": "wake", "source": "voice", "follow_up": False, "barge_in": False, "preroll_ms": preroll_ms}),
        clip,
    ], wait_for=lambda: duplex.connected and len(b"".join(duplex.audio_chunks)) == len(clip))
    cfg = CoreConfig(voice_mode="duplex", duplex=DuplexCfg(linger_s=60, standby_s=0))
    session = T2DeviceSession(ws, cfg, duplex_factory=lambda: duplex, wake_confirmer=confirmer)
    await session.run()

    assert duplex.connected
    assert len(b"".join(duplex.audio_chunks)) == len(clip)
    sent_types = [json.loads(m).get("type") for m in ws.sent if isinstance(m, str)]
    assert "wake_reject" not in sent_types


@pytest.mark.parametrize("score,accepted", [(1.0, True), (0.94, False)])
def test_a_soft_franklin_counts_even_when_silero_hears_no_speech(monkeypatch, score, accepted):
    confirmer = WakeConfirmer(CoreConfig().wake)
    if not confirmer.ready:
        pytest.skip("needs the wake models")
    monkeypatch.setattr(confirmer, "_run_silero_speech_ms", lambda pcm: 0)
    monkeypatch.setattr(confirmer, "_run_oww", lambda pcm, hold_frames: score)
    monkeypatch.setattr(confirmer, "_run_sherpa", lambda pcm: pytest.fail("noise must not reach sherpa"))
    result = confirmer.verify(bytes(44800))
    assert result.oww_score == score
    assert result.accepted is accepted and result.reason == ("oww" if accepted else "no_speech")


@pytest.mark.parametrize("score,barge_in,accepted", [(0.999, False, True), (0.99, False, False), (0.999, True, False)])
def test_the_noisy_room_model_counts_when_the_others_say_no(monkeypatch, score, barge_in, accepted):
    confirmer = WakeConfirmer(CoreConfig().wake)
    if not confirmer.ready:
        pytest.skip("needs the wake models")
    monkeypatch.setattr(confirmer, "_run_silero_speech_ms", lambda pcm: 500)
    monkeypatch.setattr(confirmer, "_run_oww", lambda pcm, hold_frames: 0.1)
    monkeypatch.setattr(confirmer, "_run_sherpa", lambda pcm: False)
    confirmer._noisy = [type("Net", (), {"score": staticmethod(lambda pcm: score)})]
    result = confirmer.verify(bytes(44800), barge_in=barge_in)
    assert result.accepted is accepted and (result.reason == "noisy") is accepted


def test_ordinary_talking_makes_the_noisy_room_model_wake_less_easily(monkeypatch):
    """Two false wakes on 2026-12-26 came mid-sentence, seconds after Core had turned down other talking."""
    confirmer = WakeConfirmer(WakeCfg(stage2_enabled=False))
    import numpy as np
    from franklin import wake_confirm
    heard = {"score": 0.0, "speech": 1376, "now": 100.0}
    confirmer._np, confirmer.ready = np, True
    confirmer._noisy = [type("Net", (), {"score": staticmethod(lambda pcm: heard["score"])})]
    monkeypatch.setattr(confirmer, "_run_silero_speech_ms", lambda pcm: heard["speech"])
    monkeypatch.setattr(confirmer, "_run_oww", lambda pcm, hold_frames: 0.0)
    monkeypatch.setattr(confirmer, "_run_sherpa", lambda pcm: False)
    monkeypatch.setattr(wake_confirm.time, "monotonic", lambda: heard["now"])

    def wakes(now, score, speech=1376):
        heard.update(now=now, score=score, speech=speech)
        return confirmer.verify(bytes(32000)).accepted

    assert wakes(100, 0.9998)                       # out of nowhere: enough
    assert not wakes(200, 0.03)                     # people talking
    assert not wakes(203, 0.9998)                   # so this has to be surer
    assert wakes(204, 0.99995)                      # and this is
    assert wakes(230, 0.9998)                       # a while later it's back to normal
    assert not wakes(300, 0.03, speech=500)         # a missed "Franklin" with a pause around it isn't chatter
    assert wakes(302, 0.9998)
    assert not wakes(400, 0.9)                      # nor is one that sounded a lot like it
    assert wakes(402, 0.9998)


@pytest.mark.parametrize("scores,accepted", [
    ((0.995, 0.995), True), ((0.9999, 0.6), False), ((0.6, 0.9999), False), ((0.3, None), False),
    ((float("nan"), 1.0), False), ((1.0, float("nan")), False), ((float("inf"), 1.0), False),
])
def test_both_noisy_room_models_have_to_agree(monkeypatch, scores, accepted):
    import numpy as np
    confirmer = WakeConfirmer(WakeCfg(stage2_enabled=False))
    confirmer._np, confirmer.ready = np, True

    def net(score):
        return type("Net", (), {"score": staticmethod(lambda pcm: score if score is not None else pytest.fail("a waste"))})

    confirmer._noisy = [net(s) for s in scores]
    monkeypatch.setattr(confirmer, "_run_silero_speech_ms", lambda pcm: 500)
    monkeypatch.setattr(confirmer, "_run_oww", lambda pcm, hold_frames: 0.0)
    monkeypatch.setattr(confirmer, "_run_sherpa", lambda pcm: False)
    assert confirmer.verify(bytes(32000)).accepted is accepted


def test_corrupt_noisy_model_is_skipped(tmp_path):
    import numpy as np
    from franklin.wake_confirm import NOISY_NETS
    from franklin.wake_net import WakeNet

    model = tmp_path / NOISY_NETS[0]
    model.write_bytes(b"T2MW")
    assert not WakeConfirmer(WakeCfg(models_dir=str(tmp_path)))._noisy
    header = struct.pack("<4sIIIIfII", b"T2MW", 2, 40, 64, 32, 0.9, 3, 0)
    model.write_bytes(header + np.full(40, np.nan, dtype="<f4").tobytes())
    with pytest.raises(ValueError, match="non-finite"):
        WakeNet(model, np)


@pytest.mark.parametrize("score,folder", [(0.94, "near_miss"), (0.1, "rejected")])
def test_quiet_rejections_keep_the_word_score(monkeypatch, tmp_path, score, folder):
    import numpy as np
    confirmer = WakeConfirmer(WakeCfg(stage2_enabled=False, save_clips_dir=str(tmp_path)))
    confirmer._np, confirmer.ready = np, True
    monkeypatch.setattr(confirmer, "_run_silero_speech_ms", lambda pcm: 0)
    monkeypatch.setattr(confirmer, "_run_oww", lambda pcm, hold_frames: score)
    result = confirmer.verify(bytes(32000))
    assert not result.accepted and result.oww_score == score
    assert len(list((tmp_path / folder).glob(f"*_{int(score * 100):02d}.wav"))) == 1
