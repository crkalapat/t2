"""Has the user finished talking, or just stopped to think?

Smart Turn v3 (github.com/pipecat-ai/smart-turn, BSD-2-Clause) judges by how the last few seconds sound, not
by the words. Core uses it to answer a finished sentence sooner without cutting off "the story of the, uh...".
A sentence broken off without a "uh" can sound finished to it, so LastWord also checks what it ended on.
"""
from __future__ import annotations

import logging
from pathlib import Path

log = logging.getLogger("franklin.turn")

RATE = 16000
SECONDS = 8
MODEL = "smart-turn-v3.2-cpu.onnx"


def _mel_filters(np):
    """Whisper's 80 mel bands over a 400-point FFT (Slaney scale and area normalization)."""
    def to_mel(hz):
        hz = np.asarray(hz, dtype=np.float64)
        return np.where(hz < 1000, hz * 3 / 200, 15 + np.log(np.maximum(hz, 1e-9) / 1000) * 27 / np.log(6.4))

    def to_hz(mel):
        return np.where(mel < 15, mel * 200 / 3, 1000 * np.exp((mel - 15) * np.log(6.4) / 27))

    edges = to_hz(np.linspace(to_mel(0.0), to_mel(RATE / 2), 82))
    bins = np.linspace(0, RATE / 2, 201)
    up = (bins[None] - edges[:-2, None]) / (edges[1:-1] - edges[:-2])[:, None]
    down = (edges[2:, None] - bins[None]) / (edges[2:] - edges[1:-1])[:, None]
    return (np.maximum(0, np.minimum(up, down)) * (2 / (edges[2:] - edges[:-2]))[:, None]).astype(np.float32)


class TurnEnd:
    def __init__(self, models_dir: str):
        self.ready = False
        path = Path(models_dir) / MODEL
        if not path.is_file():
            path = Path(__file__).resolve().parent.parent / "models" / MODEL
        if not path.is_file():
            log.info("No %s: waiting out a fixed pause before answering", MODEL)
            return
        try:
            import numpy as np
            import onnxruntime as ort
        except ImportError:
            return
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 2
        opts.inter_op_num_threads = 1
        opts.log_severity_level = 3
        self._np = np
        self._net = ort.InferenceSession(str(path), sess_options=opts, providers=["CPUExecutionProvider"])
        self._mel = _mel_filters(np)
        self._window = np.hanning(401)[:-1].astype(np.float32)
        self.ready = True
        log.info("Turn end model loaded: %s", MODEL)

    def _features(self, audio):
        """Whisper's log-mel spectrogram of the last 8 s, padded with silence in front."""
        np = self._np
        audio = audio[-SECONDS * RATE:]
        audio = np.concatenate((np.zeros(SECONDS * RATE - len(audio), dtype=np.float32), audio))
        audio = (audio - audio.mean()) / np.sqrt(audio.var() + 1e-7)
        padded = np.pad(audio, 200, mode="reflect")
        frames = np.lib.stride_tricks.sliding_window_view(padded, 400)[::160][: SECONDS * 100]
        power = np.abs(np.fft.rfft(frames * self._window, axis=1)) ** 2
        mel = np.log10(np.maximum(self._mel @ power.T, 1e-10))
        return ((np.maximum(mel, mel.max() - 8.0) + 4.0) / 4.0).astype(np.float32)

    def finished(self, pcm16: bytes) -> float:
        """How likely the user is done, from everything they said this turn (0 to 1)."""
        np = self._np
        audio = np.frombuffer(pcm16[: len(pcm16) // 2 * 2], dtype=np.int16).astype(np.float32) / 32768.0
        return float(self._net.run(None, {"input_features": self._features(audio)[None]})[0].reshape(-1)[0])


# Nobody ends a request on these
HANGING = frozenset("""a an and the or but because if whether my your our their his of has i i'm we they it's what's which
    between versus than uh um""".split())
# Some do ("Where's it from?"), and "there" is often a misheard "the"
MAYBE_HANGING = frozenset("""to for from with about in at by that can could would should will is are was were have had
    like so when where there""".split())


class LastWord:
    """Was the user in the middle of a sentence? Goes by its last word, written down here by the small speech model that
    also listens for "Franklin"."""

    SECONDS = 2                 # the cloud server needs a tenth of a second for each

    def __init__(self, folder: Path, net: str):
        self.ready = False
        try:
            import numpy as np
            import sherpa_onnx
            self._np = np
            self._ears = sherpa_onnx.OnlineRecognizer.from_transducer(
                tokens=str(folder / "tokens.txt"), encoder=str(folder / f"encoder-{net}"),
                decoder=str(folder / f"decoder-{net}"), joiner=str(folder / f"joiner-{net}"),
                num_threads=2, decoding_method="greedy_search")
        except Exception as e:  # noqa: BLE001 - only an extra opinion
            log.warning("Can't check how sentences end: %s", e)
            return
        self.ready = True

    def _words(self, pcm16: bytes) -> list[str]:
        np = self._np
        audio = np.frombuffer(pcm16[: len(pcm16) // 2 * 2], dtype=np.int16)[-int(self.SECONDS * RATE):].astype(np.float32) / 32768
        if not len(audio):
            return []
        audio = audio * min(30.0, 0.3 / max(1e-4, float(np.abs(audio).max())))
        stream = self._ears.create_stream()
        stream.accept_waveform(RATE, np.concatenate((np.zeros(3200, np.float32), audio, np.zeros(6400, np.float32))))
        stream.input_finished()
        while self._ears.is_ready(stream):
            self._ears.decode_stream(stream)
        return self._ears.get_result(stream).lower().split()

    def at_most(self, pcm16: bytes) -> float:
        """How finished a turn that ends on this word can be (0 to 1)."""
        words = self._words(pcm16)
        if len(words) < 2:              # just "Franklin", or nothing it could make out
            return 1.0
        if words[-1] == "of" and words[-2] in ("it", "that", "them", "this", "light", "lights"):
            return 1.0                  # "Turn it off", misheard
        limit = 0.2 if words[-1] in HANGING else 0.5 if words[-1] in MAYBE_HANGING else 1.0
        if limit < 1.0:
            log.info("The user stopped at \"%s\": giving them longer", words[-1])
        return limit


class TurnWatcher:
    """Follows the user's turn from the audio sent to the voice model, and says when it's over.

    Sure they're done: after SURE_S of quiet. Can't tell: after `pause_s`. Sounds unfinished ("the, uh..."):
    after PATIENT_S.
    """

    FIRST_LOOK_S = 0.35
    SURE_S = 0.6
    PATIENT_S = 2.5
    SURE = 0.9                  # both looks have to say so
    UNFINISHED = 0.3
    MIN_SPEECH_S = 0.25
    TALKING_S = 0.12

    def __init__(self, speech_prob, turn_end: TurnEnd, pause_s: float, last_word: LastWord | None = None):
        """speech_prob(chunk, state) -> (probability, state) for 1024 bytes of audio; state None starts over."""
        self._last_word = last_word
        self._prob, self._end, self.pause_s = speech_prob, turn_end, pause_s
        self.reset()

    def reset(self) -> None:
        self._state = None
        self._left = b""
        self._said = bytearray()
        self._speech_s = self.quiet_s = 0.0
        self._scores: list[float] = []
        self._limit = 1.0

    def before(self, pcm16: bytes) -> None:
        """What led up to the turn, such as "Franklin": part of how it sounds, but nothing to answer yet."""
        self._said += pcm16

    def hear(self, pcm16: bytes) -> str:
        """More of what the user said. Returns "look" when it's time to call look(), "over" or ""."""
        self._left += pcm16
        what = ""
        while len(self._left) >= 1024:
            chunk, self._left = self._left[:1024], self._left[1024:]
            p, self._state = self._prob(chunk, self._state)
            self._said += chunk
            del self._said[: -SECONDS * RATE * 2]
            if p >= 0.5:
                self._speech_s += 0.032
                self.quiet_s = 0.0
                self._scores.clear()
            else:
                self.quiet_s += 0.032
        if self._speech_s < self.MIN_SPEECH_S:
            return ""
        looks = len(self._scores)
        if (looks == 0 and self.quiet_s >= self.FIRST_LOOK_S) or (looks == 1 and self.quiet_s >= self.SURE_S):
            what = "look"
        elif looks >= 2 and (self.quiet_s >= self.PATIENT_S
                             or self.quiet_s >= self.pause_s and self._scores[-1] >= self.UNFINISHED):
            what = "over"
        return what

    def look(self) -> bool:
        """Judge how it sounds so far (tens of ms: not for the event loop). True when surely done."""
        said = bytes(self._said)
        score = self._end.finished(said)
        if self._last_word is not None:
            if not self._scores:        # at the first look, so it's known by the time an answer could start
                self._limit = self._last_word.at_most(said)
            score = min(score, self._limit)
        self._scores.append(score)
        return len(self._scores) >= 2 and min(self._scores) >= self.SURE

    @property
    def talking(self) -> bool:
        """Someone is saying something right now (more than a click)."""
        return self.quiet_s == 0.0 and self._speech_s >= self.TALKING_S

    @property
    def heard(self) -> bool:
        """They have said something the voice model hasn't been asked to answer yet."""
        return self._speech_s >= self.MIN_SPEECH_S

    @property
    def score(self) -> float:
        return self._scores[-1] if self._scores else 0.0
