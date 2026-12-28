"""Stage-2 wake word verifier for Franklin Core (reuses v1's battle-tested models).

When T2's on-device Stage-1 fires on "Franklin", T2 lights up immediately (< 10 ms),
ducks playback locally, and flushes its 1.4 s post-AEC preroll burst (~15-30 ms over
USB/LAN). This module runs three complementary checks on that exact clip in ~20 ms:

  1. Custom-trained `franklin.onnx` (openWakeWord 3-model chain, Nov 24 mumbled-aware)
  2. `sherpa-onnx` streaming zipformer keyword spotter ("FRANKLIN" + fast variants)
  3. `silero_vad.onnx` speech detector (rejects fans, hum, bangs, clicks with no voice)

If rejected, Core sends `{"type":"wake_reject"}` so T2 restores ducked audio / returns
to idle without opening a billed GPT-Live or Gemini Live session.
"""

from __future__ import annotations

import collections
import logging
import time
from dataclasses import dataclass
from pathlib import Path

from .audio_util import apply_gain_pcm16, pcm16_to_wav
from .config import WakeCfg
from .turn import LastWord, TurnEnd, TurnWatcher
from .wake_net import WakeNet

log = logging.getLogger("franklin.wake_confirm")

RATE = 16_000
OWW_CHUNK = 1280  # 80 ms @ 16 kHz
KWS_DIR_NAME = "sherpa-onnx-kws-zipformer-gigaspeech-3.3M-2024-01-01"
KWS_NET = "epoch-12-avg-2-chunk-16-left-64.int8.onnx"


@dataclass
class WakeConfirmResult:
    accepted: bool
    oww_score: float = 0.0
    sherpa_hit: bool = False
    speech_ms: int = 0
    elapsed_ms: float = 0.0
    reason: str = ""


# In noise: how sure the networks trained on it (128 channels) have to be, when T2 heard the name too. Two of them
# vote and the less sure one counts: the second was trained further on what the first took for "Franklin", mostly the
# user's own everyday talking. This rule and 0.99 were picked as the best of 28 on the same recordings that gave these
# numbers, so they flatter it: 2 false wakes in 3.7 h of nonstop speech, and 90% of "Franklin"s taken with someone else
# talking at half the user's loudness, 70% with them just as loud (the first alone, at 0.998: 2, 90% and 66%).
# On the talking T2 heard on a day kept out of training, it took none of 74 clips (the first alone: 1). But 25 more had
# been left out as maybe a real "Franklin", partly by the first network's own score; with them it's 2 of 99 against 3,
# hardly a difference. firmware/tools/wakeword/fair_test.py measures it on recordings nothing was picked on: use that,
# and reset these whenever a network is trained again.
NOISY_NETS = ("franklin_noisy.bin", "franklin_noisy_talk.bin")
NOISY_THRESHOLD = 0.99
NOISY_THRESHOLD_ALONE = 0.998       # with only the first
# Ordinary talking gives them many chances to be wrong, and both false wakes of 2026-12-26 ("the T2 enclosure",
# "I guess I think for this") came mid-sentence, seconds after Core had turned down other talking. So for CHATTER_S
# after that they have to be surer. The word model and sherpa still count as always.
CHATTER_THRESHOLD = 0.998
CHATTER_THRESHOLD_ALONE = 0.9999
CHATTER_S = 10.0
CHATTER_SPEECH_MS = 1000      # nearly the whole clip: a "Franklin" with a pause around it that was missed is shorter
CHATTER_NOISY_MAX = 0.5       # it sounded nothing like the name, or it may have been a missed one
QUIET_OWW_THRESHOLD = 0.95    # the word model must be this sure when Silero hears nobody


class WakeConfirmer:
    """Thread-safe Stage-2 wake verifier using ONNX Runtime + Sherpa-ONNX + Silero VAD."""

    def __init__(self, cfg: WakeCfg, wake_word: str = "Franklin"):
        self.cfg = cfg
        self.wake_word = wake_word or "Franklin"
        self.ready = False

        self._np = None
        self._mel = None
        self._emb = None
        self._ww = None
        self._ww_in = ""
        self._n_feats = 16
        self._silero = None
        self._turn_end = None
        self._last_word: LastWord | None = None
        self._kws = None
        self._noisy: list[WakeNet] = []
        self._chatter_at: float | None = None       # when T2 last took ordinary talking for its name
        self._warm = None               # WakeStream's starting state, filled in on first use

        if not cfg.stage2_enabled:
            log.info("Stage-2 wake confirmation disabled in config")
            return

        self._load_models(Path(cfg.models_dir))

    def _load_models(self, models_dir: Path) -> None:
        if not models_dir.is_dir():
            # Fallback to package-adjacent `models/` directory
            alt = Path(__file__).resolve().parent.parent / "models"
            if alt.is_dir():
                models_dir = alt
            else:
                log.warning("Stage-2 models dir not found (%s); running Stage-1 only", models_dir)
                return

        try:
            import numpy as np
            import onnxruntime as ort
        except ImportError:
            log.warning("numpy/onnxruntime not installed; Stage-2 wake confirm disabled (pip install '.[wake]')")
            return

        self._np = np
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 2
        opts.inter_op_num_threads = 1
        opts.log_severity_level = 3

        def load_ort(path: Path):
            return ort.InferenceSession(str(path), sess_options=opts, providers=["CPUExecutionProvider"])

        # 1. openWakeWord 3-model chain (melspectrogram + embedding_model + franklin.onnx)
        mel_p = models_dir / "melspectrogram.onnx"
        emb_p = models_dir / "embedding_model.onnx"
        ww_p = models_dir / self.cfg.oww_model
        if mel_p.is_file() and emb_p.is_file() and ww_p.is_file():
            self._mel = load_ort(mel_p)
            self._emb = load_ort(emb_p)
            self._ww = load_ort(ww_p)
            self._ww_in = self._ww.get_inputs()[0].name
            self._n_feats = int(self._ww.get_inputs()[0].shape[1])
            log.info("Stage-2 openWakeWord loaded: %s", ww_p.name)

        for name in NOISY_NETS:
            if (models_dir / name).is_file():
                try:
                    self._noisy.append(WakeNet(models_dir / name, np))
                    log.info("Stage-2 noisy-room model loaded: %s", name)
                except (ValueError, OSError) as e:
                    log.warning("Stage-2 noisy-room model skipped: %s", e)

        # 2. Silero VAD v6 speech check
        sil_p = models_dir / "silero_vad.onnx"
        if sil_p.is_file():
            self._silero = load_ort(sil_p)
            log.info("Stage-2 Silero VAD loaded: %s", sil_p.name)

        # 3. Sherpa-ONNX keyword spotter
        kws_dir = models_dir / KWS_DIR_NAME
        if kws_dir.is_dir():
            try:
                import sentencepiece
                import sherpa_onnx

                bpe = sentencepiece.SentencePieceProcessor(model_file=str(kws_dir / "bpe.model"))
                label = self.wake_word.upper().replace(" ", "_")
                lines = []
                for spelling in [self.wake_word, *self.cfg.keyword_variants]:
                    word, _, thr = spelling.partition("#")
                    toks = " ".join(bpe.encode(word.strip().upper(), out_type=str))
                    t_val = float(thr) if thr else self.cfg.sherpa_threshold
                    lines.append(f"{toks} :{self.cfg.sherpa_boost} #{t_val} @{label}")
                kw_file = kws_dir / "keywords_t2.txt"
                kw_file.write_text("\n".join(lines) + "\n", encoding="utf-8")
                self._kws = sherpa_onnx.KeywordSpotter(
                    tokens=str(kws_dir / "tokens.txt"),
                    encoder=str(kws_dir / f"encoder-{KWS_NET}"),
                    decoder=str(kws_dir / f"decoder-{KWS_NET}"),
                    joiner=str(kws_dir / f"joiner-{KWS_NET}"),
                    keywords_file=str(kw_file),
                    keywords_threshold=self.cfg.sherpa_threshold,
                    keywords_score=self.cfg.sherpa_boost,
                    num_threads=2,
                    max_active_paths=4,
                    num_trailing_blanks=1,
                )
                log.info("Stage-2 Sherpa KWS loaded for '%s' (+%d variants)",
                         self.wake_word, len(self.cfg.keyword_variants))
            except Exception as e:
                log.warning("Stage-2 Sherpa KWS skipped: %s", e)

        # 4. When the user is done talking. Here, not in the first conversation, which it held up
        if self._silero is not None:
            self._turn_end = TurnEnd(str(models_dir))
            if self._turn_end.ready and self._kws is not None:
                last_word = LastWord(kws_dir, KWS_NET)
                self._last_word = last_word if last_word.ready else None

        self.ready = (self._ww is not None) or (self._kws is not None)

    def _run_oww(self, pcm_i16, hold_frames: int) -> float:
        np = self._np
        if self._ww is None or np is None:
            return 0.0
        # 0.32 s of trailing silence so final syllables complete their mel window
        full = np.concatenate((pcm_i16, np.zeros(OWW_CHUNK * 4, dtype=np.int16)))
        stream = WakeStream(self)
        recent: collections.deque[float] = collections.deque(maxlen=max(1, hold_frames))
        best = 0.0
        for idx in range(len(full) // OWW_CHUNK):
            recent.append(stream.step(full[idx * OWW_CHUNK : (idx + 1) * OWW_CHUNK]))
            if len(recent) == recent.maxlen:
                best = max(best, min(recent))
        return best

    def _run_sherpa(self, pcm_i16) -> bool:
        np = self._np
        if self._kws is None or np is None:
            return False
        # Pad 320 ms trailing silence so streaming zipformer flushes the final word piece
        padded = np.concatenate((pcm_i16, np.zeros(int(RATE * 0.32), dtype=np.int16)))
        stream = self._kws.create_stream()
        stream.accept_waveform(RATE, padded.astype(np.float32) / 32768.0)
        stream.input_finished()
        while self._kws.is_ready(stream):
            self._kws.decode_stream(stream)
            if self._kws.get_result(stream):
                return True
        return False

    def _run_silero_speech_ms(self, pcm_i16) -> int:
        np = self._np
        if self._silero is None or np is None:
            return 999  # No Silero loaded -> don't block
        audio = pcm_i16.astype(np.float32) / 32768.0
        state = np.zeros((2, 1, 128), dtype=np.float32)
        ctx = np.zeros((1, 64), dtype=np.float32)
        sr = np.array(RATE, dtype=np.int64)
        speech_chunks = 0
        for off in range(0, len(audio) - 512 + 1, 512):
            x = np.concatenate((ctx, audio[None, off : off + 512]), axis=1)
            p, state = self._silero.run(None, {"input": x, "state": state, "sr": sr})
            ctx = x[:, -64:]
            if float(p[0, 0]) >= 0.45:
                speech_chunks += 1
        return speech_chunks * 32

    def turn_watcher(self, pause_s: float) -> TurnWatcher | None:
        """Tells when the user is done talking, if its model is here."""
        if self._silero is None or self._np is None:
            return None
        if self._turn_end is None:
            self._turn_end = TurnEnd(self.cfg.models_dir)
        if not self._turn_end.ready:
            return None
        return TurnWatcher(self._speech_prob, self._turn_end, pause_s, self._last_word)

    def _speech_prob(self, chunk: bytes, state):
        np = self._np
        ctx, hidden = state or (np.zeros((1, 64), dtype=np.float32), np.zeros((2, 1, 128), dtype=np.float32))
        audio = np.frombuffer(chunk, dtype=np.int16).astype(np.float32) / 32768.0
        x = np.concatenate((ctx, audio[None]), axis=1)
        p, hidden = self._silero.run(None, {"input": x, "state": hidden, "sr": np.array(RATE, dtype=np.int64)})
        return float(p[0, 0]), (x[:, -64:], hidden)

    def speech_over_reply(self) -> SpeechOverReply | None:
        return SpeechOverReply(self) if self._silero is not None and self._np is not None else None

    def verify(self, pcm16_bytes: bytes, barge_in: bool = False) -> WakeConfirmResult:
        """Synchronously verify a 16 kHz mono PCM16 preroll clip (call in executor)."""
        t0 = time.monotonic()
        if not self.ready or self._np is None:
            return WakeConfirmResult(accepted=True, reason="stage2_unavailable")

        n_samples = len(pcm16_bytes) // 2
        if n_samples < 1600:  # < 100 ms
            return WakeConfirmResult(accepted=False, reason="clip_too_short")

        pcm_i16 = self._np.frombuffer(pcm16_bytes[: n_samples * 2], dtype=self._np.int16)

        # 1. Silero voice check first on non-barge-in wakes, so sherpa never sees empty-room noise.
        # T2's mic is quiet, and Silero finds no speech at all in a "Franklin" said from across
        # the room, so it hears the clip boosted the same way the live model does.
        if self.cfg.speech_gain_db:
            boosted = apply_gain_pcm16(pcm16_bytes[: n_samples * 2], self.cfg.speech_gain_db)
            speech_ms = self._run_silero_speech_ms(self._np.frombuffer(boosted, dtype=self._np.int16))
        else:
            speech_ms = self._run_silero_speech_ms(pcm_i16)
        quiet = not barge_in and speech_ms < self.cfg.speech_min_ms
        # Silero misses a softly said "Franklin" that the word model is certain of, and noise without
        # speech doesn't fool that model (0 of 1,430 ESC-50 clips), so it can overrule Silero.
        oww_score = self._run_oww(pcm_i16, hold_frames=max(1, self.cfg.oww_frames)) if quiet else 0.0
        if quiet and oww_score < max(QUIET_OWW_THRESHOLD, self.cfg.oww_threshold):
            ms = (time.monotonic() - t0) * 1000.0
            res = WakeConfirmResult(
                accepted=False, oww_score=oww_score, speech_ms=speech_ms, elapsed_ms=ms, reason="no_speech",
            )
            log.info("Stage-2 REJECTED (no speech: %d ms < %d ms, %.0f ms)",
                     speech_ms, self.cfg.speech_min_ms, ms)
            if self.cfg.save_clips_dir:
                self._save_clip(pcm16_bytes, False, oww_score)
            return res

        # 2. Custom Nov 24 openWakeWord "franklin.onnx"
        thr = self.cfg.barge_in_threshold if barge_in else self.cfg.oww_threshold
        frames = max(1, self.cfg.oww_frames - (1 if barge_in else 0))
        if not quiet:
            oww_score = self._run_oww(pcm_i16, hold_frames=frames)

        # 3. Sherpa KWS (runs only if openWakeWord didn't already clearly pass -> saves ~10 ms!)
        sherpa_hit = False
        if oww_score < thr:
            sherpa_hit = self._run_sherpa(pcm_i16)

        accepted = (oww_score >= thr) or sherpa_hit
        noisy = 0.0
        if not accepted and not barge_in and self._noisy:
            alone = len(self._noisy) == 1
            usual = NOISY_THRESHOLD_ALONE if alone else NOISY_THRESHOLD
            chatter = self._chatter_at is not None and t0 - self._chatter_at < CHATTER_S
            needed = (CHATTER_THRESHOLD_ALONE if alone else CHATTER_THRESHOLD) if chatter else usual
            noisy = 1.0
            for net in self._noisy:
                score = net.score(pcm_i16)
                # min(1.0, NaN) is 1.0, which would count a failed inference as agreement.
                noisy = min(noisy, score) if 0.0 <= score <= 1.0 else 0.0
                if noisy < CHATTER_NOISY_MAX:
                    break                       # that's a no, whatever the other one says
            accepted = noisy >= needed
            if noisy >= usual and not accepted:
                log.info("Probably just people talking: %.4f sure it's the name, needs %.4f", noisy, needed)
            if speech_ms >= CHATTER_SPEECH_MS and noisy < CHATTER_NOISY_MAX:
                self._chatter_at = t0
        ms = (time.monotonic() - t0) * 1000.0
        reason = "oww" if oww_score >= thr else "sherpa" if sherpa_hit else "noisy" if accepted else "below_threshold"

        log.info("Stage-2 %s (%s: oww=%.2f [thr=%.2f], sherpa=%s, noisy=%.2f, speech=%dms, barge=%s, %.0fms)",
                 "ACCEPTED" if accepted else "REJECTED",
                 reason, oww_score, thr, sherpa_hit, noisy, speech_ms, barge_in, ms)

        # Optional real-room clip harvesting for training future on-device T2 neural models
        # (other rejections go to "rejected", kept apart from the near misses used in training)
        if self.cfg.save_clips_dir:
            self._save_clip(pcm16_bytes, accepted, oww_score)

        return WakeConfirmResult(
            accepted=accepted,
            oww_score=oww_score,
            sherpa_hit=sherpa_hit,
            speech_ms=speech_ms,
            elapsed_ms=ms,
            reason=reason,
        )

    def _save_clip(self, pcm16_bytes: bytes, accepted: bool, score: float,
                   folder: str | None = None) -> None:
        try:
            category = "pos" if accepted else ("near_miss" if score >= 0.25 else "rejected")
            d = Path(self.cfg.save_clips_dir).expanduser() / (folder or category)
            d.mkdir(parents=True, exist_ok=True)
            name = f"{time.strftime('%Y%m%d-%H%M%S')}_{time.time_ns()}_{int(score * 100):02d}.wav"
            (d / name).write_bytes(pcm16_to_wav(pcm16_bytes, RATE))
        except OSError:
            pass


class SpeechOverReply:
    """Hears a person in the mic while T2 is talking.

    T2 cancels most of its own voice, and what's left is about as loud as someone 5 ft away, so loudness
    can't tell them apart. Silero can, because that leftover hardly sounds like speech. But its memory goes
    numb after a few seconds of it and then misses people too, so two copies take turns starting over.
    Boosted 30 dB, this caught 15 of 17 voices recorded over T2 at 60% volume, with about 1 false alarm
    a minute.
    """

    BOOST = 10 ** (30 / 20)
    WINDOW = 8                  # chunks of 32 ms: how long someone has to sound like they're talking
    LIFE = 62                   # chunks until a copy starts over; it's trusted for the second half

    def __init__(self, confirmer: WakeConfirmer):
        self._c = confirmer
        self.reset()

    def reset(self) -> None:
        self._left = b""
        self._copies = [self._fresh(0), self._fresh(self.LIFE // 2)]

    def _fresh(self, age: int) -> dict:
        np = self._c._np
        return {"age": age, "state": np.zeros((2, 1, 128), dtype=np.float32),
                "ctx": np.zeros((1, 64), dtype=np.float32), "recent": collections.deque(maxlen=self.WINDOW)}

    def feed(self, pcm16: bytes) -> tuple[float, float]:
        """How sure it is that someone is talking: over the last 256 ms, and right now."""
        np = self._c._np
        data = self._left + pcm16
        usable = len(data) // 1024 * 1024
        self._left = data[usable:]
        audio = np.clip(np.frombuffer(data[:usable], dtype=np.int16).astype(np.float32) / 32768.0 * self.BOOST, -1, 1)
        for off in range(0, len(audio), 512):
            for i, copy in enumerate(self._copies):
                if copy["age"] >= self.LIFE:
                    copy = self._copies[i] = self._fresh(0)
                x = np.concatenate((copy["ctx"], audio[None, off : off + 512]), axis=1)
                p, copy["state"] = self._c._silero.run(
                    None, {"input": x, "state": copy["state"], "sr": np.array(RATE, dtype=np.int64)})
                copy["ctx"] = x[:, -64:]
                copy["recent"].append(float(p[0, 0]))
                copy["age"] += 1
        older = max(self._copies, key=lambda copy: copy["age"])
        recent = older["recent"]
        if len(recent) < self.WINDOW:
            return 0.0, 0.0
        return sum(recent) / self.WINDOW, recent[-1]


class WakeStream:
    """The openWakeWord chain, one 80 ms chunk at a time.

    It starts as if it had already heard 1.6 s of silence, which fills the model's 16-embedding
    window cleanly. That start is worked out once per WakeConfirmer and copied.
    """

    def __init__(self, confirmer: WakeConfirmer):
        self._c = confirmer
        self._np = np = confirmer._np
        if confirmer._warm is None:
            self._raw = np.zeros(OWW_CHUNK + 480, dtype=np.float32)
            self._mels = np.ones((76, 32), dtype=np.float32)
            self._feats = np.zeros((confirmer._n_feats, 96), dtype=np.float32)
            silence = np.zeros(OWW_CHUNK, dtype=np.int16)
            for _ in range(confirmer._n_feats + 4):
                self._embed(silence)
            confirmer._warm = (self._raw, self._mels, self._feats)
        self._raw, self._mels, self._feats = confirmer._warm

    def _embed(self, chunk) -> None:
        # Always new arrays, never edited in place: the warm start is shared
        np, c = self._np, self._c
        self._raw = np.concatenate((self._raw, chunk.astype(np.float32)))[-(OWW_CHUNK + 480):]
        mel = np.squeeze(c._mel.run(None, {"input": self._raw[None, :]})[0]) / 10.0 + 2.0
        self._mels = np.vstack((self._mels, mel))[-76:]
        emb = c._emb.run(None, {"input_1": self._mels[None, :, :, None]})[0].reshape(-1)
        self._feats = np.vstack((self._feats[1:], emb))

    def step(self, chunk) -> float:
        """Score after hearing one more 80 ms chunk (int16 samples)."""
        self._embed(chunk)
        return float(self._c._ww.run(None, {self._c._ww_in: self._feats[None]})[0].reshape(-1)[0])
