"""T2's own wake-word network (firmware/main/t2_neural_wake.c), run here in numpy as one more opinion.

Core's big model learned "Franklin" from quiet speech and turns down most of them with someone else talking.
This one is trained like T2's (firmware/tools/wakeword/), with louder noise and voices behind the word. By itself
it wakes to ordinary speech a few times an hour, so it only counts when T2 heard the name too.
"""
from __future__ import annotations

import struct
from pathlib import Path

RATE, FFT, WIN, HOP, MELS, FRAMES, STRIDE = 16000, 512, 400, 160, 40, 64, 2
BLOCKS, KERNEL = 4, 5


class WakeNet:
    def __init__(self, path: Path, np):
        self._np = np
        raw = path.read_bytes()
        if len(raw) < 32:
            raise ValueError(f"{path.name} has a truncated header")
        magic, version, mels, frames, ch, _thr, _hold, _maybe = struct.unpack_from("<4sIIIIfII", raw)
        if magic != b"T2MW" or version != 2 or (mels, frames) != (MELS, FRAMES) or not 8 <= ch <= 128:
            raise ValueError(f"{path.name} isn't a wake-word model for this version")
        at = 32

        def take(n, dtype):
            nonlocal at
            out = np.frombuffer(raw, dtype, n, at)
            if out.dtype.kind == "f" and not np.isfinite(out).all():
                raise ValueError(f"{path.name} contains non-finite parameters")
            at += out.nbytes
            return out

        self._mu, self._inv_sd = take(MELS, "<f4"), take(MELS, "<f4")
        self._layers = {}
        for name, n_in in [("stem", MELS)] + [(f"{t}{b}", KERNEL if t == "dw" else ch) for b in range(BLOCKS) for t in ("dw", "pw")]:
            q = take(ch * n_in, np.int8).reshape(ch, n_in).astype(np.float32)
            self._layers[name] = (q, take(ch, "<f4"), take(ch, "<f4"))
        self._head = take((FRAMES >> (BLOCKS - 1)) * ch, "<f4"), take(1, "<f4")[0]
        if at != len(raw):
            raise ValueError(f"{path.name} is damaged")
        self._hann = (0.5 - 0.5 * np.cos(2 * np.pi * np.arange(WIN) / (WIN - 1))).astype(np.float32)
        self._bands = self._mel_bands()
        # The room before and after the clip, so its first and last frames are judged like the rest
        rng = np.random.default_rng(0)
        self._before, self._after = rng.normal(0, 6, RATE), rng.normal(0, 6, int(0.3 * RATE))

    def _mel_bands(self):
        np = self._np
        lo, hi = (2595 * np.log10(1 + hz / 700) for hz in (60.0, 7600.0))
        edges = 700 * (10 ** (np.linspace(lo, hi, MELS + 2) / 2595) - 1) * FFT / RATE
        k = np.arange(FFT // 2 + 1)[None]
        left, mid, right = edges[:-2, None], edges[1:-1, None], edges[2:, None]
        return np.maximum(0, np.minimum((k - left) / (mid - left), (right - k) / (right - mid))).astype(np.float32)

    def score(self, pcm_i16) -> float:
        """How sure it is that the clip says "Franklin": its best run of 60 ms."""
        np = self._np
        x = np.concatenate((self._before, pcm_i16.astype(np.float32), self._after)).astype(np.float32) / 32768
        frames = np.lib.stride_tricks.sliding_window_view(x, WIN)[::HOP] * self._hann
        power = np.abs(np.fft.rfft(frames, n=FFT, axis=1)).astype(np.float32) ** 2
        mel = np.log(power @ self._bands.T + 1e-6)
        x = np.lib.stride_tricks.sliding_window_view(mel, FRAMES, axis=0)[::STRIDE].transpose(0, 2, 1)

        def scaled(v, name):
            return np.clip(v * self._layers[name][1] + self._layers[name][2], 0, 6)

        x = scaled(((x - self._mu) * self._inv_sd) @ self._layers["stem"][0].T, "stem")
        for b in range(BLOCKS):
            padded, q = np.pad(x, ((0, 0), (KERNEL // 2,) * 2, (0, 0))), self._layers[f"dw{b}"][0]
            x = scaled(sum(padded[:, j : j + x.shape[1]] * q[:, j] for j in range(KERNEL)), f"dw{b}")
            x = scaled(x @ self._layers[f"pw{b}"][0].T, f"pw{b}")
            if b < BLOCKS - 1:
                x = 0.5 * (x[:, 0::2] + x[:, 1::2])
        weights, bias = self._head
        p = 1 / (1 + np.exp(-(x.reshape(len(x), -1) @ weights + bias)))
        return float(np.minimum(np.minimum(p[:-2], p[1:-1]), p[2:]).max())
