"""What T2 computes from its microphone audio, in numpy: firmware/main/t2_neural_wake.c, frame for frame.

T2 keeps the last 400 samples (25 ms) and, every 160 new samples (10 ms), takes a Hann-windowed 512-point
FFT of them and 40 triangular mel bands (60-7600 Hz) of its power: one log-mel frame. It starts from
silence, so frame k covers samples [160 (k+1) - 400, 160 (k+1)). Every 2nd frame it runs the network on
the last 64 frames (640 ms).
"""

import numpy as np

RATE = 16000
FFT_N = 512
WIN = 400
HOP = 160
N_MELS = 40
N_FRAMES = 64
EVAL_STRIDE = 2


def _hz_to_mel(hz):
    return 2595.0 * np.log10(1.0 + hz / 700.0)


def _mel_to_hz(mel):
    return 700.0 * (10.0 ** (mel / 2595.0) - 1.0)


def mel_matrix():
    """The 40 triangular bands exactly as init_mel_filterbank() builds them, as a [40, 257] matrix."""
    mel_lo, mel_hi = _hz_to_mel(np.float32(60.0)), _hz_to_mel(np.float32(7600.0))
    edges = np.array([_mel_to_hz(mel_lo + (mel_hi - mel_lo) * i / (N_MELS + 1)) * FFT_N / RATE
                      for i in range(N_MELS + 2)], dtype=np.float32)
    fb = np.zeros((N_MELS, FFT_N // 2 + 1), dtype=np.float32)
    for b in range(N_MELS):
        left, center, right = edges[b], edges[b + 1], edges[b + 2]
        for k in range(int(np.floor(left)), min(int(np.ceil(right)), FFT_N // 2) + 1):
            if left <= k <= center and center > left:
                fb[b, k] = (k - left) / (center - left)
            elif center < k <= right and right > center:
                fb[b, k] = (right - k) / (right - center)
    return fb


HANN = (0.5 - 0.5 * np.cos(2.0 * np.pi * np.arange(WIN) / (WIN - 1))).astype(np.float32)
MEL = mel_matrix()


def log_mel(pcm16):
    """[T, 40] float32 log-mel frames of int16 audio, as T2 computes them while it streams."""
    x = np.concatenate((np.zeros(WIN - HOP, np.float32), pcm16.astype(np.float32) / 32768.0))
    n = (len(x) - (WIN - HOP)) // HOP
    if n <= 0:
        return np.zeros((0, N_MELS), np.float32)
    idx = np.arange(n)[:, None] * HOP + np.arange(WIN)[None, :]
    seg = x[idx] * HANN
    spec = np.fft.rfft(seg, n=FFT_N, axis=1)
    pwr = (spec.real ** 2 + spec.imag ** 2).astype(np.float32)
    return np.log(pwr @ MEL.T + 1e-6).astype(np.float32)


def t2_sounds():
    """T2's chimes as firmware/main/t2_sounds.c makes them (0.45 of full scale), before the volume."""
    def seq(notes, total=0.0):
        end = total or max(s + d for s, _, d in notes)
        buf = np.zeros(int(end * RATE) + 1)
        rel_n = int(0.020 * RATE)
        for start, f, dur in notes:
            i0, n = int(start * RATE), int(dur * RATE)
            t = np.arange(n) / RATE
            env = np.exp(-8.0 * t) * np.where(t < 0.004, t / 0.004, 1.0)
            rel = min(rel_n, n)
            env[n - rel:] *= 0.5 * (1 + np.cos(np.pi * np.arange(rel) / rel))
            w = np.sin(2 * np.pi * f * t) + 0.25 * np.sin(4 * np.pi * f * t) + 0.08 * np.sin(6 * np.pi * f * t)
            m = min(n, len(buf) - i0)
            buf[i0:i0 + m] += (w * env)[:m]
        return (buf / (np.abs(buf).max() + 1e-9) * 0.45).astype(np.float32)
    return [
        seq([(0.00, 659.3, 0.16), (0.06, 987.8, 0.22)]),
        seq([(0.00, 440.0, 0.22), (0.11, 329.6, 0.30)]),
        seq([(0.00, 523.3, 0.26), (0.08, 659.3, 0.26), (0.16, 784.0, 0.38)]),
        seq([(0.00, 1046.5, 0.04)]),
        seq([(0.00, 784.0, 0.11), (0.07, 523.3, 0.18)]),
        seq([(0.00, 523.3, 0.11), (0.07, 784.0, 0.18)]),
        seq([(0.00, 880.0, 0.11), (0.17, 880.0, 0.11), (0.34, 880.0, 0.11), (0.51, 880.0, 0.11)], 1.1),
        seq([(0.00, 1174.7, 0.14), (0.18, 1568.0, 0.24)], 0.9),
    ]
