"""Check that T2's C detector (built for the Mac as host/harness) and the Python trainer agree.

  python parity.py MODEL.bin

Runs the same audio (a macOS voice saying "Franklin" in some noise) through features.py + train.q_scores
and through the C, and compares every network run's score.
"""
import os
import subprocess
import sys
import tempfile

import numpy as np

from features import EVAL_STRIDE, N_FRAMES, log_mel
from train import N_BLOCKS, T_OUT, q_scores
import struct


def load_t2mw(path):
    b = open(path, "rb").read()
    magic, ver, n_mels, n_frames, ch, thr, hold, _ = struct.unpack_from("<4sIIIIfII", b, 0)
    assert magic == b"T2MW" and ver == 2
    o = 32

    def take(n, dt):
        nonlocal o
        a = np.frombuffer(b, dt, n, o)
        o += a.nbytes
        return a

    out = {"mu": take(n_mels, "<f4"), "inv_sd": take(n_mels, "<f4")}
    names = [("stem", n_mels)] + [(f"{t}{k}", 5 if t == "dw" else ch) for k in range(N_BLOCKS) for t in ("dw", "pw")]
    for name, n_in in names:
        q = take(ch * n_in, np.int8).reshape(ch, n_in)
        out[name] = (q, take(ch, "<f4"), take(ch, "<f4"))
    out["head"] = (take(T_OUT * ch, "<f4"), take(1, "<f4")[0])
    assert o == len(b), "trailing bytes"
    return out, thr, hold


def main():
    model = sys.argv[1]
    ql, thr, hold = load_t2mw(model)
    with tempfile.TemporaryDirectory() as td:
        wav = os.path.join(td, "a.wav")
        subprocess.run(["say", "-v", "Samantha", "-o", wav, "--file-format=WAVE", "--data-format=LEI16@16000",
                        "Hello there. Franklin, what time is it?"], check=True)
        import wave
        with wave.open(wav) as w:
            x = np.frombuffer(w.readframes(w.getnframes()), "<i2").astype(np.float32)
    rng = np.random.default_rng(1)
    x = np.concatenate((np.zeros(8000), x, np.zeros(8000))) * 0.3 + rng.normal(0, 30, len(x) + 16000)
    pcm = np.clip(np.round(x), -32768, 32767).astype(np.int16)
    pcm = pcm[: len(pcm) // 160 * 160]

    mel = log_mel(pcm)
    pts = np.arange(N_FRAMES - 1, len(mel), EVAL_STRIDE)
    win = mel[pts[:, None] - (N_FRAMES - 1) + np.arange(N_FRAMES)[None, :]]
    py = q_scores(ql, win)

    here = os.path.dirname(os.path.abspath(__file__))
    out = subprocess.run([os.path.join(here, "host", "harness")], input=pcm.tobytes(), capture_output=True,
                         env={**os.environ, "T2_MODEL": os.path.abspath(model)}, check=True).stdout.decode()
    c = {}
    for line in out.split("\n"):
        if line:
            f, sc, _ = line.split()
            c[int(f)] = float(sc)
    cs = np.array([c.get(int(p), np.nan) for p in pts])
    ok = ~np.isnan(cs)
    d = np.abs(cs[ok] - py[ok])
    print(f"{ok.sum()} of {len(pts)} runs compared; max |C - Python| = {d.max():.2e}, mean {d.mean():.2e}; "
          f"peak score C {np.nanmax(cs):.3f}, Python {py.max():.3f}")
    # also the features alone, through the score's sensitivity: report the worst run
    i = np.argmax(np.where(ok, np.abs(np.nan_to_num(cs) - py), 0))
    print(f"worst at frame {pts[i]}: C {cs[i]:.5f} Python {py[i]:.5f}")


if __name__ == "__main__":
    main()
