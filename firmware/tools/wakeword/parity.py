"""Check that T2's C detector (built for the Mac as host/harness) and the Python trainer agree.

  python parity.py MODEL.bin

Runs the same audio (a macOS voice saying "Franklin" in some noise) through features.py + train.q_scores
and through the C, and compares every network run's score.
"""
import os
from pathlib import Path
import struct
import subprocess
import sys
import tempfile

import numpy as np

from features import EVAL_STRIDE, N_FRAMES, N_MELS, log_mel
from train import N_BLOCKS, T_OUT, q_scores, trigger_events


def load_t2mw(path):
    b = Path(path).read_bytes()
    magic, ver, n_mels, n_frames, ch, thr, hold, maybe = struct.unpack_from("<4sIIIIfII", b, 0)
    if (magic, ver, n_mels, n_frames) != (b"T2MW", 2, N_MELS, N_FRAMES) or not 8 <= ch <= 128:
        raise ValueError("Expected a version 2 T2 wake model")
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
    if o != len(b):
        raise ValueError("Unexpected trailing bytes in T2 wake model")
    return out, thr, hold or 3, np.float32(maybe / 10000)


def main():
    model = sys.argv[1]
    ql, thr, hold, maybe = load_t2mw(model)
    with tempfile.TemporaryDirectory() as td:
        wav = os.path.join(td, "a.wav")
        subprocess.run(["say", "-v", "Samantha", "-o", wav, "--file-format=WAVE", "--data-format=LEI16@16000",
                        "Hello there. Franklin, what time is it?"], check=True)
        import wave
        with wave.open(wav) as w:
            x = np.frombuffer(w.readframes(w.getnframes()), "<i2").astype(np.float32)
        if not len(x) or not x.any():
            sys.exit("Speech synthesis produced no audio to compare")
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
    rows = [line.split() for line in out.splitlines()]
    actual_frames = [int(frame) for frame, _, _ in rows]
    if not len(pts) or not np.array_equal(actual_frames, pts):
        sys.exit(f"Inference frames differ: expected {len(pts)} runs, received {len(rows)}")
    cs = np.array([float(value) for _, value, _ in rows])
    actual_hits = [(int(frame), int(hit)) for frame, _, hit in rows if int(hit)]
    expected_hits = list(trigger_events(py, pts, np.zeros(len(mel), dtype=int), thr, hold, maybe))
    if actual_hits != expected_hits:
        sys.exit(f"Trigger events differ: C {actual_hits}, Python {expected_hits}")
    d = np.abs(cs - py)
    print(f"{len(pts)} runs compared; max |C - Python| = {d.max():.2e}, mean {d.mean():.2e}")
    i = np.argmax(d)
    print(f"worst at frame {pts[i]}: C {cs[i]:.5f} Python {py[i]:.5f}")
    if not np.all(d <= 1e-4):
        sys.exit("Inference scores differ by more than 0.0001")


if __name__ == "__main__":
    main()
