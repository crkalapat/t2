"""How a T2MW model does in everyday use: the held-out macOS voices (gen.MAC_EVAL_VOICES, never trained
on) saying "Franklin" and sound-alikes at three levels and noise floors, scored as T2 runs it, at a few
threshold / runs-in-a-row settings.

  python evaluate_mac.py MODEL.bin
"""
import os
import re
import subprocess
import sys
import tempfile
import wave

import numpy as np

from features import EVAL_STRIDE, N_FRAMES, log_mel
from parity import load_t2mw
from gen import MAC_EVAL_VOICES
from train import q_scores

PHRASES = ["Franklin.", "Franklin, what's the weather?", "Hey Franklin.", "Franklin, set a timer for ten minutes.",
           "Franklin?", "Okay Franklin, what time is it?"]
NEAR = ["Frankly, I don't know.", "We watched Frankenstein.", "Abraham Lincoln.", "Frank and Lynn went home.",
        "That's a fancy restaurant.", "Thanks a lot.", "Planning a meeting tomorrow."]


NOVELTY = {"Albert", "Bad News", "Bahh", "Bells", "Boing", "Bubbles", "Cellos", "Good News", "Jester", "Organ",
           "Superstar", "Trinoids", "Whisper", "Wobble", "Zarvox", "Deranged", "Hysterical", "Pipe Organ"}


def voices():
    """The Mac's English speaking voices (not the singing and sound-effect ones)."""
    out = subprocess.run(["say", "-v", "?"], capture_output=True, text=True).stdout
    vs = []
    for line in out.splitlines():
        m = re.match(r"^(.*?)\s+(en_[A-Z]{2})\s+#", line)
        if m and m.group(1).split(" (")[0] not in NOVELTY and m.group(1) not in vs:
            vs.append(m.group(1))
    return vs


def say(text, voice):
    with tempfile.TemporaryDirectory() as td:
        p = os.path.join(td, "a.wav")
        try:   # a voice that isn't downloaded can hang instead of failing
            r = subprocess.run(["say", "-v", voice, "-o", p, "--file-format=WAVE", "--data-format=LEI16@16000", text],
                               capture_output=True, timeout=8)
        except subprocess.TimeoutExpired:
            return None
        if r.returncode or not os.path.exists(p):
            return None
        with wave.open(p) as w:
            return np.frombuffer(w.readframes(w.getnframes()), "<i2").astype(np.float32) / 32768


def scores(ql, x, rng, level_db, noise_db):
    x = np.concatenate((np.zeros(16000), x, np.zeros(16000)))
    x = x / (np.abs(x).max() + 1e-9) * 10 ** (level_db / 20) + rng.normal(0, 10 ** (noise_db / 20), len(x))
    pcm = np.clip(np.round(x * 32768), -32768, 32767).astype(np.int16)
    mel = log_mel(pcm)
    pts = np.arange(N_FRAMES - 1, len(mel), EVAL_STRIDE)
    return q_scores(ql, mel[pts[:, None] - (N_FRAMES - 1) + np.arange(N_FRAMES)[None, :]])


def woke(sc, thr, hold):
    run_n = 0
    for s in sc:
        run_n = run_n + 1 if s >= thr else 0
        if run_n >= hold:
            return True
    return False


def main():
    """evaluate_mac.py model.bin [other.bin ...]: every model hears the same clips and noise."""
    vs = [v for v in voices() if v in MAC_EVAL_VOICES and say("Hello.", v) is not None]
    print(f"{len(vs)} held-out macOS voices: {', '.join(vs)}", flush=True)
    clips = {(v, p): say(p, v) for v in vs for p in PHRASES + NEAR}
    conds = ((-12, -70, "normal voice, quiet room"), (-24, -60, "quieter voice, some noise"), (-30, -50, "far, noisy room"))
    for path in sys.argv[1:]:
        ql, thr0, hold0, _ = load_t2mw(path)
        print(f"\n{path}: the file's setting is {thr0:.2f} x {hold0}", flush=True)
        rng = np.random.default_rng(0)
        sc = {c[2]: {k: scores(ql, x, rng, c[0], c[1]) for k, x in clips.items() if x is not None} for c in conds}
        settings = sorted({(round(thr0, 2), hold0), (0.5, 3), (0.6, 3), (0.7, 3), (0.8, 3), (0.5, 4), (0.7, 4), (0.8, 4)})
        for thr, hold in settings:
            line = []
            for _, _, label in conds:
                pos = [woke(v, thr, hold) for (vo, p), v in sc[label].items() if p in PHRASES]
                neg = [woke(v, thr, hold) for (vo, p), v in sc[label].items() if p in NEAR]
                line.append(f"{label}: {np.mean(pos) * 100:3.0f}% caught, {sum(neg)}/{len(neg)} sound-alikes woke it")
            print(f"{thr:.2f} x {hold}: " + " | ".join(line), flush=True)

if __name__ == "__main__":
    main()
