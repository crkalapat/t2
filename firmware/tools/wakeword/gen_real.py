"""Turn real "Franklin"s T2 recorded into training data for train.py, next to gen.py's made-up ones.

  python gen_real.py OUT.npz --clips DIR[,DIR...] --models ../../../core/models \
      --speech LIBRISPEECH/dev-clean --hold-out 20261221,20261222 --copies 60

DIR is a clip folder Franklin Core saves (`[wake] save_clips_dir`): pos/ holds wakes its Stage-2 agreed
with, rejected/ the ones it threw out. Names start with the day, and whole days are held out, so a
held-out clip never has a neighbour from the same minute in the training set. Copies vary the level,
pitch, tone, room and background, some with another voice about as loud as the word, which is what T2's
own speaker sounds like when someone talks over it. Held-out clips are kept as they were recorded.

The clips are private recordings: keep them and OUT.npz out of git.
"""

import argparse
import glob
import hashlib
import multiprocessing as mp
import os
import wave

import numpy as np

import gen
from features import HOP, N_FRAMES, RATE

CHUNK = 1280                    # Core's model looks at 80 ms at a time
SPEECH = []
ONSET_LAG_S = 0.0               # how long after the word's end that model first says yes (see --calibrate)


class Stage2:
    """core/models/franklin.onnx run the way Core's wake_confirm.py does, giving a score per 80 ms."""

    def __init__(self, folder):
        import onnxruntime as ort
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 1
        def load(name):
            return ort.InferenceSession(os.path.join(folder, name), sess_options=opts,
                                        providers=["CPUExecutionProvider"])
        self.mel, self.emb, self.ww = load("melspectrogram.onnx"), load("embedding_model.onnx"), load("franklin.onnx")
        self.inp = self.ww.get_inputs()[0].name
        self.n = int(self.ww.get_inputs()[0].shape[1])

    def scores(self, pcm):
        lead = self.n + 4
        x = np.concatenate((np.zeros(CHUNK * lead, np.int16), pcm, np.zeros(CHUNK * 4, np.int16)))
        raw, mels = np.zeros(480, np.float32), np.ones((76, 32), np.float32)
        feats, out = np.zeros((self.n, 96), np.float32), []
        for i in range(len(x) // CHUNK):
            raw = np.concatenate((raw, x[i * CHUNK:(i + 1) * CHUNK].astype(np.float32)))[-(CHUNK + 480):]
            m = np.squeeze(self.mel.run(None, {"input": raw[None]})[0]) / 10.0 + 2.0
            mels = np.vstack((mels, m))[-76:]
            e = self.emb.run(None, {"input_1": mels[None, :, :, None]})[0].reshape(-1)
            feats = np.vstack((feats[1:], e))
            if i >= lead:
                out.append(float(self.ww.run(None, {self.inp: feats[None]})[0].reshape(-1)[0]))
        return np.array(out)                    # out[k] has heard up to sample (k + 1) * CHUNK

    def word_end(self, pcm):
        """The sample the word ends at, to about 40 ms, or None when the model never hears it."""
        s = self.scores(pcm)
        on = np.flatnonzero(s >= 0.5)
        return None if len(on) == 0 else int((on[0] + 1) * CHUNK - ONSET_LAG_S * RATE)


def read(path):
    with wave.open(path) as w:
        return np.frombuffer(w.readframes(w.getnframes()), "<i2")


def load_clips(folders, kind):
    seen, out = set(), []
    for d in folders:
        if "fair-test" in os.path.abspath(os.path.expanduser(d)).split(os.sep):
            raise SystemExit(f"{d} is the test nothing may be trained on (fair_test.py)")
        for p in sorted(glob.glob(os.path.join(os.path.expanduser(d), kind, "*.wav"))):
            a = read(p)
            h = hashlib.md5(a.tobytes()).hexdigest()
            if h not in seen and len(a) >= RATE:
                seen.add(h)
                out.append((os.path.basename(p)[:8], a.astype(np.float64) / 32768))
    return out


def room_tone(a, n, rng):
    """n samples like the quietest 200 ms of the clip, so there's no edge where the clip starts or stops."""
    k = RATE // 5
    starts = range(0, len(a) - k, k // 4)
    q = a[min(starts, key=lambda s: np.sum(a[s:s + k] ** 2)):][:k]
    spec = np.abs(np.fft.rfft(q))
    f = np.interp(np.linspace(0, 1, n // 2 + 1), np.linspace(0, 1, len(spec)), spec)
    x = np.fft.irfft(f * np.exp(2j * np.pi * rng.random(len(f))), n)
    return x / (np.sqrt(np.mean(x ** 2)) + 1e-12) * np.sqrt(np.mean(q ** 2))


def extend(a, rng, before, after):
    f = RATE // 100
    pre, post = room_tone(a, before + f, rng), room_tone(a, after + f, rng)
    up = np.linspace(0, 1, f)
    out = np.concatenate((pre[:before], a, post[f:]))
    out[before:before + f] = pre[before:] * (1 - up) + a[:f] * up
    e = before + len(a)
    out[e - f:e] = a[-f:] * (1 - up) + post[:f] * up
    return out


def labels(n, end_sample):
    """gen.py's rule, given only where the word ends (a "Franklin" takes about half a second)."""
    end = (np.arange(n) + 1) * HOP
    lab = np.full(n, -1, np.int8)
    lab[end <= end_sample - int(0.35 * RATE)] = 0
    lab[(end >= end_sample - int(0.04 * RATE)) & (end <= end_sample + int(0.24 * RATE))] = 1
    lab[end >= end_sample + int(0.70 * RATE)] = 0
    lab[: N_FRAMES - 1] = -1
    return lab


def someone_talking(rng, n):
    """n samples of LibriSpeech, unit RMS."""
    import soundfile
    x = np.zeros(0)
    while len(x) < n:
        x = np.concatenate((x, soundfile.read(SPEECH[rng.integers(len(SPEECH))])[0]))
    s = int(rng.integers(0, len(x) - n + 1))
    return gen._unit(x[s:s + n])


def worker_init(speech):
    global SPEECH
    SPEECH = speech
    gen.worker_init("")


def make(job):
    kind, seed, a, end = job
    rng = np.random.default_rng(seed)
    if kind.endswith("_eval"):                  # as recorded, with room tone around it
        before = RATE
        x = extend(a, rng, before, RATE // 2)
        m = gen.log_mel(np.clip(np.round(x * 32768), -32768, 32767).astype(np.int16))
        return kind, m, labels(len(m), before + end) if end is not None else gen._neg_labels(len(m))
    before = int(rng.uniform(0.7, 1.3) * RATE)
    x = extend(a, rng, before, int(rng.uniform(0.5, 1.0) * RATE))
    at = None if end is None else before + end
    if rng.random() < 0.6:
        n = len(x)
        x = gen.warp(rng, x)
        at = None if at is None else int(at * len(x) / n)
    if rng.random() < 0.7:
        x = gen.channel(rng, x)
    if rng.random() < 0.4:
        x = gen.room(rng, x)[: len(x)]
    w = x if at is None else x[max(0, at - RATE // 2):at]
    sig = np.sqrt(np.mean(w ** 2)) + 1e-9
    r = rng.random()
    # Noisy rooms are where it misses: up to as loud as the word itself, sometimes both at once
    if r < 0.45 and SPEECH:      # someone else, or T2 itself, talking at the same time
        x = x + someone_talking(rng, len(x)) * sig * 10 ** (rng.uniform(-18, 2) / 20)
    if 0.35 < r < 0.85:
        x = x + gen.background(rng, len(x), gen.TRAIN_SPEAKERS) * sig * 10 ** (-rng.uniform(-2, 28) / 20)
    m = gen.frames(x, rng)
    return kind, m, labels(len(m), at) if at is not None else gen._neg_labels(len(m))


def calibrate(st):
    lags = []
    for v in ("Samantha", "Daniel", "Karen", "Moira", "Rishi", "Alex", "Fred"):
        for rate in (150, 180, 210):
            a = gen.say_mac("Franklin.", v, rate)
            if a is None or np.abs(a).max() < 1e-4:
                continue
            word, s, e = gen.trim(a)
            for shift in (0, 400, 800):
                x = np.concatenate((np.zeros(RATE // 2 + shift), word[s:e + 1], np.zeros(RATE // 2)))
                pcm = (x / np.abs(x).max() * 3000 + np.random.default_rng(1).normal(0, 8, len(x))).astype(np.int16)
                on = np.flatnonzero(st.scores(pcm) >= 0.5)
                if len(on):
                    lags.append((on[0] + 1) * CHUNK / RATE - (RATE // 2 + shift + e + 1 - s) / RATE)
    print(f"{len(lags)} clips: Core's model first says yes {np.median(lags) * 1000:.0f} ms after the word ends "
          f"(10th to 90th percentile {np.percentile(lags, 10) * 1000:.0f} to {np.percentile(lags, 90) * 1000:.0f} ms)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out", nargs="?")
    ap.add_argument("--clips", default="")
    ap.add_argument("--models", required=True)
    ap.add_argument("--speech", default="", help="LibriSpeech folder, for voices behind the word")
    ap.add_argument("--hold-out", default="", help="days (YYYYMMDD) to measure on, comma-separated")
    ap.add_argument("--copies", type=int, default=60)
    ap.add_argument("--calibrate", action="store_true", help="measure ONSET_LAG_S on macOS voices and stop")
    args = ap.parse_args()
    st = Stage2(args.models)
    if args.calibrate:
        return calibrate(st)
    held = set(args.hold_out.split(","))
    speech = sorted(glob.glob(os.path.join(args.speech, "**", "*.flac"), recursive=True)) if args.speech else []
    rng = np.random.default_rng(0)
    jobs, count = [], {}
    for folder, tag in (("pos", "pos_real"), ("rejected", "neg_real")):
        for day, a in load_clips(args.clips.split(","), folder):
            pcm = np.round(a * 32768).astype(np.int16)
            end = st.word_end(pcm)
            if (tag == "pos_real") != (end is not None):
                continue                        # the two models disagree on what this is: teach neither
            kind = tag + ("_eval" if day in held else "")
            count[kind] = count.get(kind, 0) + 1
            for _ in range(1 if day in held else args.copies):
                jobs.append((kind, int(rng.integers(1 << 60)), a, None if end is None else min(end, len(a))))
    print("real clips:", count, flush=True)
    mel, lab, grp, clip = [], [], [], []
    with mp.Pool(4, initializer=worker_init, initargs=(speech,)) as pool:
        for n, (kind, m, la) in enumerate(pool.imap_unordered(make, jobs, chunksize=8)):
            mel.append(m.astype(np.float16))
            lab.append(la)
            grp.append(np.full(len(m), gen.GROUPS.index(kind), np.int8))
            clip.append(np.full(len(m), n, np.int32))
    mel, lab, grp, clip = (np.concatenate(v) for v in (mel, lab, grp, clip))
    np.savez(args.out, mel=mel, lab=lab, grp=grp, clip=clip)
    for g, name in enumerate(gen.GROUPS):
        k = grp == g
        if k.any():
            print(f"{name:15s} {k.sum() * 0.01 / 3600:6.2f} h  {int((lab[k] == 1).sum()):8d} wake windows")


if __name__ == "__main__":
    main()
