"""Train T2's on-device "Franklin" detector on gen.py's data and export it for t2_neural_wake.c.

  python train.py DATA.npz OUT.bin [--hidden 32] [--rounds 6] [--steps 3000]

The network is the one t2_neural_wake.c runs: a pointwise conv from 40 mel bands to C channels, four
depthwise-separable blocks (5-frame depthwise, then pointwise, ReLU6 after each) with the frames averaged
in pairs between them (64 -> 8), and one linear unit over what's left. Weights are exported as int8 with
a float scale per output channel; the input normalization goes in the file as floats.

Like Tesseract's train.py, it is trained for a detector that is asked 50 times a second and should say
no all but a handful of times a day: negatives outweigh positives, and every round the negatives that
still score above 0.15 get twice the weight. Then it measures, on held-out sets and exactly as T2 runs
(int8 weights, every 2nd frame, N steps in a row over the threshold, 1 s refractory), how many
"Franklin"s it catches, how soon after the word, and how many false wakes an hour it makes.
"""

import argparse
import struct
import time

import numpy as np
import torch
import torch.nn as nn

from features import EVAL_STRIDE, N_FRAMES, N_MELS

from gen import GROUPS  # noqa: E402
TRAIN = ["pos_train", "neg_tts", "neg_noise", "neg_esc", "neg_speech", "pos_mac", "neg_mac", "pos_real", "neg_real"]
STREAMS = ["neg_noise_eval", "neg_esc_eval", "neg_speech_eval"]       # false wakes an hour
POS_EVAL = ["pos_eval", "pos_mac_eval", "pos_real_eval"]             # unheard Piper speakers, Mac voices, days
NEG_CLIPS = ["neg_mac_eval", "neg_real_eval"]                       # sound-alikes and rejected recordings
MAYBE_HOLD = 3           # as in t2_neural_wake.c
MAYBE_WAIT = 8           # 160 ms for a sure wake to take priority
MAYBE_PER_HOUR = 120     # "maybe"s an hour of nonstop talking that Core may be asked to check (0.2 s each)
REFRACTORY = 50          # network runs (1 s) after a wake before it can wake again, as on T2
DW_K = 5
N_BLOCKS = 4
T_OUT = N_FRAMES >> (N_BLOCKS - 1)


class Net(nn.Module):
    """What t2_neural_wake.c runs: [64 frames x 40] -> stem -> 4 blocks with /2 pooling between -> [8 x C]
    -> linear."""

    def __init__(self, ch, mu, sd):
        super().__init__()
        self.register_buffer("mu", torch.tensor(mu))
        self.register_buffer("sd", torch.tensor(sd))
        self.stem = nn.Conv1d(N_MELS, ch, 1)
        self.dw = nn.ModuleList([nn.Conv1d(ch, ch, DW_K, padding=DW_K // 2, groups=ch) for _ in range(N_BLOCKS)])
        self.pw = nn.ModuleList([nn.Conv1d(ch, ch, 1) for _ in range(N_BLOCKS)])
        self.head = nn.Linear(T_OUT * ch, 1)
        self.act = nn.ReLU6()

    qat = False                                 # train through int8 rounding (the last rounds)

    def _conv(self, conv, x):
        w = conv.weight
        if self.qat:                            # per-output-channel int8, straight-through gradient
            flat = w.reshape(w.shape[0], -1)
            scale = flat.abs().amax(1).clamp_min(1e-8) / 127.0
            wq = (torch.round(flat / scale[:, None]).clamp(-127, 127) * scale[:, None]).reshape(w.shape)
            w = w + (wq - w).detach()
        return nn.functional.conv1d(x, w, conv.bias, padding=conv.padding, groups=conv.groups)

    def forward(self, x):                       # [B, 64, 40] raw log-mel
        x = ((x - self.mu) / self.sd).transpose(1, 2)
        x = self.act(self._conv(self.stem, x))
        for b in range(N_BLOCKS):
            x = self.act(self._conv(self.pw[b], self.act(self._conv(self.dw[b], x))))
            if b < N_BLOCKS - 1:
                x = nn.functional.avg_pool1d(x, 2)
        return self.head(x.transpose(1, 2).reshape(len(x), -1)).squeeze(-1)


def spec_augment(x, mu, rng_t):
    """Blank a few frames and a few mel bands of each window (to the mean), so no one part decides."""
    B, T, F = x.shape
    keep = torch.ones_like(x, dtype=torch.bool)
    t0 = torch.randint(0, T, (B, 1), generator=rng_t)
    tw = torch.randint(0, 9, (B, 1), generator=rng_t)
    ti = torch.arange(T)[None, :]
    keep &= ~((ti >= t0) & (ti < t0 + tw))[:, :, None]
    for _ in range(2):
        f0 = torch.randint(0, F, (B, 1), generator=rng_t)
        fw = torch.randint(0, 6, (B, 1), generator=rng_t)
        fi = torch.arange(F)[None, :]
        keep &= ~((fi >= f0) & (fi < f0 + fw))[:, None, :]
    apply = torch.rand(B, 1, 1, generator=rng_t) < 0.8
    return torch.where(keep | ~apply, x, mu.expand_as(x))


def quantize(w):
    flat = w.reshape(w.shape[0], -1)
    scale = np.maximum(np.abs(flat).max(1), 1e-8) / 127.0
    q = np.clip(np.round(flat / scale[:, None]), -127, 127).astype(np.int8)
    return q.reshape(w.shape), scale.astype(np.float32)


def quantized_layers(net):
    """The layers as T2 holds them: int8 weights with a float scale per output channel."""
    g = lambda t: t.detach().cpu().numpy().astype(np.float32)
    out = {"mu": g(net.mu), "inv_sd": (1.0 / g(net.sd)).astype(np.float32)}

    def q(conv, name):
        w = g(conv.weight)
        w = w[:, :, 0] if conv.groups == 1 else w[:, 0, :]
        qw, s = quantize(w)
        out[name] = (qw, s, g(conv.bias))

    q(net.stem, "stem")
    for b in range(N_BLOCKS):
        q(net.dw[b], f"dw{b}")
        q(net.pw[b], f"pw{b}")
    out["head"] = (g(net.head.weight).reshape(-1), np.float32(g(net.head.bias)[0]))
    return out


def q_scores(ql, win):
    """What infer_window() in t2_neural_wake.c returns, for a batch of windows [B, 64, 40] (float32)."""
    r6 = lambda v: np.clip(v, 0, 6)

    def pw(x, k):
        q, s, b = ql[k]
        return r6((x @ q.astype(np.float32).T) * s + b)

    def dw(x, k):
        q, s, b = ql[k]
        xp = np.pad(x, ((0, 0), (DW_K // 2, DW_K // 2), (0, 0)))
        acc = sum(xp[:, j:j + x.shape[1], :] * q[:, j].astype(np.float32) for j in range(DW_K))
        return r6(acc * s + b)

    x = pw((win.astype(np.float32) - ql["mu"]) * ql["inv_sd"], "stem")
    for b in range(N_BLOCKS):
        x = pw(dw(x, f"dw{b}"), f"pw{b}")
        if b < N_BLOCKS - 1:
            x = 0.5 * (x[:, 0::2, :] + x[:, 1::2, :])
    hw, hb = ql["head"]
    return 1 / (1 + np.exp(-(x.reshape(len(x), -1) @ hw + hb)))


def export_t2mw(ql, path, ch, threshold, hold, quiet=0.0):
    """quiet: a lower score that only asks Core to check, with no lights until it agrees (0 = never)."""
    if not 8 <= ch <= 128:
        raise ValueError("T2 accepts between 8 and 128 hidden channels")
    with open(path, "wb") as f:
        f.write(struct.pack("<4sIIIIfII", b"T2MW", 2, N_MELS, N_FRAMES, ch, threshold, hold, round(quiet * 10000)))
        f.write(ql["mu"].astype("<f4").tobytes())
        f.write(ql["inv_sd"].astype("<f4").tobytes())
        for k in ["stem"] + [f"{t}{b}" for b in range(N_BLOCKS) for t in ("dw", "pw")]:
            q, s, b = ql[k]
            f.write(q.tobytes())
            f.write(s.astype("<f4").tobytes())
            f.write(b.astype("<f4").tobytes())
        f.write(ql["head"][0].astype("<f4").tobytes())
        f.write(np.float32(ql["head"][1]).astype("<f4").tobytes())


def windows(mel, idx):
    return mel[idx[:, None] - (N_FRAMES - 1) + np.arange(N_FRAMES)[None, :]].astype(np.float32)


def run_points(clip, grp_mask):
    """Frame indices where T2 runs the network, for the clips in grp_mask: from the 64th frame of each
    clip, every 2nd frame."""
    frames = np.flatnonzero(grp_mask)
    if len(frames) == 0:
        return frames
    starts = np.r_[0, np.flatnonzero(np.diff(clip[frames]) != 0) + 1]
    first = np.full(len(frames), 0)
    first[starts] = frames[starts]
    first = np.maximum.accumulate(first)
    rel = frames - first
    keep = (rel >= N_FRAMES - 1) & ((rel - (N_FRAMES - 1)) % EVAL_STRIDE == 0)
    return frames[keep]


def trigger_events(scores, pts, clip, thr, hold, maybe=0.0):
    """Yield (frame, firmware hit code) for the normal, non-eager detector."""
    run = cool = soft = wait = 0
    last_clip = -1
    above = scores >= thr
    lower = scores >= maybe if maybe else None
    c_of = clip[pts]
    for i in range(len(pts)):
        if c_of[i] != last_clip:
            last_clip = c_of[i]
            run = cool = soft = wait = 0
        if cool:
            cool -= 1
            if cool:
                continue
            # Firmware starts counting soft hits on the last cooldown step.
        else:
            run = run + 1 if above[i] else 0
            if run >= hold:
                yield pts[i], 1
                run = soft = wait = 0
                cool = REFRACTORY
                continue
        if lower is not None:
            soft = soft + 1 if lower[i] else 0
            if wait:
                wait -= 1
                if not wait:
                    yield pts[i], 2
                    run = soft = 0
                    cool = REFRACTORY
            elif soft >= MAYBE_HOLD:
                wait = MAYBE_WAIT


def triggers(scores, pts, clip, thr, hold):
    """Sweep a single threshold before selecting the lower one."""
    return np.fromiter((f for f, _ in trigger_events(scores, pts, clip, thr, hold)), np.int64)


def load(paths):
    """One or more gen.py files, back to back (clip numbers kept apart). Frames stay float16: 16 GB Macs."""
    mel, lab, grp, clip = [], [], [], []
    off = 0
    for p in paths:
        d = np.load(p)
        mel.append(d["mel"])
        lab.append(d["lab"])
        grp.append(d["grp"])
        clip.append(d["clip"] + off)
        off = int(clip[-1].max()) + 1
    return (np.concatenate(v) for v in (mel, lab, grp, clip))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("data", help="gen.py output; several, comma-separated")
    ap.add_argument("out")
    ap.add_argument("--hidden", type=int, default=32)
    ap.add_argument("--rounds", type=int, default=8)
    ap.add_argument("--steps", type=int, default=4000)
    ap.add_argument("--batch", type=int, default=512)
    ap.add_argument("--init", default="", help="keep training this OUT.bin.pt instead of starting over")
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--real-share", type=float, default=0.35, help="part of each batch's wakes from gen_real.py")
    ap.add_argument("--eval-only", action="store_true", help="only measure --init, and export it again unless OUT is -")
    ap.add_argument("--qat-rounds", type=int, default=2, help="last rounds trained through int8 rounding")
    args = ap.parse_args()
    if args.eval_only and not args.init:
        ap.error("--eval-only requires a trained checkpoint via --init")
    if not 8 <= args.hidden <= 128:
        ap.error("T2 accepts between 8 and 128 hidden channels")
    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    rng_t = torch.Generator().manual_seed(0)

    mel, lab, grp, clip = load(args.data.split(","))
    gid = {g: i for i, g in enumerate(GROUPS)}
    in_train = np.isin(grp, [gid[g] for g in TRAIN])
    pos_idx = np.flatnonzero(in_train & (lab == 1))
    neg_idx = np.flatnonzero(in_train & (lab == 0))
    print(f"{len(mel) / 360000:.1f} h of frames; train windows: {len(pos_idx)} wake, {len(neg_idx)} other", flush=True)

    if args.init:
        # Normalization comes from the checkpoint. Evaluation may have no training rows.
        net = Net(args.hidden, np.zeros(N_MELS, np.float32), np.ones(N_MELS, np.float32))
        net.load_state_dict(torch.load(args.init, map_location="cpu", weights_only=True))
    else:
        samp = mel[rng.choice(np.flatnonzero(in_train), 200000)].astype(np.float32)
        net = Net(args.hidden, samp.mean(0).astype(np.float32), (samp.std(0) + 1e-3).astype(np.float32))
    if args.eval_only:
        net.eval()
        return evaluate(quantized_layers(net), mel, lab, grp, clip, "" if args.out == "-" else args.out, args.hidden)
    dev = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    net.to(dev)
    mu_cpu = net.mu.detach().cpu()
    opt = torch.optim.AdamW(net.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=args.rounds * args.steps)
    neg_w = np.ones(len(neg_idx))
    n_pos = args.batch // 4
    real = grp[pos_idx] == gid["pos_real"]
    n_real = round(n_pos * args.real_share) if real.any() else 0
    pos_real, pos_made = pos_idx[real], pos_idx[~real]
    neg_w[grp[neg_idx] == gid["neg_real"]] = 4.0        # few, and exactly what woke T2 by mistake
    y = torch.from_numpy(np.r_[np.ones(n_pos), np.zeros(args.batch - n_pos)].astype(np.float32)).to(dev)
    # all the wake windows together weigh a quarter of the rest
    w = torch.from_numpy(np.r_[np.full(n_pos, 0.25 * (args.batch - n_pos) / n_pos),
                               np.ones(args.batch - n_pos)].astype(np.float32)).to(dev)

    def mine():
        """Every 4th training negative: double the weight of the ones it still likes."""
        net.eval()
        sub = neg_idx[::4]
        with torch.no_grad():
            sc = np.concatenate([torch.sigmoid(net(torch.from_numpy(windows(mel, sub[i:i + 8192])).to(dev)))
                                 .cpu().numpy() for i in range(0, len(sub), 8192)])
        hard = sc > 0.15
        neg_w[::4][hard] *= 2.0
        return hard.mean() * 100

    if args.init:
        print(f"before training: {mine():.3f}% of negatives over 0.15", flush=True)
    for rnd in range(args.rounds):
        net.qat = rnd >= args.rounds - args.qat_rounds
        p = neg_w / neg_w.sum()
        t0, tot = time.time(), 0.0
        net.train()
        for _ in range(args.steps):
            bi = np.concatenate((rng.choice(pos_made, n_pos - n_real), rng.choice(pos_real, n_real) if n_real else
                                 pos_idx[:0], rng.choice(neg_idx, args.batch - n_pos, p=p)))
            x = spec_augment(torch.from_numpy(windows(mel, bi)), mu_cpu, rng_t).to(dev)
            loss = (nn.functional.binary_cross_entropy_with_logits(net(x), y, reduction="none") * w).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            tot += loss.item()
        still = mine()
        print(f"round {rnd + 1}/{args.rounds}{' (int8)' if net.qat else ''}: loss {tot / args.steps:.4f}, "
              f"{still:.3f}% of negatives over 0.15 ({time.time() - t0:.0f} s)", flush=True)

    net.cpu().eval()
    net.qat = False
    ql = quantized_layers(net)
    with torch.no_grad():
        chk = rng.choice(pos_idx, 2000)
        f32 = torch.sigmoid(net(torch.from_numpy(windows(mel, chk)))).numpy()
    q8 = q_scores(ql, windows(mel, chk))
    print(f"int8 vs float on 2000 wake windows: max |diff| {np.abs(q8 - f32).max():.4f}", flush=True)
    torch.save(net.state_dict(), args.out + ".pt")
    evaluate(ql, mel, lab, grp, clip, args.out, args.hidden)


def evaluate(ql, mel, lab, grp, clip, out, hidden):
    """Held-out sets, scored as T2 runs: caught 'Franklin's (and how soon), false wakes an hour on
    sound, and sound-alike clips (Mac voices) that wake it."""
    gid = {g: i for i, g in enumerate(GROUPS)}
    res, hours = {}, {}
    for g in POS_EVAL + STREAMS + NEG_CLIPS:
        pts = run_points(clip, grp == gid[g])
        if len(pts) == 0:
            continue
        sc = np.concatenate([q_scores(ql, windows(mel, pts[i:i + 8192])) for i in range(0, len(pts), 8192)])
        if not np.isfinite(sc).all():
            raise ValueError(f"Non-finite scores on {g}, cannot evaluate this model")
        res[g] = (pts, sc)
        hours[g] = (grp == gid[g]).sum() / 360000
    first_pos = {}
    for g in POS_EVAL:
        for f in np.flatnonzero((grp == gid[g]) & (lab == 1)):
            first_pos.setdefault(clip[f], f)
    if not any(g in res and any(c in first_pos for c in np.unique(clip[res[g][0]])) for g in POS_EVAL):
        raise ValueError("Model export requires labeled held-out wake clips")
    if not any(g in res for g in STREAMS):
        raise ValueError("Model export requires a held-out negative audio stream")

    def caught(g, thr, hold):
        if g not in res:
            return float("nan"), []
        pts, sc = res[g]
        n_clips = len(np.unique(clip[pts]))
        got, lat = set(), []
        for f in triggers(sc, pts, clip, thr, hold):
            c = clip[f]
            if c in first_pos and first_pos[c] - 10 <= f <= first_pos[c] + 70 and c not in got:
                got.add(c)
                lat.append((f - first_pos[c]) * 10 - 40)
        return len(got) / n_clips * 100, lat

    print("\nheld out: " + ", ".join(f"{g} {h:.1f} h" for g, h in hours.items()))
    print("thr  hold | caught: Piper  Mac  real | median after word end | false wakes/h: noise  ESC  speech | "
          "negative clips triggered: Mac  real")
    best, maybe = None, 0.0
    for hold in (2, 3, 4):
        for thr in (0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9):
            cp, lat_p = caught("pos_eval", thr, hold)
            cm, lat_m = caught("pos_mac_eval", thr, hold)
            cr, lat_r = caught("pos_real_eval", thr, hold)
            fw = {g: (len(triggers(res[g][1], res[g][0], clip, thr, hold)) / hours[g] if g in res else float("nan")) for g in STREAMS}
            counts = []
            for g in NEG_CLIPS:
                if g not in res:
                    counts.append("-")
                    continue
                pts, sc = res[g]
                woke = len(np.unique(clip[triggers(sc, pts, clip, thr, hold)]))
                counts.append(f"{woke}/{len(np.unique(clip[pts]))}")
            lat = lat_p + lat_m + lat_r
            print(f"{thr:.2f}  {hold}    |        {cp:5.1f}%  {cm:5.1f}% {cr:5.1f}% | {np.median(lat) if lat else float('nan'):5.0f} ms"
                  f"              | {fw['neg_noise_eval']:6.1f} {fw['neg_esc_eval']:5.1f} {fw['neg_speech_eval']:6.1f}  | {'  '.join(counts)}",
                  flush=True)
            if hold == MAYBE_HOLD and not maybe and max(fw[g] for g in STREAMS if g in res) <= MAYBE_PER_HOUR:
                maybe = thr                                      # the lowest one that's quiet enough
            score = np.nansum([cp, cm, cr])
            if sum(fw[g] for g in STREAMS if g in res) <= 3.0 and (best is None or score > best[0]):
                best = (score, thr, hold)
    if not out:
        return
    if best is None:
        best = (0, 0.9, 4)
        print("nothing stays under 3 false wakes/h; exporting the strictest setting")
    _, thr, hold = best
    maybe = maybe if maybe < thr else 0.0
    export_t2mw(ql, out, hidden, thr, hold, maybe)
    print(f"\nexported {out}: threshold {thr}, {hold} in a row; maybe from {maybe}")


if __name__ == "__main__":
    main()
