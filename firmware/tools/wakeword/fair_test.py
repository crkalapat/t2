"""Measure "Franklin" on recordings that nothing was trained or tuned on.

  core/.venv/bin/python firmware/tools/wakeword/fair_test.py names --where "couch, quiet"
  core/.venv/bin/python firmware/tools/wakeword/fair_test.py talk --minutes 20
  core/.venv/bin/python firmware/tools/wakeword/fair_test.py score --t2-model MODEL.bin

`names`: T2 ticks ten times; say "Franklin" after each tick. `talk`: go about your day near T2 without saying the
name; Ctrl-C ends it early and keeps it. T2 has to be plugged into the Mac that runs Core, and doesn't answer to its
name meanwhile. Everything it hears is saved on this Mac, so tell whoever is in the room.

`score` replays every recording through T2's own detector (firmware/main/t2_neural_wake.c, built for the Mac) and the
Core check with core/config.toml's settings. It leaves out MultiNet, T2's slower second detector, which only runs on
T2 and also asks Core: the real T2 can catch a little more, and wake by mistake a little more.

What makes it fair: all recordings count, none may be dropped after hearing or scoring them, and no setting is picked
with them. scores.jsonl keeps every setup they have judged, and `score` says so once there's more than one: the best
of several looks better than it is, so record new ones for the final number. gen_real.py refuses to train on them.
"""
import argparse
import ast
import hashlib
import json
import math
import os
import random
import struct
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
import wave
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
CORE = ROOT / "core"
API = "http://127.0.0.1:8791/api/wake-test"
RATE, HOP = 16000, 160
PREROLL = RATE * 14 // 10       # what T2 sends Core with a wake
ANSWER_S = 4.0                  # a "Franklin" this long after the tick was the one asked for
SAME_WAKE_S = 5.0               # one mistake starts one conversation, however often it triggers meanwhile
ENOUGH_NAMES, ENOUGH_HOURS = 40, 1.0


def ask(data=None):
    body = None if data is None else json.dumps(data).encode()
    req = urllib.request.Request(API, body, {"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=5) as r:
            return json.load(r)
    except urllib.error.HTTPError as e:
        sys.exit(json.load(e).get("error", str(e)))
    except urllib.error.URLError:
        sys.exit("Franklin Core isn't running on this Mac")


def record(kind, seconds, cues, where):
    ask({"kind": kind, "seconds": seconds, "cues": cues, "where": where})
    begin = time.monotonic()
    while True:
        try:
            time.sleep(0.5)
            now = ask()
            if now["state"] != "recording":
                break
            passed = time.monotonic() - begin
            told = f"  tick {sum(c <= passed for c in cues)} of {len(cues)}" if cues else ""
            print(f"\rRecording {int(passed) // 60}:{int(passed) % 60:02d} of {int(seconds) // 60}:{int(seconds) % 60:02d}{told} ",
                  end="", flush=True)
        except KeyboardInterrupt:
            if cues:                    # half a set of names isn't the test that was planned
                print("\nLetting this set finish: it has to count as it is.")
            else:
                ask({"stop": True})
    print()
    if now["state"] == "failed":
        sys.exit(f"Not saved: {now['error']}")
    print(f"Saved {now['file']}")


def wilson(k, n, z=1.96):
    """95% range for a share."""
    if not n:
        return 0.0, 1.0
    p, d = k / n, 1 + z * z / n
    mid, half = p + z * z / (2 * n), z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return max(0.0, (mid - half) / d), min(1.0, (mid + half) / d)


def poisson(k):
    """95% range for a count (exact)."""
    def at_most(k, m):
        return sum(math.exp(-m) * m ** i / math.factorial(i) for i in range(k + 1))

    def solve(f):
        lo, hi = 0.0, 10.0 * k + 20
        for _ in range(60):
            mid = (lo + hi) / 2
            lo, hi = (mid, hi) if f(mid) else (lo, mid)
        return lo
    return (solve(lambda m: 1 - at_most(k - 1, m) < 0.025) if k else 0.0), solve(lambda m: at_most(k, m) > 0.025)


def judge(about, wakes):
    """(names caught, names asked for) or (mistakes, hours) for one recording, from when Core let a wake through."""
    if about["kind"] == "names":
        return sum(any(c <= w <= c + ANSWER_S for w in wakes) for c in about["cues"]), len(about["cues"])
    mistakes, last = 0, -SAME_WAKE_S
    for w in wakes:
        if w - last >= SAME_WAKE_S:
            mistakes, last = mistakes + 1, w
    return mistakes, about["seconds"] / 3600


def build_harness(folder):
    out = folder / "harness"
    subprocess.run(["cc", "-O2", "-Ihost/stubs", "-I../../main", "-o", str(out), "host/harness.c",
                    "../../main/t2_neural_wake.c", "-lm"], cwd=HERE, check=True)
    return out


def replay(harness, model, confirmer, clock, pcm):
    """When T2 and then Core would have woken, in seconds from the start."""
    run = subprocess.run([str(harness)], input=pcm, env={**os.environ, "T2_MODEL": str(model)}, capture_output=True)
    if run.returncode:
        sys.exit(run.stderr.decode().strip())
    hits = [int(frame) + 1 for frame, _, hit in (row.split() for row in run.stdout.decode().splitlines()) if int(hit)]
    wakes = []
    for hit in hits:
        end = hit * HOP * 2
        clock.now = hit * HOP / RATE + clock.start
        if confirmer.verify(pcm[max(0, end - PREROLL * 2):end]).accepted:
            wakes.append(hit * HOP / RATE)
    return len(hits), wakes


class Clock:
    """Audio time for wake_confirm.py, which is stricter for some seconds after it heard people talking."""

    def __init__(self):
        self.now = self.start = 0.0

    def monotonic(self):
        return self.now

    def __getattr__(self, name):
        return getattr(time, name)


def fingerprint(model, cfg, wake_confirm):
    """Changes with anything that can change a score, but not with comments."""
    h = hashlib.sha256(Path(model).read_bytes())
    models = Path(cfg.models_dir)
    for p in [models / cfg.oww_model, models / "silero_vad.onnx", *(models / n for n in wake_confirm.NOISY_NETS)]:
        h.update(p.read_bytes() if p.is_file() else b"none")
    for name in ("wake_confirm.py", "wake_net.py"):
        h.update(ast.dump(ast.parse((CORE / "franklin" / name).read_text())).encode())
    h.update((ROOT / "firmware/main/t2_neural_wake.c").read_bytes())
    h.update(repr(sorted((k, v) for k, v in vars(cfg).items() if not k.endswith("_dir"))).encode())
    return h.hexdigest()[:12]


def score(folder, model):
    parts = sorted(folder.glob("*.json"))
    if not parts:
        sys.exit("Nothing recorded yet: start with `names` and `talk`")
    os.chdir(CORE)
    sys.path.insert(0, str(CORE))
    from franklin import wake_confirm
    from franklin.config import load_config
    cfg = load_config("config.toml").wake
    cfg.save_clips_dir = ""                 # these must not end up among the training clips
    confirmer = wake_confirm.WakeConfirmer(cfg)
    if not confirmer.ready or len(confirmer._noisy) != len(wake_confirm.NOISY_NETS):
        sys.exit("Core's wake models are missing or damaged")
    clock = wake_confirm.time = Clock()
    names, talk, heard = {}, [0, 0.0], hashlib.sha256()
    with tempfile.TemporaryDirectory() as tmp:
        harness = build_harness(Path(tmp))
        for part in parts:
            about = json.loads(part.read_text())
            with wave.open(str(part.with_suffix(".wav"))) as w:
                pcm = w.readframes(w.getnframes())
            heard.update(pcm)
            clock.start = clock.now + 3600        # another recording, long after
            asked, wakes = replay(harness, model, confirmer, clock, pcm)
            got, of = judge(about, wakes)
            total = names.setdefault(about["where"] or "somewhere", [0, 0]) if about["kind"] == "names" else talk
            total[0], total[1] = total[0] + got, total[1] + of
            if about["kind"] == "talk":
                print(f"{part.stem}: T2 asked Core {asked} times; woke by mistake at "
                      + (", ".join(f"{int(t) // 60}:{int(t) % 60:02d}" for t in wakes) or "no point"))
    print()
    for where, (k, n) in names.items():
        print(f"{where:30s} caught {k} of {n}")
    k, n = (sum(v[i] for v in names.values()) for i in (0, 1))
    lo, hi = wilson(k, n)
    if n:
        print(f"{'All':30s} caught {k} of {n}: {k / n:.0%}, really between {lo:.0%} and {hi:.0%}")
    m, hours = talk
    if hours:
        lo, hi = (v / hours for v in poisson(m))
        print(f"{'Talking, without the name':30s} {m} mistakes in {hours:.1f} h: {m / hours:.1f} an hour, "
              f"really between {lo:.1f} and {hi:.1f}")
    if n < ENOUGH_NAMES or hours < ENOUGH_HOURS:
        print(f"\nToo little to go by yet: aim for {ENOUGH_NAMES} names and {ENOUGH_HOURS:.0f} hour of talking.")
    log, setup = folder / "scores.jsonl", fingerprint(model, cfg, wake_confirm)
    before = [json.loads(line) for line in log.read_text().splitlines()] if log.exists() else []
    with log.open("a") as f:
        f.write(json.dumps({"at": time.strftime("%Y-%m-%d %H:%M"), "setup": setup, "t2_model": Path(model).name,
                            "recordings": heard.hexdigest()[:12], "parts": len(parts), "names": [k, n],
                            "mistakes": m, "hours": round(hours, 2)}) + "\n")
    others = len({b["setup"] for b in before} - {setup})
    if others:
        print(f"\nThese recordings have already judged {others} other setup{'s' * (others > 1)} (scores.jsonl). If you're choosing "
              "between them,\nthe winner's numbers here are too good: record new ones to know how good it is.")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--folder", type=Path, default=Path("~/t2-wakeword-data/user/raw/fair-test").expanduser(),
                    help="fair-test in [wake] recordings_dir")
    sub = ap.add_subparsers(dest="do", required=True)
    p = sub.add_parser("names", help='say "Franklin" after each tick')
    p.add_argument("--where", required=True, help='where you are and what else is on, like "across the room, TV on"')
    p.add_argument("--count", type=int, default=10)
    p = sub.add_parser("talk", help="talk near T2 without saying its name")
    p.add_argument("--where", default="")
    p.add_argument("--minutes", type=float, default=20)
    p = sub.add_parser("score", help="how T2 and Core do on every recording")
    p.add_argument("--t2-model", required=True, type=Path, help="the franklin_mww.bin that is on T2")
    args = ap.parse_args()
    if args.do == "score":
        return score(args.folder.expanduser().resolve(), args.t2_model.expanduser().resolve())
    if args.do == "talk":
        return record("talk", args.minutes * 60, [], args.where)
    cues, at = [], 4.0
    for _ in range(args.count):             # uneven, so you can't get ahead of them
        cues.append(round(at, 2))
        at += random.uniform(6, 9)
    record("names", at, cues, args.where)


if __name__ == "__main__":
    main()
