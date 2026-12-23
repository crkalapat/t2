"""T2 benchmarks: how fast it answers and stops, and how fast a coding agent works.

How fast T2 itself is, from Core's log (use it with T2 for a while first):

    .venv/bin/python t2_bench.py --timings /private/tmp/t2-core.log
    ssh franklin 'journalctl --user -u franklin-core --since today' | .venv/bin/python t2_bench.py --timings -

    wake_to_light         T2's detector heard "Franklin" -> lights ("instant" ones don't wait for Core)
    wake_to_ready         Core got the wake -> the voice model is listening
    speech_to_reply       you stopped talking -> Core sends the first sound of the answer
    interrupt_to_silence  you started talking over T2 (or it heard its name) -> it stopped

Hands one small coding task to an agent in Junto, the same way "Franklin, ask fx ..." does, and
times how long the agent takes to ping T2 with notify_t2. Run it from core/ with Core and Junto up:

    .venv/bin/python t2_bench.py                       # fx, the slugify task
    .venv/bin/python t2_bench.py --agent claude --log core.log
    .venv/bin/python t2_bench.py --task "Summarize the T2 README in one or two sentences."

With --log (Core's log file) it waits for the agent's ping and prints the time; without it, it only
posts the task. The default task works in the agent's own folder and touches nothing else.
"""

from __future__ import annotations

import argparse
import asyncio
import re
import statistics
import sys
import time
from pathlib import Path

from franklin.config import load_config
from franklin.junto import JuntoClient

SLUGIFY_TASK = (
    "T2 benchmark: in your current folder, create t2_bench/slug.py with slugify(text): lowercase, "
    "accents removed to plain ASCII, words joined by single hyphens, no leading or trailing "
    "hyphens, punctuation dropped. Add t2_bench/test_slug.py with 5 tests and run them "
    "(python3 -m pytest if it's installed, else plain asserts). Keep it minimal and fast."
)
TIMING = re.compile(r"TIMING (\w+)=(\d+) ms(?: \((\w+), volume (\d+)%\))?")
PING = re.compile(r"Agent notification from (.+?) \((done|failed)\)")


def timings(lines) -> str:
    """A table of every "TIMING" line, split by how it happened and, for interrupting, by volume."""
    found: dict[str, list[int]] = {}
    for line in lines:
        if m := TIMING.search(line):
            what, ms, how, volume = m.groups()
            name = what + (f" ({how})" if how else "")
            if what == "interrupt_to_silence":
                name = f"{what} ({how}, {volume}%)"
            found.setdefault(name, []).append(int(ms))
    if not found:
        return "No TIMING lines yet: talk to T2 for a bit, then run this again."
    rows = [f"{'':44s}{'count':>6s}{'median':>9s}{'slowest 10%':>13s}{'worst':>8s}"]
    for name, ms in sorted(found.items()):
        ms.sort()
        p90 = ms[min(len(ms) - 1, int(len(ms) * 0.9))]
        rows.append(f"{name:44s}{len(ms):6d}{statistics.median(ms):6.0f} ms{p90:10d} ms{ms[-1]:5d} ms")
    return "\n".join(rows)


async def run(agent_handle: str, task: str, log: Path | None, config: str, timeout_s: float) -> int:
    junto = JuntoClient(load_config(config).junto)
    if not junto.enabled:
        print("Junto isn't configured: set [junto] url in config.toml and JUNTO_TOKEN in .env")
        return 2
    async with junto._client() as http:
        r = await http.get("/t2")
        r.raise_for_status()
    agent = next((a for a in r.json()["agents"] if a["handle"] == agent_handle), None)
    if agent is None:
        print(f"No agent @{agent_handle} in Junto")
        return 2

    log_start = log.stat().st_size if log else 0
    t0 = time.monotonic()
    print(await junto.ask_agent_dm(agent, task), flush=True)
    if not log:
        return 0
    print(f"Waiting for {agent['name']} to ping T2...", flush=True)
    while time.monotonic() - t0 < timeout_s:
        with log.open(errors="replace") as f:
            f.seek(log_start)
            m = PING.search(f.read())
        if m:
            print(f"{m.group(1)} pinged T2 ({m.group(2)}) after {time.monotonic() - t0:.1f} s")
            return 0 if m.group(2) == "done" else 1
        await asyncio.sleep(1)
    print(f"No ping within {timeout_s:.0f} s")
    return 1


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--agent", default="fx", help="Junto handle of the agent (default fx)")
    p.add_argument("--task", default=SLUGIFY_TASK, help="Task text (default: the slugify task)")
    p.add_argument("--log", type=Path, help="Core's log file, to time the agent's ping")
    p.add_argument("-c", "--config", default="config.toml", help="Core's config.toml")
    p.add_argument("--timeout", type=float, default=600.0, help="Seconds to wait for the ping")
    p.add_argument("--timings", default="", help="summarize T2's own timings from this Core log (- for stdin)")
    args = p.parse_args()
    if args.timings == "-":
        return print(timings(sys.stdin))
    if args.timings:
        with Path(args.timings).open(errors="replace") as f:
            return print(timings(f))
    raise SystemExit(asyncio.run(run(args.agent, args.task, args.log, args.config, args.timeout)))


if __name__ == "__main__":
    main()
