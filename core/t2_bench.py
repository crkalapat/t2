"""T2 coding-agent benchmark.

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
PING = re.compile(r"Agent notification from (.+?) \((done|failed)\)")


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
    args = p.parse_args()
    raise SystemExit(asyncio.run(run(args.agent, args.task, args.log, args.config, args.timeout)))


if __name__ == "__main__":
    main()
