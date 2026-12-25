"""Which agents are working right now, whoever started them.

Reports come from three places: an agent's own hooks or MCP tool (core/t2-notify-mcp), Junto (for
agents it runs), and T2 itself (a coding agent the user asked for by voice). One agent can have
several tasks open, or the same task reported twice (Junto runs Claude Code, whose hooks report
too), so an agent counts as working until its last task ends. The board outlives any one T2
connection, so a T2 that reconnects gets its working lights back.
"""

from __future__ import annotations

import time
from collections import Counter
from dataclasses import dataclass, field

# How long a task may stay open without an ending, by who reported it
VOICE_MAX_S = 20 * 60.0
MCP_MAX_S = 30 * 60.0
HOOK_MAX_S = 2 * 60 * 60.0
# These reporters can forget to say they finished. They end with the agent's last hook/Junto task.
WEAK_PREFIXES = ("voice", "mcp:")
MAX_AGENTS = 40
MAX_CLOSED = 400
MAX_REPORTS = 30
REPORT_MAX_S = 12 * 60 * 60.0


@dataclass
class Change:
    """Something T2 should show: an agent started, finished (done/failed) or just stopped (idle)."""
    status: str                     # started | done | failed | idle
    key: str                        # the agent, as Junto's handle when it has one
    label: str                      # how to say its name
    message: str = ""
    where: str = ""                 # project folder name, for "Claude Code is done in t2"
    auto: bool = True               # reported automatically, not a message for the user
    elapsed: float | None = None
    still_working: bool = False     # the agent has other tasks open


@dataclass
class Report:
    """What an agent was asked to do and what came of it, for a status report"""
    key: str
    label: str
    status: str                     # started | done | failed
    began: float
    asked: str = ""
    said: str = ""
    where: str = ""
    ended: float = 0.0
    heard: bool = False


@dataclass
class Task:
    started: float
    deadline: float


@dataclass
class HeldUpdates:
    """Finished work the user hasn't heard about, handed from a dropped T2 connection to the next."""
    notes: list[str] = field(default_factory=list)
    auto_notes: dict[str, str] = field(default_factory=dict)
    finished: dict[str, "Finished"] = field(default_factory=dict)
    ring_ready: bool = False


@dataclass
class Finished:
    status: str
    sticky: bool                    # carries a message from the agent: only the user clears it


def _weak(task: str) -> bool:
    return task.startswith(WEAK_PREFIXES)


def _max_age(task: str) -> float:
    if task.startswith("junto:"):
        return float("inf")         # ends with Junto's own status, or when Junto goes away
    if task == "voice":
        return VOICE_MAX_S
    return MCP_MAX_S if _weak(task) else HOOK_MAX_S


class AgentBoard:
    def __init__(self, clock=time.monotonic):
        self._clock = clock
        self._open: dict[str, dict[str, Task]] = {}
        self._labels: dict[str, str] = {}
        self._closed: dict[tuple[str, str], float] = {}     # ended tasks -> sender's time of ending
        self.held: HeldUpdates | None = None
        self._reports: dict[tuple[str, str], Report] = {}

    def note(self, key: str, label: str, task: str, status: str, detail: str = "", where: str = "") -> None:
        """Remember what a task is about. Every task counts here, even one too quick for the lights."""
        now = self._clock()
        report = self._reports.pop((key, task), None)
        if status == "started":
            report = Report(key, label, status, now, asked=detail)
        elif status == "idle" or (report is None and not detail):
            return
        else:
            report = report or Report(key, label, status, now)
            report.status, report.ended, report.heard = status, now, False
            report.said, report.where = detail or report.said, where or report.where
        self._reports[(key, task)] = report
        while len(self._reports) > MAX_REPORTS:
            self._reports.pop(next(iter(self._reports)))

    def reports(self) -> list[Report]:
        """Newest first. An agent that never said it finished doesn't count as working forever."""
        now = self._clock()
        return sorted((r for (key, task), r in self._reports.items()
                       if now - (r.ended or r.began) < REPORT_MAX_S and (r.ended or self.is_open(key, task))),
                      key=lambda r: r.ended or r.began, reverse=True)

    def age(self, at: float) -> float:
        return self._clock() - at

    def is_open(self, key: str, task: str | None = None) -> bool:
        tasks = self._open.get(key, {})
        return bool(tasks) if task is None else task in tasks

    def working(self) -> list[tuple[str, str]]:
        """(key, label) of every agent with an open task."""
        return [(key, self._labels.get(key, key)) for key in self._open]

    def only_voice_task(self) -> str | None:
        """The agent T2 handed work to, when nothing else is running."""
        if len(self._open) == 1:
            key, tasks = next(iter(self._open.items()))
            return key if "voice" in tasks else None
        return None

    def _close(self, key: str, tasks: list[str], at: float) -> float | None:
        """Close tasks and return how long the oldest ran (None if none was open)."""
        open_tasks = self._open.get(key, {})
        ended = [open_tasks.pop(task) for task in tasks if task in open_tasks]
        for task in tasks:
            self._closed.pop((key, task), None)
            self._closed[(key, task)] = at
        while len(self._closed) > MAX_CLOSED:
            self._closed.pop(next(iter(self._closed)))
        if not open_tasks:
            self._open.pop(key, None)
        return self._clock() - min(t.started for t in ended) if ended else None

    def _close_leftovers(self, key: str, at: float) -> None:
        """With no hook or Junto task left, voice and MCP tasks of the agent are over too."""
        rest = list(self._open.get(key, {}))
        if rest and all(_weak(task) for task in rest):
            self._close(key, rest, at)

    def start(self, key: str, label: str, task: str, at: float = 0.0) -> Change | None:
        if at and at < self._closed.get((key, task), 0.0):
            return None                 # its "done" overtook it on the way here
        if key not in self._open and len(self._open) >= MAX_AGENTS:
            return None
        now = self._clock()
        self._closed.pop((key, task), None)
        self._open.setdefault(key, {})[task] = Task(now, now + _max_age(task))
        self._labels[key] = label
        return Change("started", key, label)

    def finish(self, key: str, label: str, task: str, status: str = "done", message: str = "",
               where: str = "", auto: bool = True, at: float = 0.0) -> Change | None:
        """End a task. An automatic report changes nothing while the agent has other tasks open;
        a message for the user (auto=False) always gets through."""
        if auto:
            if not self.is_open(key, task) and (task.startswith("junto:") or (key, task) in self._closed):
                return None             # nothing was running, or notify_t2 already announced it
            asked = self.is_open(key, "voice")
            elapsed = self._close(key, [task], at)
            self._close_leftovers(key, at)
            if self.is_open(key):
                return None
            auto = not asked            # the user gave it this task through T2: tell them properly
        else:
            ending = [t for t in self._open.get(key, {}) if t == task or t == "voice"]
            elapsed = self._close(key, ending, at) if ending else None
            rest = list(self._open.get(key, {}))
            # One task per reporter is one run seen from several sides (Junto runs Claude Code, whose
            # hooks report too), so the message is about it. Two of a kind are separate sessions.
            if rest and max(Counter(t.partition(":")[0] for t in rest).values()) == 1:
                ran = self._close(key, rest, at)
                elapsed = max(elapsed or 0.0, ran or 0.0)
        return Change(status, key, label, message, where, auto, elapsed, self.is_open(key))

    def stop(self, key: str, label: str, task: str, at: float = 0.0) -> Change | None:
        """The task ended without a result (the user interrupted it or closed the app)."""
        if not self.is_open(key, task):
            return None
        self._close(key, [task], at)
        self._close_leftovers(key, at)
        return None if self.is_open(key) else Change("idle", key, label)

    def drop(self, key: str, task: str) -> None:
        """End one task and nothing else: something else will say how it went."""
        self._close(key, [task], 0.0)

    def _stop_where(self, over) -> list[Change]:
        changes = []
        for key, tasks in list(self._open.items()):
            for task in [name for name, t in tasks.items() if over(name, t)]:
                change = self.stop(key, self._labels.get(key, key), task)
                if change is not None:
                    changes.append(change)
        return changes

    def expire(self) -> list[Change]:
        now = self._clock()
        return self._stop_where(lambda _name, task: now >= task.deadline)

    def drop_junto(self) -> list[Change]:
        """Junto is unreachable, so nothing will say when its agents finish."""
        return self._stop_where(lambda name, _task: name.startswith("junto:"))
