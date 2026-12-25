"""Timers, alarms and reminders, which T2 keeps itself (firmware/main/t2_timers.c) so they outlast a power
cut, a Core restart and a switch between Cores. Core works out what the user meant, sends it to T2, and
keeps T2's latest list for "what alarms do I have?".
"""

from __future__ import annotations

import datetime as dt
import re
import time
from dataclasses import dataclass

from .clock import local_now
from .skills import SkillResult, spoken_duration

MAX_ITEMS = 16              # T2_TIMERS_MAX
MAX_LABEL = 79              # LABEL_MAX there, in bytes, less its ending zero
KINDS = ("timer", "alarm", "reminder")
DAYS = ("sunday", "monday", "tuesday", "wednesday", "thursday", "friday", "saturday")
EVERY_DAY, WEEKDAYS, WEEKENDS = 0b1111111, 0b0111110, 0b1000001


@dataclass
class Item:
    id: int
    kind: str
    label: str
    at: float
    days: int = 0
    ringing: bool = False


def day_mask(days) -> int:
    """["monday", "wed"], "weekdays" or "daily" as T2's bits (bit 0 = Sunday)"""
    if isinstance(days, str):
        days = re.split(r"[,\s]+", days)
    mask = 0
    for word in days or []:
        word = str(word).strip().lower()
        if word in ("daily", "everyday", "every", "day", "days"):
            mask |= EVERY_DAY
        elif word.startswith("weekday"):
            mask |= WEEKDAYS
        elif word.startswith("weekend"):
            mask |= WEEKENDS
        elif len(word) >= 3:
            for bit, name in enumerate(DAYS):
                if name.startswith(word[:3]):
                    mask |= 1 << bit
    return mask


def _spoken_days(mask: int) -> str:
    if mask == EVERY_DAY:
        return "every day"
    if mask == WEEKDAYS:
        return "every weekday"
    if mask == WEEKENDS:
        return "every weekend"
    names = [name.capitalize() for bit, name in enumerate(DAYS) if mask & (1 << bit)]
    return "every " + _join(names) if names else ""


def fits_on_t2(label: str) -> str:
    """T2 cuts a longer label off by itself, and through the middle of a letter like ’ if that's where the room ends.
    It then sends text that isn't text, and the connection drops, every time it reconnects."""
    label = " ".join(label.split())
    if len(label.encode()) <= MAX_LABEL:
        return label
    return label.encode()[: MAX_LABEL - 3].decode(errors="ignore").rsplit(" ", 1)[0].rstrip(" ,.;:") + "..."


def _join(parts: list[str]) -> str:
    return parts[0] if len(parts) == 1 else ", ".join(parts[:-1]) + " and " + parts[-1] if parts else ""


def _spoken_time(when: dt.datetime) -> str:
    return when.strftime("%-I:%M %p") if when.minute else when.strftime("%-I %p")


def spoken_when(at: float, days: int = 0) -> str:
    now = local_now()
    when = dt.datetime.fromtimestamp(at, now.tzinfo)
    if days:
        return f"{_spoken_days(days)} at {_spoken_time(when)}"
    ahead = (when.date() - now.date()).days
    day = ("today" if ahead == 0 else "tomorrow" if ahead == 1 else "yesterday" if ahead == -1
           else f"on {when.strftime('%A')}" if 0 < ahead < 7 else f"on {when.strftime('%A, %B %-d')}")
    return f"{day} at {_spoken_time(when)}"


def next_time(clock: str, date: str = "", days: int = 0) -> float | None:
    """The next "07:30" (24-hour), on `date` (YYYY-MM-DD) or the first of `days`, in the user's time zone"""
    m = re.fullmatch(r"\s*(\d{1,2}):(\d{2})(?::\d{2})?\s*", clock or "")
    if not m or int(m[1]) > 23 or int(m[2]) > 59:
        return None
    now = local_now()
    at = now.replace(hour=int(m[1]), minute=int(m[2]), second=0, microsecond=0, fold=0)
    if date:
        try:
            day = dt.date.fromisoformat(date.strip())
        except ValueError:
            return None
        at = at.replace(year=day.year, month=day.month, day=day.day)
        return at.timestamp() if at.timestamp() > now.timestamp() else None
    for _ in range(8):
        if at.timestamp() > now.timestamp() and (not days or days & (1 << (at.isoweekday() % 7))):
            return at.timestamp()
        at += dt.timedelta(days=1)      # the same clock time tomorrow, daylight saving or not
    return None


class Schedule:
    """One T2's timers, alarms and reminders"""

    def __init__(self) -> None:
        self.items: list[Item] = []

    def update(self, items: list) -> None:
        """T2 sent its list"""
        found = []
        for item in items if isinstance(items, list) else []:
            try:
                kind = str(item["kind"])
                if kind in KINDS:
                    found.append(Item(int(item["id"]), kind, str(item.get("label", "")), float(item["at"]),
                                      int(item.get("days", 0)), bool(item.get("ringing"))))
            except (KeyError, TypeError, ValueError):
                continue
        self.items = sorted(found, key=lambda i: i.at)

    def add(self, kind: str, label: str = "", *, seconds: float = 0, clock: str = "", date: str = "",
            days=None) -> SkillResult:
        label = fits_on_t2(label)
        if kind == "reminder" and not label:
            return SkillResult(True, "What should I remind you about?")
        mask = day_mask(days) if kind != "timer" else 0
        if clock:
            at = next_time(clock, date, mask)
            if at is None:
                return SkillResult(True, "NOT SET: that time doesn't exist or has already passed. Ask the user when they want it.")
        elif seconds >= 1:
            at = time.time() + seconds
        else:
            return SkillResult(True, {"timer": "How long should I set the timer for?",
                                      "alarm": "When should I set the alarm for?"}.get(kind, "When should I remind you?"))
        if len(self.items) >= MAX_ITEMS:
            return SkillResult(True, f"NOT SET: T2 can keep {MAX_ITEMS} timers, alarms and reminders, and it's full.")
        cmd = {"type": "timer_add", "kind": kind, "label": label or kind.capitalize(), "is_alarm": kind == "alarm",
               "seconds": max(1, round(at - time.time()))}
        if kind != "timer":
            cmd["at"] = int(at)
        if mask:
            cmd["days"] = mask
        if kind == "timer":
            named = f"{label} timer" if label and label.lower() != "timer" else "Timer"
            return SkillResult(True, f"{named} set for {spoken_duration(round(seconds))}.", device_cmds=[cmd])
        if kind == "alarm":
            named = f"{label} alarm" if label and label.lower() != "alarm" else "Alarm"
            return SkillResult(True, f"{named} set for {spoken_when(at, mask)}.", device_cmds=[cmd])
        when = f"in {spoken_duration(round(seconds))}" if not clock else spoken_when(at, mask)
        return SkillResult(True, f"Got it. I'll remind you to {label} {when}.", device_cmds=[cmd])

    def _matching(self, kind: str, label: str) -> list[Item]:
        items = [i for i in self.items if kind not in KINDS or i.kind == kind]
        label = label.strip().lower()
        if not label or label in KINDS:
            return items
        exact = [i for i in items if i.label.lower() == label]
        return exact or [i for i in items if label in i.label.lower() or label in spoken_when(i.at, i.days).lower()]

    def cancel(self, kind: str = "", label: str = "") -> SkillResult:
        found = self._matching(kind, label)
        what = kind if kind in KINDS else "timer, alarm or reminder"
        if not found:
            return SkillResult(True, f"There's no {what}{f' called {label}' if label else ''} to cancel.")
        return SkillResult(True, f"Cancelled {_join([self._spoken(i) for i in found])}.",
                           device_cmds=[{"type": "timer_cancel", "id": i.id} for i in found])

    def _spoken(self, item: Item) -> str:
        named = item.label.lower() != item.kind
        if item.kind == "timer":
            left = item.at - time.time()
            return (f"the {item.label + ' ' if named else ''}timer"
                    + (f" with {spoken_duration(left)} left" if left >= 1 else " that's going off"))
        if item.kind == "alarm":
            return f"the {item.label + ' ' if named else ''}alarm {spoken_when(item.at, item.days)}"
        return f"the reminder to {item.label} {spoken_when(item.at, item.days)}"

    def describe(self, kind: str = "") -> str:
        items = self._matching(kind, "")
        if not items:
            return f"There are no {kind + 's' if kind in KINDS else 'timers, alarms or reminders'} set."
        return f"There {'is' if len(items) == 1 else 'are'} {_join([self._spoken(i) for i in items])}."


def say_due(kind: str, label: str, late_s: float) -> str:
    """What to say for a reminder that's due, or for something T2 was off for"""
    was = spoken_when(time.time() - late_s)
    if kind == "reminder":
        return (f"Reminder: {label}." if late_s < 120
                else f"I was off or offline for this one. Your reminder for {was}: {label}.")
    named = f"{label} " if label.lower() != kind else ""
    return f"You missed your {named}{kind} for {was}. I was off at the time."
