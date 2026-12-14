"""Fast, known local skills handled immediately without routing to the full agent:
  - Weather (Open-Meteo, zero API key)
  - Timers (synced down to T2's on-device timer engine)
  - Alarms (synced to T2)
  - Reminders (scheduled in Core, announced out loud on T2 when due)
  - Time / Date
  - Device controls (volume, quiet mode, night mode)

Everything else routes straight to the configured agent (no "switch to Hermes" mode).
"""

from __future__ import annotations

import asyncio
import datetime as dt
import logging
import re
import time
from dataclasses import dataclass, field
from typing import Awaitable, Callable

import httpx

log = logging.getLogger("franklin.skills")

WMO_CODES = {
    0: "clear", 1: "mostly clear", 2: "partly cloudy", 3: "overcast",
    45: "foggy", 48: "icy fog", 51: "light drizzle", 53: "drizzle", 55: "heavy drizzle",
    61: "light rain", 63: "rain", 65: "heavy rain", 71: "light snow", 73: "snow",
    75: "heavy snow", 80: "rain showers", 81: "moderate rain showers", 82: "heavy showers",
    95: "thunderstorms", 96: "thunderstorms with hail", 99: "severe thunderstorms",
}

NUM_WORDS = {
    "a": 1, "an": 1, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6,
    "seven": 7, "eight": 8, "nine": 9, "ten": 10, "eleven": 11, "twelve": 12,
    "fifteen": 15, "twenty": 20, "thirty": 30, "forty": 40, "forty five": 45, "sixty": 60,
}


def spoken_duration(seconds: int) -> str:
    seconds = max(1, int(round(seconds)))
    h, rem = divmod(seconds, 3600)
    m, s = divmod(rem, 60)
    parts = []
    if h:
        parts.append(f"{h} hour" + ("" if h == 1 else "s"))
    if m:
        parts.append(f"{m} minute" + ("" if m == 1 else "s"))
    if s and not h:
        parts.append(f"{s} second" + ("" if s == 1 else "s"))
    return " and ".join(parts) or "1 second"


def parse_duration_seconds(text: str) -> int | None:
    """Parse phrases like '5 minutes', 'ten seconds', 'an hour and a half', '1 hour 20 minutes'."""
    t = text.lower().replace("-", " ")
    if "half an hour" in t or "half hour" in t:
        return 1800
    if "an hour and a half" in t or "hour and a half" in t:
        return 5400

    total = 0
    found = False
    for m in re.finditer(r"\b(\d+|a|an|one|two|three|four|five|six|seven|eight|nine|ten|"
                         r"eleven|twelve|fifteen|twenty|thirty|forty five|forty|sixty)\s*"
                         r"(hours?|hrs?|minutes?|mins?|seconds?|secs?)\b", t):
        raw_n, unit = m.group(1), m.group(2)
        n = int(raw_n) if raw_n.isdigit() else NUM_WORDS.get(raw_n, 0)
        if unit.startswith("h"):
            total += n * 3600
        elif unit.startswith("m"):
            total += n * 60
        else:
            total += n
        found = True
    return total if found and total > 0 else None


def parse_alarm_seconds_from_now(text: str, now: dt.datetime | None = None) -> tuple[int, str] | None:
    """Parse 'at 7:30 am', 'for 6 pm', 'for 7' into (seconds_from_now, display_time)."""
    m = re.search(r"\b(?:at|for)\s+(\d{1,2})(?::(\d{2}))?\s*(a\.?m\.?|p\.?m\.?)?\b", text.lower())
    if not m:
        return None
    hour = int(m.group(1))
    minute = int(m.group(2) or 0)
    ampm = (m.group(3) or "").replace(".", "")
    if minute >= 60 or hour > 23:
        return None
    if ampm == "pm" and hour < 12:
        hour += 12
    elif ampm == "am" and hour == 12:
        hour = 0

    now = now or dt.datetime.now()
    target = now.replace(hour=hour, minute=minute, second=0, microsecond=0)
    if not ampm and target <= now and hour < 12:
        # Try 12 hours later first ("set an alarm for 7" at 2 PM -> 7 PM)
        alt = target + dt.timedelta(hours=12)
        target = alt if alt > now else target + dt.timedelta(days=1)
    elif target <= now:
        target += dt.timedelta(days=1)

    secs = int((target - now).total_seconds())
    label_time = target.strftime("%-I:%M %p") if target.minute else target.strftime("%-I %p")
    return secs, label_time


@dataclass
class SkillResult:
    handled: bool
    reply: str = ""
    device_cmds: list[dict] = field(default_factory=list)


@dataclass
class ReminderItem:
    id: str
    text: str
    due_ts: float
    fired: bool = False


class LocalSkills:
    """Instant local skills shared by both Duplex tools and Classic turn routing."""

    def __init__(self, location: str = "", units: str = "imperial",
                 on_reminder: Callable[[str], Awaitable[None]] | None = None,
                 http_transport: httpx.AsyncBaseTransport | None = None):
        self.location = location
        self.units = units
        self.on_reminder = on_reminder
        self._transport = http_transport
        self._geo_cache: dict[str, tuple[float, float, str]] = {}
        self.timers: list[tuple[str, float]] = []       # (label, due_unix)
        self.reminders: list[ReminderItem] = []
        self._reminder_task: asyncio.Task | None = None

    def start(self) -> None:
        if self._reminder_task is None:
            self._reminder_task = asyncio.create_task(self._reminder_loop())

    def stop(self) -> None:
        if self._reminder_task:
            self._reminder_task.cancel()
            self._reminder_task = None

    async def _reminder_loop(self) -> None:
        while True:
            await asyncio.sleep(1.0)
            now = time.time()
            for r in list(self.reminders):
                if not r.fired and now >= r.due_ts:
                    r.fired = True
                    if self.on_reminder:
                        try:
                            await self.on_reminder(r.text)
                        except Exception:
                            log.exception("reminder callback failed")
            self.reminders = [r for r in self.reminders if not r.fired]

    # ── Structured tool entry points (used by Gemini Live / OpenAI tools / classic match) ──

    async def get_weather(self, location: str = "") -> SkillResult:
        loc = (location or self.location).strip()
        if not loc:
            return SkillResult(True, "I don't have a location set yet. Tell me your city in config.toml.")
        try:
            async with httpx.AsyncClient(timeout=6.0, transport=self._transport) as client:
                if loc.lower() in self._geo_cache:
                    lat, lon, display = self._geo_cache[loc.lower()]
                else:
                    gr = await client.get(
                        "https://geocoding-api.open-meteo.com/v1/search",
                        params={"name": loc.split(",")[0].strip(), "count": 1, "language": "en"},
                    )
                    gr.raise_for_status()
                    results = gr.json().get("results") or []
                    if not results:
                        return SkillResult(True, f"I couldn't find weather data for {loc}.")
                    top = results[0]
                    lat, lon = float(top["latitude"]), float(top["longitude"])
                    display = top.get("name") or loc
                    self._geo_cache[loc.lower()] = (lat, lon, display)

                temp_unit = "fahrenheit" if self.units == "imperial" else "celsius"
                wind_unit = "mph" if self.units == "imperial" else "kmh"
                wr = await client.get(
                    "https://api.open-meteo.com/v1/forecast",
                    params={
                        "latitude": lat,
                        "longitude": lon,
                        "current": "temperature_2m,weather_code,wind_speed_10m",
                        "daily": "temperature_2m_max,temperature_2m_min,precipitation_probability_max",
                        "temperature_unit": temp_unit,
                        "wind_speed_unit": wind_unit,
                        "timezone": "auto",
                        "forecast_days": 1,
                    },
                )
                wr.raise_for_status()
                data = wr.json()
                cur = data.get("current", {})
                daily = data.get("daily", {})
                temp = round(cur.get("temperature_2m", 0))
                cond = WMO_CODES.get(int(cur.get("weather_code", 0)), "clear")
                hi = round((daily.get("temperature_2m_max") or [temp])[0])
                lo = round((daily.get("temperature_2m_min") or [temp])[0])
                rain = (daily.get("precipitation_probability_max") or [0])[0]
                u_str = "degrees"
                reply = f"It's {temp} {u_str} and {cond} in {display}, with a high of {hi} and a low of {lo}."
                if rain and rain >= 30:
                    reply += f" About a {rain} percent chance of rain."
                return SkillResult(True, reply)
        except Exception as e:
            log.warning("weather lookup failed: %s", e)
            return SkillResult(True, "I couldn't reach the weather service right now.")

    def set_timer(self, seconds: int, label: str = "Timer") -> SkillResult:
        if seconds <= 0:
            return SkillResult(True, "How long should I set the timer for?")
        lbl = label.strip() or "Timer"
        self.timers.append((lbl, time.time() + seconds))
        prefix = f"{lbl} timer" if lbl.lower() != "timer" else "Timer"
        return SkillResult(
            True,
            f"{prefix} set for {spoken_duration(seconds)}.",
            device_cmds=[{"type": "timer_add", "label": lbl, "seconds": int(seconds), "is_alarm": False}],
        )

    def cancel_timer(self, label: str = "") -> SkillResult:
        self.timers = [t for t in self.timers if label and t[0].lower() != label.lower()]
        return SkillResult(
            True,
            "Timer cancelled.",
            device_cmds=[{"type": "timer_cancel", "label": label}],
        )

    def set_alarm(self, seconds_from_now: int, display_time: str, label: str = "Alarm") -> SkillResult:
        return SkillResult(
            True,
            f"Alarm set for {display_time}.",
            device_cmds=[{"type": "timer_add", "label": label, "seconds": int(seconds_from_now), "is_alarm": True}],
        )

    def set_reminder(self, text: str, seconds_from_now: int) -> SkillResult:
        if seconds_from_now <= 0:
            return SkillResult(True, "When should I remind you?")
        rid = f"rem-{int(time.time() * 1000)}"
        self.reminders.append(ReminderItem(id=rid, text=text.strip(), due_ts=time.time() + seconds_from_now))
        return SkillResult(True, f"Got it. I'll remind you to {text.strip()} in {spoken_duration(seconds_from_now)}.")

    def set_volume(self, pct: int) -> SkillResult:
        pct = max(0, min(100, int(pct)))
        return SkillResult(True, f"Volume {pct} percent.", device_cmds=[{"type": "set_volume", "pct": pct}])

    def set_quiet(self, quiet: bool) -> SkillResult:
        return SkillResult(
            True,
            "Quiet mode on." if quiet else "Quiet mode off.",
            device_cmds=[{"type": "set_quiet", "quiet": quiet}],
        )

    def set_night(self, night: bool) -> SkillResult:
        return SkillResult(
            True,
            "Good night." if night else "Good morning.",
            device_cmds=[{"type": "set_night", "night": night}],
        )

    # ── Fast regex matcher for classic mode & instant device-command intercept ──

    async def try_match_text(self, text: str, current_volume: int = 60) -> SkillResult:
        """Match ONLY small, known instant tasks (weather, timer, alarm, reminder, time, volume,
        quiet/night mode). Everything else returns handled=False so it routes directly to the Agent!
        """
        t = re.sub(r"[^\w\s:'-]", " ", text.lower())
        t = re.sub(r"\s+", " ", t).strip()
        if not t:
            return SkillResult(False)

        # Time & Date
        if re.fullmatch(r"(what )?(time is it|is the time|s the time)( right now| now)?", t):
            now = dt.datetime.now()
            return SkillResult(True, f"It's {now.strftime('%-I:%M %p')}.")
        if re.fullmatch(r"(what )?(day|date)( is it| is today| s today)( today)?", t):
            now = dt.datetime.now()
            return SkillResult(True, f"Today is {now.strftime('%A, %B %-d')}.")

        # Weather (local or specific city)
        if re.search(r"\b(weather|temperature|forecast|how hot|how cold|is it going to rain|will it rain)\b", t):
            m_city = re.search(r"\bin ([a-z][a-z\s]{1,30}?)(?: today| tomorrow| right now|$)", t)
            city = m_city.group(1).strip() if m_city else ""
            return await self.get_weather(city)

        # Timers
        if re.search(r"\b(cancel|stop|delete|clear)\b.*\btimer", t):
            return self.cancel_timer()
        if re.search(r"\bhow (much time|long)( is)? left\b", t):
            now = time.time()
            active = [(lbl, int(due - now)) for lbl, due in self.timers if due > now]
            if not active:
                return SkillResult(True, "You don't have a timer running.")
            active.sort(key=lambda x: x[1])
            lbl, left = active[0]
            return SkillResult(True, f"{spoken_duration(left)} left on your {lbl.lower()}.")
        if re.search(r"\b(set|start|create)\b.*\btimer\b", t) or re.match(r"^timer for\b", t):
            secs = parse_duration_seconds(t)
            if secs:
                m_lbl = re.search(r"\b(?:set|start) (?:a |an )?([a-z]+) timer\b", t)
                lbl = m_lbl.group(1).capitalize() if (m_lbl and m_lbl.group(1) not in ("a", "an", "the", "new")) else "Timer"
                return self.set_timer(secs, lbl)

        # Alarms
        if re.search(r"\b(set|wake me|create)\b.*\balarm\b|\bwake me up (at|in)\b", t):
            secs = parse_duration_seconds(t)
            if secs and " in " in f" {t} ":
                target = dt.datetime.now() + dt.timedelta(seconds=secs)
                return self.set_alarm(secs, target.strftime("%-I:%M %p"))
            parsed = parse_alarm_seconds_from_now(t)
            if parsed:
                return self.set_alarm(parsed[0], parsed[1])

        # Reminders ("remind me in 10 minutes to check the oven")
        m_rem = re.search(r"\bremind me (?:in .+? )?to (.+)$", t)
        if m_rem:
            secs = parse_duration_seconds(t)
            if secs:
                what = re.sub(r"\bin (?:\d+|a|an|one|two|three|four|five|ten|fifteen|twenty|thirty)\s*"
                              r"(?:hours?|hrs?|minutes?|mins?|seconds?|secs?)\b", "", m_rem.group(1)).strip()
                if what:
                    return self.set_reminder(what, secs)

        # Volume
        if re.search(r"\b(turn (it |the volume )?up|volume up|louder)\b", t):
            return self.set_volume(current_volume + 15)
        if re.search(r"\b(turn (it |the volume )?down|volume down|quieter|softer)\b", t):
            return self.set_volume(current_volume - 15)
        m_vol = re.search(r"\bvolume(?: to)? (\d{1,3})\b", t)
        if m_vol:
            v = int(m_vol.group(1))
            return self.set_volume(v * 10 if v <= 10 else v)

        # Quiet mode & Night mode
        if re.search(r"\bquiet mode on\b|\bturn on quiet mode\b", t):
            return self.set_quiet(True)
        if re.search(r"\bquiet mode off\b|\bturn off quiet mode\b", t):
            return self.set_quiet(False)
        if re.fullmatch(r"(good ?night|im going to bed|going to sleep)", t):
            return self.set_night(True)
        if re.fullmatch(r"good ?morning", t):
            return self.set_night(False)

        return SkillResult(False)
