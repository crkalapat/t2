"""Fast, known local skills handled immediately without routing to the full agent:
  - Weather (Open-Meteo, zero API key)
  - Timers (synced down to T2's on-device timer engine)
  - Alarms (synced to T2)
  - Reminders (kept by T2 too, see schedule.py; in Core only for older firmware)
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
from decimal import Decimal
from typing import Awaitable, Callable

import httpx

from .clock import local_now

log = logging.getLogger("franklin.skills")

WMO_CODES = {
    0: "clear", 1: "mostly clear", 2: "partly cloudy", 3: "overcast",
    45: "foggy", 48: "icy fog", 51: "light drizzle", 53: "drizzle", 55: "heavy drizzle",
    56: "light freezing drizzle", 57: "freezing drizzle",
    61: "light rain", 63: "rain", 65: "heavy rain", 66: "light freezing rain", 67: "freezing rain",
    71: "light snow", 73: "snow", 75: "heavy snow", 77: "snow grains",
    80: "rain showers", 81: "moderate rain showers", 82: "heavy showers", 85: "snow showers", 86: "heavy snow showers",
    95: "thunderstorms", 96: "thunderstorms with hail", 99: "severe thunderstorms",
}
FORECAST_DAYS = 14
# What T2 can play by itself (firmware/main/t2_noise.c), and what to say when it does
SOUNDS = {"rain": "Here's some rain", "ocean": "Here's the ocean", "fire": "Here's a fire", "fan": "Here's a fan",
          "white": "Here's some white noise", "pink": "Here's some pink noise", "brown": "Here's some brown noise", "off": ""}
WEEKDAYS = ("monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday")

_WEATHER = re.compile(r"\b(weather|temperature|forecast|how (?:hot|cold|warm) (?:is|will)|is it going to (?:rain|snow)|will it (?:rain|snow)|"
                      r"(?:need|bring|take) an umbrella)\b")
# Work for an agent, or a question about something else that has a temperature
_NOT_THE_WEATHER = re.compile(
    r"\b(apps?|websites?|web ?sites?|pages?|code|repo|repository|projects?|scripts?|bugs?|widgets?|buttons?|components?|functions?|api|"
    r"e ?-?mails?|text|send|message|cook\w*|bak(?:e|ed|ing)|roast\w*|grill\w*|oven|fridge|freezer|pool|water|boil\w*|melt\w*|cpu|gpu|"
    r"fever|body|research|compare|history|historical|climate|average|calendar|spreadsheet)\b")
_NOT_A_PLACE = re.compile(
    r"(?:the|a|an|my|our|this|that|these|about|around|case|celsius|fahrenheit|degrees|general|today|tomorrow|tonight|now|next|"
    r"(?:mon|tues|wednes|thurs|fri|satur|sun)day|weekend|week|me|us|\d.*|\w+ (?:minutes?|hours?|days?|weeks?))(?:\s.*)?")
_AFTER_A_PLACE = re.compile(r"\s+(?:today|tomorrow|tonight|right now|now|this|next|on|at|for|like|please|is|will|be|going|or|and)\b.*$")
_A_BIT = r"(?: (?:a (?:little|bit|lot|notch|touch|little bit)|some|more|please|for me))*"
_LOUDER = re.compile(r"(?:turn (?:it |yourself |(?:the |your )?(?:volume|sound) )?up|turn up (?:the|your) (?:volume|sound)|(?:the )?volume up|"
                     r"(?:raise|increase) (?:the|your) volume|speak up|(?:be |talk |speak |go )?(?:a (?:little |bit |lot )+)?louder)" + _A_BIT)
_QUIETER = re.compile(r"(?:turn (?:it |yourself |(?:the |your )?(?:volume|sound) )?down|turn down (?:the|your) (?:volume|sound)|(?:the )?volume down|"
                      r"(?:lower|decrease|reduce) (?:the|your) volume|(?:be |talk |speak |go )?(?:a (?:little |bit |lot )+)?(?:quieter|softer))" + _A_BIT)


def place_in(text: str) -> str:
    """The place a weather question names: "will it rain in the morning in Austin" is about Austin."""
    for part in re.split(r"\b(?:in|for|at|near)\b", text)[1:]:
        place = _AFTER_A_PLACE.sub("", f"{part} ").strip(" '-")
        if place and not _NOT_A_PLACE.fullmatch(place):
            return place
    return ""


def day_in(text: str) -> str:
    """The day a question is about, as YYYY-MM-DD, or "" for today."""
    today = local_now().date()
    if re.search(r"\bday after tomorrow\b", text):
        ahead = 2
    elif re.search(r"\btomorrow\b", text):
        ahead = 1
    elif m := re.search(r"\b(next )?(" + "|".join(WEEKDAYS) + r"|weekend)\b", text):
        ahead = (WEEKDAYS.index(m[2].replace("weekend", "saturday")) - today.weekday()) % 7 or (7 if m[1] else 0)
    else:
        return ""
    return (today + dt.timedelta(days=ahead)).isoformat() if ahead else ""

NUM_WORDS = {
    "a": 1, "an": 1, "zero": 0, "one": 1, "two": 2, "three": 3, "four": 4,
    "five": 5, "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10,
    "eleven": 11, "twelve": 12, "thirteen": 13, "fourteen": 14, "fifteen": 15,
    "sixteen": 16, "seventeen": 17, "eighteen": 18, "nineteen": 19,
    "twenty": 20, "thirty": 30, "forty": 40, "fifty": 50, "sixty": 60,
    "seventy": 70, "eighty": 80, "ninety": 90,
}
_NUMBER_WORD_PATTERN = "|".join(
    (*NUM_WORDS, "hundred", "thousand", "and", "point", "million", "billion")
)
_DURATION_PATTERN = re.compile(
    rf"(?<![\w.,/])((?:\d+(?:\.\d+)?|\.\d+|{_NUMBER_WORD_PATTERN})"
    rf"(?:[ -]+(?:{_NUMBER_WORD_PATTERN}))*)[ -]*"
    r"(hours?|hrs?|minutes?|mins?|seconds?|secs?)\b"
)


def _number_under_100(tokens: list[str]) -> int | None:
    if len(tokens) == 1 and tokens[0] in NUM_WORDS:
        return NUM_WORDS[tokens[0]]
    if (len(tokens) == 2 and 20 <= NUM_WORDS.get(tokens[0], 0) <= 90
            and 1 <= NUM_WORDS.get(tokens[1], 0) <= 9):
        return NUM_WORDS[tokens[0]] + NUM_WORDS[tokens[1]]
    return None


def _number_under_1000(tokens: list[str]) -> int | None:
    if "hundred" not in tokens:
        return _number_under_100(tokens) if "and" not in tokens else None
    if tokens.count("hundred") != 1:
        return None
    split = tokens.index("hundred")
    hundreds = _number_under_100(tokens[:split])
    if hundreds is None or not 1 <= hundreds <= 9:
        return None
    tail = tokens[split + 1:]
    if tail and tail[0] == "and":
        tail = tail[1:]
    remainder = _number_under_100(tail) if tail else 0
    if remainder is None:
        return None
    return hundreds * 100 + remainder


def _parse_number_words(raw: str) -> int | None:
    tokens = raw.replace("-", " ").split()
    if tokens.count("thousand") > 1:
        return None
    if "thousand" in tokens:
        split = tokens.index("thousand")
        thousands = _number_under_1000(tokens[:split])
        tail = tokens[split + 1:]
        if tail and tail[0] == "and":
            tail = tail[1:]
        remainder = _number_under_1000(tail) if tail else 0
        if thousands is None or thousands == 0 or remainder is None:
            return None
        return thousands * 1000 + remainder
    return _number_under_1000(tokens)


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
    """Parse positive decimal or English-number durations without accepting numeric fragments."""
    t = text.lower()
    if re.search(r"\b(?:minus|negative)\b|(?<!\w)[-−–—]\s*[\w.]", t):
        return None
    if "half an hour" in t or "half hour" in t:
        return 1800
    if "an hour and a half" in t or "hour and a half" in t:
        return 5400
    # Conjunctions join duration components; they do not belong to the following number.
    t = re.sub(r"\b(hours?|hrs?|minutes?|mins?|seconds?|secs?)\s+and\s+", r"\1 ", t)

    total = Decimal(0)
    found = False
    for match in _DURATION_PATTERN.finditer(t):
        raw_n, unit = match.group(1).strip(), match.group(2)
        if re.fullmatch(r"(?:\d+(?:\.\d+)?|\.\d+)", raw_n):
            number = Decimal(raw_n)
        else:
            words = _parse_number_words(raw_n)
            if words is None:
                return None
            number = Decimal(words)
        if number <= 0:
            return None
        if unit.startswith("h"):
            total += number * 3600
        elif unit.startswith("m"):
            total += number * 60
        else:
            total += number
        found = True
    seconds = int(total)
    return seconds if found and seconds > 0 else None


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

    now = now or local_now()
    tomorrow = "tomorrow" in text.lower()
    if not ampm and 1 <= hour < 12 and (tomorrow or "wake" in text.lower()):
        # No AM or PM: people get up in the morning, and "tomorrow at 3" is the afternoon
        if hour < 5 and "wake" not in text.lower():
            hour += 12
        ampm = "said"
    target = now.replace(hour=hour, minute=minute, second=0, microsecond=0)
    if not ampm and target <= now and hour < 12:
        # Try 12 hours later first ("set an alarm for 7" at 2 PM -> 7 PM)
        alt = target + dt.timedelta(hours=12)
        target = alt if alt > now else target + dt.timedelta(days=1)
    elif target <= now:
        target += dt.timedelta(days=1)

    if tomorrow and target.date() == now.date():
        target += dt.timedelta(days=1)
    secs = int(target.timestamp() - now.timestamp())
    label_time = target.strftime("%-I:%M %p") if target.minute else target.strftime("%-I %p")
    return secs, label_time


_TIME_QUESTION = re.compile(
    r"(?:what(?:'s|s|\s+is)?\s+(?:the\s+)?(?:current\s+|local\s+|exact\s+)?time(?:\s+is\s+it)?|"
    r"(?:what\s+)?time\s+is\s+it|"
    r"is\s+the\s+time|"
    r"what\s+time\s+(?:it\s+is|do\s+you\s+have)|"
    r"(?:do\s+you\s+have|have\s+you\s+got|got)\s+the\s+time|"
    r"(?:the\s+)?time)"
)
_DATE_QUESTION = re.compile(
    r"(?:what\s+day\s+is\s+it(?:\s+today)?|"
    r"what\s+day\s+of\s+the\s+week\s+is\s+it|"
    r"what\s+day\s+is\s+today|"
    r"what\s+date\s+is\s+it(?:\s+today)?|"
    r"what\s+date\s+is\s+today|"
    r"what(?:'s|s|\s+is)?\s+(?:the\s+)?(?:date|day)(?:\s+today)?|"
    r"what(?:'s|s|\s+is)?\s+today(?:'s|s)?\s+(?:date|day)|"
    r"today(?:'s|s)?\s+(?:date|day)|"
    r"(?:the\s+)?(?:date|day)(?:\s+today)?)"
)


def _question_core(text: str) -> str:
    """Strip wake words and polite lead-ins from a time/date question."""
    t = text.strip()
    while True:
        before = t
        t = re.sub(r"^(?:(?:hey|ok|okay|hi|so|um|uh|well)\s+)+", "", t)
        t = re.sub(r"^franklin\s+", "", t)
        t = re.sub(r"^(?:(?:can|could|would|will)\s+you\s+)?(?:please\s+)?", "", t)
        t = re.sub(r"^(?:tell\s+me|say|give\s+me|do\s+you\s+know)\s+", "", t)
        t = re.sub(r"^please\s+", "", t)
        if t == before:
            break
    return re.sub(r"\s+(?:please|right\s+now|now)$", "", t).strip()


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
                    try:
                        if self.on_reminder:
                            await self.on_reminder(r.text)
                    except Exception:
                        # A reconnect or temporary TTS failure must not erase the reminder.
                        log.exception("reminder callback failed; will retry")
                        continue
                    r.fired = True
            self.reminders = [r for r in self.reminders if not r.fired]

    # ── Structured tool entry points (used by Gemini Live / OpenAI tools / classic match) ──

    async def get_weather(self, location: str = "", date: str = "", more: bool = False) -> SkillResult:
        """Right now and today, or the forecast for `date` (YYYY-MM-DD). `more` adds what a voice model can use to answer
        "when does the sun set?" or "is it windy?"."""
        loc = (location or self.location).strip()
        if not loc:
            return SkillResult(True, "I don't have a location set yet. Tell me which city.")
        try:
            day = dt.date.fromisoformat(date.strip()) if date.strip() else None
        except ValueError:
            day = None
        ahead = max(0, (day - local_now().date()).days) if day else 0
        if ahead >= FORECAST_DAYS:
            return SkillResult(True, "I can only see the weather about two weeks ahead.")
        try:
            async with httpx.AsyncClient(timeout=6.0, transport=self._transport) as client:
                if loc.lower() in self._geo_cache:
                    lat, lon, display = self._geo_cache[loc.lower()]
                else:
                    gr = await client.get(
                        "https://geocoding-api.open-meteo.com/v1/search",
                        params={"name": loc, "count": 1, "language": "en"},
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
                        "current": "temperature_2m,weather_code,wind_speed_10m,apparent_temperature,relative_humidity_2m",
                        "daily": "weather_code,temperature_2m_max,temperature_2m_min,precipitation_probability_max,sunrise,sunset,uv_index_max,wind_speed_10m_max",
                        **({"hourly": "precipitation_probability"} if more else {}),
                        "temperature_unit": temp_unit,
                        "wind_speed_unit": wind_unit,
                        "timezone": "auto",
                        "forecast_days": ahead + 1,
                    },
                )
                wr.raise_for_status()
                data = wr.json()
                cur = data.get("current") or {}
                daily = data.get("daily") or {}

                def that_day(what: str):
                    values = daily.get(what) or []
                    return values[ahead] if ahead < len(values) else None

                hi, lo, rain = that_day("temperature_2m_max"), that_day("temperature_2m_min"), that_day("precipitation_probability_max")
                range_ = f"a high of {round(hi)} and a low of {round(lo)}" if hi is not None and lo is not None else ""
                if ahead:
                    if not range_:
                        return SkillResult(True, f"I couldn't get the forecast for {display}.")
                    when = "Tomorrow" if ahead == 1 else day.strftime("%A" if ahead < 7 else "%A, %B %-d")
                    cond = WMO_CODES.get(that_day("weather_code"), "")
                    reply = f"{when} in {display}: {cond + ', with ' if cond else ''}{range_}."
                else:
                    code = cur.get("weather_code")
                    cond = WMO_CODES.get(code, "")
                    looks = f" {'and' if code <= 48 else 'with'} {cond}" if cond else ""
                    reply = f"It's {round(cur['temperature_2m'])} degrees{looks} in {display}{', with ' + range_ if range_ else ''}."
                if rain and rain >= 30:
                    snow = "snow" in cond
                    a = "an" if 80 <= rain < 90 else "a"
                    reply += f" About {a} {rain} percent chance of {'snow' if snow else 'rain'}."
                if more:
                    reply += self._weather_details(data, ahead)
                return SkillResult(True, reply)
        except Exception as e:
            log.warning("weather lookup failed: %s", e)
            return SkillResult(True, "I couldn't reach the weather service right now.")

    def _weather_details(self, data: dict, ahead: int) -> str:
        cur, daily, hourly = (data.get(k) or {} for k in ("current", "daily", "hourly"))
        speed = "mph" if self.units == "imperial" else "km/h"

        def clock(iso: str) -> str:
            return dt.datetime.fromisoformat(iso).strftime("%-I:%M %p")

        def that_day(what: str):
            values = daily.get(what) or []
            return values[ahead] if ahead < len(values) else None

        facts = []
        if not ahead:
            if cur.get("apparent_temperature") is not None:
                facts.append(f"feels like {round(cur['apparent_temperature'])}")
            if cur.get("wind_speed_10m") is not None:
                facts.append(f"wind {round(cur['wind_speed_10m'])} {speed} now")
            if cur.get("relative_humidity_2m") is not None:
                facts.append(f"humidity {round(cur['relative_humidity_2m'])} percent")
        for what, words in (("wind_speed_10m_max", f"wind up to {{}} {speed}"), ("uv_index_max", "UV index up to {}")):
            if that_day(what) is not None:
                facts.append(words.format(round(that_day(what))))
        for what in ("sunrise", "sunset"):
            if that_day(what):
                facts.append(f"{what} {clock(that_day(what))}")
        times, chances = hourly.get("time") or [], hourly.get("precipitation_probability") or []
        day = str(that_day("time") or "")
        now = "" if ahead else str(cur.get("time") or "")[:13]
        wet = [t for t, chance in zip(times, chances) if day and t.startswith(day) and t[:13] >= now and (chance or 0) >= 40]
        if wet:
            facts.append(f"rain or snow most likely between {clock(wet[0])} and "
                         f"{(dt.datetime.fromisoformat(wet[-1]) + dt.timedelta(hours=1)).strftime('%-I:%M %p')}")
        return f" (Only if they asked about it: {', '.join(facts)}.)" if facts else ""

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
        if seconds_from_now <= 0:
            return SkillResult(True, "When should I set the alarm for?")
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
            "Do not disturb is on." if quiet else "Do not disturb is off.",
            device_cmds=[{"type": "set_quiet", "quiet": quiet}],
        )

    def play_sound(self, sound: str, minutes: float = 0) -> SkillResult:
        if sound not in SOUNDS:
            return SkillResult(True, "NOT PLAYING: T2 only has rain, ocean, fire, fan, white, pink and brown noise.")
        cmd = {"type": "ambient", "sound": sound}
        if sound == "off":
            return SkillResult(True, "The sound is off.", device_cmds=[cmd])
        seconds = max(0, min(24 * 3600, round(minutes * 60)))
        if seconds:
            cmd["seconds"] = seconds
        return SkillResult(True, f"{SOUNDS[sound]}{f' for {spoken_duration(seconds)}' if seconds else ''}.", device_cmds=[cmd])

    def _match_sound(self, t: str) -> SkillResult | None:
        """"play rain sounds for an hour", "stop the white noise", for when no voice model sorts it out"""
        m = re.search(r"\b(play|start|put on|turn on|stop|turn off|white noise for)\b.*?\b(rain|ocean|waves?|fire(?:place)?|fan|white|pink|brown)"
                      r"(?: (?:sounds?|noise))\b|\b(stop|turn off) the (rain|ocean|waves|fire|noise|sounds?)\b", t)
        if not m:
            return None
        if (m[1] or m[3]) in ("stop", "turn off"):
            return self.play_sound("off")
        sound = {"wave": "ocean", "waves": "ocean", "fireplace": "fire"}.get(m[2], m[2])
        return self.play_sound(sound, (parse_duration_seconds(t) or 0) / 60)

    def set_night(self, night: bool) -> SkillResult:
        return SkillResult(
            True,
            "Good night." if night else "Good morning.",
            device_cmds=[{"type": "set_night", "night": night}],
        )

    @staticmethod
    def _match_schedule(t: str, schedule) -> SkillResult | None:
        """Timers, alarms and reminders in plain words, for a T2 that keeps them itself"""
        m = re.search(r"\b(cancel|stop|delete|clear|turn off)\b(.*?)\b(timer|alarm|reminder)s?\b(?: (?:for|called|to) (.+))?", t)
        if m:
            label = re.sub(r"\b(?:all|every|the|my|a|an|of)\b", " ", m.group(2)).strip(" :'-")
            return schedule.cancel(m.group(3), " ".join(label.split()) or (m.group(4) or ""))
        if re.search(r"\bhow (much time|long)( is)? left\b", t):
            return SkillResult(True, schedule.describe("timer"))
        m = re.search(r"\b(?:what|which|any|list|show|do i have)\b.*\b(timer|alarm|reminder)s?\b"
                      r"(?: (?:do i have|have i|are|is|set|left|running|on|for|coming|today|tomorrow|tonight)\b.*)?$", t)
        if m:
            return SkillResult(True, schedule.describe(m.group(1)))

        days = ("daily" if re.search(r"\b(every day|daily|every morning|every night|every evening)\b", t)
                else "weekdays" if re.search(r"\b(every weekday|weekdays)\b", t)
                else re.findall(r"\bevery ((?:mon|tues|wednes|thurs|fri|satur|sun)day)\b", t))
        secs = parse_duration_seconds(t) if re.search(r"\b(in|for|timer)\b", t) else None
        if re.search(r"\b(set|start|create)\b.*\btimer\b", t) or re.match(r"^timer for\b", t):
            if not secs:
                return None
            m = re.search(r"\b(?:set|start) (?:a |an )?([a-z]+) timer\b", t)
            label = m.group(1).capitalize() if m and m.group(1) not in ("a", "an", "the", "new") else ""
            return schedule.add("timer", label, seconds=secs)
        alarm = re.search(r"\b(set|wake me|create)\b.*\balarm\b|\bwake me up\b", t)
        m = re.search(r"\bremind me\b(.*)$", t)
        if not alarm and not m:
            return None
        what = ""
        if m:
            what = re.sub(r"\b(?:in|at|for|on|every|tomorrow|today|tonight)\b\s*(?:(?:\w+[ -]){0,3}(?:hours?|minutes?|mins?|seconds?|secs?)\b|(?:week)?days?\b|\w+day\b|morning\b|night\b"
                          r"|\d[\d:]*\s*(?:a\.?m|p\.?m)?\b)?",
                          " ", m.group(1))
            what = " ".join(re.sub(r"^\s*(?:to|about|that)\b", "", " ".join(what.split())).split())
        kind = "alarm" if alarm else "reminder"
        if secs:
            return schedule.add(kind, what, seconds=secs)
        parsed = parse_alarm_seconds_from_now(t)
        if parsed is None:
            return None                     # "remind me next Friday": the voice model or agent can work it out
        when = local_now() + dt.timedelta(seconds=parsed[0] + 1)
        return schedule.add(kind, what, clock=when.strftime("%H:%M"),
                            date="" if days else when.strftime("%Y-%m-%d"), days=days)

    # ── Fast regex matcher for classic mode & instant device-command intercept ──

    async def try_match_text(self, text: str, current_volume: int = 60, schedule=None) -> SkillResult:
        """Match ONLY small, known instant tasks (weather, timer, alarm, reminder, time, volume,
        quiet/night mode). Everything else returns handled=False so it routes directly to the Agent!
        `schedule` is T2's own list of timers, alarms and reminders (schedule.Schedule).
        """
        t = re.sub(r"[^\w\s:'-]", " ", text.lower())
        t = re.sub(r"\s+", " ", t).strip()
        if not t:
            return SkillResult(False)

        # Time & Date: answer from the local clock, never route to the agent.
        core = _question_core(t)
        if _TIME_QUESTION.fullmatch(core):
            now = local_now()
            return SkillResult(True, f"It's {now.strftime('%-I:%M %p')}.")
        if _DATE_QUESTION.fullmatch(core):
            now = local_now()
            return SkillResult(True, f"Today is {now.strftime('%A, %B %-d')}.")

        # Weather (local or specific city)
        if _WEATHER.search(t) and not _NOT_THE_WEATHER.search(t):
            return await self.get_weather(place_in(t), day_in(t))

        if schedule is not None:
            found = self._match_schedule(t, schedule)
            if found is not None:
                return found

        # Timers
        if re.search(r"\b(cancel|stop|delete|clear)\b.*\btimer", t):
            m_cancel = re.search(r"\b(?:cancel|stop|delete|clear)\b(.*?)\btimers?\b", t)
            raw_label = m_cancel.group(1).strip(" :'-") if m_cancel else ""
            label = re.sub(r"^(?:(?:the|my|a|an)\s+)+", "", raw_label).strip()
            if not label or re.fullmatch(r"(?:all|every)(?: the)?", label):
                label = ""
            return self.cancel_timer(label)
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
                target = local_now() + dt.timedelta(seconds=secs)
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
        if _LOUDER.fullmatch(core):
            return self.set_volume(current_volume + 15)
        if _QUIETER.fullmatch(core):
            return self.set_volume(current_volume - 15)
        m_vol = re.search(r"\bvolume(?: (?:to|at))? (\d{1,3})\b", t)
        if m_vol:
            v = int(m_vol.group(1))
            percent = re.search(rf"\b{v}\s*(?:%|percent\b)", text.lower())
            return self.set_volume(v if percent or v > 10 else v * 10)      # "volume 5" is halfway

        # Sleep sounds
        if schedule is not None and (found := self._match_sound(t)):
            return found

        # Quiet mode & Night mode
        if m := re.fullmatch(r"(?:please )?(?:turn |switch )?(on|off)? ?do not disturb(?: mode)?(?: (on|off))?", core):
            return self.set_quiet("off" not in m.groups())
        if re.search(r"\bquiet mode on\b|\bturn on quiet mode\b", t):
            return self.set_quiet(True)
        if re.search(r"\bquiet mode off\b|\bturn off quiet mode\b", t):
            return self.set_quiet(False)
        if re.fullmatch(r"(good ?night|im going to bed|going to sleep)", t):
            return self.set_night(True)
        if re.fullmatch(r"good ?morning", t):
            return self.set_night(False)

        return SkillResult(False)
