"""The user's local time. Core may run on a cloud server set to UTC, so the server's clock face can't be
trusted for "wake me at 7": use the configured time zone, else this computer's, else the location's.
"""

from __future__ import annotations

import datetime as dt
import logging
import math
import os
import zoneinfo

import httpx

log = logging.getLogger("franklin.clock")

_UTC_NAMES = {"", "UTC", "Etc/UTC", "GMT", "Etc/GMT", "Universal", "Etc/Universal", "Zulu"}
_tz: zoneinfo.ZoneInfo | None = None
_place: tuple[float, float] | None = None       # latitude, longitude
_place_tz = ""
MORNING_H = 6                                   # lights that were turned off stay off at least until then
EVENING_H = 20                                  # from here on, dimming the lights is for the night


def set_timezone(name: str) -> bool:
    global _tz
    try:
        _tz = zoneinfo.ZoneInfo(name)
        return True
    except (zoneinfo.ZoneInfoNotFoundError, ValueError, OSError):
        log.warning("Unknown time zone %r", name)
        return False


def _computer_timezone() -> str:
    try:
        path = os.path.realpath("/etc/localtime")
    except OSError:
        return ""
    return path.split("/zoneinfo/", 1)[1] if "/zoneinfo/" in path else ""


async def find_place(location: str, transport: httpx.AsyncBaseTransport | None = None) -> bool:
    """Where the user is, for sunrise and the time zone"""
    global _place, _place_tz
    if not location or _place:
        return bool(_place)
    try:
        async with httpx.AsyncClient(timeout=6.0, transport=transport) as client:
            # Open-Meteo knows cities by name alone: "College Station", not "College Station, Texas"
            for name in (location, location.split(",")[0]):
                r = await client.get("https://geocoding-api.open-meteo.com/v1/search",
                                     params={"name": name.strip(), "count": 1, "language": "en"})
                r.raise_for_status()
                found = (r.json().get("results") or [{}])[0]
                if "latitude" in found and "longitude" in found:
                    _place = (float(found["latitude"]), float(found["longitude"]))
                    _place_tz = str(found.get("timezone") or "")
                    return True
    except (httpx.HTTPError, ValueError) as e:
        log.warning("Couldn't look up the location (%s)", type(e).__name__)
    return False


async def find_timezone(configured: str = "", location: str = "",
                        transport: httpx.AsyncBaseTransport | None = None) -> bool:
    """False if the only thing to go on is a server's clock, so it's worth trying again"""
    if configured and set_timezone(configured):
        return True
    name = _computer_timezone()
    if name not in _UTC_NAMES and set_timezone(name):
        return True
    if await find_place(location, transport) and _place_tz and set_timezone(_place_tz):
        log.info("Time zone: %s, from the location", _place_tz)
        return True
    log.warning("No time zone found; clock times use this computer's. Set timezone in config.toml.")
    return False


def local_now() -> dt.datetime:
    return dt.datetime.now(_tz) if _tz else dt.datetime.now().astimezone()


def posix_tz() -> str:
    """The zone's daylight saving rule in the short form T2 understands, e.g. CST6CDT,M3.2.0,M11.1.0"""
    if _tz is not None and _tz.key:
        for root in zoneinfo.TZPATH:
            try:
                with open(os.path.join(root, _tz.key), "rb") as f:
                    rule = f.read().rstrip(b"\n").rsplit(b"\n", 1)[-1].decode("ascii")
                if 3 < len(rule) < 64 and rule.isprintable():
                    return rule
            except (OSError, UnicodeDecodeError):
                continue
    offset = local_now().utcoffset() or dt.timedelta()
    minutes = int(offset.total_seconds() // 60)
    sign, (h, m) = ("-" if minutes >= 0 else "+"), divmod(abs(minutes), 60)      # POSIX counts west as plus
    return f"LOC{sign}{h}" + (f":{m:02d}" if m else "")


def sunrise(day: dt.date) -> dt.datetime | None:
    """Local sunrise to within a couple of minutes, or None if there isn't one or the location isn't known"""
    if _place is None:
        return None
    lat, lon = _place
    n = day.toordinal() - dt.date(2000, 1, 1).toordinal() - lon / 360
    anomaly = math.radians((357.5291 + 0.98560028 * n) % 360)
    center = 1.9148 * math.sin(anomaly) + 0.02 * math.sin(2 * anomaly)
    sun = math.radians((math.degrees(anomaly) + center + 282.9372) % 360)
    noon = n + 0.0053 * math.sin(anomaly) - 0.0069 * math.sin(2 * sun)      # days after 2000-01-01 12:00 UTC
    tilt = math.asin(math.sin(sun) * math.sin(math.radians(23.44)))
    up = ((math.sin(math.radians(-0.833)) - math.sin(math.radians(lat)) * math.sin(tilt))
          / (math.cos(math.radians(lat)) * math.cos(tilt)))
    if not -1 < up < 1:
        return None
    start = dt.datetime(2000, 1, 1, 12, tzinfo=dt.timezone.utc)
    return (start + dt.timedelta(days=noon - math.degrees(math.acos(up)) / 360)).astimezone(local_now().tzinfo)


def is_evening() -> bool:
    """Late enough that dimming the lights means for the night"""
    h = local_now().hour
    return h >= EVENING_H or h < MORNING_H


def next_morning() -> dt.datetime:
    """When lights turned off now come back by themselves: sunrise, but never before 6 AM"""
    now = local_now()
    for ahead in range(3):
        day = now.date() + dt.timedelta(days=ahead)
        at = now.replace(year=day.year, month=day.month, day=day.day, hour=MORNING_H, minute=0, second=0, microsecond=0)
        up = sunrise(day)
        if up is not None and up > at:
            at = up
        if at.timestamp() - now.timestamp() > 3600:         # not minutes after they were turned off
            break
    return at
