"""The user's local time. Core may run on a cloud server set to UTC, so the server's clock face can't be
trusted for "wake me at 7": use the configured time zone, else this computer's, else the location's.
"""

from __future__ import annotations

import datetime as dt
import logging
import os
import zoneinfo

import httpx

log = logging.getLogger("franklin.clock")

_UTC_NAMES = {"", "UTC", "Etc/UTC", "GMT", "Etc/GMT", "Universal", "Etc/Universal", "Zulu"}
_tz: zoneinfo.ZoneInfo | None = None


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


async def find_timezone(configured: str = "", location: str = "",
                        transport: httpx.AsyncBaseTransport | None = None) -> bool:
    """False if the only thing to go on is a server's clock, so it's worth trying again"""
    if configured and set_timezone(configured):
        return True
    name = _computer_timezone()
    if name not in _UTC_NAMES and set_timezone(name):
        return True
    if location:
        try:
            async with httpx.AsyncClient(timeout=6.0, transport=transport) as client:
                # Open-Meteo knows cities by name alone: "College Station", not "College Station, Texas"
                for place in (location, location.split(",")[0]):
                    r = await client.get("https://geocoding-api.open-meteo.com/v1/search",
                                         params={"name": place.strip(), "count": 1, "language": "en"})
                    r.raise_for_status()
                    found = (r.json().get("results") or [{}])[0].get("timezone")
                    if found and set_timezone(found):
                        log.info("Time zone: %s, from the location", found)
                        return True
        except (httpx.HTTPError, ValueError) as e:
            log.warning("Couldn't look up the time zone (%s)", type(e).__name__)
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
