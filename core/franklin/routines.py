"""The user's routines ("when I say movie time, ...").

Each Core keeps them in a file, so they work without Junto. Whenever Junto can be reached the two are merged one by one,
and the later change wins: that way the Mac's Core, the one in the cloud and the Junto app all have the same. A deleted
one stays behind as a `gone` entry for a while, or another copy would bring it back.
"""

from __future__ import annotations

import json
import logging
import re
import time
import uuid
from pathlib import Path

from .schedule import ROUTINE

log = logging.getLogger("franklin.routines")

MAX_STEPS = 1000
FORGET_GONE_MS = 60 * 24 * 3600 * 1000
FIELDS = ("id", "text", "steps", "when", "added", "at", "gone")


def plain(text: str) -> str:
    """For comparing what was said with what's written: "The movie time" and "Movie time" are the same"""
    words = re.sub(r"[^\w\s]", " ", str(text).lower()).split()
    while len(words) > 1 and words[0] in ("the", "a", "an", "some", "my", "our"):
        words.pop(0)
    return " ".join(words)


class Routines:
    def __init__(self, file: Path | None = None):
        self.file = file
        self._entries: dict[str, dict] = {}
        self.changed = False                    # something to tell Junto
        self._load()

    # ── Keeping and merging ──────────────────────────────────────────────────

    def use_file(self, file: Path) -> None:
        self.file = file
        self._load()

    def _load(self) -> None:
        if self.file is None:
            return
        try:
            self.merge(json.loads(self.file.read_text(encoding="utf-8")), save=False)
        except FileNotFoundError:
            pass
        except (OSError, ValueError) as e:
            log.warning("Couldn't read the saved routines (%s); starting with none, the old file stays as %s.bad", e, self.file.name)
            try:
                self.file.replace(self.file.with_name(self.file.name + ".bad"))
            except OSError:
                pass

    def _save(self) -> None:
        if self.file is None:
            return
        try:
            new = self.file.with_suffix(".new")
            new.touch(mode=0o600)
            new.write_text(json.dumps(self.entries(), ensure_ascii=False), encoding="utf-8")
            new.replace(self.file)
        except OSError as e:
            log.warning("Couldn't save the routines: %s", e)

    def entries(self) -> list[dict]:
        """All there is, to merge with another copy"""
        old = time.time() * 1000 - FORGET_GONE_MS
        self._entries = {k: e for k, e in self._entries.items() if not (e.get("gone") and e["at"] < old)}
        return list(self._entries.values())

    def merge(self, entries: object, save: bool = True) -> int:
        """Take over what's newer in another copy. How many changed."""
        news = 0
        for raw in entries if isinstance(entries, list) else []:
            try:
                entry = {k: raw[k] for k in FIELDS if k in raw}
                key, at = str(entry["id"]), int(entry["at"])
                if not (entry.get("gone") or str(entry["text"]).strip()):
                    continue
            except (KeyError, TypeError, ValueError):
                continue
            if key not in self._entries or at > self._entries[key]["at"]:
                self._entries[key] = {"text": "", **entry, "id": key, "at": at}
                news += 1
        if news and save:
            self._save()
        return news

    def _put(self, entry: dict, **changes) -> None:
        # (A clock that was set back must not make this look older than what it changes)
        entry = {**entry, **changes, "at": max(int(time.time() * 1000), int(entry.get("at", 0)) + 1)}
        self._entries[entry["id"]] = entry

    def _new(self, **fields) -> None:
        # Later than all others, so several added at once stay in order
        last = max((int(e.get("added", 0)) for e in self._entries.values()), default=0)
        self._put({"id": uuid.uuid4().hex, "added": max(int(time.time() * 1000), last + 1), **fields})

    def _done_changing(self) -> None:
        self.changed = True
        self._save()

    # ── Using them ───────────────────────────────────────────────────────────

    def all(self) -> list[dict]:
        return sorted((e for e in self._entries.values() if not e.get("gone")), key=lambda e: (e.get("added", 0), e["id"]))

    def find(self, name: str) -> dict | None:
        want = re.sub(r"\s*\broutine$", "", plain(name))
        named = {plain(e["text"]): e for e in self.all()}
        if want in named:
            return named[want]
        like = [e for text, e in named.items() if want and (want in text or text in want)]
        return like[0] if len(like) == 1 else None

    def save(self, name: str, steps: str, when: str = "") -> str:
        """Its name as saved. A routine with that name already is changed."""
        name = routine_name(name)
        old = next((e for e in self.all() if plain(e["text"]) == plain(name)), None)
        fields = {"text": old["text"] if old else name, "steps": steps.strip()[:MAX_STEPS], "when": when}
        if old:
            self._put(old, **fields)
        else:
            self._new(**fields)
        self._done_changing()
        return fields["text"]

    def delete(self, entry: dict) -> None:
        self._put(entry, gone=True, text="", steps="")
        self._done_changing()

    def describe(self) -> str:
        found = self.all()
        if not found:
            return ("There are no routines yet. The user can make one by saying what to call it and what it should do, like "
                    "\"when I say good morning, tell me the weather and what my agents finished\".")
        return "Routines: " + " ".join(f"\"{e['text']}\"{' (' + e['when'] + ')' if e.get('when') else ''}: {e.get('steps', '')}."
                                       for e in found).replace("..", ".")


def routine_name(said: str) -> str:
    """Short enough to fit on T2 with what routine_label adds"""
    name = re.sub(r"\s*\broutine$", "", " ".join(said.split()).strip(" .\"'"), flags=re.IGNORECASE)
    return name.encode()[:60].decode(errors="ignore").strip()


ROUTINES = Routines()       # this Core's, shared by every T2 on it; __main__ gives it a file


def routine_label(name: str) -> str:
    """How T2 keeps when a routine runs: as a reminder with this for its text"""
    return ROUTINE + name
