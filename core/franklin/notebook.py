"""The user's lists ("add milk to my shopping list") and routines ("when I say movie time, ...").

Each Core keeps them in a file, so they work without Junto. Whenever Junto can be reached the two are merged entry by
entry, and the later change wins: that way the Mac's Core, the one in the cloud and the Junto app all have the same.
Something taken out stays behind as a `gone` entry for a while, or another copy would bring it back.
"""

from __future__ import annotations

import json
import logging
import re
import time
import uuid
from pathlib import Path

from .schedule import ROUTINE, spoken_list

log = logging.getLogger("franklin.notebook")

MAX_ENTRIES = 400           # that aren't gone
MAX_TEXT = 200
MAX_STEPS = 1000
FORGET_GONE_MS = 60 * 24 * 3600 * 1000
FIELDS = ("id", "kind", "list", "text", "steps", "when", "done", "added", "at", "gone")
SHOPPING, TODO = "shopping", "to-do"
_SAME_LIST = {"grocery": SHOPPING, "groceries": SHOPPING, "shop": SHOPPING, "store": SHOPPING, "todo": TODO, "to do": TODO,
              "todos": TODO, "to dos": TODO, "to-dos": TODO, "task": TODO, "tasks": TODO, "chores": TODO}


def plain(text: str) -> str:
    """For comparing what was said with what's written: "The Eggs" and "eggs" are the same thing"""
    words = re.sub(r"[^\w\s]", " ", str(text).lower()).split()
    while len(words) > 1 and words[0] in ("the", "a", "an", "some", "my", "our"):
        words.pop(0)
    return " ".join(words)


def _singular(text: str) -> str:
    return re.sub(r"(?<=\w{2})(?:(?<=[sxz])es|(?<=[cs]h)es|(?<!s)s)$", "", text)


def list_name(said: str) -> str:
    name = re.sub(r"\s*\blists?$", "", " ".join(str(said).lower().split()).strip(" .'\"")).strip()
    name = re.sub(r"^(?:the|my|our|a)\s+", "", name)
    return _SAME_LIST.get(name, name)[:60] or SHOPPING


def _find(entries: list[dict], said: str) -> list[dict]:
    want = plain(said)
    if not want:
        return []
    for same in (lambda t: t == want, lambda t: _singular(t) == _singular(want),
                 lambda t: re.search(rf"\b{re.escape(_singular(want))}", t)):
        if found := [e for e in entries if same(plain(e["text"]))]:
            return found
    return []


class Notebook:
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
            log.warning("Couldn't read the saved lists (%s); starting with none, the old file stays as %s.bad", e, self.file.name)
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
            log.warning("Couldn't save the lists: %s", e)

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
                if entry["kind"] not in ("item", "routine") or not (entry.get("gone") or str(entry["text"]).strip()):
                    continue
            except (KeyError, TypeError, ValueError):
                continue
            if key not in self._entries or at > self._entries[key]["at"]:
                self._entries[key] = {"text": "", "list": "", **entry, "id": key, "at": at}
                news += 1
        if news and save:
            self._save()
        return news

    def _put(self, entry: dict, **changes) -> None:
        # (A clock that was set back must not make this look older than what it changes)
        entry = {**entry, **changes, "at": max(int(time.time() * 1000), int(entry.get("at", 0)) + 1)}
        self._entries[entry["id"]] = entry

    def _new(self, kind: str, **fields) -> None:
        # Later than all others, so several things added at once stay in the order they were said
        last = max((int(e.get("added", 0)) for e in self._entries.values()), default=0)
        self._put({"id": uuid.uuid4().hex, "kind": kind, "added": max(int(time.time() * 1000), last + 1), **fields})

    def _done_changing(self) -> None:
        self.changed = True
        self._save()

    def _live(self, kind: str) -> list[dict]:
        found = [e for e in self._entries.values() if e["kind"] == kind and not e.get("gone")]
        return sorted(found, key=lambda e: (e.get("added", 0), e["id"]))

    # ── Lists ────────────────────────────────────────────────────────────────

    def items(self, name: str, done: bool = False) -> list[dict]:
        return [e for e in self._live("item") if e.get("list") == name and bool(e.get("done")) == done]

    def list_names(self) -> list[str]:
        return list(dict.fromkeys(str(e.get("list")) for e in self._live("item") if not e.get("done")))

    def _which(self, said: str) -> str:
        """The list they mean: "party" is the "party supplies" list, if there's only one like it"""
        name = list_name(said) if said.strip() else SHOPPING
        names = self.list_names()
        like = [n for n in names if name in n]
        return like[0] if name not in names and len(like) == 1 else name

    def change_list(self, name: str = "", add=(), remove=(), check_off=(), clear: bool = False) -> str:
        name = self._which(name)
        wanted: list[str] = []
        for text in (" ".join(str(t).split())[:MAX_TEXT] for t in add or []):
            if plain(text) and _singular(plain(text)) not in {_singular(plain(t)) for t in wanted}:
                wanted.append(text)
        said: list[str] = []
        if clear:
            gone = self.items(name) + self.items(name, done=True)
            for entry in gone:
                self._put(entry, gone=True, text="")
            said.append(f"Your {name} list is empty now." if gone else f"Your {name} list was already empty.")
        for words, how in ((remove, {"gone": True, "text": ""}), (check_off, {"done": True})):
            took, missing = [], []
            for text in words or []:
                found = _find(self.items(name), str(text))
                # "remove milk" with oat milk and soy milk on it: which one is for the user to say
                if len(found) > 1 and len({plain(e["text"]) for e in found}) > 1:
                    said.append(f"NOT DONE for {text}: the list has {spoken_list([e['text'] for e in found])}. Ask which one.")
                    continue
                took += [e["text"] for e in found[:1]]
                missing += [] if found else [str(text)]
                for entry in found:
                    self._put(entry, **how)
            if took:
                said.append(f"{'Took' if 'gone' in how else 'Checked'} {spoken_list(took)} off your {name} list.")
            if missing:
                said.append(f"{spoken_list(missing)} {'is' if len(missing) == 1 else 'are'}n't on your {name} list.")
        if wanted:
            there = {_singular(plain(e["text"])) for e in self.items(name)}
            new = [t for t in wanted if _singular(plain(t)) not in there]
            have = [t for t in wanted if t not in new]
            room = MAX_ENTRIES - len(self._live("item"))
            for text in new[:max(0, room)]:
                self._new("item", list=name, text=text)
            if new[:max(0, room)]:
                said.append(f"Added {spoken_list(new[:room])} to your {name} list.")
            if len(new) > room:
                said.append(f"NOT ADDED: {spoken_list(new[max(0, room):])}. The lists are full.")
            if have:
                said.append(f"{spoken_list(have)} {'was' if len(have) == 1 else 'were'} already on it.")
        if not said:
            return f"What should I put on your {name} list?"
        self._done_changing()
        if remove or check_off:
            # In the same answer: asked separately, the voice model once made up what was left while it waited
            left = [e["text"] for e in self.items(name)]
            said.append("Nothing is left on it." if not left else f"Still on it: {spoken_list(left)}." if len(left) <= 8
                        else f"{len(left)} things are still on it.")
        return " ".join(said)

    def read_list(self, name: str = "") -> str:
        if not name.strip():
            names = self.list_names()
            if len(names) > 1:
                return "You have " + spoken_list([f"{len(self.items(n))} on your {n} list" for n in names]) + "."
            name = names[0] if names else SHOPPING
        name = self._which(name)
        items = [e["text"] for e in self.items(name)]
        if not items:
            return f"There's nothing on your {name} list."
        return f"On your {name} list: {spoken_list(items)}."

    # ── Routines ─────────────────────────────────────────────────────────────

    def routines(self) -> list[dict]:
        return self._live("routine")

    def find_routine(self, name: str) -> dict | None:
        want = re.sub(r"\s*\broutine$", "", plain(name))
        named = {plain(e["text"]): e for e in self.routines()}
        if want in named:
            return named[want]
        like = [e for text, e in named.items() if want and (want in text or text in want)]
        return like[0] if len(like) == 1 else None

    def save_routine(self, name: str, steps: str, when: str = "") -> str:
        """Its name as saved. A routine with that name already is changed."""
        name = routine_name(name)
        old = next((e for e in self.routines() if plain(e["text"]) == plain(name)), None)
        fields = {"text": old["text"] if old else name, "steps": steps.strip()[:MAX_STEPS], "when": when}
        if old:
            self._put(old, **fields)
        else:
            self._new("routine", list="", **fields)
        self._done_changing()
        return fields["text"]

    def delete_routine(self, entry: dict) -> None:
        self._put(entry, gone=True, text="", steps="")
        self._done_changing()

    def describe_routines(self) -> str:
        found = self.routines()
        if not found:
            return ("There are no routines yet. The user can make one by saying what to call it and what it should do, like "
                    "\"when I say good morning, tell me the weather and what's on my to-do list\".")
        return "Routines: " + " ".join(f"\"{e['text']}\"{' (' + e['when'] + ')' if e.get('when') else ''}: {e.get('steps', '')}."
                                       for e in found).replace("..", ".")


def routine_name(said: str) -> str:
    """Short enough to fit on T2 with what routine_label adds"""
    name = re.sub(r"\s*\broutine$", "", " ".join(said.split()).strip(" .\"'"), flags=re.IGNORECASE)
    return name.encode()[:60].decode(errors="ignore").strip()


NOTEBOOK = Notebook()       # this Core's, shared by every T2 on it; __main__ gives it a file


def routine_label(name: str) -> str:
    """How T2 keeps when a routine runs: as a reminder with this for its text"""
    return ROUTINE + name
