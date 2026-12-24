"""What the user's agents are waiting for, and deciding it out loud.

An agent in Junto can stop and ask the user to approve something or answer a question. T2 shows it and the
user can settle it by voice. The voice model runs that conversation, but it reads text written by agents and web
pages, so it is never trusted to decide. A decision needs all of this, checked here:

  1. Franklin has said, in this conversation, which agent it is and what it wants.
  2. After hearing that, the user said so themselves: the words come from the transcript of T2's microphone.
  3. The words mean one thing. "Approve" with "don't", or a question, is asked again.
  4. With several requests waiting, the user named the one they mean.
  5. A high-risk request is approved in Junto, or after a second yes if the user turned that on.
"""
from __future__ import annotations

import re
import time
from dataclasses import dataclass

SAID_FOR_S = 180.0          # a request described longer ago than this is described again
MAX_WORDS = 14              # a decision is short; a long sentence is about something else

APPROVE = re.compile(r"\b(approved?|allow(ed)?|accept|confirm(ed)?|go ahead|do it|yes|yeah|yep|yup|sure|okay|ok|"
                     r"sounds good|that's fine|i'm sure|positive)\b")
DENY = re.compile(r"\b(deny|denied|reject|refuse|decline|disapprove|disallow|no|nope|nah|"
                  r"(don't|dont|do not) (approve|allow|accept|let|do))\b")
CLEAR_DENY = re.compile(r"\b(deny|denied|reject|refuse|decline|disapprove|disallow)\b")
# These settle nothing by themselves, but they stop a "yes" from counting
DOUBT = re.compile(r"\b(not|never|don't|dont|do not|stop|cancel|wait|hold on|isn't|can't|shouldn't|won't|wouldn't|unless|but)\b")
ASKING = re.compile(r"^(so |and |but |um |uh |franklin )*(should|what|what's|why|how|who|which|when|where|if|did|does|is|"
                    r"are|was|has|would|tell me|explain|read)\b")
ORDINALS = {"first": 0, "one": 0, "1": 0, "second": 1, "two": 1, "2": 1, "third": 2, "three": 2, "3": 2,
            "fourth": 3, "four": 3, "4": 3, "last": -1}


PLACE = re.compile(r"\b(?:the )?(first|second|third|fourth|last|(?:number|option) (?:one|two|three|four|[1-4]))\b")


def plain(text: str) -> str:
    return " ".join(re.sub(r"[^\w' ]+", " ", text.lower().replace("’", "'")).split())


def decision_in(words: str) -> str | None:
    """"approve" or "deny" when the user's words plainly say so, else None."""
    words = re.sub(r"^((hey|okay|ok|um|uh) )*franklin ", "", plain(words))
    if not words or len(words.split()) > MAX_WORDS or ASKING.search(words):
        return None
    yes, no, doubt = bool(APPROVE.search(words)), bool(DENY.search(words)), bool(DOUBT.search(words))
    if yes and not no and not doubt:
        return "approve"
    if no and not yes:
        return "deny"
    if CLEAR_DENY.search(words) and not re.search(r"\b(approve|allow|accept|confirm|yes|yeah|yep|go ahead|do it)", words):
        return "deny"           # "okay, deny it"
    return None


def speakable(text: str, limit: int = 220) -> str:
    text = " ".join(re.sub(r"[`*_#>|]+", " ", str(text)).split())
    return text if len(text) <= limit else text[: limit - 1].rsplit(" ", 1)[0] + ", and more"


@dataclass(frozen=True)
class Request:
    id: str
    kind: str                   # approval | question | error
    key: str                    # the agent's Junto handle
    agent: str
    room: str = ""
    what: str = ""              # what it wants to do, or asks, or what went wrong
    risk: str = "high"
    choices: tuple[str, ...] = ()

    @classmethod
    def from_junto(cls, item: dict) -> "Request | None":
        agent, payload = item.get("agent") or {}, item.get("payload") or {}
        handle = str(agent.get("handle") or "").strip().lstrip("@").lower()
        if not item.get("id") or not handle or item.get("kind") not in ("approval", "question", "error"):
            return None
        if item["kind"] == "approval":
            title = str(payload.get("title") or "").rstrip("?")
            what = f"{title}: {payload.get('summary') or ''}"
        else:
            what = str(payload.get("question") or payload.get("error") or "")
        room = item.get("room") or {}
        risk = payload.get("risk")
        return cls(id=str(item["id"]), kind=item["kind"], key=handle, agent=str(agent.get("name") or handle),
                   room=str(room.get("name") or "") if room.get("kind") != "dm" else "", what=speakable(what),
                   risk=risk if risk in ("low", "medium", "high") else "high",
                   choices=tuple(str(c)[:80] for c in payload.get("choices") or [] if str(c).strip())[:8])

    @property
    def needs_user(self) -> bool:
        return self.kind != "error"

    def described(self) -> str:
        where = f" in {self.room}" if self.room else ""
        if self.kind == "error":
            return f"{self.agent}{where} ran into a problem: \"{self.what}\""
        if self.kind == "question":
            options = f" Choices: {'; '.join(self.choices)}." if self.choices else ""
            return f"{self.agent}{where} asks: \"{self.what}\"{options}"
        risk = " This is high risk." if self.risk == "high" else ""
        return f"{self.agent}{where} wants approval. \"{self.what}\"{risk}"

    def named_in(self, words: str) -> bool:
        said = f" {plain(words)} "
        names = {plain(self.agent), plain(self.key)} | ({plain(self.room)} if self.room else set())
        first = plain(self.agent).split(" ")[0]
        if len(first) > 3:
            names.add(first)
        return any(name and f" {name} " in said for name in names)


@dataclass
class Said:
    """Something the user said, from the microphone's transcript."""
    text: str
    began: float                # when they started saying it
    clean: bool = True          # False: T2's own voice may be mixed in (they were talking over it)


class Decider:
    """One conversation's requests: what has been described to the user, and what they said after."""

    def __init__(self, clock=time.monotonic):
        self._clock = clock
        self._described: dict[str, float] = {}  # when Franklin started saying it out loud
        self._unsaid: set[str] = set()          # handed to the voice model, not said yet
        self._last: tuple[str, ...] = ()        # the ones described most recently
        self._asked_twice: set[str] = set()     # high-risk ones they said yes to once
        self._words: list[Said] = []

    def describe(self, requests: list[Request]) -> None:
        """These are about to be read to the user. What they said before that decides nothing."""
        ids = [request.id for request in requests]
        self._unsaid.update(ids)
        self._asked_twice.difference_update(ids)
        for id_ in ids:
            self._described.pop(id_, None)
        self._last = tuple(ids)

    def spoken(self) -> None:
        """Franklin has started talking."""
        now = self._clock()
        for id_ in self._unsaid:
            self._described[id_] = now
        self._unsaid.clear()

    def heard(self, text: str, began: float, clean: bool = True) -> None:
        """Transcripts arrive in pieces; pieces of one turn share when it began."""
        if self._words and self._words[-1].began == began:
            last = self._words[-1]
            last.text += text
            last.clean = last.clean and clean
        else:
            self._words.append(Said(text, began, clean))
            del self._words[:-20]

    def heard_lately(self, turns: int) -> list[Said]:
        return self._words[-turns:]

    def words_since(self, at: float) -> Said | None:
        """The latest thing the user started saying after that moment."""
        return next((said for said in reversed(self._words) if said.began > at and said.text.strip()), None)

    def waiting_for_words(self, requests: list[Request]) -> bool:
        """Something was described, and no reply to it has been transcribed yet."""
        said_at = [self._described[r.id] for r in requests if r.id in self._described]
        return bool(said_at) and self.words_since(max(said_at)) is None

    def fresh(self, request: Request) -> float | None:
        at = self._described.get(request.id)
        return at if at is not None and self._clock() - at < SAID_FOR_S else None

    def pick(self, waiting: list[Request], hint: str = "") -> tuple[Request | None, str]:
        """The request the user means, or None and what to say instead."""
        if not waiting:
            return None, "Nothing is waiting for the user any more: it was already handled, or it expired."
        if len(waiting) == 1:
            return waiting[0], ""
        since = max((self._described.get(r.id, 0.0) for r in waiting), default=0.0)
        said = self.words_since(since)
        named = [r for r in waiting if said is not None and said.clean and r.named_in(said.text)]
        if len(named) == 1:
            return named[0], ""
        # "The second one", in the order Franklin read them out
        place = PLACE.search(f" {plain(said.text)} ") if said is not None and said.clean else None
        if place and all(r.id in self._last for r in waiting):
            among = [r for id_ in self._last for r in (named or waiting) if r.id == id_]
            index = ORDINALS[place.group(1).split()[-1]]
            if index < len(among):
                return among[index], ""
        if len(self._last) == 1 and not named:
            only = next((r for r in waiting if r.id == self._last[0]), None)
            # The one Franklin just asked about, unless the model now means another
            if only is not None and (not hint or only.named_in(hint)):
                return only, ""
        self.describe(waiting)
        return None, ("More than one thing is waiting. Nothing was decided. Ask the user which one they mean, by agent name or first, second: "
                      + " ".join(f"({i}) {r.described()}" for i, r in enumerate(waiting, 1)))

    def _ask(self, request: Request, how: str) -> str:
        if request.id not in self._unsaid:
            self.describe([request])
        return f"Nothing was decided. Tell the user this first, then ask {how}: {request.described()}"

    def decide(self, request: Request, wanted: str, high_risk_ok: bool,
               meaning=decision_in) -> tuple[str | None, str]:
        """(decision, "") when the user has decided, else (None, what the model should do)."""
        if request.kind != "approval":
            return None, f"That isn't an approval. {request.described()}"
        at = self.fresh(request)
        if at is None:
            return None, self._ask(request, "\"approve or deny?\"")
        said = self.words_since(at)
        decision = meaning(said.text) if said is not None and said.clean else None
        if decision is None or decision != wanted:
            self._last = (request.id,)
            return None, (f"Nothing was decided: the user hasn't clearly said to {wanted} it. Ask them to say \"approve\" or "
                          f"\"deny\" for {request.agent}.")
        if decision == "approve" and request.risk == "high":
            if not high_risk_ok:
                return None, (f"Not approved: {request.agent}'s request is high risk, so it has to be approved in the Junto app. "
                              "Tell the user that. They can still deny it here.")
            if request.id not in self._asked_twice:
                self.describe([request])
                self._asked_twice.add(request.id)
                return None, f"Not approved yet: it's high risk. Ask the user once more if they're sure: {request.described()}"
        return decision, ""

    def answer(self, request: Request) -> tuple[str | None, str]:
        """The user's answer to an agent's question, in their own words."""
        if request.kind != "question":
            return None, f"That isn't a question. {request.described()}"
        at = self.fresh(request)
        if at is None:
            return None, self._ask(request, "for their answer")
        said = self.words_since(at)
        if said is None or not said.clean:
            return None, f"No answer was sent: ask the user again. {request.described()}"
        words = re.sub(r"^\W*((hey|okay|ok|um|uh)\W+)*franklin\W+", "", said.text.strip(), flags=re.IGNORECASE)
        return self._choice(request, words) or words, ""

    @staticmethod
    def _choice(request: Request, words: str) -> str | None:
        said = f" {plain(words)} "
        fits = [c for c in request.choices if f" {plain(c)} " in said]
        if len(fits) == 1:
            return fits[0]
        place = PLACE.search(said)
        if request.choices and place and len(said.split()) <= 6:
            index = ORDINALS[place.group(1).split()[-1]]
            if index < len(request.choices):
                return request.choices[index]
        return None

    def settled(self, request: Request) -> None:
        self._described.pop(request.id, None)
        self._asked_twice.discard(request.id)
