"""Changing the user's shared memory out loud ("remember that...", "forget that...", an evening check-in).

The memory is Junto's (its packages/hub/src/memory.ts). The voice model phrases what to save, but it also reads text
from agents and web pages, so a line is only saved when the user asked for it and it's made of their own words.
"""
from __future__ import annotations

import re

from .approvals import Decider, Request, decision_in, plain, speakable

ASKED_TO_SAVE = re.compile(r"\b(remember|memorize|save|note|write (that|this|it) down|don't forget|dont forget|keep in mind|"
                           r"(add|put) .+ (to|in|on) (my|your|the) (memory|goals?|preferences|projects|people|list)|for future reference|"
                           r"from now on|you should know|just so you know)\b")
ASKED_TO_FORGET = re.compile(r"\b(forget|delete|remove|erase|drop|clear|take .+ (off|out)|don't remember|stop remembering|isn't true|"
                             r"not true|no longer)\b")
COMMON = set("a about am an and are as at be been but by can did do does for from get got had has have he her his i i'm in into is it "
             "it's its me mine my of on one or our out she so some that that's the their them they this to up user user's users was "
             "we were what which who will with would you your likes wants prefers called named name".split())


def _content(text: str) -> list[str]:
    return [w for w in plain(text).replace("'s", "").split() if w not in COMMON]


def _same(a: str, b: str) -> bool:
    return a == b or (min(len(a), len(b)) >= 4 and (a.startswith(b[:-1]) or b.startswith(a[:-1])))


def in_their_words(line: str, said: str, share: float = 0.6) -> bool:
    """Whether most of what a line says was said by the user."""
    want, heard = _content(line), _content(said)
    return bool(want) and sum(any(_same(w, h) for h in heard) for w in want) >= share * len(want)


def said_lately(decider: Decider, turns: int) -> str:
    return " ".join(said.text for said in decider.heard_lately(turns) if said.clean)


def may_save(decider: Decider, line: str) -> bool:
    said = said_lately(decider, 3)
    return bool(ASKED_TO_SAVE.search(plain(said))) and in_their_words(line, said)


def may_forget(decider: Decider) -> bool:
    return bool(ASKED_TO_FORGET.search(plain(said_lately(decider, 2))))


def keep_or_not(words: str) -> str | None:
    """"approve" or "deny" for something another AI wants to add to the memory."""
    words = re.sub(r"\b(don't|dont|do not) (keep|save|add|remember)\b|\b(dismiss|skip|toss|drop|discard|leave) ?(it|that|this)?( out)?\b", "deny", plain(words))
    return decision_in(re.sub(r"\b(keep|save|add|remember)( it| that| this)?\b", "approve", words))


def suggestion_request(item: dict) -> Request:
    instead = f", instead of \"{speakable(item['replaces'])}\"" if item.get("replaces") else ""
    return Request(id=str(item["id"]), kind="approval", key="memory", agent=str(item.get("agent") or "An agent"),
                   what=f"\"{speakable(item['text'])}\"{instead}", risk="low")


CHECK_IN_ID = "check-in"


def goal_changes(goals: list[str], add: list, remove: list, decider: Decider) -> tuple[list[str], list[str], str]:
    """(lines to add, lines to take out, why nothing changes). New goals have to be the user's own words, too."""
    said = said_lately(decider, 20)
    new = [" ".join(str(line).split())[:300] for line in add or [] if str(line).strip()]
    unsaid = [line for line in new if not in_their_words(line, said, 0.5)]
    if unsaid:
        return [], [], f"Nothing was changed: the user didn't say \"{unsaid[0]}\". Use only what they told you, or ask them."
    gone = []
    for line in remove or []:
        fits = [goal for goal in goals if plain(goal) == plain(str(line))] or [goal for goal in goals if in_their_words(str(line), goal, 0.8)]
        if len(fits) != 1:
            return [], [], f"Nothing was changed: no single goal matches \"{line}\". Their goals: {'; '.join(goals) or 'none'}."
        gone.append(fits[0])
    if not new and not gone:
        return [], [], "There's nothing to change."
    return new, gone, ""


def goal_request(add: list[str], remove: list[str]) -> Request:
    parts = [f"add \"{line}\"" for line in add] + [f"take out \"{line}\"" for line in remove]
    return Request(id=CHECK_IN_ID, kind="approval", key="goals", agent="Goals", what="; ".join(parts), risk="low")
