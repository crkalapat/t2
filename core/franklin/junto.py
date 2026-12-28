"""Hand a spoken request to an agent in Junto (for example the user's ChatGPT Dot) and wait for its reply.

Junto is the user's agent group chat. Core signs in to the local hub as a paired device, posts the
request into the agent's direct-message room as the user, and polls that room until the agent
answers. A ChatGPT Dot is woken by Junto's event push, but each turn still takes ~15-60 s.
"""

from __future__ import annotations

import asyncio
import dataclasses
import json
import logging
import os
import re
import time
import uuid
from pathlib import Path
from collections.abc import Awaitable, Callable, Iterator
from contextlib import contextmanager

import httpx
from websockets.asyncio.client import connect

from .approvals import Request, speakable
from .clock import local_now
from .config import JuntoCfg
from .routines import ROUTINES


class JuntoError(RuntimeError):
    pass


class JuntoAway(JuntoError):
    """Junto can't be reached, so the request never got there: its computer is asleep or off, or it's closed."""


class NotAtOutpost(JuntoError):
    """The outpost can't wake this agent (nothing was sent), so the request goes to Junto itself."""


class Kept(str):
    """What to tell the user about a request that waits for Junto's computer: no agent has it yet."""


class Told(str):
    """An answer the user has heard already, as it came in."""


class Awaited(str):
    """A late answer to something the user asked only minutes ago."""


@dataclasses.dataclass(eq=False)
class Hears:
    """Who hears what an agent says besides its answer. Agents talk like people: "Checking the chapters", then the
    answer, then one more thing. T2 took the first of those for the answer and hung up (2026-12-28)."""
    note: Callable[[str, bool], Awaitable[bool]] | None = None  # (text, it's only an "on it") -> the user has heard it
    more: Callable[[str], Awaitable[None]] | None = None        # said after its answer
    more_coming: bool = False                                   # the agent wasn't finished when it answered


log = logging.getLogger("franklin.junto")

# Agents that work for minutes: T2 hands them the task and they ping it (notify_t2) when done
CODING_KINDS = {"claude-code", "codex", "fx"}
# Agents in someone else's cloud that take a while to wake, or only look in now and then
SLOW_KINDS = {"claude", "duet", "grok-bot", "muse", "instinct"}
PATIENCE_S = 30.0         # wait this long for one of those before letting the user get on with things
CHAT_PATIENCE_S = 60.0    # and this long for the rest: Dot mostly takes 15-60 s, but minutes when it looks things up
REACH_FOR_S = 25.0        # Junto's Mac may have just woken up, with its link to this Core still coming back
HOLD_AFTER_S = 8.0        # the same when Core can keep the request and pass it on once that Mac is awake
HELD_POLL_S = 5.0
HELD_FOR_S = 12 * 3600.0  # a request older than this may no longer be wanted
HELD_LIMIT = 10
LATE_ANSWER_S = 6 * 3600.0
READ_LATE_S = 300.0       # a late answer to something asked this recently is read out, not just shown
NOTE_CHARS = 160          # something this short from an agent that's still busy may not be its answer yet...
NOTE_WAIT_S = 45.0        # ...so wait this long for the rest
MORE_FOR_S = 180.0        # after its answer, for what it says until it's finished
LATE_POLL_S = 3.0
RECENT_LIMIT = 40
STATUS_SETTLE_S = 1.5     # an agent that starts its next run this soon never looked finished
JUNTO_GONE_S = 90.0       # Junto unreachable this long: stop showing its agents as working


@dataclasses.dataclass(eq=False)
class Sent:
    """A request T2 passed on, for as long as "Franklin, stop" can still stop it"""
    key: str
    name: str
    coding: bool                    # it says itself when it's done; T2 waits for the answer of any other agent
    message_id: str
    room_id: str
    client: "JuntoClient"
    at: float
    late: "asyncio.Task | None" = None      # watching for an answer nobody waits for out loud anymore
    over: bool = False


Seconds = "float | None | Callable[[], float | None]"     # fixed, or asked again each time


def _plain(name: str) -> str:
    return re.sub(r"[^a-z0-9]", "", str(name).lower())


class JuntoClient:
    # T2's settings from Junto, shared by every client in this process and refreshed every 30 s;
    # the check-in is also how the Junto app knows Core is connected
    _t2: dict = {}
    _t2_task: "asyncio.Task | None" = None
    # Recent T2 ↔ agent conversations, pushed to Junto so its T2 tab can show what T2 has been doing
    _recent: list[dict] = []
    # The live client that forwards status and conversations to Junto (None when Junto is off/tests)
    _reporter: "JuntoClient | None" = None
    # Set by run_server: what Core is doing right now (voice mode, attached T2s)
    status_provider: Callable[[], dict] | None = None
    # Set by run_server: called when Junto's T2 settings change (e.g. light-strip assignments)
    on_settings: Callable[[], Awaitable[None]] | None = None
    _report_tasks: set = set()
    # Everything Junto's agents are waiting on the user for, or None while Junto can't say
    _waiting: "list[Request] | None" = None
    # The short version of the user's shared memory: for Franklin, and for the agent it asks itself
    memory: str = ""
    agent_memory: str = ""
    own_agent: str = ""                 # that agent's name; set by run_server
    # Set by run_server: tells the user (name, answer) once an agent they stopped waiting for has answered
    on_late_answer: Callable[[str, str], Awaitable[None]] | None = None
    # Set by run_server: (name, True) when T2 stops waiting out loud but the agent is still on it, (name, False)
    # when nobody is waiting for that answer any more
    on_answer_later: Callable[[str, bool], None] | None = None
    _late: set = set()
    sent: list[Sent] = []
    _routines_lock = asyncio.Lock()
    # Requests for agents while Junto is away, oldest first, and where they're kept through a restart (set by main)
    _held: list[dict] = []
    held_file: Path | None = None
    following = False                       # Junto's live events are coming in, so T2 sees agents finish
    _holder: "asyncio.Task | None" = None
    # By room: how many are waiting out loud, and the last reply they read, so a late one isn't told twice
    _waiting_in: dict[str, int] = {}
    _heard: dict[str, int] = {}
    # Set by run_server: called when that changes
    on_waiting: Callable[[], Awaitable[None]] | None = None

    def __init__(self, cfg: JuntoCfg, transport: httpx.AsyncBaseTransport | None = None,
                 poll_s: float = 0.5, settle_s: float = 2.0, is_outpost: bool = False):
        self.cfg = cfg
        self._is_outpost = is_outpost
        # Junto's always-on stand-in. It has the cloud agents' own chats and nothing else, and Junto copies
        # what's said there, so asking them that way works the same whether Junto's computer is awake or not
        self._outpost = (JuntoClient(dataclasses.replace(cfg, url=cfg.outpost_url, outpost_url=""), transport, poll_s,
                                     settle_s, is_outpost=True) if cfg.outpost_url and not is_outpost else None)
        self._asked: JuntoClient | None = None      # where the ask() in flight went
        self._transport = transport
        self._poll_s = poll_s
        self._settle_s = settle_s          # wait this long after a reply for any follow-up message
        self._room_id = ""
        self._agent_id = ""
        self._followup_in_flight = False
        if self.enabled and transport is None and not is_outpost:
            JuntoClient._reporter = self
            if JuntoClient._t2_task is None:
                try:
                    JuntoClient._t2_task = asyncio.get_running_loop().create_task(self._poll_t2())
                    self._load_held()
                except RuntimeError:
                    pass                         # No event loop yet: the next client starts it

    async def _refresh_settings_once(self) -> None:
        """Pull T2's settings from Junto and tell live sessions when anything changed."""
        async with self._client() as http:
            r = await http.get("/t2", params={"from": "core"})
            if r.status_code != 200:
                return
            data = r.json()
            changed = data != JuntoClient._t2
            if (data.get("default_agent") != JuntoClient._t2.get("default_agent")
                    or data.get("default_coding_agent") != JuntoClient._t2.get("default_coding_agent")):
                log.info("T2's default agents in Junto: %s / %s",
                         data.get("default_agent") or "Hermes",
                         data.get("default_coding_agent") or "fx")
            JuntoClient._t2 = data
            if changed and JuntoClient.on_settings is not None:
                try:
                    await JuntoClient.on_settings()
                except Exception as e:  # noqa: BLE001 - never break the poll loop
                    log.debug("Junto settings hook failed: %s", e)

    async def _poll_t2(self) -> None:
        while True:
            try:
                await self._refresh_settings_once()
                await self.refresh_memory()
                await self.report()
                await self.sync_routines()
            except Exception as e:  # noqa: BLE001 - Junto may be closed; keep the last answer
                log.debug("Junto T2 settings check failed: %s", e)
            await asyncio.sleep(30.0)

    @classmethod
    def _allowed_agents(cls) -> list[dict]:
        """The Junto agents T2 is allowed to talk to (agents_allowed is null/absent for all)."""
        agents = [a for a in cls._t2.get("agents", []) if isinstance(a, dict) and a.get("name")]
        allowed = cls._t2.get("agents_allowed")
        if isinstance(allowed, list):
            handles = {str(h).lower() for h in allowed}
            agents = [a for a in agents if str(a.get("handle", "")).lower() in handles]
        return agents

    def agent_names(self) -> list[str]:
        return [str(a.get("name")) for a in self._allowed_agents()]

    @classmethod
    def memory_files(cls) -> list[str]:
        """The categories of the user's memory, their own included. Empty while Junto hasn't said."""
        return [str(name) for name in cls._t2.get("memory_files") or []]

    def find_agent(self, name: str) -> dict | None:
        """The Junto agent the user named ("Claude Code", "codex", "fx"), or None."""
        want = re.sub(r"[^a-z0-9]", "", name.lower())
        if not want:
            return None
        # "Claude" is the agent called Claude when there is one, not Claude Code with the handle @claude; and that one
        # rather than Claude Duet, whose name only starts the same
        agents = self._allowed_agents()
        for field in ("name", "handle", "kind"):
            for a in agents:
                if _plain(a.get(field, "")) == want:
                    return a
        for a in agents:
            keys = {_plain(a.get(k, "")) for k in ("handle", "name", "kind")} - {""}
            if any(want.startswith(k) or k.startswith(want) for k in keys):
                return a
        return None

    def may_ask(self, handle: str) -> bool:
        """Whether Junto has this agent and the user lets T2 talk to it. Yes while Junto hasn't said."""
        if not JuntoClient._t2.get("agents"):
            return True
        return any(_plain(a.get("handle", "")) == _plain(handle) for a in self._allowed_agents())

    def personal_agent(self) -> str:
        """The personal agent (Dot) T2 can ask by name, or "" without one."""
        return self.cfg.agent_name if self.enabled and self.may_ask(self.cfg.agent_handle) else ""

    def default_agent(self) -> dict | None:
        """The Junto agent T2 sends general requests to, or None for Franklin's own agent."""
        handle = JuntoClient._t2.get("default_agent")
        if not handle:
            return None
        return next((a for a in self._allowed_agents() if a.get("handle") == handle), None)

    def default_coding_agent(self) -> dict | None:
        """The Junto coding agent T2 gives coding tasks and team requests to, or None for the fallback."""
        handle = JuntoClient._t2.get("default_coding_agent")
        if not handle:
            return None
        agent = next((a for a in self._allowed_agents() if a.get("handle") == handle), None)
        return agent if agent is not None and agent.get("kind") in CODING_KINDS else None

    def team_room(self) -> str:
        """The Junto room "ask the team …" goes to (set in Junto, else JUNTO_TEAM_ROOM)."""
        room = str(JuntoClient._t2.get("team_room") or "").strip()
        return room or os.environ.get("JUNTO_TEAM_ROOM", "T2 Demo").strip() or "T2 Demo"

    def team_coder(self) -> str:
        """The coding agent handle for team requests (set in Junto, else JUNTO_CODER, else fx)."""
        agent = self.default_coding_agent()
        usual = os.environ.get("JUNTO_CODER", "fx").strip().lstrip("@").lower() or "fx"
        if agent is None and not self.may_ask(usual):       # not in this Junto, or off limits for T2
            agent = next((a for a in self._allowed_agents() if a.get("kind") in CODING_KINDS), None)
        return str((agent or {}).get("handle") or "").strip().lstrip("@").lower() or usual

    def light_strips(self) -> list[dict]:
        """Agents assigned to sides of T2's ring: [{slot 0..3, handle, name, color}]."""
        raw = JuntoClient._t2.get("light_strips")
        if not isinstance(raw, list):
            return []
        slots: set[int] = set()
        handles: set[str] = set()
        strips: list[dict] = []
        for entry in raw:
            if not isinstance(entry, dict):
                continue
            slot = entry.get("slot")
            handle = str(entry.get("handle") or "").strip().lstrip("@").lower()
            if not isinstance(slot, int) or slot < 0 or slot > 3 or not handle or slot in slots or handle in handles:
                continue
            slots.add(slot)
            handles.add(handle)
            strips.append({
                "slot": slot,
                "handle": handle,
                "name": str(entry.get("name") or handle),
                "color": str(entry.get("color") or "#5B6472"),
            })
        return sorted(strips, key=lambda strip: int(strip["slot"]))

    def strip_slot_for(self, source: str) -> int | None:
        """The side of T2's ring assigned to an agent name or handle ("fx", "Claude Code"), if any."""
        want = re.sub(r"[^a-z0-9]", "", str(source).lower())
        if not want:
            return None
        partial: list[int] = []
        for strip in self.light_strips():
            keys = {re.sub(r"[^a-z0-9]", "", str(strip.get(k, "")).lower()) for k in ("handle", "name")}
            keys.discard("")
            if want in keys:
                return int(strip["slot"])
            if any(want.startswith(k) or k.startswith(want) for k in keys):
                partial.append(int(strip["slot"]))
        return partial[0] if len(partial) == 1 else None

    @classmethod
    def _find_known(cls, source: str) -> dict | None:
        """The Junto agent a report is from, by handle, name, or (when only one fits) kind."""
        want = _plain(source)
        agents = [a for a in cls._t2.get("agents") or [] if isinstance(a, dict) and a.get("handle")]
        agents += [s for s in cls._t2.get("light_strips") or [] if isinstance(s, dict) and s.get("handle")]
        if not want:
            return None
        for a in agents:
            if want in (_plain(a["handle"]), _plain(a.get("name", ""))):
                return a
        for fits in (lambda a: want == _plain(a.get("kind", "")),
                     lambda a: any(len(k) > 1 and (want.startswith(k) or (len(want) > 2 and k.startswith(want)))
                                   for k in (_plain(a["handle"]), _plain(a.get("name", ""))))):
            found = {str(a["handle"]).lower(): a for a in reversed(agents) if fits(a)}
            if len(found) == 1:
                return next(iter(found.values()))
        return None

    @classmethod
    def identify(cls, source: str) -> tuple[str, str]:
        """(key, spoken name) for an agent. Reports about one agent share a key, however it names
        itself: "Claude Code" from its hooks and "claude" from Junto."""
        agent = cls._find_known(source)
        if agent is None:
            return source.strip().lower() or "agent", source.strip() or "Your agent"
        handle = str(agent["handle"]).strip().lstrip("@").lower()
        return handle, str(agent.get("name") or handle)

    @classmethod
    def allows(cls, key: str) -> bool:
        """Whether T2 shows this Junto agent: the user lets T2 use it, or gave it a side."""
        handles = {str(a.get("handle", "")).lower() for a in cls._allowed_agents() + (cls._t2.get("light_strips") or [])}
        return key in handles

    @classmethod
    def knows(cls, source: str) -> bool:
        return cls._find_known(source) is not None

    # ── The memory the user shares with their agents ─────────────────────────

    async def refresh_memory(self) -> None:
        async with self._client() as http:
            for name, reader in (("memory", "t2"), ("agent_memory", self.own_agent.lower())):
                if reader:
                    r = await http.get("/memory/brief", params={"for": reader})
                    setattr(JuntoClient, name, str(r.json().get("text") or "") if r.status_code == 200 else "")

    async def _memory(self, method: str, path: str, **kwargs) -> dict:
        async with self._client() as http:
            r = await http.request(method, f"/memory{path}", **kwargs)
        if r.status_code == 404 and "error" not in r.text:
            raise JuntoError("Junto is running an older version; restart the Junto app to use memory")
        if r.status_code == 404 and r.json().get("error") == "Not found":
            raise JuntoError("Junto is running an older version; restart the Junto app to use memory")
        if r.status_code in (404, 409, 422):
            raise JuntoError(str(r.json().get("error") or "Junto couldn't save that"))
        r.raise_for_status()
        return r.json()

    async def recall(self, about: str) -> list[dict]:
        return list((await self._memory("GET", "/search", params={"q": about})).get("facts") or [])

    async def remember(self, file: str, text: str) -> None:
        await self._memory("POST", "/lines", json={"file": file, "text": text, "via": "voice"})
        await self.refresh_memory()

    async def forget(self, file: str, text: str) -> None:
        await self._memory("POST", "/lines/remove", json={"file": file, "text": text, "via": "voice"})
        await self.refresh_memory()

    async def memory_suggestions(self) -> list[dict]:
        return list((await self._memory("GET", "")).get("suggestions") or [])

    async def decide_suggestion(self, id_: str, keep: bool) -> None:
        await self._memory("POST", f"/suggestions/{id_}", json={"accept": keep})
        await self.refresh_memory()

    async def goals(self) -> list[str]:
        files = (await self._memory("GET", "")).get("files") or []
        return [line["text"] for f in files if f.get("name") == "goals.md" for line in f.get("lines") or []]

    # ── Requests waiting for the user ────────────────────────────────────────

    @classmethod
    def waiting(cls) -> list[Request]:
        """What agents T2 may talk to need from the user, oldest first."""
        return [request for request in cls._waiting or [] if cls.allows(request.key)]

    async def refresh_waiting(self) -> list[Request]:
        async with self._client() as http:
            r = await http.get("/attention")
        if r.status_code == 404:
            raise JuntoError("Junto is running an older version; restart the Junto app to answer agents by voice")
        r.raise_for_status()
        found = [request for item in r.json() if (request := Request.from_junto(item)) is not None]
        changed = found != JuntoClient._waiting
        JuntoClient._waiting = found
        if changed and JuntoClient.on_waiting is not None:
            await JuntoClient.on_waiting()
        return self.waiting()

    async def _keep_waiting_fresh(self, changed: asyncio.Event) -> None:
        while True:
            await changed.wait()
            await asyncio.sleep(0.15)           # one refresh for a burst of events
            changed.clear()
            try:
                await self.refresh_waiting()
            except Exception as e:  # noqa: BLE001 - the next event or reconnect tries again
                log.debug("Couldn't list what Junto's agents need: %s", e)

    async def settle(self, request: Request, body: dict) -> bool:
        """Decide a request by voice. False when it was already handled or has expired."""
        async with self._client() as http:
            r = await http.post(f"/attention/{request.id}/resolve", json={**body, "via": "voice"})
        if r.status_code == 404:
            return False
        if r.status_code == 403:
            raise JuntoError(str(r.json().get("error") or "Junto doesn't allow that by voice"))
        r.raise_for_status()
        return True

    @classmethod
    def high_risk_ok(cls) -> bool:
        return cls._t2.get("voice_high_risk") is True

    @classmethod
    def speaks_up(cls) -> bool:
        return cls._t2.get("announce_attention") is True

    async def everyone(self) -> list[str]:
        """What each agent T2 may talk to is doing, a short phrase each."""
        async with self._client() as http:
            r = await http.get("/agents")
            r.raise_for_status()
        needs = {request.key: request for request in self.waiting() if request.needs_user}
        out = []
        for a in r.json():
            key = str(a.get("handle", "")).lower()
            if not self.allows(key):
                continue
            state = {"online": "is free", "working": "is working", "blocked": "needs the user",
                     "error": "ran into a problem", "offline": "is offline"}.get(str(a.get("status")), "is offline")
            if key in needs:
                state = "needs the user"
            detail = speakable(a.get("status_detail") or "", 80) if state == "is working" else ""
            out.append(f"{a.get('name') or key} {state}" + (f" (\"{detail}\")" if detail else ""))
        return out

    async def post_to_room(self, room: str, message: str) -> str:
        """Post the user's message to a room they named; returns the room's name."""
        want = re.sub(r"\b(the|room|group|chat|channel)\b", " ", room.lower())
        want = _plain(want) or _plain(room)
        async with self._client() as http:
            r = await http.get("/rooms")
            r.raise_for_status()
            rooms = [x for x in r.json() if x.get("kind") == "group" and not x.get("archived_at")]

            def name_of(x: dict) -> str:
                return _plain(re.sub(r"\b(the|room|group|chat|channel)\b", " ", str(x.get("name", "")).lower())) or _plain(x.get("name", ""))

            found = [x for x in rooms if name_of(x) == want] or [
                x for x in rooms if want and (name_of(x).startswith(want) or want.startswith(name_of(x) or "?"))]
            if len(found) != 1:
                names = ", ".join(str(x.get("name")) for x in (found or rooms)[:8])
                raise JuntoError(f"{'More than one room fits' if found else 'No room is called that'}. Rooms: {names or 'none'}")
            r = await http.post(f"/rooms/{found[0]['id']}/messages", json={"body": message.strip()})
            r.raise_for_status()
        return str(found[0].get("name"))

    async def last_reply(self, agent: dict) -> str | None:
        """The newest message an agent wrote, in any room."""
        newest: dict | None = None
        async with self._client() as http:
            r = await http.get("/rooms")
            r.raise_for_status()
            rooms = [x for x in r.json() if not x.get("archived_at")
                     and any((m.get("agent") or {}).get("id") == agent.get("id") for m in x.get("members", []))]
            rooms.sort(key=lambda x: x.get("last_message_at") or 0, reverse=True)
            for room in rooms[:6]:
                r = await http.get(f"/rooms/{room['id']}/messages", params={"limit": 50})
                r.raise_for_status()
                for m in r.json():
                    if (m.get("sender_agent_id") == agent.get("id") and not m.get("streaming")
                            and m.get("kind", "text") in ("text", "message", None) and str(m.get("body", "")).strip()
                            and (newest is None or (m.get("created_at") or 0) > (newest.get("created_at") or 0))):
                        newest = m
        return str(newest["body"]).strip() if newest else None

    async def watch_agents(self, on_status: Callable[[dict, str], Awaitable[None]],
                           on_gone: Callable[[], Awaitable[None]]) -> None:
        """Follow Junto's live events and report when its agents start and finish work:
        on_status(agent, "started" | "done" | "failed" | "idle")."""
        url = re.sub(r"^http", "ws", self.cfg.url.rstrip("/")) + "/api/v1/ws"
        headers = {"Authorization": f"Bearer {self.cfg.token}"}
        lost_at: float | None = None
        wait = 5.0
        changed = asyncio.Event()
        keeper = asyncio.create_task(self._keep_waiting_fresh(changed))
        while True:
            settling: dict[str, asyncio.Task] = {}
            try:
                async with connect(url, additional_headers=headers, open_timeout=10, max_size=None) as ws:
                    log.info("Following Junto's agents")
                    JuntoClient.following = True
                    lost_at, wait = None, 5.0
                    changed.set()
                    try:
                        await self._catch_up(on_status)
                    except (httpx.HTTPError, ValueError) as e:
                        log.warning("Couldn't check what Junto's agents are doing: %s", e)
                    async for raw in ws:
                        await self._follow_status(raw, settling, on_status)
                        # A request that expires has no event of its own, but its agent's status changes
                        if json.loads(raw).get("t") in ("attention.new", "attention.resolved", "agent.status"):
                            changed.set()
            except asyncio.CancelledError:
                keeper.cancel()
                raise
            except Exception as e:  # noqa: BLE001 - Junto may be closed; keep trying
                log.debug("Junto live events unavailable: %s", e)
            finally:
                JuntoClient.following = False
                for task in settling.values():
                    task.cancel()
            now = time.monotonic()
            lost_at = lost_at if lost_at is not None else now
            if now - lost_at >= JUNTO_GONE_S:
                if JuntoClient._waiting:
                    JuntoClient._waiting = None
                    if JuntoClient.on_waiting is not None:
                        await JuntoClient.on_waiting()
                await on_gone()
            await asyncio.sleep(wait)
            wait = min(30.0, wait * 1.5)

    async def _catch_up(self, on_status: Callable[[dict, str], Awaitable[None]]) -> None:
        """What Junto's agents are doing now. Nothing says what changed while the link was down, and an agent that
        finished just then went on looking busy on T2 for good."""
        async with self._client() as http:
            r = await http.get("/agents")
            r.raise_for_status()
        for agent in r.json():
            status = agent.get("status")
            if status == "working":
                await on_status(agent, "started")
            elif status != "blocked":
                await on_status(agent, {"error": "failed", "offline": "idle"}.get(status, "done"))

    async def _follow_status(self, raw: str | bytes, settling: dict[str, asyncio.Task],
                             on_status: Callable[[dict, str], Awaitable[None]]) -> None:
        event = json.loads(raw)
        if not isinstance(event, dict) or event.get("t") != "agent.status":
            return
        agent_id, status = str(event.get("agentId") or ""), event.get("status")

        def find() -> dict | None:
            return next((a for a in JuntoClient._t2.get("agents") or [] if a.get("id") == agent_id), None)

        agent = find()
        if agent is None and status == "working":
            await self._refresh_settings_once()         # added since the last 30 s check
            agent = find()
        if agent is None:
            return
        pending = settling.pop(agent_id, None)
        if pending is not None:
            pending.cancel()
        if status == "working":
            await on_status(agent, "started")
        elif status in ("online", "error", "offline"):
            # "blocked" (it needs the user) is neither: the task is still open
            result = {"error": "failed", "offline": "idle"}.get(status, "done")
            detail = str(event.get("detail") or "")
            if status == "online" and (detail == "Stopped" or detail.startswith(("Hasn't seen", "May have missed"))):
                result = "idle"                         # the user cancelled it, or it never got to it

            async def settle() -> None:
                await asyncio.sleep(STATUS_SETTLE_S)
                settling.pop(agent_id, None)
                await on_status(agent, result)

            settling[agent_id] = asyncio.create_task(settle())

    @staticmethod
    def strip_rgb(color: str) -> tuple[int, int, int]:
        """#rrggbb to 0-255 channels, or a neutral grey when malformed."""
        match = re.fullmatch(r"#?([0-9a-fA-F]{6})", str(color).strip())
        if not match:
            return (91, 100, 114)
        value = int(match.group(1), 16)
        return ((value >> 16) & 255, (value >> 8) & 255, value & 255)

    @classmethod
    def record(cls, kind: str, *, request: str = "", reply: str = "",
               agent: dict | None = None, status: str = "done",
               room_id: str | None = None, message_id: str | None = None) -> dict:
        """Remember one T2 conversation and let the live client push it to Junto."""
        entry: dict = {
            "id": uuid.uuid4().hex[:12],
            "at": int(time.time() * 1000),
            "kind": kind,
            "request": " ".join(str(request).split())[:500],
            "reply": str(reply).strip()[:1000],
            "status": status,
        }
        if room_id:
            entry["room_id"] = str(room_id)[:80]
        if message_id:
            entry["message_id"] = str(message_id)[:80]
        if agent:
            entry["agent"] = {
                "name": str(agent.get("name", ""))[:80],
                "handle": str(agent.get("handle", ""))[:40],
            }
        cls._recent.append(entry)
        del cls._recent[:-RECENT_LIMIT]
        if cls._reporter is not None:
            cls._reporter._schedule_report()
        return entry

    @classmethod
    def saves_voice(cls) -> bool:
        return cls._t2.get("save_voice") is True

    @classmethod
    def record_voice(cls, exchanges: list[dict], at: int) -> None:
        """Remember a conversation with Franklin itself, if the user wants those kept."""
        if not exchanges or not cls.saves_voice():
            return
        cls.record("voice", request=exchanges[0]["you"], reply=exchanges[0]["t2"])
        cls._recent[-1].update(at=at, turns=exchanges)

    def _schedule_report(self) -> None:
        if not self.enabled or self._transport is not None:
            return
        try:
            task = asyncio.get_running_loop().create_task(self._report_safely())
        except RuntimeError:
            return
        JuntoClient._report_tasks.add(task)
        task.add_done_callback(JuntoClient._report_tasks.discard)

    async def _report_safely(self) -> None:
        try:
            await self.report()
        except Exception as e:  # noqa: BLE001 - Junto may be closed; the next poll retries
            log.debug("Junto status report failed: %s", e)

    async def report(self) -> None:
        """Send Core's live status and recent T2 conversations to the hub's T2 tab."""
        if not self.enabled:
            return
        status: dict = {}
        if JuntoClient.status_provider is not None:
            try:
                status = JuntoClient.status_provider() or {}
            except Exception:  # noqa: BLE001 - status is best-effort
                status = {}
        payload = {"status": status, "conversations": list(JuntoClient._recent[-RECENT_LIMIT:])}
        async with self._client() as http:
            r = await http.post("/t2/core", json=payload)
            r.raise_for_status()

    async def sync_routines(self) -> None:
        """Both sides end up with the later version of each routine (see routines.py)."""
        if not self.enabled:
            return
        async with JuntoClient._routines_lock:
            ROUTINES.changed = False
            try:
                async with self._client() as http:
                    r = await http.post("/t2/routines", json={"entries": ROUTINES.entries()})
                    if r.status_code == 404:        # a Junto from before it had this
                        return
                    r.raise_for_status()
                    if news := ROUTINES.merge(r.json().get("entries")):
                        log.info("Routines: %d change(s) from Junto", news)
            except BaseException:
                ROUTINES.changed = True
                raise

    async def routines_now(self, most_s: float = 1.5) -> None:
        """What the app or another Core changed a moment ago, if Junto answers quickly."""
        if not self.enabled or not JuntoClient.following:   # (nobody waits for a Junto that's asleep)
            return
        try:
            async with asyncio.timeout(most_s):
                await self.sync_routines()
        except (TimeoutError, httpx.HTTPError, ValueError) as e:
            log.debug("Routines not brought up to date: %s", e or type(e).__name__)

    async def ask_together(self, agent: dict, partner: dict, request: str) -> str:
        """Give one agent a task to work out with another, in the smallest group chat that has both. From its own chat
        an agent can't reach anyone (Codex tried for three minutes, 2026-12-27)."""
        lead, other = str(agent.get("name") or agent.get("handle")), str(partner.get("name") or partner.get("handle"))
        async with self._client() as http:
            r = await self._rooms(http)
            r.raise_for_status()
            both = {agent.get("id"), partner.get("id")}
            shared = [room for room in r.json() if room.get("kind") == "group" and not room.get("archived_at")
                      and both <= {(m.get("agent") or {}).get("id") for m in room.get("members", [])}]
            if not shared:
                raise JuntoError(f"{lead} and {other} don't share a group chat in Junto yet. Make one with both, then ask again.")
            room = min(shared, key=lambda room: len(room["members"]))
            body = (f"@{agent['handle']} {request.strip()}\n\n(Asked out loud through T2. {other} is in this chat, as "
                    f"\"{partner['handle']}\": mention it with an @ to bring it in. {self._when_done(lead)})")
            r = await http.post(f"/rooms/{room['id']}/messages", json={"body": body})
            r.raise_for_status()
            self._note_sent(agent, str(room["id"]), str(r.json().get("id") or ""), coding=True)
        done = f"{lead} is on it with {other}, in their group chat {room.get('name')}. T2 will ping when {lead} is done."
        self.record("agent", request=request, reply=done, agent=agent, status="handoff",
                    room_id=str(room["id"]), message_id=str(r.json().get("id") or ""))
        return done

    async def ask_agent_dm(self, agent: dict, request: str,
                           on_progress: Callable[[str, float], Awaitable[None]] | None = None,
                           hears: Hears | None = None) -> str:
        """Ask one agent in its direct-message room. A coding agent gets the task and pings T2
        itself when it's done; anyone else's reply is waited for and returned."""
        if self._outpost is not None and agent.get("kind") not in CODING_KINDS:
            try:
                return await self._outpost._ask_agent_dm(agent, request, on_progress, hears)
            except (JuntoAway, NotAtOutpost) as e:
                log.info("Not by way of the outpost: %s", e)
        try:
            return await self._ask_agent_dm(agent, request, on_progress, hears)
        except JuntoAway:
            return self._hold(agent, request)

    @staticmethod
    def _when_done(name: str) -> str:
        """How T2 hears that an agent is done. Junto says so by itself; asking the agent to do it as well went wrong
        when Codex's approval settings blocked the tool, and it then set out to repair that (2026-12-27)."""
        if JuntoClient.following:
            return ("T2 tells the user when you're done, so don't call notify_t2. Begin your last message with one or two "
                    "short sentences about the outcome that can be read aloud.")
        return (f"When you finish, call the notify_t2 tool once with one short spoken sentence about the outcome "
                f"(source \"{name}\", status \"failed\" if it didn't work).")

    @classmethod
    def _message(cls, agent: dict, request: str, asked: str = "") -> str:
        """What the agent gets to read."""
        name = agent.get("name") or agent.get("handle")
        if agent.get("kind") in CODING_KINDS:
            return f"{request.strip()}\n\n(Asked out loud through T2{asked}. {cls._when_done(str(name))})"
        return f"{request.strip()}\n\n(Asked out loud through T2{asked}; your reply will be read aloud, so keep it short and plain.)"

    # ── Requests for when Junto's computer is awake again ────────────────────

    @classmethod
    def held(cls) -> list[dict]:
        return [{"name": h["agent"]["name"], "request": h["request"]} for h in cls._held]

    def _note_sent(self, agent: dict, room_id: str, message_id: str, coding: bool = False) -> Sent:
        key, name = self.identify(str(agent.get("handle") or agent.get("name")))
        sent = Sent(key, str(agent.get("name") or name), coding, message_id, room_id, self, time.monotonic())
        JuntoClient.sent = [s for s in JuntoClient.sent if not s.over][-20:] + [sent]
        return sent

    @classmethod
    def drop_held(cls, key: str) -> bool:
        """The user doesn't want a request passed on anymore that still waits for Junto."""
        found = [h for h in cls._held if h["agent"]["handle"] == key]
        for held in found:
            cls._held.remove(held)
            held["entry"].update(reply="You stopped this before it was sent.", status="failed")
        if found:
            cls._save_held()
        return bool(found)

    @staticmethod
    async def stop_sent(sent: Sent) -> bool:
        """The user said stop. Junto stops the agents it runs itself. It can only tell the others (Dot, Claude)."""
        sent.over = True
        if sent.late is not None:
            sent.late.cancel()
            JuntoClient._answer_is_later(sent.key, False)
        async with sent.client._client() as http:
            r = await http.post(f"/messages/{sent.message_id}/stop")
            stopped = r.status_code == 200 and bool(r.json().get("stopped"))
            if not stopped and not sent.coding:
                r = await http.post(f"/rooms/{sent.room_id}/messages",
                                    json={"body": "Never mind, please stop working on that. No need to answer."})
                stopped = r.status_code < 300
        return stopped

    def _hold(self, agent: dict, request: str) -> Kept:
        """Keep a request that couldn't reach Junto, and pass it on when it can. Returns what to tell the user."""
        if JuntoClient.on_late_answer is None or len(JuntoClient._held) >= HELD_LIMIT:
            raise JuntoAway("Junto unreachable")
        name = str(agent.get("name") or agent.get("handle"))
        said = (f"{name} can't be reached yet, because the computer Junto runs on is asleep or offline. "
                f"T2 will pass this on by itself once that computer is awake, and say when {name} is done.")
        entry = self.record("agent", request=request, reply=said, agent=agent, status="handoff")
        JuntoClient._held.append({
            "agent": {"name": name, "handle": str(agent.get("handle", "")).lstrip("@").lower(), "kind": str(agent.get("kind", ""))},
            "request": request.strip(), "at": time.time(), "asked": f" at {local_now():%-I:%M %p on %A}, while Junto was out of reach",
            "entry": entry})
        log.info("Junto is out of reach: keeping the request for %s", name)
        self._save_held()
        self._start_holder()
        return Kept(said)

    def _start_holder(self) -> None:
        if JuntoClient._held and (JuntoClient._holder is None or JuntoClient._holder.done()):
            JuntoClient._holder = asyncio.get_running_loop().create_task(self._pass_on_held())

    @classmethod
    def _save_held(cls) -> None:
        if cls.held_file is None:
            return
        try:
            if not cls._held:
                cls.held_file.unlink(missing_ok=True)
                return
            new = cls.held_file.with_suffix(".new")
            new.touch(mode=0o600)
            new.write_text(json.dumps(cls._held), encoding="utf-8")
            new.replace(cls.held_file)
        except OSError as e:
            log.warning("Couldn't save the requests waiting for Junto: %s", e)

    def _load_held(self) -> None:
        if JuntoClient.held_file is None or JuntoClient._held:
            return
        try:
            JuntoClient._held = [h for h in json.loads(JuntoClient.held_file.read_text(encoding="utf-8"))
                                 if h["agent"]["handle"] and h["request"] and h["at"] and h["entry"]]
        except FileNotFoundError:
            return
        except (OSError, ValueError, KeyError, TypeError) as e:
            log.warning("Couldn't read the requests waiting for Junto: %s", e)
            return
        self._start_holder()

    async def _pass_on_held(self) -> None:
        while JuntoClient._held:
            await asyncio.sleep(HELD_POLL_S if self._transport is None else self._poll_s)
            held = JuntoClient._held[0]
            name, problem = held["agent"]["name"], ""
            try:
                if time.time() - held["at"] > HELD_FOR_S:
                    raise JuntoError("Junto was out of reach for too long")
                await self._pass_on(held)
            except httpx.TransportError:
                continue                        # still away
            except httpx.HTTPStatusError as e:
                if e.response.status_code >= 500:
                    continue
                problem = "Junto refused it"
            except JuntoError as e:
                problem = str(e)
            except Exception as e:  # noqa: BLE001 - one bad request mustn't keep the rest back
                log.warning("Passing on a request for %s failed: %r", name, e)
                problem = "Something went wrong"
            if held not in JuntoClient._held:
                continue                        # the user stopped it meanwhile
            JuntoClient._held.remove(held)
            self._save_held()
            if problem:
                log.warning("The request kept for %s was dropped: %s", name, problem)
                held["entry"].update(reply=problem, status="failed")
                if JuntoClient.on_late_answer is not None:
                    await JuntoClient.on_late_answer(name, f"Your request never reached {name}, so ask again if you still "
                                                           f"want it. {problem}. It was: {held['request']}")
            self._schedule_report()

    async def _pass_on(self, held: dict) -> None:
        handle, body = held["agent"]["handle"], self._message(held["agent"], held["request"], held["asked"])
        async with self._client() as http:
            r = await http.get("/rooms")
            r.raise_for_status()
            found = [(room, m["agent"]) for room in r.json() if room.get("kind") == "dm" and not room.get("archived_at")
                     for m in room.get("members", []) if str((m.get("agent") or {}).get("handle", "")).lower() == handle]
            if not found:
                raise JuntoError(f"No direct-message room with @{handle} in Junto")
            room, agent = found[0]
            posted = None
            if held.get("tried"):               # it may have got there just before the link was lost
                r = await http.get(f"/rooms/{room['id']}/messages", params={"limit": 100})
                r.raise_for_status()
                posted = next((m for m in r.json() if m.get("body") == body), None)
            if posted is None:
                held["tried"] = True
                self._save_held()
                r = await http.post(f"/rooms/{room['id']}/messages", json={"body": body})
                r.raise_for_status()
                posted = r.json()
        name, entry = held["agent"]["name"], held["entry"]
        log.info("Junto is back: passed on the request for %s", name)
        entry.update(room_id=str(room["id"])[:80], message_id=str(posted.get("id") or "")[:80],
                     reply=self._still_working(name))
        if entry not in JuntoClient._recent:                    # Core restarted meanwhile
            JuntoClient._recent.append(entry)
        if held["agent"]["kind"] not in CODING_KINDS:           # (those tell T2 themselves)
            self._answer_later({**held["agent"], "id": agent["id"]}, str(room["id"]), int(posted["seq"]), handle, entry)

    async def _ask_agent_dm(self, agent: dict, request: str,
                            on_progress: Callable[[str, float], Awaitable[None]] | None = None,
                            hears: Hears | None = None) -> str:
        handle = str(agent.get("handle", "")).lower()
        coding = agent.get("kind") in CODING_KINDS
        async with self._client() as http:
            r = await self._rooms(http, on_progress, can_keep=True)
            r.raise_for_status()
            room = next((x for x in r.json() if x.get("kind") == "dm" and not x.get("archived_at")
                         and any(str((m.get("agent") or {}).get("handle", "")).lower() == handle
                                 for m in x.get("members", []))), None)
            if room is None:
                raise (NotAtOutpost if self._is_outpost else JuntoError)(f"No direct-message room with @{handle} in Junto")
            await self._check_outpost(http, str(agent.get("id", "")))
            body = self._message(agent, request)
            # An agent T2 can't wait for: it isn't looking at Junto, and nothing can wake it
            later = JuntoClient.on_late_answer is not None and agent.get("kind") in SLOW_KINDS
            patience = PATIENCE_S if later else self._patience()
            looking = not later or await self._will_look_soon(http, str(agent.get("id", "")))
            r = await http.post(f"/rooms/{room['id']}/messages", json={"body": body})
            r.raise_for_status()
            posted = r.json()
            room_id, message_id = str(room["id"]), str(posted.get("id") or "")
            sent = self._note_sent(agent, room_id, message_id, coding)
            if coding:
                done = f"{agent.get('name', handle)} is on it and will ping T2 when it's done."
                self.record("agent", request=request, reply=done, agent=agent, status="handoff",
                            room_id=room_id, message_id=message_id)
                return done
            try:
                answer = None
                if looking:
                    answer = await self._wait_reply(http, room["id"], agent["id"], int(posted["seq"]), handle, on_progress,
                                                    patience_s=patience, hears=hears)
                if answer is None:
                    name = str(agent.get("name", handle))
                    said = (self._still_working(name) if looking else
                            f"{name} isn't looking at Junto right now. The message is waiting for it, and T2 will let you know when it answers.")
                    entry = self.record("agent", request=request, reply=said, agent=agent, status="handoff",
                                        room_id=room_id, message_id=message_id)
                    self._answer_later(agent, room_id, int(posted["seq"]), handle, entry, sent)
                    return said
            except Exception as e:
                sent.over = True
                self.record("agent", request=request, reply=str(e), agent=agent, status="failed",
                            room_id=room_id, message_id=message_id)
                raise
            sent.over = True
            self.record("agent", request=request, reply=answer, agent=agent, status="done",
                        room_id=room_id, message_id=message_id)
            return answer

    async def _check_outpost(self, http: httpx.AsyncClient, agent_id: str) -> None:
        """Only an agent that signed in at the outpost, and that it can wake, is asked there."""
        if not self._is_outpost:
            return
        try:
            r = await http.get(f"/agents/{agent_id}/chatgpt")
            r.raise_for_status()
            there = r.json()
        except (httpx.HTTPError, ValueError) as e:
            raise NotAtOutpost(f"couldn't check for the agent ({type(e).__name__})") from e
        if not there.get("connected") or there.get("reach") not in ("now", "wake"):
            raise NotAtOutpost("the agent isn't connected there")

    async def _will_look_soon(self, http: httpx.AsyncClient, agent_id: str) -> bool:
        """Is it listening in Junto, or can Junto wake it?"""
        try:
            r = await http.get(f"/agents/{agent_id}/chatgpt")
            return r.status_code != 200 or r.json().get("reach") != "later"
        except (httpx.HTTPError, ValueError):
            return True

    @staticmethod
    def _patience() -> float | None:
        """How long to wait out loud, when T2 can tell the user about an answer that comes later."""
        return CHAT_PATIENCE_S if JuntoClient.on_late_answer is not None else None

    @staticmethod
    def _still_working(name: str) -> str:
        return f"{name} hasn't answered yet; it's still working on it. T2 will let you know when it does."

    async def _rooms(self, http: httpx.AsyncClient,
                     on_progress: Callable[[str, float], Awaitable[None]] | None = None,
                     can_keep: bool = False) -> httpx.Response:
        """Junto's chats: the first thing every request needs, so this is where a lost link shows up."""
        give_up = time.monotonic() + (0.0 if self._is_outpost else HOLD_AFTER_S if can_keep and JuntoClient.on_late_answer is not None else REACH_FOR_S)
        while True:
            try:
                r = await http.get("/rooms", timeout=httpx.Timeout(10.0, connect=4.0))
                if self._is_outpost and r.status_code != 200:
                    raise NotAtOutpost(f"it answered {r.status_code}")
                return r
            except httpx.TransportError as e:
                if time.monotonic() >= give_up:
                    raise JuntoAway("Junto unreachable") from e
            if on_progress is not None:
                await on_progress("Reaching Junto", 0.12)
            await asyncio.sleep(self._poll_s)

    def _answer_later(self, agent: dict, room_id: str, after: int, handle: str, entry: dict, sent: Sent | None = None) -> None:
        """Keep watching for the answer after T2 stopped waiting out loud, and tell the user when it comes."""
        async def more(text: str) -> None:
            if JuntoClient.on_late_answer is not None:
                await JuntoClient.on_late_answer(str(agent.get("name", handle)), aloud(text))

        def aloud(text: str) -> str:
            return Awaited(text) if sent is not None and time.monotonic() - sent.at < READ_LATE_S else text

        async def watch() -> None:
            try:
                async with self._client() as http:
                    answer = await self._wait_reply(http, room_id, agent["id"], after, handle, None, hears=Hears(more=more),
                                                    patience_s=LATE_ANSWER_S, aloud=False, poll_s=max(self._poll_s, LATE_POLL_S if self._transport is None else 0))
            except Exception as e:  # noqa: BLE001 - Junto closed: the answer is in its chat anyway
                log.info("Stopped watching for %s's answer: %s", handle, e)
                answer = None
            if sent is not None:
                sent.over = True
            if answer is None or JuntoClient.on_late_answer is None:
                self._answer_is_later(str(agent.get("name", handle)), False)
                return
            entry.update(reply=answer.strip()[:1000], status="done")
            if entry not in JuntoClient._recent:
                JuntoClient._recent.append(entry)
            self._schedule_report()
            await JuntoClient.on_late_answer(str(agent.get("name", handle)), aloud(answer))

        self._answer_is_later(str(agent.get("name", handle)), True)
        task = asyncio.get_running_loop().create_task(watch())
        if sent is not None:
            sent.late = task
        JuntoClient._late.add(task)
        task.add_done_callback(JuntoClient._late.discard)

    @staticmethod
    def _answer_is_later(name: str, later: bool) -> None:
        if JuntoClient.on_answer_later is not None:
            JuntoClient.on_answer_later(name, later)

    @property
    def enabled(self) -> bool:
        return bool(self.cfg.url and self.cfg.token)

    def _client(self) -> httpx.AsyncClient:
        return httpx.AsyncClient(
            base_url=self.cfg.url.rstrip("/") + "/api/v1",
            headers={"Authorization": f"Bearer {self.cfg.token}"},
            timeout=10.0,
            transport=self._transport,
        )

    async def _find_room(self, http: httpx.AsyncClient,
                         on_progress: Callable[[str, float], Awaitable[None]] | None = None,
                         can_keep: bool = False) -> None:
        """Looked up every time: the user may have disconnected it in Junto and connected it again since."""
        r = await self._rooms(http, on_progress, can_keep)
        if r.status_code == 401:
            raise JuntoError("Junto rejected Core's device token")
        r.raise_for_status()
        handle = self.cfg.agent_handle.lstrip("@").lower()
        for room in r.json():
            if room.get("kind") != "dm" or room.get("archived_at"):
                continue
            for member in room.get("members", []):
                agent = member.get("agent") or {}
                if str(agent.get("handle", "")).lower() == handle:
                    await self._check_outpost(http, str(agent["id"]))
                    self._room_id, self._agent_id = room["id"], agent["id"]
                    return
        raise (NotAtOutpost if self._is_outpost else JuntoError)(f"No direct-message room with @{handle} in Junto")

    async def tell(self, text: str) -> None:
        """Post a follow-up (e.g. a correction) without waiting: an ask() already in flight
        picks up the agent's answer to both."""
        if self._asked is not None and self._asked is not self:
            return await self._asked.tell(text)
        async with self._client() as http:
            await self._find_room(http)
            r = await http.post(f"/rooms/{self._room_id}/messages", json={"body": text.strip()})
            r.raise_for_status()
            # A reply to this correction may arrive long after the original answer's normal settle
            # window. Keep the existing ask() polling until its configured deadline so the answer
            # still has exactly one reader instead of being orphaned.
            self._followup_in_flight = True

    async def ask(self, request: str,
                  on_progress: Callable[[str, float], Awaitable[None]] | None = None,
                  settle_s: float | None = None, hears: Hears | None = None) -> str:
        """Post the request and return the agent's reply text (several messages are joined).

        ``settle_s`` optionally overrides the quiet period after the latest reply. Callers which
        accept delayed corrections can keep this request open longer without changing global state.
        """
        if self._outpost is not None:
            self._asked = self._outpost
            try:
                return await self._outpost._ask(request, on_progress, settle_s, hears)
            except (JuntoAway, NotAtOutpost) as e:
                log.info("Not by way of the outpost: %s", e)
            finally:
                self._asked = None
        try:
            return await self._ask(request, on_progress, settle_s, hears)
        except JuntoAway:
            return self._hold({"name": self.cfg.agent_name, "handle": self.cfg.agent_handle}, request)

    async def _ask(self, request: str, on_progress: Callable[[str, float], Awaitable[None]] | None,
                   settle_s: float | None, hears: Hears | None = None) -> str:
        self._followup_in_flight = False
        async with self._client() as http:
            await self._find_room(http, on_progress, can_keep=True)
            r = await http.post(f"/rooms/{self._room_id}/messages", json={"body": self._message({}, request)})
            r.raise_for_status()
            posted = r.json()
            after = int(posted["seq"])
            room_id, message_id = str(self._room_id), str(posted.get("id") or "")

            agent = {"id": self._agent_id, "name": self.cfg.agent_name, "handle": self.cfg.agent_handle}
            sent = self._note_sent(agent, room_id, message_id)
            try:
                # With a correction on its way too, the answer to both can take the whole while
                answer = await self._wait_reply(
                    http, room_id, self._agent_id, after, self.cfg.agent_handle, on_progress,
                    patience_s=lambda: self.cfg.timeout_s if self._followup_in_flight else self._patience(),
                    settle_s=lambda: self.cfg.timeout_s if self._followup_in_flight else settle_s, hears=hears)
                if answer is None and self._patience() is None:
                    raise JuntoError(f"@{self.cfg.agent_handle} didn't answer within {self.cfg.timeout_s:.0f} s")
            except Exception as e:
                sent.over = True
                self.record("agent", request=request, reply=str(e), agent=agent, status="failed",
                            room_id=room_id, message_id=message_id)
                raise
            finally:
                self._followup_in_flight = False
            if answer is None:
                said = self._still_working(self.cfg.agent_name)
                entry = self.record("agent", request=request, reply=said, agent=agent, status="handoff",
                                    room_id=room_id, message_id=message_id)
                self._answer_later(agent, room_id, after, self.cfg.agent_handle, entry, sent)
                return said
            sent.over = True
            self.record("agent", request=request, reply=answer, agent=agent, status="done", room_id=room_id, message_id=message_id)
            return answer

    def _chat(self, room_id: str) -> str:
        """The same chat numbers its messages differently at the outpost."""
        return f"outpost {room_id}" if self._is_outpost else room_id

    @contextmanager
    def _waiting_aloud(self, room_id: str) -> Iterator[Callable[[int], None]]:
        """While T2 waits for an answer in this chat, that's who gets it, not someone watching for a late one."""
        waiting, heard = JuntoClient._waiting_in, JuntoClient._heard
        room_id = self._chat(room_id)
        waiting[room_id] = waiting.get(room_id, 0) + 1
        try:
            yield lambda seq: heard.update({room_id: max(seq, heard.get(room_id, 0))})
        finally:
            waiting[room_id] -= 1
            if not waiting[room_id]:
                del waiting[room_id]

    async def _wait_reply(self, http: httpx.AsyncClient, room_id: str, agent_id: str, after: int,
                          handle: str,
                          on_progress: Callable[[str, float], Awaitable[None]] | None,
                          patience_s: Seconds = None, poll_s: float | None = None,
                          aloud: bool = True, settle_s: Seconds = None, hears: Hears | None = None) -> str | None:
        """The agent's reply. With ``patience_s``, None when it hasn't answered by then."""
        if aloud:
            with self._waiting_aloud(room_id) as heard:
                return await self._watch_replies(http, room_id, agent_id, after, handle, on_progress, patience_s, poll_s, heard, settle_s, hears)
        return await self._watch_replies(http, room_id, agent_id, after, handle, on_progress, patience_s, poll_s, None, settle_s, hears)

    @staticmethod
    def _spoken(message: dict) -> str:
        """A reply as T2 says it: one with a picture says there's one to look at."""
        body = str(message.get("body") or "").strip()
        pictures = sum(str(f.get("mime", "")).startswith("image/") for f in message.get("attachments") or [])
        if not pictures:
            return body
        there = f"There {'is a picture' if pictures == 1 else f'are {pictures} pictures'} in Junto."
        return f"{body}\n\n{there}" if body else there

    async def _watch_replies(self, http: httpx.AsyncClient, room_id: str, agent_id: str, after: int, handle: str,
                             on_progress: Callable[[str, float], Awaitable[None]] | None,
                             patience_s: Seconds, poll_s: float | None,
                             heard: Callable[[int], None] | None, settle_s: Seconds = None,
                             hears: Hears | None = None) -> str | None:
        hears = hears or Hears()
        started = reached = time.monotonic()
        replies: dict[int, str] = {}
        told: dict[int, str] = {}               # heard by the user already, while the agent went on
        acks: set[int] = set()
        busy: bool | None = None
        last_new = 0.0
        got_it = ""                             # the agent's "on it" line, which isn't its answer
        while True:
            await asyncio.sleep(self._poll_s if poll_s is None else poll_s)
            now = time.monotonic()
            if told and not replies and now - started > NOTE_WAIT_S:
                break                           # that was its answer, and it forgot to say it's done
            patience = patience_s() if callable(patience_s) else patience_s
            if now - started > (self.cfg.timeout_s if patience is None else patience):
                if replies:
                    break
                if patience is not None:
                    return None
                raise JuntoError(f"@{handle} didn't answer within {self.cfg.timeout_s:.0f} s")
            if heard is None:
                if JuntoClient._waiting_in.get(self._chat(room_id)):
                    replies.clear()
                    continue                    # the user asked again and is waiting: that reads it out
                after = max(after, JuntoClient._heard.get(self._chat(room_id), 0))
            if on_progress is not None:
                await on_progress(f"{handle}: {got_it}" if got_it else f"Waiting for {handle}",
                                  min(0.9, 0.15 + (now - started) / 90.0))
            try:
                # Plenty, so other agents' messages in a busy room can't push the reply out of sight
                r = await http.get(f"/rooms/{room_id}/messages", params={"limit": 100 if heard is not None else 20})
                r.raise_for_status()
                reached = now
            except httpx.HTTPStatusError as e:
                if e.response.status_code < 500:
                    raise                       # the chat is gone, or Core isn't welcome any more
                continue
            except httpx.TransportError as e:
                # The message is in Junto already, so a link that drops for a moment changes nothing. For a late
                # answer nobody is waiting: Junto's Mac may be asleep, and the answer is there when it's back.
                if heard is None or time.monotonic() - reached < REACH_FOR_S:
                    continue
                if patience is not None:
                    return None
                raise JuntoError("Junto unreachable") from e
            for m in r.json():
                seq = int(m.get("seq", 0))
                if (seq <= after or m.get("sender_type") != "agent" or m.get("sender_agent_id") != agent_id
                        or m.get("streaming") or not self._spoken(m) or seq in replies or seq in told or seq in acks):
                    continue
                if (m.get("meta") or {}).get("ack") is True:
                    acks.add(seq)
                    got_it = speakable(self._spoken(m), 120)
                    if hears.note is not None and await hears.note(got_it, True):
                        started = time.monotonic()      # they know it's on it, so they can wait a little longer
                    continue
                replies[seq] = self._spoken(m)
                last_new = now
            if not replies and not told:
                continue
            settle = settle_s() if callable(settle_s) else settle_s
            busy = await self._still_busy(http, room_id, agent_id)
            if busy is False and not self._followup_in_flight:
                break                           # finished, so there's nothing more to wait for
            if not replies or now - last_new < (self._settle_s if settle is None else max(0.0, settle)):
                continue
            so_far = "\n\n".join(replies[k] for k in sorted(replies))
            if not busy or len(so_far) > NOTE_CHARS or now - last_new >= NOTE_WAIT_S or self._followup_in_flight:
                break
            if hears.note is not None and await hears.note(so_far, False):
                told.update(replies)
                replies.clear()
                started = time.monotonic()
                if heard is not None:
                    heard(max(told))
        last = max([*replies, *told])
        if heard is not None:
            heard(last)
            self._answer_is_later(handle, False)
        if hears.more is not None and busy:
            hears.more_coming = True
            self._listen_on(room_id, agent_id, last, handle, hears.more)
        if not replies:
            return Told("\n\n".join(told[k] for k in sorted(told)))
        return "\n\n".join(replies[k] for k in sorted(replies))

    async def _still_busy(self, http: httpx.AsyncClient, room_id: str, agent_id: str) -> bool | None:
        """Whether the agent is still working on something in this chat, or None if Junto can't say."""
        try:
            r = await http.get(f"/agents/{agent_id}")
            r.raise_for_status()
            runs = r.json()["recent_runs"]
            return any(run["room_id"] == room_id and run["ended_at"] is None for run in runs)
        except (httpx.HTTPError, ValueError, KeyError, TypeError):
            return None

    def _listen_on(self, room_id: str, agent_id: str, after: int, handle: str, more: Callable[[str], Awaitable[None]]) -> None:
        """Pass on what an agent still says after its answer, until it's finished."""
        async def listen() -> None:
            last, until, busy = after, time.monotonic() + MORE_FOR_S, True
            chat = self._chat(room_id)
            async with self._client() as http:
                while busy and time.monotonic() < until:
                    await asyncio.sleep(self._poll_s)
                    if JuntoClient._waiting_in.get(chat):
                        return                  # the user asked it something else: that reads out what comes
                    try:
                        busy = await self._still_busy(http, room_id, agent_id) is not False     # (before looking, to miss nothing)
                        r = await http.get(f"/rooms/{room_id}/messages", params={"limit": 20})
                        r.raise_for_status()
                        found = r.json()
                    except (httpx.HTTPError, ValueError):
                        busy = True
                        continue
                    new = {int(m["seq"]): self._spoken(m) for m in found
                           if int(m.get("seq", 0)) > last and m.get("sender_agent_id") == agent_id and not m.get("streaming")
                           and (m.get("meta") or {}).get("ack") is not True and self._spoken(m)}
                    if new:
                        last = max(new)
                        JuntoClient._heard[chat] = max(last, JuntoClient._heard.get(chat, 0))
                        log.info("%s said more after its answer (%d messages)", handle, len(new))
                        await more("\n\n".join(new[k] for k in sorted(new)))

        task = asyncio.get_running_loop().create_task(listen())
        JuntoClient._late.add(task)
        task.add_done_callback(JuntoClient._late.discard)

    async def ask_team(self, coding_request: str, dot_request: str,
                       on_progress: Callable[[str, float], Awaitable[None]] | None = None,
                       hears: Hears | None = None) -> str:
        """One request for the team: the coding agent gets the code task and pings T2 itself when
        it's done; Dot's answer is waited for and returned. Work for both goes to the Junto team room
        when they're both in it. Work for one goes to its own chat, where the rest of the team
        doesn't have to read it."""
        room_name = self.team_room()
        coder = self.team_coder()
        dot = self.cfg.agent_handle.lstrip("@").lower()
        for handle, wanted in ((coder, coding_request), (dot, dot_request)):
            if wanted and not self.may_ask(handle):
                raise JuntoError(f"T2 can't ask @{handle}: it isn't in Junto, or it's turned off for T2 there")
        combined = " — ".join(part for part in (coding_request.strip(), dot_request.strip()) if part)
        async with self._client() as http:
            r = await self._rooms(http, on_progress)
            if r.status_code == 401:
                raise JuntoError("Junto rejected Core's device token")
            r.raise_for_status()
            rooms = r.json()

            def find_dm(handle: str) -> dict | None:
                return next((x for x in rooms if x.get("kind") == "dm" and not x.get("archived_at")
                             and any(str((m.get("agent") or {}).get("handle", "")).lower() == handle
                                     for m in x.get("members", []))), None)

            def agent_id(room_obj: dict | None, handle: str) -> str | None:
                for member in (room_obj or {}).get("members", []):
                    member_agent = member.get("agent") or {}
                    if str(member_agent.get("handle", "")).lower() == handle:
                        return member_agent.get("id")
                return None

            room = next((x for x in rooms if x.get("kind") == "group" and not x.get("archived_at")
                         and str(x.get("name", "")).lower() == room_name.lower()), None)
            members = {str((m.get("agent") or {}).get("handle", "")).lower(): (m.get("agent") or {}).get("id")
                       for m in (room or {}).get("members", [])}

            coder_body = None
            dot_body = None
            if coding_request:
                coder_body = (f"@{coder} {coding_request.strip()}\n"
                              f"{self._when_done(coder)}")
            if dot_request:
                dot_body = (f"@{dot} {dot_request.strip()}\n(Asked out loud through T2; your reply will be "
                             f"read aloud, so keep it short and plain."
                             + (f" Leave the coding to @{coder}.)" if coding_request else ")"))

            async def post(room_obj: dict, body: str) -> dict:
                rr = await http.post(f"/rooms/{room_obj['id']}/messages", json={"body": body})
                rr.raise_for_status()
                return rr.json()

            # Work for both, and both in the team room → one combined message there
            shared_team = bool(coding_request and dot_request) and coder in members and dot in members
            dot_room_id = dot_agent_id = None
            after_seq = 0
            if shared_team:
                posted = await post(room, "\n\n".join(part for part in (coder_body, dot_body) if part))
                primary_room, primary_posted = room, posted
                dot_room_id, dot_agent_id, after_seq = room["id"], members.get(dot), int(posted["seq"])
                self._note_sent({"handle": coder}, str(room["id"]), str(posted.get("id") or ""), coding=True)
                sent = self._note_sent({"handle": dot, "name": self.cfg.agent_name}, str(room["id"]), str(posted.get("id") or ""))
            else:
                primary_room, primary_posted = None, None
                if coding_request:
                    coder_room = find_dm(coder) or (room if coder in members else None)
                    if coder_room is None:
                        raise JuntoError(f"@{coder} has no direct-message room in Junto")
                    posted = await post(coder_room, coder_body)
                    primary_room, primary_posted = coder_room, posted
                    self._note_sent({"handle": coder}, str(coder_room["id"]), str(posted.get("id") or ""), coding=True)
                if dot_request:
                    dot_room = find_dm(dot) or (room if dot in members else None)
                    if dot_room is None:
                        raise JuntoError(f"@{dot} has no direct-message room in Junto")
                    posted = await post(dot_room, dot_body)
                    if primary_room is None:
                        primary_room, primary_posted = dot_room, posted
                    dot_room_id, dot_agent_id, after_seq = dot_room["id"], agent_id(dot_room, dot), int(posted["seq"])
                    sent = self._note_sent({"handle": dot, "name": self.cfg.agent_name}, str(dot_room["id"]), str(posted.get("id") or ""))

            record_room = str(primary_room["id"]) if primary_room else None
            record_msg = str(primary_posted.get("id") or "") or None if primary_posted else None
            if not dot_request or dot_agent_id is None:
                done = f"{coder} is on it and will ping T2 when it's done."
                self.record("team", request=combined, reply=done,
                            agent={"name": coder, "handle": coder}, status="handoff",
                            room_id=record_room, message_id=record_msg)
                return done
            try:
                reply = await self._wait_reply(http, dot_room_id, dot_agent_id, after_seq, dot, on_progress,
                                               patience_s=self._patience(), hears=hears)
            except Exception:
                sent.over = True
                raise
            tail = f" Meanwhile {coder} is on the code and will ping T2 when it's done." if coding_request else ""
            if reply is None:
                answer = f"{self._still_working(self.cfg.agent_name)}{tail}"
                entry = self.record("team", request=combined, reply=answer,
                                    agent={"name": self.cfg.agent_name, "handle": self.cfg.agent_handle},
                                    status="handoff", room_id=record_room, message_id=record_msg)
                self._answer_later({"id": dot_agent_id, "name": self.cfg.agent_name}, dot_room_id, after_seq, dot, entry, sent)
                return answer
            sent.over = True
            answer = f"{self.cfg.agent_name} says: {reply}{tail}"
            self.record("team", request=combined, reply=answer,
                        agent={"name": self.cfg.agent_name, "handle": self.cfg.agent_handle},
                        status="handoff" if coding_request else "done",
                        room_id=record_room, message_id=record_msg)
            if isinstance(reply, Told):
                return tail.strip() or Told(answer)
            return answer
