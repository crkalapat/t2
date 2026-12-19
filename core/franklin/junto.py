"""Hand a spoken request to an agent in Junto (for example the user's ChatGPT Dot) and wait for its reply.

Junto is the user's agent group chat. Core signs in to the local hub as a paired device, posts the
request into the agent's direct-message room as the user, and polls that room until the agent
answers. A ChatGPT Dot is woken by Junto's event push, but each turn still takes ~15-60 s.
"""

from __future__ import annotations

import asyncio
import logging
import os
import re
import time
from collections.abc import Awaitable, Callable

import httpx

from .config import JuntoCfg


class JuntoError(RuntimeError):
    pass


log = logging.getLogger("franklin.junto")

# Agents that work for minutes: T2 hands them the task and they ping it (notify_t2) when done
CODING_KINDS = {"claude-code", "codex", "fx"}


class JuntoClient:
    # T2's settings from Junto (default agent), shared by every client in this process and refreshed
    # every 30 s; the check-in is also how the Junto app knows Core is connected
    _t2: dict = {}
    _t2_task: "asyncio.Task | None" = None
    def __init__(self, cfg: JuntoCfg, transport: httpx.AsyncBaseTransport | None = None,
                 poll_s: float = 1.0, settle_s: float = 2.0):
        self.cfg = cfg
        self._transport = transport
        self._poll_s = poll_s
        self._settle_s = settle_s          # wait this long after a reply for any follow-up message
        self._room_id = ""
        self._agent_id = ""
        if self.enabled and transport is None and JuntoClient._t2_task is None:
            try:
                JuntoClient._t2_task = asyncio.get_running_loop().create_task(self._poll_t2())
            except RuntimeError:
                pass                             # No event loop yet: the next client starts it

    async def _poll_t2(self) -> None:
        while True:
            try:
                async with self._client() as http:
                    r = await http.get("/t2", params={"from": "core"})
                    if r.status_code == 200:
                        if r.json().get("default_agent") != JuntoClient._t2.get("default_agent"):
                            log.info("T2's default agent in Junto: %s", r.json().get("default_agent") or "Hermes")
                        JuntoClient._t2 = r.json()
            except Exception as e:  # noqa: BLE001 - Junto may be closed; keep the last answer
                log.debug("Junto T2 settings check failed: %s", e)
            await asyncio.sleep(30.0)

    def agent_names(self) -> list[str]:
        return [str(a.get("name")) for a in JuntoClient._t2.get("agents", []) if a.get("name")]

    def find_agent(self, name: str) -> dict | None:
        """The Junto agent the user named ("Claude Code", "codex", "fx"), or None."""
        want = re.sub(r"[^a-z0-9]", "", name.lower())
        if not want:
            return None
        for a in JuntoClient._t2.get("agents", []):
            keys = {re.sub(r"[^a-z0-9]", "", str(a.get(k, "")).lower()) for k in ("handle", "name", "kind")}
            keys.discard("")
            if want in keys or any(want.startswith(k) or k.startswith(want) for k in keys):
                return a
        return None

    def default_agent(self) -> dict | None:
        """The Junto agent T2 sends general requests to, or None for Franklin's own agent."""
        handle = JuntoClient._t2.get("default_agent")
        if not handle:
            return None
        return next((a for a in JuntoClient._t2.get("agents", []) if a.get("handle") == handle), None)

    async def ask_agent_dm(self, agent: dict, request: str,
                           on_progress: Callable[[str, float], Awaitable[None]] | None = None) -> str:
        """Ask one agent in its direct-message room. A coding agent gets the task and pings T2
        itself when it's done; anyone else's reply is waited for and returned."""
        handle = str(agent.get("handle", "")).lower()
        coding = agent.get("kind") in CODING_KINDS
        async with self._client() as http:
            r = await http.get("/rooms")
            r.raise_for_status()
            room = next((x for x in r.json() if x.get("kind") == "dm" and not x.get("archived_at")
                         and any(str((m.get("agent") or {}).get("handle", "")).lower() == handle
                                 for m in x.get("members", []))), None)
            if room is None:
                raise JuntoError(f"No direct-message room with @{handle} in Junto")
            if coding:
                body = (f"{request.strip()}\n\n(Asked out loud through T2. When you finish, call the notify_t2 "
                        f"tool once with one short spoken sentence about the outcome (source \"{agent.get('name', handle)}\", "
                        f"status \"failed\" if it didn't work).)")
            else:
                body = f"{request.strip()}\n\n(Asked out loud through T2; your reply will be read aloud, so keep it short and plain.)"
            r = await http.post(f"/rooms/{room['id']}/messages", json={"body": body})
            r.raise_for_status()
            if coding:
                return f"{agent.get('name', handle)} is on it and will ping T2 when it's done."
            return await self._wait_reply(http, room["id"], agent["id"], int(r.json()["seq"]), handle, on_progress)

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

    async def _find_room(self, http: httpx.AsyncClient) -> None:
        if self._room_id:
            return
        r = await http.get("/rooms")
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
                    self._room_id, self._agent_id = room["id"], agent["id"]
                    return
        raise JuntoError(f"No direct-message room with @{handle} in Junto")

    async def tell(self, text: str) -> None:
        """Post a follow-up (e.g. a correction) without waiting: an ask() already in flight
        picks up the agent's answer to both."""
        async with self._client() as http:
            await self._find_room(http)
            r = await http.post(f"/rooms/{self._room_id}/messages", json={"body": text.strip()})
            r.raise_for_status()

    async def ask(self, request: str,
                  on_progress: Callable[[str, float], Awaitable[None]] | None = None) -> str:
        """Post the request and return the agent's reply text (several messages are joined)."""
        async with self._client() as http:
            await self._find_room(http)
            body = f"{request.strip()}\n\n(Asked out loud through T2; your reply will be read aloud, so keep it short and plain.)"
            r = await http.post(f"/rooms/{self._room_id}/messages", json={"body": body})
            r.raise_for_status()
            after = int(r.json()["seq"])

            started = time.monotonic()
            replies: dict[int, str] = {}
            last_new = 0.0
            while True:
                await asyncio.sleep(self._poll_s)
                now = time.monotonic()
                if now - started > self.cfg.timeout_s:
                    if replies:
                        break
                    raise JuntoError(f"@{self.cfg.agent_handle} didn't answer within {self.cfg.timeout_s:.0f} s")
                if on_progress is not None:
                    await on_progress(f"Waiting for {self.cfg.agent_handle}", min(0.9, 0.15 + (now - started) / 90.0))
                r = await http.get(f"/rooms/{self._room_id}/messages", params={"limit": 20})
                r.raise_for_status()
                for m in r.json():
                    if (int(m.get("seq", 0)) > after and m.get("sender_type") == "agent"
                            and m.get("sender_agent_id") == self._agent_id
                            and not m.get("streaming") and str(m.get("body", "")).strip()
                            and int(m["seq"]) not in replies):
                        replies[int(m["seq"])] = str(m["body"]).strip()
                        last_new = now
                if replies and now - last_new >= self._settle_s:
                    break
            return "\n\n".join(replies[k] for k in sorted(replies))

    async def _wait_reply(self, http: httpx.AsyncClient, room_id: str, agent_id: str, after: int,
                          handle: str,
                          on_progress: Callable[[str, float], Awaitable[None]] | None) -> str:
        started = time.monotonic()
        replies: dict[int, str] = {}
        last_new = 0.0
        while True:
            await asyncio.sleep(self._poll_s)
            now = time.monotonic()
            if now - started > self.cfg.timeout_s:
                if replies:
                    break
                raise JuntoError(f"@{handle} didn't answer within {self.cfg.timeout_s:.0f} s")
            if on_progress is not None:
                await on_progress(f"Waiting for {handle}", min(0.9, 0.15 + (now - started) / 90.0))
            r = await http.get(f"/rooms/{room_id}/messages", params={"limit": 20})
            r.raise_for_status()
            for m in r.json():
                if (int(m.get("seq", 0)) > after and m.get("sender_type") == "agent"
                        and m.get("sender_agent_id") == agent_id
                        and not m.get("streaming") and str(m.get("body", "")).strip()
                        and int(m["seq"]) not in replies):
                    replies[int(m["seq"])] = str(m["body"]).strip()
                    last_new = now
            if replies and now - last_new >= self._settle_s:
                break
        return "\n\n".join(replies[k] for k in sorted(replies))

    async def ask_team(self, coding_request: str, dot_request: str,
                       on_progress: Callable[[str, float], Awaitable[None]] | None = None) -> str:
        """One message to the team room (JUNTO_TEAM_ROOM, default "T2 Demo"): the coding agent
        (JUNTO_CODER, default fx) gets the code task and pings T2 itself when it's done; Dot's
        answer is waited for and returned."""
        room_name = os.environ.get("JUNTO_TEAM_ROOM", "T2 Demo").strip()
        coder = os.environ.get("JUNTO_CODER", "fx").strip().lstrip("@").lower()
        dot = self.cfg.agent_handle.lstrip("@").lower()
        async with self._client() as http:
            r = await http.get("/rooms")
            if r.status_code == 401:
                raise JuntoError("Junto rejected Core's device token")
            r.raise_for_status()
            room = next((x for x in r.json() if str(x.get("name", "")).lower() == room_name.lower()
                         and not x.get("archived_at")), None)
            if room is None:
                raise JuntoError(f"No Junto room named {room_name}")
            ids = {str((m.get("agent") or {}).get("handle", "")).lower(): (m.get("agent") or {}).get("id")
                   for m in room.get("members", [])}
            parts = []
            if coding_request:
                if coder not in ids:
                    raise JuntoError(f"@{coder} isn't in the {room_name} room")
                parts.append(f"@{coder} {coding_request.strip()}\n"
                             f"When you finish, call the notify_t2 tool once with one short spoken sentence "
                             f"about the outcome (source \"{coder}\", status \"failed\" if it didn't work).")
            if dot_request:
                if dot not in ids:
                    raise JuntoError(f"@{dot} isn't in the {room_name} room")
                parts.append(f"@{dot} {dot_request.strip()}\n(Asked out loud through T2; your reply will be "
                             f"read aloud, so keep it short and plain."
                             + (f" Leave the coding to @{coder}.)" if coding_request else ")"))
            r = await http.post(f"/rooms/{room['id']}/messages", json={"body": "\n\n".join(parts)})
            r.raise_for_status()
            if not dot_request:
                return f"{coder} is on it and will ping T2 when it's done."
            reply = await self._wait_reply(http, room["id"], ids[dot], int(r.json()["seq"]), dot, on_progress)
            tail = f" Meanwhile {coder} is on the code and will ping T2 when it's done." if coding_request else ""
            return f"{self.cfg.agent_name} says: {reply}{tail}"
