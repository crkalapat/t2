"""Hand a spoken request to an agent in Junto (for example the user's ChatGPT Dot) and wait for its reply.

Junto is the user's agent group chat. Core signs in to the local hub as a paired device, posts the
request into the agent's direct-message room as the user, and polls that room until the agent
answers. A ChatGPT Dot is woken by Junto's event push, but each turn still takes ~15-60 s.
"""

from __future__ import annotations

import asyncio
import time
from collections.abc import Awaitable, Callable

import httpx

from .config import JuntoCfg


class JuntoError(RuntimeError):
    pass


class JuntoClient:
    def __init__(self, cfg: JuntoCfg, transport: httpx.AsyncBaseTransport | None = None,
                 poll_s: float = 1.0, settle_s: float = 2.0):
        self.cfg = cfg
        self._transport = transport
        self._poll_s = poll_s
        self._settle_s = settle_s          # wait this long after a reply for any follow-up message
        self._room_id = ""
        self._agent_id = ""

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
