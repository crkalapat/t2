import json

import httpx
import pytest

from franklin.config import JuntoCfg
from franklin.junto import JuntoClient, JuntoError

ROOM = {"id": "r1", "kind": "dm", "archived_at": None,
        "members": [{"agent": {"id": "a-dot", "handle": "dot"}}]}


def _hub(replies_after_polls: int, reply_bodies: list[str]):
    """A fake Junto hub: the Dot's replies appear after a few polls."""
    state = {"polls": 0, "posted": None}

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.headers["Authorization"] == "Bearer tok"
        if request.method == "GET" and request.url.path == "/api/v1/rooms":
            return httpx.Response(200, json=[{"id": "r0", "kind": "group", "members": []}, ROOM])
        if request.method == "POST" and request.url.path == "/api/v1/rooms/r1/messages":
            state["posted"] = json.loads(request.content)["body"]
            return httpx.Response(201, json={"seq": 10})
        if request.method == "GET" and request.url.path == "/api/v1/rooms/r1/messages":
            state["polls"] += 1
            msgs = [{"seq": 9, "sender_type": "agent", "sender_agent_id": "a-dot", "body": "old", "streaming": False},
                    {"seq": 10, "sender_type": "user", "body": state["posted"], "streaming": False}]
            if state["polls"] >= replies_after_polls:
                for i, b in enumerate(reply_bodies):
                    msgs.append({"seq": 11 + i, "sender_type": "agent", "sender_agent_id": "a-dot",
                                 "body": b, "streaming": False})
            return httpx.Response(200, json=msgs)
        return httpx.Response(404)

    return httpx.MockTransport(handler), state


@pytest.mark.asyncio
async def test_asks_the_dot_and_returns_its_new_replies(monkeypatch):
    monkeypatch.setenv("JUNTO_TOKEN", "tok")
    transport, state = _hub(2, ["Friday at 8.", "At the H-E-B stage."])
    client = JuntoClient(JuntoCfg(), transport=transport, poll_s=0.01, settle_s=0.03)
    assert client.enabled
    answer = await client.ask("When is the choreopop show?")
    assert answer == "Friday at 8.\n\nAt the H-E-B stage."
    assert state["posted"].startswith("When is the choreopop show?")


@pytest.mark.asyncio
async def test_times_out_without_a_reply(monkeypatch):
    monkeypatch.setenv("JUNTO_TOKEN", "tok")
    transport, _ = _hub(10**9, [])
    client = JuntoClient(JuntoCfg(timeout_s=0.1), transport=transport, poll_s=0.01, settle_s=0.01)
    with pytest.raises(JuntoError):
        await client.ask("hello?")


def test_disabled_without_a_token(monkeypatch):
    monkeypatch.delenv("JUNTO_TOKEN", raising=False)
    assert not JuntoClient(JuntoCfg()).enabled


def test_mic_gain_boosts_and_soft_limits():
    import array
    from franklin.audio_util import apply_gain_pcm16
    quiet = array.array("h", [100, -100, 0]).tobytes()
    out = array.array("h"); out.frombytes(apply_gain_pcm16(quiet, 20.0))
    assert list(out) == [1000, -1000, 0]
    loud = array.array("h", [20000, -32768]).tobytes()
    out = array.array("h"); out.frombytes(apply_gain_pcm16(loud, 18.0))
    assert 16384 < out[0] < 32767 and -32767 < out[1] < -16384


def test_pcm16_dbfs():
    import array
    from franklin.audio_util import pcm16_dbfs
    assert pcm16_dbfs(bytes(64)) == -120.0
    full = array.array("h", [32767, -32767] * 50).tobytes()
    assert abs(pcm16_dbfs(full)) < 0.01
    quiet = array.array("h", [104, -104] * 50).tobytes()      # about -50 dBFS
    assert -51 < pcm16_dbfs(quiet) < -49


@pytest.mark.asyncio
async def test_tell_posts_without_waiting(monkeypatch):
    monkeypatch.setenv("JUNTO_TOKEN", "tok")
    transport, state = _hub(10**9, [])
    client = JuntoClient(JuntoCfg(), transport=transport)
    await client.tell("Actually, don't use Hermes for the calendar.")
    assert state["posted"] == "Actually, don't use Hermes for the calendar."
