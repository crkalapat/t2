"""Regressions for USB attachment/framing and local agent discovery."""

from __future__ import annotations

import asyncio
import time
from pathlib import Path

import httpx
import pytest

from franklin import usb_bridge
from franklin.config import CoreConfig
from franklin.discover import DiscoveredAgent, _probe_openai_models, discover_local_agents
from franklin.usb_bridge import (
    USB_TYPE_AUDIO,
    USB_TYPE_HEARTBEAT,
    USB_TYPE_JSON,
    FrameDecoder,
    UsbAutoConnector,
    UsbLinkTransport,
    _probe_t2_line_cmd,
    encode_usb_frame,
)


class _FakeSerial:
    def __init__(self, port: str = "/dev/t2", reads: list[bytes] | None = None):
        self.port = port
        self.reads = list(reads or [])
        self.writes: list[bytes] = []
        self.closed = False

    def reset_input_buffer(self) -> None:
        pass

    def write(self, data: bytes) -> int:
        self.writes.append(data)
        return len(data)

    def flush(self) -> None:
        pass

    def read(self, _size: int) -> bytes:
        if self.reads:
            return self.reads.pop(0)
        time.sleep(0.001)
        return b""

    def close(self) -> None:
        self.closed = True


def test_bad_crc_recovers_embedded_next_sync_across_chunks():
    embedded = encode_usb_frame(USB_TYPE_JSON, b'{"type":"hello"}')
    following = encode_usb_frame(USB_TYPE_AUDIO, b"audio")
    corrupt = bytearray(encode_usb_frame(USB_TYPE_JSON, b"x" * 48))
    corrupt[8 : 8 + len(embedded)] = embedded
    corrupt[-1] ^= 0xFF
    stream = bytes(corrupt) + following

    decoder = FrameDecoder()
    decoded = []
    for offset in range(0, len(stream), 5):
        decoded.extend(decoder.feed(stream[offset : offset + 5]))

    assert decoded == [
        (USB_TYPE_JSON, b'{"type":"hello"}'),
        (USB_TYPE_AUDIO, b"audio"),
    ]


@pytest.mark.asyncio
async def test_usb_link_ack_seeds_decoder_with_coalesced_binary_hello():
    hello = b'{"type":"hello","device":"t2"}'
    wire_hello = encode_usb_frame(USB_TYPE_JSON, hello)
    ser = _FakeSerial(reads=[b"boot\r\n@T2 {\"usb_link\":true}\r\n" + wire_hello])
    tail = bytearray()

    ack = _probe_t2_line_cmd(ser, "usb_link", 0.1, tail)

    assert ack == {"usb_link": True}
    assert bytes(tail) == wire_hello
    transport = UsbLinkTransport(ser, asyncio.get_running_loop(), bytes(tail))
    try:
        assert await asyncio.wait_for(anext(transport), 0.2) == hello.decode()
    finally:
        await transport.close()


@pytest.mark.asyncio
async def test_heartbeat_receive_timeout_closes_serial_and_ends_iteration():
    ser = _FakeSerial()
    transport = UsbLinkTransport(
        ser,
        asyncio.get_running_loop(),
        heartbeat_timeout_s=0.04,
        heartbeat_interval_s=0.01,
    )
    transport.start()
    try:
        with pytest.raises(StopAsyncIteration):
            await asyncio.wait_for(anext(transport), 0.5)
        assert transport._closed
        assert ser.closed
    finally:
        await transport.close()


@pytest.mark.asyncio
async def test_heartbeat_echoes_keep_transport_alive():
    class EchoSerial(_FakeSerial):
        def write(self, data: bytes) -> int:
            result = super().write(data)
            if data == encode_usb_frame(USB_TYPE_HEARTBEAT):
                self.reads.append(data)
            return result

    ser = EchoSerial()
    transport = UsbLinkTransport(
        ser,
        asyncio.get_running_loop(),
        heartbeat_timeout_s=0.04,
        heartbeat_interval_s=0.01,
    )
    transport.start()
    try:
        await asyncio.sleep(0.12)
        assert not transport._closed
        assert sum(frame == encode_usb_frame(USB_TYPE_HEARTBEAT) for frame in ser.writes) >= 3
    finally:
        await transport.close()


@pytest.mark.asyncio
async def test_attach_probe_exception_closes_port_and_clears_connected_state(
    monkeypatch: pytest.MonkeyPatch,
):
    ser = _FakeSerial()
    monkeypatch.setattr(usb_bridge.serial, "Serial", lambda *args, **kwargs: ser)

    def probe(_ser, cmd, _timeout, *args):
        if cmd == "t2cfg get":
            return {"device": "t2", "firmware": "test"}
        raise OSError("serial went away during usb_link")

    monkeypatch.setattr(usb_bridge, "_probe_t2_line_cmd", probe)
    connector = UsbAutoConnector(CoreConfig())

    async def no_agents():
        return []

    monkeypatch.setattr(connector, "refresh_agents", no_agents)
    await connector._try_attach(ser.port)

    assert ser.closed
    assert connector.connected_port == ""
    assert connector.device_info == {}
    assert connector.active_session is None


@pytest.mark.asyncio
async def test_watcher_continues_after_serial_probe_exceptions(monkeypatch: pytest.MonkeyPatch):
    serials = {name: _FakeSerial(name) for name in ("bad", "also-bad")}
    monkeypatch.setattr(
        usb_bridge.serial,
        "Serial",
        lambda port, *args, **kwargs: serials[port],
    )
    monkeypatch.setattr(usb_bridge, "find_t2_serial_ports", lambda: list(serials))

    def probe(*args, **kwargs):
        raise OSError("probe failed")

    async def no_agents(**_kwargs):
        return []

    async def no_sleep(_seconds):
        pass

    monkeypatch.setattr(usb_bridge, "_probe_t2_line_cmd", probe)
    monkeypatch.setattr(usb_bridge, "discover_local_agents", no_agents)
    monkeypatch.setattr(usb_bridge.asyncio, "sleep", no_sleep)
    connector = UsbAutoConnector(CoreConfig())
    attempted = []
    try_attach = connector._try_attach

    async def tracked_attach(port):
        attempted.append(port)
        await try_attach(port)
        if port == "also-bad":
            connector._stop.set()

    monkeypatch.setattr(connector, "_try_attach", tracked_attach)
    await asyncio.wait_for(connector.run(), 0.5)

    assert attempted == ["bad", "also-bad"]
    assert all(ser.closed for ser in serials.values())
    assert connector.connected_port == ""
    assert connector.device_info == {}


@pytest.mark.asyncio
@pytest.mark.parametrize("configured_model, expected", [(None, "advertised/model"), ("chosen/model", "chosen/model")])
async def test_override_uses_advertised_model_only_without_explicit_setting(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    configured_model: str | None,
    expected: str,
):
    monkeypatch.setenv("T2_LOCAL_AGENT_URL", "http://127.0.0.1:9999/v1")
    if configured_model is None:
        monkeypatch.delenv("T2_LOCAL_AGENT_MODEL", raising=False)
    else:
        monkeypatch.setenv("T2_LOCAL_AGENT_MODEL", configured_model)

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.port == 9999 and request.url.path == "/v1/models":
            return httpx.Response(200, json={"data": [{"id": "advertised/model"}]})
        raise httpx.ConnectError("connection refused")

    agents = await discover_local_agents(home_dir=tmp_path, transport=httpx.MockTransport(handler))

    assert len(agents) == 1
    assert agents[0].id == "override"
    assert agents[0].model == expected


@pytest.mark.asyncio
async def test_generic_discovery_uses_first_advertised_model(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    monkeypatch.delenv("T2_LOCAL_AGENT_URL", raising=False)

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.port == 8000 and request.url.path == "/v1/models":
            return httpx.Response(200, json={"data": [{"id": "local/model"}]})
        raise httpx.ConnectError("connection refused")

    agents = await discover_local_agents(home_dir=tmp_path, transport=httpx.MockTransport(handler))

    assert len(agents) == 1
    assert agents[0].id == "local-8000"
    assert agents[0].model == "local/model"


@pytest.mark.asyncio
@pytest.mark.parametrize("status", [401, 403])
async def test_auth_failure_is_unreachable_and_does_not_fall_back_to_health(status: int):
    paths = []

    def handler(request: httpx.Request) -> httpx.Response:
        paths.append(request.url.path)
        if request.url.path == "/v1/models":
            return httpx.Response(status)
        return httpx.Response(200, json={"status": "ok"})

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        reachable, models = await _probe_openai_models(client, "http://127.0.0.1:9999/v1", "bad-key")

    assert reachable is False
    assert models == []
    assert paths == ["/v1/models"]


@pytest.mark.asyncio
async def test_refresh_hotswaps_session_with_matching_observable_active_agent(
    monkeypatch: pytest.MonkeyPatch,
):
    old = DiscoveredAgent("old", "old", "custom", "http://old/v1", "old-model")
    new = DiscoveredAgent("new", "new", "custom", "http://new/v1", "new-model")
    connector = UsbAutoConnector(CoreConfig())
    connector.active_agent = old
    connector.discovered_agents = [old]
    observations = []

    class Session:
        agent = None

    session = Session()

    def publish_agent(client):
        observations.append((connector.active_agent.id, client.cfg.name))

    session.__class__.agent = property(lambda self: None, lambda self, client: publish_agent(client))
    connector.active_session = session

    async def discovered(**_kwargs):
        return [new]

    monkeypatch.setattr(usb_bridge, "discover_local_agents", discovered)
    await connector.refresh_agents()

    assert observations == [("new", "new")]
    assert connector.status_snapshot()["active_agent"]["id"] == "new"


@pytest.mark.asyncio
async def test_missing_explicit_pin_does_not_fall_back_to_first_agent(
    monkeypatch: pytest.MonkeyPatch,
):
    first = DiscoveredAgent("first", "first", "custom", "http://first/v1", "first-model")
    connector = UsbAutoConnector(CoreConfig())
    connector.pinned_agent_id = "missing"

    async def discovered(**_kwargs):
        return [first]

    monkeypatch.setattr(usb_bridge, "discover_local_agents", discovered)
    assert await connector.refresh_agents() == [first]
    assert connector.active_agent is None
    assert connector.pinned_agent_id == "missing"
