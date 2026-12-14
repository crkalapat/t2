"""Tests for USB Link binary framing, automatic PC agent discovery, and Setup HTTP API."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

import httpx
import pytest

from franklin.config import AgentCfg, CoreConfig
from franklin.discover import discover_local_agents
from franklin.server import T2DeviceSession
from franklin.setup_ui import SetupHttpServer
from franklin.usb_bridge import (
    USB_TYPE_AUDIO,
    USB_TYPE_HEARTBEAT,
    USB_TYPE_JSON,
    FrameDecoder,
    UsbAutoConnector,
    encode_usb_frame,
)


class _DummyWS:
    def __init__(self):
        self.sent: list[str | bytes] = []

    async def send(self, item: str | bytes) -> None:
        self.sent.append(item)


def test_usb_frame_roundtrip_and_noise_recovery():
    dec = FrameDecoder()
    f1 = encode_usb_frame(USB_TYPE_JSON, b'{"type":"wake"}')
    f2 = encode_usb_frame(USB_TYPE_AUDIO, b"\x01\x02\x03\x04" * 40)
    f3 = encode_usb_frame(USB_TYPE_HEARTBEAT, b"")

    # Prepend random boot log garbage and corrupt one frame in the middle
    bad = bytearray(encode_usb_frame(USB_TYPE_JSON, b'{"corrupt":1}'))
    bad[-1] ^= 0xFF
    stream = b"ESP-ROM:esp32s3\r\n" + f1 + bytes(bad) + f2 + f3

    # Feed in awkward 7-byte chunks to verify streaming reassembly
    decoded = []
    for i in range(0, len(stream), 7):
        decoded.extend(dec.feed(stream[i : i + 7]))

    assert len(decoded) == 3
    assert decoded[0] == (USB_TYPE_JSON, b'{"type":"wake"}')
    assert decoded[1] == (USB_TYPE_AUDIO, b"\x01\x02\x03\x04" * 40)
    assert decoded[2] == (USB_TYPE_HEARTBEAT, b"")


@pytest.mark.asyncio
async def test_discover_local_hermes_and_lmstudio(tmp_path: Path):
    # Create a fake ~/.hermes/.env with API key & custom port
    hermes_dir = tmp_path / ".hermes"
    hermes_dir.mkdir()
    (hermes_dir / ".env").write_text(
        "API_SERVER_ENABLED=true\nAPI_SERVER_PORT=8642\nAPI_SERVER_KEY=secret-hermes-key\n",
        encoding="utf-8",
    )

    def handler(req: httpx.Request) -> httpx.Response:
        url = str(req.url)
        if "127.0.0.1:8642/v1/models" in url:
            assert req.headers.get("Authorization") == "Bearer secret-hermes-key"
            return httpx.Response(200, json={"data": [{"id": "hermes-agent"}]})
        if "127.0.0.1:1234/v1/models" in url:
            return httpx.Response(200, json={"data": [{"id": "qwen3.5-9b"}]})
        raise httpx.ConnectError("connection refused")

    agents = await discover_local_agents(
        fallback_cfg=AgentCfg(name="Remote", url="http://remote.local:8642/v1"),
        home_dir=tmp_path,
        transport=httpx.MockTransport(handler),
    )

    # Priority order: local Hermes first, then LM Studio, then remote fallback
    assert [a.kind for a in agents] == ["hermes", "lmstudio", "configured"]
    assert agents[0].api_key == "secret-hermes-key"
    assert agents[0].model == "hermes-agent"
    assert agents[1].model == "qwen3.5-9b"


@pytest.mark.asyncio
async def test_setup_ui_wifi_scan_and_config_push_over_active_link():
    ws = _DummyWS()
    cfg = CoreConfig()
    session = T2DeviceSession(ws, cfg)
    usb = UsbAutoConnector(cfg)
    usb.connected_port = "/dev/cu.usbmodem14201"
    usb.device_info = {"device": "t2", "firmware": "0.1.0", "power_tier": "USB-C 1.5A"}
    usb.active_session = session
    ui = SetupHttpServer(cfg, usb)

    # 1. Status & provider switch
    st, _, body = await ui.dispatch("GET", "/api/status", b"")
    assert st == "200 OK"
    assert json.loads(body)["usb_connected"] is True

    st, _, body = await ui.dispatch("POST", "/api/provider", b'{"provider":"gemini_live"}')
    assert st == "200 OK"
    assert cfg.duplex.provider == "gemini_live"

    # 2. Wi-Fi scan over active USB Link
    async def reply_to_scan():
        for _ in range(30):
            if ws.sent and json.loads(ws.sent[-1]).get("type") == "wifi_scan":
                await session.handle_json({
                    "type": "wifi_scan_result",
                    "data": {"networks": [{"ssid": "AggieWiFi", "rssi": -52, "auth": True}]},
                })
                return
            await asyncio.sleep(0.01)

    scan_task = asyncio.create_task(reply_to_scan())
    st, _, body = await ui.dispatch("GET", "/api/device/scan", b"")
    await scan_task
    assert st == "200 OK"
    assert json.loads(body)["networks"] == [{"ssid": "AggieWiFi", "rssi": -52, "auth": True}]

    # 3. Config push over active USB Link
    async def reply_to_cfg():
        for _ in range(30):
            if ws.sent and json.loads(ws.sent[-1]).get("type") == "config_update":
                await session.handle_json({"type": "config_saved", "ok": True})
                return
            await asyncio.sleep(0.01)

    cfg_task = asyncio.create_task(reply_to_cfg())
    st, _, body = await ui.dispatch(
        "POST",
        "/api/device/config",
        json.dumps({"wifi_ssid": "AggieWiFi", "wifi_pass": "secret"}).encode(),
    )
    await cfg_task
    assert st == "200 OK"
    assert json.loads(body)["ok"] is True
