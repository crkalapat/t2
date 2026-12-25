import asyncio
import json

import pytest

from franklin.config import CoreConfig
from franklin.setup_ui import DASHBOARD_HTML, SetupHttpServer
from franklin.usb_bridge import UsbAutoConnector


async def _request(port: int, raw: bytes) -> tuple[int, dict[str, str], dict]:
    reader, writer = await asyncio.open_connection("127.0.0.1", port)
    writer.write(raw)
    await writer.drain()
    data = await reader.read()
    writer.close()
    await writer.wait_closed()
    head, body = data.split(b"\r\n\r\n", 1)
    lines = head.decode("latin-1").split("\r\n")
    status = int(lines[0].split()[1])
    headers = {k.lower(): v.strip() for k, v in (line.split(":", 1) for line in lines[1:])}
    return status, headers, json.loads(body or b"{}")


def _post(body: bytes, *, host: str = "127.0.0.1:8791", origin: str = "http://127.0.0.1:8791", content_type: str = "application/json") -> bytes:
    return (
        f"POST /api/provider HTTP/1.1\r\nHost: {host}\r\nOrigin: {origin}\r\n"
        f"Content-Type: {content_type}\r\nContent-Length: {len(body)}\r\n\r\n"
    ).encode() + body


@pytest.mark.asyncio
async def test_setup_rejects_cross_origin_host_and_non_json_writes():
    cfg = CoreConfig()
    ui = SetupHttpServer(cfg, UsbAutoConnector(cfg))
    server = await asyncio.start_server(ui._handle_client, "127.0.0.1", 0)
    port = server.sockets[0].getsockname()[1]
    body = b'{"provider":"gemini_live"}'
    good = _post(body)
    attack = _post(body, origin="https://attacker.example")
    wrong_host = _post(body, host="attacker.example")
    plain = _post(body, content_type="text/plain")
    try:
        status, headers, response = await _request(port, good)
        assert status == 200 and response["ok"] is True
        assert cfg.duplex.provider == "gemini_live"
        assert "access-control-allow-origin" not in headers

        cfg.duplex.provider = "openai_live"
        for request, expected in ((attack, 403), (wrong_host, 403), (plain, 415)):
            status, _, _ = await _request(port, request)
            assert status == expected
            assert cfg.duplex.provider == "openai_live"

        status, _, response = await _request(port, _post(b'{"provider":not-json}'))
        assert status == 400 and response["error"] == "Malformed JSON request"
    finally:
        server.close()
        await server.wait_closed()


@pytest.mark.asyncio
async def test_setup_keys_endpoint_saves_to_dotenv_without_echoing(monkeypatch, tmp_path):
    import os

    monkeypatch.setenv("OPENAI_API_KEY", "")
    monkeypatch.setenv("GEMINI_API_KEY", "")
    env = tmp_path / ".env"
    env.write_text("# keep me\nOPENAI_API_KEY=old\nOTHER=1\n", encoding="utf-8")
    cfg = CoreConfig()
    ui = SetupHttpServer(cfg, UsbAutoConnector(cfg), env_path=env)
    st, _, body = await ui.dispatch("POST", "/api/keys", b'{"openai_key":"sk-new-secret","gemini_key":"gm-secret"}')
    assert st == "200 OK"
    data = json.loads(body)
    assert data["ok"] is True and data["keys"] == {"openai": True, "gemini": True}
    assert b"sk-new-secret" not in body and b"gm-secret" not in body
    text = env.read_text(encoding="utf-8")
    assert "OPENAI_API_KEY=sk-new-secret" in text and "GEMINI_API_KEY=gm-secret" in text
    assert "# keep me" in text and "OTHER=1" in text
    assert os.environ["OPENAI_API_KEY"] == "sk-new-secret"

    st, _, status_body = await ui.dispatch("GET", "/api/status", b"")
    assert st == "200 OK"
    assert json.loads(status_body)["keys"] == {"openai": True, "gemini": True}
    assert b"sk-new-secret" not in status_body

    st, _, _ = await ui.dispatch("POST", "/api/keys", b'{"openai_key":"bad\\nkey"}')
    assert st == "400 Bad Request"
    st, _, _ = await ui.dispatch("POST", "/api/keys", b'{"provider":"nope"}')
    assert st == "400 Bad Request"


def test_dashboard_uses_safe_dom_apis_for_untrusted_values():
    assert "name.textContent" in DASHBOARD_HTML
    assert "detail.textContent" in DASHBOARD_HTML
    assert "dl.innerHTML" not in DASHBOARD_HTML
    assert 'onclick="selectAgent' not in DASHBOARD_HTML


@pytest.mark.asyncio
async def test_a_chosen_voice_model_survives_a_restart(monkeypatch, tmp_path):
    from franklin.config import load_config

    monkeypatch.delenv("DUPLEX_PROVIDER", raising=False)
    monkeypatch.chdir(tmp_path)
    (tmp_path / "config.toml").write_text('[duplex]\nprovider = "gemini_live"\n')
    cfg = CoreConfig()
    ui = SetupHttpServer(cfg, UsbAutoConnector(cfg), env_path=tmp_path / ".env")
    st, _, _ = await ui.dispatch("POST", "/api/provider", b'{"provider":"turns"}')
    assert st == "200 OK" and cfg.duplex.provider == "turns"
    assert load_config(tmp_path / "config.toml").duplex.provider == "turns"
    monkeypatch.delenv("DUPLEX_PROVIDER", raising=False)
