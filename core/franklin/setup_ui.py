"""Built-in local Setup Web UI & Desktop App REST API (http://127.0.0.1:8791).

Provides:
  - A clean browser setup dashboard today (Wi-Fi scan/save over USB, live PC agent
    auto-discovery & switcher, duplex provider switch GPT-Live <-> Gemini Live).
  - The exact local HTTP JSON API contract for your future native Desktop App
    (documented in USB_SETUP_SPEC.md).
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
from pathlib import Path
from typing import Any

from .config import CoreConfig, update_dotenv
from .usb_bridge import UsbAutoConnector

log = logging.getLogger("franklin.setup_ui")
PROVIDERS = ("openai_live", "gemini_live", "turns")

DASHBOARD_HTML = """<!doctype html>
<html lang="en"><head>
<meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>T2 Setup & Local Companion</title>
<style>
  :root{--bg:#0d0f14;--card:#151923;--line:#262d3d;--fg:#eef2f7;--mut:#8b95a8;--acc:#22d3ee;--ok:#34d399;--warn:#f59e0b}
  *{box-sizing:border-box} body{margin:0;font-family:system-ui,-apple-system,sans-serif;background:var(--bg);color:var(--fg);padding:28px 18px}
  .wrap{max-width:760px;margin:0 auto} h1{margin:0 0 6px;font-size:24px} .sub{color:var(--mut);margin:0 0 22px;font-size:14px}
  .card{background:var(--card);border:1px solid var(--line);border-radius:14px;padding:18px 20px;margin-bottom:16px}
  .row{display:flex;align-items:center;justify-content:space-between;gap:12px;flex-wrap:wrap}
  .pill{display:inline-flex;align-items:center;gap:6px;padding:4px 10px;border-radius:999px;font-size:12px;font-weight:600;background:#1e2433}
  .dot{width:8px;height:8px;border-radius:50%;background:var(--mut)} .dot.ok{background:var(--ok)} .dot.warn{background:var(--warn)}
  label{display:block;font-size:12px;color:var(--mut);margin:10px 0 4px}
  input,select{width:100%;padding:10px 12px;border-radius:9px;border:1px solid var(--line);background:#0f1219;color:var(--fg);font-size:14px}
  button{padding:9px 14px;border-radius:9px;border:none;background:var(--acc);color:#041014;font-weight:700;cursor:pointer;font-size:13px}
  button.sec{background:#232a3b;color:var(--fg)} button:disabled{opacity:.45;cursor:not-allowed}
  .grid{display:grid;grid-template-columns:1fr 1fr;gap:12px} @media(max-width:600px){.grid{grid-template-columns:1fr}}
  .agent{padding:10px 12px;border:1px solid var(--line);border-radius:10px;margin-top:8px;display:flex;justify-content:space-between;align-items:center}
  .agent.active{border-color:var(--ok);background:#10221c}
  .small{font-size:12px;color:var(--mut)} #msg{margin-top:10px;font-size:13px;color:var(--ok)}
</style></head><body>
<div class="wrap">
  <h1>T2 Setup &amp; Companion</h1>
  <p class="sub">Plug T2 in via USB-C to auto-connect to this computer's local agent or configure Wi-Fi for wall power.</p>

  <div class="card">
    <div class="row">
      <strong>Device Connection</strong>
      <span id="usbPill" class="pill"><span class="dot"></span>Checking USB...</span>
    </div>
    <p id="devDetail" class="small" style="margin:10px 0 0">Plug T2 into a USB-C port on this computer.</p>
  </div>

  <div class="card">
    <div class="row">
      <strong>PC Agent Auto-Discovery</strong>
      <button class="sec" onclick="refreshAgents()">Rescan PC</button>
    </div>
    <div id="agentList" style="margin-top:8px"></div>
  </div>

  <div class="card">
    <div class="row">
      <strong>Voice Model (Plug &amp; Play)</strong>
    </div>
    <div class="grid" style="margin-top:8px">
      <div>
        <label>Duplex Provider</label>
        <select id="provider">
          <option value="openai_live">OpenAI GPT-Live (gpt-live-1.1)</option>
          <option value="gemini_live">Google Gemini Live (free)</option>
          <option value="turns">Turn by turn (free, a second slower)</option>
        </select>
      </div>
      <div style="display:flex;align-items:flex-end">
        <button onclick="saveProvider()" style="width:100%">Switch Voice Model</button>
      </div>
    </div>
  </div>

  <div class="card">
    <div class="row">
      <strong>Wi-Fi &amp; Standalone Wall-Power Setup (Over USB)</strong>
      <button id="scanBtn" class="sec" onclick="scanWifi()">Scan 2.4 GHz Wi-Fi</button>
    </div>
    <div class="grid">
      <div>
        <label>Wi-Fi Network (SSID)</label>
        <input id="ssid" list="ssidList" placeholder="Pick or type 2.4 GHz SSID">
        <datalist id="ssidList"></datalist>
      </div>
      <div>
        <label>Wi-Fi Password</label>
        <input id="pass" type="password" placeholder="Wi-Fi password">
      </div>
    </div>
    <label>Standalone Core URL (used when unplugged on wall power)</label>
    <input id="coreUrl" placeholder="ws://franklin.local:8790/ws">
    <div style="margin-top:14px" class="row">
      <button id="saveBtn" onclick="saveDevice()">Save to T2</button>
      <span id="msg"></span>
    </div>
  </div>
</div>
<script>
async function api(path, opts = {}){
  if (opts.body) opts.headers = {...opts.headers, 'Content-Type': 'application/json'};
  const r = await fetch(path, opts);
  return await r.json();
}
async function refresh(){
  const s = await api('/api/status');
  const pill = document.getElementById('usbPill');
  const det = document.getElementById('devDetail');
  if(s.usb_connected){
    pill.innerHTML = '<span class="dot ok"></span>USB Link Active (' + s.usb_port + ')';
    const d = s.device || {};
    det.textContent = 'Firmware ' + (d.firmware||'?') + ' • Power: ' + (d.power_tier||'?') +
      ' • Wi-Fi: ' + (d.wifi_ssid || (d.wifi_networks || [])[0] || 'not set') + (d.wifi_connected ? ' (connected)' : '');
    if(d.wifi_ssid && !document.getElementById('ssid').value) document.getElementById('ssid').value = d.wifi_ssid;
    if(d.core_url && !document.getElementById('coreUrl').value) document.getElementById('coreUrl').value = d.core_url;
  } else {
    pill.innerHTML = '<span class="dot warn"></span>Waiting for T2 on USB-C';
    det.textContent = 'Plug T2 into this computer with a USB-C data cable to connect automatically.';
  }
  document.getElementById('scanBtn').disabled = !s.usb_connected;
  document.getElementById('saveBtn').disabled = !s.usb_connected;
  document.getElementById('provider').value = s.duplex_provider;
  renderAgents(s.agents || [], s.active_agent && s.active_agent.id);
}
function renderAgents(list, activeId){
  const el = document.getElementById('agentList');
  el.replaceChildren();
  if(!list.length){
    const empty = document.createElement('div');
    empty.className = 'small';
    empty.textContent = 'No local agents found yet (start Hermes, LM Studio, or Ollama).';
    el.append(empty);
    return;
  }
  for (const a of list) {
    const row = document.createElement('div');
    row.className = `agent ${a.id===activeId?'active':''}`;
    const copy = document.createElement('div');
    const name = document.createElement('strong');
    name.textContent = String(a.name ?? '');
    const detail = document.createElement('div');
    detail.className = 'small';
    detail.textContent = `${a.url ?? ''} • ${a.source ?? ''}`;
    copy.append(name, detail);
    const button = document.createElement('button');
    button.textContent = a.id===activeId ? 'Active' : 'Use';
    if (a.id!==activeId) button.className = 'sec';
    button.addEventListener('click', () => selectAgent(String(a.id)));
    row.append(copy, button);
    el.append(row);
  }
}
async function refreshAgents(){ await api('/api/agents'); refresh(); }
async function selectAgent(id){ await api('/api/agents/select',{method:'POST',body:JSON.stringify({id})}); refresh(); }
async function saveProvider(){
  const provider = document.getElementById('provider').value;
  await api('/api/provider',{method:'POST',body:JSON.stringify({provider})});
  document.getElementById('msg').textContent = 'Switched voice model to ' + provider;
  refresh();
}
async function scanWifi(){
  document.getElementById('msg').textContent = 'Scanning nearby 2.4 GHz networks...';
  const r = await api('/api/device/scan');
  const dl = document.getElementById('ssidList');
  dl.replaceChildren();
  for (const n of (r.networks || [])) {
    const option = document.createElement('option');
    option.value = String(n.ssid ?? '');
    option.textContent = `${n.ssid ?? ''} (${n.rssi ?? '?'} dBm)`;
    dl.append(option);
  }
  document.getElementById('msg').textContent = 'Found ' + (r.networks||[]).length + ' network(s).';
}
async function saveDevice(){
  const body = {
    wifi_ssid: document.getElementById('ssid').value,
    wifi_pass: document.getElementById('pass').value,
    core_url: document.getElementById('coreUrl').value,
  };
  const r = await api('/api/device/config',{method:'POST',body:JSON.stringify(body)});
  document.getElementById('msg').textContent = r.ok ? 'Saved to T2!' : ('Error: ' + (r.error||'failed'));
  refresh();
}
refresh(); setInterval(refresh, 3000);
</script></body></html>
"""


class SetupHttpServer:
    """Zero-dependency asyncio HTTP server for the local T2 Setup UI & Desktop App API."""

    def __init__(self, cfg: CoreConfig, usb: UsbAutoConnector, host: str = "127.0.0.1", port: int = 8791,
                 env_path: Path | None = None):
        self.cfg = cfg
        self.usb = usb
        self.host = host
        self.port = port
        self.env_path = env_path            # None: choices last until Core restarts
        self._test: asyncio.Task | None = None      # a part of the wake-word test being recorded

    @staticmethod
    def _response(status: str, ctype: str, payload: bytes) -> bytes:
        hdr = (
            f"HTTP/1.1 {status}\r\n"
            f"Content-Type: {ctype}\r\n"
            f"Content-Length: {len(payload)}\r\n"
            "Cache-Control: no-store\r\n"
            "X-Content-Type-Options: nosniff\r\n"
            "Connection: close\r\n\r\n"
        ).encode("ascii")
        return hdr + payload

    def _request_allowed(self, host: str, origin: str, fetch_site: str, method: str, content_type: str) -> tuple[bool, str]:
        hosts = {
            f"{self.host}:{self.port}".lower(),
            f"127.0.0.1:{self.port}",
            f"localhost:{self.port}",
            f"[::1]:{self.port}",
        }
        if host.strip().lower() not in hosts:
            return False, "Invalid Host header"
        if origin:
            origins = {f"http://{h}" for h in hosts}
            if origin.rstrip("/").lower() not in origins:
                return False, "Cross-origin setup requests are not allowed"
        if fetch_site.lower() == "cross-site":
            return False, "Cross-site setup requests are not allowed"
        if method == "POST" and content_type.split(";", 1)[0].strip().lower() != "application/json":
            return False, "POST requests must use application/json"
        return True, ""

    async def _handle_client(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        try:
            req_line = await asyncio.wait_for(reader.readline(), timeout=5.0)
            if not req_line or len(req_line) > 8192:
                return
            parts = req_line.decode("utf-8", errors="ignore").strip().split(" ")
            if len(parts) < 2:
                return
            method, path = parts[0], parts[1].split("?", 1)[0]

            headers: dict[str, str] = {}
            for _ in range(100):
                line = await asyncio.wait_for(reader.readline(), timeout=5.0)
                if not line or line in (b"\r\n", b"\n"):
                    break
                name, sep, value = line.decode("latin-1").partition(":")
                if sep:
                    headers[name.strip().lower()] = value.strip()
            content_len = int(headers.get("content-length", "0"))
            if not 0 <= content_len <= 1_000_000:
                writer.write(self._response("413 Payload Too Large", "application/json", b'{"error":"Invalid content length"}'))
                await writer.drain()
                return

            allowed, error = self._request_allowed(
                headers.get("host", ""), headers.get("origin", ""), headers.get("sec-fetch-site", ""),
                method, headers.get("content-type", ""),
            )
            if not allowed:
                status = "415 Unsupported Media Type" if method == "POST" and error.startswith("POST") else "403 Forbidden"
                writer.write(self._response(status, "application/json", json.dumps({"error": error}).encode()))
                await writer.drain()
                return

            body_bytes = await asyncio.wait_for(reader.readexactly(content_len), timeout=5.0) if content_len > 0 else b""
            try:
                status, ctype, payload = await self.dispatch(method, path, body_bytes)
            except (json.JSONDecodeError, UnicodeDecodeError, ValueError):
                status, ctype, payload = "400 Bad Request", "application/json", b'{"error":"Malformed JSON request"}'
            if method == "OPTIONS":
                payload = b""
            writer.write(self._response(status, ctype, payload))
            await writer.drain()
        except (asyncio.TimeoutError, asyncio.IncompleteReadError, ConnectionError):
            pass
        except Exception:
            log.debug("Setup client request failed", exc_info=True)
        finally:
            writer.close()

    def _save(self, settings: dict[str, str]) -> None:
        if self.env_path is not None:
            update_dotenv(self.env_path, settings)

    async def dispatch(self, method: str, path: str, body: bytes) -> tuple[str, str, bytes]:
        def ok_json(obj: Any, status: str = "200 OK") -> tuple[str, str, bytes]:
            return status, "application/json", json.dumps(obj).encode("utf-8")

        if method == "OPTIONS":
            return "204 No Content", "text/plain", b""

        if method == "GET" and path == "/":
            return "200 OK", "text/html; charset=utf-8", DASHBOARD_HTML.encode("utf-8")

        if method == "GET" and path == "/api/status":
            status = self.usb.status_snapshot()
            # Whether each voice key is configured — never the key itself.
            status["keys"] = {
                "openai": bool(self.cfg.duplex.openai_live.api_key),
                "gemini": bool(self.cfg.duplex.gemini_live.api_key),
            }
            return ok_json(status)

        if method == "GET" and path == "/api/agents":
            agents = await self.usb.refresh_agents()
            return ok_json({
                "active": self.usb.active_agent.public_dict() if self.usb.active_agent else None,
                "agents": [a.public_dict() for a in agents],
            })

        if method == "POST" and path == "/api/agents/select":
            data = json.loads(body or b"{}")
            chosen = await self.usb.select_agent(str(data.get("id", "auto")))
            return ok_json({"ok": True, "active": chosen.public_dict() if chosen else None})

        if method == "POST" and path == "/api/provider":
            data = json.loads(body or b"{}")
            prov = str(data.get("provider", "")).strip()
            if prov not in PROVIDERS:
                return ok_json({"ok": False, "error": "Unsupported provider"}, "400 Bad Request")
            self.cfg.duplex.provider = prov
            try:
                self._save({"DUPLEX_PROVIDER": prov})       # config.py lets this overrule config.toml
            except OSError as e:
                return ok_json({"ok": False, "error": f"Switched, but only until Core restarts: {e}"}, "500 Internal Server Error")
            return ok_json({"ok": True, "provider": prov})

        # Voice API keys: save into Core's .env and take effect on the next session. Keys are
        # never echoed back or logged — this API is loopback-only with origin checks.
        if method == "POST" and path == "/api/keys":
            data = json.loads(body or b"{}")
            updates: dict[str, str] = {}
            env_names = {
                "openai_key": self.cfg.duplex.openai_live.api_key_env or "OPENAI_API_KEY",
                "gemini_key": self.cfg.duplex.gemini_live.api_key_env or "GEMINI_API_KEY",
            }
            for field, env_name in env_names.items():
                value = data.get(field)
                if value is None or value == "":
                    continue
                if not isinstance(value, str) or len(value) > 300 or any(ch.isspace() or ord(ch) < 32 for ch in value):
                    return ok_json({"ok": False, "error": f"Invalid {field}"}, "400 Bad Request")
                os.environ[env_name] = value
                updates[env_name] = value
            prov = data.get("provider")
            if prov is not None:
                if prov not in PROVIDERS:
                    return ok_json({"ok": False, "error": "Unsupported provider"}, "400 Bad Request")
                self.cfg.duplex.provider = prov
                updates["DUPLEX_PROVIDER"] = prov
            if updates:
                try:
                    self._save(updates)
                except OSError as e:
                    return ok_json({"ok": False, "error": f"Couldn't save .env: {e}"}, "500 Internal Server Error")
            return ok_json({
                "ok": True,
                "provider": self.cfg.duplex.provider,
                "keys": {
                    "openai": bool(self.cfg.duplex.openai_live.api_key),
                    "gemini": bool(self.cfg.duplex.gemini_live.api_key),
                },
            })

        if method == "GET" and path == "/api/device/scan":
            sess = self.usb.active_session
            if sess is None:
                return ok_json({"ok": False, "error": "T2 not connected via USB", "networks": []}, "503 Service Unavailable")
            networks = await sess.request_wifi_scan()
            return ok_json({"ok": True, "networks": networks})

        if method == "POST" and path == "/api/device/config":
            sess = self.usb.active_session
            if sess is None:
                return ok_json({"ok": False, "error": "T2 not connected via USB"}, "503 Service Unavailable")
            data = json.loads(body or b"{}")
            ok = await sess.push_config_update(data)
            if ok:
                self.usb.note_config(data)
            return ok_json({"ok": ok})

        # The wake-word test (firmware/tools/wakeword/fair_test.py). The audio stays on this computer.
        if path == "/api/wake-test" and method == "GET":
            test, sess = self._test, self.usb.active_session
            if test is None:
                return ok_json({"state": "none"})
            if not test.done():
                return ok_json({"state": "recording", "seconds": len(sess._recording_buf) / 32000 if sess else 0})
            if test.cancelled() or test.exception():
                return ok_json({"state": "failed", "error": "Stopped" if test.cancelled() else str(test.exception())})
            return ok_json({"state": "saved", "file": str(test.result())})

        if path == "/api/wake-test" and method == "POST":
            sess = self.usb.active_session
            if sess is None:
                return ok_json({"ok": False, "error": "T2 isn't connected over USB"}, "503 Service Unavailable")
            data = json.loads(body or b"{}")
            if data.get("stop"):
                sess.stop_recording.set()
                return ok_json({"ok": True})
            if self._test is not None and not self._test.done():
                return ok_json({"ok": False, "error": "Already recording"}, "409 Conflict")
            kind, seconds = data.get("kind"), float(data.get("seconds", 0))
            cues = [float(c) for c in data.get("cues", [])]
            if kind not in ("names", "talk") or not 0 < seconds <= 3600 or len(cues) > 100 \
                    or not all(0 <= c < seconds for c in cues):
                return ok_json({"ok": False, "error": "Unsupported test"}, "400 Bad Request")
            about = {"kind": kind, "where": str(data.get("where", ""))[:80], "volume": sess.volume_pct}
            self._test = asyncio.create_task(sess.record_fair_test(seconds, cues, about))
            return ok_json({"ok": True})

        return ok_json({"error": "Not found"}, "404 Not Found")

    async def run(self) -> None:
        server = await asyncio.start_server(self._handle_client, self.host, self.port)
        log.info("T2 Setup UI & Desktop API listening on http://%s:%d", self.host, self.port)
        async with server:
            await server.serve_forever()
