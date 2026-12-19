"""T2 notify: a tiny MCP server (stdio) that lets any AI agent ping T2 when it finishes.

Tell your agent "notify me on T2 when you're done". It calls the `notify_t2` tool, Franklin Core
chimes T2 and its ring breathes green until you tap Action, which reads the agent's note aloud.

Run it as an MCP stdio server (core/t2-notify-mcp wraps this with Core's venv):

    python -m franklin.notify_mcp

Print MCP settings to paste into any AI app: `t2-notify-mcp --print-config [json|toml]`.
Send a test ping: `t2-notify-mcp --test "hello"`.

Settings come from the environment, falling back to core/.env:

    T2_NOTIFY_URL     Core's address (default ws://127.0.0.1:8795; wss:// for a remote Core).
                      Several, comma-separated, are tried in order until one has T2 connected,
                      e.g. this laptop's Core (T2 on USB) and then the cloud Core (T2 on Wi-Fi).
    T2_NOTIFY_TOKEN   Core's bearer token (falls back to T2_CORE_TOKEN)
    T2_NOTIFY_SOURCE  Default name spoken for the agent, e.g. "Claude Code"

It speaks plain JSON-RPC over stdin/stdout (one message per line), so it needs no MCP SDK.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

from websockets.sync.client import connect

from .config import _load_dotenv

PROTOCOL_VERSION = "2025-06-18"

TOOL = {
    "name": "notify_t2",
    "title": "Notify me on T2",
    "description": (
        "Let the user know on their T2 desk device that you finished. T2 chimes and its light "
        "ring breathes green until they tap it, then it reads your message aloud. Call this once, "
        "at the very end, when the user asked to be notified on T2 (\"notify me on T2\", \"ping my "
        "T2 when done\"). Keep the message to one short spoken sentence about the outcome."
    ),
    "inputSchema": {
        "type": "object",
        "properties": {
            "message": {
                "type": "string",
                "description": "One short sentence T2 reads aloud, e.g. \"the tests pass and the PR is open\".",
            },
            "status": {
                "type": "string",
                "enum": ["done", "failed"],
                "description": "done (green glow, chime) or failed (red flash, then the glow). Default done.",
            },
            "source": {
                "type": "string",
                "description": "Your name as T2 should say it, e.g. \"Claude Code\". Optional.",
            },
        },
        "required": ["message"],
    },
}


def _settings() -> tuple[list[str], str, str]:
    _load_dotenv(Path(__file__).resolve().parent.parent / ".env")
    raw = os.environ.get("T2_NOTIFY_URL", "").strip() or "ws://127.0.0.1:8795"
    urls = [u.strip().rstrip("/") + "/notify" for u in raw.split(",") if u.strip()]
    token = (os.environ.get("T2_NOTIFY_TOKEN", "") or os.environ.get("T2_CORE_TOKEN", "")).strip()
    source = os.environ.get("T2_NOTIFY_SOURCE", "").strip() or "Your agent"
    return urls, token, source


def _send_one(url: str, headers: dict | None, note: dict, timeout: float) -> dict:
    with connect(url, additional_headers=headers, open_timeout=timeout, close_timeout=3) as ws:
        ws.send(json.dumps(note))
        return json.loads(ws.recv(timeout=10))


def send_notification(message: str, status: str = "done", source: str = "") -> dict:
    """Deliver to the first Core that has T2 connected. Only the last one queues the note if T2
    is offline everywhere, so it never lights up twice."""
    urls, token, default_source = _settings()
    headers = {"Authorization": f"Bearer {token}"} if token else None
    note = {"type": "notify", "status": status if status in ("done", "failed") else "done",
            "source": source.strip() or default_source, "message": message.strip()}
    last_error: Exception | None = None
    for i, url in enumerate(urls):
        final = i == len(urls) - 1
        try:
            # A Core that isn't running here fails fast; only the last one gets the full wait
            reply = _send_one(url, headers, dict(note, queue=final), 10 if final else 3)
        except Exception as e:  # noqa: BLE001 - try the next Core
            last_error = e
            continue
        if reply.get("delivered") or final:
            return reply
    raise last_error or RuntimeError("No Core address configured")


def _call_tool(args: dict) -> dict:
    try:
        reply = send_notification(str(args.get("message", "")), str(args.get("status", "done")),
                                  str(args.get("source", "")))
    except Exception as e:  # noqa: BLE001 - the agent gets the reason as text
        return {"content": [{"type": "text", "text": f"Couldn't reach T2's Core: {type(e).__name__}: {e}"}],
                "isError": True}
    if reply.get("queued"):
        text = "T2 is offline right now; Core will light it up as soon as it reconnects."
    else:
        text = "T2 notified: it chimed and is glowing until the user taps it."
    return {"content": [{"type": "text", "text": text}], "isError": not reply.get("ok", False)}


def _handle(req: dict) -> dict | None:
    method, rid = req.get("method"), req.get("id")
    if rid is None:
        return None                                    # Notifications need no reply
    if method == "initialize":
        asked = (req.get("params") or {}).get("protocolVersion") or PROTOCOL_VERSION
        result = {"protocolVersion": asked, "capabilities": {"tools": {}},
                  "serverInfo": {"name": "t2-notify", "version": "1.0.0"}}
    elif method == "tools/list":
        result = {"tools": [TOOL]}
    elif method == "tools/call":
        params = req.get("params") or {}
        if params.get("name") != TOOL["name"]:
            return {"jsonrpc": "2.0", "id": rid, "error": {"code": -32602, "message": "Unknown tool"}}
        result = _call_tool(params.get("arguments") or {})
    elif method == "ping":
        result = {}
    else:
        return {"jsonrpc": "2.0", "id": rid, "error": {"code": -32601, "message": f"Unknown method {method}"}}
    return {"jsonrpc": "2.0", "id": rid, "result": result}


def print_config(fmt: str = "json") -> None:
    """Print ready-to-paste MCP settings that launch this server on this machine."""
    launcher = str(Path(__file__).resolve().parent.parent / "t2-notify-mcp")
    if fmt == "toml":                                   # Codex: ~/.codex/config.toml
        print(f'[mcp_servers.t2-notify]\ncommand = {json.dumps(launcher)}\nargs = []')
    else:                                               # Claude, Cursor, Gemini CLI, Windsurf...
        print(json.dumps({"mcpServers": {"t2-notify": {"command": launcher, "args": []}}}, indent=2))


def main() -> None:
    if len(sys.argv) > 1 and sys.argv[1] == "--print-config":
        print_config(sys.argv[2] if len(sys.argv) > 2 else "json")
        return
    if len(sys.argv) > 1 and sys.argv[1] == "--test":
        print(send_notification(" ".join(sys.argv[2:]) or "this is a test notification", source="T2 notify"))
        return
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            req = json.loads(line)
        except ValueError:
            resp = {"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": "Parse error"}}
        else:
            resp = _handle(req) if isinstance(req, dict) else None
        if resp is not None:
            sys.stdout.write(json.dumps(resp) + "\n")
            sys.stdout.flush()


if __name__ == "__main__":
    main()
