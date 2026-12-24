"""T2 for AI agents: a tiny MCP server (stdio), and a command for hooks and scripts.

Two things an agent can tell T2:

- `notify_t2`: a message for the user ("notify me on T2 when you're done"). T2 chimes and glows
  green until they tap Action, which reads the message aloud.
- `update_t2_status`: it started or finished a task. Only the lights change: the agent's own side
  of the ring if it has one in Junto's T2 tab, otherwise the whole ring.

Run it as an MCP stdio server (core/t2-notify-mcp wraps this with Core's venv):

    python -m franklin.notify_mcp

Settings to paste into an AI app:  t2-notify-mcp --print-config [json|toml|claude-hooks|codex-hooks]
Send a test ping:                  t2-notify-mcp --test "hello"
Report a status from any script:   t2-notify-mcp --status started|done|failed|idle --source "Backup" [--task ID] [message]
Report from Claude Code or Codex:  t2-notify-mcp --hook "Claude Code"   (their hook runs this, JSON on stdin)

Hooks are the reliable way: the app itself reports every task, so the agent can't forget. Only the
event, session id and project folder name are sent, never the prompt or the reply.

Settings come from the environment, falling back to core/.env:

    T2_NOTIFY_URL     Core's address (default ws://127.0.0.1:8795; wss:// for a remote Core).
                      Several, comma-separated, are tried in order until one has T2 connected,
                      e.g. this laptop's Core (T2 on USB) and then the cloud Core (T2 on Wi-Fi).
                      Statuses go to all of them, so T2 is right whichever one it is on.
    T2_NOTIFY_TOKEN   Core's bearer token (falls back to T2_CORE_TOKEN)
    T2_NOTIFY_SOURCE  Default name spoken for the agent, e.g. "Claude Code"

It speaks plain JSON-RPC over stdin/stdout (one message per line), so it needs no MCP SDK.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shlex
import sys
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from websockets.sync.client import connect

from .config import _load_dotenv

PROTOCOL_VERSION = "2025-06-18"
STATUSES = ("started", "done", "failed", "idle")
SOURCE_ARG = {
    "type": "string",
    "description": "Your name as T2 should say it, e.g. \"Claude Code\". Optional.",
}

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
            "source": SOURCE_ARG,
        },
        "required": ["message"],
    },
}

STATUS_TOOL = {
    "name": "update_t2_status",
    "title": "Show my status on T2",
    "description": (
        "Show on the lights of the user's T2 desk device that you are working. You don't need to be "
        "asked: call it with status \"started\" when you begin a task that will take more than about "
        "ten seconds, and with \"done\" or \"failed\" when it ends (\"idle\" if it was cancelled). "
        "Always end what you started. Skip it for quick answers, and if hooks already report your "
        "status. To send the user a message, use notify_t2 instead."
    ),
    "inputSchema": {
        "type": "object",
        "properties": {
            "status": {"type": "string", "enum": list(STATUSES)},
            "detail": {"type": "string", "description": "One sentence: what you're working on, or what came of it. The user hears it when they ask for a status report."},
            "source": SOURCE_ARG,
        },
        "required": ["status"],
    },
}

# What each hook event of Claude Code and Codex says about the agent (they share these names)
HOOK_EVENTS = {
    "UserPromptSubmit": "started",
    "Stop": "done",
    "StopFailure": "failed",
    "Interrupt": "idle",
    "SessionEnd": "idle",
}

_session_task = f"mcp:{uuid.uuid4().hex[:12]}"      # one MCP server process = one agent session
_open_source: str | None = None                     # who started a task here and hasn't ended it
_client_name = ""


def _settings() -> tuple[list[str], str, str]:
    _load_dotenv(Path(__file__).resolve().parent.parent / ".env")
    raw = os.environ.get("T2_NOTIFY_URL", "").strip() or "ws://127.0.0.1:8795"
    urls = [u.strip().rstrip("/") + "/notify" for u in raw.split(",") if u.strip()]
    token = (os.environ.get("T2_NOTIFY_TOKEN", "") or os.environ.get("T2_CORE_TOKEN", "")).strip()
    source = os.environ.get("T2_NOTIFY_SOURCE", "").strip() or _client_name or "Your agent"
    return urls, token, source


def _send_one(url: str, headers: dict | None, note: dict, timeout: float) -> dict:
    with connect(url, additional_headers=headers, open_timeout=timeout, close_timeout=3) as ws:
        ws.send(json.dumps(note))
        return json.loads(ws.recv(timeout=10))


def send_notification(message: str, status: str = "done", source: str = "", task: str = "") -> dict:
    """Deliver to the first Core that has T2 connected. Only the last one queues the note if T2
    is offline everywhere, so it never lights up twice."""
    urls, token, default_source = _settings()
    headers = {"Authorization": f"Bearer {token}"} if token else None
    note = {"type": "notify", "status": status if status in ("done", "failed") else "done",
            "source": source.strip() or default_source, "message": message.strip()}
    if task:
        note["task"] = task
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


def send_status(status: str, source: str = "", task: str = "", message: str = "", where: str = "",
                detail: str = "") -> dict:
    """Tell every Core that an agent started or finished: each keeps its own picture, so T2 is
    right whichever one it's connected to. Raises only if none could be reached."""
    if status not in STATUSES:
        raise ValueError(f"status must be one of {', '.join(STATUSES)}")
    urls, token, default_source = _settings()
    headers = {"Authorization": f"Bearer {token}"} if token else None
    note = {"type": "agent_status", "status": status, "source": source.strip() or default_source,
            "task": task, "message": message.strip(), "where": where, "detail": gist(detail), "at": int(time.time() * 1000)}

    def send(url: str) -> dict | Exception:
        try:
            return _send_one(url, headers, note, 6)
        except Exception as e:  # noqa: BLE001 - usually this computer's Core isn't running
            return e

    with ThreadPoolExecutor(max_workers=len(urls)) as pool:
        replies = list(pool.map(send, urls))
    reached = [r for r in replies if isinstance(r, dict)]
    if not reached:
        raise replies[-1]                               # type: ignore[misc]
    return {"ok": True, "delivered": sum(int(r.get("delivered") or 0) for r in reached)}


_SECRET = re.compile(
    r"(?i)\b(pass(?:word|phrase|code)?|secret|token|api[ _-]?key|pin)\b(\s*(?:is|[:=])\s*)\S+"        # password: hunter2
    r"|\b(?=[\w-]*\d)(?=[\w-]*[A-Za-z])[\w-]{20,}\b"                                            # sk-ant-..., ghp_...
    r"|\b[\w.+-]+://[^\s:/@]+:[^\s@]+@")                                                         # user:password@host


def gist(text: str, limit: int = 900) -> str:
    """The start of a message as plain sentences, without the code, tables and markup nobody can listen to"""
    text = re.sub(r"```.*?(```|$)", " ", text or "", flags=re.S)
    text = _SECRET.sub(lambda m: f"{m[1]}{m[2]}(hidden)" if m[1] else "(hidden)", text)
    text = re.sub(r"!?\[([^\]]*)\]\([^)]*\)", r"\1", text)
    lines = []
    for line in text.splitlines():
        line = re.sub(r"^\s*(?:#{1,6}|>|[-*+]|\d+[.)])\s+", "", line).strip()
        if not line or line.startswith("|") or re.fullmatch(r"[-=*_ ]+", line):
            continue
        line = re.sub(r"[*`]|(?<!\w)_|_(?!\w)", "", line)
        lines.append(line if line[-1:] in ".!?:;," else line + ".")
    text = " ".join(" ".join(lines).split())
    if len(text) <= limit:
        return text
    end = max(text.rfind(mark, 0, limit) for mark in (". ", "! ", "? "))
    return text[:end + 1] if end > limit // 3 else text[:limit].rsplit(" ", 1)[0] + "..."


def hook_report(event: dict, source: str) -> dict | None:
    """The status a Claude Code or Codex hook event stands for, or None if T2 shouldn't change."""
    status = HOOK_EVENTS.get(str(event.get("hook_event_name", "")))
    if status is None or event.get("agent_id"):
        return None                                     # a subagent's events aren't the user's task
    if status == "done" and any(
            isinstance(t, dict) and "agent" in str(t.get("type", "")) and t.get("status") in (None, "running", "pending")
            for t in event.get("background_tasks") or []):
        return None                                     # paused until its subagents report back
    report = {"status": status, "source": source, "task": f"hook:{event.get('session_id') or 'default'}"}
    if status in ("done", "failed"):
        report["where"] = os.path.basename(str(event.get("cwd") or "").rstrip("/"))
    if status == "failed":
        report["message"] = str(event.get("error") or "").replace("_", " ")
    # What it was asked and what came of it, for "status report"
    words = str(event.get({"started": "prompt", "done": "last_assistant_message"}.get(status, "")) or "")
    if words and not words.lstrip().startswith("<"):    # not something the app itself put in
        report["detail"] = gist(words, 300 if status == "started" else 900)
    return report


def run_hook(source: str) -> None:
    """Read one hook event and report it from a background process: a hook must never slow the
    agent down, fail it, or print anything (some hooks add their output to the prompt)."""
    try:
        event = json.loads(sys.stdin.read() or "{}")
        report = hook_report(event, source) if isinstance(event, dict) else None
        if report is None:
            return
        if os.fork():
            return
        os.setsid()
        null = os.open(os.devnull, os.O_RDWR)
        for fd in (0, 1, 2):
            os.dup2(null, fd)
        try:
            send_status(**report)
        finally:
            os._exit(0)
    except Exception:  # noqa: BLE001 - see above
        return


def _text(text: str, error: bool = False) -> dict:
    return {"content": [{"type": "text", "text": text}], "isError": error}


def _call_tool(name: str, args: dict) -> dict:
    global _open_source
    source = str(args.get("source", ""))
    try:
        if name == STATUS_TOOL["name"]:
            status = str(args.get("status", ""))
            reply = send_status(status, source, _session_task, detail=str(args.get("detail", "")))
            _open_source = (source or _settings()[2]) if status == "started" else None
            return _text("T2 shows it." if reply.get("delivered") else "Saved; T2 is offline right now.")
        reply = send_notification(str(args.get("message", "")), str(args.get("status", "done")), source,
                                  _session_task)
        _open_source = None
    except Exception as e:  # noqa: BLE001 - the agent gets the reason as text
        return _text(f"Couldn't reach T2's Core: {type(e).__name__}: {e}", error=True)
    if reply.get("queued"):
        text = "T2 is offline right now; Core will light it up as soon as it reconnects."
    else:
        text = "T2 notified: it chimed and is glowing until the user taps it."
    return _text(text, error=not reply.get("ok", False))


def _handle(req: dict) -> dict | None:
    global _client_name
    method, rid = req.get("method"), req.get("id")
    if rid is None:
        return None                                    # Notifications need no reply
    params = req.get("params") or {}
    if method == "initialize":
        client = params.get("clientInfo") or {}
        _client_name = str(client.get("title") or client.get("name") or "")[:60]
        asked = params.get("protocolVersion") or PROTOCOL_VERSION
        result = {"protocolVersion": asked, "capabilities": {"tools": {}},
                  "serverInfo": {"name": "t2-notify", "version": "1.1.0"}}
    elif method == "tools/list":
        result = {"tools": [TOOL, STATUS_TOOL]}
    elif method == "tools/call":
        if params.get("name") not in (TOOL["name"], STATUS_TOOL["name"]):
            return {"jsonrpc": "2.0", "id": rid, "error": {"code": -32602, "message": "Unknown tool"}}
        result = _call_tool(params["name"], params.get("arguments") or {})
    elif method == "ping":
        result = {}
    else:
        return {"jsonrpc": "2.0", "id": rid, "error": {"code": -32601, "message": f"Unknown method {method}"}}
    return {"jsonrpc": "2.0", "id": rid, "result": result}


def _hooks_config(source: str, events: tuple[str, ...]) -> dict:
    launcher = str(Path(__file__).resolve().parent.parent / "t2-notify-mcp")
    hook = {"type": "command", "command": f"{shlex.quote(launcher)} --hook {shlex.quote(source)}", "timeout": 10}
    return {"hooks": {event: [{"hooks": [hook]}] for event in events}}


def print_config(fmt: str = "json") -> None:
    """Print ready-to-paste settings that launch this program on this machine."""
    launcher = str(Path(__file__).resolve().parent.parent / "t2-notify-mcp")
    if fmt == "toml":                                   # Codex: ~/.codex/config.toml
        print(f'[mcp_servers.t2-notify]\ncommand = {json.dumps(launcher)}\nargs = []')
    elif fmt == "claude-hooks":                         # ~/.claude/settings.json
        print(json.dumps(_hooks_config("Claude Code", tuple(HOOK_EVENTS)), indent=2))
    elif fmt == "codex-hooks":                          # ~/.codex/hooks.json
        print(json.dumps(_hooks_config("Codex", ("UserPromptSubmit", "Stop", "Interrupt")), indent=2))
    else:                                               # Claude, Cursor, Gemini CLI, Windsurf...
        print(json.dumps({"mcpServers": {"t2-notify": {"command": launcher, "args": []}}}, indent=2))


def serve_stdio() -> None:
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
    if _open_source is not None:                       # the app closed mid-task
        try:
            send_status("idle", _open_source, _session_task)
        except Exception:  # noqa: BLE001
            pass


def main() -> None:
    parser = argparse.ArgumentParser(prog="t2-notify-mcp", description="Reach T2 from an AI agent or script.")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--print-config", nargs="?", const="json",
                       choices=["json", "toml", "claude-hooks", "codex-hooks"])
    group.add_argument("--test", nargs="*", metavar="WORD")
    group.add_argument("--status", choices=STATUSES)
    group.add_argument("--hook", metavar="NAME")
    parser.add_argument("--source", default="")
    parser.add_argument("--task", default="")
    parser.add_argument("message", nargs="*")
    args = parser.parse_args()
    if args.print_config:
        print_config(args.print_config)
    elif args.test is not None:
        print(send_notification(" ".join(args.test) or "this is a test notification", source="T2 notify"))
    elif args.hook:
        run_hook(args.hook)
    elif args.status:
        print(send_status(args.status, args.source, args.task, " ".join(args.message)))
    else:
        serve_stdio()


if __name__ == "__main__":
    main()
