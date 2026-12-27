"""CLI entry point for Franklin Core (`python -m franklin`).

Starts:
  1. Franklin Link WebSocket server (for T2 over Wi-Fi)
  2. USB-C auto-connect watcher (plugging T2 into this PC auto-connects to local Hermes/LM Studio/Ollama)
  3. Local Setup Web UI & Desktop App API (http://127.0.0.1:8791)
"""

from __future__ import annotations

import argparse
import asyncio
import logging
from pathlib import Path

from .config import load_config
from .junto import JuntoClient
from .notebook import NOTEBOOK
from .server import run_server
from .setup_ui import SetupHttpServer
from .usb_bridge import UsbAutoConnector
from .wake_confirm import WakeConfirmer


async def _run_all(cfg, enable_usb: bool, usb_port: str, ui_port: int, env_path: Path | None = None) -> None:
    confirmer = WakeConfirmer(cfg.wake, wake_word=cfg.name)
    sessions: set = set()       # live T2 sessions over Wi-Fi and USB, for agent notifications
    tasks = [asyncio.create_task(run_server(cfg, wake_confirmer=confirmer, shared_sessions=sessions))]
    if enable_usb:
        usb = UsbAutoConnector(cfg, fixed_port=usb_port, wake_confirmer=confirmer, sessions=sessions)
        tasks.append(asyncio.create_task(usb.run()))
        if ui_port > 0:
            ui = SetupHttpServer(cfg, usb, host="127.0.0.1", port=ui_port, env_path=env_path)
            tasks.append(asyncio.create_task(ui.run()))
    await asyncio.gather(*tasks)


def main() -> None:
    parser = argparse.ArgumentParser(description="Franklin Core voice server & USB companion for T2")
    parser.add_argument("-c", "--config", default="config.toml", help="Path to config.toml")
    parser.add_argument("--provider", default="", help="Override duplex provider (openai_live | gemini_live)")
    parser.add_argument("--mode", default="", help="Override voice mode (duplex | classic)")
    parser.add_argument("--no-usb", action="store_true", help="Disable USB-C auto-connect watcher & local setup UI")
    parser.add_argument("--usb-port", default="", help="Pin a specific serial device path instead of auto-detecting")
    parser.add_argument("--ui-port", type=int, default=8791, help="Local Setup Web UI / Desktop API port (0 = off)")
    parser.add_argument("-v", "--verbose", action="store_true", help="Enable debug logging")
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)-7s %(name)s: %(message)s",
    )

    if not args.verbose:
        # One line per request buried everything else: Core asks Junto something every few seconds
        for chatty in ("httpx", "httpcore", "websockets.server"):
            logging.getLogger(chatty).setLevel(logging.WARNING)

    cfg = load_config(args.config)
    if args.provider:
        cfg.duplex.provider = args.provider
    if args.mode:
        cfg.voice_mode = args.mode

    env_path = Path(args.config).expanduser().resolve().parent / ".env"
    JuntoClient.held_file = env_path.parent / "held-requests.json"
    NOTEBOOK.use_file(env_path.parent / "notebook.json")
    try:
        asyncio.run(_run_all(cfg, enable_usb=not args.no_usb, usb_port=args.usb_port, ui_port=args.ui_port, env_path=env_path))
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
