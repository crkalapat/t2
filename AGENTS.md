# T2: notes for coding agents

T2 is a voice device for the AI agents people already run: a smart speaker for your agents. It does
not run agents itself. When a design choice is unclear, pick the one that makes several agents
easier to manage hands-free.

## Layout

| Path | What it is |
|---|---|
| `firmware/` | ESP-IDF C for the ESP32-S3 (`main/`), and wake-word training tools (`tools/wakeword/`) |
| `core/` | Franklin Core, the Python server T2 talks to (`franklin/`, `tests/`) |
| `core/t2-notify-mcp` | MCP server and command that agents use to reach T2 |
| `docs/usb-protocol.md` | The messages between T2 and Core |
| `pcb/`, `tools/` | The board, and scripts that check it |

The companion app, **Junto** (agent group chat and T2's settings), is a separate private repo,
`crkalapat/junto`, usually checked out at `~/CS/Software/Personal Projects/junto`. Core signs in to
its hub as a paired device: see `core/franklin/junto.py` here and the `/api/v1/t2` routes in
Junto's `packages/hub/src/server.ts`.

## Build and test

```sh
core/.venv/bin/pytest core/tests                # Core
cd firmware && idf.py build                     # firmware (ESP-IDF 5.4)
idf.py -p "$(python tools/usb_bootloader.py)" app-flash   # keeps saved Wi-Fi and settings; ask first
```

Some wake-word tests use macOS `say` and are skipped elsewhere.

T2 is a USB speaker + microphone + serial port (`firmware/main/t2_usb_dev.c`), so esptool can't
reset it directly: `tools/usb_bootloader.py` restarts it into the ROM bootloader and prints that
port. Stop the Mac's Core first, since it holds T2's serial port. To play a test sound on T2 use
`say -a T2 "..."` (or its ID from `say -a '?'`); for the laptop, name its speakers. Never use the
default output: the user may be wearing headphones.

## Rules

1. Ask before pushing, flashing T2, deploying to a server, or adding a paid service.
2. Never print, commit or log API keys, tokens or Wi-Fi passwords. They live in `core/.env` and
   `core/config.toml`, which git ignores.
3. Don't touch `pcb/` or any CAD. The owner does it by hand.
4. You can't hear or see T2. For audio, lights or buttons, write a short numbered hardware test and
   wait for the results. Never mark a hardware check as passed yourself.
5. If a message changes between T2, Core and Junto, update `docs/usb-protocol.md`, both sides of the
   link, and the tests together.
6. Run the tests for whatever you touched.
7. Extend what exists instead of rebuilding it. If a plan disagrees with the code, trust the code
   and say so.
