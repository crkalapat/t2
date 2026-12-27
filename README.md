# T2

T2 is a smart speaker for your AI agents. It sits on your desk: say "Franklin" and talk to your
agents without going to your computer or picking up your phone. It's the second version of
Tesseract, redesigned from scratch to be cheap and quick to build: no screen, no Raspberry Pi, just
one custom board in its own enclosure.

## What it does

- **Talk to your agents.** Say "Franklin" and ask. Quick questions are answered right away by a
  live voice model (Gemini Live). Bigger requests go to your agent: Hermes, or any agent in
  [Junto](https://github.com/crkalapat/junto), such as Claude Code, Codex, fx or ChatGPT's Dot.
- **Coding agents ping you when they're done.** Ask a coding agent for something and walk away.
  When it finishes, T2 chimes and its ring breathes green. Tap the Action button to hear its
  one-line summary. Any agent that supports MCP can do this with the `notify_t2` tool.
- **Works anywhere it gets power.** Plug it into a wall outlet and it talks over Wi-Fi to Franklin
  Core in the cloud. Plug it into a laptop and it talks to Core on that laptop over the USB-C
  cable, using the agents that run there.
- **A USB speaker and microphone.** Plugged into a computer, T2 shows up as "T2" in its sound
  settings, so calls and music can use it. No driver needed.
- **Device controls by voice.** Timers, alarms and reminders (kept on T2, so they survive a power cut), weather, volume, brightness, do not disturb,
  a night light, and "good night" (the lights fade out). Timers can be paused or given more time.
- **Lists and routines.** "Add milk to my shopping list", or "when I say movie time, dim the lights and turn on do not
  disturb". A routine can also start by itself, such as every weekday at 7. Both can be changed in Junto too.
- **Sleep sounds.** Rain, ocean, fire, fan, and white, pink or brown noise, with a sleep timer. T2 makes them itself, so
  they go on without Wi-Fi.
- **Privacy switch.** A hardware mute latch physically cuts power to the microphones.

## Hardware

Designed in KiCad, fabricated and assembled by JLCPCB (four layers, 159 parts, all on top).

| Part | What |
| --- | --- |
| MCU | ESP32-S3-WROOM-1U-N16R8: 16 MB flash, 8 MB PSRAM, Wi-Fi |
| Microphones | 2 × MSM381AKT003, on an ES7210 ADC with a hardware echo reference |
| Speaker | ES8311 DAC, PAM8302A amplifier, 40 mm speaker |
| Lights | 15 × SK6812MINI-012 around the edge |
| Controls | Action, Volume Up, Volume Down, and a mute latch with its own LED |
| Power | USB-C; T2 reads the CC pins and limits LED current and volume to what the supply can give |

## How it works

```
 T2 (ESP32-S3)                    Franklin Core (Python)               Agents
 wake word "Franklin"  ──Wi-Fi──▶  confirms the wake word     ──▶   Hermes
 mic + echo cancelling    or      Gemini Live voice                 Junto: Claude Code,
 speaker, light ring   ──USB-C──▶  tools: timers, lights, ...          Codex, fx, Dot
                                   ◀── notify_t2 (MCP) ─────────────  any MCP agent
```

1. T2 listens for "Franklin" on the device, and sends Core the last 1.4 seconds of audio.
2. Core double-checks the wake word, so a TV saying "frankly" doesn't open a session.
3. Core opens a live voice session. Quick answers come straight back; agent requests are handed
   off, and the session closes a few seconds after you stop talking.
4. When an agent finishes later, it calls `notify_t2` and T2 lights up.

## Repository

| Folder | What |
| --- | --- |
| [`pcb/`](pcb) | KiCad schematic and board, plus JLCPCB production files |
| [`firmware/`](firmware) | ESP-IDF firmware: audio, wake word, lights, Wi-Fi and USB links ([README](firmware/README.md)) |
| [`core/`](core) | Franklin Core, the server T2 talks to, and the T2 notify MCP server ([README](core/README.md)) |
| [`docs/`](docs) | The USB protocol between T2 and Core |
| [`JOURNAL.md`](JOURNAL.md) | The build log |

## Quick start

**Core** (on a server, or on your laptop for USB mode):

```bash
cd core
python3 -m venv .venv && .venv/bin/pip install -e ".[dev]"
cp config.example.toml config.toml && cp .env.example .env   # add your API keys and a T2_CORE_TOKEN
.venv/bin/franklin-core
```

**Firmware** (ESP-IDF 5.4):

```bash
cd firmware
idf.py build
idf.py -p /dev/cu.usbmodem* flash
```

Then set T2's Wi-Fi and Core address over its USB console (`wifi <ssid> <password>`,
`server <wss://...> <token>`) or its setup page.

**Notify me on T2:** see [core/README.md](core/README.md#notify-me-on-t2-mcp) to add `notify_t2`
to Claude Code, Codex, Cursor or any other MCP app.

## Status

T2 is at its first board revision (EVT, December 2026), and its enclosure is done. It works end to
end: wake word, live voice, agents through Hermes and Junto, agent notifications, and both the
Wi-Fi and USB-C links.

Next up:

- **Stronger security:** a password on the setup network, and tighter handling of Core's tokens and
  connections.
- **Wake word detection improvement:** more training data and a better "Franklin" model, so it catches quiet and far-off
  wakes and ignores sound-alikes.
