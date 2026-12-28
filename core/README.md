# Franklin Core (T2 Companion Server)

Fast, async companion server for T2 rebuilt from scratch for the ESP32-S3:

- **2-Stage Wake Word Verification (`franklin/wake_confirm.py`):** Verifies T2's 1.4 s post-AEC preroll in ~20–70 ms using v1's Nov 24 `franklin.onnx` + `sherpa-onnx` KWS + `silero_vad.onnx` (separate lower threshold during barge-in), rejecting false wakes (`wake_reject`) before any billed GPT-Live/Gemini session opens.
- **"Franklin" in a noisy room (`franklin/wake_net.py`):** `models/franklin_noisy.bin` and `models/franklin_noisy_talk.bin`, if there, get a say together when the other models turn down a "Franklin" T2 heard. They're T2's own kind of network, trained with noise and voices behind the word (`firmware/tools/wakeword/`).
- **Knowing when you're done (`franklin/turn.py`):** With [Smart Turn](https://github.com/pipecat-ai/smart-turn)'s `smart-turn-v3.2-cpu.onnx` ([8.7 MB, BSD-2-Clause](https://huggingface.co/pipecat-ai/smart-turn-v3)) in `models/`, Core judges by how you sound: a finished sentence is answered after 0.6 s of quiet, "the story of the, uh..." gets 2.5 s, and anything in between `end_silence_ms`. Without it, every pause is `end_silence_ms`.
- **Answering your agents (`franklin/approvals.py`):** When an agent in Junto needs approval or asks a question, T2 pulses yellow and ticks once. "Franklin, what needs me?", then "approve", "deny" or your answer. Core decides from the transcript of what you said, after T2 has told you which agent wants what; never from the voice model's say-so or an agent's text. High-risk requests need the Junto app, unless you allow them in Junto's T2 settings (then T2 asks twice).
- **Shared memory (`franklin/remember.py`):** "Remember that...", "forget that...", "what do you know about...?" and "let's check in" (a short evening chat that updates your goals). The memory is Junto's: Markdown files every agent gets a short version of. T2 only saves what you asked it to, in your own words.
- **Interrupting:** say "Franklin" or tap Action, and T2 stops. It doesn't stop or turn down for other voices and noises: that kept going off for nothing. `talk_over = true` under `[duplex]` brings Core's half of it back (T2 turns down for a moment when it may hear someone).
- **Hearing you across the room (`VoiceLevel` in `franklin/audio_util.py`):** your voice is brought to the same loudness near and far before the voice model hears it, going by how loud your "Franklin" was. The model is also told what language you speak (`language` under `[duplex.gemini_live]`) and the names of your agents.
- **Zero-Setup USB Plug-in & PC Agent Auto-Discovery (`franklin/usb_bridge.py`, `franklin/discover.py`):** Plugging T2 into your laptop via USB-C automatically detects T2, discovers the local agent running on your PC (Hermes via `~/.hermes/.env`, LM Studio, Ollama, or OpenAI-compatible local servers), and switches T2 straight onto that PC's agent over USB—even before Wi-Fi is configured.
- **Built-in Setup Web UI & Desktop App API (`http://127.0.0.1:8791`, `franklin/setup_ui.py`):** Scan 2.4 GHz Wi-Fi networks from T2 over USB, save Wi-Fi/Core settings, switch duplex providers, and view/select discovered PC agents. Full protocol & Desktop App contract in [../USB_SETUP_SPEC.md](../USB_SETUP_SPEC.md).
- **Binary PCM + JSON Franklin Link WebSocket:** Streams raw 16 kHz mono PCM both ways with zero base64 overhead on the ESP32.
- **Plug-and-Play Full-Duplex Realtime Models (`franklin/duplex/`):**
  - `openai_live` — OpenAI GPT-Live (`gpt-live-1.1`), with cost-saving idle session close + free follow-up standby window.
  - `gemini_live` — Google Gemini Live (`BidiGenerateContent`), with built-in 24 kHz → 16 kHz resampling, native barge-in, and function calling.
  - Swap providers in one line in `config.toml` (`provider = "openai_live"`, `"gemini_live"` or `"turns"`), with `--provider gemini_live`, or in the setup page, which saves the choice in `.env`.
- **Agent-First Routing (No "Switch to Hermes" Mode):** Small, known tasks (weather via Open-Meteo, timers synced to T2's LED ring, alarms, reminders, time/date, volume, quiet/night mode) execute instantly; practically everything else routes directly to your configured Agent (Hermes or any OpenAI-compatible `/v1/chat/completions` endpoint) with live progress pushed to T2's gold LED ring.
- **Classic mode, turn by turn (`franklin/duplex/turns.py`):** hears the whole request, thinks, then talks, with three small models that are free with the same `GEMINI_API_KEY`: live transcription, Flash-Lite and the live voice. It's a full conversation (follow-ups, interrupting, timers, your agents); answers start 2 to 3 s after you stop talking instead of about 1. Turn it on with `mode = "classic"`, or pick "Turn by turn" in the setup page. It also takes over by itself when the live model can't be reached or is out of quota, with what you already said, so you don't have to ask again.
- **Reading aloud (`franklin/classic.py`):** reminders, updates and late answers go through a chain of voices: Gemini's live voice (no daily limit on the free tier), Google's speech model (10 requests a day there), then the Mac's own voice, which works offline. One that has failed is skipped for a while.

## Voice Commands

In full-duplex sessions (Gemini Live), T2 also understands these device and team commands:

- **Light ring brightness:** "brightness to 60%", "brightness to max", or "dim the lights" sets the ring from 5 to 100% and saves it on T2 (still within its USB power cap).
- **Wake-word recording:** "record wake words" (or "record my voice", "record wake-word samples") records 30 seconds of T2's clean microphone audio — say "Franklin" about eight times — and saves it as `wake-words-YYYYMMDD-HHMMSS.wav` under `[wake] recordings_dir` (default `~/t2-wakeword-data/user/raw`) on the laptop. It only works over USB Link to a laptop running Core; otherwise Franklin says it can't save the recording and nothing starts.
- **Agent updates:** "what happened?", "what's the status?", or "any updates?" says what each agent finished and what came of it, what's still being worked on, and what waits for you, and clears T2's waiting glow. Tapping Action reads the first sentence or two of each. The request and the agent's final message go from this computer to your Core, and to the voice model when you ask; anything that looks like a password or key is left out.
- **When Junto's computer is asleep:** Core keeps the request, tells you so, and passes it on (once) when that computer is back, for up to 12 hours. "Status report" mentions what is still waiting. To reach agents like Dot with your laptop closed, run Junto's outpost next to Core on an always-on machine (Junto's `docs/SERVER.md`) and set `JUNTO_OUTPOST_URL=http://127.0.0.1:8797` in `.env`.
- **Team requests:** "ask fx to fix the tests and Dot what's due this week" sends one request to the Junto team room. fx gets the coding task and pings T2 when done; T2 says "on it" right away, passes on what Dot says meanwhile ("checking your calendar"), and reads its answer in 15–60 seconds, with anything it adds later. "ask Dot …" sends a request to Dot alone. Requires `[junto]` with `JUNTO_TOKEN`. The room, coding agent, default agent, and which agents T2 can talk to are set in Junto's **T2** tab and synced every 30 s (falling back to `JUNTO_TEAM_ROOM` / `JUNTO_CODER`, default `T2 Demo` / `fx`). Core also reports its live status and recent T2 conversations to that tab.
- **Routines (`franklin/routines.py`):** kept in `core/routines.json`, and merged with Junto and your other Cores whenever Junto can be reached.
- **Changing timers:** "pause the timer", "add five minutes to the pasta timer". This needs T2 firmware from December 27, 2026 or later.
- **Named timer cancel:** "cancel the pasta timer" cancels just that timer; "cancel all timers" cancels every timer.
- **Spoken durations:** timers, alarms, and reminders accept number phrases such as "one hundred and five seconds", "1.5 minutes", or "one hour and twenty minutes".

All of this works in classic mode too.

## Quick Start

```bash
cd core
python3 -m venv .venv
.venv/bin/pip install -e ".[dev]"
cp config.example.toml config.toml
cp .env.example .env
# Edit .env: GEMINI_API_KEY is enough for everything T2 hears and says (it's free). OPENAI_API_KEY is for GPT-Live,
# HERMES_API_KEY for your agent, and OPENROUTER_API_KEY only for the [classic] models below.
# Also set a long random T2_CORE_TOKEN; it is required for the default LAN (non-loopback) listener.
.venv/bin/franklin-core
```

Run tests:

```bash
.venv/bin/pytest tests/
```

## Notify me on T2 (MCP)

Any AI agent that supports MCP can ping T2 when it finishes: tell it "notify me on T2 when
you're done". T2 chimes and its ring breathes green until you tap Action, which reads the
agent's one-line note aloud. A failure plays the error chime (and flashes red if T2 is idle).
If T2 is offline, Core holds the note until it reconnects.

1. Add Core's address and token to `core/.env` (the token is Core's `T2_CORE_TOKEN`):

   ```bash
   T2_NOTIFY_URL=wss://your-core-host:8443   # ws://127.0.0.1:8795 when Core runs on this machine
   T2_NOTIFY_TOKEN=...
   ```

   To reach T2 whether it's plugged into this computer or on Wi-Fi, list both Cores, local
   first: `T2_NOTIFY_URL=ws://127.0.0.1:8790,wss://your-core-host:8443`. The note goes to the
   first one T2 is connected to.

2. Print the MCP settings for this machine. The default `json` form works for Claude Desktop,
   Cursor, Gemini CLI and most other apps; `toml` is for Codex. They hold no secrets.

   ```bash
   ./t2-notify-mcp --print-config > t2-notify.mcp.json   # git ignores *.mcp.json
   ./t2-notify-mcp --print-config toml
   ```

3. Add it to an AI app:
   - **Claude Code:** `claude mcp add t2-notify --scope user -- "$PWD/t2-notify-mcp"`
   - **Claude Desktop:** merge the `mcpServers` entry into
     `~/Library/Application Support/Claude/claude_desktop_config.json`, then restart it.
   - **Cursor:** merge it into `~/.cursor/mcp.json`.
   - **Gemini CLI:** merge it into `~/.gemini/settings.json`.
   - **Codex:** paste the `toml` form into `~/.codex/config.toml`.

4. Test without an AI: `./t2-notify-mcp --test "hello from my agent"`.

The agent sees two tools: `notify_t2(message, status="done"|"failed", source)` for a message you
hear, and `update_t2_status(status="started"|"done"|"failed"|"idle", source)`, which only changes
the lights. The server runs on the machine where the AI runs, so web-only assistants (ChatGPT, claude.ai) can't use it yet; they
need a remote MCP URL.

## Agent status on the lights

T2 shows when your agents start and finish work, even if you gave them the work in their own app.
An agent with a side of the ring (Junto → T2 → light strips) uses that side; the rest share the
whole ring.

| Light | Meaning |
|---|---|
| Moving in the agent's color | Working |
| Green | Finished. Tap Action, or ask "what happened?", to hear it and clear it. A task under 10 seconds clears itself after 6. |
| Red | Failed |

These reports never make a sound. T2 chimes for work you asked for through it, and for `notify_t2`.
The reports come from:

- **Junto**, for any agent working there. Nothing to set up; `live_status = false` under `[junto]`
  turns it off.
- **Hooks**, for Claude Code and Codex in their own apps. The app reports every task itself, so
  the agent can't forget. Print the settings, then merge them into the file shown:

  ```bash
  ./t2-notify-mcp --print-config claude-hooks   # ~/.claude/settings.json (needs Claude Code 2.1.335+)
  ./t2-notify-mcp --print-config codex-hooks    # ~/.codex/hooks.json, then approve them with /hooks in Codex
  ```

  They send the event, session id and project folder name, never your prompt or the reply.
- **The `update_t2_status` MCP tool**, for other agents. It depends on the agent remembering to call it.
- **Any script:** `./t2-notify-mcp --status started --source "Backup"`, then `--status done`.

Several sessions of one agent count together: it shows as working until the last one ends. A task
that never reports an end clears after 2 hours (30 minutes over MCP, 20 for a voice request).
