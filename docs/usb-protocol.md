# T2 USB protocol

How T2 talks to a computer over USB-C, and how Franklin Core uses that link. The firmware
(`firmware/main/t2_cli.c`, `t2_usb_link.c`, `t2_usb_dev.c`), Core (`core/franklin/usb_bridge.py`,
`discover.py`, `setup_ui.py`) and Junto's setup wizard (`packages/hub/src/device/` in the
Junto repo) all depend on this, so change them together.

Status: written against firmware 0.1.0. Not yet tested on a real v2.0 board.

## Overview

T2 is a composite USB device (VID `0x303A`, PID `0x4001`, product "T2"), with no driver needed
on macOS, Linux or Windows 10+:

- **A USB speaker and microphone** (USB Audio Class 2.0, 16 kHz, 16-bit, mono each way). It
  shows up as "T2" in macOS Sound settings and in apps like Zoom. Sound from the computer plays
  under T2's own voice and chimes (turned down while T2 talks) and never counts as T2 talking.
  The microphone sends the same echo-cancelled audio Core hears, silent while the mute switch is
  on. macOS may pick T2 as its default input when it's plugged in.
- **A serial port** (CDC-ACM), `/dev/cu.usbmodem<serial>` on macOS, where `<serial>` is from the
  chip's MAC address. Everything below runs on it.

Without USB audio (`usbaudio off`, saved, or Volume Down held while T2 powers up, for that boot)
T2 uses the ESP32-S3's built-in USB Serial/JTAG port (VID `0x303A`, PID `0x1001`) instead, as it
did before. The chip has one USB PHY, so it's one or the other. The serial protocol is the same
on both, and Core and Junto accept any Espressif serial port.

Flashing needs the USB-Serial/JTAG port, which esptool can reset into the bootloader. From the
composite device, open the serial port at 1200 baud (or run `bootloader` on the console) and T2
restarts into the ROM's download mode on USB-Serial/JTAG. `firmware/tools/usb_bootloader.py` does
this and prints the port to flash on. Holding Action while plugging T2 in still works too.

The serial port has two modes:

- **Mode A, the console** (default): a text command line. Humans use it for bring-up
  (`idf.py monitor`), and programs use its `t2cfg` commands to read and change settings.
- **Mode B, USB Link**: binary frames carrying the same messages and audio as the Wi-Fi
  link to Core, so T2 can use the computer it's plugged into instead of Wi-Fi.

## Mode A: `t2cfg` commands

Each command answers with one line starting `@T2 ` followed by JSON. Lines without that
prefix are log output and can be ignored. A command line can be at most 1024 characters.

| Command | Reply |
| --- | --- |
| `t2cfg get` | Device state: `device`, `firmware`, `name`, `state` (while it's `boot` the Wi-Fi networks aren't loaded yet, so ask again), `in_conversation` (someone is talking with the Core it's on, or just said its name), `wifi_ssid` (current/most recently used network), `wifi_connected`, `wifi_networks` (array of remembered SSIDs, up to 8), `core_url`, `core_connected`, `transport` (`usb` or `wifi`), `mode` (`duplex` or `classic`), `volume`, `vol_cap`, `muted`, `quiet`, `night`, `power_tier`, `cc1_mv`, `cc2_mv` |
| `t2cfg scan` | Nearby 2.4 GHz networks: `{"networks":[{"ssid":"…","rssi":-54,"auth":true}, …]}` (up to 16, duplicates removed) |
| `t2cfg set <json>` | `{"ok":true}`, or `{"ok":false,"error":"invalid_json"\|"nvs"}` |
| `usb_link` | `{"usb_link":true}`, then switches to Mode B. `{"usb_link":false,"in_conversation":true}` when someone is talking to T2 over Wi-Fi: ask again later |

`t2cfg set` accepts any of `wifi_ssid`, `wifi_pass`, `core_url`, `core_token`, `mode`
(`duplex`/`classic`) and `volume` (0–100). Settings are saved to flash immediately.
Giving `wifi_ssid` or `wifi_pass` adds/updates that network in the remembered Wi-Fi list
(keeping up to 8; `wifi_ssid`/`wifi_pass` are also kept as the last-configured pair for older
tools) and reconnects Wi-Fi; changing `core_url` or `core_token` reconnects to Core.
At boot T2 tries the remembered networks in most-recently-used order, failing over after each
unsuccessful association. The `wifi list` and `wifi forget <ssid>` console commands manage the list.

A malformed command gets `{"error":"…"}`. The console also has human-only commands such
as `status`, `leds`, `vol`, `tone` and `wifi setup`; run `help` for the list.

## Mode B: USB Link

After printing `@T2 {"usb_link":true}`, T2 turns off its log output (so logs can't corrupt
frames), sends a `hello`, and from then on speaks only in frames:

```
0xA5 0x5A | type | len lo | len hi | payload (0–4096 bytes) | CRC-8
```

- **Length** is 16-bit little-endian, at most 4096.
- **CRC-8** uses polynomial `0x07` (SMBus), initial value 0, over type, both length bytes
  and the payload. A frame with a bad CRC is dropped, and the reader looks for the next
  `0xA5 0x5A`.

| Type | Meaning |
| --- | --- |
| `0x01` JSON | One UTF-8 JSON message, the same messages as the Wi-Fi link (below) |
| `0x02` Audio | Raw 16 kHz mono 16-bit little-endian PCM, both directions. T2 sends at most 1024 bytes per frame. |
| `0x03` Heartbeat | Empty. The computer sends one every second, and T2 echoes it. |
| `0x04` Close | Empty. Ends Mode B. |

T2 leaves Mode B when it gets a Close frame, when it has received nothing for 4.5
seconds (for example, it was unplugged or Core quit), or 0.4 seconds after the computer
goes to sleep. It then turns its logs back on,
prints `@T2 {"usb_link":false}`, and goes back to Mode A.

### Which link T2 uses

T2's Wi-Fi connection to Core stays up the whole time. While Mode B is active, everything
T2 sends goes over USB instead, and the device counts as connected to Core. When Mode B
ends, T2 goes back to sending over Wi-Fi if that connection is up, and sends `hello` there again.

Core can still reach T2 over Wi-Fi during Mode B, for example with a reminder. T2 ignores only the
agent-light messages from there (`task`, `strips`, `strip_state`, `strips_clear`), so its lights
follow one Core at a time; the new `hello` brings them up to date afterwards.

### Messages

Messages are JSON objects with a `type` field, identical on USB and Wi-Fi.

- **T2 to Core:** `hello`, `wake`, `barge_in`, `vad`, `stop`, `mute`, `volume`,
  `read_held`, `wifi_scan_result`, `config_saved`, `timing`, `elsewhere`, `timers`, `reminder_due`
- **Core to T2:** `state`, `live`, `task`, `audio_stop`, `wake_reject`, `sound`,
  `wake_accept`, `set_volume`, `set_brightness`, `set_lights`, `set_quiet`, `set_night`, `timer_add`, `timer_cancel`, `timer_change`, `time`, `reminder_done`, `stream_ctrl`,
  `record_ctrl`, `wifi_scan`, `config_update`, `strips`, `strip_state`, `strips_clear`

`record_ctrl` (`{"recording": true, "seconds": 30}`) is accepted only in USB Link mode. While
recording, T2 suppresses wake detection, barge-in, and VAD while continuing to stream clean
16 kHz post-AEC audio; Core sends `{"recording": false}` when the clip is saved. It auto-closes
if the USB link drops or the window expires. T2 records for 60 s at most, so for the longer parts of the wake-word test
(`firmware/tools/wakeword/fair_test.py`) Core sends it again every 30 s, which carries on without a gap.

T2 sends `volume` (`{"pct": 85}`) when a button changes it, and after a `set_volume` it couldn't follow all the way,
because the USB-C power it gets caps how loud it may be.

`mute` (`{"muted": true}`) means the mute switch changed. It only turns the microphone off: T2 stops sending audio, and
plays the rest of a reply. Core answers what the user had already said and then ends the conversation. Unmuting before
that turns the microphone back on in the same conversation.

`barge_in` means someone talked over T2 during a conversation. T2 only looks for that with the `barge4` setting on; it's off
by default, because T2 turned itself down for every noise. Then T2 finds that out by itself: it learns how
much of its own voice leaks into the mic, turns itself down 18 dB when the mic is louder than that, and
stops if someone is still talking. It then ignores reply audio until Core answers with `audio_stop` (1.5 s
at most), which marks the end of the old reply. Above 65% volume its own voice is too loud in the mics to tell,
so only its name or Action stops it. (T2 holds the peaks of its voice down, because a distorting speaker can't be
cancelled out, but that isn't enough at high volume.) `wake` with `barge_in: true` means T2 heard its name while
talking: it plays on until Core sends `wake_accept` (stop) or `wake_reject` (carry on).

With `talk_over = true` Core listens too, with a speech model, for people too quiet for T2 to notice over its own echo. When it may
have heard one it sends `duck` with `on: true`, and T2 turns itself down 18 dB until `on: false`, `audio_stop`
or 1.5 s later. If the voice is still there, Core sends `audio_stop`. T2 says it can do this with `duck: true`
in `hello`.

T2 sends `elsewhere` over Wi-Fi as USB Link takes over. That Core stays connected, but ends the conversation it was in
and no longer ticks or speaks up when an agent needs the user; the next `hello` ends it. A Core that T2 reaches over
Wi-Fi while it's on USB Link gets a `hello` with `elsewhere: true`, which means the same. T2 also ends a conversation by
itself when it loses its Core or gets another one. `hello` also carries `night`.

A `sound` with `unasked: true` says an agent finished. T2 skips it, and the `tick` for an agent that needs the user,
in quiet and night mode and while its lights are off; the `tick` also while muted. It doesn't announce lost Wi-Fi then
either.

`timing` reports what only T2 can see, for `core/t2_bench.py --timings`: `wake_to_light` (`how`: `instant` or
`checked`) and `interrupt_to_silence` (`how`: `talking` or `name`), both with `ms`; and after each reply
`talk_over`, with `leak_db` (its own voice in the mic, next to the speaker signal) and the number of `dips` and
`stops` since it started. `ref_db` (T2 at its loudest), `room_db` (the room's noise before the reply), `loud_ms`, `voice_ms`, `over_ms` and
`dip_talk_ms` say how far talking got through each check during that reply, to explain a missed interruption.
`near_miss` is a sound that came close to "Franklin" while T2 was idle and didn't wake it, with how sure T2 was in
percent as `ms`: Core only logs it, to explain a missed wake.

An agent's side stays on `working` after T2 stops waiting for its answer out loud, until the answer comes.
`strips` assigns agents to sides of the ring (`slots`: `{slot, r, g, b}` for slot 0=top,
1=right, 2=bottom, 3=left; missing sides clear). `strip_state` sets one side's state
(`working`, `done`, `failed`, `blocked`, `idle`) and `strips_clear` returns every side to idle. Changing a
side's owner or color also returns it to idle, so Core sends its state again. A `done`
side glows green until cleared, and a `blocked` one pulses yellow while its agent waits for the user
(`task` has the same `blocked` state for the whole ring, for an agent without a side); the others keep the normal ring scene.

**Timers, alarms and reminders** live on T2, saved to its flash, so they survive a power cut and don't depend on
which Core is connected. T2 says it keeps them with `schedule: true` in `hello`. It has no clock battery, so Core
answers `hello` with `time` (`unix`, and `tz`, the user's time zone as a POSIX rule such as
`CST6CDT,M3.2.0,M11.1.0`). T2 answers that, and every later change, with `timers`: `items` of `id`, `kind` (`timer`,
`alarm` or `reminder`), `label`, `at` (Unix time), `days`, and `ringing` while it rings. A paused timer has `paused: true`,
`left_s` and `at: 0`.

- `timer_add`: `kind`, `label`, `seconds` from now, and for alarms and reminders `at` (Unix time), which wins once T2's
  clock is set. `days` repeats it: bit 0 is Sunday. T2 keeps 16 at most. (`is_alarm` is for older firmware.)
- `timer_cancel`: an `id`, or every one with this `kind` and `label` (either may be left out).
- `timer_change`: the `id` of a running timer, with `seconds` (what it should have left from now), `paused` (`true` stops
  its countdown, `false` goes on), or both. A paused timer stays paused through a power cut. T2 says it can do this with
  `timer_change: true` in `hello`.
- `reminder_due` (`id`, `kind`, `label`, `late_s`): time to say it out loud. T2 rings timers and alarms by itself, but
  sends this for reminders, and for an alarm more than 30 minutes late or a timer more than 10 (T2 was off). Core
  says it once no one is talking and answers `reminder_done` with the `id`. Until then T2 keeps it, asks again
  every 45 seconds, and with no Core connected chimes every 5 minutes.

An alarm or timer rings for up to 10 minutes; saying T2's name or tapping Action stops it. Its beeps can sound like
the name, so T2 sends `wake` with `barge_in: true` and keeps ringing until `wake_accept`. Anything going off turns the
lights back on if they were off. With the volume under 30%, it starts ringing at 30%. T2 keeps 79 bytes of a label.

**Routines** that start by themselves are reminders on T2 whose label is `Routine: ` and the routine's name. When one is
due, Core runs the routine instead of reading the label out, with T2's microphone off, and answers `reminder_done`. If the
routine was deleted meanwhile, it answers `timer_cancel`.

`set_lights` with `mode: "off"` carries `until`, the Unix time T2 turns them back on by itself: sunrise where the user
is, but never before 6 AM (without it, T2 uses 6 AM). After a conversation that wasn't about the lights, Core sends
`mode: "on"` with `if_off: true`, which leaves a night light alone. `hello` says what the `lights` are: `on`, `night`
or `off`. While they're off, nothing shows at rest: not the agents' lights, a running timer or the mute color. What
agents did meanwhile is there when the lights come back.

`set_brightness` (`pct`, 5-100) is saved. With `until`, which Core adds when someone dims the lights to 50% or less
between 8 PM and 6 AM, it's only for the night: the brightness before it comes back at that Unix time.

`wifi_scan` and `config_update` do the same jobs as `t2cfg scan` and `t2cfg set` once the
port is in Mode B. `config_update` takes the same fields as `t2cfg set` except `volume`
(use `set_volume`), and T2 answers with `config_saved` before applying a Wi-Fi or Core
change, since that change may drop the link it came in on.

## What Core does when T2 is plugged in

Core watches for T2 by default (`--no-usb` turns this off, `--usb-port` pins a port). About
every 1.2 seconds it looks for Espressif serial ports. For each new one it:

1. Sends `t2cfg get` to confirm the device is running T2 firmware. If T2 is `in_conversation` with
   another Core over Wi-Fi, Core leaves it alone and looks again until that's over. It also leaves T2 on Wi-Fi
   while a sleeping Mac is only half awake (screen off, for its own upkeep), if T2 has a Core there.
2. Looks for an AI agent on this computer (below).
3. Sends `usb_link`, then runs the session over USB exactly like a Wi-Fi connection,
   sending a heartbeat every second.

T2 then talks to this computer's Core and agent until it's unplugged. Core keeps a Mac from
going to sleep by itself while someone is talking to T2 (closing the lid still does it). Voice still goes
through the cloud model Core is set up with (GPT-Live, Gemini Live, or classic mode's
smaller Gemini models), so T2 needs the computer to be online. USB only
replaces the device's Wi-Fi hop.

### Agent discovery

Core checks these at the same time and keeps every one that answers, in this order of
preference. The first is used unless one is pinned through the setup API.

1. **Override:** `~/.config/t2/agent.json`, or the `T2_LOCAL_AGENT_URL` environment variable
   (with optional `T2_LOCAL_AGENT_KEY`, `_MODEL`, `_NAME`).
2. **Hermes:** `http://127.0.0.1:<port>/v1`, with the port from `API_SERVER_PORT` in
   `~/.hermes/.env` (default 8642) and the key from `API_SERVER_KEY` there, or the
   `HERMES_API_KEY` environment variable.
3. **Any OpenAI-compatible server** on port 8000 or 3000.
4. **LM Studio** on port 1234, if it has a model loaded (uses the first).
5. **Ollama** on port 11434, if it has a model (uses the first).
6. **Fallback:** the `[agent]` section of `config.toml`.

A server counts as found if `GET /v1/models` answers. Failing that, a `GET /health` on the
server's root also counts. Discovery runs again every time T2 is plugged in, so an agent
started after Core is picked up on the next plug-in.

## Setup API

With USB enabled, Core also serves a setup page and JSON API on `http://127.0.0.1:8791`
(`--ui-port`, 0 turns it off). Junto's setup wizard uses this API when Core is running,
because Core then owns the serial port; otherwise Junto talks to T2 directly with `t2cfg`.

| Endpoint | Does |
| --- | --- |
| `GET /` | The setup page |
| `GET /api/status` | USB port, device info (kept current while T2 is attached), link, discovered agents, the agent in use and the voice provider |
| `GET /api/agents` | Runs discovery again and lists the results |
| `POST /api/agents/select` | Pins an agent by id, or `auto` |
| `POST /api/provider` | Switches the voice provider (`openai_live`, `gemini_live` or `turns`) and saves the choice |
| `GET /api/device/scan` | Wi-Fi scan from the plugged-in T2 (503 if none is attached) |
| `POST /api/device/config` | Sends `wifi_ssid`, `wifi_pass`, `core_url`, `core_token` and `mode` to T2 (503 if none is attached) |

## Core and Junto: agents that take a while

Before asking a cloud agent (Claude, Duet, Grok Bot, Muse, Instinct), Core reads `GET /api/v1/agents/:id/chatgpt`. Its `reach` is
`now` (listening), `wake` (Junto can wake it), `later` (it only looks in by itself) or `no`. For `later` Core doesn't wait; for the
others it waits 30 seconds. After that T2 says so and Core keeps watching the chat for up to 6 hours. The answer then arrives on T2
like any agent's note: a chime and a glow, read out when the user asks. If they asked less than 5 minutes ago, T2 reads it out
right away. An older Junto without `reach` is waited for as before.

An agent can say more than its answer. A message with `meta.ack` is its "on it" line: T2 passes it on and keeps waiting. For other
messages Core checks `recent_runs` in `GET /api/v1/agents/:id`. While the agent still has an open run in that chat, a message of
up to 160 characters is passed on the same way, and a longer one is read as the answer. Core then keeps looking until the run ends (3 minutes at most)
and reads what else comes. Once the run has ended, nothing more is waited for. A Junto that doesn't say gets 2 seconds of quiet instead.

## Core and Junto: T2's history

Core checks in with Junto's hub every 30 s. `GET /api/v1/t2?from=core` returns T2's settings, and
`POST /api/v1/t2/core` reports `{status, conversations}`: the last 40 conversations, each with an `id`, `at`
(ms), `kind` (`agent`, `team`, `notify` or `voice`), `request` and `reply`.

`voice` is a conversation with Franklin itself. It also has `turns`: `[{you, t2}, …]`, at most 30. Core sends it
when the voice link closes, and only while the setting `save_voice` is true (`franklin/voice_log.py` says what's
left out). The hub keeps everything reported, by `id`; one the user deleted there stays deleted when it's reported again.

## Core and Junto: routines

The user's routines are kept by every Core (`core/routines.json`) and by Junto's hub, as entries of `id`, `at` (ms, when it
last changed), `added`, `text` (its name), `steps` and `when` (words: T2 keeps the actual time). `POST /api/v1/t2/routines` with
`{entries}` merges them into the hub's, where the later `at` of an `id` wins, and answers `{entries}` with whatever is newer
there. Core sends all of its entries with every check-in, before it uses a routine while Junto is awake, and after a change.
The app sends just the entry it changed. A deleted one stays as an entry with `gone: true` for 60 days, so that another copy
doesn't bring it back. `GET` returns what isn't gone.

## Core and Junto: "Franklin, stop"

If T2 was talking, that's all "stop" ends, and Core tells Junto nothing. Otherwise it's about the task T2 last passed on: Core
posts `/api/v1/messages/:id/stop` for the message that carried it, and Junto stops the runs that message set off, not other work in
the same chat. The answer's `stopped` lists the agents that were on it. Junto doesn't run Dot, Claude and the like itself, so for them Core
posts a message asking them to stop, and drops the answer if one still comes. With several tasks out, T2 asks which one.

T2's settings (`GET /api/v1/t2?from=core`) list the categories of the user's memory as `memory_files`, for "remember that...".

## Agent reports to Core

Agents don't talk to T2 directly. `core/t2-notify-mcp` opens a WebSocket to Core's `/notify` path
(same address and bearer token as T2), sends one JSON message, reads one reply and closes. Core
turns it into the `task`, `strip_state` and `sound` messages above.

- A message for the user: `{"type":"notify","status":"done|failed","source":"Codex","message":"...","task":"...","queue":true}`.
  With `queue` true, Core keeps it until T2 connects.
- An automatic status, lights only:
  `{"type":"agent_status","status":"started|done|failed|idle","source":"Codex","task":"hook:<session>","where":"t2","detail":"..","at":<ms>}`.
  `detail` is the request when it starts and the outcome when it ends, for "status report". The hooks fill it in from the
  user's prompt and the agent's final message, without code, tables or anything that looks like a password or key.
  `task` tells an agent's sessions apart, `where` is the project folder's name, and `at` is the
  sender's clock, so a late `started` can't undo a `done`.

The reply is `{"ok":true,"delivered":<T2s reached>,"queued":false}`. An invalid message closes the
connection with code 4400.
