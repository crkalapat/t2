"""Automatic USB-C plug-in bridge for T2 (implements USB_SETUP_SPEC.md).

Watches for T2's serial port: by default the CDC-ACM port of its composite USB
speaker + microphone + serial device (VID 0x303A, PID 0x4001), or the ESP32-S3's
USB-Serial/JTAG port (PID 0x1001) when T2 runs without USB audio. When T2 is
plugged into this PC:
  1. Probes device status via `t2cfg get`
  2. Automatically discovers the best local AI agent on this PC (e.g. Hermes)
  3. Enters framed binary USB Link mode (`usb_link`)
  4. Runs a full T2DeviceSession directly over USB-C (16 kHz PCM + JSON)
     routed straight to the PC's agent — zero Wi-Fi or manual config needed!
"""

from __future__ import annotations

import asyncio
import json
import logging
import struct
import threading
import time
from typing import Any

import serial
from serial.tools import list_ports

from .agent import AgentClient
from .awake import half_asleep
from .config import CoreConfig
from .discover import DiscoveredAgent, discover_local_agents
from .server import T2DeviceSession
from .skills import LocalSkills
from .wake_confirm import WakeConfirmer

log = logging.getLogger("franklin.usb")

USB_SYNC = b"\xA5\x5A"
USB_TYPE_JSON = 0x01
USB_TYPE_AUDIO = 0x02
USB_TYPE_HEARTBEAT = 0x03
USB_TYPE_CLOSE = 0x04

ESPRESSIF_VID = 0x303A
USB_AUDIO_BYTES_PER_S = 16000 * 2   # 16 kHz mono PCM16, as T2 plays it
USB_AUDIO_LEAD_S = 0.5             # how far ahead of playback to send (fits T2's RX buffer)
ESP32S3_JTAG_PID = 0x1001
T2_USB_AUDIO_PID = 0x4001          # T2 as a USB speaker + microphone, with its serial port


def crc8_smbus(data: bytes) -> int:
    crc = 0
    for byte in data:
        crc ^= byte
        for _ in range(8):
            crc = ((crc << 1) ^ 0x07) & 0xFF if (crc & 0x80) else (crc << 1) & 0xFF
    return crc


def encode_usb_frame(frame_type: int, payload: bytes = b"") -> bytes:
    header = struct.pack("<BH", frame_type, len(payload))
    crc = crc8_smbus(header + payload)
    return USB_SYNC + header + payload + bytes([crc])


class FrameDecoder:
    """Incremental parser for Mode B binary USB Link frames."""

    def __init__(self) -> None:
        self._buf = bytearray()

    def feed(self, chunk: bytes) -> list[tuple[int, bytes]]:
        self._buf.extend(chunk)
        frames: list[tuple[int, bytes]] = []
        while True:
            idx = self._buf.find(USB_SYNC)
            if idx < 0:
                if len(self._buf) > 1:
                    del self._buf[:-1]
                break
            if idx > 0:
                del self._buf[:idx]
            if len(self._buf) < 6:
                break
            ftype, flen = struct.unpack_from("<BH", self._buf, 2)
            if flen > 4096:
                del self._buf[:2]
                continue
            total = 2 + 3 + flen + 1
            if len(self._buf) < total:
                break
            body = bytes(self._buf[2 : 5 + flen])
            got_crc = self._buf[5 + flen]
            if crc8_smbus(body) == got_crc:
                del self._buf[:total]
                frames.append((ftype, body[3:]))
            else:
                # A corrupt header may have overstated the payload length. Drop only
                # this sync marker so a valid frame embedded in the bad span survives.
                del self._buf[:2]
        return frames


def find_t2_serial_ports() -> list[str]:
    """Return candidate serial device paths: any Espressif serial port, which covers T2's
    CDC-ACM port (T2_USB_AUDIO_PID) and USB-Serial/JTAG (ESP32S3_JTAG_PID)."""
    ports: list[str] = []
    for p in list_ports.comports():
        if p.vid == ESPRESSIF_VID and (p.pid == ESP32S3_JTAG_PID or p.pid is None):
            ports.append(p.device)
        elif p.vid == ESPRESSIF_VID:
            ports.append(p.device)
    return ports


class UsbLinkTransport:
    """WebSocket-compatible async transport wrapper around a framed pyserial port."""

    def __init__(
        self,
        ser: serial.Serial,
        loop: asyncio.AbstractEventLoop,
        initial_data: bytes = b"",
        heartbeat_timeout_s: float = 4.5,
        heartbeat_interval_s: float = 1.0,
    ):
        self.ser = ser
        self.loop = loop
        self.remote_address = (ser.port, 0)
        self.request = None
        self.is_usb = True          # T2DeviceSession uses this to gate laptop-only actions
        self._audio_clock = 0.0     # when the audio sent so far finishes playing
        self._rx_q: asyncio.Queue[str | bytes | None] = asyncio.Queue(maxsize=256)
        self._audio_drops = 0
        self._tx_lock = threading.Lock()
        self._closed = False
        self._decoder = FrameDecoder()
        self._last_rx_at = time.monotonic()
        self._heartbeat_timeout_s = heartbeat_timeout_s
        self._heartbeat_interval_s = heartbeat_interval_s
        self._rx_thread = threading.Thread(target=self._reader_loop, name="t2-usb-rx", daemon=True)
        self._hb_task: asyncio.Task | None = None
        # `usb_link`'s text acknowledgement and the first binary frame can arrive
        # in one serial read. Feed the preserved tail before reading any newer data.
        if initial_data:
            self._dispatch_frames(self._decoder.feed(initial_data))

    def start(self) -> None:
        self._rx_thread.start()
        self._hb_task = self.loop.create_task(self._heartbeat_loop())

    def _write_raw(self, frame_type: int, payload: bytes) -> None:
        if self._closed:
            return
        pkt = encode_usb_frame(frame_type, payload)
        with self._tx_lock:
            try:
                self.ser.write(pkt)
            except Exception:
                self._closed = True

    async def send(self, item: str | bytes) -> None:
        if self._closed:
            raise ConnectionError("USB Link is closed")
        if isinstance(item, str):
            data = item.encode("utf-8")
            await self.loop.run_in_executor(None, self._write_raw, USB_TYPE_JSON, data)
            if self._closed:
                raise ConnectionError("USB Link closed during control write")
        else:
            # Send reply audio at speaking pace, at most USB_AUDIO_LEAD_S ahead: T2's USB driver
            # drops whatever its receive buffer can't hold, so a burst faster than playback came
            # out garbled and sped up.
            now = time.monotonic()
            if self._audio_clock < now:
                self._audio_clock = now
            ahead = self._audio_clock - now - USB_AUDIO_LEAD_S
            if ahead > 0:
                await asyncio.sleep(ahead)
            self._audio_clock += len(item) / USB_AUDIO_BYTES_PER_S
            # Chunk audio payloads <= 1024 B so framing stays low-latency
            for i in range(0, len(item), 1024):
                await self.loop.run_in_executor(None, self._write_raw, USB_TYPE_AUDIO, item[i : i + 1024])
                if self._closed:
                    raise ConnectionError("USB Link closed during audio write")

    async def _heartbeat_loop(self) -> None:
        try:
            while not self._closed:
                before = time.time()
                await asyncio.sleep(self._heartbeat_interval_s)
                # (The monotonic clock stops while a Mac sleeps; the wall clock doesn't)
                asleep = time.time() - before - self._heartbeat_interval_s > self._heartbeat_timeout_s
                if asleep or time.monotonic() - self._last_rx_at > self._heartbeat_timeout_s:
                    # The firmware exits USB Link after 4.5 seconds without host
                    # traffic. Apply the same bound to its echoes/replies so the
                    # session ends and the watcher can probe for a fresh attachment.
                    if asleep:
                        log.info("This computer slept, so T2 went back to Wi-Fi; attaching again")
                    else:
                        log.warning("USB Link heartbeat timed out; closing %s", self.ser.port)
                    self._closed = True
                    try:
                        await self.loop.run_in_executor(None, self.ser.close)
                    except Exception:
                        pass
                    self._enqueue(None)
                    break
                await self.loop.run_in_executor(None, self._write_raw, USB_TYPE_HEARTBEAT, b"")
        except asyncio.CancelledError:
            pass

    def _dispatch_frames(self, frames: list[tuple[int, bytes]]) -> None:
        for ftype, payload in frames:
            self._last_rx_at = time.monotonic()
            if ftype == USB_TYPE_JSON:
                txt = payload.decode("utf-8", errors="ignore")
                self.loop.call_soon_threadsafe(self._enqueue, txt)
            elif ftype == USB_TYPE_AUDIO:
                self.loop.call_soon_threadsafe(self._enqueue, payload)
            elif ftype == USB_TYPE_CLOSE:
                self._closed = True
                break

    def _reader_loop(self) -> None:
        while not self._closed:
            try:
                data = self.ser.read(512)
                if not data:
                    continue
                self._dispatch_frames(self._decoder.feed(data))
            except Exception:
                self._closed = True
                break
        try:
            self.loop.call_soon_threadsafe(self._enqueue, None)
        except RuntimeError:
            # The owner may already have shut down its event loop during teardown.
            pass

    def _enqueue(self, item: str | bytes | None) -> None:
        if self._rx_q.full():
            if isinstance(item, bytes):
                # Audio is continuously replaceable; wake/stop/VAD/config RPC messages are not.
                self._audio_drops += 1
                if self._audio_drops == 1 or self._audio_drops % 256 == 0:
                    log.warning("USB receive queue full; dropped %d audio frame(s)", self._audio_drops)
                return
            # Preserve control ordering and drop the oldest audio frame to make room. If a sender
            # somehow fills the entire queue with controls, retain the latest control as before.
            kept: list[str | bytes | None] = []
            dropped_audio = False
            while not self._rx_q.empty():
                old = self._rx_q.get_nowait()
                if isinstance(old, bytes) and not dropped_audio:
                    dropped_audio = True
                    self._audio_drops += 1
                else:
                    kept.append(old)
            if not dropped_audio and kept:
                kept.pop(0)
            for old in kept:
                self._rx_q.put_nowait(old)
        self._rx_q.put_nowait(item)

    async def close(self, *args, **kwargs) -> None:
        if not self._closed:
            try:
                await self.loop.run_in_executor(None, self._write_raw, USB_TYPE_CLOSE, b"")
            except Exception:
                pass
            self._closed = True
        if self._hb_task:
            self._hb_task.cancel()
        try:
            self.ser.close()
        except Exception:
            pass
        self._enqueue(None)

    def __aiter__(self):
        return self

    async def __anext__(self) -> str | bytes:
        item = await self._rx_q.get()
        if item is None:
            raise StopAsyncIteration
        return item


def _probe_t2_line_cmd(
    ser: serial.Serial,
    cmd: str,
    timeout_s: float = 2.0,
    binary_tail: bytearray | None = None,
) -> dict | None:
    """Run one Mode A CLI command and parse its `@T2 {...}` response line.

    For the transition into USB Link, `binary_tail` preserves any bytes read after
    the acknowledgement newline so the binary transport can consume them.
    """
    ser.reset_input_buffer()
    ser.write(f"\r\n{cmd}\r\n".encode("ascii"))
    ser.flush()
    deadline = time.monotonic() + timeout_s
    buf = bytearray()
    while time.monotonic() < deadline:
        raw = ser.read(256)
        if not raw:
            continue
        buf.extend(raw)
        while True:
            try:
                newline = buf.index(0x0A)
            except ValueError:
                break
            raw_line = bytes(buf[:newline])
            del buf[: newline + 1]
            line = raw_line.decode("utf-8", errors="ignore").strip()
            idx = line.find("@T2 ")
            if idx >= 0:
                try:
                    parsed = json.loads(line[idx + 4 :])
                except json.JSONDecodeError:
                    continue
                if binary_tail is not None:
                    binary_tail.extend(buf)
                return parsed
    return None


BOOT_TRIES = 6          # T2 is done starting within a second or two
BOOT_PAUSE_S = 0.5


class UsbAutoConnector:
    """Watches USB ports, auto-discovers this PC's agent, and bridges T2 seamlessly."""

    def __init__(self, cfg: CoreConfig, fixed_port: str = "", wake_confirmer: WakeConfirmer | None = None,
                 sessions: set | None = None):
        self.sessions = sessions if sessions is not None else set()   # shared with run_server
        self.cfg = cfg
        self.fixed_port = fixed_port
        self.wake_confirmer = wake_confirmer
        self.connected_port: str = ""
        self._waiting_for: str = ""
        self.device_info: dict[str, Any] = {}
        self.discovered_agents: list[DiscoveredAgent] = []
        self.active_agent: DiscoveredAgent | None = None
        self.pinned_agent_id: str = "auto"
        self.active_session: T2DeviceSession | None = None
        self.skills = LocalSkills(location=cfg.location, units=cfg.units, on_reminder=self._deliver_reminder)
        self._stop = asyncio.Event()

    async def _deliver_reminder(self, text: str) -> None:
        session = self.active_session
        if session is None:
            raise RuntimeError("No USB-linked T2 is connected; reminder will be retried")
        await session._on_reminder(text)

    async def refresh_agents(self) -> list[DiscoveredAgent]:
        agents = await discover_local_agents(fallback_cfg=self.cfg.agent)
        if self.pinned_agent_id != "auto":
            # An explicit pin is authoritative; a temporarily absent agent must
            # not silently redirect the session to the first discovered backend.
            active = next((a for a in agents if a.id == self.pinned_agent_id), None)
        else:
            active = agents[0] if agents else None

        session = self.active_session
        next_client = None
        if session is not None and active is not None:
            next_client = AgentClient(
                active.to_agent_cfg(self.cfg.agent.timeout_s),
                assistant_name=self.cfg.name,
            )

        # There are deliberately no awaits in this publication/hot-swap block:
        # another asyncio task cannot observe a session using the previous agent
        # while the snapshot already advertises the new one.
        self.discovered_agents = agents
        self.active_agent = active
        if session is not None and next_client is not None:
            session.agent = next_client
            log.info("Switched active T2 backend agent -> %s (%s)", active.name, active.url)
        return agents

    async def select_agent(self, agent_id: str) -> DiscoveredAgent | None:
        self.pinned_agent_id = agent_id or "auto"
        await self.refresh_agents()
        return self.active_agent

    def _device_now(self) -> dict[str, Any]:
        """T2 described itself when it was plugged in; what has changed since, its session knows."""
        session = self.active_session
        if session is None or not self.device_info:
            return self.device_info
        return {**self.device_info, "transport": "usb", "core_connected": True, "volume": session.volume_pct,
                "muted": session.muted, "quiet": session.quiet_mode, "night": session.night_mode}

    def note_config(self, fields: dict[str, Any]) -> None:
        """These settings were just saved on T2 over the link, where it can't be asked to describe itself again."""
        info = self.device_info
        if not info:
            return
        info.update({key: fields[key] for key in ("core_url", "mode") if fields.get(key)})
        if ssid := fields.get("wifi_ssid"):
            info["wifi_ssid"] = ssid
            info["wifi_networks"] = [ssid, *(name for name in info.get("wifi_networks") or [] if name != ssid)]

    def status_snapshot(self) -> dict[str, Any]:
        return {
            "usb_connected": bool(self.connected_port),
            "usb_port": self.connected_port,
            "device": self._device_now(),
            "voice_mode": self.cfg.voice_mode,
            "duplex_provider": self.cfg.duplex.provider,
            "pinned_agent_id": self.pinned_agent_id,
            "active_agent": self.active_agent.public_dict() if self.active_agent else None,
            "agents": [a.public_dict() for a in self.discovered_agents],
        }

    async def run(self) -> None:
        try:
            await self.refresh_agents()
            log.info("USB auto-connect watcher active (detected %d agent(s); active=%s)",
                     len(self.discovered_agents),
                     self.active_agent.name if self.active_agent else "none")

            while not self._stop.is_set():
                ports = [self.fixed_port] if self.fixed_port else find_t2_serial_ports()
                for port in ports:
                    if self._stop.is_set():
                        break
                    await self._try_attach(port)
                await asyncio.sleep(1.2)
        finally:
            reminder_task = self.skills._reminder_task
            self.skills.stop()
            if reminder_task:
                await asyncio.gather(reminder_task, return_exceptions=True)

    async def _ask_t2(self, ser: serial.Serial) -> dict | None:
        """What T2 says about itself (`t2cfg get`), or None when this isn't one. While it's still starting it answers
        before it has loaded its Wi-Fi networks, and seemed to have none, so then it's asked again."""
        loop = asyncio.get_running_loop()
        info: dict | None = None
        for attempt in range(BOOT_TRIES):
            if attempt:
                await asyncio.sleep(BOOT_PAUSE_S)
            info = await loop.run_in_executor(None, _probe_t2_line_cmd, ser, "t2cfg get", 1.8) or info
            if not info or info.get("device") != "t2":
                return None
            if info.get("state") != "boot":
                break
        return info

    async def _try_attach(self, port: str) -> None:
        loop = asyncio.get_running_loop()
        try:
            ser = serial.Serial(port, baudrate=115200, timeout=0.05, write_timeout=0.5)
        except Exception:
            return

        transport: UsbLinkTransport | None = None
        session: T2DeviceSession | None = None
        try:
            # 1. Confirm this ESP32-S3 is running T2 firmware (`t2cfg get`)
            info = await self._ask_t2(ser)
            if info is None:
                return
            if info.get("in_conversation"):
                # Over Wi-Fi, with another Core: this Mac just woke up, or T2 was just plugged in. Taking T2 now
                # would hang up on the user, so look again in a moment.
                if self._waiting_for != port:
                    self._waiting_for = port
                    log.info("T2 is in the middle of a conversation over Wi-Fi; attaching once it's over")
                return
            if info.get("core_connected") and half_asleep():
                if self._waiting_for != port:
                    self._waiting_for = port
                    log.info("This computer is only half awake; leaving T2 on Wi-Fi until someone uses it")
                return
            self._waiting_for = ""

            self.connected_port = port
            self.device_info = info
            log.info("T2 detected on %s (fw=%s, power=%s, wifi=%s)",
                     port, info.get("firmware"), info.get("power_tier"), info.get("wifi_ssid") or "unset")

            # 2. Auto-discover local PC agent right now (so newly started Hermes is picked up!)
            await self.refresh_agents()
            if self.pinned_agent_id != "auto" and self.active_agent is None:
                log.warning("Pinned agent %s is unavailable; not attaching %s to a fallback",
                            self.pinned_agent_id, port)
                return
            agent_cfg = (self.active_agent.to_agent_cfg(self.cfg.agent.timeout_s)
                         if self.active_agent else self.cfg.agent)
            log.info("Routing plugged-in T2 -> %s (%s)", agent_cfg.name, agent_cfg.url)

            # 3. Switch T2 into Mode B framed binary USB Link
            binary_tail = bytearray()
            ack = await loop.run_in_executor(
                None, _probe_t2_line_cmd, ser, "usb_link", 1.8, binary_tail
            )
            if ack and ack.get("in_conversation"):
                log.info("Someone just started talking to T2 over Wi-Fi; attaching once they're done")
                return
            if not ack or not ack.get("usb_link"):
                log.warning("T2 on %s did not enter usb_link mode", port)
                return

            transport = UsbLinkTransport(ser, loop, bytes(binary_tail))
            transport.start()
            session = T2DeviceSession(
                transport,  # type: ignore[arg-type]
                self.cfg,
                agent=AgentClient(agent_cfg, assistant_name=self.cfg.name),
                skills=self.skills,
                wake_confirmer=self.wake_confirmer,
                shared_skills=True,
                transport_kind="usb",
            )
            self.active_session = session
            self.sessions.add(session)
            await session.run()
        except asyncio.CancelledError:
            raise
        except Exception:
            # Serial failures are per-port events, not fatal watcher errors.
            log.exception("USB attachment on %s failed", port)
        finally:
            if self.active_session is session:
                self.active_session = None
            if session is not None:
                self.sessions.discard(session)
            if transport is not None:
                await transport.close()
            else:
                try:
                    ser.close()
                except Exception:
                    pass
            if self.connected_port == port:
                self.connected_port = ""
                self.device_info = {}
                log.info("T2 detached from %s (watching for reconnect...)", port)
