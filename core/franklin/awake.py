"""Keep this Mac from dozing off in the middle of a conversation.

macOS sleeps a minute or two after the last key press, however much anyone is talking to T2, and that hung up on the
user mid-sentence. Closing the lid still puts it to sleep.
"""
from __future__ import annotations

import ctypes
import ctypes.util
import logging
import os
import subprocess
import sys
import time

log = logging.getLogger("franklin.awake")


_GRAPHICS = 0x2         # kIOPMSystemPowerStateCapabilityVideo


def half_asleep() -> bool:
    """A sleeping Mac wakes up every few minutes to check its mail, screen off, and drops off again within a minute
    whatever anyone asks. T2 is better off with its Wi-Fi Core then."""
    if sys.platform != "darwin":
        return False
    try:
        iokit = ctypes.CDLL(ctypes.util.find_library("IOKit"))
        iokit.IOPMConnectionGetSystemCapabilities.restype = ctypes.c_uint32
        return not iokit.IOPMConnectionGetSystemCapabilities() & _GRAPHICS
    except (OSError, AttributeError, TypeError):
        return False


class StayAwake:
    LEASE_S = 60            # should Core hang, the Mac sleeps again this soon
    RENEW_S = 30

    def __init__(self) -> None:
        self._works = sys.platform == "darwin"
        self._proc: subprocess.Popen | None = None
        self._since = 0.0

    def hold(self) -> None:
        """Call it now and then while someone is talking to T2."""
        now = time.monotonic()
        if not self._works or (self._proc is not None and now - self._since < self.RENEW_S):
            return
        old, self._proc = self._proc, None
        try:
            self._proc = subprocess.Popen(["/usr/bin/caffeinate", "-i", "-t", str(self.LEASE_S), "-w", str(os.getpid())],
                                          stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            self._since = now
        except OSError as e:
            log.warning("Can't keep this Mac awake: %s", e)
            self._works = False
        self._end(old)

    def release(self) -> None:
        proc, self._proc = self._proc, None
        self._end(proc)

    @staticmethod
    def _end(proc: subprocess.Popen | None) -> None:
        if proc is None:
            return
        try:
            proc.terminate()
            proc.wait(timeout=1)
        except (OSError, subprocess.TimeoutExpired):
            pass
