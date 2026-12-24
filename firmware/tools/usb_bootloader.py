#!/usr/bin/env python3
"""Put T2 into its ROM download mode and print the port to flash on.

T2 normally runs as a USB speaker + microphone + serial port (VID 0x303A, PID 0x4001), which
esptool can't reset. This opens that serial port at 1200 baud (T2 then restarts into the ROM
bootloader), waits for the chip's USB-Serial/JTAG port (PID 0x1001) and prints it:

    idf.py -p "$(python tools/usb_bootloader.py)" app-flash

If T2 is already on USB-Serial/JTAG (`usbaudio off`, Volume Down held at power-up, or already in the
bootloader) it just prints that port. Stop anything holding T2's port first (the Mac's Core).
Run it with ESP-IDF's Python, which has pyserial.
"""
import sys
import time

import serial
from serial.tools import list_ports

ESPRESSIF_VID = 0x303A
T2_AUDIO_PID = 0x4001
USJ_PID = 0x1001


def ports(pid):
    return [p.device for p in list_ports.comports() if p.vid == ESPRESSIF_VID and p.pid == pid]


def main() -> int:
    found = ports(USJ_PID)
    if found:
        print(found[0])
        return 0
    t2 = ports(T2_AUDIO_PID)
    if not t2:
        print("T2 not found on USB", file=sys.stderr)
        return 1
    try:
        s = serial.Serial(t2[0], 1200)  # the 1200-baud "touch": T2 restarts into the bootloader
        time.sleep(0.2)
        s.close()
    except serial.SerialException:
        pass  # T2 may leave the bus before the port closes cleanly
    deadline = time.time() + 10
    while time.time() < deadline:
        found = ports(USJ_PID)
        if found:
            time.sleep(0.5)  # let macOS finish setting up the port
            print(found[0])
            return 0
        time.sleep(0.2)
    print("T2's bootloader port didn't appear: hold Action while plugging T2 in, then retry",
          file=sys.stderr)
    return 1


if __name__ == "__main__":
    sys.exit(main())
