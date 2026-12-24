# usb_device_uac, patched for T2

Espressif's `espressif/usb_device_uac` 1.3.2 (Apache-2.0, see `license.txt`), copied here so the
project builds this one instead of the registry's. T2's changes, all in `usb_device_uac.c` and
marked `T2:`:

- **Speaker packets go straight to T2.** Upstream copies each 1 ms packet into a single buffer
  and wakes a task to hand it on. A task that wakes a millisecond late finds the buffer
  overwritten, and the packet is lost: with T2's Wi-Fi, lights and Core link on the same core,
  the Mac's sound came out garbled (39 late packets in 14 s even at priority 14). The callback now
  runs in TinyUSB's task, which is where `tud_audio_rx_done_isr` actually runs, and T2's callback
  never blocks. The speaker task is gone, which also saves 4 KB of internal RAM.
- **Log lines instead of `printf`** when the computer opens a stream, so they can't land in the
  middle of Core's binary link frames on the serial port (ESP_LOG is silenced while it runs).

To update: copy the new release over this folder, keep `README_T2.md`, and reapply the `T2:`
changes.
