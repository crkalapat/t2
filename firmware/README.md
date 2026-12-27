# T2 Firmware (ESP32-S3, ESP-IDF v5.4)

Native C firmware rebuilt from scratch for the **T2 v2.0 EVT PCB** (`ESP32-S3-WROOM-1U-N16R8`, 16 MB Flash, 8 MB Octal PSRAM).

## Hardware Improvements Leveraged Over Tesseract v1

- **2-Mic + Hardware Echo Reference (ES7210 + ESP-SR AFE):** Captures Right Mic (Ch1), Left Mic (Ch2), and DAC Echo Reference (Ch3) sample-synchronously on one full-duplex I²S TDM bus (`MCLK=GPIO6, LRCK=GPIO7, BCLK=GPIO17, DOUT=GPIO15, DIN=GPIO16`), giving reliable first-try voice barge-in and local instant ducking/stop.
- **Pop-Free, Silent-Idle Amplifier (PAM8302A):** `GPIO46` (`AMP_EN`) stays physically shut down at boot and when idle (zero hiss), ramps on cleanly before audio plays, and runs through a 200 Hz Butterworth high-pass filter + soft-knee limiter so the 40 mm speaker stays linear for AEC.
- **Sub-10 ms Wake-to-Light Ring (15× SK6812MINI-012 on GPIO41):** Direct FreeRTOS task notification fires the white→cyan bloom from the audio wake detector *before* any network hop.
- **Vertical Volume Bar:** `SW3` (top-left, Vol Up, `GPIO38`) and `SW4` (bottom-left, Vol Down, `GPIO39`) animate the matching vertical left LED bar (`LED13`–`LED16`, bottom → top) proportionally to the volume percentage.
- **USB-C CC Power-Budget Enforcement:** Samples `CC1`/`CC2` (`GPIO4`/`GPIO5`, ADC1) at boot to cap LED current (120 mA on default 500 mA USB; 240 mA safe / 360 mA high-power on 1.5 A / 3 A USB-C) and amplifier volume so U13 stays ≥ 4.55 V.
- **Hardware Privacy Mute (`SW2` / `GPIO40`):** Senses the hardware flip-flop that physically cuts `MIC_VDD` and lights `LED1`.
- **2-Stage Wake Word Engine (`t2_wake.c`, `t2_neural_wake.c`, Core `wake_confirm.py`):**
  - **Stage 1 (on ESP32-S3):** VADNet-gated ESP-SR MultiNet7 with a 320 ms pre-speech ring buffer & 9 `"Franklin"`/mumbled forms (eliminates MultiNet's 6 s boundary reset bug) running in parallel with a native INT8 streaming DS-CNN (`t2_neural_wake.c`, loads `/storage/franklin_mww.bin` exported by `firmware/tools/train_franklin_s3.py`).
  - **Stage 2 (in Franklin Core):** verifies T2's 1.4 s post-AEC preroll in ~20 ms using v1's battle-tested Nov 24 `franklin.onnx` + `sherpa-onnx` KWS + `silero_vad.onnx`, rejecting false wakes (`wake_reject`) before any billed GPT-Live/Gemini session opens.

## Building & Flashing

```bash
export PATH="/opt/homebrew/opt/python@3.12/libexec/bin:/opt/homebrew/bin:$PATH"
source ~/esp/esp-idf/export.sh
cd firmware
idf.py set-target esp32s3
idf.py build
# T2 runs as a USB speaker + microphone + serial port, which esptool can't reset: this restarts it
# into the ROM bootloader and prints the bootloader's port (stop the Mac's Core first)
idf.py -p "$(python tools/usb_bootloader.py)" app-flash
```

*(Hold **SW1 Action** on the bottom-right corner while plugging in USB-C to enter the ROM USB bootloader if needed.)*

## USB Speaker and Microphone

Plugged into a computer, T2 is a USB speaker and microphone (UAC 2.0, 16 kHz mono) next to its
serial port: pick **T2** in macOS Sound settings or in a call app. `status` shows what the
computer is doing with it (`USB:` and `USB audio:` lines).

- `usbaudio off` (saved, restarts T2) goes back to the plain USB-Serial/JTAG port, as does holding
  **Volume Down** while T2 powers up (that boot only). `usbaudio on` turns it back on.
- `bootloader`, or opening the serial port at 1200 baud, restarts into the ROM's download mode.
- The audio component is Espressif's `usb_device_uac`, patched in `components/usb_device_uac/`
  (see its `README_T2.md`); T2's descriptors and TinyUSB settings are in `main/usb/`.
- Known limit: while T2 plays *speech* from the computer, the echo canceller falls about 7%
  behind, so the microphone stream has gaps then (room speech and music-free use are fine).

## EVT Bring-Up Serial CLI

Connect via USB-C (`idf.py monitor`) and type `help` or run:

| Command | Purpose |
| --- | --- |
| `status` | Full device state, free heap/PSRAM, network, audio meters, USB audio |
| `usbaudio [on\|off]` | Be a USB speaker + microphone (saved, restarts T2) |
| `bootloader` | Restart into the ROM's download mode, for `idf.py flash` |
| `power` | Re-sample USB-C CC1/CC2 mV & active power budget tier |
| `i2c` | Scan I²C bus (expect `0x18` ES8311 DAC & `0x40` ES7210 ADC) |
| `tone 1000 2000 0.5` | Play 1 kHz test tone to verify speaker & calibrate EchoRef |
| `mic 5` | Live dBFS meters for Right Mic, Left Mic, EchoRef (aim −3..−5 dBFS), Post-AEC |
| `gain echo 3.0` | Tune ES7210 echo-ref or mic PGA gain (`gain mic 24.0`) |
| `vol 50` | Test volume scaling & left-edge vertical LED bar |
| `noise rain 60` | Sleep sounds: `off`, `white`, `pink`, `brown`, `fan`, `rain`, `ocean`, `fire`, and for how many seconds |
| `leds wake` | Preview LED states (`idle`, `wake`, `listen`, `think`, `work`, `speak`, `error`, `alarm`, `setup`) |
| `wifi <ssid> <pass>` | Add/update a Wi-Fi network (up to 8 remembered) and connect (or `wifi setup` / hold Vol+ & Vol− 3 s for `T2-Setup` web portal) |
| `wifi list` | List remembered Wi-Fi networks, most recent first |
| `wifi forget <ssid>` | Remove one remembered Wi-Fi network |
| `server ws://<host>:8790/ws [token]` | Point T2 at Franklin Core |
| `mode duplex\|classic` | Switch between full-duplex realtime and classic turn-based mode |
