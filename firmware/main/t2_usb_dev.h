/**
 * @file t2_usb_dev.h
 * @brief T2's USB personality.
 *
 * By default T2 is a composite USB device: a USB speaker and microphone (UAC 2.0, no driver needed
 * on macOS, Windows or Linux) plus a serial port (CDC-ACM) that carries the console and Core's
 * framed USB link. The chip has one internal USB PHY, so this replaces the built-in
 * USB-Serial/JTAG port while T2 runs.
 *
 * T2 falls back to the plain USB-Serial/JTAG port (no sound) when:
 *   - `usbaudio off` is saved, or
 *   - Volume Down is held while T2 powers up (that boot only).
 * Holding Action while plugging in starts the ROM's download mode as always, and `bootloader`
 * (or opening the serial port at 1200 baud) restarts into it, so `idf.py flash` keeps working.
 */
#pragma once

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include "esp_err.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    bool composite;         /* USB speaker + microphone + serial (false: USB-Serial/JTAG only) */
    bool mounted;           /* A computer has set T2 up */
    bool serial_open;       /* Something has T2's serial port open (DTR) */
    bool speaker_active;    /* The computer is playing to T2 */
    bool mic_active;        /* The computer is recording from T2 */
    int host_volume;        /* Computer's volume for T2's speaker, 0-100 */
    bool host_mute;
    uint32_t speaker_samples;   /* Since boot: samples the computer played on T2 */
    uint32_t mic_samples;       /* Since boot: microphone samples sent to the computer */
    uint32_t mic_padded;        /* ... of which silence, because none was buffered yet */
    uint32_t speaker_late;      /* Speaker packets that came over 2 ms after the last: likely lost */
} t2_usb_dev_info_t;

/** Pick the USB personality and start it. Call right after NVS is up, before the console. */
esp_err_t t2_usb_dev_init(void);

/** True when T2 is running as the composite USB speaker + microphone + serial device */
bool t2_usb_dev_is_composite(void);

/** The saved choice (`usbaudio on|off`); takes effect at the next boot */
bool t2_usb_dev_audio_saved(void);
esp_err_t t2_usb_dev_set_audio_saved(bool on);

/** Raw serial I/O for Core's USB link, on whichever port T2 runs. Return bytes moved, 0 on timeout,
 *  or -1 on error. */
int t2_usb_port_read(uint8_t *buf, size_t len, uint32_t timeout_ms);
int t2_usb_port_write(const uint8_t *buf, size_t len, uint32_t timeout_ms);

/** The computer has put the bus to sleep, which it does when it goes to sleep itself */
bool t2_usb_port_asleep(void);

/** Drop off the bus for a while, as on a wall charger */
void t2_usb_dev_unplug(int secs);

/** Restart into the ROM's download mode on the USB-Serial/JTAG port, ready for `idf.py flash` */
void t2_usb_dev_reboot_to_bootloader(void);

void t2_usb_dev_get_info(t2_usb_dev_info_t *out);

#ifdef __cplusplus
}
#endif
