/**
 * @file t2_usb_link.h
 * @brief Framed binary full-duplex Franklin Link over native USB-Serial/JTAG.
 *
 * Implements USB_SETUP_SPEC.md Mode B:
 *   [0xA5][0x5A][type:1][len_lo:1][len_hi:1][payload:0..4096][crc8:1]
 *   type 0x01 = JSON control (same schema as WebSocket Franklin Link)
 *   type 0x02 = 16 kHz mono signed 16-bit PCM audio
 *   type 0x03 = Heartbeat (1 s interval, 4 s timeout exits cleanly to CLI + Wi-Fi)
 *   type 0x04 = Close (clean exit to CLI + Wi-Fi)
 *
 * When active, USB Link automatically takes priority over Wi-Fi WebSocket so
 * plugging T2 into a PC connects it straight to that PC's local agent.
 */

#pragma once

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include "esp_err.h"
#include "t2_link.h"

#ifdef __cplusplus
extern "C" {
#endif

esp_err_t t2_usb_link_init(const t2_link_callbacks_t *cbs);

/**
 * Blocking RX loop invoked from the `usb_link` CLI command (runs inside the
 * console REPL task so there is zero USB-Serial/JTAG driver contention).
 * Returns cleanly back to the CLI prompt on host close frame or 4 s timeout.
 */
void t2_usb_link_run_blocking(void);

bool t2_usb_link_is_active(void);
esp_err_t t2_usb_link_send_json(const char *json);
esp_err_t t2_usb_link_send_pcm(const int16_t *pcm16, size_t samples);

#ifdef __cplusplus
}
#endif
