/**
 * @file t2_buttons.h
 * @brief T2 4-corner buttons + hardware privacy mute latch (GPIO40).
 *
 * Physical corners (top view, USB-C centered at top edge):
 *   - SW3 (GPIO38, top-left):     Volume Up (tap & hold-repeat)
 *   - SW4 (GPIO39, bottom-left):  Volume Down (tap & hold-repeat; vertical pair with SW3)
 *   - SW3 + SW4 held 3 s:         Wi-Fi setup portal toggle
 *   - SW1 (GPIO0,  bottom-right): Action (tap: talk/stop/dismiss; hold 1.2 s: cancel/reset;
 *                                 hold 5 s: reboot; hold on power-up: ROM USB bootloader)
 *   - SW2 (GPIO40, top-right):    Hardware mute latch sense (LOW = MIC_VDD physically cut)
 */

#pragma once

#include <stdbool.h>
#include "esp_err.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef enum {
    T2_BTN_EVT_ACTION_TAP = 0,
    T2_BTN_EVT_ACTION_HOLD,         /* 1.2 s hold: cancel everything & reset conversation */
    T2_BTN_EVT_ACTION_LONG_HOLD,    /* 5.0 s hold: reboot */
    T2_BTN_EVT_VOL_UP,
    T2_BTN_EVT_VOL_DOWN,
    T2_BTN_EVT_WIFI_SETUP_COMBO,    /* SW3 + SW4 held together 3 s */
    T2_BTN_EVT_MUTE_CHANGED,        /* Hardware mute latch toggled (check arg/status.muted) */
} t2_btn_event_t;

typedef void (*t2_btn_cb_t)(t2_btn_event_t evt, bool muted_state, void *ctx);

esp_err_t t2_buttons_init(t2_btn_cb_t cb, void *ctx);
bool t2_buttons_is_hw_muted(void);

#ifdef __cplusplus
}
#endif
