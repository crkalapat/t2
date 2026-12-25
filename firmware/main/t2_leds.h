/**
 * @file t2_leds.h
 * @brief 15-LED SK6812MINI-012 360-degree perimeter ring driver (RMT @ 60 fps).
 *
 * Physical geometry (clockwise, top view, USB-C at top center):
 *   - Top bar    (L->R): indices  0.. 3 (LED2..LED5)
 *   - Right bar  (T->B): indices  4.. 6 (LED6..LED8; LED1 hardware mute LED above LED6)
 *   - Bottom bar (R->L): indices  7..10 (LED9..LED12)
 *   - Left bar   (B->T): indices 11..14 (LED13..LED16) -> vertical volume strip
 *     aligned with SW4 Vol- (bottom-left) to SW3 Vol+ (top-left)!
 *
 * Features:
 *   - Sub-10 ms wake bloom via direct FreeRTOS task notification (`t2_leds_trigger_wake_instant`).
 *   - Dynamic per-frame current budgeting enforcing USB-C CC power caps (120 / 240 / 360 mA).
 */

#pragma once

#include <stdbool.h>
#include <stdint.h>
#include "esp_err.h"

#ifdef __cplusplus
extern "C" {
#endif

esp_err_t t2_leds_init(uint16_t max_current_ma, float user_brightness);
void t2_leds_set_power_budget(uint16_t max_current_ma);
void t2_leds_set_brightness(float user_brightness);
/* Dimmed for the night: the usual brightness comes back at this Unix time. Saved. */
void t2_leds_dim_until(float brightness, int64_t unix_s);
float t2_leds_get_brightness(bool *for_tonight);
/* What the ring shows while idle. fade_s: how long to fade from the last one (0 = quick).
 * Saved across restarts. */
typedef enum { T2_LIGHT_GLOW = 0, T2_LIGHT_NIGHT = 1, T2_LIGHT_OFF = 2 } t2_light_mode_t;
void t2_leds_set_light_mode(t2_light_mode_t mode, float fade_s);
t2_light_mode_t t2_leds_get_light_mode(void);
/* Lights that are off come back at this Unix time (0: the next 6 AM). Saved. Set it before turning them off. */
void t2_leds_set_off_until(int64_t unix_s);
/* Call now and then with the time, once it's known, from a task that may write to flash */
void t2_leds_check_morning(int64_t now_s);

/* Agent light strips: each side of the ring (slot 0=top, 1=right, 2=bottom, 3=left) can belong
 * to one agent. An assigned side shows a faint agent-color marker when idle, pulses its color
 * while the agent works, and glows green (or red on failure) when it finishes, until cleared. */
typedef enum {
    T2_STRIP_IDLE = 0,
    T2_STRIP_WORKING = 1,
    T2_STRIP_DONE = 2,
    T2_STRIP_FAILED = 3,
    T2_STRIP_BLOCKED = 4,   /* the agent needs the user: yellow pulse */
} t2_strip_state_t;
/* Assign or clear one side and its agent color (0-255 channels). */
void t2_leds_set_strip(int slot, bool assigned, uint8_t r, uint8_t g, uint8_t b);
void t2_leds_set_strip_state(int slot, t2_strip_state_t state);
void t2_leds_clear_strip_states(void);
/* True while a side shows a finished (done or failed) agent the user hasn't acknowledged. */
bool t2_leds_strip_finished(void);
/* Idle glow, as 0-255 LED channel values; fractions dither across the ring. Not saved. */
void t2_leds_set_glow(float r, float g, float b);
void t2_leds_get_glow(float out[3]);

/**
 * Ultra-low-latency wake trigger: immediately wakes the 60 fps LED task
 * (< 5 ms) to start the white->cyan wake bloom radiating from top-center.
 * Safe to call directly from the audio wake detector before any network hop.
 */
void t2_leds_trigger_wake_instant(void);

/**
 * Wake the LED render loop immediately on any state or volume change.
 */
void t2_leds_notify_change(void);

/**
 * Clear all 15 LEDs immediately (used on shutdown/reset).
 */
void t2_leds_off(void);

#ifdef __cplusplus
}
#endif
