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

#include <stdint.h>
#include "esp_err.h"

#ifdef __cplusplus
extern "C" {
#endif

esp_err_t t2_leds_init(uint16_t max_current_ma, float user_brightness);
void t2_leds_set_power_budget(uint16_t max_current_ma);
void t2_leds_set_brightness(float user_brightness);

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
