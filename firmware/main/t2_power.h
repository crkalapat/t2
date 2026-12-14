/**
 * @file t2_power.h
 * @brief USB-C CC voltage sensing (GPIO4/5 ADC1) and dynamic current budgeting.
 *
 * Per PCB_FABRICATION_REVIEW.md & OPEN_QUESTIONS.md #31:
 *   - Reads CC1 (GPIO4) and CC2 (GPIO5) through 100k series resistors R37/R38.
 *   - Determines USB source capability (Default 500 mA vs USB-C 1.5 A vs 3.0 A).
 *   - Enforces LED total current cap and speaker volume ceiling to keep +5V at
 *     U13 >= 4.55 V and total draw safely below SY6280's current limit.
 */

#pragma once

#include <stdbool.h>
#include <stdint.h>
#include "esp_err.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef enum {
    T2_USB_POWER_DEFAULT_500MA = 0,
    T2_USB_POWER_USBC_1P5A,
    T2_USB_POWER_USBC_3P0A,
} t2_usb_power_tier_t;

typedef struct {
    int cc1_mv;
    int cc2_mv;
    int active_cc_mv;
    t2_usb_power_tier_t tier;
    uint16_t max_led_ma;        /* Total active RGB current budget for all 15 LEDs */
    uint8_t max_volume_pct;     /* Amplifier volume cap (0..100) */
} t2_power_info_t;

esp_err_t t2_power_init(bool high_power_ok);
esp_err_t t2_power_sample(t2_power_info_t *out);
void t2_power_get_info(t2_power_info_t *out);
const char *t2_power_tier_name(t2_usb_power_tier_t tier);

#ifdef __cplusplus
}
#endif
