/**
 * @file t2_board.h
 * @brief T2 v2.0 EVT Hardware Pinout, Geometry, and Power Budget Contract.
 *
 * Verified against the final fabricated PCB (2026-12-04):
 *   - PCB_FABRICATION_REVIEW.md
 *   - PCB_REVIEW_ROUND_2.md
 *   - OPEN_QUESTIONS.md (#20, #25, #29, #31)
 *   - tools/check_nets.py
 *   - pcb/jlcpcb/production_files/CPL-T2.csv
 *
 * MCU: ESP32-S3-WROOM-1U-N16R8 (16 MB Flash, 8 MB Octal PSRAM, u.FL antenna)
 * NOTE: GPIO35, GPIO36, GPIO37 are reserved for Octal PSRAM — never touch.
 */

#pragma once

#include <stdint.h>
#include "driver/gpio.h"
#include "esp_adc/adc_oneshot.h"

#ifdef __cplusplus
extern "C" {
#endif

/* ============================================================================
 * I2C Bus (shared by ES7210 ADC & ES8311 DAC; 2.2 kOhm pull-ups -> 400 kHz OK)
 * ============================================================================ */
#define T2_I2C_PORT             0
#define T2_I2C_SCL_GPIO         GPIO_NUM_18     /* U5.11 */
#define T2_I2C_SDA_GPIO         GPIO_NUM_8      /* U5.12 */
#define T2_I2C_FREQ_HZ          400000

/* 7-bit I2C addresses (esp_codec_dev takes 8-bit shifted addresses = addr << 1) */
#define T2_ES7210_I2C_ADDR_7BIT 0x40            /* AD0=0, AD1=0 */
#define T2_ES8311_I2C_ADDR_7BIT 0x18            /* CE pulled low via R20 (10k) */

/* ============================================================================
 * Shared I2S Bus (routed post-noise-review pins! NOT old GPIO2/45 handoff!)
 * Shared MCLK/BCLK/LRCK keeps ES7210 mics + echo ref sample-locked to ES8311.
 * ============================================================================ */
#define T2_I2S_PORT             0
#define T2_I2S_MCLK_GPIO        GPIO_NUM_6      /* U5.6  -> R29 (22R) -> ES7210.5, ES8311.2 */
#define T2_I2S_LRCK_GPIO        GPIO_NUM_7      /* U5.7  -> R30 (22R) -> ES7210.10, ES8311.8 */
#define T2_I2S_BCLK_GPIO        GPIO_NUM_17     /* U5.10 -> R31 (22R) -> ES7210.9, ES8311.6 */
#define T2_I2S_DOUT_GPIO        GPIO_NUM_15     /* U5.8  -> R32 (22R) -> ES8311.9 DSDIN */
#define T2_I2S_DIN_GPIO         GPIO_NUM_16     /* U5.9  <- R12 (22R) <- ES7210.8 SDOUT */

/* Audio parameters */
#define T2_AUDIO_SAMPLE_RATE    16000           /* 16 kHz native for ESP-SR & Duplex */
#define T2_AUDIO_BITS           16
#define T2_AUDIO_MCLK_MULTIPLE  256             /* 4.096 MHz MCLK at 16 kHz */

/* ES7210 inputs: MIC1 (pins 15/16) = Right mic (U8), MIC2 (pins 19/20) = Left mic (U6),
 * MIC3 (pins 31/32) = hardware echo reference (-6.6 to -7.4 dB loaded), MIC4 unused.
 *
 * In TDM the ES7210 sends them interleaved as MIC1, MIC3, MIC2, MIC4, not in input order.
 * Measured on the first EVT board (2026-12-14): playing a tone moved slot 1 only, and the
 * two mics showed up in slots 0 and 2. */
#define T2_TDM_SLOT_MIC_RIGHT   0
#define T2_TDM_SLOT_ECHO_REF    1
#define T2_TDM_SLOT_MIC_LEFT    2
#define T2_TDM_SLOT_UNUSED      3
#define T2_TDM_SLOTS            4

/* ES7210 input numbers (0 = MIC1) for per-input settings such as PGA gain, which address
 * inputs, not TDM slots. */
#define T2_ES7210_IN_MIC_RIGHT  0
#define T2_ES7210_IN_MIC_LEFT   1
#define T2_ES7210_IN_ECHO_REF   2

/* Default codec gains (tunable via CLI / NVS during EVT bring-up):
 *   - Mics: 24 dB keeps speech strong while leaving >= 6 dB headroom below clip
 *   - Echo ref: 0 to +3 dB PGA targets -3 to -5 dBFS peak at max playback volume
 */
#define T2_DEFAULT_MIC_GAIN_DB      24.0f
#define T2_DEFAULT_ECHO_GAIN_DB     3.0f

/* ============================================================================
 * Speaker Amplifier: Diodes PAM8302AASCR (U12)
 *   - /SD (pin 1) = GPIO46 (10k pull-down R21 keeps amp OFF at boot & idle)
 *   - Active HIGH = enabled. Hardware gain = +2.7 dB (100k input resistors)
 *   - Speaker harness: J1.2 = VO+, J1.1 = VO-
 * ============================================================================ */
#define T2_AMP_EN_GPIO          GPIO_NUM_46     /* U5.16 (strapping pin: low at boot) */
#define T2_AMP_ENABLE_LEVEL     1
#define T2_AMP_WAKE_DELAY_MS    12              /* PAM8302A wake time before audio */
/* The PAM8302A pops faintly when it shuts down, and its idle hiss is only audible with an ear
 * on the speaker (EVT, 2026-12-15). So keep it on through a conversation and shut it down
 * only after 30 s of silence, when nobody is listening for the pop. */
#define T2_AMP_IDLE_HOLD_MS     30000

/* ============================================================================
 * Controls & Hardware Privacy Mute
 *   Physical layout (top view, USB-C centered at top edge):
 *     Top-Left:     SW3 (BTN2, GPIO38)    = Volume Up
 *     Bottom-Left:  SW4 (BTN3, GPIO39)    = Volume Down (vertical pair with SW3)
 *     Top-Right:    SW2 (Hardware Latch)  -> MUTE_SENSE (GPIO40, LOW = muted)
 *                                         -> cuts MIC_VDD via Q1 & lights LED1
 *     Bottom-Right: SW1 (BTN_ACTION, IO0) = Action (tap talk/stop, hold cancel,
 *                                           hold at power-on = ROM USB bootloader)
 * ============================================================================ */
#define T2_BTN_ACTION_GPIO      GPIO_NUM_0      /* SW1, active-low, 10k pull-up */
#define T2_BTN_VOL_UP_GPIO      GPIO_NUM_38     /* SW3, active-low, 10k pull-up */
#define T2_BTN_VOL_DOWN_GPIO    GPIO_NUM_39     /* SW4, active-low, 10k pull-up */
#define T2_MUTE_SENSE_GPIO      GPIO_NUM_40     /* U10 /Q, LOW = mics physically cut */

/* ============================================================================
 * Addressable LED Perimeter Ring: 15x SK6812MINI-012 (LED2..LED16)
 *   Driven via SN74AHCT1G125 3.3V->5V level shifter + 330R series R26.
 *   Clockwise chain around the 80x80 mm board perimeter:
 *     Top bar    (L->R): indices  0.. 3 (LED2..LED5)
 *     Right bar  (T->B): indices  4.. 6 (LED6..LED8; LED1 mute LED sits above LED6)
 *     Bottom bar (R->L): indices  7..10 (LED9..LED12)
 *     Left bar   (B->T): indices 11..14 (LED13..LED16 -> vertical volume strip!)
 * ============================================================================ */
#define T2_LED_DATA_GPIO        GPIO_NUM_41     /* U5.34 -> U13.2 */
#define T2_LED_COUNT            15

#define T2_LED_TOP_START        0
#define T2_LED_TOP_COUNT        4               /* LED2..LED5 (left to right) */
#define T2_LED_RIGHT_START      4
#define T2_LED_RIGHT_COUNT      3               /* LED6..LED8 (top to bottom) */
#define T2_LED_BOTTOM_START     7
#define T2_LED_BOTTOM_COUNT     4               /* LED9..LED12 (right to left) */
#define T2_LED_LEFT_START       11
#define T2_LED_LEFT_COUNT       4               /* LED13..LED16 (bottom to top = Vol- to Vol+) */

/* ============================================================================
 * USB-C CC Voltage Sense (ADC1, via 100k series R37/R38 to protect CC on cold plug)
 *   ESP32-S3 ADC1: GPIO4 = CH3, GPIO5 = CH4. (ADC1 works while Wi-Fi is active!)
 * ============================================================================ */
#define T2_CC1_GPIO             GPIO_NUM_4
#define T2_CC2_GPIO             GPIO_NUM_5
#define T2_CC1_ADC_CH           ADC_CHANNEL_3
#define T2_CC2_ADC_CH           ADC_CHANNEL_4

/* USB Type-C sink Rp voltage detection thresholds (mV) across 5.1k Rd */
#define T2_CC_THRESH_1P5A_MV    660             /* >= 0.66 V => 1.5 A advertised */
#define T2_CC_THRESH_3P0A_MV    1230            /* >= 1.23 V => 3.0 A advertised */

/* Firmware power-budget caps (from PCB_FABRICATION_REVIEW.md & OPEN_QUESTIONS.md #31)
 *   SK6812MINI-012 draws ~12 mA/channel = 36 mA full white per LED (~0.6 mA static each).
 *   On 1.5A/3A USB-C: start safely at 16 mA/LED (240 mA total) & 85% amp cap (~300 mA),
 *   optional high-power mode up to 24 mA/LED (360 mA total) once bench-verified.
 *   On default USB (500 mA): cap LEDs to 8 mA/LED (120 mA total) & 60% amp cap.
 */
#define T2_PWR_DEFAULT_LED_MA_MAX       120     /* 500 mA USB host budget */
#define T2_PWR_DEFAULT_VOL_MAX_PCT      60
#define T2_PWR_USBC_SAFE_LED_MA_MAX     240     /* 16 mA/pixel * 15 (validated starting cap) */
#define T2_PWR_USBC_SAFE_VOL_MAX_PCT    85
#define T2_PWR_USBC_HIGH_LED_MA_MAX     360     /* 24 mA/pixel * 15 (max allowed by U13 drop) */
#define T2_PWR_USBC_HIGH_VOL_MAX_PCT    100

/* ============================================================================
 * Spare GPIOs (exposed on test pads TP22-TP24) & Debug UART0 (TP2/TP3)
 * ============================================================================ */
#define T2_SPARE_IO1_GPIO       GPIO_NUM_1
#define T2_SPARE_IO21_GPIO      GPIO_NUM_21
#define T2_SPARE_IO42_GPIO      GPIO_NUM_42
#define T2_UART0_TX_GPIO        GPIO_NUM_43
#define T2_UART0_RX_GPIO        GPIO_NUM_44

#ifdef __cplusplus
}
#endif
