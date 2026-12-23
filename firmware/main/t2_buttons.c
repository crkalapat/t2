/**
 * @file t2_buttons.c
 * @brief Debounced button & hardware-mute-latch scanner for T2.
 */

#include "t2_buttons.h"
#include "t2_board.h"

#include "driver/gpio.h"
#include "esp_log.h"
#include "esp_timer.h"
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"

static const char *TAG = "t2_buttons";

#define POLL_MS             15
#define DEBOUNCE_MS         30
#define ACTION_HOLD_MS      1200
#define ACTION_LONG_HOLD_MS 5000
#define VOL_REPEAT_START_MS 420
#define VOL_REPEAT_STEP_MS  140
#define COMBO_HOLD_MS       3000

static t2_btn_cb_t s_cb = NULL;
static void *s_ctx = NULL;
static volatile bool s_hw_muted = false;

static inline bool read_active_low(gpio_num_t pin)
{
    return gpio_get_level(pin) == 0;
}

typedef struct {
    gpio_num_t pin;
    bool raw_prev;
    bool stable;
    int64_t raw_since_us;
    int64_t pressed_at_us;
    int64_t last_repeat_us;
    bool hold_fired;
    bool long_fired;
} btn_state_t;

static void update_debounce(btn_state_t *b, int64_t now_us)
{
    bool raw = read_active_low(b->pin);
    if (raw != b->raw_prev) {
        b->raw_prev = raw;
        b->raw_since_us = now_us;
    } else if (raw != b->stable && (now_us - b->raw_since_us) >= (DEBOUNCE_MS * 1000LL)) {
        b->stable = raw;
    }
}

static void buttons_task(void *arg)
{
    (void)arg;
    btn_state_t act  = { .pin = T2_BTN_ACTION_GPIO };
    btn_state_t vup  = { .pin = T2_BTN_VOL_UP_GPIO };
    btn_state_t vdn  = { .pin = T2_BTN_VOL_DOWN_GPIO };
    btn_state_t mute = { .pin = T2_MUTE_SENSE_GPIO };

    /* Initial mute latch read (hardware RC reset releases unmuted ~100 ms after cold boot) */
    s_hw_muted = read_active_low(T2_MUTE_SENSE_GPIO);
    mute.raw_prev = s_hw_muted;
    mute.stable = s_hw_muted;

    bool act_prev = false, vup_prev = false, vdn_prev = false;
    int64_t combo_since_us = 0;
    bool combo_fired = false;
    bool vol_locked = false; /* after a Vol+ & Vol- chord: no volume steps until both are released */

    while (true) {
        int64_t now = esp_timer_get_time();

        update_debounce(&act, now);
        update_debounce(&vup, now);
        update_debounce(&vdn, now);
        update_debounce(&mute, now);

        /* 1. Hardware mute latch (GPIO40 LOW = MIC_VDD physically cut) */
        if (mute.stable != s_hw_muted) {
            s_hw_muted = mute.stable;
            ESP_LOGI(TAG, "Hardware mute latch -> %s", s_hw_muted ? "MUTED" : "UNMUTED");
            if (s_cb) s_cb(T2_BTN_EVT_MUTE_CHANGED, s_hw_muted, s_ctx);
        }

        /* 2. Action button (SW1, GPIO0) */
        if (act.stable && !act_prev) {
            act.pressed_at_us = now;
            act.hold_fired = false;
            act.long_fired = false;
        } else if (act.stable && act_prev) {
            int64_t held_ms = (now - act.pressed_at_us) / 1000;
            if (!act.hold_fired && held_ms >= ACTION_HOLD_MS) {
                act.hold_fired = true;
                if (s_cb) s_cb(T2_BTN_EVT_ACTION_HOLD, s_hw_muted, s_ctx);
            } else if (!act.long_fired && held_ms >= ACTION_LONG_HOLD_MS) {
                act.long_fired = true;
                if (s_cb) s_cb(T2_BTN_EVT_ACTION_LONG_HOLD, s_hw_muted, s_ctx);
            }
        } else if (!act.stable && act_prev) {
            if (!act.hold_fired) {
                if (s_cb) s_cb(T2_BTN_EVT_ACTION_TAP, s_hw_muted, s_ctx);
            }
        }
        act_prev = act.stable;

        /* 3. Volume Up (SW3, top-left) + Volume Down (SW4, bottom-left) + 3 s combo */
        if (vup.stable && vdn.stable) {
            vol_locked = true;
            if (combo_since_us == 0) {
                combo_since_us = now;
                combo_fired = false;
            } else if (!combo_fired && (now - combo_since_us) >= (COMBO_HOLD_MS * 1000LL)) {
                combo_fired = true;
                ESP_LOGI(TAG, "Vol+ & Vol- 3 s combo -> Wi-Fi setup");
                if (s_cb) s_cb(T2_BTN_EVT_WIFI_SETUP_COMBO, s_hw_muted, s_ctx);
            }
        } else if (vol_locked) {
            /* Letting go of one button of the chord must not start the other one's auto-repeat
             * (its press time is from before the hold) */
            combo_since_us = 0;
            combo_fired = false;
            if (!vup.stable && !vdn.stable) vol_locked = false;
        } else {
            combo_since_us = 0;
            combo_fired = false;

            if (vup.stable && !vup_prev) {
                vup.pressed_at_us = now;
                vup.last_repeat_us = now;
                if (s_cb) s_cb(T2_BTN_EVT_VOL_UP, s_hw_muted, s_ctx);
            } else if (vup.stable && (now - vup.pressed_at_us) >= (VOL_REPEAT_START_MS * 1000LL)
                       && (now - vup.last_repeat_us) >= (VOL_REPEAT_STEP_MS * 1000LL)) {
                vup.last_repeat_us = now;
                if (s_cb) s_cb(T2_BTN_EVT_VOL_UP, s_hw_muted, s_ctx);
            }

            if (vdn.stable && !vdn_prev) {
                vdn.pressed_at_us = now;
                vdn.last_repeat_us = now;
                if (s_cb) s_cb(T2_BTN_EVT_VOL_DOWN, s_hw_muted, s_ctx);
            } else if (vdn.stable && (now - vdn.pressed_at_us) >= (VOL_REPEAT_START_MS * 1000LL)
                       && (now - vdn.last_repeat_us) >= (VOL_REPEAT_STEP_MS * 1000LL)) {
                vdn.last_repeat_us = now;
                if (s_cb) s_cb(T2_BTN_EVT_VOL_DOWN, s_hw_muted, s_ctx);
            }
        }
        vup_prev = vup.stable;
        vdn_prev = vdn.stable;

        vTaskDelay(pdMS_TO_TICKS(POLL_MS));
    }
}

esp_err_t t2_buttons_init(t2_btn_cb_t cb, void *ctx)
{
    s_cb = cb;
    s_ctx = ctx;

    gpio_config_t in_cfg = {
        .pin_bit_mask = (1ULL << T2_BTN_ACTION_GPIO) |
                        (1ULL << T2_BTN_VOL_UP_GPIO) |
                        (1ULL << T2_BTN_VOL_DOWN_GPIO) |
                        (1ULL << T2_MUTE_SENSE_GPIO),
        .mode = GPIO_MODE_INPUT,
        .pull_up_en = GPIO_PULLUP_ENABLE,
        .pull_down_en = GPIO_PULLDOWN_DISABLE,
        .intr_type = GPIO_INTR_DISABLE,
    };
    ESP_ERROR_CHECK(gpio_config(&in_cfg));

    s_hw_muted = read_active_low(T2_MUTE_SENSE_GPIO);
    xTaskCreatePinnedToCore(buttons_task, "t2_buttons", 3072, NULL, 5, NULL, 0);
    ESP_LOGI(TAG, "Buttons ready (SW1=IO%d, Vol+=IO%d, Vol-=IO%d, MuteSense=IO%d muted=%d)",
             T2_BTN_ACTION_GPIO, T2_BTN_VOL_UP_GPIO, T2_BTN_VOL_DOWN_GPIO,
             T2_MUTE_SENSE_GPIO, s_hw_muted);
    return ESP_OK;
}

bool t2_buttons_is_hw_muted(void)
{
    return s_hw_muted;
}
