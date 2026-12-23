/**
 * @file t2_timers.c
 * @brief Local timer & alarm manager driving T2's draining 15-LED ring and chimes.
 */

#include "t2_timers.h"
#include "t2_audio.h"
#include "t2_leds.h"
#include "t2_state.h"

#include <string.h>
#include <strings.h>
#include "esp_log.h"
#include "esp_timer.h"
#include "freertos/FreeRTOS.h"
#include "freertos/semphr.h"
#include "freertos/task.h"

static const char *TAG = "t2_timers";

#define MAX_TIMERS 8

typedef struct {
    bool active;
    bool ringing;
    bool is_alarm;
    char label[40];
    int64_t due_us;
    int64_t total_us;
} timer_slot_t;

static timer_slot_t s_slots[MAX_TIMERS];
static SemaphoreHandle_t s_lock = NULL;
static t2_timer_ring_cb_t s_on_ring = NULL;
static void *s_ctx = NULL;

static void timers_task(void *arg)
{
    (void)arg;
    int64_t last_chime_us = 0;

    while (true) {
        vTaskDelay(pdMS_TO_TICKS(250));
        int64_t now = esp_timer_get_time();

        float soonest_frac = -1.0f;
        float soonest_left_s = 0.0f;
        bool any_timer_ring = false;
        bool any_alarm_ring = false;
        bool fire_cb = false;
        char fire_label[40] = {0};
        bool fire_is_alarm = false;

        xSemaphoreTake(s_lock, portMAX_DELAY);
        for (int i = 0; i < MAX_TIMERS; i++) {
            if (!s_slots[i].active) continue;

            if (s_slots[i].ringing) {
                if (s_slots[i].is_alarm) any_alarm_ring = true;
                else any_timer_ring = true;
                continue;
            }

            int64_t left_us = s_slots[i].due_us - now;
            if (left_us <= 0) {
                s_slots[i].ringing = true;
                if (s_slots[i].is_alarm) any_alarm_ring = true;
                else any_timer_ring = true;
                fire_cb = true;
                strncpy(fire_label, s_slots[i].label, sizeof(fire_label) - 1);
                fire_is_alarm = s_slots[i].is_alarm;
            } else if (!s_slots[i].is_alarm) {
                float left_s = (float)left_us / 1e6f;
                if (soonest_frac < 0.0f || left_s < soonest_left_s) {
                    soonest_left_s = left_s;
                    soonest_frac = (s_slots[i].total_us > 0)
                                 ? ((float)left_us / (float)s_slots[i].total_us)
                                 : 0.0f;
                }
            }
        }
        xSemaphoreGive(s_lock);

        t2_status_set_timer(soonest_frac, soonest_left_s, any_timer_ring, any_alarm_ring);

        if (fire_cb) {
            ESP_LOGI(TAG, "%s ringing: %s", fire_is_alarm ? "Alarm" : "Timer", fire_label);
            t2_status_set_state(T2_STATE_ALARM);
            t2_leds_notify_change();
            if (s_on_ring) s_on_ring(fire_label, fire_is_alarm, s_ctx);
        }

        if (any_timer_ring || any_alarm_ring) {
            int64_t interval_us = any_alarm_ring ? 1500000LL : 1100000LL;
            if (now - last_chime_us >= interval_us) {
                last_chime_us = now;
                t2_audio_play_sound(any_alarm_ring ? T2_SOUND_ALARM : T2_SOUND_TIMER);
            }
        }
    }
}

esp_err_t t2_timers_init(t2_timer_ring_cb_t on_ring, void *ctx)
{
    s_on_ring = on_ring;
    s_ctx = ctx;
    s_lock = xSemaphoreCreateMutex();
    if (!s_lock) return ESP_ERR_NO_MEM;
    memset(s_slots, 0, sizeof(s_slots));
    xTaskCreatePinnedToCore(timers_task, "t2_timers", 3072, NULL, 4, NULL, 0);
    return ESP_OK;
}

bool t2_timers_add(const char *label, int duration_s, bool is_alarm)
{
    if (duration_s <= 0) return false;
    xSemaphoreTake(s_lock, portMAX_DELAY);
    int idx = -1;
    for (int i = 0; i < MAX_TIMERS; i++) {
        if (!s_slots[i].active) { idx = i; break; }
    }
    if (idx >= 0) {
        int64_t now = esp_timer_get_time();
        s_slots[idx].active = true;
        s_slots[idx].ringing = false;
        s_slots[idx].is_alarm = is_alarm;
        s_slots[idx].total_us = (int64_t)duration_s * 1000000LL;
        s_slots[idx].due_us = now + s_slots[idx].total_us;
        strncpy(s_slots[idx].label, (label && label[0]) ? label : (is_alarm ? "Alarm" : "Timer"),
                sizeof(s_slots[idx].label) - 1);
        s_slots[idx].label[sizeof(s_slots[idx].label) - 1] = '\0';
        ESP_LOGI(TAG, "Added %s '%s' (%d s)", is_alarm ? "alarm" : "timer", s_slots[idx].label, duration_s);
    }
    xSemaphoreGive(s_lock);
    t2_leds_notify_change();
    return idx >= 0;
}

int t2_timers_cancel(const char *label_or_null)
{
    int removed = 0;
    bool removed_ringing = false;
    bool still_ringing = false;
    xSemaphoreTake(s_lock, portMAX_DELAY);
    for (int i = 0; i < MAX_TIMERS; i++) {
        if (!s_slots[i].active) continue;
        /* Labels are stored truncated, so compare only as far as the stored copy goes */
        if (!label_or_null || !label_or_null[0] ||
            strncasecmp(s_slots[i].label, label_or_null, sizeof(s_slots[i].label) - 1) == 0) {
            if (s_slots[i].ringing) removed_ringing = true;
            s_slots[i].active = false;
            s_slots[i].ringing = false;
            removed++;
        } else if (s_slots[i].ringing) {
            still_ringing = true;
        }
    }
    xSemaphoreGive(s_lock);
    if (removed > 0) {
        t2_status_set_timer(-1.0f, 0.0f, false, false);
        /* Cancelling the one that was ringing must leave the alarm scene, like a dismiss does */
        if (removed_ringing && !still_ringing) {
            t2_status_t st;
            t2_status_get(&st);
            if (st.state == T2_STATE_ALARM) t2_status_set_state(T2_STATE_IDLE);
        }
        t2_leds_notify_change();
    }
    return removed;
}

void t2_timers_cancel_all(void)
{
    t2_timers_cancel(NULL);
}

bool t2_timers_is_ringing(void)
{
    bool r = false;
    xSemaphoreTake(s_lock, portMAX_DELAY);
    for (int i = 0; i < MAX_TIMERS; i++) {
        if (s_slots[i].active && s_slots[i].ringing) { r = true; break; }
    }
    xSemaphoreGive(s_lock);
    return r;
}

void t2_timers_dismiss_ringing(void)
{
    bool dismissed = false;
    xSemaphoreTake(s_lock, portMAX_DELAY);
    for (int i = 0; i < MAX_TIMERS; i++) {
        if (s_slots[i].active && s_slots[i].ringing) {
            s_slots[i].active = false;
            s_slots[i].ringing = false;
            dismissed = true;
        }
    }
    xSemaphoreGive(s_lock);
    if (dismissed) {
        t2_audio_playback_stop(true);
        t2_status_set_timer(-1.0f, 0.0f, false, false);
        t2_status_set_state(T2_STATE_IDLE);
        t2_leds_notify_change();
    }
}
