/**
 * @file t2_timers.c
 * @brief Timers, alarms and reminders: saved to flash, rung on T2's draining 15-LED ring and chimes.
 */

#include "t2_timers.h"
#include "t2_ambient.h"
#include "t2_audio.h"
#include "t2_leds.h"
#include "t2_state.h"

#include <stdlib.h>
#include <string.h>
#include <strings.h>
#include <sys/time.h>
#include <time.h>
#include "cJSON.h"
#include "esp_attr.h"
#include "esp_log.h"
#include "esp_timer.h"
#include "freertos/FreeRTOS.h"
#include "freertos/semphr.h"
#include "freertos/task.h"
#include "nvs.h"

static const char *TAG = "t2_timers";

#define NVS_NS          "t2_timers"
#define NVS_KEY         "v1"
#define LABEL_MAX       80
#define CLOCK_VALID_S   1700000000LL            /* before this, the clock was never set */
#define RING_MAX_US     (10 * 60 * 1000000LL)   /* nobody is here to stop it */
/* The beeps drown out everything else at the mics, so "Franklin" is only heard between them: one burst, then a
 * gap. A voice in the gap holds the next burst, but only so long: a noisy room mustn't silence an alarm. */
#define RING_EVERY_US   (2600 * 1000LL)
#define RING_BURST_US   (900 * 1000LL)          /* until the beeps have died away */
#define RING_HOLD_US    (2200 * 1000LL)         /* quiet after the last sound of a voice */
#define RING_HOLD_MAX_US (8 * 1000000LL)
#define RING_VOICE_DB   12.0f                   /* over the room */
/* T2 was off when it was due. Up to this late it still rings; later than that, Core says it was missed. */
#define LATE_ALARM_S    (30 * 60)
#define LATE_TIMER_S    (10 * 60)
#define SAY_RETRY_US    (45 * 1000000LL)        /* asked Core, but it never said it */
#define SAY_WAIT_US     (3 * 1000000LL)         /* no Core yet */
#define RING_MIN_VOL    30                      /* turned down for the evening, the alarm would be a surprise */

/* What goes to flash */
typedef struct {
    uint32_t id;
    uint8_t kind;
    uint8_t days;
    uint16_t paused;        /* a timer that isn't counting down */
    int32_t total_s;
    int64_t at;             /* Unix time, 0 while the clock isn't set; the seconds left while paused */
    char label[LABEL_MAX];
} saved_t;

typedef struct {
    saved_t s;
    bool active;
    bool ringing;
    bool saying;            /* waiting for Core to say it */
    int64_t due_us;         /* esp_timer time; keeps timers exact when the clock is corrected */
    int64_t ring_since_us;
    int64_t say_next_us;
} slot_t;

static EXT_RAM_BSS_ATTR slot_t s_slots[T2_TIMERS_MAX];
static EXT_RAM_BSS_ATTR saved_t s_save_buf[T2_TIMERS_MAX];
static SemaphoreHandle_t s_lock = NULL;
static t2_timer_say_cb_t s_say = NULL;
static t2_timer_change_cb_t s_changed = NULL;
static void *s_ctx = NULL;
static uint32_t s_next_id = 1;

static const char *KINDS[T2_KIND_COUNT] = { "timer", "alarm", "reminder" };

const char *t2_timers_kind_name(t2_timer_kind_t kind)
{
    return kind < T2_KIND_COUNT ? KINDS[kind] : "timer";
}

int t2_timers_kind_from(const char *name)
{
    for (int i = 0; name && i < T2_KIND_COUNT; i++) {
        if (strcmp(name, KINDS[i]) == 0) return i;
    }
    return -1;
}

/* A label that filled its space may end in the middle of a letter like ’. Core takes that for a broken connection and
 * hangs up, every time T2 comes back. */
static void trim_label(char *label)
{
    const size_t len = strlen(label);
    size_t i = len;
    while (i > 0 && ((unsigned char)label[i - 1] & 0xC0) == 0x80) i--;
    if (i == 0) return;
    const unsigned char lead = (unsigned char)label[i - 1];
    const size_t bytes = lead >= 0xF0 ? 4 : lead >= 0xE0 ? 3 : lead >= 0xC0 ? 2 : 1;
    if (i - 1 + bytes > len) label[i - 1] = '\0';
}

/* Unix time in microseconds, or 0 if the clock was never set */
static int64_t wall_us(void)
{
    struct timeval tv;
    gettimeofday(&tv, NULL);
    return tv.tv_sec > CLOCK_VALID_S ? (int64_t)tv.tv_sec * 1000000LL + tv.tv_usec : 0;
}

static void save_locked(void)
{
    size_t n = 0;
    for (int i = 0; i < T2_TIMERS_MAX; i++) {
        if (s_slots[i].active) s_save_buf[n++] = s_slots[i].s;
    }
    nvs_handle_t h;
    esp_err_t err = nvs_open(NVS_NS, NVS_READWRITE, &h);
    if (err == ESP_OK) {
        if (n > 0) {
            err = nvs_set_blob(h, NVS_KEY, s_save_buf, n * sizeof(saved_t));
        } else {
            err = nvs_erase_key(h, NVS_KEY);
            if (err == ESP_ERR_NVS_NOT_FOUND) err = ESP_OK;
        }
        if (err == ESP_OK) err = nvs_commit(h);
        nvs_close(h);
    }
    if (err != ESP_OK) ESP_LOGE(TAG, "Couldn't save timers: %s", esp_err_to_name(err));
}

static void load(void)
{
    nvs_handle_t h;
    if (nvs_open(NVS_NS, NVS_READONLY, &h) != ESP_OK) return;
    char tz[64];
    size_t len = sizeof(tz);
    if (nvs_get_str(h, "tz", tz, &len) == ESP_OK) {
        setenv("TZ", tz, 1);
        tzset();
    }
    len = sizeof(s_save_buf);
    if (nvs_get_blob(h, NVS_KEY, s_save_buf, &len) == ESP_OK) {
        size_t n = len / sizeof(saved_t);
        for (size_t i = 0; i < n; i++) {
            s_slots[i].s = s_save_buf[i];
            s_slots[i].s.label[LABEL_MAX - 1] = '\0';
            trim_label(s_slots[i].s.label);
            /* Set before the clock was, then the power went: there's no telling when it was due */
            s_slots[i].active = s_slots[i].s.at > 0 && s_slots[i].s.kind < T2_KIND_COUNT;
            if (s_slots[i].s.id >= s_next_id) s_next_id = s_slots[i].s.id + 1;
        }
        ESP_LOGI(TAG, "%u saved timers, alarms and reminders", (unsigned)n);
    }
    nvs_close(h);
}

/* The next time a repeating one is due, at the same local time (across daylight saving) */
static int64_t next_repeat(const saved_t *s, int64_t now_s)
{
    time_t was = (time_t)s->at, now = (time_t)now_s;
    struct tm at, day;
    localtime_r(&was, &at);
    localtime_r(&now, &day);
    for (int i = 0; i <= 7; i++) {
        struct tm t = day;
        t.tm_mday += i;
        t.tm_hour = at.tm_hour;
        t.tm_min = at.tm_min;
        t.tm_sec = at.tm_sec;
        t.tm_isdst = -1;
        time_t next = mktime(&t);
        if (next > now && (s->days & (1 << t.tm_wday))) return (int64_t)next;
    }
    return 0;
}

/* Rang, or was said: a repeating one waits for its next day, any other is over */
static void finish_locked(slot_t *slot)
{
    int64_t now_s = wall_us() / 1000000LL;
    slot->ringing = slot->saying = false;
    slot->due_us = 0;
    int64_t next = (slot->s.days && now_s) ? next_repeat(&slot->s, now_s) : 0;
    if (next) slot->s.at = next;
    else slot->active = false;
}

/* Time left, in microseconds. Alarms and reminders follow the clock; a running timer doesn't. */
static int64_t left_us(slot_t *slot, int64_t now, int64_t wall)
{
    if (slot->s.paused) return INT64_MAX;
    if (slot->due_us && (slot->s.kind == T2_KIND_TIMER || !slot->s.at || !wall)) return slot->due_us - now;
    if (slot->s.at && wall) return slot->s.at * 1000000LL - wall;
    return INT64_MAX;       /* restored, and the clock isn't set yet */
}

static void timers_task(void *arg)
{
    (void)arg;
    int64_t last_chime_us = 0;
    int64_t voice_us = -RING_HOLD_US;
    float room_db = -50.0f;
    bool was_ringing = false;

    while (true) {
        vTaskDelay(pdMS_TO_TICKS(was_ringing ? 40 : 250));
        int64_t now = esp_timer_get_time();
        int64_t wall = wall_us();

        float soonest_frac = -1.0f, soonest_left_s = 0.0f;
        bool timer_ring = false, alarm_ring = false, started = false, due = false, changed = false;
        struct { uint32_t id; uint8_t kind; int late_s; char label[LABEL_MAX]; } say = {0};

        xSemaphoreTake(s_lock, portMAX_DELAY);
        for (int i = 0; i < T2_TIMERS_MAX; i++) {
            slot_t *slot = &s_slots[i];
            if (!slot->active) continue;

            if (wall && !slot->s.at) {              /* set before the clock was */
                slot->s.at = (wall + slot->due_us - now) / 1000000LL;
                changed = true;
            }
            int64_t left = left_us(slot, now, wall);
            if (slot->s.kind == T2_KIND_TIMER && !slot->due_us && left != INT64_MAX) slot->due_us = now + left;

            if (slot->ringing && now - slot->ring_since_us > RING_MAX_US) {
                ESP_LOGW(TAG, "Nobody stopped '%s'", slot->s.label);
                finish_locked(slot);
                changed = true;
                continue;
            }
            if (!slot->ringing && !slot->saying && left <= 0) {
                int64_t late_s = -left / 1000000LL;
                due = true;
                bool missed = late_s > (slot->s.kind == T2_KIND_ALARM ? LATE_ALARM_S : LATE_TIMER_S);
                if (slot->s.kind == T2_KIND_REMINDER || missed) {
                    slot->saying = true;
                    slot->say_next_us = 0;
                } else {
                    slot->ringing = started = true;
                    slot->ring_since_us = now;
                }
                ESP_LOGI(TAG, "%s due: %s (%d s late)", KINDS[slot->s.kind], slot->s.label, (int)late_s);
            }
            if (slot->ringing) {
                if (slot->s.kind == T2_KIND_ALARM) alarm_ring = true;
                else timer_ring = true;
            } else if (slot->saying) {
                if (!say.id && now >= slot->say_next_us) {
                    say.id = slot->s.id;
                    say.kind = slot->s.kind;
                    say.late_s = (int)(-left / 1000000LL);
                    strlcpy(say.label, slot->s.label, sizeof(say.label));
                }
            } else if (slot->s.kind == T2_KIND_TIMER && left != INT64_MAX) {
                float left_s = (float)left / 1e6f;
                if (soonest_frac < 0.0f || left_s < soonest_left_s) {
                    soonest_left_s = left_s;
                    soonest_frac = slot->s.total_s > 0 ? left_s / (float)slot->s.total_s : 0.0f;
                    if (soonest_frac > 1.0f) soonest_frac = 1.0f;
                }
            }
        }
        if (changed) save_locked();
        xSemaphoreGive(s_lock);

        t2_status_set_timer(soonest_frac, soonest_left_s, timer_ring, alarm_ring);

        if (wall) t2_leds_check_morning(wall / 1000000LL);
        /* "Good night" and "lights off" last until something goes off, or the morning */
        if (due && t2_leds_get_light_mode() == T2_LIGHT_OFF) t2_leds_set_light_mode(T2_LIGHT_GLOW, 1.0f);
        if (timer_ring || alarm_ring) {
            /* Core may say "idle" meanwhile, for a wake that turned out to be the alarm's own beeps */
            t2_status_t st;
            t2_status_get(&st);
            if (started && alarm_ring) t2_ambient_stop(1.0f);       /* time to get up */
            if (started && st.volume_pct < RING_MIN_VOL) t2_audio_set_volume(RING_MIN_VOL);  /* until it stops, or Vol- */
            if (started || st.state == T2_STATE_IDLE) {
                t2_status_set_state(T2_STATE_ALARM);
                t2_leds_notify_change();
            }
        }
        if (timer_ring || alarm_ring) {
            int64_t since_us = now - last_chime_us;
            t2_audio_meters_t heard;
            t2_audio_get_meters(&heard);
            if (!started && since_us > RING_BURST_US && heard.echo_ref_dbfs < -80.0f) {
                if (heard.clean_dbfs > room_db + RING_VOICE_DB) voice_us = now;
                room_db += heard.clean_dbfs < room_db ? 0.3f * (heard.clean_dbfs - room_db) : 0.05f;
            }
            bool voice = now - voice_us < RING_HOLD_US && since_us < RING_HOLD_MAX_US;
            if (started || (since_us >= RING_EVERY_US && !voice)) {
                last_chime_us = now;
                t2_audio_play_sound(alarm_ring ? T2_SOUND_ALARM : T2_SOUND_TIMER);
            }
        } else if (was_ringing) {                   /* stopped, or rang itself out */
            t2_status_t st;
            t2_status_get(&st);
            t2_audio_set_volume(st.volume_pct);
            if (st.state == T2_STATE_ALARM) t2_status_set_state(T2_STATE_IDLE);
            t2_leds_notify_change();
        }
        was_ringing = timer_ring || alarm_ring;

        if (say.id && !was_ringing) {
            bool asked = s_say && s_say(say.id, (t2_timer_kind_t)say.kind, say.label, say.late_s, s_ctx);
            xSemaphoreTake(s_lock, portMAX_DELAY);
            for (int i = 0; i < T2_TIMERS_MAX; i++) {
                if (s_slots[i].active && s_slots[i].s.id == say.id) {
                    s_slots[i].say_next_us = now + (asked ? SAY_RETRY_US : SAY_WAIT_US);
                }
            }
            xSemaphoreGive(s_lock);
        }
        if ((changed || started) && s_changed) s_changed(s_ctx);
    }
}

esp_err_t t2_timers_init(t2_timer_say_cb_t say, t2_timer_change_cb_t changed, void *ctx)
{
    s_say = say;
    s_changed = changed;
    s_ctx = ctx;
    s_lock = xSemaphoreCreateMutex();
    if (!s_lock) return ESP_ERR_NO_MEM;
    load();
    /* Internal stack: this task writes to flash */
    return xTaskCreatePinnedToCore(timers_task, "t2_timers", 4608, NULL, 4, NULL, 0) == pdPASS
           ? ESP_OK : ESP_ERR_NO_MEM;
}

bool t2_timers_add(t2_timer_kind_t kind, const char *label, int seconds, int64_t at, uint8_t days)
{
    int64_t now = esp_timer_get_time(), wall = wall_us();
    if (kind >= T2_KIND_COUNT || (seconds <= 0 && (at <= 0 || !wall))) return false;
    slot_t *slot = NULL;
    xSemaphoreTake(s_lock, portMAX_DELAY);
    for (int i = 0; i < T2_TIMERS_MAX && !slot; i++) {
        if (!s_slots[i].active) slot = &s_slots[i];
    }
    if (slot) {
        memset(slot, 0, sizeof(*slot));
        slot->active = true;
        slot->s.id = s_next_id++;
        slot->s.kind = (uint8_t)kind;
        slot->s.days = days & 0x7F;
        slot->s.at = at > 0 ? at : (wall ? wall / 1000000LL + seconds : 0);
        slot->s.total_s = seconds > 0 ? seconds : (int32_t)(at - wall / 1000000LL);
        if (seconds > 0) slot->due_us = now + (int64_t)seconds * 1000000LL;
        strlcpy(slot->s.label, (label && label[0]) ? label : (kind == T2_KIND_ALARM ? "Alarm" : "Timer"),
                sizeof(slot->s.label));
        trim_label(slot->s.label);
        ESP_LOGI(TAG, "Added %s '%s' (%d s)", KINDS[kind], slot->s.label, (int)slot->s.total_s);
        save_locked();
    }
    xSemaphoreGive(s_lock);
    if (!slot) ESP_LOGW(TAG, "No room for another %s", KINDS[kind]);
    t2_leds_notify_change();
    if (s_changed) s_changed(s_ctx);
    return slot != NULL;
}

/* The one ringing was stopped or cancelled: leave the alarm scene */
static void quiet_ring(void)
{
    t2_status_t st;
    t2_status_get(&st);
    t2_audio_stop_sound();
    t2_status_set_timer(-1.0f, 0.0f, false, false);
    if (st.state == T2_STATE_ALARM) t2_status_set_state(T2_STATE_IDLE);
}

int t2_timers_cancel(uint32_t id, int kind, const char *label)
{
    int removed = 0;
    bool was_ringing = false, still_ringing = false;
    xSemaphoreTake(s_lock, portMAX_DELAY);
    for (int i = 0; i < T2_TIMERS_MAX; i++) {
        slot_t *slot = &s_slots[i];
        if (!slot->active) continue;
        bool match = id ? slot->s.id == id
                        : (kind < 0 || slot->s.kind == kind) &&
                          /* Labels are stored truncated, so compare only as far as the stored copy goes */
                          (!label || !label[0] || strncasecmp(slot->s.label, label, LABEL_MAX - 1) == 0);
        if (match) {
            was_ringing |= slot->ringing;
            slot->active = slot->ringing = slot->saying = false;
            removed++;
        } else {
            still_ringing |= slot->ringing;
        }
    }
    if (removed) save_locked();
    xSemaphoreGive(s_lock);
    if (removed) {
        if (was_ringing && !still_ringing) quiet_ring();
        t2_leds_notify_change();
    }
    if (s_changed) s_changed(s_ctx);
    return removed;
}

bool t2_timers_change(uint32_t id, int seconds, int pause)
{
    const int64_t now = esp_timer_get_time(), wall = wall_us();
    bool changed = false;
    xSemaphoreTake(s_lock, portMAX_DELAY);
    for (int i = 0; i < T2_TIMERS_MAX; i++) {
        slot_t *slot = &s_slots[i];
        if (!slot->active || slot->s.id != id || slot->s.kind != T2_KIND_TIMER || slot->ringing || slot->saying) continue;
        int64_t left_s = seconds;
        if (left_s <= 0) {
            const int64_t left = left_us(slot, now, wall);
            left_s = slot->s.paused ? slot->s.at : left == INT64_MAX ? 0 : (left + 500000LL) / 1000000LL;
        }
        if (left_s < 1) break;              /* going off this very moment */
        if (left_s > slot->s.total_s) slot->s.total_s = (int32_t)left_s;
        if (pause >= 0) slot->s.paused = pause ? 1 : 0;
        if (slot->s.paused) {
            slot->s.at = left_s;
            slot->due_us = 0;
        } else {
            slot->s.at = wall ? wall / 1000000LL + left_s : 0;
            slot->due_us = now + left_s * 1000000LL;
        }
        ESP_LOGI(TAG, "'%s' has %d s left%s", slot->s.label, (int)left_s, slot->s.paused ? ", paused" : "");
        save_locked();
        changed = true;
        break;
    }
    xSemaphoreGive(s_lock);
    t2_leds_notify_change();
    if (s_changed) s_changed(s_ctx);
    return changed;
}

void t2_timers_said(uint32_t id)
{
    xSemaphoreTake(s_lock, portMAX_DELAY);
    for (int i = 0; i < T2_TIMERS_MAX; i++) {
        if (s_slots[i].active && s_slots[i].saying && s_slots[i].s.id == id) finish_locked(&s_slots[i]);
    }
    save_locked();
    xSemaphoreGive(s_lock);
    if (s_changed) s_changed(s_ctx);
}

bool t2_timers_is_ringing(void)
{
    bool r = false;
    xSemaphoreTake(s_lock, portMAX_DELAY);
    for (int i = 0; i < T2_TIMERS_MAX && !r; i++) r = s_slots[i].active && s_slots[i].ringing;
    xSemaphoreGive(s_lock);
    return r;
}

void t2_timers_dismiss_ringing(void)
{
    bool dismissed = false;
    xSemaphoreTake(s_lock, portMAX_DELAY);
    for (int i = 0; i < T2_TIMERS_MAX; i++) {
        if (s_slots[i].active && s_slots[i].ringing) {
            finish_locked(&s_slots[i]);
            dismissed = true;
        }
    }
    if (dismissed) save_locked();
    xSemaphoreGive(s_lock);
    if (dismissed) {
        t2_audio_playback_stop(true);
        quiet_ring();
        t2_leds_notify_change();
        if (s_changed) s_changed(s_ctx);
    }
}

void t2_timers_set_clock(int64_t unix_s, const char *tz)
{
    int64_t wall = wall_us();
    if (unix_s > CLOCK_VALID_S && (!wall || llabs(wall / 1000000LL - unix_s) > 5)) {
        struct timeval tv = { .tv_sec = (time_t)unix_s };
        settimeofday(&tv, NULL);
        ESP_LOGI(TAG, "Clock set by Core");
    }
    const char *old = getenv("TZ");
    if (tz && tz[0] && strlen(tz) < 64 && (!old || strcmp(old, tz) != 0)) {
        xSemaphoreTake(s_lock, portMAX_DELAY);
        setenv("TZ", tz, 1);
        tzset();
        nvs_handle_t h;
        if (nvs_open(NVS_NS, NVS_READWRITE, &h) == ESP_OK) {
            nvs_set_str(h, "tz", tz);
            nvs_commit(h);
            nvs_close(h);
        }
        xSemaphoreGive(s_lock);
    }
}

char *t2_timers_json(void)
{
    cJSON *root = cJSON_CreateObject();
    cJSON_AddStringToObject(root, "type", "timers");
    cJSON *items = cJSON_AddArrayToObject(root, "items");
    xSemaphoreTake(s_lock, portMAX_DELAY);
    for (int i = 0; i < T2_TIMERS_MAX; i++) {
        const slot_t *slot = &s_slots[i];
        if (!slot->active) continue;
        cJSON *item = cJSON_CreateObject();
        cJSON_AddNumberToObject(item, "id", slot->s.id);
        cJSON_AddStringToObject(item, "kind", KINDS[slot->s.kind]);
        cJSON_AddStringToObject(item, "label", slot->s.label);
        if (slot->s.paused) {
            cJSON_AddTrueToObject(item, "paused");
            cJSON_AddNumberToObject(item, "left_s", (double)slot->s.at);
        }
        cJSON_AddNumberToObject(item, "at", slot->s.paused ? 0 : (double)slot->s.at);
        cJSON_AddNumberToObject(item, "days", slot->s.days);
        if (slot->ringing) cJSON_AddTrueToObject(item, "ringing");
        cJSON_AddItemToArray(items, item);
    }
    xSemaphoreGive(s_lock);
    char *out = cJSON_PrintUnformatted(root);
    cJSON_Delete(root);
    return out;
}
