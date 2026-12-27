/**
 * @file main.c
 * @brief T2 Voice Endpoint Conductor — fast, reliable ESP32-S3 voice loop.
 *
 * Boot sequence (power-safe for both 500 mA USB ports & 1.5A/3A USB-C chargers):
 *   1. NVS config + shared state
 *   2. USB-C CC1/CC2 ADC sense -> enforces LED current cap & volume cap BEFORE
 *      turning on LEDs, speaker amp, or Wi-Fi radio!
 *   3. 15-LED RMT perimeter ring (instant boot rainbow)
 *   4. Synthesize harmonic earcons in PSRAM
 *   5. Shared I2C + Full-duplex I2S TDM + ES7210 (R, L, EchoRef) + ES8311 + PAM8302A
 *   6. Core-1 ESP-SR AFE (2-mic AEC + NS + VAD) + pluggable Stage-1 wake ("Franklin")
 *   7. 4-corner buttons + hardware mute latch sense (GPIO40) + local timers
 *   8. USB-Serial/JTAG bring-up CLI
 *   9. Wi-Fi STA (PS-OFF) + persistent Franklin Link WebSocket -> Core
 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "cJSON.h"
#include "esp_heap_caps.h"
#include "esp_log.h"
#include "esp_system.h"
#include "esp_timer.h"
#include "freertos/FreeRTOS.h"
#include "freertos/queue.h"
#include "freertos/task.h"

#include "t2_ambient.h"
#include "t2_audio.h"
#include "t2_board.h"
#include "t2_buttons.h"
#include "t2_cli.h"
#include "t2_codec.h"
#include "t2_leds.h"
#include "t2_link.h"
#include "t2_power.h"
#include "t2_sounds.h"
#include "t2_state.h"
#include "t2_timers.h"
#include "t2_usb_dev.h"
#include "t2_usb_link.h"
#include "t2_wifi.h"

static const char *TAG = "t2_main";

typedef enum {
    EV_AUDIO_WAKE = 0,
    EV_AUDIO_BARGE_IN,
    EV_AUDIO_REPLY_ENDED,
    EV_AUDIO_NEAR_MISS,
    EV_AUDIO_VAD_START,
    EV_AUDIO_VAD_END,
    EV_BTN_ACTION_TAP,
    EV_BTN_ACTION_HOLD,
    EV_BTN_ACTION_LONG_HOLD,
    EV_BTN_VOL_UP,
    EV_BTN_VOL_DOWN,
    EV_BTN_WIFI_SETUP,
    EV_BTN_MUTE_CHANGED,
    EV_WIFI_CHANGED,
    EV_LINK_CHANGED,
    EV_LINK_JSON,
} app_ev_type_t;

typedef struct {
    app_ev_type_t type;
    bool flag;
    char *json; /* heap-owned for EV_LINK_JSON */
} app_ev_t;

static QueueHandle_t s_ev_q = NULL;
static volatile bool s_link_started = false;

static void post_ev(app_ev_type_t type, bool flag, char *json)
{
    if (!s_ev_q) {
        free(json);
        return;
    }
    app_ev_t ev = { .type = type, .flag = flag, .json = json };
    /* The link's tasks can wait a moment while the conductor saves something to flash: a lost "wake_accept"
     * leaves T2 deaf. The audio task can't wait. */
    if (xQueueSend(s_ev_q, &ev, json ? pdMS_TO_TICKS(300) : 0) != pdTRUE) {
        if (json) ESP_LOGW(TAG, "Too busy: dropped a message from Core");
        free(json);
    }
}

/* ---- Callbacks from subsystems -> single conductor queue ---- */
static void on_audio_event(t2_audio_event_t evt, void *ctx)
{
    (void)ctx;
    switch (evt) {
        case T2_AUDIO_EVT_WAKE:      post_ev(EV_AUDIO_WAKE, false, NULL); break;
        case T2_AUDIO_EVT_WAKE_QUIET: post_ev(EV_AUDIO_WAKE, true, NULL); break;
        case T2_AUDIO_EVT_BARGE_IN:  post_ev(EV_AUDIO_BARGE_IN, false, NULL); break;
        case T2_AUDIO_EVT_NEAR_MISS: post_ev(EV_AUDIO_NEAR_MISS, false, NULL); break;
        case T2_AUDIO_EVT_REPLY_ENDED: post_ev(EV_AUDIO_REPLY_ENDED, false, NULL); break;
        case T2_AUDIO_EVT_VAD_START: post_ev(EV_AUDIO_VAD_START, false, NULL); break;
        case T2_AUDIO_EVT_VAD_END:   post_ev(EV_AUDIO_VAD_END, false, NULL); break;
    }
}

static void on_audio_pcm(const int16_t *pcm16, size_t samples, void *ctx)
{
    (void)ctx;
    /* Direct zero-copy binary PCM uplink on Core 1 -> WS */
    t2_link_send_pcm(pcm16, samples);
}

static void on_button_event(t2_btn_event_t evt, bool muted, void *ctx)
{
    (void)ctx;
    static const char *const names[] = {
        [T2_BTN_EVT_ACTION_TAP] = "Action tap",          [T2_BTN_EVT_ACTION_HOLD] = "Action hold",
        [T2_BTN_EVT_ACTION_LONG_HOLD] = "Action 5 s hold", [T2_BTN_EVT_VOL_UP] = "Vol+",
        [T2_BTN_EVT_VOL_DOWN] = "Vol-",                  [T2_BTN_EVT_WIFI_SETUP_COMBO] = "Vol+ & Vol- combo",
        [T2_BTN_EVT_MUTE_CHANGED] = "Mute latch",
    };
    if ((unsigned)evt < sizeof(names) / sizeof(names[0]) && names[evt]) {
        ESP_LOGI(TAG, "Button: %s%s", names[evt],
                 evt == T2_BTN_EVT_MUTE_CHANGED ? (muted ? " -> muted" : " -> unmuted") : "");
    }
    switch (evt) {
        case T2_BTN_EVT_ACTION_TAP:       post_ev(EV_BTN_ACTION_TAP, false, NULL); break;
        case T2_BTN_EVT_ACTION_HOLD:      post_ev(EV_BTN_ACTION_HOLD, false, NULL); break;
        case T2_BTN_EVT_ACTION_LONG_HOLD: post_ev(EV_BTN_ACTION_LONG_HOLD, false, NULL); break;
        case T2_BTN_EVT_VOL_UP:           post_ev(EV_BTN_VOL_UP, false, NULL); break;
        case T2_BTN_EVT_VOL_DOWN:         post_ev(EV_BTN_VOL_DOWN, false, NULL); break;
        case T2_BTN_EVT_WIFI_SETUP_COMBO: post_ev(EV_BTN_WIFI_SETUP, false, NULL); break;
        case T2_BTN_EVT_MUTE_CHANGED:     post_ev(EV_BTN_MUTE_CHANGED, muted, NULL); break;
    }
}

static void on_wifi_changed(bool connected, void *ctx)
{
    (void)ctx;
    post_ev(EV_WIFI_CHANGED, connected, NULL);
}

static void on_link_connected(bool connected, void *ctx)
{
    (void)ctx;
    post_ev(EV_LINK_CHANGED, connected, NULL);
}

static void on_link_json(const char *json_str, size_t len, void *ctx)
{
    (void)ctx;
    char *copy = malloc(len + 1);
    if (!copy) return;
    memcpy(copy, json_str, len);
    copy[len] = '\0';
    post_ev(EV_LINK_JSON, false, copy);
}

static void on_link_audio(const int16_t *pcm16, size_t samples, void *ctx)
{
    (void)ctx;
    t2_audio_playback_push(pcm16, samples);
}

#define REMINDER_CHIME_US   (5 * 60 * 1000000LL)

/* A reminder is due, or T2 was off when an alarm was. Core says it out loud and answers with
 * `reminder_done`. Without a Core, chime now and then until there is one. */
static bool on_timer_say(uint32_t id, t2_timer_kind_t kind, const char *label, int late_s, void *ctx)
{
    (void)ctx;
    static int64_t s_chimed_us = 0;
    if (!t2_link_is_connected()) {
        int64_t now = esp_timer_get_time();
        if (kind == T2_KIND_REMINDER && (s_chimed_us == 0 || now - s_chimed_us > REMINDER_CHIME_US)) {
            s_chimed_us = now;
            t2_audio_play_sound(T2_SOUND_TIMER);
        }
        return false;
    }
    cJSON *root = cJSON_CreateObject();
    cJSON_AddStringToObject(root, "type", "reminder_due");
    cJSON_AddNumberToObject(root, "id", id);
    cJSON_AddStringToObject(root, "kind", t2_timers_kind_name(kind));
    cJSON_AddStringToObject(root, "label", label);
    cJSON_AddNumberToObject(root, "late_s", late_s);
    char *json = cJSON_PrintUnformatted(root);
    cJSON_Delete(root);
    bool sent = json && t2_link_send_json(json) == ESP_OK;
    free(json);
    return sent;
}

static void on_timers_changed(void *ctx)
{
    (void)ctx;
    char *json = t2_timers_json();
    if (json) t2_link_send_json(json);
    free(json);
}

static void tell_ambient(void)
{
    char json[80];
    int left_s;
    const t2_noise_kind_t kind = t2_ambient_playing(&left_s);
    snprintf(json, sizeof(json), "{\"type\":\"ambient\",\"sound\":\"%s\",\"left_s\":%d}", t2_noise_name(kind), left_s);
    ESP_LOGI(TAG, "Sleep sound: %s", t2_noise_name(kind));
    t2_link_send_json(json);
}

/* ---- Helpers ---- */
static t2_device_state_t parse_state(const char *s)
{
    if (!s) return T2_STATE_IDLE;
    if (strcmp(s, "listening") == 0)    return T2_STATE_LISTENING;
    if (strcmp(s, "transcribing") == 0) return T2_STATE_TRANSCRIBING;
    if (strcmp(s, "thinking") == 0)     return T2_STATE_THINKING;
    if (strcmp(s, "working") == 0)      return T2_STATE_WORKING;
    if (strcmp(s, "speaking") == 0)     return T2_STATE_SPEAKING;
    if (strcmp(s, "error") == 0)        return T2_STATE_ERROR;
    if (strcmp(s, "alarm") == 0)        return T2_STATE_ALARM;
    return T2_STATE_IDLE;
}

static t2_tint_t parse_tint(const char *s)
{
    if (!s) return T2_TINT_NONE;
    if (strcmp(s, "done") == 0)    return T2_TINT_DONE;
    if (strcmp(s, "waiting") == 0) return T2_TINT_WAITING;
    if (strcmp(s, "failed") == 0)  return T2_TINT_FAILED;
    return T2_TINT_NONE;
}

static t2_task_state_t parse_task_state(const char *s)
{
    if (!s) return T2_TASK_NONE;
    if (strcmp(s, "running") == 0) return T2_TASK_RUNNING;
    if (strcmp(s, "waiting") == 0) return T2_TASK_WAITING;
    if (strcmp(s, "blocked") == 0) return T2_TASK_BLOCKED;
    if (strcmp(s, "ready") == 0)   return T2_TASK_READY;
    if (strcmp(s, "done") == 0)    return T2_TASK_DONE;
    if (strcmp(s, "failed") == 0)  return T2_TASK_FAILED;
    return T2_TASK_NONE;
}

static void apply_volume_step(int delta_pct)
{
    t2_status_t st;
    t2_status_get(&st);
    int next = (int)st.volume_pct + delta_pct;
    if (next < 0) next = 0;
    if (next > (int)st.volume_cap_pct) next = (int)st.volume_cap_pct;

    t2_status_set_volume((uint8_t)next, true);
    t2_audio_set_volume((uint8_t)next);
    t2_config_save_volume((uint8_t)next);
    t2_leds_notify_change();
    t2_audio_play_sound(T2_SOUND_TICK);
    t2_link_send_volume((uint8_t)next);
}

/* A wake from the less certain detector, sent to Core without lights or chime: they come
 * when Core answers "wake_accept" (within QUIET_WAKE_TIMEOUT_US), or never. */
#define QUIET_WAKE_TIMEOUT_US   6000000LL    /* longer than Core waits for slow Wi-Fi (PREROLL_MAX_S) */
static int64_t s_quiet_wake_us = 0;

/* Laptop recording mode: Core captures a clean 30 s clip over USB Link. Detect the wake word
 * silently (no chime / LEDs / uplink flush) while recording, and auto-close if Core disappears. */
static bool s_recording = false;
static int64_t s_recording_until_us = 0;

static void set_recording_mode(bool on, int seconds)
{
    if (on && !t2_usb_link_is_active()) {
        ESP_LOGW(TAG, "Refusing recording: no USB Link to laptop");
        t2_audio_play_sound(T2_SOUND_ERROR);
        return;
    }
    s_recording = on;
    if (on) {
        if (seconds < 1) seconds = 1;
        if (seconds > 60) seconds = 60;
        s_recording_until_us = esp_timer_get_time() + (int64_t)(seconds + 3) * 1000000LL;
    } else {
        s_recording_until_us = 0;
    }
    t2_audio_set_recording(on);
    ESP_LOGI(TAG, "Recording mode %s", on ? "on" : "off");
}

static void start_quiet_turn(void)
{
    t2_status_t st;
    t2_status_get(&st);
    if (st.muted || !t2_link_is_connected()) {
        t2_audio_playback_duck(false);
        return;
    }
    bool is_barge = t2_audio_is_playing() || (st.state == T2_STATE_SPEAKING) || t2_timers_is_ringing();
    s_quiet_wake_us = esp_timer_get_time();
    /* All 1.4 s Stage-2 was made for: with 0.7 s it turned down a third of real "Franklin"s */
    const int preroll_ms = 1400;
    t2_link_send_wake("voice", false, is_barge, preroll_ms);
    t2_audio_set_streaming(true, true, preroll_ms);
}

/* Stop a quiet wake's uplink: Core rejected it, never answered, or the turn was cancelled.
 * A live session keeps its own uplink. */
static void end_quiet_turn(void)
{
    s_quiet_wake_us = 0;
    t2_status_t st;
    t2_status_get(&st);
    t2_audio_set_streaming(st.live_active, false, 0);
    t2_audio_playback_duck(false);
}

/* The mic must never keep streaming in the dark: if Core has not answered a quiet wake in
 * time (dropped message, Stage-2 crash), close the uplink locally. */
static void expire_quiet_turn(void)
{
    if (s_quiet_wake_us == 0) return;
    if ((esp_timer_get_time() - s_quiet_wake_us) < QUIET_WAKE_TIMEOUT_US) return;
    ESP_LOGW(TAG, "Core never answered a quiet wake; closing the uplink");
    end_quiet_turn();
}

/* T2 shows "listening" as soon as it hears its name and Core opens the conversation within a second
 * or so. If Core never does (a lost message), don't stay blue with the mic on. */
#define LISTENING_ALONE_US      15000000LL
static void expire_lone_listening(void)
{
    t2_status_t st;
    t2_status_get(&st);
    if (st.state != T2_STATE_LISTENING || st.live_active || s_recording) return;
    if (esp_timer_get_time() - st.state_since_us < LISTENING_ALONE_US) return;
    t2_config_t cfg;
    t2_config_get(&cfg);
    if (cfg.voice_mode != T2_VOICE_DUPLEX) return;      /* classic turns never go live */
    ESP_LOGW(TAG, "Listening, but Core never opened a conversation; going idle");
    s_quiet_wake_us = 0;
    t2_audio_set_streaming(false, false, 0);
    t2_link_send_stop(false);
    t2_status_set_state(T2_STATE_IDLE);
    t2_leds_notify_change();
}

/* T2 lost the Core it was talking to, or was plugged in or unplugged and has another one now. The conversation is
 * over: without this T2 stayed "live", sending the mic to a Core that never asked for it and ignoring half of the
 * times it heard its name, or kept its talking lights on for good. */
static bool s_finish_talking = false;
static void end_conversation(void)
{
    t2_status_t st;
    t2_status_get(&st);
    s_quiet_wake_us = 0;
    t2_audio_set_streaming(false, false, 0);
    t2_status_set_live(false, false);
    if (st.state == T2_STATE_SPEAKING && t2_audio_is_playing()) {
        s_finish_talking = true;    /* let it say what it has: see below */
    } else if (st.state == T2_STATE_LISTENING || st.state == T2_STATE_TRANSCRIBING || st.state == T2_STATE_THINKING ||
               st.state == T2_STATE_WORKING || st.state == T2_STATE_SPEAKING) {
        t2_status_set_state(T2_STATE_IDLE);
    }
}

static void expire_talking(void)
{
    if (!s_finish_talking || t2_audio_is_playing()) return;
    s_finish_talking = false;
    t2_status_t st;
    t2_status_get(&st);
    if (st.state != T2_STATE_SPEAKING || st.live_active) return;    /* the new Core is talking */
    t2_status_set_state(T2_STATE_IDLE);
    t2_leds_notify_change();
}

/* Core says when it starts and stops talking. If the second message never makes it, T2 kept its talking lights on, and
 * took the next "Franklin" for an interruption, minutes later. A voice that has yet to start gets this long. */
#define SPEAKING_ALONE_US       25000000LL
static void expire_silent_speaking(void)
{
    static int64_t s_heard_us = 0;
    t2_status_t st;
    t2_status_get(&st);
    const int64_t now = esp_timer_get_time();
    if (st.state != T2_STATE_SPEAKING || st.live_active || t2_audio_is_playing()) {
        s_heard_us = now;
        return;
    }
    if (now - s_heard_us < SPEAKING_ALONE_US) return;
    ESP_LOGW(TAG, "Core never said it was done talking; going idle");
    t2_status_set_state(T2_STATE_IDLE);
    t2_leds_notify_change();
}

/* "Good night", quiet mode and night mode: nothing T2 wasn't asked for makes a sound */
static bool hush(const t2_status_t *st)
{
    return st->quiet_mode || st->night_mode || t2_leds_get_light_mode() == T2_LIGHT_OFF;
}

/* Core confirmed a quiet wake: now show it like any other */
static void confirm_quiet_turn(void)
{
    if (s_quiet_wake_us == 0) return;
    bool fresh = (esp_timer_get_time() - s_quiet_wake_us) < QUIET_WAKE_TIMEOUT_US;
    t2_status_t st;
    t2_status_get(&st);
    if (!fresh || st.muted) {
        end_quiet_turn();
        return;
    }
    const int waited_ms = (int)((esp_timer_get_time() - s_quiet_wake_us) / 1000);
    s_quiet_wake_us = 0;
    t2_config_t cfg;
    t2_config_get(&cfg);
    const bool was_playing = t2_audio_is_playing();
    if (was_playing) t2_audio_playback_stop(true);
    t2_timers_dismiss_ringing();
    t2_leds_trigger_wake_instant();
    t2_link_send_timing(was_playing ? "interrupt_to_silence" : "wake_to_light",
                        was_playing ? "name" : "checked", waited_ms);
    t2_status_set_state(T2_STATE_LISTENING);
    t2_leds_notify_change();
    if (cfg.wake_chime && !was_playing) {
        t2_audio_play_sound(T2_SOUND_WAKE);
    }
}

/* Wi-Fi failures are spoken with a prerecorded prompt in Franklin's voice. Wait through a few
 * reconnect attempts before announcing, and announce once per outage; trying to talk to T2
 * while it is offline announces it again. */
#define WIFI_DOWN_ANNOUNCE_US   10000000LL
static int64_t s_wifi_down_since_us = 0;
static bool s_wifi_error_announced = false;
static int64_t s_wifi_voice_until_us = 0;

static void announce_wifi_error(void)
{
    const t2_sound_clip_t *clip = t2_sounds_get(T2_SOUND_WIFI_ERROR);
    if (!clip || !clip->samples || clip->count == 0) {
        t2_audio_play_sound(T2_SOUND_ERROR);
        return;
    }
    if (t2_audio_is_playing()) {
        t2_audio_playback_stop(true);
    }
    t2_audio_play_sound(T2_SOUND_WIFI_ERROR);
    s_wifi_voice_until_us = esp_timer_get_time() +
                            (int64_t)((double)clip->count * 1000000.0 / T2_AUDIO_SAMPLE_RATE);
    /* Restart the error flash on every attempt, then speak the reason */
    t2_status_set_state(T2_STATE_IDLE);
    t2_status_set_state(T2_STATE_ERROR);
    t2_leds_notify_change();
    ESP_LOGW(TAG, "Wi-Fi unavailable: playing spoken error prompt");
}

static void check_wifi_failure_announcement(void)
{
    int64_t now = esp_timer_get_time();
    t2_status_t st;
    t2_status_get(&st);
    if (st.wifi_connected) {
        s_wifi_down_since_us = 0;
        s_wifi_error_announced = false;
        return;
    }
    if (t2_wifi_is_setup_active() || t2_usb_link_is_active()) {
        s_wifi_down_since_us = 0;   /* setup portal or USB Link is a working alternative */
        s_wifi_error_announced = false;
        return;
    }
    if (s_wifi_down_since_us == 0) {
        s_wifi_down_since_us = now;
        return;
    }
    if (s_wifi_error_announced || (now - s_wifi_down_since_us) < WIFI_DOWN_ANNOUNCE_US) return;
    if ((st.state != T2_STATE_IDLE && st.state != T2_STATE_ERROR) || t2_timers_is_ringing()) return;
    s_wifi_error_announced = true;
    if (hush(&st)) return;          /* the router restarting at 3 AM is no reason to talk; trying to use T2 says why */
    announce_wifi_error();
}

static void start_turn(const char *source, bool follow_up)
{
    t2_status_t st;
    t2_config_t cfg;
    t2_status_get(&st);
    t2_config_get(&cfg);

    if (st.muted) {
        t2_audio_play_sound(T2_SOUND_ERROR);
        return;
    }

    bool is_barge = t2_audio_is_playing() || (st.state == T2_STATE_SPEAKING);
    s_quiet_wake_us = 0; /* a real turn supersedes a pending quiet one: don't let it expire this uplink */

    if (!t2_link_is_connected()) {
        if (!t2_wifi_is_connected()) {
            /* No Wi-Fi: say why instead of only flashing red */
            announce_wifi_error();
        } else if (strcmp(source, "voice") != 0) {
            /* Wi-Fi is up but Core is unreachable: button attempts still show the error */
            t2_leds_trigger_wake_instant();
            t2_audio_play_sound(T2_SOUND_ERROR);
            t2_status_set_state(T2_STATE_ERROR);
            t2_leds_notify_change();
        } else {
            ESP_LOGW(TAG, "Voice wake while Core is disconnected (ignored)");
        }
        return;
    }

    /* Instant visual feedback (if button-triggered; voice wake already fired LEDs in audio_fetch_task!) */
    if (strcmp(source, "voice") != 0) {
        t2_leds_trigger_wake_instant();
    }
    if (is_barge) {
        t2_audio_playback_cut();
    }

    t2_status_set_state(T2_STATE_LISTENING);
    t2_leds_notify_change();

    if (cfg.wake_chime && !follow_up && !is_barge) {
        t2_audio_play_sound(T2_SOUND_WAKE);
    }

    /* Flush preroll: 1.4 s for voice wake (gives Core Stage-2 full context of "Franklin"),
     * 400 ms for a follow-up */
    int preroll_ms = (strcmp(source, "button") == 0) ? 0 : (follow_up ? 400 : 1400);
    t2_link_send_wake(source, follow_up, is_barge, preroll_ms);
    if (strcmp(source, "voice") == 0 && !follow_up) {
        t2_link_send_timing("wake_to_light", "instant", 0);     /* lit in the audio task, within a frame */
    }
    t2_audio_set_streaming(true, preroll_ms > 0, preroll_ms);
}

/* A scan blocks for 2-4 s: run it on its own task so buttons and Core messages keep flowing.
 * Internal-RAM stack: the Wi-Fi driver may write its NVS config. */
static volatile bool s_scan_running = false;

static void wifi_scan_task(void *arg)
{
    (void)arg;
    char *buf = malloc(1536);
    char *resp = malloc(1600);
    if (buf && resp) {
        t2_wifi_scan_json(buf, 1536);
        snprintf(resp, 1600, "{\"type\":\"wifi_scan_result\",\"data\":%s}", buf);
        t2_link_send_json(resp);
    }
    free(resp);
    free(buf);
    s_scan_running = false;
    vTaskDelete(NULL);
}

static void start_wifi_scan(void)
{
    if (s_scan_running) return; /* the running scan's result answers this request too */
    s_scan_running = true;
    if (xTaskCreatePinnedToCore(wifi_scan_task, "t2_wifi_scan", 5120, NULL, 4, NULL, 0) != pdPASS) {
        s_scan_running = false;
        ESP_LOGW(TAG, "Could not start Wi-Fi scan task");
    }
}

static void handle_core_json(const char *json_str)
{
    cJSON *root = cJSON_Parse(json_str);
    if (!root) return;

    const char *type = cJSON_GetStringValue(cJSON_GetObjectItem(root, "type"));
    if (!type) {
        cJSON_Delete(root);
        return;
    }

    if (strcmp(type, "state") == 0) {
        t2_device_state_t st = parse_state(cJSON_GetStringValue(cJSON_GetObjectItem(root, "state")));
        t2_tint_t tint = parse_tint(cJSON_GetStringValue(cJSON_GetObjectItem(root, "tint")));
        t2_status_set_state_tint(st, tint);
        if (st == T2_STATE_IDLE) {
            t2_audio_playback_duck(false);
        }
        t2_leds_notify_change();
    } else if (strcmp(type, "stream_ctrl") == 0) {
        cJSON *en = cJSON_GetObjectItem(root, "streaming");
        if (cJSON_IsBool(en)) {
            t2_audio_set_streaming(cJSON_IsTrue(en), false, 0);
        }
    } else if (strcmp(type, "live") == 0) {
        bool active  = cJSON_IsTrue(cJSON_GetObjectItem(root, "active"));
        bool standby = cJSON_IsTrue(cJSON_GetObjectItem(root, "standby"));
        t2_status_set_live(active, standby);
        t2_audio_set_streaming(active, false, 0);
        t2_leds_notify_change();
    } else if (strcmp(type, "audio_stop") == 0) {
        t2_audio_playback_stop(true);
        t2_audio_playback_cut_done();
    } else if (strcmp(type, "duck") == 0) {
        t2_audio_core_dip(cJSON_IsTrue(cJSON_GetObjectItem(root, "on")));
    } else if (strcmp(type, "wake_accept") == 0) {
        t2_audio_playback_cut_done();
        confirm_quiet_turn();
    } else if (strcmp(type, "wake_reject") == 0) {
        s_quiet_wake_us = 0; /* streaming is reset just below */
        /* Stage-2 rejected false Stage-1 wake: restore ducked volume cleanly */
        ESP_LOGI(TAG, "Core rejected Stage-1 wake (false trigger)");
        t2_status_t st;
        t2_status_get(&st);
        /* A false wake during an open live session must not cut the session's uplink */
        t2_audio_set_streaming(st.live_active, false, 0);
        t2_audio_playback_duck(false);
        t2_status_set_state(t2_audio_is_playing() ? T2_STATE_SPEAKING
                            : (st.live_active ? T2_STATE_LISTENING : T2_STATE_IDLE));
        t2_leds_notify_change();
    } else if (strcmp(type, "task") == 0) {
        t2_task_state_t ts = parse_task_state(cJSON_GetStringValue(cJSON_GetObjectItem(root, "state")));
        cJSON *p = cJSON_GetObjectItem(root, "progress");
        float prog = cJSON_IsNumber(p) ? (float)p->valuedouble : 0.0f;
        t2_status_set_task(ts, prog);
        t2_leds_notify_change();
    } else if (strcmp(type, "strips") == 0) {
        /* Agent light-strip ownership: slots[] lists {slot, r, g, b}; missing sides are cleared. */
        bool seen[4] = { false, false, false, false };
        cJSON *slots = cJSON_GetObjectItem(root, "slots");
        if (cJSON_IsArray(slots)) {
            cJSON *item;
            cJSON_ArrayForEach(item, slots) {
                cJSON *s = cJSON_GetObjectItem(item, "slot");
                cJSON *r = cJSON_GetObjectItem(item, "r");
                cJSON *g = cJSON_GetObjectItem(item, "g");
                cJSON *b = cJSON_GetObjectItem(item, "b");
                if (!cJSON_IsNumber(s) || !cJSON_IsNumber(r) || !cJSON_IsNumber(g) || !cJSON_IsNumber(b)) continue;
                int slot = s->valueint;
                if (slot < 0 || slot > 3 || seen[slot]) continue;
                t2_leds_set_strip(slot, true,
                                  (uint8_t)(r->valueint < 0 ? 0 : (r->valueint > 255 ? 255 : r->valueint)),
                                  (uint8_t)(g->valueint < 0 ? 0 : (g->valueint > 255 ? 255 : g->valueint)),
                                  (uint8_t)(b->valueint < 0 ? 0 : (b->valueint > 255 ? 255 : b->valueint)));
                seen[slot] = true;
            }
        }
        for (int slot = 0; slot < 4; slot++) {
            if (!seen[slot]) t2_leds_set_strip(slot, false, 0, 0, 0);
        }
    } else if (strcmp(type, "strip_state") == 0) {
        cJSON *slot = cJSON_GetObjectItem(root, "slot");
        const char *state = cJSON_GetStringValue(cJSON_GetObjectItem(root, "state"));
        if (cJSON_IsNumber(slot) && state) {
            t2_strip_state_t st = T2_STRIP_IDLE;
            if (strcmp(state, "working") == 0) st = T2_STRIP_WORKING;
            else if (strcmp(state, "done") == 0) st = T2_STRIP_DONE;
            else if (strcmp(state, "failed") == 0) st = T2_STRIP_FAILED;
            else if (strcmp(state, "blocked") == 0) st = T2_STRIP_BLOCKED;
            t2_leds_set_strip_state(slot->valueint, st);
        }
    } else if (strcmp(type, "strips_clear") == 0) {
        t2_leds_clear_strip_states();
    } else if (strcmp(type, "sound") == 0) {
        const char *id = cJSON_GetStringValue(cJSON_GetObjectItem(root, "id"));
        t2_status_t now;
        t2_status_get(&now);
        /* The tick means an agent needs the user, and "unasked" that one finished: lights only while T2 should be
         * quiet. The user wouldn't hear about a tick with the mic muted either: they can't answer. */
        const bool tick = id && strcmp(id, "tick") == 0;
        if ((tick && now.muted) || ((tick || cJSON_IsTrue(cJSON_GetObjectItem(root, "unasked"))) && hush(&now))) id = NULL;
        if (id) {
            if (strcmp(id, "wake") == 0)       t2_audio_play_sound(T2_SOUND_WAKE);
            else if (strcmp(id, "error") == 0) t2_audio_play_sound(T2_SOUND_ERROR);
            else if (strcmp(id, "done") == 0)  t2_audio_play_sound(T2_SOUND_DONE);
            else if (strcmp(id, "tick") == 0)  t2_audio_play_sound(T2_SOUND_TICK);
            else if (strcmp(id, "alarm") == 0) t2_audio_play_sound(T2_SOUND_ALARM);
            else if (strcmp(id, "timer") == 0) t2_audio_play_sound(T2_SOUND_TIMER);
        }
    } else if (strcmp(type, "set_volume") == 0) {
        cJSON *pct = cJSON_GetObjectItem(root, "pct");
        if (cJSON_IsNumber(pct)) {
            int v = pct->valueint;
            if (v < 0) v = 0;
            if (v > 100) v = 100;
            t2_status_set_volume((uint8_t)v, true);
            t2_status_t st;
            t2_status_get(&st);
            t2_audio_set_volume(st.volume_pct);
            t2_config_save_volume(st.volume_pct);
            t2_leds_notify_change();
            if (st.volume_pct != v) t2_link_send_volume(st.volume_pct);     /* capped by USB power */
        }
    } else if (strcmp(type, "set_brightness") == 0) {
        /* Voice: "Franklin, brightness to max". Saved, still capped by the USB-C power budget.
         * With "until" (dimmed at night) the usual brightness comes back by itself then. */
        cJSON *pct = cJSON_GetObjectItem(root, "pct");
        cJSON *until = cJSON_GetObjectItem(root, "until");
        if (cJSON_IsNumber(pct)) {
            int b = pct->valueint;
            if (b < 5) b = 5;
            if (b > 100) b = 100;
            if (cJSON_IsNumber(until) && until->valuedouble > 0) {
                t2_leds_dim_until((float)b / 100.0f, (int64_t)until->valuedouble);
            } else {
                t2_config_t bcfg;
                t2_config_get(&bcfg);
                bcfg.led_brightness = (float)b / 100.0f;
                t2_config_set(&bcfg);
                t2_leds_set_brightness(bcfg.led_brightness);
            }
        }
    } else if (strcmp(type, "set_lights") == 0) {
        /* Voice: "night light", "good night" (slow fade to off), "lights on/off" */
        const char *mode = cJSON_GetStringValue(cJSON_GetObjectItem(root, "mode"));
        cJSON *fade = cJSON_GetObjectItem(root, "fade_s");
        float fade_s = cJSON_IsNumber(fade) ? (float)fade->valuedouble : 0.0f;
        if (fade_s < 0.0f) fade_s = 0.0f;
        if (fade_s > 60.0f) fade_s = 60.0f;
        if (mode && strcmp(mode, "night") == 0) t2_leds_set_light_mode(T2_LIGHT_NIGHT, fade_s);
        else if (mode && strcmp(mode, "off") == 0) {
            cJSON *until = cJSON_GetObjectItem(root, "until");
            t2_leds_set_off_until(cJSON_IsNumber(until) ? (int64_t)until->valuedouble : 0);
            t2_leds_set_light_mode(T2_LIGHT_OFF, fade_s);
        } else if (mode && strcmp(mode, "on") == 0 &&
                   (!cJSON_IsTrue(cJSON_GetObjectItem(root, "if_off")) || t2_leds_get_light_mode() == T2_LIGHT_OFF)) {
            t2_leds_set_light_mode(T2_LIGHT_GLOW, fade_s);
        }
    } else if (strcmp(type, "set_quiet") == 0) {
        bool q = cJSON_IsTrue(cJSON_GetObjectItem(root, "quiet"));
        t2_status_set_quiet(q);
        t2_config_save_quiet(q);
        t2_leds_notify_change();
    } else if (strcmp(type, "set_night") == 0) {
        bool n = cJSON_IsTrue(cJSON_GetObjectItem(root, "night"));
        t2_status_set_night(n);
        t2_config_save_night(n);
        t2_leds_notify_change();
    } else if (strcmp(type, "timer_add") == 0) {
        const char *lbl = cJSON_GetStringValue(cJSON_GetObjectItem(root, "label"));
        cJSON *sec = cJSON_GetObjectItem(root, "seconds");
        cJSON *at = cJSON_GetObjectItem(root, "at");
        cJSON *days = cJSON_GetObjectItem(root, "days");
        int kind = t2_timers_kind_from(cJSON_GetStringValue(cJSON_GetObjectItem(root, "kind")));
        if (kind < 0) kind = cJSON_IsTrue(cJSON_GetObjectItem(root, "is_alarm")) ? T2_KIND_ALARM : T2_KIND_TIMER;
        t2_timers_add((t2_timer_kind_t)kind, lbl, cJSON_IsNumber(sec) ? sec->valueint : 0,
                      cJSON_IsNumber(at) ? (int64_t)at->valuedouble : 0,
                      cJSON_IsNumber(days) ? (uint8_t)days->valueint : 0);
    } else if (strcmp(type, "timer_cancel") == 0) {
        cJSON *id = cJSON_GetObjectItem(root, "id");
        t2_timers_cancel(cJSON_IsNumber(id) ? (uint32_t)id->valuedouble : 0,
                         t2_timers_kind_from(cJSON_GetStringValue(cJSON_GetObjectItem(root, "kind"))),
                         cJSON_GetStringValue(cJSON_GetObjectItem(root, "label")));
    } else if (strcmp(type, "timer_change") == 0) {
        cJSON *id = cJSON_GetObjectItem(root, "id");
        cJSON *sec = cJSON_GetObjectItem(root, "seconds");
        cJSON *paused = cJSON_GetObjectItem(root, "paused");
        if (cJSON_IsNumber(id)) {
            t2_timers_change((uint32_t)id->valuedouble, cJSON_IsNumber(sec) ? sec->valueint : 0,
                             cJSON_IsBool(paused) ? cJSON_IsTrue(paused) : -1);
        }
    } else if (strcmp(type, "ambient") == 0) {
        /* Voice: "play rain sounds for an hour", "stop the rain" */
        cJSON *sec = cJSON_GetObjectItem(root, "seconds");
        t2_ambient_play(t2_noise_from(cJSON_GetStringValue(cJSON_GetObjectItem(root, "sound"))),
                        cJSON_IsNumber(sec) ? sec->valueint : 0);
    } else if (strcmp(type, "reminder_done") == 0) {
        cJSON *id = cJSON_GetObjectItem(root, "id");
        if (cJSON_IsNumber(id)) t2_timers_said((uint32_t)id->valuedouble);
    } else if (strcmp(type, "time") == 0) {
        cJSON *now = cJSON_GetObjectItem(root, "unix");
        t2_timers_set_clock(cJSON_IsNumber(now) ? (int64_t)now->valuedouble : 0,
                            cJSON_GetStringValue(cJSON_GetObjectItem(root, "tz")));
        on_timers_changed(NULL);
    } else if (strcmp(type, "record_ctrl") == 0) {
        bool on = cJSON_IsTrue(cJSON_GetObjectItem(root, "recording"));
        cJSON *sec = cJSON_GetObjectItem(root, "seconds");
        int seconds = (cJSON_IsNumber(sec) && sec->valuedouble > 0) ? (int)(sec->valuedouble + 0.5) : 30;
        set_recording_mode(on, seconds);
    } else if (strcmp(type, "wifi_scan") == 0) {
        start_wifi_scan();
    } else if (strcmp(type, "config_update") == 0) {
        t2_config_t cfg;
        t2_config_get(&cfg);
        t2_config_t old_cfg = cfg;
        bool wifi_changed = false;
        const char *v = NULL;
        if ((v = cJSON_GetStringValue(cJSON_GetObjectItem(root, "wifi_ssid"))) != NULL && v[0]) {
            strncpy(cfg.wifi_ssid, v, sizeof(cfg.wifi_ssid) - 1);
            cfg.wifi_ssid[sizeof(cfg.wifi_ssid) - 1] = '\0';
            wifi_changed = true;
        }
        if ((v = cJSON_GetStringValue(cJSON_GetObjectItem(root, "wifi_pass"))) != NULL) {
            strncpy(cfg.wifi_pass, v, sizeof(cfg.wifi_pass) - 1);
            cfg.wifi_pass[sizeof(cfg.wifi_pass) - 1] = '\0';
            wifi_changed = true;
        }
        if ((v = cJSON_GetStringValue(cJSON_GetObjectItem(root, "core_url"))) != NULL && v[0]) {
            strncpy(cfg.core_url, v, sizeof(cfg.core_url) - 1);
            cfg.core_url[sizeof(cfg.core_url) - 1] = '\0';
        }
        if ((v = cJSON_GetStringValue(cJSON_GetObjectItem(root, "core_token"))) != NULL) {
            strncpy(cfg.core_token, v, sizeof(cfg.core_token) - 1);
            cfg.core_token[sizeof(cfg.core_token) - 1] = '\0';
        }
        if ((v = cJSON_GetStringValue(cJSON_GetObjectItem(root, "mode"))) != NULL) {
            cfg.voice_mode = (strcmp(v, "classic") == 0) ? T2_VOICE_CLASSIC : T2_VOICE_DUPLEX;
        }
        esp_err_t save_err = t2_config_set(&cfg);
        /* Reply first: a Wi-Fi or Core URL change below may drop the link this came in on */
        t2_link_send_json(save_err == ESP_OK ? "{\"type\":\"config_saved\",\"ok\":true}"
                                             : "{\"type\":\"config_saved\",\"ok\":false}");
        if (strcmp(old_cfg.core_url, cfg.core_url) != 0 || strcmp(old_cfg.core_token, cfg.core_token) != 0) {
            t2_link_restart(cfg.core_url, cfg.core_token);
        }
        if (wifi_changed && cfg.wifi_ssid[0]) {
            t2_wifi_connect_sta(cfg.wifi_ssid, cfg.wifi_pass);
        }
    }

    cJSON_Delete(root);
}

static void conductor_task(void *arg)
{
    (void)arg;
    app_ev_t ev;

    while (true) {
        bool got = xQueueReceive(s_ev_q, &ev, pdMS_TO_TICKS(250)) == pdTRUE;
        expire_quiet_turn();
        expire_lone_listening();
        expire_talking();
        expire_silent_speaking();
        check_wifi_failure_announcement();
        if (t2_ambient_changed()) tell_ambient();
        if (s_recording && esp_timer_get_time() >= s_recording_until_us) {
            set_recording_mode(false, 0);
            ESP_LOGW(TAG, "Recording window expired; wake detection restored");
        }
        if (!got) continue;
        t2_status_t st;
        t2_status_get(&st);

        switch (ev.type) {
            case EV_AUDIO_WAKE:
                if (t2_timers_is_ringing() && !t2_link_is_connected()) {
                    /* No Core to check it: a "maybe" can be the alarm's own beeps, so only a sure one counts */
                    if (!ev.flag) t2_timers_dismiss_ringing();
                } else if (ev.flag || t2_timers_is_ringing()) {
                    start_quiet_turn();
                } else {
                    start_turn("voice", false);
                }
                break;

            case EV_AUDIO_BARGE_IN:
                t2_status_set_state(T2_STATE_LISTENING);
                t2_leds_notify_change();
                t2_link_send_barge_in("voice");
                {
                    float leak_db;
                    uint32_t dips, stops;
                    int stop_ms;
                    t2_audio_get_talkover(&leak_db, &dips, &stops, &stop_ms);
                    t2_link_send_timing("interrupt_to_silence", "talking", stop_ms);
                }
                /* Only replay preroll if the uplink was off; in a live session those 300 ms were
                 * already streamed and replaying them makes the model hear the words twice. */
                t2_audio_set_streaming(true, !t2_audio_is_streaming(), 300);
                break;

            case EV_AUDIO_NEAR_MISS:
                t2_link_send_timing("near_miss", "name", t2_audio_near_miss_pct());
                break;

            case EV_AUDIO_REPLY_ENDED: {
                float leak_db;
                uint32_t dips, stops;
                int stop_ms;
                t2_audio_get_talkover(&leak_db, &dips, &stops, &stop_ms);
                t2_talk_heard_t heard = t2_audio_get_talk_heard();
                t2_link_send_talkover(leak_db, dips, stops, &heard);
                break;
            }

            case EV_AUDIO_VAD_START:
                /* In live standby follow-up window, simply speaking reopens the duplex session! */
                if (st.live_standby && st.state == T2_STATE_IDLE && !st.muted) {
                    ESP_LOGI(TAG, "Follow-up voice detected during standby -> reopening live session");
                    start_turn("voice", true);
                } else if (st.state == T2_STATE_LISTENING || st.live_active) {
                    t2_link_send_vad(true);
                }
                break;

            case EV_AUDIO_VAD_END:
                if (st.state == T2_STATE_LISTENING || st.live_active) {
                    t2_link_send_vad(false);
                }
                break;

            case EV_BTN_ACTION_TAP:
                if (t2_timers_is_ringing()) {
                    t2_timers_dismiss_ringing();
                } else if (t2_audio_is_playing() || st.state == T2_STATE_SPEAKING) {
                    t2_audio_playback_cut();
                    t2_audio_set_streaming(false, false, 0);
                    t2_link_send_stop(false);
                    t2_status_set_state(T2_STATE_IDLE);
                    t2_leds_notify_change();
                } else if (st.state == T2_STATE_IDLE && t2_ambient_playing(NULL) != T2_NOISE_OFF) {
                    t2_ambient_stop(1.0f);
                } else if ((st.state == T2_STATE_IDLE || st.state == T2_STATE_ERROR) &&
                           (st.task_state == T2_TASK_READY || t2_leds_strip_finished())) {
                    /* Tap Action to hear waiting agent updates and clear the glow */
                    t2_link_send_read_held();
                } else if (st.state == T2_STATE_LISTENING) {
                    s_quiet_wake_us = 0;
                    t2_audio_set_streaming(false, false, 0);
                    t2_link_send_stop(false);
                    t2_status_set_state(T2_STATE_IDLE);
                    t2_leds_notify_change();
                } else {
                    start_turn("button", false);
                }
                break;

            case EV_BTN_ACTION_HOLD:
                ESP_LOGI(TAG, "Action hold -> cancel everything & reset conversation");
                t2_timers_dismiss_ringing();
                t2_ambient_stop(0.5f);
                t2_audio_playback_stop(true);
                s_quiet_wake_us = 0;
                t2_audio_set_streaming(false, false, 0);
                t2_link_send_stop(true);
                t2_status_set_live(false, false);
                t2_status_set_task(T2_TASK_NONE, 0.0f);
                t2_status_set_state(T2_STATE_IDLE);
                t2_audio_play_sound(T2_SOUND_MUTE_ON);
                t2_leds_notify_change();
                break;

            case EV_BTN_ACTION_LONG_HOLD:
                ESP_LOGI(TAG, "Action 5 s hold -> rebooting");
                t2_leds_off();
                vTaskDelay(pdMS_TO_TICKS(150));
                esp_restart();
                break;

            case EV_BTN_VOL_UP:
                apply_volume_step(+5);
                break;

            case EV_BTN_VOL_DOWN:
                apply_volume_step(-5);
                break;

            case EV_BTN_WIFI_SETUP:
                if (t2_wifi_is_setup_active()) {
                    t2_wifi_stop_setup_portal();
                    t2_wifi_connect_saved();
                } else {
                    t2_wifi_start_setup_portal();
                }
                break;

            case EV_BTN_MUTE_CHANGED:
                t2_status_set_muted(ev.flag);
                if (ev.flag) {
                    s_quiet_wake_us = 0;
                    t2_audio_set_streaming(false, false, 0);
                    if (st.state == T2_STATE_LISTENING) {
                        t2_status_set_state(T2_STATE_IDLE); /* idle scene shows the red mute ring */
                    }
                    t2_audio_play_sound(T2_SOUND_MUTE_ON);  /* over a reply, which carries on: only the mic is off */
                } else {
                    if (st.live_active) {
                        t2_audio_set_streaming(true, false, 0); /* still in the conversation: hear them again */
                    }
                    t2_audio_play_sound(T2_SOUND_MUTE_OFF);
                }
                t2_link_send_mute(ev.flag);
                t2_leds_notify_change();
                break;

            case EV_WIFI_CHANGED: {
                t2_status_set_network(ev.flag, t2_link_is_connected());
                if (ev.flag) {
                    s_wifi_down_since_us = 0;
                    s_wifi_error_announced = false;
                    if (s_wifi_voice_until_us > esp_timer_get_time()) {
                        t2_audio_stop_sound();   /* reconnected while the prompt was playing */
                        s_wifi_voice_until_us = 0;
                    }
                }
                t2_leds_notify_change();
                if (ev.flag && !s_link_started) {
                    t2_config_t cfg;
                    t2_config_get(&cfg);
                    t2_link_callbacks_t cbs = {
                        .on_connected = on_link_connected,
                        .on_json      = on_link_json,
                        .on_audio     = on_link_audio,
                        .ctx          = NULL,
                    };
                    if (t2_link_start(cfg.core_url, cfg.core_token, &cbs) == ESP_OK) {
                        s_link_started = true;
                    } else {
                        ESP_LOGW(TAG, "Franklin Link not started (core_url='%s')", cfg.core_url);
                    }
                }
                break;
            }

            case EV_LINK_CHANGED: {
                static bool was_usb = false;
                const bool usb = t2_usb_link_is_active();
                bool core_up = t2_link_is_connected();
                t2_status_set_network(t2_wifi_is_connected(), core_up);
                if (!core_up || usb != was_usb) end_conversation();
                was_usb = usb;
                if (s_recording && !t2_usb_link_is_active()) {
                    set_recording_mode(false, 0);
                    ESP_LOGW(TAG, "USB Link lost; recording stopped");
                }
                /* No sound on link changes: a sleeping Mac reattaches USB Link every few minutes */
                t2_leds_notify_change();
                break;
            }

            case EV_LINK_JSON:
                if (ev.json) {
                    handle_core_json(ev.json);
                    free(ev.json);
                }
                break;
        }
    }
}

static void log_heap(const char *step)
{
    ESP_LOGI(TAG, "heap after %s: internal %u free (largest %u), PSRAM %u free", step,
             (unsigned)heap_caps_get_free_size(MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT),
             (unsigned)heap_caps_get_largest_free_block(MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT),
             (unsigned)heap_caps_get_free_size(MALLOC_CAP_SPIRAM));
}

void app_main(void)
{
    ESP_LOGI(TAG, "T2 Voice Endpoint booting (ESP32-S3-WROOM-1U-N16R8)");

    /* 1. Load NVS settings & shared status */
    ESP_ERROR_CHECK(t2_state_init());
    t2_config_t cfg;
    t2_config_get(&cfg);

    /* 1b. USB: a USB speaker + microphone and a serial port, or the plain USB-Serial/JTAG port.
     * Early, so the console and logs from here on reach the computer. */
    if (t2_usb_dev_init() != ESP_OK) {
        ESP_LOGW(TAG, "USB speaker + microphone unavailable this boot");
    }

    /* 2. Sense USB-C CC1/CC2 BEFORE turning on LEDs, amp, or Wi-Fi radio */
    t2_power_info_t pwr;
    ESP_ERROR_CHECK(t2_power_init(cfg.high_power_ok));
    t2_power_get_info(&pwr);
    t2_status_set_volume_cap(pwr.max_volume_pct);

    /* 3. Start 15-LED ring (under CC current budget) */
    ESP_ERROR_CHECK(t2_leds_init(pwr.max_led_ma, cfg.led_brightness));

    /* 4. Synthesize earcons in PSRAM */
    ESP_ERROR_CHECK(t2_sounds_init());

    /* 5. Conductor event queue */
    s_ev_q = xQueueCreate(32, sizeof(app_ev_t));
    xTaskCreatePinnedToCore(conductor_task, "t2_conductor", 6144, NULL, 5, NULL, 0);

    /* 6. Bring up audio hardware (I2C + full-duplex I2S TDM + ES7210 + ES8311 + PAM8302A) */
    esp_err_t codec_err = t2_codec_init(cfg.mic_gain_db, cfg.echo_gain_db);
    if (codec_err == ESP_OK) {
        ESP_ERROR_CHECK(t2_audio_init(on_audio_event, on_audio_pcm, NULL));
        t2_audio_set_barge_in_voice(cfg.barge_in_voice);
        log_heap("audio");
    } else {
        ESP_LOGW(TAG, "Codec init returned %s — LEDs, buttons, Wi-Fi & CLI still active for bring-up",
                 esp_err_to_name(codec_err));
    }

    /* 7. Buttons, hardware mute latch, and local timers */
    ESP_ERROR_CHECK(t2_buttons_init(on_button_event, NULL));
    t2_status_set_muted(t2_buttons_is_hw_muted());
    ESP_ERROR_CHECK(t2_timers_init(on_timer_say, on_timers_changed, NULL));

    /* 8. Register USB Link callbacks (takes priority over Wi-Fi whenever plugged into a PC) */
    t2_link_callbacks_t usb_cbs = {
        .on_connected = on_link_connected,
        .on_json      = on_link_json,
        .on_audio     = on_link_audio,
        .ctx          = NULL,
    };
    ESP_ERROR_CHECK(t2_usb_link_init(&usb_cbs));

    /* 9. Interactive USB serial bring-up console + `t2cfg` / `usb_link` */
    t2_cli_init();

    /* 10. Wi-Fi STA (or stay ready for USB / SoftAP setup if no networks yet) */
    ESP_ERROR_CHECK(t2_wifi_init(on_wifi_changed, NULL));
    if (t2_wifi_connect_saved() != ESP_OK) {
        ESP_LOGW(TAG, "No saved Wi-Fi networks yet — set one over USB or hold Vol+ & Vol- 3s");
    }

    /* Transition smoothly from boot rainbow to IDLE */
    vTaskDelay(pdMS_TO_TICKS(600));
    t2_status_t boot_st;
    t2_status_get(&boot_st);
    if (boot_st.state == T2_STATE_BOOT) { /* don't clobber SETUP / LISTENING set meanwhile */
        t2_status_set_state(T2_STATE_IDLE);
    }
    t2_leds_notify_change();
    log_heap("ready");
    ESP_LOGI(TAG, "T2 ready.");
}
