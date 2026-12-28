/**
 * @file t2_state.h
 * @brief Shared thread-safe device state and NVS-backed configuration for T2.
 */

#pragma once

#include <stdbool.h>
#include <stdint.h>
#include "esp_err.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef enum {
    T2_STATE_BOOT = 0,
    T2_STATE_IDLE,
    T2_STATE_LISTENING,
    T2_STATE_TRANSCRIBING,
    T2_STATE_THINKING,
    T2_STATE_WORKING,       /* Agent / tool executing in background or mid-turn */
    T2_STATE_SPEAKING,
    T2_STATE_ERROR,
    T2_STATE_ALARM,
    T2_STATE_SETUP,         /* Wi-Fi SoftAP setup portal active */
} t2_device_state_t;

typedef enum {
    T2_TASK_NONE = 0,
    T2_TASK_RUNNING,        /* Background agent job running */
    T2_TASK_WAITING,        /* An agent is working (amber comet) */
    T2_TASK_BLOCKED,        /* An agent needs the user: yellow pulse */
    T2_TASK_READY,          /* Quiet mode: result ready until tap/ask (green) */
    T2_TASK_DONE,           /* Brief green completion pulse */
    T2_TASK_FAILED,         /* Brief red failure pulse */
} t2_task_state_t;

typedef enum {
    T2_TINT_NONE = 0,
    T2_TINT_DONE,           /* Green tint while reading finished job */
    T2_TINT_WAITING,        /* Amber tint while asking user a question */
    T2_TINT_FAILED,         /* Red tint while reporting job failure */
} t2_tint_t;

typedef enum {
    T2_VOICE_DUPLEX = 0,    /* Full-duplex realtime (GPT-Live / Gemini Live via Core) */
    T2_VOICE_CLASSIC,       /* Turn-based STT -> Agent/Skills -> TTS via Core */
} t2_voice_mode_t;

typedef struct {
    char wifi_ssid[64];
    char wifi_pass[64];
    char core_url[192];         /* e.g. ws://franklin.local:8790/ws or wss://... */
    char core_token[96];        /* Shared bearer token for Franklin Link */
    char device_name[32];       /* Wake word / assistant name (default "Franklin") */
    uint8_t volume_pct;         /* 0..100 (capped by USB-C CC power budget) */
    uint8_t voice_mode;         /* t2_voice_mode_t */
    bool quiet_mode;            /* Hold finished background job results (green pulse) */
    bool night_mode;            /* Dim LEDs */
    bool wake_chime;            /* Play earcon on wake */
    bool barge_in_voice;        /* Anyone talking over T2 stops it (t2_talkover.h), not only its name.
                                 * Off: it kept turning down for noises */
    bool high_power_ok;         /* Allow 24 mA/LED on 1.5A/3A USB-C (default false = 16 mA safe) */
    float mic_gain_db;          /* ES7210 mic PGA gain (default 24 dB) */
    float echo_gain_db;         /* ES7210 ch3 echo ref PGA gain (default 3 dB) */
    float led_brightness;       /* 0.05..1.0 user scale (still capped by CC power budget) */
} t2_config_t;

typedef struct {
    t2_device_state_t state;
    int64_t state_since_us;
    t2_task_state_t task_state;
    int64_t task_since_us;      /* When task_state last changed (or failed re-fired) */
    float task_progress;        /* 0.0..1.0 */
    t2_tint_t tint;
    bool muted;                 /* Hardware mute latch sensed on GPIO40 */
    bool speaker_muted;         /* Software speaker mute */
    bool quiet_mode;
    bool night_mode;
    bool wifi_connected;
    bool core_connected;
    bool live_active;           /* Full-duplex session currently open */
    bool live_standby;          /* Free follow-up window after duplex close */
    uint8_t volume_pct;         /* Effective volume 0..100 */
    uint8_t volume_cap_pct;     /* USB-C CC hardware cap */
    int64_t volume_changed_us;  /* Timestamp for vertical left-bar overlay */
    float timer_frac;           /* Soonest timer remaining fraction (0..1, <0 if none) */
    float timer_left_s;         /* Seconds left on soonest timer */
    bool timer_ringing;
    bool alarm_ringing;
    float mic_rms;              /* Normalized 0..1 reactive level */
    float spk_rms;              /* Normalized 0..1 reactive level */
    uint32_t version;
} t2_status_t;

esp_err_t t2_state_init(void);

/* Config load / save (NVS namespace "t2_cfg") */
void t2_config_get(t2_config_t *out);
esp_err_t t2_config_set(const t2_config_t *cfg);
esp_err_t t2_config_save_volume(uint8_t vol_pct);
esp_err_t t2_config_save_quiet(bool quiet);
esp_err_t t2_config_save_night(bool night);

/* Thread-safe status snapshot & atomic updates */
void t2_status_get(t2_status_t *out);
void t2_status_set_state(t2_device_state_t st);
void t2_status_set_state_tint(t2_device_state_t st, t2_tint_t tint);
void t2_status_set_muted(bool muted);
void t2_status_set_volume(uint8_t vol_pct, bool show_overlay);
void t2_status_set_volume_cap(uint8_t cap_pct);
void t2_status_set_network(bool wifi_up, bool core_up);
void t2_status_set_live(bool active, bool standby);
void t2_status_set_task(t2_task_state_t ts, float progress);
void t2_status_set_timer(float frac, float left_s, bool timer_ring, bool alarm_ring);
void t2_status_set_quiet(bool quiet);
void t2_status_set_night(bool night);
void t2_status_set_levels(float mic_rms, float spk_rms);

const char *t2_state_name(t2_device_state_t st);
const char *t2_task_state_name(t2_task_state_t ts);

#ifdef __cplusplus
}
#endif
