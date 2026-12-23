/**
 * @file t2_state.c
 * @brief Thread-safe device state and NVS-backed configuration.
 */

#include "t2_state.h"
#include "t2_board.h"

#include <math.h>
#include <string.h>
#include "esp_log.h"
#include "esp_timer.h"
#include "freertos/FreeRTOS.h"
#include "freertos/semphr.h"
#include "nvs.h"
#include "nvs_flash.h"

static const char *TAG = "t2_state";
static const char *NVS_NS = "t2_cfg";

static SemaphoreHandle_t s_lock;
static t2_config_t s_cfg;
static t2_status_t s_status;

static void load_defaults(t2_config_t *c)
{
    memset(c, 0, sizeof(*c));
    strncpy(c->device_name, "Franklin", sizeof(c->device_name) - 1);
    strncpy(c->core_url, "ws://franklin.local:8790/ws", sizeof(c->core_url) - 1);
    c->volume_pct = 60;
    c->voice_mode = T2_VOICE_DUPLEX;
    c->quiet_mode = false;
    c->night_mode = false;
    c->wake_chime = true;
    /* Off: with the low-cost echo canceller T2's own voice leaks into the post-AEC mic and set
     * this off repeatedly, chopping its replies. "Franklin" and the Action button still interrupt. */
    c->barge_in_voice = false;
    c->high_power_ok = false;
    c->mic_gain_db = T2_DEFAULT_MIC_GAIN_DB;
    c->echo_gain_db = T2_DEFAULT_ECHO_GAIN_DB;
    c->led_brightness = 0.70f;
}

static void nvs_get_str_opt(nvs_handle_t h, const char *key, char *dst, size_t max_len)
{
    size_t len = max_len;
    if (nvs_get_str(h, key, dst, &len) != ESP_OK) {
        /* keep default */
    }
}

esp_err_t t2_state_init(void)
{
    s_lock = xSemaphoreCreateMutex();
    if (!s_lock) {
        return ESP_ERR_NO_MEM;
    }

    esp_err_t err = nvs_flash_init();
    if (err == ESP_ERR_NVS_NO_FREE_PAGES || err == ESP_ERR_NVS_NEW_VERSION_FOUND) {
        ESP_ERROR_CHECK(nvs_flash_erase());
        err = nvs_flash_init();
    }
    ESP_ERROR_CHECK(err);

    load_defaults(&s_cfg);

    nvs_handle_t h;
    if (nvs_open(NVS_NS, NVS_READONLY, &h) == ESP_OK) {
        nvs_get_str_opt(h, "wifi_ssid", s_cfg.wifi_ssid, sizeof(s_cfg.wifi_ssid));
        nvs_get_str_opt(h, "wifi_pass", s_cfg.wifi_pass, sizeof(s_cfg.wifi_pass));
        nvs_get_str_opt(h, "core_url", s_cfg.core_url, sizeof(s_cfg.core_url));
        nvs_get_str_opt(h, "core_tok", s_cfg.core_token, sizeof(s_cfg.core_token));
        nvs_get_str_opt(h, "dev_name", s_cfg.device_name, sizeof(s_cfg.device_name));

        uint8_t u8 = 0;
        if (nvs_get_u8(h, "vol", &u8) == ESP_OK && u8 <= 100) s_cfg.volume_pct = u8;
        if (nvs_get_u8(h, "vmode", &u8) == ESP_OK) s_cfg.voice_mode = u8;
        if (nvs_get_u8(h, "quiet", &u8) == ESP_OK) s_cfg.quiet_mode = (u8 != 0);
        if (nvs_get_u8(h, "night", &u8) == ESP_OK) s_cfg.night_mode = (u8 != 0);
        if (nvs_get_u8(h, "chime", &u8) == ESP_OK) s_cfg.wake_chime = (u8 != 0);
        /* "barge2": devices saved the old default (on) under "barge" */
        if (nvs_get_u8(h, "barge2", &u8) == ESP_OK) s_cfg.barge_in_voice = (u8 != 0);
        if (nvs_get_u8(h, "hipwr", &u8) == ESP_OK) s_cfg.high_power_ok = (u8 != 0);

        int32_t i32 = 0;
        if (nvs_get_i32(h, "mic_db", &i32) == ESP_OK) s_cfg.mic_gain_db = i32 / 10.0f;
        if (nvs_get_i32(h, "echo_db", &i32) == ESP_OK) s_cfg.echo_gain_db = i32 / 10.0f;
        if (nvs_get_i32(h, "led_br", &i32) == ESP_OK) {
            float b = i32 / 100.0f;
            if (b >= 0.05f && b <= 1.0f) s_cfg.led_brightness = b;
        }
        nvs_close(h);
    }

    memset(&s_status, 0, sizeof(s_status));
    s_status.state = T2_STATE_BOOT;
    s_status.state_since_us = esp_timer_get_time();
    s_status.volume_pct = s_cfg.volume_pct;
    s_status.volume_cap_pct = T2_PWR_USBC_SAFE_VOL_MAX_PCT;
    s_status.quiet_mode = s_cfg.quiet_mode;
    s_status.night_mode = s_cfg.night_mode;
    s_status.timer_frac = -1.0f;

    ESP_LOGI(TAG, "Loaded config: name=%s mode=%s vol=%u%% core=%s",
             s_cfg.device_name,
             s_cfg.voice_mode == T2_VOICE_DUPLEX ? "duplex" : "classic",
             s_cfg.volume_pct, s_cfg.core_url);
    return ESP_OK;
}

void t2_config_get(t2_config_t *out)
{
    xSemaphoreTake(s_lock, portMAX_DELAY);
    *out = s_cfg;
    xSemaphoreGive(s_lock);
}

esp_err_t t2_config_set(const t2_config_t *cfg)
{
    xSemaphoreTake(s_lock, portMAX_DELAY);
    s_cfg = *cfg;
    xSemaphoreGive(s_lock);

    nvs_handle_t h;
    esp_err_t err = nvs_open(NVS_NS, NVS_READWRITE, &h);
    if (err != ESP_OK) return err;

    /* Keep the first failure: a full NVS must not be reported as a successful save */
    esp_err_t first = ESP_OK;
#define KEEP(call) do { esp_err_t e_ = (call); if (first == ESP_OK) first = e_; } while (0)
    KEEP(nvs_set_str(h, "wifi_ssid", cfg->wifi_ssid));
    KEEP(nvs_set_str(h, "wifi_pass", cfg->wifi_pass));
    KEEP(nvs_set_str(h, "core_url", cfg->core_url));
    KEEP(nvs_set_str(h, "core_tok", cfg->core_token));
    KEEP(nvs_set_str(h, "dev_name", cfg->device_name));
    KEEP(nvs_set_u8(h, "vol", cfg->volume_pct));
    KEEP(nvs_set_u8(h, "vmode", cfg->voice_mode));
    KEEP(nvs_set_u8(h, "quiet", cfg->quiet_mode ? 1 : 0));
    KEEP(nvs_set_u8(h, "night", cfg->night_mode ? 1 : 0));
    KEEP(nvs_set_u8(h, "chime", cfg->wake_chime ? 1 : 0));
    KEEP(nvs_set_u8(h, "barge2", cfg->barge_in_voice ? 1 : 0));
    KEEP(nvs_set_u8(h, "hipwr", cfg->high_power_ok ? 1 : 0));
    KEEP(nvs_set_i32(h, "mic_db", (int32_t)lroundf(cfg->mic_gain_db * 10.0f)));
    KEEP(nvs_set_i32(h, "echo_db", (int32_t)lroundf(cfg->echo_gain_db * 10.0f)));
    KEEP(nvs_set_i32(h, "led_br", (int32_t)lroundf(cfg->led_brightness * 100.0f)));
#undef KEEP

    err = nvs_commit(h);
    nvs_close(h);
    return (first != ESP_OK) ? first : err;
}

esp_err_t t2_config_save_volume(uint8_t vol_pct)
{
    if (vol_pct > 100) vol_pct = 100;
    xSemaphoreTake(s_lock, portMAX_DELAY);
    s_cfg.volume_pct = vol_pct;
    xSemaphoreGive(s_lock);

    nvs_handle_t h;
    esp_err_t err = nvs_open(NVS_NS, NVS_READWRITE, &h);
    if (err != ESP_OK) return err;
    nvs_set_u8(h, "vol", vol_pct);
    err = nvs_commit(h);
    nvs_close(h);
    return err;
}

esp_err_t t2_config_save_quiet(bool quiet)
{
    xSemaphoreTake(s_lock, portMAX_DELAY);
    s_cfg.quiet_mode = quiet;
    xSemaphoreGive(s_lock);

    nvs_handle_t h;
    esp_err_t err = nvs_open(NVS_NS, NVS_READWRITE, &h);
    if (err != ESP_OK) return err;
    nvs_set_u8(h, "quiet", quiet ? 1 : 0);
    err = nvs_commit(h);
    nvs_close(h);
    return err;
}

esp_err_t t2_config_save_night(bool night)
{
    xSemaphoreTake(s_lock, portMAX_DELAY);
    s_cfg.night_mode = night;
    xSemaphoreGive(s_lock);

    nvs_handle_t h;
    esp_err_t err = nvs_open(NVS_NS, NVS_READWRITE, &h);
    if (err != ESP_OK) return err;
    nvs_set_u8(h, "night", night ? 1 : 0);
    err = nvs_commit(h);
    nvs_close(h);
    return err;
}

void t2_status_get(t2_status_t *out)
{
    xSemaphoreTake(s_lock, portMAX_DELAY);
    *out = s_status;
    xSemaphoreGive(s_lock);
}

void t2_status_set_state(t2_device_state_t st)
{
    xSemaphoreTake(s_lock, portMAX_DELAY);
    if (s_status.state != st) {
        s_status.state = st;
        s_status.state_since_us = esp_timer_get_time();
        if (st == T2_STATE_IDLE) {
            s_status.tint = T2_TINT_NONE;
        }
        s_status.version++;
    }
    xSemaphoreGive(s_lock);
}

void t2_status_set_state_tint(t2_device_state_t st, t2_tint_t tint)
{
    xSemaphoreTake(s_lock, portMAX_DELAY);
    if (s_status.state != st || s_status.tint != tint) {
        if (s_status.state != st) {
            s_status.state_since_us = esp_timer_get_time();
        }
        s_status.state = st;
        s_status.tint = tint;
        s_status.version++;
    }
    xSemaphoreGive(s_lock);
}

void t2_status_set_muted(bool muted)
{
    xSemaphoreTake(s_lock, portMAX_DELAY);
    if (s_status.muted != muted) {
        s_status.muted = muted;
        s_status.version++;
    }
    xSemaphoreGive(s_lock);
}

void t2_status_set_volume(uint8_t vol_pct, bool show_overlay)
{
    xSemaphoreTake(s_lock, portMAX_DELAY);
    if (vol_pct > s_status.volume_cap_pct) {
        vol_pct = s_status.volume_cap_pct;
    }
    s_status.volume_pct = vol_pct;
    if (show_overlay) {
        s_status.volume_changed_us = esp_timer_get_time();
    }
    s_status.version++;
    xSemaphoreGive(s_lock);
}

void t2_status_set_volume_cap(uint8_t cap_pct)
{
    xSemaphoreTake(s_lock, portMAX_DELAY);
    s_status.volume_cap_pct = cap_pct;
    if (s_status.volume_pct > cap_pct) {
        s_status.volume_pct = cap_pct;
    }
    s_status.version++;
    xSemaphoreGive(s_lock);
}

void t2_status_set_network(bool wifi_up, bool core_up)
{
    xSemaphoreTake(s_lock, portMAX_DELAY);
    if (s_status.wifi_connected != wifi_up || s_status.core_connected != core_up) {
        s_status.wifi_connected = wifi_up;
        s_status.core_connected = core_up;
        s_status.version++;
    }
    xSemaphoreGive(s_lock);
}

void t2_status_set_live(bool active, bool standby)
{
    xSemaphoreTake(s_lock, portMAX_DELAY);
    if (s_status.live_active != active || s_status.live_standby != standby) {
        s_status.live_active = active;
        s_status.live_standby = standby;
        s_status.version++;
    }
    xSemaphoreGive(s_lock);
}

void t2_status_set_task(t2_task_state_t ts, float progress)
{
    if (progress < 0.0f) progress = 0.0f;
    if (progress > 1.0f) progress = 1.0f;
    xSemaphoreTake(s_lock, portMAX_DELAY);
    if (s_status.task_state != ts || ts == T2_TASK_FAILED) {
        s_status.task_state = ts;
        s_status.task_progress = progress;
        s_status.task_since_us = esp_timer_get_time();
        s_status.version++;
    } else if (s_status.task_progress != progress) {
        s_status.task_progress = progress;
        s_status.version++;
    }
    xSemaphoreGive(s_lock);
}

void t2_status_set_timer(float frac, float left_s, bool timer_ring, bool alarm_ring)
{
    xSemaphoreTake(s_lock, portMAX_DELAY);
    s_status.timer_frac = frac;
    s_status.timer_left_s = left_s;
    s_status.timer_ringing = timer_ring;
    s_status.alarm_ringing = alarm_ring;
    s_status.version++;
    xSemaphoreGive(s_lock);
}

void t2_status_set_quiet(bool quiet)
{
    xSemaphoreTake(s_lock, portMAX_DELAY);
    s_status.quiet_mode = quiet;
    s_status.version++;
    xSemaphoreGive(s_lock);
}

void t2_status_set_night(bool night)
{
    xSemaphoreTake(s_lock, portMAX_DELAY);
    s_status.night_mode = night;
    s_status.version++;
    xSemaphoreGive(s_lock);
}

void t2_status_set_levels(float mic_rms, float spk_rms)
{
    xSemaphoreTake(s_lock, portMAX_DELAY);
    s_status.mic_rms = mic_rms;
    s_status.spk_rms = spk_rms;
    xSemaphoreGive(s_lock);
}

const char *t2_state_name(t2_device_state_t st)
{
    switch (st) {
        case T2_STATE_BOOT:         return "boot";
        case T2_STATE_IDLE:         return "idle";
        case T2_STATE_LISTENING:    return "listening";
        case T2_STATE_TRANSCRIBING: return "transcribing";
        case T2_STATE_THINKING:     return "thinking";
        case T2_STATE_WORKING:      return "working";
        case T2_STATE_SPEAKING:     return "speaking";
        case T2_STATE_ERROR:        return "error";
        case T2_STATE_ALARM:        return "alarm";
        case T2_STATE_SETUP:        return "setup";
        default:                    return "unknown";
    }
}

const char *t2_task_state_name(t2_task_state_t ts)
{
    switch (ts) {
        case T2_TASK_NONE:    return "none";
        case T2_TASK_RUNNING: return "running";
        case T2_TASK_WAITING: return "waiting";
        case T2_TASK_READY:   return "ready";
        case T2_TASK_DONE:    return "done";
        case T2_TASK_FAILED:  return "failed";
        default:              return "unknown";
    }
}
