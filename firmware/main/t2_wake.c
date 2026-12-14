/**
 * @file t2_wake.c
 * @brief Stage-1 dual wake engine: custom streaming neural DS-CNN + VAD-gated MultiNet7.
 *
 * Key upgrade over naive continuous MultiNet:
 *   MultiNet resets every 6 s when run continuously, which can split "Franklin" in half.
 *   Here we gate MultiNet with ESP-SR's VADNet + a 320 ms pre-speech circular buffer:
 *     - Silence: MultiNet stays clean & idle; pre-speech buffer rolls continuously.
 *     - Speech onset: 320 ms pre-speech buffer flushes into MultiNet immediately so
 *       the leading "Fr-" is never clipped, then MultiNet tracks the full burst and
 *       resets cleanly after 650 ms of trailing silence.
 */

#include "t2_wake.h"
#include "t2_board.h"

#include <string.h>
#include "esp_log.h"
#include "esp_mn_iface.h"
#include "esp_mn_models.h"
#include "esp_mn_speech_commands.h"
#include "esp_timer.h"
#include "model_path.h"

static const char *TAG = "t2_wake";

/* 320 ms pre-speech ring buffer @ 16 kHz so leading consonants ("Fr-") are never cut off */
#define PRE_SPEECH_SAMPLES      (T2_AUDIO_SAMPLE_RATE * 320 / 1000)
#define SPEECH_TRAIL_HOLD_US    650000LL    /* Keep MultiNet open 650 ms after VAD drops */

static const esp_mn_iface_t *s_mn = NULL;
static model_iface_data_t *s_mn_data = NULL;
static int s_mn_chunksize = 480;
static int16_t s_mn_accum[1024];
static size_t s_mn_accum_len = 0;

/* Pre-speech ring buffer for VAD-gated MultiNet */
static int16_t s_pre_buf[PRE_SPEECH_SAMPLES];
static size_t s_pre_wr = 0;
static size_t s_pre_filled = 0;
static bool s_mn_active = false;
static int64_t s_last_speech_us = 0;

/* Pluggable custom neural backend (t2_neural_wake.c) */
static t2_wake_backend_t s_custom = {0};
static bool s_has_custom = false;

static void pre_push(const int16_t *pcm, size_t n)
{
    for (size_t i = 0; i < n; i++) {
        s_pre_buf[s_pre_wr] = pcm[i];
        s_pre_wr = (s_pre_wr + 1) % PRE_SPEECH_SAMPLES;
        if (s_pre_filled < PRE_SPEECH_SAMPLES) s_pre_filled++;
    }
}

static bool mn_feed_raw(const int16_t *pcm, size_t samples)
{
    if (!s_mn || !s_mn_data) return false;
    bool hit = false;
    size_t idx = 0;
    while (idx < samples) {
        size_t need = (size_t)s_mn_chunksize - s_mn_accum_len;
        size_t take = samples - idx;
        if (take > need) take = need;
        memcpy(s_mn_accum + s_mn_accum_len, pcm + idx, take * sizeof(int16_t));
        s_mn_accum_len += take;
        idx += take;

        if ((int)s_mn_accum_len == s_mn_chunksize) {
            s_mn_accum_len = 0;
            esp_mn_state_t st = s_mn->detect(s_mn_data, s_mn_accum);
            if (st == ESP_MN_STATE_DETECTED) {
                esp_mn_results_t *res = s_mn->get_results(s_mn_data);
                if (res && res->num > 0) {
                    ESP_LOGI(TAG, "Stage-1 MultiNet hit: cmd=%d prob=%.2f",
                             res->command_id[0], res->prob[0]);
                }
                s_mn->clean(s_mn_data);
                s_mn_active = false;
                s_pre_filled = 0;
                hit = true;
            } else if (st == ESP_MN_STATE_TIMEOUT) {
                s_mn->clean(s_mn_data);
            }
        }
    }
    return hit;
}

esp_err_t t2_wake_init(void *srmodels_ptr)
{
    srmodel_list_t *models = (srmodel_list_t *)srmodels_ptr;
    if (!models) {
        ESP_LOGW(TAG, "No ESP-SR model list loaded; wake relies on neural backend / button");
        return ESP_OK;
    }

    char *mn_name = esp_srmodel_filter(models, ESP_MN_PREFIX, ESP_MN_ENGLISH);
    if (!mn_name) {
        ESP_LOGW(TAG, "No English MultiNet model found in flash partition");
        return ESP_OK;
    }

    s_mn = esp_mn_handle_from_name(mn_name);
    if (!s_mn) return ESP_FAIL;

    s_mn_data = s_mn->create(mn_name, 6000);
    if (!s_mn_data) return ESP_ERR_NO_MEM;

    s_mn_chunksize = s_mn->get_samp_chunksize(s_mn_data);
    if (s_mn_chunksize > (int)(sizeof(s_mn_accum) / sizeof(s_mn_accum[0]))) {
        s_mn_chunksize = 480;
    }

    /* Register "franklin" + all proven fast/mumbled forms from v1's Nov 24 evaluation.
     * Tuned for high Stage-1 recall; Franklin Core's Stage-2 ONNX + Sherpa + Silero
     * verifier eliminates false wakes in ~20 ms.
     */
    esp_mn_commands_clear();
    esp_mn_commands_add(1, "franklin");
    esp_mn_commands_add(2, "hey franklin");
    esp_mn_commands_add(3, "ok franklin");
    esp_mn_commands_add(4, "franken");
    esp_mn_commands_add(5, "franklen");
    esp_mn_commands_add(6, "frankin");
    esp_mn_commands_add(7, "franlin");
    esp_mn_commands_add(8, "fraklin");
    esp_mn_commands_add(9, "fanklin");
    esp_mn_commands_update();

    ESP_LOGI(TAG, "VAD-gated MultiNet '%s' ready (9 'franklin' forms, 320 ms pre-speech buffer)", mn_name);
    return ESP_OK;
}

esp_err_t t2_wake_register_custom_backend(const t2_wake_backend_t *backend)
{
    if (!backend || !backend->feed) return ESP_ERR_INVALID_ARG;
    s_custom = *backend;
    if (s_custom.init) {
        esp_err_t err = s_custom.init(s_custom.ctx);
        if (err != ESP_OK) return err;
    }
    s_has_custom = true;
    ESP_LOGI(TAG, "Registered custom Stage-1 neural wake backend: %s",
             s_custom.name ? s_custom.name : "custom");
    return ESP_OK;
}

t2_wake_result_t t2_wake_feed(const int16_t *pcm16, size_t samples, bool vad_speech, bool is_speaking)
{
    if (!pcm16 || samples == 0) return T2_WAKE_NONE;

    /* 1. Custom streaming neural DS-CNN runs continuously on every frame (zero boundary cuts!) */
    if (s_has_custom && s_custom.feed(s_custom.ctx, pcm16, samples)) {
        ESP_LOGI(TAG, "Stage-1 neural wake hit (%s)", s_custom.name);
        if (s_mn && s_mn_data) s_mn->clean(s_mn_data);
        s_mn_active = false;
        s_mn_accum_len = 0;
        return T2_WAKE_NEURAL;
    }

    /* 2. VAD-gated MultiNet7 (also kept active while speaking for instant barge-in) */
    if (!s_mn || !s_mn_data) return T2_WAKE_NONE;

    int64_t now_us = esp_timer_get_time();
    bool speech_now = vad_speech || is_speaking;

    if (speech_now) {
        s_last_speech_us = now_us;
        if (!s_mn_active) {
            /* Speech just began: flush clean MultiNet + 320 ms pre-speech buffer! */
            s_mn->clean(s_mn_data);
            s_mn_accum_len = 0;
            s_mn_active = true;

            if (s_pre_filled > 0) {
                size_t start = (s_pre_wr + PRE_SPEECH_SAMPLES - s_pre_filled) % PRE_SPEECH_SAMPLES;
                size_t first = PRE_SPEECH_SAMPLES - start;
                if (first > s_pre_filled) first = s_pre_filled;
                if (mn_feed_raw(s_pre_buf + start, first)) return T2_WAKE_MULTINET;
                if (s_pre_filled > first) {
                    if (mn_feed_raw(s_pre_buf, s_pre_filled - first)) return T2_WAKE_MULTINET;
                }
                s_pre_filled = 0;
            }
        }
        if (mn_feed_raw(pcm16, samples)) return T2_WAKE_MULTINET;
    } else if (s_mn_active) {
        /* Trailing window after speech ends so final syllables finish decoding */
        if (mn_feed_raw(pcm16, samples)) return T2_WAKE_MULTINET;
        if ((now_us - s_last_speech_us) > SPEECH_TRAIL_HOLD_US) {
            s_mn->clean(s_mn_data);
            s_mn_accum_len = 0;
            s_mn_active = false;
            s_pre_filled = 0;
        }
    } else {
        /* Quiet room: roll the 320 ms pre-speech buffer at zero MultiNet cost */
        pre_push(pcm16, samples);
    }

    return T2_WAKE_NONE;
}

void t2_wake_reset(void)
{
    s_mn_accum_len = 0;
    s_mn_active = false;
    s_pre_filled = 0;
    if (s_mn && s_mn_data) s_mn->clean(s_mn_data);
    if (s_has_custom && s_custom.reset) s_custom.reset(s_custom.ctx);
}

int t2_wake_chunk_samples(void)
{
    return s_mn_chunksize;
}
