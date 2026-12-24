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
#include "t2_neural_wake.h"

#include <string.h>
#include "freertos/FreeRTOS.h"
#include "freertos/stream_buffer.h"
#include "freertos/queue.h"
#include "freertos/task.h"
#include "esp_heap_caps.h"
#include "esp_attr.h"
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
#define MN_MIN_PROB             0.25f       /* MultiNet hits below this are ignored */
#define MN_MIN_PROB_EAGER       0.12f       /* ...and these while eager */

static volatile bool s_eager = false;
static const esp_mn_iface_t *s_mn = NULL;
static model_iface_data_t *s_mn_data = NULL;
static int s_mn_chunksize = 480;
static EXT_RAM_BSS_ATTR int16_t s_mn_accum[1024];
static size_t s_mn_accum_len = 0;

/* Pre-speech ring buffer for VAD-gated MultiNet */
static EXT_RAM_BSS_ATTR int16_t s_pre_buf[PRE_SPEECH_SAMPLES];
static size_t s_pre_wr = 0;
static size_t s_pre_filled = 0;
static bool s_mn_active = false;
static int64_t s_last_speech_us = 0;

/* Pluggable custom neural backend (t2_neural_wake.c).
 * It runs in its own task on core 0: one run costs a few ms, 50 times a second, and the audio
 * task on core 1 already has AFE + MultiNet to do; if that task falls behind, the AFE drops audio.
 * The audio task only copies samples into a stream buffer and picks up hits. */
#define NEURAL_BUF_SAMPLES  (T2_AUDIO_SAMPLE_RATE / 2)     /* 0.5 s of slack */
static t2_wake_backend_t s_custom = {0};
static bool s_has_custom = false;
static StreamBufferHandle_t s_neural_in = NULL;
static volatile int s_neural_hit = 0;           /* as feed() returns it */
static volatile uint32_t s_neural_dropped = 0;

/* MultiNet runs in its own task on core 0 as well: during speech it is the heaviest thing after the
 * AFE, and with both on core 1 the audio task fell behind (AFE dropped audio, the idle-task watchdog
 * fired). Each queue item is one chunk of clean audio plus the VAD state that went with it. */
#define MN_ITEM_SAMPLES     512
#define MN_QUEUE_ITEMS      16      /* ~0.5 s of slack */
typedef struct {
    int16_t pcm[MN_ITEM_SAMPLES];
    uint16_t samples;
    bool speech;
    int64_t t_us;
} mn_item_t;
static QueueHandle_t s_mn_in = NULL;
static volatile bool s_mn_hit = false;
static volatile bool s_mn_reset_req = false;
static volatile bool s_neural_reset_req = false;
static volatile uint32_t s_mn_dropped = 0;
/* After one detector wakes, the other often fires on the same "Franklin" a moment later
 * (MultiNet trails the neural model by ~1 s): drop any hit in this window. */
#define CROSS_HIT_HOLDOFF_US    1500000LL
static int64_t s_last_hit_us = -CROSS_HIT_HOLDOFF_US;

static void neural_task(void *arg)
{
    static int16_t pcm[320];
    for (;;) {
        size_t n = xStreamBufferReceive(s_neural_in, pcm, sizeof(pcm), portMAX_DELAY);
        if (s_neural_reset_req) {
            s_neural_reset_req = false;
            if (s_custom.reset) s_custom.reset(s_custom.ctx);
        }
        int hit = n >= sizeof(int16_t) ? s_custom.feed(s_custom.ctx, pcm, n / sizeof(int16_t)) : 0;
        if (hit) s_neural_hit = hit;
    }
}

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
                float prob = (res && res->num > 0) ? res->prob[0] : 0.0f;
                s_mn->clean(s_mn_data);
                s_mn_active = false;
                s_pre_filled = 0;
                /* In live tests every MultiNet hit under 0.25 was ordinary talk (Core threw them
                 * out, but T2 had already chimed); "Franklin" scored 0.30 and up. */
                if (prob < (s_eager ? MN_MIN_PROB_EAGER : MN_MIN_PROB)) {
                    ESP_LOGI(TAG, "MultiNet near-miss ignored: cmd=%d prob=%.2f",
                             res ? res->command_id[0] : -1, prob);
                    continue;
                }
                ESP_LOGI(TAG, "Stage-1 MultiNet hit: cmd=%d prob=%.2f", res->command_id[0], prob);
                hit = true;
            } else if (st == ESP_MN_STATE_TIMEOUT) {
                s_mn->clean(s_mn_data);
            }
        }
    }
    return hit;
}

/* VAD-gated MultiNet7 (also kept active while speaking for instant barge-in). MultiNet task only. */
static bool mn_process(const int16_t *pcm16, size_t samples, bool speech_now, int64_t now_us)
{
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
                if (mn_feed_raw(s_pre_buf + start, first)) return true;
                if (s_pre_filled > first) {
                    if (mn_feed_raw(s_pre_buf, s_pre_filled - first)) return true;
                }
                s_pre_filled = 0;
            }
        }
        if (mn_feed_raw(pcm16, samples)) return true;
    } else if (s_mn_active) {
        /* Trailing window after speech ends so final syllables finish decoding */
        if (mn_feed_raw(pcm16, samples)) return true;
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

    return false;
}

static void mn_task(void *arg)
{
    static mn_item_t it;
    for (;;) {
        if (xQueueReceive(s_mn_in, &it, portMAX_DELAY) != pdTRUE) continue;
        if (s_mn_reset_req) {
            s_mn_reset_req = false;
            s_mn->clean(s_mn_data);
            s_mn_accum_len = 0;
            s_mn_active = false;
            s_pre_filled = 0;
        }
        if (mn_process(it.pcm, it.samples, it.speech, it.t_us)) s_mn_hit = true;
    }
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

    /* Core 0, below the neural task (4) and the link sender (5); 12 KB stack for MultiNet's detect */
    s_mn_in = xQueueCreateWithCaps(MN_QUEUE_ITEMS, sizeof(mn_item_t), MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT);
    if (!s_mn_in || xTaskCreatePinnedToCoreWithCaps(mn_task, "t2_mn", 12288, NULL, 3, NULL, 0,
                                                   MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT) != pdPASS) {
        ESP_LOGE(TAG, "Could not start the MultiNet task");
        if (s_mn_in) { vQueueDeleteWithCaps(s_mn_in); s_mn_in = NULL; }
        return ESP_ERR_NO_MEM;
    }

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
    s_neural_in = xStreamBufferCreateWithCaps(NEURAL_BUF_SAMPLES * sizeof(int16_t), 1,
                                              MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT);
    if (!s_neural_in || xTaskCreatePinnedToCoreWithCaps(neural_task, "t2_mww", 4096, NULL, 4, NULL, 0,
                                                       MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT) != pdPASS) {
        ESP_LOGE(TAG, "Could not start the neural wake task; using MultiNet only");
        return ESP_ERR_NO_MEM;
    }
    s_has_custom = true;
    ESP_LOGI(TAG, "Registered custom Stage-1 neural wake backend: %s",
             s_custom.name ? s_custom.name : "custom");
    return ESP_OK;
}

t2_wake_result_t t2_wake_feed(const int16_t *pcm16, size_t samples, bool vad_speech, bool is_speaking)
{
    if (!pcm16 || samples == 0) return T2_WAKE_NONE;

    const int64_t now_us = esp_timer_get_time();
    if (now_us - s_last_hit_us < CROSS_HIT_HOLDOFF_US) {
        s_neural_hit = 0;
        s_mn_hit = false;
    }

    /* 1. Custom streaming neural DS-CNN hears every sample (on its own task, see neural_task) */
    if (s_has_custom) {
        size_t bytes = samples * sizeof(int16_t);
        if (xStreamBufferSend(s_neural_in, pcm16, bytes, 0) != bytes) {
            if ((s_neural_dropped++ % 50) == 0) {
                ESP_LOGW(TAG, "Neural wake task is behind: dropped audio (%lu times)", (unsigned long)s_neural_dropped);
            }
        }
    }
    if (s_neural_hit) {
        const bool sure = s_neural_hit == 1;
        s_neural_hit = 0;
        ESP_LOGI(TAG, "Stage-1 neural wake %s (%s)", sure ? "hit" : "maybe", s_custom.name);
        s_mn_reset_req = true;
        s_last_hit_us = now_us;
        return sure ? T2_WAKE_NEURAL : T2_WAKE_NEURAL_MAYBE;
    }

    /* 2. VAD-gated MultiNet7, on its own task (see mn_task) */
    if (s_mn_in) {
        mn_item_t it;
        for (size_t off = 0; off < samples; off += MN_ITEM_SAMPLES) {
            size_t n = samples - off;
            if (n > MN_ITEM_SAMPLES) n = MN_ITEM_SAMPLES;
            memcpy(it.pcm, pcm16 + off, n * sizeof(int16_t));
            it.samples = (uint16_t)n;
            /* Not while T2 is talking: its own voice leaks into the mic and kept MultiNet (and
             * core 0) busy for the whole reply. The neural model still hears "Franklin" then. */
            it.speech = vad_speech && !is_speaking;
            it.t_us = now_us;
            if (xQueueSend(s_mn_in, &it, 0) != pdTRUE && (s_mn_dropped++ % 50) == 0) {
                ESP_LOGW(TAG, "MultiNet task is behind: dropped audio (%lu times)", (unsigned long)s_mn_dropped);
            }
        }
    }
    if (s_mn_hit) {
        s_mn_hit = false;
        s_neural_reset_req = true;
        s_last_hit_us = now_us;
        return T2_WAKE_MULTINET;
    }

    return T2_WAKE_NONE;
}

void t2_wake_reset(void)
{
    /* Each detector resets itself on its own task before its next chunk */
    s_mn_reset_req = true;
    s_neural_reset_req = true;
}

void t2_wake_set_eager(bool eager)
{
    if (eager == s_eager) return;
    s_eager = eager;
    t2_neural_wake_set_eager(eager);
}

int t2_wake_chunk_samples(void)
{
    return s_mn_chunksize;
}
