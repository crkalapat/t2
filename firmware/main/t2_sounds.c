/**
 * @file t2_sounds.c
 * @brief Harmonic bell earcon synthesizer (allocated in PSRAM at startup).
 */

#include "t2_sounds.h"
#include "t2_board.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>
#include "esp_heap_caps.h"
#include "esp_log.h"

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

static const char *TAG = "t2_sounds";

typedef struct {
    float start_s;
    float freq_hz;
    float dur_s;
} note_t;

static t2_sound_clip_t s_clips[T2_SOUND_COUNT];

/* Prerecorded 16 kHz mono PCM16 voice prompt, generated with Franklin's current Gemini voice
 * (model gemini-3.8-flash-lite-tts, voice en-us-cruz):
 *   "I can't connect to Wi-Fi. Check the Wi-Fi settings, or hold the volume up and volume down
 *    buttons for three seconds to set it up."
 * Kept in flash and copied into PSRAM beside the synthesized earcons at startup. */
extern const uint8_t wifi_connect_error_pcm_start[] asm("_binary_wifi_connect_error_pcm_start");
extern const uint8_t wifi_connect_error_pcm_end[]   asm("_binary_wifi_connect_error_pcm_end");

static esp_err_t synth_seq(t2_sound_id_t id, const note_t *notes, size_t n_notes, float total_s)
{
    const float sr = (float)T2_AUDIO_SAMPLE_RATE;
    float end_s = total_s;
    if (end_s <= 0.0f) {
        for (size_t i = 0; i < n_notes; i++) {
            float e = notes[i].start_s + notes[i].dur_s;
            if (e > end_s) end_s = e;
        }
    }

    size_t len = (size_t)(end_s * sr) + 1;
    float *buf = heap_caps_calloc(len, sizeof(float), MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT);
    if (!buf) buf = calloc(len, sizeof(float));
    if (!buf) return ESP_ERR_NO_MEM;

    const float decay = 8.0f;
    const float attack = 0.004f;
    /* The decay is still at 25-40% when a note's time runs out, so cut it there and it clicks.
     * Fade the last 20 ms of every note to zero instead. */
    const size_t release_n = (size_t)(0.020f * sr);

    for (size_t n = 0; n < n_notes; n++) {
        size_t i0 = (size_t)(notes[n].start_s * sr);
        size_t nlen = (size_t)(notes[n].dur_s * sr);
        size_t rel = (release_n < nlen) ? release_n : nlen;
        float f = notes[n].freq_hz;
        for (size_t j = 0; j < nlen && (i0 + j) < len; j++) {
            float t = (float)j / sr;
            float env = expf(-decay * t) * ((t < attack) ? (t / attack) : 1.0f);
            if (j >= nlen - rel) {
                env *= 0.5f * (1.0f + cosf((float)M_PI * (float)(j - (nlen - rel)) / (float)rel));
            }
            /* Fundamental + soft 2nd & 3rd harmonics sound like a warm bell on a 40 mm cone */
            float w = sinf(2.0f * (float)M_PI * f * t)
                    + 0.25f * sinf(4.0f * (float)M_PI * f * t)
                    + 0.08f * sinf(6.0f * (float)M_PI * f * t);
            buf[i0 + j] += w * env;
        }
    }

    float peak = 0.0f;
    for (size_t i = 0; i < len; i++) {
        float a = fabsf(buf[i]);
        if (a > peak) peak = a;
    }
    if (peak < 1e-6f) peak = 1.0f;

    int16_t *pcm = heap_caps_malloc(len * sizeof(int16_t), MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT);
    if (!pcm) pcm = malloc(len * sizeof(int16_t));
    if (!pcm) {
        free(buf);
        return ESP_ERR_NO_MEM;
    }

    /* Scale to 0.45 FS so earcons feel refined and never saturate AEC */
    const float scale = (0.45f * 32767.0f) / peak;
    for (size_t i = 0; i < len; i++) {
        pcm[i] = (int16_t)(buf[i] * scale);
    }
    free(buf);

    s_clips[id].samples = pcm;
    s_clips[id].count = len;
    return ESP_OK;
}

esp_err_t t2_sounds_init(void)
{
    static const note_t n_wake[]     = {{0.00f, 659.3f, 0.16f}, {0.06f, 987.8f, 0.22f}};
    static const note_t n_error[]    = {{0.00f, 440.0f, 0.22f}, {0.11f, 329.6f, 0.30f}};
    static const note_t n_done[]     = {{0.00f, 523.3f, 0.26f}, {0.08f, 659.3f, 0.26f}, {0.16f, 784.0f, 0.38f}};
    static const note_t n_tick[]     = {{0.00f, 1046.5f, 0.04f}};
    static const note_t n_mute_on[]  = {{0.00f, 784.0f, 0.11f}, {0.07f, 523.3f, 0.18f}};
    static const note_t n_mute_off[] = {{0.00f, 523.3f, 0.11f}, {0.07f, 784.0f, 0.18f}};
    static const note_t n_alarm[]    = {{0.00f, 880.0f, 0.11f}, {0.17f, 880.0f, 0.11f},
                                        {0.34f, 880.0f, 0.11f}, {0.51f, 880.0f, 0.11f}};
    static const note_t n_timer[]    = {{0.00f, 1174.7f, 0.14f}, {0.18f, 1568.0f, 0.24f}};

    ESP_ERROR_CHECK(synth_seq(T2_SOUND_WAKE,     n_wake,     2, 0.0f));
    ESP_ERROR_CHECK(synth_seq(T2_SOUND_ERROR,    n_error,    2, 0.0f));
    ESP_ERROR_CHECK(synth_seq(T2_SOUND_DONE,     n_done,     3, 0.0f));
    ESP_ERROR_CHECK(synth_seq(T2_SOUND_TICK,     n_tick,     1, 0.0f));
    ESP_ERROR_CHECK(synth_seq(T2_SOUND_MUTE_ON,  n_mute_on,  2, 0.0f));
    ESP_ERROR_CHECK(synth_seq(T2_SOUND_MUTE_OFF, n_mute_off, 2, 0.0f));
    ESP_ERROR_CHECK(synth_seq(T2_SOUND_ALARM,    n_alarm,    4, 1.1f));
    ESP_ERROR_CHECK(synth_seq(T2_SOUND_TIMER,    n_timer,    2, 0.9f));

    size_t voice_bytes = (size_t)(wifi_connect_error_pcm_end - wifi_connect_error_pcm_start);
    size_t voice_samples = voice_bytes / sizeof(int16_t);
    int16_t *voice = heap_caps_malloc(voice_samples * sizeof(int16_t),
                                      MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT);
    if (!voice) voice = malloc(voice_samples * sizeof(int16_t));
    if (!voice) {
        ESP_LOGE(TAG, "No memory for the prerecorded Wi-Fi error prompt");
        return ESP_ERR_NO_MEM;
    }
    memcpy(voice, wifi_connect_error_pcm_start, voice_samples * sizeof(int16_t));
    s_clips[T2_SOUND_WIFI_ERROR].samples = voice;
    s_clips[T2_SOUND_WIFI_ERROR].count = voice_samples;

    ESP_LOGI(TAG, "Synthesized %d earcons and loaded a %.1f s voice prompt in PSRAM",
             T2_SOUND_COUNT, (double)voice_samples / (double)T2_AUDIO_SAMPLE_RATE);
    return ESP_OK;
}

const t2_sound_clip_t *t2_sounds_get(t2_sound_id_t id)
{
    if (id < 0 || id >= T2_SOUND_COUNT) return NULL;
    return &s_clips[id];
}
