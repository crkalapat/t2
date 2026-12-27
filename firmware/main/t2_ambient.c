/**
 * @file t2_ambient.c
 * @brief Sleep sounds in the background: fades, the sleep timer, and turning down for a conversation.
 */

#include "t2_ambient.h"
#include "esp_random.h"
#include "esp_timer.h"
#include "freertos/FreeRTOS.h"

#define RATE            16000.0f
#define MIX_MAX         256
#define FADE_IN_S       2.0f
#define SLEEP_FADE_S    20.0f       /* nobody should wake up because it stopped */
#define QUIET_GAIN      0.10f       /* while someone talks with T2, or it has something to say */
#define QUIET_DOWN_S    0.15f
#define QUIET_UP_S      1.5f

static portMUX_TYPE s_mux = portMUX_INITIALIZER_UNLOCKED;
static t2_noise_kind_t s_want = T2_NOISE_OFF;
static int64_t s_until_us = 0;
static float s_fade_s = FADE_IN_S;
static bool s_changed = false;

void t2_ambient_play(t2_noise_kind_t kind, int seconds)
{
    if (kind == T2_NOISE_OFF) {
        t2_ambient_stop(1.0f);
        return;
    }
    taskENTER_CRITICAL(&s_mux);
    s_want = kind;
    s_until_us = seconds > 0 ? esp_timer_get_time() + (int64_t)seconds * 1000000LL : 0;
    s_fade_s = FADE_IN_S;
    s_changed = true;
    taskEXIT_CRITICAL(&s_mux);
}

void t2_ambient_stop(float fade_s)
{
    taskENTER_CRITICAL(&s_mux);
    if (s_want != T2_NOISE_OFF) {
        s_want = T2_NOISE_OFF;
        s_until_us = 0;
        s_fade_s = fade_s > 0.05f ? fade_s : 0.05f;
        s_changed = true;
    }
    taskEXIT_CRITICAL(&s_mux);
}

t2_noise_kind_t t2_ambient_playing(int *left_s)
{
    taskENTER_CRITICAL(&s_mux);
    const t2_noise_kind_t kind = s_want;
    const int64_t until = s_until_us;
    taskEXIT_CRITICAL(&s_mux);
    if (left_s) {
        const int64_t left = until ? (until - esp_timer_get_time()) / 1000000LL : 0;
        *left_s = left > 0 ? (int)left : 0;
    }
    return kind;
}

bool t2_ambient_changed(void)
{
    taskENTER_CRITICAL(&s_mux);
    const bool changed = s_changed;
    s_changed = false;
    taskEXIT_CRITICAL(&s_mux);
    return changed;
}

bool t2_ambient_mix(int16_t *frame, size_t samples, bool quiet)
{
    static t2_noise_t s_noise;      /* playback task only, like everything below */
    static float s_level = 0.0f;    /* fading in or out */
    static float s_duck = 1.0f;
    static float s_buf[MIX_MAX];

    taskENTER_CRITICAL(&s_mux);
    t2_noise_kind_t want = s_want;
    const int64_t until = s_until_us;
    float fade_s = s_fade_s;
    taskEXIT_CRITICAL(&s_mux);

    if (want != T2_NOISE_OFF && until && esp_timer_get_time() >= until) {
        t2_ambient_stop(SLEEP_FADE_S);
        want = T2_NOISE_OFF;
        fade_s = SLEEP_FADE_S;
    }
    if (want != s_noise.kind) {
        if (want != T2_NOISE_OFF && s_noise.kind != T2_NOISE_OFF && fade_s > 0.4f) fade_s = 0.4f;  /* one for another */
        if (s_level <= 0.0f || s_noise.kind == T2_NOISE_OFF) {
            t2_noise_init(&s_noise, want, esp_random());
            s_level = 0.0f;
        }
    }
    if (s_noise.kind == T2_NOISE_OFF) {
        s_duck = 1.0f;
        return false;
    }
    if (samples > MIX_MAX) samples = MIX_MAX;

    const float dt = 1.0f / RATE;
    const float step = (want == s_noise.kind ? dt : -dt) / fade_s;
    const float duck_step = quiet ? -dt / QUIET_DOWN_S : dt / QUIET_UP_S;
    t2_noise_fill(&s_noise, s_buf, samples);
    for (size_t i = 0; i < samples; i++) {
        s_level += step;
        if (s_level > 1.0f) s_level = 1.0f;
        if (s_level < 0.0f) s_level = 0.0f;
        s_duck += duck_step;
        if (s_duck > 1.0f) s_duck = 1.0f;
        if (s_duck < QUIET_GAIN) s_duck = QUIET_GAIN;
        const int32_t mixed = (int32_t)frame[i] + (int32_t)(s_buf[i] * s_level * s_level * s_duck * 32767.0f);
        frame[i] = (int16_t)(mixed > 32767 ? 32767 : mixed < -32768 ? -32768 : mixed);
    }
    return true;
}
