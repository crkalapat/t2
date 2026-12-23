/**
 * @file t2_dsp.c
 * @brief 200 Hz Butterworth HPF, soft-knee limiter, and smooth gain/ducking envelope.
 */

#include "t2_dsp.h"

#include <math.h>
#include <stdbool.h>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

void t2_dsp_init(t2_playback_dsp_t *dsp, int sample_rate, float hpf_hz)
{
    /* Standard Audio EQ Cookbook 2nd-order Butterworth HPF (Q = 0.7071) */
    const float w0 = 2.0f * (float)M_PI * hpf_hz / (float)sample_rate;
    const float cos_w0 = cosf(w0);
    const float sin_w0 = sinf(w0);
    const float alpha = sin_w0 / (2.0f * 0.70710678f);

    const float a0 = 1.0f + alpha;
    dsp->b0 = ((1.0f + cos_w0) * 0.5f) / a0;
    dsp->b1 = -(1.0f + cos_w0) / a0;
    dsp->b2 = ((1.0f + cos_w0) * 0.5f) / a0;
    dsp->a1 = (-2.0f * cos_w0) / a0;
    dsp->a2 = (1.0f - alpha) / a0;

    dsp->z1 = 0.0f;
    dsp->z2 = 0.0f;
    dsp->current_gain = 0.5f;
    dsp->target_gain = 0.5f;
    dsp->duck_gain = 1.0f;
    dsp->current_duck = 1.0f;
    dsp->lim_env = 0.0f;
}

void t2_dsp_reset(t2_playback_dsp_t *dsp)
{
    dsp->z1 = 0.0f;
    dsp->z2 = 0.0f;
    dsp->lim_env = 0.0f;
}

void t2_dsp_set_volume_pct(t2_playback_dsp_t *dsp, uint8_t vol_pct)
{
    if (vol_pct == 0) {
        dsp->target_gain = 0.0f;
        return;
    }
    if (vol_pct > 100) vol_pct = 100;
    /* Perceptual logarithmic taper (-36 dB at 1% to 0 dB at 100%) */
    float norm = (float)vol_pct / 100.0f;
    float db = -36.0f * (1.0f - norm);
    dsp->target_gain = powf(10.0f, db / 20.0f);
}

#define DUCKED_MAX_GAIN 0.0229f     /* 60% volume (-14.4 dB) less 18.4 dB */

void t2_dsp_set_duck(t2_playback_dsp_t *dsp, bool ducked)
{
    if (!ducked) {
        dsp->duck_gain = 1.0f;
        return;
    }
    /* 18 dB down, and further at high volume: always as quiet as 60% ducked. At 85%, what an 18 dB duck left
     * of T2's voice in the mic still sounded like someone talking. */
    dsp->duck_gain = 0.12f;
    if (dsp->target_gain * dsp->duck_gain > DUCKED_MAX_GAIN) dsp->duck_gain = DUCKED_MAX_GAIN / dsp->target_gain;
}

float t2_dsp_process_pcm16(t2_playback_dsp_t *dsp, int16_t *samples, size_t count)
{
    if (!samples || count == 0) return 0.0f;

    /* Ducking fades down in ~20 ms and back up in ~150 ms: faster than that sounds like a dropout */
    const float vol_step = 0.004f;
    const float duck_atk = 0.003f;
    const float duck_rel = 0.0004f;

    /* Limiter ceiling at -1.5 dBFS (0.84) keeps PAM8302A + speaker strictly linear for AEC */
    const float ceiling = 0.84f;
    const float lim_atk = 0.08f;
    const float lim_rel = 0.0008f;

    float sum_sq = 0.0f;

    for (size_t i = 0; i < count; i++) {
        float x = (float)samples[i] / 32768.0f;

        /* 1. 200 Hz Butterworth high-pass filter (Direct Form II Transposed) */
        float y = dsp->b0 * x + dsp->z1;
        dsp->z1 = dsp->b1 * x - dsp->a1 * y + dsp->z2;
        dsp->z2 = dsp->b2 * x - dsp->a2 * y;

        /* 2. Smooth volume & ducking envelope */
        dsp->current_gain += (dsp->target_gain - dsp->current_gain) * vol_step;
        float d_coeff = (dsp->duck_gain < dsp->current_duck) ? duck_atk : duck_rel;
        dsp->current_duck += (dsp->duck_gain - dsp->current_duck) * d_coeff;

        y *= dsp->current_gain * dsp->current_duck;

        /* 3. Look-free soft peak limiter */
        float ay = fabsf(y);
        float l_coeff = (ay > dsp->lim_env) ? lim_atk : lim_rel;
        dsp->lim_env += (ay - dsp->lim_env) * l_coeff;
        if (dsp->lim_env > ceiling) {
            y *= (ceiling / dsp->lim_env);
        }

        /* Soft tanh safety clip on extreme transients */
        if (y > 0.95f || y < -0.95f) {
            y = tanhf(y);
        }

        sum_sq += y * y;
        int32_t out = (int32_t)(y * 32767.0f);
        if (out > 32767) out = 32767;
        if (out < -32768) out = -32768;
        samples[i] = (int16_t)out;
    }

    float rms = sqrtf(sum_sq / (float)count);
    /* Boost slightly so conversational speech spans 0..1 visually on LEDs */
    float norm = rms * 4.0f;
    return (norm > 1.0f) ? 1.0f : norm;
}

float t2_dsp_pcm16_rms(const int16_t *samples, size_t count)
{
    if (!samples || count == 0) return 0.0f;
    float sum_sq = 0.0f;
    for (size_t i = 0; i < count; i++) {
        float x = (float)samples[i] / 32768.0f;
        sum_sq += x * x;
    }
    float rms = sqrtf(sum_sq / (float)count);
    float norm = rms * 5.5f;
    return (norm > 1.0f) ? 1.0f : norm;
}
