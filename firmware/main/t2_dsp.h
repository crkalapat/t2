/**
 * @file t2_dsp.h
 * @brief Lightweight real-time playback DSP for T2's 40 mm speaker & AEC linearity.
 *
 * Per V2_SPEC.md §7 & §8:
 *   - 200 Hz 2nd-order Butterworth high-pass filter (protects 40 mm driver from
 *     low-frequency excursion/distortion that degrades echo cancellation).
 *   - Soft-knee peak limiter (prevents amp clipping -> keeps echo path linear).
 *   - Smooth gain & fast barge-in ducking envelope (no zipper noise or clicks).
 */

#pragma once

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define T2_DSP_AHEAD    32      /* samples: 2 ms at 16 kHz */

/* How far peaks may go. The speaker distorts more the bigger they are, and the echo canceller can't take out
 * distortion. Measured at 95% volume (2026-12-25): holding speech to 0.21 instead of letting it reach 0.34 left
 * 7-11 dB less echo, and is only 1 dB quieter. Chimes, alarms and a computer's sound keep their peaks: they're
 * meant to be loud, and nobody talks over them. */
#define T2_DSP_CEILING_VOICE    0.21f
#define T2_DSP_CEILING_OTHER    0.84f

typedef struct {
    /* 2nd-order Butterworth HPF biquad state */
    float b0, b1, b2, a1, a2;
    float z1, z2;

    /* Smooth gain / ducking envelope */
    float current_gain;
    float target_gain;
    float duck_gain;        /* 1.0 normal, 0.12 (-18 dB) or less while ducked */
    float current_duck;

    /* Peak limiter: it sees a peak 2 ms before it plays, so it's turned down by then */
    float ceiling;
    float lim_env;
    float lim_gain;
    float ahead[T2_DSP_AHEAD];
    int ahead_pos;
} t2_playback_dsp_t;

void t2_dsp_init(t2_playback_dsp_t *dsp, int sample_rate, float hpf_hz);
void t2_dsp_reset(t2_playback_dsp_t *dsp);
void t2_dsp_set_volume_pct(t2_playback_dsp_t *dsp, uint8_t vol_pct);
void t2_dsp_set_duck(t2_playback_dsp_t *dsp, bool ducked);
void t2_dsp_set_ceiling(t2_playback_dsp_t *dsp, float ceiling);

/**
 * Process PCM16 mono samples in-place. Returns normalized RMS (0..1) for LED metering.
 */
float t2_dsp_process_pcm16(t2_playback_dsp_t *dsp, int16_t *samples, size_t count);

/**
 * Compute normalized RMS (0..1) of a PCM16 buffer for mic/speaker metering.
 */
float t2_dsp_pcm16_rms(const int16_t *samples, size_t count);

#ifdef __cplusplus
}
#endif
