/**
 * @file t2_ambient.h
 * @brief Sleep sounds playing in the background (t2_noise.c makes them): started and stopped by Core or a
 *        button, with a sleep timer. They play on without Core or Wi-Fi.
 */

#pragma once

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include "t2_noise.h"

#ifdef __cplusplus
extern "C" {
#endif

/* `seconds` until it fades out, 0 = until it's stopped */
void t2_ambient_play(t2_noise_kind_t kind, int seconds);
void t2_ambient_stop(float fade_s);

/* What's playing, T2_NOISE_OFF once it was told to stop. `left_s` (may be NULL): of its sleep timer, 0 without one */
t2_noise_kind_t t2_ambient_playing(int *left_s);
/* True once after it changed, for telling Core */
bool t2_ambient_changed(void);

/* Playback task only: mix the next samples into `frame`, turned down while `quiet`. False when there is nothing. */
bool t2_ambient_mix(int16_t *frame, size_t samples, bool quiet);

#ifdef __cplusplus
}
#endif
