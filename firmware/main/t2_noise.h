/**
 * @file t2_noise.h
 * @brief Sleep sounds made on T2 itself: nothing to download or license, and they go on without Wi-Fi.
 *        Plain C with no ESP-IDF in it, so it can also be run and measured on a computer.
 */

#pragma once

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef enum {
    T2_NOISE_OFF = 0,
    T2_NOISE_WHITE,
    T2_NOISE_PINK,
    T2_NOISE_BROWN,
    T2_NOISE_FAN,
    T2_NOISE_RAIN,
    T2_NOISE_OCEAN,
    T2_NOISE_FIRE,
    T2_NOISE_COUNT
} t2_noise_kind_t;

typedef struct {
    t2_noise_kind_t kind;
    uint32_t seed;
    float pink[3];
    float brown;
    float low, low2, high, body;    /* one-pole filters */
    float phase;                    /* the fan's hum, or where in a wave the ocean is */
    float wave_s, wave_size;        /* this wave's length and height */
    struct { float y1, y2, a1, a2, in; } drop[4];   /* raindrops and crackles: short ringing taps */
    int next_drop;                  /* samples until the next one */
    int which;
} t2_noise_t;

void t2_noise_init(t2_noise_t *n, t2_noise_kind_t kind, uint32_t seed);
/* The next `samples` at 16 kHz, about -25 dBFS on average and never above 1.0 */
void t2_noise_fill(t2_noise_t *n, float *out, size_t samples);

const char *t2_noise_name(t2_noise_kind_t kind);        /* "rain"; "off" for none */
t2_noise_kind_t t2_noise_from(const char *name);        /* T2_NOISE_OFF if unknown */

#ifdef __cplusplus
}
#endif
