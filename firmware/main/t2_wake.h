/**
 * @file t2_wake.h
 * @brief Stage-1 on-device wake word engine for T2.
 *
 * Dual-detector fusion on clean post-AEC 16 kHz audio:
 *   1. Custom streaming INT8 DS-CNN neural wake model (`t2_neural_wake.c`)
 *      when `/storage/franklin_mww.bin` is flashed.
 *   2. VAD-gated ESP-SR MultiNet7 with 320 ms pre-speech ring buffer & all
 *      proven mumbled "Franklin" variants (eliminates MultiNet's 6 s boundary
 *      reset bug and keeps Stage-1 recall high while Core Stage-2 filters false wakes).
 */

#pragma once

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include "esp_err.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef enum {
    T2_WAKE_NONE = 0,
    T2_WAKE_NEURAL,         /* Custom streaming neural "Franklin" model hit */
    T2_WAKE_NEURAL_MAYBE,   /* The same model, less sure: Core has to agree first */
    T2_WAKE_MULTINET,       /* VAD-gated MultiNet "franklin" / variant hit */
    T2_WAKE_WAKENET,        /* ESP-SR WakeNet trigger */
} t2_wake_result_t;

typedef struct {
    const char *name;
    esp_err_t (*init)(void *ctx);
    int (*feed)(void *ctx, const int16_t *pcm16, size_t samples);   /* 0 nothing, 1 a wake, 2 maybe one */
    void (*reset)(void *ctx);
    void *ctx;
} t2_wake_backend_t;

esp_err_t t2_wake_init(void *srmodels);
esp_err_t t2_wake_register_custom_backend(const t2_wake_backend_t *backend);

/**
 * Feed clean post-AEC 16 kHz mono samples + ESP-SR VADNet state into Stage-1.
 */
t2_wake_result_t t2_wake_feed(const int16_t *pcm16, size_t samples, bool vad_speech, bool is_speaking);

void t2_wake_reset(void);

/** Ask Core about less certain sounds too. For the moments after a conversation, when "Franklin" is
 *  likely: said in a hurry, or because T2 stopped listening too soon. */
void t2_wake_set_eager(bool eager);
int t2_wake_chunk_samples(void);

#ifdef __cplusplus
}
#endif
