/**
 * @file t2_neural_wake.h
 * @brief Native ESP32-S3 streaming neural wake-word engine (microWakeWord-style DS-CNN).
 *
 * Signal flow (16 kHz mono post-AEC PCM):
 *   25 ms window / 10 ms hop (160 samples) -> 512-pt Radix-2 FFT -> 40-bin log-mel
 *   -> rolling 64-frame (640 ms) spectrogram -> 3-layer Depthwise-Separable 1D CNN
 *   (int8 quantized weights with per-channel float scale) -> Global Avg Pool -> Linear
 *   -> sigmoid probability -> consecutive-frame trigger.
 *
 * Loads weights from SPIFFS `/storage/franklin_mww.bin` (exported by
 * `firmware/tools/train_franklin_s3.py`). Auto-registers into `t2_wake` when present.
 */

#pragma once

#include <stdbool.h>
#include "esp_err.h"

#ifdef __cplusplus
extern "C" {
#endif

#define T2_MWW_MODEL_PATH   "/storage/franklin_mww.bin"

/**
 * Mount the `storage` SPIFFS partition and load `/storage/franklin_mww.bin` if present.
 * Automatically registers itself as the custom Stage-1 backend in `t2_wake`.
 * Returns ESP_OK if loaded, ESP_ERR_NOT_FOUND if no custom binary is flashed yet.
 */
esp_err_t t2_neural_wake_try_init(void);

/**
 * Returns the latest smoothed wake probability (0..1) for diagnostics (`cli status`).
 */
float t2_neural_wake_last_score(void);

bool t2_neural_wake_is_loaded(void);

/** Settle for a less sure "maybe" (Core still has to agree): right after a conversation. */
void t2_neural_wake_set_eager(bool eager);

/** How sure it was of the best sound that came close to "Franklin" and didn't wake T2, once (0 = none). */
float t2_neural_wake_take_near_miss(void);

#ifdef __cplusplus
}
#endif
