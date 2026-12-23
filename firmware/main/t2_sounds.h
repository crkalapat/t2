/**
 * @file t2_sounds.h
 * @brief Startup-synthesized bell earcons in PSRAM (ported from Tesseract v1 sounds.py).
 */

#pragma once

#include <stddef.h>
#include <stdint.h>
#include "esp_err.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef enum {
    T2_SOUND_WAKE = 0,      /* E5 -> B5 bright rising chime */
    T2_SOUND_ERROR,         /* A4 -> E4 descending error */
    T2_SOUND_DONE,          /* C5 -> E5 -> G5 completion triad */
    T2_SOUND_TICK,          /* Short crisp C6 volume/button tick */
    T2_SOUND_MUTE_ON,       /* G5 -> C5 mic muted */
    T2_SOUND_MUTE_OFF,      /* C5 -> G5 mic unmuted */
    T2_SOUND_ALARM,         /* 4-pulse A5 alarm burst */
    T2_SOUND_TIMER,         /* D6 -> G6 gentle timer chime */
    T2_SOUND_WIFI_ERROR,    /* Prerecorded Franklin voice: cannot connect to Wi-Fi */
    T2_SOUND_COUNT,
} t2_sound_id_t;

typedef struct {
    int16_t *samples;
    size_t count;
} t2_sound_clip_t;

esp_err_t t2_sounds_init(void);
const t2_sound_clip_t *t2_sounds_get(t2_sound_id_t id);

#ifdef __cplusplus
}
#endif
