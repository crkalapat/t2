/**
 * @file t2_audio.h
 * @brief Real-time Core-1 audio engine: ES7210 TDM -> ESP-SR 2-mic AEC/NS/VAD
 *        -> instant wake + 1.5 s preroll + local barge-in + DSP playback mixer.
 */

#pragma once

#include "t2_talkover.h"
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include "esp_err.h"
#include "t2_sounds.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef enum {
    T2_AUDIO_EVT_WAKE = 0,          /* Stage-1 wake detected (LEDs already lit!) */
    T2_AUDIO_EVT_BARGE_IN,          /* User spoke over playback (already ducked/stopped) */
    T2_AUDIO_EVT_VAD_START,         /* Clean near-end speech started */
    T2_AUDIO_EVT_VAD_END,           /* Clean near-end speech ended (silence) */
    T2_AUDIO_EVT_REPLY_ENDED,       /* T2 finished (or was stopped) talking: see t2_audio_get_talkover() */
    T2_AUDIO_EVT_WAKE_QUIET,        /* Stage-1 wake from the less certain detector: no lights or
                                     * chime until Core confirms it ("wake_accept") */
} t2_audio_event_t;

typedef struct {
    float mic_right_dbfs;
    float mic_left_dbfs;
    float echo_ref_dbfs;
    float clean_dbfs;
    bool vad_active;
} t2_audio_meters_t;

typedef void (*t2_audio_event_cb_t)(t2_audio_event_t evt, void *ctx);
typedef void (*t2_audio_pcm_cb_t)(const int16_t *pcm16, size_t samples, void *ctx);

esp_err_t t2_audio_init(t2_audio_event_cb_t evt_cb, t2_audio_pcm_cb_t pcm_cb, void *cb_ctx);

/* Stream control (when enabled, clean post-AEC 16 kHz PCM frames are delivered to pcm_cb) */
void t2_audio_set_streaming(bool enable, bool flush_preroll, int preroll_ms);
bool t2_audio_is_streaming(void);
void t2_audio_set_recording(bool enable);
void t2_audio_set_barge_in_voice(bool enable);

/* Playback API (16 kHz mono PCM16, low-latency ring buffer + DSP + pop-free amp gating) */
size_t t2_audio_playback_push(const int16_t *pcm16, size_t samples);
void t2_audio_playback_stop(bool fade_out);
/* Stop, and ignore voice still on its way from Core until it says audio_stop (or 1.5 s pass) */
void t2_audio_playback_cut(void);
void t2_audio_playback_cut_done(void);
void t2_audio_playback_duck(bool ducked);
/* Core heard someone over T2 and wants to listen for a moment: turn down until it says so, 1.5 s at most */
void t2_audio_core_dip(bool on);
bool t2_audio_is_playing(void);     /* Core voice playback only (earcons / tones excluded) */
void t2_audio_set_volume(uint8_t vol_pct);

/* Earcons & bring-up test tone */
void t2_audio_play_sound(t2_sound_id_t id);
void t2_audio_stop_sound(void);
void t2_audio_play_test_tone(float freq_hz, int duration_ms, float amplitude);

/* Diagnostics (for `cli mic` / echo-ref calibration) */
void t2_audio_get_meters(t2_audio_meters_t *out);
/* Talk-over checks since boot, how much of T2's own voice leaks into the mic (dB, negative), and how
 * long the last person had been talking when T2 stopped */
void t2_audio_get_talkover(float *leak_db, uint32_t *dips, uint32_t *stops, int *stop_ms);
t2_talk_heard_t t2_audio_get_talk_heard(void);
/* Playback gaps since boot: times voice ran dry mid-reply, their total and longest length */
void t2_audio_get_gap_stats(uint32_t *count, uint32_t *total_ms, uint32_t *max_ms);

#ifdef __cplusplus
}
#endif
