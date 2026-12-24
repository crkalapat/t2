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
    T2_AUDIO_EVT_NEAR_MISS,         /* Something came close to "Franklin": t2_audio_near_miss_pct() */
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

/* A computer using T2 as its USB speaker and microphone (t2_usb_dev.c). Its sound plays under T2's
 * own (turned down while T2 talks or chimes) and never counts as T2 talking: no barge-in, no
 * speaking lights. The microphone gets the same echo-cancelled audio Core hears. */
size_t t2_audio_host_play_push(const int16_t *pcm16, size_t samples);
void t2_audio_host_set_gain(float gain);    /* the computer's volume and mute, 0.0-1.0 */
/* Non-blocking: returns the samples copied (0 until enough is buffered); the caller pads the rest */
size_t t2_audio_host_mic_read(int16_t *dst, size_t samples);
/* Since boot: times the computer's sound ran out mid-stream, and times it piled up and was skipped */
void t2_audio_host_get_stats(uint32_t *dry, uint32_t *trims);
/* Since boot: clean samples the AFE has put out (16 kHz when it keeps up), and mic reads that came
 * up short and were skipped. Also the longest wait between AFE frames since the last call. */
void t2_audio_get_flow(uint32_t *afe_out_samples, uint32_t *feed_short, uint32_t *gap_max_ms);

/* Diagnostics (for `cli mic` / echo-ref calibration) */
void t2_audio_get_meters(t2_audio_meters_t *out);
/* Talk-over checks since boot, how much of T2's own voice leaks into the mic (dB, negative), and how
 * long the last person had been talking when T2 stopped */
void t2_audio_get_talkover(float *leak_db, uint32_t *dips, uint32_t *stops, int *stop_ms);
t2_talk_heard_t t2_audio_get_talk_heard(void);
/* Playback gaps since boot: times voice ran dry mid-reply, their total and longest length */
void t2_audio_get_gap_stats(uint32_t *count, uint32_t *total_ms, uint32_t *max_ms);

int t2_audio_near_miss_pct(void);

#ifdef __cplusplus
}
#endif
