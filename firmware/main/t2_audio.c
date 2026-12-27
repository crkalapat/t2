/**
 * @file t2_audio.c
 * @brief Core-1 real-time audio engine with ESP-SR 2-mic + hardware-ref AEC,
 *        instant wake-to-LED notification, 1.5 s preroll, barge-in, and pop-free playback.
 */

#include "t2_audio.h"
#include "t2_ambient.h"
#include "t2_board.h"
#include "t2_codec.h"
#include "t2_dsp.h"
#include "t2_leds.h"
#include "t2_neural_wake.h"
#include "t2_state.h"
#include "t2_talkover.h"
#include "t2_wake.h"

#include <math.h>
#include <string.h>
#include "esp_afe_config.h"
#include "esp_afe_sr_iface.h"
#include "esp_afe_sr_models.h"
#include "esp_heap_caps.h"
#include "esp_log.h"
#include "esp_timer.h"
#include "freertos/FreeRTOS.h"
#include "freertos/semphr.h"
#include "freertos/stream_buffer.h"
#include "freertos/task.h"
#include "model_path.h"

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

static const char *TAG = "t2_audio";

/* 1.5 seconds of clean 16 kHz mono preroll in PSRAM */
#define PREROLL_SAMPLES         (T2_AUDIO_SAMPLE_RATE * 3 / 2)
/* Playback ring buffer in PSRAM; playback drains in 16 ms frames.
 * Core forwards TTS / realtime audio as fast as the provider produces it (no pacing), so the
 * device must be able to absorb a whole reply: 45 s = 1.44 MB of PSRAM. Overflow is dropped. */
#define PLAY_RING_SAMPLES       (T2_AUDIO_SAMPLE_RATE * 45)
#define VOICE_HOLD_US           300000LL /* Voice counts as "playing" until 300 ms after the last sample */
#define PLAY_FRAME_SAMPLES      256     /* 16 ms @ 16 kHz */
/* Jitter buffer: voice from Core arrives in bursts, and over the internet a burst can be late.
 * Hold this much before starting a reply (and before resuming after the ring ran dry) so a
 * late burst doesn't chop a word; play anyway once the first sample has waited PREBUF_MAX_WAIT. */
#define PREBUF_SAMPLES          (T2_AUDIO_SAMPLE_RATE * 320 / 1000)
#define PREBUF_MAX_WAIT_US      450000LL
/* 160 ms wasn't enough: the voice model sends a reply at about the speed it's spoken, and in its first second
 * falls up to 70 ms behind before any network or USB delay. T2 ran dry about once a reply (2026-12-24). */
#define VOICE_FADE_SAMPLES      64      /* 4 ms fade at every start, stop and gap edge */
#define GAP_WINDOW_US           1500000LL /* Ring ran dry and refilled within this = a gap mid-reply */
#define CUT_US                  1500000LL
#define REPLY_MIN_US            1000000LL /* Report on replies at least this long */

static t2_audio_event_cb_t s_evt_cb = NULL;
static t2_audio_pcm_cb_t s_pcm_cb = NULL;
static void *s_cb_ctx = NULL;

/* ESP-SR AFE handles */
static srmodel_list_t *s_models = NULL;
static const esp_afe_sr_iface_t *s_afe = NULL;
static esp_afe_sr_data_t *s_afe_data = NULL;
static int s_afe_feed_chunk = 512;

/* Preroll circular buffer (clean post-AEC mono PCM16) */
static int16_t *s_preroll_buf = NULL;
static size_t s_preroll_wr = 0;
static size_t s_preroll_filled = 0;
static SemaphoreHandle_t s_preroll_lock = NULL;

/* Streaming & barge-in flags */
static volatile bool s_streaming = false;
static volatile bool s_recording = false;
static volatile bool s_barge_in_voice = true;
#define EAGER_US    (20 * 1000000LL)        /* Listen harder for "Franklin" this long after a conversation */
static volatile int s_near_miss_pct = 0;
static volatile bool s_flush_requested = false;
static volatile int s_flush_ms = 1200;

/* Playback ring buffer + earcon overlay */
static int16_t *s_play_ring = NULL;
static volatile size_t s_play_rd = 0;
static volatile size_t s_play_wr = 0;
static volatile bool s_play_fade_stop = false;
static volatile bool s_playing = false;          /* Anything audible (voice, earcon or tone) */
static volatile int64_t s_last_voice_us = 0;     /* Last time a voice sample left the ring */
static volatile int64_t s_voice_started_us = 0;  /* Start of the current voice burst (barge-in settle) */
static SemaphoreHandle_t s_play_lock = NULL;

/* Playback gap stats (ring ran dry mid-reply), shown by `status` and logged per gap */
static volatile uint32_t s_gap_count = 0;
static volatile uint32_t s_gap_ms_total = 0;
static volatile uint32_t s_gap_ms_max = 0;

/* Active earcon & test tone overlay */
static const int16_t *s_earcon_ptr = NULL;
static size_t s_earcon_len = 0;
static size_t s_earcon_pos = 0;
static portMUX_TYPE s_earcon_mux = portMUX_INITIALIZER_UNLOCKED;

static volatile bool s_tone_active = false;
static volatile float s_tone_freq = 1000.0f;
static volatile float s_tone_amp = 0.3f;
static volatile int s_tone_rem_samples = 0;
static float s_tone_phase = 0.0f;

static t2_playback_dsp_t s_dsp;
/* T2 turns itself down for a wake being checked (main task) or a possible talk-over (audio task) */
static volatile bool s_wake_dip = false;
static volatile bool s_talk_dip = false;
static volatile int64_t s_core_dip_until_us = 0;    /* Core heard someone and is checking ("duck") */
#define CORE_DIP_MAX_US 1500000LL
static volatile int64_t s_cut_until_us = 0;
static t2_talkover_t s_talkover;
#define TALK_OVER_VAD_DB    -68.0f
/* Louder than this the speaker distorts, and T2's echo is as loud as a person: in one morning's use at 80% it
 * turned itself down 14 times, never for a person (2026-12-24). So it doesn't try: its name or Action stops
 * it there. Core draws the line at the same volume (OVER_MAX_VOLUME). */
#define TALK_OVER_MAX_VOL   65
static volatile int s_talkover_ms = 0;
static t2_audio_meters_t s_meters = { -96.0f, -96.0f, -96.0f, -96.0f, false };

/* A computer using T2 as its USB speaker and microphone. USB delivers 1 ms packets and the AFE
 * 32 ms frames, so each direction buffers a little before it starts, and trims itself when the
 * two clocks drift apart. */
#define HOST_RING_BYTES         (T2_AUDIO_SAMPLE_RATE * 2)              /* 1 s each way */
/* Start after 160 ms, as Core's voice does: when playback starts, the I2S DMA (6 x 16 ms) swallows
 * 96 ms at once, and with 80 ms buffered the start of every sound ran dry */
#define HOST_PLAY_PREBUF        (T2_AUDIO_SAMPLE_RATE * 160 / 1000)
#define HOST_PLAY_MAX           (T2_AUDIO_SAMPLE_RATE * 400 / 1000)     /* trim back above 400 ms */
/* Two AFE frames. While T2 plays speech from the computer, the AFE falls behind and drops about 7% of
 * its output (14.9k samples/s, measured 2026-12-24; room speech and test tones don't do it), so the
 * microphone stream gets gaps then. A deeper buffer only adds latency: the audio is gone. */
#define HOST_MIC_PREBUF         (T2_AUDIO_SAMPLE_RATE * 64 / 1000)
#define HOST_MIC_MAX            (T2_AUDIO_SAMPLE_RATE * 160 / 1000)
#define HOST_MIC_IDLE_US        300000LL    /* the computer stopped recording */
#define HOST_DUCK               0.25f       /* the computer's sound while T2 talks or chimes */
static StreamBufferHandle_t s_host_play = NULL;
static StreamBufferHandle_t s_host_mic = NULL;
static volatile float s_host_gain = 1.0f;
static volatile int64_t s_host_mic_read_us = 0;
static volatile bool s_host_mic_primed = false;
static volatile uint32_t s_host_dry = 0;    /* the computer's sound ran out mid-stream */
static volatile uint32_t s_host_trims = 0;  /* skipped ahead because it piled up */
static volatile uint32_t s_afe_out_samples = 0; /* clean samples out of the AFE since boot */
static volatile uint32_t s_feed_short = 0;      /* mic reads that came up short (not fed to the AFE) */
static volatile uint32_t s_afe_gap_max_ms = 0;  /* longest wait between AFE frames since last asked */

static float rms_to_dbfs(float sum_sq, size_t n)
{
    if (n == 0) return -96.0f;
    float rms = sqrtf(sum_sq / (float)n);
    if (rms < 1e-5f) return -96.0f;
    return 20.0f * log10f(rms);
}

/* True while Core-sent voice is playing (earcons and test tones do NOT count, so the wake chime
 * can never trigger a voice barge-in or make a fresh wake look like an interruption). */
static bool voice_is_playing(void)
{
    int64_t last = s_last_voice_us;
    if (last != 0 && (esp_timer_get_time() - last) < VOICE_HOLD_US) return true;
    return s_play_ring && (s_play_wr != s_play_rd);
}

static void apply_dip(void)
{
    t2_dsp_set_duck(&s_dsp, s_wake_dip || s_talk_dip || s_core_dip_until_us != 0);
}

static void preroll_push(const int16_t *pcm, size_t n)
{
    if (!s_preroll_buf || n == 0) return;
    xSemaphoreTake(s_preroll_lock, portMAX_DELAY);
    for (size_t i = 0; i < n; i++) {
        s_preroll_buf[s_preroll_wr] = pcm[i];
        s_preroll_wr = (s_preroll_wr + 1) % PREROLL_SAMPLES;
        if (s_preroll_filled < PREROLL_SAMPLES) {
            s_preroll_filled++;
        }
    }
    xSemaphoreGive(s_preroll_lock);
}

static void preroll_flush_to_callback(int ms)
{
    if (!s_preroll_buf || !s_pcm_cb || ms <= 0) return;
    size_t want = (size_t)ms * (T2_AUDIO_SAMPLE_RATE / 1000);
    if (want > PREROLL_SAMPLES) want = PREROLL_SAMPLES;

    int16_t chunk[320]; /* 20 ms chunks */
    xSemaphoreTake(s_preroll_lock, portMAX_DELAY);
    if (want > s_preroll_filled) want = s_preroll_filled;
    size_t start = (s_preroll_wr + PREROLL_SAMPLES - want) % PREROLL_SAMPLES;
    size_t sent = 0;
    while (sent < want) {
        size_t n = want - sent;
        if (n > 320) n = 320;
        for (size_t i = 0; i < n; i++) {
            chunk[i] = s_preroll_buf[(start + sent + i) % PREROLL_SAMPLES];
        }
        xSemaphoreGive(s_preroll_lock);
        s_pcm_cb(chunk, n, s_cb_ctx);
        xSemaphoreTake(s_preroll_lock, portMAX_DELAY);
        sent += n;
    }
    xSemaphoreGive(s_preroll_lock);
}

/* ============================================================================
 * Task 1: ES7210 TDM Capture -> ESP-SR AFE Feed (Core 1)
 * ============================================================================ */
static void audio_feed_task(void *arg)
{
    (void)arg;
    const size_t chunk = (size_t)s_afe_feed_chunk;
    /* PSRAM: these are only copied into from I2S DMA and out of to the AFE, and Wi-Fi needs
     * the internal RAM (it failed to start with these 14 KB in internal RAM). */
    int16_t *tdm_buf = heap_caps_malloc(chunk * T2_TDM_SLOTS * sizeof(int16_t), MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT);
    int16_t *afe_in  = heap_caps_malloc(chunk * 3 * sizeof(int16_t), MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT);

    if (!tdm_buf || !afe_in) {
        ESP_LOGE(TAG, "Failed to allocate audio feed buffers");
        vTaskDelete(NULL);
        return;
    }

    while (true) {
        if (!t2_codec_is_ready()) {
            vTaskDelay(pdMS_TO_TICKS(50));
            continue;
        }

        size_t got = 0;
        esp_err_t err = t2_codec_read_tdm(tdm_buf, chunk, &got, 100);
        if (err != ESP_OK || got < chunk) {
            s_feed_short++;
            continue; /* AFE feed() always consumes exactly `chunk` frames: never feed stale data */
        }

        t2_status_t st;
        t2_status_get(&st);
        const bool hw_muted = st.muted;

        float sq_r = 0.0f, sq_l = 0.0f, sq_ref = 0.0f;

        /* Repack 4-slot ES7210 TDM [R, EchoRef, L, Unused] -> 3-ch AFE "MMR" [MicL, MicR, Ref] */
        for (size_t i = 0; i < got; i++) {
            int16_t r   = tdm_buf[i * 4 + T2_TDM_SLOT_MIC_RIGHT];
            int16_t l   = tdm_buf[i * 4 + T2_TDM_SLOT_MIC_LEFT];
            int16_t ref = tdm_buf[i * 4 + T2_TDM_SLOT_ECHO_REF];

            float fr = (float)r / 32768.0f;
            float fl = (float)l / 32768.0f;
            float fe = (float)ref / 32768.0f;
            sq_r   += fr * fr;
            sq_l   += fl * fl;
            sq_ref += fe * fe;

            if (hw_muted) {
                r = 0;
                l = 0;
            }
            afe_in[i * 3 + 0] = l;
            afe_in[i * 3 + 1] = r;
            afe_in[i * 3 + 2] = ref;
        }

        s_meters.mic_right_dbfs = rms_to_dbfs(sq_r, got);
        s_meters.mic_left_dbfs  = rms_to_dbfs(sq_l, got);
        s_meters.echo_ref_dbfs  = rms_to_dbfs(sq_ref, got);

        if (s_afe && s_afe_data) {
            s_afe->feed(s_afe_data, afe_in);
        } else {
            /* Fallback without AFE: extract left mic directly */
            int16_t mono[512];
            size_t n = (got > 512) ? 512 : got;
            for (size_t i = 0; i < n; i++) mono[i] = afe_in[i * 3 + 0];
            preroll_push(mono, n);
            if (s_streaming && s_pcm_cb) {
                s_pcm_cb(mono, n, s_cb_ctx);
            }
        }
    }
}

/* ============================================================================
 * Task 2: ESP-SR AFE Fetch -> Instant Wake, Barge-In, VAD & PCM Stream (Core 1)
 * ============================================================================ */
static void audio_fetch_task(void *arg)
{
    (void)arg;
    bool prev_vad = false;
    bool rec_state = false;
    int64_t reply_start_us = 0;
    int64_t last_wake_us = 0;

    while (true) {
        if (!s_afe || !s_afe_data) {
            vTaskDelay(pdMS_TO_TICKS(50));
            continue;
        }

        afe_fetch_result_t *res = s_afe->fetch(s_afe_data);
        if (!res || res->ret_value == ESP_FAIL || !res->data || res->data_size <= 0) {
            continue;
        }

        const int16_t *pcm = res->data;
        const size_t samples = (size_t)(res->data_size / sizeof(int16_t));
        s_afe_out_samples += samples;
        {
            static int64_t last_frame_us = 0;
            const int64_t frame_us = esp_timer_get_time();
            if (last_frame_us != 0) {
                uint32_t gap_ms = (uint32_t)((frame_us - last_frame_us) / 1000);
                if (gap_ms > s_afe_gap_max_ms) s_afe_gap_max_ms = gap_ms;
            }
            last_frame_us = frame_us;
        }
        const int64_t now_us = esp_timer_get_time();

        /* Update clean speech meter & reactive mic level for LED ring */
        float norm_rms = t2_dsp_pcm16_rms(pcm, samples);
        float sum_sq = 0.0f;
        for (size_t i = 0; i < samples; i++) {
            float x = (float)pcm[i] / 32768.0f;
            sum_sq += x * x;
        }
        s_meters.clean_dbfs = rms_to_dbfs(sum_sq, samples);
        s_meters.vad_active = (res->vad_state == VAD_SPEECH);

        t2_status_t st;
        t2_status_get(&st);
        t2_status_set_levels(st.muted ? 0.0f : norm_rms, st.spk_rms);

        /* Flush preroll when streaming turns on, before this frame joins the buffer: step 4
         * streams this frame, so flushing after the push would send it twice. Skip it if the
         * uplink was switched off again (stop, mute) before this frame came round. */
        if (s_flush_requested) {
            s_flush_requested = false;
            if (s_streaming && !st.muted) {
                preroll_flush_to_callback(s_flush_ms);
            }
        }

        /* Always keep 1.5 s clean post-AEC preroll rolling */
        preroll_push(pcm, samples);

        /* A computer recording from T2 over USB gets the same clean audio (silence when muted:
         * the feed task already zeroed the mics) */
        if (s_host_mic) {
            if (s_host_mic_read_us != 0 && now_us - s_host_mic_read_us < HOST_MIC_IDLE_US) {
                size_t bytes = samples * sizeof(int16_t);
                if (xStreamBufferSpacesAvailable(s_host_mic) >= bytes) {
                    xStreamBufferSend(s_host_mic, pcm, bytes, 0);
                }
            } else if (xStreamBufferBytesAvailable(s_host_mic) > 0) {
                xStreamBufferReset(s_host_mic);     /* stale: the next recording starts fresh */
                s_host_mic_primed = false;
            }
        }

        const bool recording = s_recording;
        if (recording != rec_state) {
            rec_state = recording;
            t2_wake_reset();
        }

        /* 1. Stage-1 Wake detection (ignored while hardware-muted, 800 ms debounce) */
        const bool voice_playing = voice_is_playing();
        if (res->wakeup_state == WAKENET_DETECTED) {
            /* WakeNet only runs so the 2-mic BSS can pick its output channel. Its word is "Hi ESP",
             * not "Franklin", so it must never start a turn. */
            ESP_LOGD(TAG, "WakeNet channel select (ignored as wake)");
        }
        {
            static int64_t live_us = -EAGER_US;
            if (st.live_active) live_us = now_us;
            t2_wake_set_eager(!st.live_active && now_us - live_us < EAGER_US);
            const float near = t2_neural_wake_take_near_miss();
            if (near > 0.0f && !recording && !st.muted && !st.live_active && !voice_playing && s_evt_cb) {
                s_near_miss_pct = (int)(near * 100.0f);
                s_evt_cb(T2_AUDIO_EVT_NEAR_MISS, s_cb_ctx);
            }
        }
        if (!recording && !st.muted && (now_us - last_wake_us > 800000)) {
            t2_wake_result_t wr = t2_wake_feed(pcm, samples, res->vad_state == VAD_SPEECH, voice_playing);
            bool wake_hit = (wr != T2_WAKE_NONE);

            if (wake_hit && st.live_active && !voice_playing && wr != T2_WAKE_NEURAL) {
                /* Mid-conversation the model hears everything anyway: a maybe adds nothing */
            } else if (wake_hit && (wr != T2_WAKE_NEURAL || voice_playing || st.live_active)) {
                /* MultiNet and a "maybe" also fire on "frankly", "Frank": stay dark and silent until
                 * Core's Stage-2 agrees. While T2 talks even a sure one is checked first, because its
                 * own voice can sound like the name: turn down now, stop once Core agrees. Not for a
                 * "maybe", which is usually T2 itself: a dip for each made it sound choppy.
                 * Mid-conversation the lights are on already, and flashing them for "manufacturer
                 * enclosure" only looked like T2 had stopped listening. */
                last_wake_us = now_us;
                if (voice_playing && wr == T2_WAKE_NEURAL && st.volume_pct <= TALK_OVER_MAX_VOL) {
                    s_wake_dip = true;
                    apply_dip();
                }
                if (s_evt_cb) {
                    s_evt_cb(T2_AUDIO_EVT_WAKE_QUIET, s_cb_ctx);
                }
            } else if (wake_hit) {
                last_wake_us = now_us;
                /* FAST PATH: light the 15-LED ring IMMEDIATELY (< 5 ms!) before any network hop,
                 * but only with a Core to answer: offline wakes stay dark */
                if (st.core_connected) {
                    t2_leds_trigger_wake_instant();
                }
                if (s_evt_cb) {
                    s_evt_cb(T2_AUDIO_EVT_WAKE, s_cb_ctx);
                }
            }
        }

        if (s_core_dip_until_us != 0 && now_us > s_core_dip_until_us) {
            t2_audio_core_dip(false);       /* Core never answered */
        }

        /* 2. Someone talking over T2 (see t2_talkover.h). Only a conversation stops for that: chatter
         * mustn't cut off a reminder, so there it only turns down and listens for its name. */
        if (!recording && voice_playing && !st.muted) {
            if (reply_start_us == 0) {
                reply_start_us = now_us;
                t2_talkover_reset(&s_talkover);
                /* Someone 5 ft away averages under the detector's usual -60 dBFS floor */
                s_afe->set_vad_energy_threshold(s_afe_data, TALK_OVER_VAD_DB);
            }
            t2_talk_action_t act = !s_barge_in_voice ? T2_TALK_NONE
                : s_core_dip_until_us != 0 ? T2_TALK_NONE    /* Core is on it */
                : t2_talkover_step(&s_talkover, s_meters.clean_dbfs, s_meters.echo_ref_dbfs,
                                   /* "no voice" when loud: it keeps learning the echo, but never dips */
                                   res->vad_state == VAD_SPEECH && st.volume_pct <= TALK_OVER_MAX_VOL, (int)(samples * 1000 / T2_AUDIO_SAMPLE_RATE),
                                   st.live_active, now_us / 1000);
            if (act == T2_TALK_DIP || act == T2_TALK_RESUME) {
                s_talk_dip = act == T2_TALK_DIP;
                apply_dip();
            } else if (act == T2_TALK_STOP) {
                s_talkover_ms = (int)(now_us / 1000 - s_talkover.suspect_since_ms);
                t2_audio_playback_cut();
                if (s_evt_cb) {
                    s_evt_cb(T2_AUDIO_EVT_BARGE_IN, s_cb_ctx);
                }
            }
        } else if (reply_start_us != 0) {
            const bool long_enough = now_us - reply_start_us >= REPLY_MIN_US;
            reply_start_us = 0;
            s_afe->set_vad_energy_threshold(s_afe_data, AFE_VAD_ENERGY_THRESHOLD_DEFAULT);
            if (s_talk_dip) {
                s_talk_dip = false;
                apply_dip();
            }
            if (long_enough && s_evt_cb) {
                s_evt_cb(T2_AUDIO_EVT_REPLY_ENDED, s_cb_ctx);
            }
        } else if (!st.live_active && !st.muted) {
            t2_talkover_room(&s_talkover, s_meters.clean_dbfs, (int)(samples * 1000 / T2_AUDIO_SAMPLE_RATE));
        }

        /* 3. VAD edge events (for classic mode end-of-speech & live standby reopen) */
        bool cur_vad = (res->vad_state == VAD_SPEECH) && !st.muted;
        if (recording) {
            prev_vad = cur_vad;
        } else if (cur_vad != prev_vad) {
            prev_vad = cur_vad;
            if (s_evt_cb) {
                s_evt_cb(cur_vad ? T2_AUDIO_EVT_VAD_START : T2_AUDIO_EVT_VAD_END, s_cb_ctx);
            }
        }

        /* 4. Stream clean post-AEC audio to Core while active */
        if (s_streaming && s_pcm_cb && !st.muted) {
            s_pcm_cb(pcm, samples, s_cb_ctx);
        }
    }
}

/* ============================================================================
 * Task 3: Playback Mixer + DSP (200 Hz HPF + Limiter) + Pop-Free Amp Gate (Core 1)
 * ============================================================================ */
static void audio_play_task(void *arg)
{
    (void)arg;
    int16_t frame[PLAY_FRAME_SAMPLES];
    int64_t last_active_us = 0;
    bool fade_in_next = true;
    bool voice_primed = false;     /* Jitter buffer filled: voice is flowing */
    bool voice_fade_in = false;    /* Next voice frame starts from silence */
    int64_t prebuf_since_us = 0;   /* When the unprimed ring first held voice */
    int64_t dry_since_us = 0;      /* When the ring ran dry while voice was flowing (0 = not dry) */
    static int16_t host_frame[PLAY_FRAME_SAMPLES];  /* static: keeps the 4 KB stack as it was */
    bool host_primed = false;      /* The computer's sound has buffered enough to play */
    bool host_fade_in = false;
    float host_duck = 1.0f;
    int host_quiet_frames = 1000;  /* Frames of digital silence from the computer in a row */

    while (true) {
        if (!t2_codec_is_ready()) {
            vTaskDelay(pdMS_TO_TICKS(50));
            continue;
        }

        bool has_audio = false;
        memset(frame, 0, sizeof(frame));
        int64_t now_us = esp_timer_get_time();

        /* 1. Pull voice PCM from ring buffer */
        xSemaphoreTake(s_play_lock, portMAX_DELAY);
        size_t avail = (s_play_wr + PLAY_RING_SAMPLES - s_play_rd) % PLAY_RING_SAMPLES;
        if (voice_primed && avail == 0) {
            voice_primed = false; /* Emptied by an instant stop: rebuffer the next reply */
        }
        if (!voice_primed) {
            if (avail == 0) {
                prebuf_since_us = 0;
            } else {
                if (prebuf_since_us == 0) prebuf_since_us = now_us;
                if (avail >= PREBUF_SAMPLES || (now_us - prebuf_since_us) >= PREBUF_MAX_WAIT_US) {
                    voice_primed = true;
                    voice_fade_in = true;
                    prebuf_since_us = 0;
                    if (dry_since_us != 0) {
                        int64_t gap_us = now_us - dry_since_us;
                        if (gap_us < GAP_WINDOW_US) {
                            uint32_t gap_ms = (uint32_t)(gap_us / 1000);
                            s_gap_count++;
                            s_gap_ms_total += gap_ms;
                            if (gap_ms > s_gap_ms_max) s_gap_ms_max = gap_ms;
                            ESP_LOGW(TAG, "Playback gap: voice ran dry for %lu ms mid-reply (gaps so far: %lu)",
                                     (unsigned long)gap_ms, (unsigned long)s_gap_count);
                        }
                        dry_since_us = 0;
                    }
                }
            }
        }
        size_t take = 0;
        if (voice_primed) {
            take = (avail > PLAY_FRAME_SAMPLES) ? PLAY_FRAME_SAMPLES : avail;
        }
        if (take > 0) {
            has_audio = true;
            if (s_last_voice_us == 0 || (now_us - s_last_voice_us) > VOICE_HOLD_US) {
                s_voice_started_us = now_us;
            }
            s_last_voice_us = now_us;
            for (size_t i = 0; i < take; i++) {
                frame[i] = s_play_ring[s_play_rd];
                s_play_rd = (s_play_rd + 1) % PLAY_RING_SAMPLES;
            }
            if (voice_fade_in) {
                voice_fade_in = false;
                size_t n = (take < VOICE_FADE_SAMPLES) ? take : VOICE_FADE_SAMPLES;
                for (size_t i = 0; i < n; i++) {
                    frame[i] = (int16_t)(frame[i] * ((float)i / (float)n));
                }
            }
            if (take == avail) {
                /* Ring is now dry: fade the tail so the cut (end of reply or a late burst) is a
                 * soft stop instead of a click, then rebuffer before playing again. */
                size_t n = (take < VOICE_FADE_SAMPLES) ? take : VOICE_FADE_SAMPLES;
                for (size_t i = 0; i < n; i++) {
                    frame[take - n + i] = (int16_t)(frame[take - n + i] * (1.0f - (float)(i + 1) / (float)n));
                }
                voice_primed = false;
                dry_since_us = now_us;
            }
        }
        if (s_play_fade_stop) {
            s_play_fade_stop = false;
            s_play_rd = s_play_wr;
            s_last_voice_us = 0;
            voice_primed = false;
            prebuf_since_us = 0;
            dry_since_us = 0; /* A deliberate stop, not a gap */
            /* 4 ms linear fade-out prevents any click on mid-sentence interrupt */
            size_t fade_n = (take > 64) ? 64 : take;
            for (size_t i = 0; i < fade_n; i++) {
                float k = 1.0f - (float)i / (float)fade_n;
                frame[i] = (int16_t)(frame[i] * k);
            }
            for (size_t i = fade_n; i < PLAY_FRAME_SAMPLES; i++) {
                frame[i] = 0;
            }
        }
        xSemaphoreGive(s_play_lock);

        /* 2. Mix earcon if active (snapshot under the spinlock: play_sound() may swap clips) */
        taskENTER_CRITICAL(&s_earcon_mux);
        const int16_t *ec_ptr = s_earcon_ptr;
        size_t ec_len = s_earcon_len;
        size_t ec_pos = s_earcon_pos;
        taskEXIT_CRITICAL(&s_earcon_mux);
        if (ec_ptr && ec_pos < ec_len) {
            has_audio = true;
            for (size_t i = 0; i < PLAY_FRAME_SAMPLES && ec_pos < ec_len; i++) {
                int32_t mixed = (int32_t)frame[i] + (int32_t)ec_ptr[ec_pos++];
                if (mixed > 32767) mixed = 32767;
                if (mixed < -32768) mixed = -32768;
                frame[i] = (int16_t)mixed;
            }
            taskENTER_CRITICAL(&s_earcon_mux);
            if (s_earcon_ptr == ec_ptr) { /* not replaced meanwhile */
                s_earcon_pos = ec_pos;
                if (ec_pos >= ec_len) s_earcon_ptr = NULL;
            }
            taskEXIT_CRITICAL(&s_earcon_mux);
        }

        /* 3. Mix bring-up test tone if active */
        if (s_tone_active && s_tone_rem_samples > 0) {
            has_audio = true;
            const float step = 2.0f * (float)M_PI * s_tone_freq / (float)T2_AUDIO_SAMPLE_RATE;
            for (size_t i = 0; i < PLAY_FRAME_SAMPLES && s_tone_rem_samples > 0; i++) {
                /* 5 ms fade-out so the tone doesn't click when it stops mid-cycle */
                float fade = (s_tone_rem_samples < 80) ? (float)s_tone_rem_samples / 80.0f : 1.0f;
                int16_t s = (int16_t)(sinf(s_tone_phase) * s_tone_amp * fade * 32767.0f);
                s_tone_phase += step;
                if (s_tone_phase > 2.0f * (float)M_PI) s_tone_phase -= 2.0f * (float)M_PI;
                int32_t mixed = (int32_t)frame[i] + s;
                if (mixed > 32767) mixed = 32767;
                if (mixed < -32768) mixed = -32768;
                frame[i] = (int16_t)mixed;
                s_tone_rem_samples--;
            }
            if (s_tone_rem_samples <= 0) {
                s_tone_active = false;
            }
        }

        /* 4. Mix a computer's sound (T2 as its USB speaker) under T2's own, turned down while T2
         * talks or chimes. It's not T2's voice: it doesn't make T2 "playing" (barge-in, speaking
         * lights), only keeps the amp on. */
        const bool own_audio = has_audio;
        if (s_host_play) {
            size_t avail = xStreamBufferBytesAvailable(s_host_play) / sizeof(int16_t);
            if (avail > HOST_PLAY_MAX) {
                /* The computer's clock runs a little fast: skip back to the target depth */
                size_t drop = (avail - HOST_PLAY_PREBUF) * sizeof(int16_t);
                while (drop > 0) {
                    size_t n = (drop > sizeof(host_frame)) ? sizeof(host_frame) : drop;
                    xStreamBufferReceive(s_host_play, host_frame, n, 0);
                    drop -= n;
                }
                avail = HOST_PLAY_PREBUF;
                s_host_trims++;
            }
            if (!host_primed && avail >= HOST_PLAY_PREBUF) {
                host_primed = true;
                host_fade_in = true;
            }
            if (host_primed) {
                size_t n = xStreamBufferReceive(s_host_play, host_frame, sizeof(host_frame), 0) / sizeof(int16_t);
                const bool dry = n < PLAY_FRAME_SAMPLES;
                if (dry) {
                    host_primed = false;        /* ran dry: rebuffer before playing on */
                    if (host_quiet_frames == 0) s_host_dry++;   /* mid-sound, not the end of one */
                }
                const float duck_to = own_audio ? HOST_DUCK : 1.0f;
                const float gain = s_host_gain;
                /* An app holding T2 open streams digital silence: that mustn't keep the amp on */
                bool audible = false;
                for (size_t i = 0; i < n; i++) {
                    if (host_frame[i] > 8 || host_frame[i] < -8) {
                        audible = true;
                        break;
                    }
                }
                if (audible) host_quiet_frames = 0;
                else if (host_quiet_frames < 1000) host_quiet_frames++;
                for (size_t i = 0; i < n; i++) {
                    /* ramp the duck across the frame so it doesn't click */
                    float duck = host_duck + (duck_to - host_duck) * ((float)(i + 1) / (float)n);
                    float k = gain * duck;
                    if (host_fade_in && i < VOICE_FADE_SAMPLES) k *= (float)i / (float)VOICE_FADE_SAMPLES;
                    if (dry && n - i <= VOICE_FADE_SAMPLES) k *= (float)(n - i - 1) / (float)VOICE_FADE_SAMPLES;
                    int32_t mixed = (int32_t)frame[i] + (int32_t)((float)host_frame[i] * k);
                    if (mixed > 32767) mixed = 32767;
                    if (mixed < -32768) mixed = -32768;
                    frame[i] = (int16_t)mixed;
                }
                if (n > 0) {
                    host_duck = duck_to;
                    host_fade_in = false;
                    /* ~1 s of silence before the amp may idle, so pauses between sounds stay seamless */
                    if (host_quiet_frames < 60) has_audio = true;
                }
            }
        }

        /* 5. Sleep sounds, under everything. Like the computer's sound they aren't T2 talking. Turned down while
         * someone talks with T2, so it hears them, and while something rings. */
        t2_status_t scene;
        t2_status_get(&scene);
        const bool ambient = t2_ambient_mix(frame, PLAY_FRAME_SAMPLES,
                                            own_audio || s_streaming || scene.live_active ||
                                            scene.state == T2_STATE_LISTENING || scene.state == T2_STATE_SPEAKING ||
                                            scene.state == T2_STATE_ALARM);
        if (ambient) has_audio = true;

        if (has_audio) {
            s_playing = own_audio;
            last_active_us = now_us;

            /* Pop-free amp wake: enable PAM8302A just before sending non-silent audio */
            if (!t2_codec_amp_is_enabled()) {
                t2_dsp_reset(&s_dsp);
                t2_codec_amp_enable(true);
                fade_in_next = true;
            }

            if (fade_in_next) {
                fade_in_next = false;
                for (size_t i = 0; i < 64; i++) {
                    frame[i] = (int16_t)(frame[i] * ((float)i / 64.0f));
                }
            }

            const bool host_heard = host_primed && host_quiet_frames < 60;
            const bool only_voice = voice_is_playing() && !ec_ptr && !s_tone_active && !host_heard && !ambient;
            t2_dsp_set_ceiling(&s_dsp, only_voice ? T2_DSP_CEILING_VOICE : T2_DSP_CEILING_OTHER);
            float spk_rms = t2_dsp_process_pcm16(&s_dsp, frame, PLAY_FRAME_SAMPLES);
            t2_status_t st;
            t2_status_get(&st);
            t2_status_set_levels(st.mic_rms, own_audio ? spk_rms : 0.0f);   /* lights follow T2's voice only */
            t2_codec_write_mono(frame, PLAY_FRAME_SAMPLES, 50);
        } else {
            if (s_playing) {
                s_playing = false;
                t2_status_t st;
                t2_status_get(&st);
                t2_status_set_levels(st.mic_rms, 0.0f);
            }

            /* Keep sending digital silence, then shut down the PAM8302A after T2_AMP_IDLE_HOLD_MS */
            if (t2_codec_amp_is_enabled()) {
                t2_codec_write_mono(frame, PLAY_FRAME_SAMPLES, 50);
                if ((now_us - last_active_us) > (T2_AMP_IDLE_HOLD_MS * 1000LL)) {
                    t2_codec_amp_enable(false);
                }
            } else {
                vTaskDelay(pdMS_TO_TICKS(10));
            }
        }
    }
}

esp_err_t t2_audio_init(t2_audio_event_cb_t evt_cb, t2_audio_pcm_cb_t pcm_cb, void *cb_ctx)
{
    s_evt_cb = evt_cb;
    s_pcm_cb = pcm_cb;
    s_cb_ctx = cb_ctx;

    s_preroll_lock = xSemaphoreCreateMutex();
    s_play_lock    = xSemaphoreCreateMutex();
    if (!s_preroll_lock || !s_play_lock) return ESP_ERR_NO_MEM;

    s_preroll_buf = heap_caps_calloc(PREROLL_SAMPLES, sizeof(int16_t), MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT);
    s_play_ring   = heap_caps_calloc(PLAY_RING_SAMPLES, sizeof(int16_t), MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT);
    if (!s_preroll_buf || !s_play_ring) return ESP_ERR_NO_MEM;
    /* Only a computer using T2 as its USB speaker and microphone fills these */
    s_host_play = xStreamBufferCreateWithCaps(HOST_RING_BYTES, 1, MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT);
    s_host_mic  = xStreamBufferCreateWithCaps(HOST_RING_BYTES, 1, MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT);
    if (!s_host_play || !s_host_mic) return ESP_ERR_NO_MEM;

    t2_dsp_init(&s_dsp, T2_AUDIO_SAMPLE_RATE, 200.0f);
    t2_talkover_init(&s_talkover);
    t2_status_t st;
    t2_status_get(&st);
    t2_dsp_set_volume_pct(&s_dsp, st.volume_pct);

    /* Load ESP-SR models from flash partition ("model") */
    s_models = esp_srmodel_init("model");
    if (s_models) {
        afe_config_t *afe_cfg = afe_config_init("MMR", s_models, AFE_TYPE_SR, AFE_MODE_HIGH_PERF);
        if (afe_cfg) {
            afe_cfg->aec_init = true;
            /* Low-cost AEC: the high-performance one helped push the audio core past 100% during
             * long speech (dropped audio, idle-task watchdog). T2's own voice is ducked and
             * Core's barge-in check covers the rest. */
            afe_cfg->aec_mode = AEC_MODE_SR_LOW_COST;
            afe_cfg->se_init = true;
            /* No noise suppression: it adds load to the audio core (which ran out of time
             * during long speech) and the wake detectors and Core's models want the plain signal */
            afe_cfg->ns_init = false;
            afe_cfg->vad_init = true;
            afe_cfg->vad_mode = VAD_MODE_3;
            afe_cfg->wakenet_init = true;
            afe_cfg->wakenet_mode = DET_MODE_90;
            afe_cfg->afe_perferred_core = 1;
            afe_cfg->afe_perferred_priority = 6;
            afe_cfg->memory_alloc_mode = AFE_MEMORY_ALLOC_MORE_PSRAM;

            afe_config_print(afe_cfg);
            s_afe = esp_afe_handle_from_config(afe_cfg);
            if (s_afe) {
                s_afe_data = s_afe->create_from_config(afe_cfg);
                if (s_afe_data) {
                    s_afe_feed_chunk = s_afe->get_feed_chunksize(s_afe_data);
                    ESP_LOGI(TAG, "ESP-SR AFE (MMR: 2-mic + hardware echo ref) ready, feed_chunk=%d",
                             s_afe_feed_chunk);
                }
            }
            afe_config_free(afe_cfg);
        }
        /* Initialize Stage-1 VAD-gated MultiNet + custom neural DS-CNN if flashed in /storage */
        t2_wake_init(s_models);
        t2_neural_wake_try_init();
    } else {
        ESP_LOGW(TAG, "ESP-SR model partition not found; running raw mic capture");
        t2_neural_wake_try_init();
    }

    xTaskCreatePinnedToCore(audio_feed_task,  "t2_aud_feed",  4096, NULL, 7, NULL, 1);
    /* 16 KB: MultiNet detect + neural wake inference + preroll flush all run on this stack.
     * Stack in PSRAM to leave internal RAM for Wi-Fi. Safe because this task never touches
     * flash (no NVS/filesystem calls): it only posts events and sends PCM over the link. */
    if (xTaskCreatePinnedToCoreWithCaps(audio_fetch_task, "t2_aud_fetch", 16384, NULL, 6, NULL, 1,
                                        MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT) != pdPASS) {
        xTaskCreatePinnedToCore(audio_fetch_task, "t2_aud_fetch", 16384, NULL, 6, NULL, 1);
    }
    xTaskCreatePinnedToCore(audio_play_task,  "t2_aud_play",  4096, NULL, 7, NULL, 1);

    return ESP_OK;
}

void t2_audio_set_streaming(bool enable, bool flush_preroll, int preroll_ms)
{
    if (enable && flush_preroll && preroll_ms > 0) {
        s_flush_ms = preroll_ms;
        s_flush_requested = true;
    } else if (!enable) {
        s_flush_requested = false; /* a stop cancels a preroll flush that hasn't run yet */
    }
    s_streaming = enable;
}

bool t2_audio_is_streaming(void)
{
    return s_streaming;
}

void t2_audio_set_recording(bool enable)
{
    s_recording = enable;
}

void t2_audio_set_barge_in_voice(bool enable)
{
    s_barge_in_voice = enable;
}

size_t t2_audio_playback_push(const int16_t *pcm16, size_t samples)
{
    if (!s_play_ring || !pcm16 || samples == 0) return 0;
    if (s_cut_until_us != 0) {
        if (esp_timer_get_time() < s_cut_until_us) return 0;    /* the rest of a reply that was cut off */
        s_cut_until_us = 0;
    }
    size_t pushed = 0;
    xSemaphoreTake(s_play_lock, portMAX_DELAY);
    for (size_t i = 0; i < samples; i++) {
        size_t next = (s_play_wr + 1) % PLAY_RING_SAMPLES;
        if (next == s_play_rd) {
            break; /* Ring full — drop overflow cleanly rather than blocking WS */
        }
        s_play_ring[s_play_wr] = pcm16[i];
        s_play_wr = next;
        pushed++;
    }
    xSemaphoreGive(s_play_lock);
    return pushed;
}

void t2_audio_playback_stop(bool fade_out)
{
    if (!s_play_lock) return; /* Audio engine not running (codec init failed) */
    xSemaphoreTake(s_play_lock, portMAX_DELAY);
    if (fade_out) {
        s_play_fade_stop = true;
    } else {
        s_play_rd = s_play_wr;
        s_last_voice_us = 0;
    }
    xSemaphoreGive(s_play_lock);
    s_wake_dip = s_talk_dip = false;
    s_core_dip_until_us = 0;
    apply_dip();
}

void t2_audio_playback_cut(void)
{
    s_cut_until_us = esp_timer_get_time() + CUT_US;
    t2_audio_playback_stop(true);
}

void t2_audio_playback_cut_done(void)
{
    s_cut_until_us = 0;
}

void t2_audio_get_talkover(float *leak_db, uint32_t *dips, uint32_t *stops, int *stop_ms)
{
    *leak_db = s_talkover.leak_db;
    *dips = s_talkover.dips;
    *stops = s_talkover.stops;
    *stop_ms = s_talkover_ms;
}

t2_talk_heard_t t2_audio_get_talk_heard(void)
{
    t2_talk_heard_t heard = s_talkover.heard;
    heard.room_db = s_talkover.room_db;
    return heard;
}

void t2_audio_core_dip(bool on)
{
    s_core_dip_until_us = on ? esp_timer_get_time() + CORE_DIP_MAX_US : 0;
    apply_dip();
}

void t2_audio_playback_duck(bool ducked)
{
    s_wake_dip = ducked;
    apply_dip();
}

bool t2_audio_is_playing(void)
{
    return voice_is_playing();
}

void t2_audio_set_volume(uint8_t vol_pct)
{
    t2_dsp_set_volume_pct(&s_dsp, vol_pct);
}

void t2_audio_play_sound(t2_sound_id_t id)
{
    const t2_sound_clip_t *clip = t2_sounds_get(id);
    if (!clip || !clip->samples || clip->count == 0) return;
    taskENTER_CRITICAL(&s_earcon_mux);
    s_earcon_ptr = clip->samples;
    s_earcon_len = clip->count;
    s_earcon_pos = 0;
    taskEXIT_CRITICAL(&s_earcon_mux);
}

void t2_audio_stop_sound(void)
{
    taskENTER_CRITICAL(&s_earcon_mux);
    s_earcon_ptr = NULL;
    s_earcon_len = 0;
    s_earcon_pos = 0;
    taskEXIT_CRITICAL(&s_earcon_mux);
}

void t2_audio_play_test_tone(float freq_hz, int duration_ms, float amplitude)
{
    if (amplitude > 0.95f) amplitude = 0.95f;
    if (amplitude < 0.01f) amplitude = 0.01f;
    s_tone_freq = freq_hz;
    s_tone_amp = amplitude;
    s_tone_phase = 0.0f;
    s_tone_rem_samples = (duration_ms * T2_AUDIO_SAMPLE_RATE) / 1000;
    s_tone_active = true;
}

void t2_audio_get_gap_stats(uint32_t *count, uint32_t *total_ms, uint32_t *max_ms)
{
    if (count) *count = s_gap_count;
    if (total_ms) *total_ms = s_gap_ms_total;
    if (max_ms) *max_ms = s_gap_ms_max;
}

void t2_audio_get_meters(t2_audio_meters_t *out)
{
    if (out) *out = s_meters;
}

/* ============================================================================
 * A computer using T2 as its USB speaker and microphone (t2_usb_dev.c)
 * ============================================================================ */

size_t t2_audio_host_play_push(const int16_t *pcm16, size_t samples)
{
    if (!s_host_play || !pcm16 || samples == 0) return 0;
    /* Whole samples only, and never block the USB task: a full ring drops the newest packet */
    size_t room = xStreamBufferSpacesAvailable(s_host_play) / sizeof(int16_t);
    if (samples > room) samples = room;
    if (samples == 0) return 0;
    return xStreamBufferSend(s_host_play, pcm16, samples * sizeof(int16_t), 0) / sizeof(int16_t);
}

void t2_audio_host_set_gain(float gain)
{
    if (gain < 0.0f) gain = 0.0f;
    if (gain > 1.0f) gain = 1.0f;
    s_host_gain = gain;
}

size_t t2_audio_host_mic_read(int16_t *dst, size_t samples)
{
    if (!s_host_mic || !dst || samples == 0) return 0;
    s_host_mic_read_us = esp_timer_get_time();
    size_t avail = xStreamBufferBytesAvailable(s_host_mic) / sizeof(int16_t);
    if (avail > HOST_MIC_MAX) {
        /* T2's clock runs a little fast: skip back to the target depth */
        size_t drop = avail - HOST_MIC_PREBUF;
        while (drop > 0) {
            size_t n = (drop > samples) ? samples : drop;
            xStreamBufferReceive(s_host_mic, dst, n * sizeof(int16_t), 0);
            drop -= n;
        }
        avail = HOST_MIC_PREBUF;
    }
    if (!s_host_mic_primed) {
        if (avail < HOST_MIC_PREBUF) return 0;
        s_host_mic_primed = true;
    }
    size_t got = xStreamBufferReceive(s_host_mic, dst, samples * sizeof(int16_t), 0) / sizeof(int16_t);
    if (got < samples) s_host_mic_primed = false;   /* ran dry: rebuffer */
    return got;
}

void t2_audio_get_flow(uint32_t *afe_out_samples, uint32_t *feed_short, uint32_t *gap_max_ms)
{
    if (afe_out_samples) *afe_out_samples = s_afe_out_samples;
    if (feed_short) *feed_short = s_feed_short;
    if (gap_max_ms) {
        *gap_max_ms = s_afe_gap_max_ms;
        s_afe_gap_max_ms = 0;
    }
}

void t2_audio_host_get_stats(uint32_t *dry, uint32_t *trims)
{
    if (dry) *dry = s_host_dry;
    if (trims) *trims = s_host_trims;
}

int t2_audio_near_miss_pct(void)
{
    return s_near_miss_pct;
}
