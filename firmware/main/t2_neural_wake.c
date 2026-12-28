/**
 * @file t2_neural_wake.c
 * @brief Streaming 40-band log-mel + int8 depthwise-separable CNN "Franklin" detector.
 *
 * Every 10 ms: one log-mel frame of the last 25 ms, normalized and passed through the first
 * (pointwise) layer, which is kept per frame in a ring. Every 20 ms: the rest of the network on the
 * last 64 frames (640 ms):
 *
 *   [64 x C] -> block 1 -> pool /2 -> block 2 -> pool /2 -> block 3 -> pool /2 -> block 4 -> [8 x C]
 *   block = depthwise conv (5 frames) + ReLU6, pointwise conv + ReLU6
 *   -> flatten -> linear -> sigmoid
 *
 * The pooling lets the last blocks see the whole word in order ("Fran-k-lin"), which the first version
 * (two blocks, then a mean over time) could not: it saw 90 ms at a time and caught a quarter of the
 * held-out "Franklin"s (2026-12-15).
 *
 * Model file `/storage/franklin_mww.bin` ("T2MW" version 2, little-endian), from
 * `firmware/tools/wakeword/train.py`:
 *   header (32 bytes): "T2MW", version 2, n_mels 40, n_frames 64, channels C, threshold (float),
 *                      runs in a row to wake, "maybe" threshold x 10000 (0 = none)
 *   float mu[40], inv_sd[40]                      input normalization
 *   stem pointwise:  int8 w[C][40], float scale[C], float bias[C]
 *   4 x { depthwise: int8 w[C][5], scale[C], bias[C];  pointwise: int8 w[C][C], scale[C], bias[C] }
 *   float head_w[8][C], float head_b
 */

#include "t2_neural_wake.h"
#include "t2_wake.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "esp_heap_caps.h"
#include "esp_log.h"
#include "esp_spiffs.h"
#include "esp_timer.h"

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

static const char *TAG = "t2_mww";

#define FFT_N           512
#define FFT_BINS        (FFT_N / 2 + 1)
#define WIN_SAMPLES     400     /* 25 ms @ 16 kHz */
#define HOP_SAMPLES     160     /* 10 ms @ 16 kHz */
#define N_MELS          40
#define N_FRAMES        64      /* 640 ms window */
#define DW_KERNEL       5
#define N_BLOCKS        4
#define T_OUT           (N_FRAMES >> (N_BLOCKS - 1))   /* 8 frames after three /2 pools */
#define EVAL_STRIDE     2       /* Run the network every 20 ms (2 mel frames) */
#define MAYBE_HOLD      3       /* Runs in a row over the lower "maybe" threshold */
#define MAYBE_WAIT_RUNS 8       /* Give a maybe this long (160 ms) to become a sure one */
#define EAGER_MAYBE     0.5f    /* A maybe this much less sure will do while eager */
#define NEAR_MISS       0.30f   /* Came close: worth telling Core, to explain a missed "Franklin" */
#define NEAR_MISS_RUNS  25      /* ...once it's been quiet about it for 0.5 s */
#define REFRACTORY_RUNS 50      /* After a wake, ignore the next 1 s: one "Franklin" is one wake */

typedef struct __attribute__((packed)) {
    char     magic[4];
    uint32_t version;
    uint32_t n_mels;
    uint32_t n_frames;
    uint32_t hidden_ch;
    float    threshold;
    uint32_t hold_frames;
    uint32_t maybe_x10000;
} mww_header_t;

typedef struct {
    float  *w;      /* the file's int8 weights, widened to float once at load (same products, no per-run convert) */
    float  *scale;
    float  *bias;
} q_layer_t;

typedef struct {
    uint32_t ch;
    float threshold;
    uint32_t hold_frames;
    float maybe_threshold;  /* 0 = never */

    float mu[N_MELS];
    float inv_sd[N_MELS];
    q_layer_t stem;
    q_layer_t dw[N_BLOCKS];
    q_layer_t pw[N_BLOCKS];
    float *head_w;          /* [T_OUT * ch] */
    float  head_b;

    /* DSP tables */
    float hann[WIN_SAMPLES];
    uint16_t mel_bin_start[N_MELS];
    uint16_t mel_bin_len[N_MELS];
    float *mel_weights;
    uint32_t mel_offsets[N_MELS];

    /* Streaming state */
    float pcm_win[WIN_SAMPLES];
    size_t hop_fill;
    float *stem_ring;       /* [N_FRAMES][ch]: the first layer's output for each of the last 64 frames */
    int ring_wr;
    int frames_seen;
    int hop_counter;
    uint32_t consec_hits;
    uint32_t maybe_runs;
    uint32_t maybe_wait;
    uint32_t cooldown;
    float last_score;
    float near_peak;        /* Best score of a sound that hasn't woken T2 (yet) */
    uint32_t near_quiet;

    float *buf_a;           /* [N_FRAMES * ch] */
    float *buf_b;           /* [N_FRAMES * ch] */
} mww_ctx_t;

static mww_ctx_t *s_mww = NULL;
static volatile bool s_eager = false;
static volatile float s_near_miss = 0.0f;

/* ---- Minimal in-place Radix-2 Cooley-Tukey FFT (512 pts) ---- */
static void fft512(float *re, float *im)
{
    int j = 0;
    for (int i = 0; i < FFT_N; i++) {
        if (i < j) {
            float tr = re[i]; re[i] = re[j]; re[j] = tr;
            float ti = im[i]; im[i] = im[j]; im[j] = ti;
        }
        int m = FFT_N >> 1;
        while (m >= 1 && j >= m) { j -= m; m >>= 1; }
        j += m;
    }
    for (int len = 2; len <= FFT_N; len <<= 1) {
        float ang = -2.0f * (float)M_PI / (float)len;
        float wlen_r = cosf(ang);
        float wlen_i = sinf(ang);
        int half = len >> 1;
        for (int i = 0; i < FFT_N; i += len) {
            float wr = 1.0f, wi = 0.0f;
            for (int k = 0; k < half; k++) {
                float ur = re[i + k], ui = im[i + k];
                float vr = re[i + k + half] * wr - im[i + k + half] * wi;
                float vi = re[i + k + half] * wi + im[i + k + half] * wr;
                re[i + k]        = ur + vr;
                im[i + k]        = ui + vi;
                re[i + k + half] = ur - vr;
                im[i + k + half] = ui - vi;
                float nwr = wr * wlen_r - wi * wlen_i;
                wi = wr * wlen_i + wi * wlen_r;
                wr = nwr;
            }
        }
    }
}

static float hz_to_mel(float hz) { return 2595.0f * log10f(1.0f + hz / 700.0f); }
static float mel_to_hz(float m)  { return 700.0f * (powf(10.0f, m / 2595.0f) - 1.0f); }

static void init_mel_filterbank(mww_ctx_t *m)
{
    for (int i = 0; i < WIN_SAMPLES; i++) {
        m->hann[i] = 0.5f - 0.5f * cosf(2.0f * (float)M_PI * (float)i / (float)(WIN_SAMPLES - 1));
    }

    float mel_lo = hz_to_mel(60.0f);
    float mel_hi = hz_to_mel(7600.0f);
    float edges[N_MELS + 2];
    for (int i = 0; i < N_MELS + 2; i++) {
        float mel = mel_lo + (mel_hi - mel_lo) * (float)i / (float)(N_MELS + 1);
        edges[i] = mel_to_hz(mel) * (float)FFT_N / 16000.0f;
    }

    /* Count total sparse weights first */
    uint32_t total_w = 0;
    for (int b = 0; b < N_MELS; b++) {
        int lo = (int)floorf(edges[b]);
        int hi = (int)ceilf(edges[b + 2]);
        if (lo < 0) lo = 0;
        if (hi >= FFT_BINS) hi = FFT_BINS - 1;
        m->mel_bin_start[b] = (uint16_t)lo;
        m->mel_bin_len[b]   = (uint16_t)(hi - lo + 1);
        m->mel_offsets[b]   = total_w;
        total_w += m->mel_bin_len[b];
    }

    m->mel_weights = heap_caps_calloc(total_w, sizeof(float), MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT);
    for (int b = 0; b < N_MELS; b++) {
        float left = edges[b], center = edges[b + 1], right = edges[b + 2];
        int start = m->mel_bin_start[b];
        int len   = m->mel_bin_len[b];
        for (int k = 0; k < len; k++) {
            float bin = (float)(start + k);
            float w = 0.0f;
            if (bin >= left && bin <= center && center > left) {
                w = (bin - left) / (center - left);
            } else if (bin > center && bin <= right && right > center) {
                w = (right - bin) / (right - center);
            }
            m->mel_weights[m->mel_offsets[b] + k] = w;
        }
    }
}

static void compute_mel_frame(mww_ctx_t *m, float out_mel[N_MELS])
{
    static float re[FFT_N], im[FFT_N];
    for (int i = 0; i < WIN_SAMPLES; i++) {
        re[i] = m->pcm_win[i] * m->hann[i];
        im[i] = 0.0f;
    }
    for (int i = WIN_SAMPLES; i < FFT_N; i++) {
        re[i] = 0.0f;
        im[i] = 0.0f;
    }
    fft512(re, im);

    static float pwr[FFT_BINS];
    for (int i = 0; i < FFT_BINS; i++) {
        pwr[i] = re[i] * re[i] + im[i] * im[i];
    }
    for (int b = 0; b < N_MELS; b++) {
        float acc = 0.0f;
        int start = m->mel_bin_start[b];
        int len   = m->mel_bin_len[b];
        const float *mw = m->mel_weights + m->mel_offsets[b];
        for (int k = 0; k < len; k++) {
            acc += pwr[start + k] * mw[k];
        }
        out_mel[b] = logf(acc + 1e-6f);
    }
}

/* ---- The network ---- */
static inline float relu6(float x) { return (x < 0.0f) ? 0.0f : ((x > 6.0f) ? 6.0f : x); }

static void run_pw_conv(const float *in, float *out, int T, int in_c, int out_c, const q_layer_t *L)
{
    for (int t = 0; t < T; t++) {
        const float *x = in + t * in_c;
        float *y = out + t * out_c;
        for (int oc = 0; oc < out_c; oc++) {
            const float *w = L->w + oc * in_c;
            float acc = 0.0f;
            for (int ic = 0; ic < in_c; ic++) {
                acc += x[ic] * w[ic];
            }
            y[oc] = relu6(acc * L->scale[oc] + L->bias[oc]);
        }
    }
}

static void run_dw_conv(const float *in, float *out, int T, int C, const q_layer_t *L)
{
    const int pad = DW_KERNEL / 2;
    for (int t = 0; t < T; t++) {
        float *y = out + t * C;
        for (int c = 0; c < C; c++) {
            const float *w = L->w + c * DW_KERNEL;
            float acc = 0.0f;
            for (int k = 0; k < DW_KERNEL; k++) {
                int ti = t + k - pad;
                if (ti >= 0 && ti < T) {
                    acc += in[ti * C + c] * w[k];
                }
            }
            y[c] = relu6(acc * L->scale[c] + L->bias[c]);
        }
    }
}

/* Average neighbouring frames: [T][C] -> [T/2][C] (in place is fine: output row t reads rows 2t, 2t+1) */
static void pool2(float *x, int T, int C)
{
    for (int t = 0; t < T / 2; t++) {
        for (int c = 0; c < C; c++) {
            x[t * C + c] = 0.5f * (x[(2 * t) * C + c] + x[(2 * t + 1) * C + c]);
        }
    }
}

/* Normalize a new mel frame and put it through the first layer: kept per frame, as it doesn't depend
 * on where the frame sits in the window. */
static void stem_frame(mww_ctx_t *m, const float mel[N_MELS], float *out)
{
    float x[N_MELS];
    for (int b = 0; b < N_MELS; b++) {
        x[b] = (mel[b] - m->mu[b]) * m->inv_sd[b];
    }
    run_pw_conv(x, out, 1, N_MELS, (int)m->ch, &m->stem);
}

static float infer_window(mww_ctx_t *m)
{
    const int C = (int)m->ch;
    float *a = m->buf_a, *b = m->buf_b;

    /* The ring, oldest frame first */
    for (int t = 0; t < N_FRAMES; t++) {
        int idx = (m->ring_wr + t) % N_FRAMES;
        memcpy(a + t * C, m->stem_ring + idx * C, C * sizeof(float));
    }

    int T = N_FRAMES;
    for (int blk = 0; blk < N_BLOCKS; blk++) {
        run_dw_conv(a, b, T, C, &m->dw[blk]);
        run_pw_conv(b, a, T, C, C, &m->pw[blk]);
        if (blk < N_BLOCKS - 1) {
            pool2(a, T, C);
            T /= 2;
        }
    }

    float logit = m->head_b;
    for (int i = 0; i < T_OUT * C; i++) {
        logit += a[i] * m->head_w[i];
    }
    return 1.0f / (1.0f + expf(-logit));
}

static bool load_q_layer(FILE *f, q_layer_t *L, size_t n_weights, size_t out_c)
{
    L->w     = heap_caps_malloc(n_weights * sizeof(float), MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT);
    L->scale = heap_caps_malloc(out_c * sizeof(float), MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT);
    L->bias  = heap_caps_malloc(out_c * sizeof(float), MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT);
    if (!L->w || !L->scale || !L->bias) return false;
    /* Read the int8 weights into the last quarter of the float array and widen them front to back:
     * float i ends at byte 4i+4 <= 3n+i+1, so it never overwrites an int8 not yet read. */
    int8_t *q = (int8_t *)L->w + 3 * n_weights;
    if (fread(q, 1, n_weights, f) != n_weights) return false;
    for (size_t i = 0; i < n_weights; i++) L->w[i] = (float)q[i];
    return fread(L->scale, sizeof(float), out_c, f) == out_c
        && fread(L->bias, sizeof(float), out_c, f) == out_c;
}

static void free_q_layer(q_layer_t *L)
{
    free(L->w); free(L->scale); free(L->bias);
}

static int mww_feed_cb(void *ctx, const int16_t *pcm16, size_t samples)
{
    mww_ctx_t *m = (mww_ctx_t *)ctx;
    if (!m || !pcm16) return 0;

    int hit = 0;
    for (size_t i = 0; i < samples; i++) {
        m->pcm_win[WIN_SAMPLES - HOP_SAMPLES + m->hop_fill] = (float)pcm16[i] / 32768.0f;
        m->hop_fill++;
        if (m->hop_fill == HOP_SAMPLES) {
            m->hop_fill = 0;
            float mel[N_MELS];
            compute_mel_frame(m, mel);
            stem_frame(m, mel, m->stem_ring + m->ring_wr * m->ch);
            m->ring_wr = (m->ring_wr + 1) % N_FRAMES;
            if (m->frames_seen < N_FRAMES) m->frames_seen++;

            /* Shift overlap for next 10 ms hop */
            memmove(m->pcm_win, m->pcm_win + HOP_SAMPLES, (WIN_SAMPLES - HOP_SAMPLES) * sizeof(float));

            m->hop_counter++;
            if (m->frames_seen >= N_FRAMES && m->hop_counter >= EVAL_STRIDE) {
                m->hop_counter = 0;
                float score = infer_window(m);
                m->last_score = score;
#ifdef T2_OBSERVE_INFERENCE
                T2_OBSERVE_INFERENCE(score);
#endif
                if (m->cooldown > 0) {
                    m->cooldown--;
                } else if (score >= m->threshold) {
                    m->consec_hits++;
                    if (m->consec_hits >= m->hold_frames) {
                        m->consec_hits = 0;
                        m->cooldown = REFRACTORY_RUNS;
                        hit = 1;
                    }
                } else {
                    m->consec_hits = 0;
                }
                /* Less sure: wait a moment for a sure hit, which lights up at once, before asking Core */
                if (m->cooldown > 0) {
                    m->maybe_runs = m->maybe_wait = 0;
                } else if (m->maybe_threshold > 0.0f) {
                    const float maybe = s_eager ? m->maybe_threshold * EAGER_MAYBE : m->maybe_threshold;
                    m->maybe_runs = score >= maybe ? m->maybe_runs + 1 : 0;
                    if (m->maybe_wait > 0) {
                        if (--m->maybe_wait == 0) {
                            m->maybe_runs = 0;
                            m->consec_hits = 0;
                            m->cooldown = REFRACTORY_RUNS;
                            if (!hit) hit = 2;
                        }
                    } else if (m->maybe_runs >= MAYBE_HOLD) {
                        m->maybe_wait = MAYBE_WAIT_RUNS;
                    }
                }
                if (hit || m->cooldown > 0) {
                    m->near_peak = 0.0f;
                } else if (score >= NEAR_MISS) {
                    if (score > m->near_peak) m->near_peak = score;
                    m->near_quiet = 0;
                } else if (m->near_peak > 0.0f && ++m->near_quiet >= NEAR_MISS_RUNS) {
                    s_near_miss = m->near_peak;
                    m->near_peak = 0.0f;
                }
            }
        }
    }
    return hit;
}

static void mww_reset_cb(void *ctx)
{
    mww_ctx_t *m = (mww_ctx_t *)ctx;
    if (!m) return;
    m->consec_hits = 0;
    m->maybe_runs = m->maybe_wait = 0;
    m->hop_counter = 0;
}

static void free_ctx(mww_ctx_t *m)
{
    free_q_layer(&m->stem);
    for (int b = 0; b < N_BLOCKS; b++) {
        free_q_layer(&m->dw[b]);
        free_q_layer(&m->pw[b]);
    }
    free(m->head_w); free(m->stem_ring); free(m->buf_a); free(m->buf_b); free(m->mel_weights);
    free(m);
}

esp_err_t t2_neural_wake_try_init(void)
{
    esp_vfs_spiffs_conf_t scfg = {
        .base_path = "/storage",
        .partition_label = "storage",
        .max_files = 4,
        /* A failed read must never erase the separately flashed wake model. */
        .format_if_mount_failed = false,
    };
    esp_err_t err = esp_vfs_spiffs_register(&scfg);
    if (err != ESP_OK && err != ESP_ERR_INVALID_STATE) {
        ESP_LOGW(TAG, "SPIFFS /storage mount failed: %s", esp_err_to_name(err));
        return err;
    }

    FILE *f = fopen(T2_MWW_MODEL_PATH, "rb");
    if (!f) {
        ESP_LOGI(TAG, "No custom neural model at %s yet (using VAD-gated MultiNet + Core Stage-2)", T2_MWW_MODEL_PATH);
        return ESP_ERR_NOT_FOUND;
    }

    mww_header_t hdr;
    if (fread(&hdr, sizeof(hdr), 1, f) != 1 || memcmp(hdr.magic, "T2MW", 4) != 0
        || hdr.version != 2 || hdr.n_mels != N_MELS || hdr.n_frames != N_FRAMES
        || hdr.hidden_ch < 8 || hdr.hidden_ch > 128) {
        ESP_LOGE(TAG, "Not a version 2 T2MW model: %s", T2_MWW_MODEL_PATH);
        fclose(f);
        return ESP_ERR_INVALID_ARG;
    }

    mww_ctx_t *m = heap_caps_calloc(1, sizeof(mww_ctx_t), MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT);
    if (!m) { fclose(f); return ESP_ERR_NO_MEM; }

    m->ch = hdr.hidden_ch;
    m->threshold = hdr.threshold;
    m->hold_frames = (hdr.hold_frames > 0) ? hdr.hold_frames : 3;
    m->maybe_threshold = (float)hdr.maybe_x10000 / 10000.0f;
    const size_t C = m->ch;

    bool ok = fread(m->mu, sizeof(float), N_MELS, f) == N_MELS
           && fread(m->inv_sd, sizeof(float), N_MELS, f) == N_MELS
           && load_q_layer(f, &m->stem, C * N_MELS, C);
    for (int b = 0; ok && b < N_BLOCKS; b++) {
        ok = load_q_layer(f, &m->dw[b], C * DW_KERNEL, C) && load_q_layer(f, &m->pw[b], C * C, C);
    }
    m->head_w = heap_caps_malloc(T_OUT * C * sizeof(float), MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT);
    ok = ok && m->head_w
      && fread(m->head_w, sizeof(float), T_OUT * C, f) == T_OUT * C
      && fread(&m->head_b, sizeof(float), 1, f) == 1;
    fclose(f);

    m->stem_ring = heap_caps_calloc(N_FRAMES * C, sizeof(float), MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT);
    m->buf_a = heap_caps_calloc(N_FRAMES * C, sizeof(float), MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT);
    m->buf_b = heap_caps_calloc(N_FRAMES * C, sizeof(float), MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT);
    if (!ok || !m->stem_ring || !m->buf_a || !m->buf_b) {
        ESP_LOGE(TAG, "Failed to load neural wake model weights (truncated file?)");
        free_ctx(m);
        return ESP_FAIL;
    }

    init_mel_filterbank(m);
    s_mww = m;

    /* It runs 50 times a second inside the audio task: log what one run costs */
    int64_t t0 = esp_timer_get_time();
    for (int i = 0; i < 10; i++) infer_window(m);
    int64_t per_run_us = (esp_timer_get_time() - t0) / 10;
    memset(m->buf_a, 0, N_FRAMES * C * sizeof(float));

    t2_wake_backend_t backend = {
        .name  = "franklin_dscnn_int8",
        .init  = NULL,
        .feed  = mww_feed_cb,
        .reset = mww_reset_cb,
        .ctx   = m,
    };
    t2_wake_register_custom_backend(&backend);
    ESP_LOGI(TAG, "Loaded on-device neural 'Franklin' model (%lu ch, thr=%.2f x %lu, maybe=%.2f, %lld us per run)",
             (unsigned long)m->ch, m->threshold, (unsigned long)m->hold_frames, m->maybe_threshold, (long long)per_run_us);
    return ESP_OK;
}

float t2_neural_wake_last_score(void) { return s_mww ? s_mww->last_score : 0.0f; }
bool  t2_neural_wake_is_loaded(void)  { return s_mww != NULL; }
void  t2_neural_wake_set_eager(bool eager) { s_eager = eager; }

float t2_neural_wake_take_near_miss(void)
{
    float near = s_near_miss;
    if (near > 0.0f) s_near_miss = 0.0f;
    return near;
}
