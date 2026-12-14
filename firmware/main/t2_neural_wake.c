/**
 * @file t2_neural_wake.c
 * @brief Lightweight streaming 40-bin log-mel + INT8 Depthwise-Separable 1D CNN
 *        wake-word detector for ESP32-S3 (runs in < 2 ms per 20 ms audio frame).
 *
 * Binary weight file format ("T2MW" v1, little-endian), exported by
 * `firmware/tools/train_franklin_s3.py`:
 *   Header (32 bytes):
 *     char     magic[4]         = "T2MW"
 *     uint32_t version          = 1
 *     uint32_t n_mels           = 40
 *     uint32_t n_frames         = 64   (640 ms sliding window @ 10 ms hop)
 *     uint32_t hidden_ch        = 32   (channels in DS-CNN blocks)
 *     float    threshold        = 0.72f
 *     uint32_t hold_frames      = 3    (consecutive 20 ms eval hits)
 *     uint32_t reserved         = 0
 *   Layers (each weight tensor is int8 + per-output-channel float32 scale + float32 bias):
 *     1. Stem pointwise Conv1d:  [hidden_ch, n_mels]       + scale[hidden_ch] + bias[hidden_ch]
 *     2. Block 1 DW Conv1d (k=5):[hidden_ch, 5]            + scale[hidden_ch] + bias[hidden_ch]
 *        Block 1 PW Conv1d:      [hidden_ch, hidden_ch]    + scale[hidden_ch] + bias[hidden_ch]
 *     3. Block 2 DW Conv1d (k=5):[hidden_ch, 5]            + scale[hidden_ch] + bias[hidden_ch]
 *        Block 2 PW Conv1d:      [hidden_ch, hidden_ch]    + scale[hidden_ch] + bias[hidden_ch]
 *     4. Head Linear:            float32 w[hidden_ch] + float32 bias[1]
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
#define EVAL_STRIDE     2       /* Run CNN every 20 ms (2 mel frames) */

typedef struct __attribute__((packed)) {
    char     magic[4];
    uint32_t version;
    uint32_t n_mels;
    uint32_t n_frames;
    uint32_t hidden_ch;
    float    threshold;
    uint32_t hold_frames;
    uint32_t reserved;
} mww_header_t;

typedef struct {
    int8_t *w;
    float  *scale;
    float  *bias;
} q_layer_t;

typedef struct {
    uint32_t ch;
    float threshold;
    uint32_t hold_frames;

    q_layer_t stem_pw;
    q_layer_t b1_dw;
    q_layer_t b1_pw;
    q_layer_t b2_dw;
    q_layer_t b2_pw;
    float *head_w;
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
    float mel_ring[N_FRAMES][N_MELS];
    int ring_wr;
    int frames_seen;
    int hop_counter;
    uint32_t consec_hits;
    float last_score;

    /* Scratch buffers in PSRAM for CNN inference (kept off the 16 KB audio task stack) */
    float feat[N_FRAMES * N_MELS];  /* 10 KB linearized spectrogram */
    float *buf_a;   /* [N_FRAMES * ch] */
    float *buf_b;   /* [N_FRAMES * ch] */
} mww_ctx_t;

static mww_ctx_t *s_mww = NULL;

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

/* ---- INT8 Depthwise-Separable 1D CNN Forward Pass ---- */
static inline float relu6(float x) { return (x < 0.0f) ? 0.0f : ((x > 6.0f) ? 6.0f : x); }

static void run_pw_conv(const float *in, float *out, int T, int in_c, int out_c, const q_layer_t *L, bool act)
{
    for (int t = 0; t < T; t++) {
        const float *x = in + t * in_c;
        float *y = out + t * out_c;
        for (int oc = 0; oc < out_c; oc++) {
            const int8_t *w = L->w + oc * in_c;
            float acc = 0.0f;
            for (int ic = 0; ic < in_c; ic++) {
                acc += x[ic] * (float)w[ic];
            }
            float val = acc * L->scale[oc] + L->bias[oc];
            y[oc] = act ? relu6(val) : val;
        }
    }
}

static void run_dw_conv(const float *in, float *out, int T, int C, const q_layer_t *L)
{
    const int pad = DW_KERNEL / 2;
    for (int t = 0; t < T; t++) {
        float *y = out + t * C;
        for (int c = 0; c < C; c++) {
            const int8_t *w = L->w + c * DW_KERNEL;
            float acc = 0.0f;
            for (int k = 0; k < DW_KERNEL; k++) {
                int ti = t + k - pad;
                if (ti >= 0 && ti < T) {
                    acc += in[ti * C + c] * (float)w[k];
                }
            }
            y[c] = relu6(acc * L->scale[c] + L->bias[c]);
        }
    }
}

static float infer_window(mww_ctx_t *m)
{
    const int C = (int)m->ch;

    /* Linearize rolling ring oldest->newest into contiguous [N_FRAMES, N_MELS] */
    float *feat = m->feat;
    for (int t = 0; t < N_FRAMES; t++) {
        int idx = (m->ring_wr + t) % N_FRAMES;
        memcpy(feat + t * N_MELS, m->mel_ring[idx], N_MELS * sizeof(float));
    }

    /* 1. Stem PW Conv: [64, 40] -> [64, C] */
    run_pw_conv(feat, m->buf_a, N_FRAMES, N_MELS, C, &m->stem_pw, true);

    /* 2. DS-Conv Block 1 (with residual) */
    run_dw_conv(m->buf_a, m->buf_b, N_FRAMES, C, &m->b1_dw);
    run_pw_conv(m->buf_b, m->buf_a, N_FRAMES, C, C, &m->b1_pw, true);

    /* 3. DS-Conv Block 2 */
    run_dw_conv(m->buf_a, m->buf_b, N_FRAMES, C, &m->b2_dw);
    run_pw_conv(m->buf_b, m->buf_a, N_FRAMES, C, C, &m->b2_pw, true);

    /* 4. Global Average Pool over time + Linear -> Sigmoid */
    float logit = m->head_b;
    const float inv_t = 1.0f / (float)N_FRAMES;
    for (int c = 0; c < C; c++) {
        float sum = 0.0f;
        for (int t = 0; t < N_FRAMES; t++) {
            sum += m->buf_a[t * C + c];
        }
        logit += (sum * inv_t) * m->head_w[c];
    }
    return 1.0f / (1.0f + expf(-logit));
}

static bool load_q_layer(FILE *f, q_layer_t *L, size_t n_weights, size_t out_c)
{
    L->w     = heap_caps_malloc(n_weights, MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT);
    L->scale = heap_caps_malloc(out_c * sizeof(float), MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT);
    L->bias  = heap_caps_malloc(out_c * sizeof(float), MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT);
    if (!L->w || !L->scale || !L->bias) return false;
    return fread(L->w, 1, n_weights, f) == n_weights
        && fread(L->scale, sizeof(float), out_c, f) == out_c
        && fread(L->bias, sizeof(float), out_c, f) == out_c;
}

static bool mww_feed_cb(void *ctx, const int16_t *pcm16, size_t samples)
{
    mww_ctx_t *m = (mww_ctx_t *)ctx;
    if (!m || !pcm16) return false;

    bool hit = false;
    for (size_t i = 0; i < samples; i++) {
        /* Shift window left by 1 when hop fills */
        m->pcm_win[WIN_SAMPLES - HOP_SAMPLES + m->hop_fill] = (float)pcm16[i] / 32768.0f;
        m->hop_fill++;
        if (m->hop_fill == HOP_SAMPLES) {
            m->hop_fill = 0;
            compute_mel_frame(m, m->mel_ring[m->ring_wr]);
            m->ring_wr = (m->ring_wr + 1) % N_FRAMES;
            if (m->frames_seen < N_FRAMES) m->frames_seen++;

            /* Shift overlap for next 10 ms hop */
            memmove(m->pcm_win, m->pcm_win + HOP_SAMPLES, (WIN_SAMPLES - HOP_SAMPLES) * sizeof(float));

            m->hop_counter++;
            if (m->frames_seen >= N_FRAMES && m->hop_counter >= EVAL_STRIDE) {
                m->hop_counter = 0;
                float score = infer_window(m);
                m->last_score = score;
                if (score >= m->threshold) {
                    m->consec_hits++;
                    if (m->consec_hits >= m->hold_frames) {
                        m->consec_hits = 0;
                        hit = true;
                    }
                } else {
                    m->consec_hits = 0;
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
    m->hop_counter = 0;
}

esp_err_t t2_neural_wake_try_init(void)
{
    esp_vfs_spiffs_conf_t scfg = {
        .base_path = "/storage",
        .partition_label = "storage",
        .max_files = 4,
        .format_if_mount_failed = true,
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
        || hdr.version != 1 || hdr.n_mels != N_MELS || hdr.n_frames != N_FRAMES
        || hdr.hidden_ch < 8 || hdr.hidden_ch > 128) {
        ESP_LOGE(TAG, "Invalid neural wake model header in %s", T2_MWW_MODEL_PATH);
        fclose(f);
        return ESP_ERR_INVALID_ARG;
    }

    mww_ctx_t *m = heap_caps_calloc(1, sizeof(mww_ctx_t), MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT);
    if (!m) { fclose(f); return ESP_ERR_NO_MEM; }

    m->ch = hdr.hidden_ch;
    m->threshold = hdr.threshold;
    m->hold_frames = (hdr.hold_frames > 0) ? hdr.hold_frames : 3;

    bool ok = load_q_layer(f, &m->stem_pw, m->ch * N_MELS, m->ch)
           && load_q_layer(f, &m->b1_dw,   m->ch * DW_KERNEL, m->ch)
           && load_q_layer(f, &m->b1_pw,   m->ch * m->ch, m->ch)
           && load_q_layer(f, &m->b2_dw,   m->ch * DW_KERNEL, m->ch)
           && load_q_layer(f, &m->b2_pw,   m->ch * m->ch, m->ch);
    m->head_w = heap_caps_malloc(m->ch * sizeof(float), MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT);
    ok = ok && m->head_w
      && fread(m->head_w, sizeof(float), m->ch, f) == m->ch
      && fread(&m->head_b, sizeof(float), 1, f) == 1;
    fclose(f);

    m->buf_a = heap_caps_calloc(N_FRAMES * m->ch, sizeof(float), MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT);
    m->buf_b = heap_caps_calloc(N_FRAMES * m->ch, sizeof(float), MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT);
    if (!ok || !m->buf_a || !m->buf_b) {
        ESP_LOGE(TAG, "Failed to load neural wake model weights (truncated file?)");
        q_layer_t *layers[] = { &m->stem_pw, &m->b1_dw, &m->b1_pw, &m->b2_dw, &m->b2_pw };
        for (size_t i = 0; i < sizeof(layers) / sizeof(layers[0]); i++) {
            free(layers[i]->w); free(layers[i]->scale); free(layers[i]->bias);
        }
        free(m->head_w); free(m->buf_a); free(m->buf_b);
        free(m);
        return ESP_FAIL;
    }

    init_mel_filterbank(m);
    s_mww = m;

    t2_wake_backend_t backend = {
        .name  = "franklin_dscnn_int8",
        .init  = NULL,
        .feed  = mww_feed_cb,
        .reset = mww_reset_cb,
        .ctx   = m,
    };
    t2_wake_register_custom_backend(&backend);
    ESP_LOGI(TAG, "Loaded on-device neural 'Franklin' model (%lu ch, thr=%.2f x %lu)",
             (unsigned long)m->ch, m->threshold, (unsigned long)m->hold_frames);
    return ESP_OK;
}

float t2_neural_wake_last_score(void) { return s_mww ? s_mww->last_score : 0.0f; }
bool  t2_neural_wake_is_loaded(void)  { return s_mww != NULL; }
