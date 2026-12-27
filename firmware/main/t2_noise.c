/**
 * @file t2_noise.c
 * @brief Sleep sounds: filtered noise, plus drops for rain, waves for the ocean and crackles for a fire.
 */

#include "t2_noise.h"
#include <math.h>
#include <string.h>

#define RATE    16000.0f
#define TAU     6.2831853f

static const char *NAMES[T2_NOISE_COUNT] = { "off", "white", "pink", "brown", "fan", "rain", "ocean", "fire" };

const char *t2_noise_name(t2_noise_kind_t kind)
{
    return kind < T2_NOISE_COUNT ? NAMES[kind] : NAMES[0];
}

t2_noise_kind_t t2_noise_from(const char *name)
{
    for (int i = 1; name && i < T2_NOISE_COUNT; i++) {
        if (strcmp(name, NAMES[i]) == 0) return (t2_noise_kind_t)i;
    }
    return T2_NOISE_OFF;
}

static inline uint32_t roll(t2_noise_t *n)
{
    n->seed ^= n->seed << 13;
    n->seed ^= n->seed >> 17;
    n->seed ^= n->seed << 5;
    return n->seed;
}

static inline float white(t2_noise_t *n)            /* -1..1 */
{
    return (float)(int32_t)roll(n) * (1.0f / 2147483648.0f);
}

static inline float unit(t2_noise_t *n)             /* 0..1 */
{
    return (float)(roll(n) >> 8) * (1.0f / 16777216.0f);
}

static inline float pink(t2_noise_t *n, float w)    /* Paul Kellet's three-pole version */
{
    n->pink[0] = 0.99765f * n->pink[0] + w * 0.0990460f;
    n->pink[1] = 0.96300f * n->pink[1] + w * 0.2965164f;
    n->pink[2] = 0.57000f * n->pink[2] + w * 1.0526913f;
    return n->pink[0] + n->pink[1] + n->pink[2] + w * 0.1848f;
}

/* Something small lands: it rings at `hz` for about `ms` */
static void tap(t2_noise_t *n, float hz, float ms, float size)
{
    const float r = expf(-1.0f / (ms * 0.001f * RATE));
    n->which = (n->which + 1) & 3;
    n->drop[n->which].a1 = 2.0f * r * cosf(TAU * hz / RATE);
    n->drop[n->which].a2 = -r * r;
    n->drop[n->which].in = size * sinf(TAU * hz / RATE);    /* so size is about its peak */
}

static inline float taps(t2_noise_t *n)
{
    float sum = 0.0f;
    for (int i = 0; i < 4; i++) {
        const float y = n->drop[i].in + n->drop[i].a1 * n->drop[i].y1 + n->drop[i].a2 * n->drop[i].y2;
        n->drop[i].in = 0.0f;
        n->drop[i].y2 = n->drop[i].y1;
        n->drop[i].y1 = y;
        sum += y;
    }
    return sum;
}

static void next_wave(t2_noise_t *n)
{
    n->phase = 0.0f;
    n->wave_s = 7.0f + 6.0f * unit(n);
    n->wave_size = 0.65f + 0.35f * unit(n);
}

void t2_noise_init(t2_noise_t *n, t2_noise_kind_t kind, uint32_t seed)
{
    memset(n, 0, sizeof(*n));
    n->kind = kind < T2_NOISE_COUNT ? kind : T2_NOISE_OFF;
    n->seed = seed ? seed : 0x2F6E2B1u;             /* it would stay at 0 for good */
    n->next_drop = 800;
    next_wave(n);
}

void t2_noise_fill(t2_noise_t *n, float *out, size_t samples)
{
    /* The ocean's swell changes over seconds: once per call is often enough, the filters smooth it */
    float swell = 0.0f, wash = 0.0f;
    if (n->kind == T2_NOISE_OCEAN) {
        n->phase += (float)samples / RATE / n->wave_s;
        if (n->phase >= 1.0f) next_wave(n);
        /* Rolls in slowly, breaks, and drains away */
        const float p = n->phase;
        const float up = p < 0.38f ? p / 0.38f : 1.0f - (p - 0.38f) / 0.62f;
        swell = n->wave_size * up * up * (3.0f - 2.0f * up);
        wash = 0.05f + 0.45f * swell;               /* the breaking wave is brighter */
    }

    for (size_t i = 0; i < samples; i++) {
        const float w = white(n);
        float y = 0.0f;
        switch (n->kind) {
            case T2_NOISE_WHITE:
                n->low += 0.75f * (w - n->low);     /* takes the edge off a small speaker */
                y = n->low * 0.105f;
                break;
            case T2_NOISE_PINK:
                y = pink(n, w) * 0.052f;
                break;
            case T2_NOISE_BROWN:
                n->brown = 0.985f * n->brown + 0.12f * w;
                y = n->brown * 0.34f;
                break;
            case T2_NOISE_FAN:
                n->brown = 0.94f * n->brown + 0.2f * w;
                n->low += 0.22f * (n->brown - n->low);
                n->phase += 236.0f / RATE;          /* blades passing */
                if (n->phase >= 1.0f) n->phase -= 1.0f;
                y = n->low * 0.32f + 0.014f * sinf(TAU * n->phase);
                break;
            case T2_NOISE_RAIN:
                n->low += 0.55f * (pink(n, w) - n->low);
                n->high += 0.10f * (n->low - n->high);
                y = (n->low - 0.75f * n->high) * 0.080f + taps(n);
                if (--n->next_drop <= 0) {
                    const float size = unit(n);
                    tap(n, 900.0f + 2600.0f * unit(n), 2.0f + 5.0f * unit(n), 0.02f + 0.10f * size * size * size);
                    n->next_drop = 160 + (int)(1500.0f * unit(n));
                }
                break;
            case T2_NOISE_OCEAN:
                n->body += 0.0006f * (swell - n->body);
                n->high += 0.0006f * (wash - n->high);
                n->low += n->high * (pink(n, w) - n->low);
                n->low2 += (0.3f + n->high) * (n->low - n->low2);
                y = n->low2 * (0.020f + 0.105f * n->body);
                break;
            case T2_NOISE_FIRE:
                n->brown = 0.975f * n->brown + 0.14f * w;
                n->low += 0.12f * (n->brown - n->low);
                y = n->low * 0.36f + taps(n);
                if (--n->next_drop <= 0) {
                    const float size = unit(n);
                    tap(n, 700.0f + 3200.0f * unit(n), 0.6f + 2.5f * unit(n), 0.03f + 0.35f * size * size * size);
                    /* crackles come in bunches */
                    n->next_drop = unit(n) < 0.6f ? 80 + (int)(900.0f * unit(n)) : 3000 + (int)(9000.0f * unit(n));
                }
                break;
            default:
                break;
        }
        out[i] = y > 1.0f ? 1.0f : y < -1.0f ? -1.0f : y;
    }
}
