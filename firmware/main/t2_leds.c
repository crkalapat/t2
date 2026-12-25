/**
 * @file t2_leds.c
 * @brief 15-LED SK6812MINI-012 perimeter ring animations @ 60 fps over RMT.
 *
 * Designed specifically for T2's 80x80 mm square perimeter ring:
 *   - Sub-10 ms wake-to-light response via direct FreeRTOS task notification.
 *   - Vertical volume bar on the LEFT strip (LED13..LED16, indices 11..14,
 *     bottom->top matching SW4 Vol- to SW3 Vol+).
 *   - Dynamic per-frame current budgeting honoring USB-C CC power tiers.
 */

#include "t2_leds.h"
#include "t2_board.h"
#include "t2_state.h"

#include <math.h>
#include <string.h>
#include <time.h>
#include "esp_log.h"
#include "esp_timer.h"
#include "nvs.h"
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"
#include "led_strip.h"

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

static const char *TAG = "t2_leds";

#define LED_FPS             60
#define LED_PERIOD_MS       16
#define NOTIFY_WAKE         (1U << 0)
#define NOTIFY_CHANGE       (1U << 1)

/* SK6812MINI-012 draws ~12 mA per channel at 255 (36 mA full white) */
#define LED_MA_PER_CH_FULL  12.0f

typedef struct {
    float r, g, b;
} rgb_t;

/* Exact physical perimeter coordinates derived from CPL-T2.csv (board center 140, -140):
 *   angle_01: 0.0 at top-center (USB-C / mic axis), increasing clockwise 0..1 around the ring.
 *   dist_top: 0.0 at top-center, 1.0 at bottom-center (for symmetric top->bottom blooms).
 */
typedef struct {
    float angle_01;
    float dist_top;
} led_geom_t;

static const led_geom_t s_geom[T2_LED_COUNT] = {
    /* Top bar (LED2..LED5, left -> right) */
    { 0.916f, 0.14f }, /* 0: LED2 (top-left)  */
    { 0.962f, 0.05f }, /* 1: LED3 (top-mid-L) */
    { 0.038f, 0.05f }, /* 2: LED4 (top-mid-R) */
    { 0.084f, 0.14f }, /* 3: LED5 (top-right) */
    /* Right bar (LED6..LED8, top -> bottom; LED1 mute LED sits above LED6) */
    { 0.200f, 0.36f }, /* 4: LED6 */
    { 0.265f, 0.52f }, /* 5: LED7 */
    { 0.325f, 0.68f }, /* 6: LED8 */
    /* Bottom bar (LED9..LED12, right -> left) */
    { 0.416f, 0.86f }, /* 7: LED9  (bot-right) */
    { 0.471f, 0.96f }, /* 8: LED10 (bot-mid-R) */
    { 0.529f, 0.96f }, /* 9: LED11 (bot-mid-L) */
    { 0.584f, 0.86f }, /* 10: LED12 (bot-left) */
    /* Left bar (LED13..LED16, bottom -> top: VERTICAL VOLUME BAR!) */
    { 0.671f, 0.68f }, /* 11: LED13 (bottom, above Vol Down SW4) */
    { 0.722f, 0.54f }, /* 12: LED14 (lower-mid) */
    { 0.778f, 0.40f }, /* 13: LED15 (upper-mid) */
    { 0.829f, 0.26f }, /* 14: LED16 (top, below Vol Up SW3) */
};

/* Color palette: fully saturated (no white mixed in), so the colors still read through the
 * white acrylic diffuser against the white case. Each color drives at most two channels. */
static const rgb_t C_CYAN   = { 0.00f, 0.62f, 1.00f };
static const rgb_t C_BLUE   = { 0.06f, 0.10f, 1.00f };
static const rgb_t C_VIOLET = { 0.50f, 0.00f, 1.00f };
static const rgb_t C_GOLD   = { 1.00f, 0.42f, 0.00f };
static const rgb_t C_RED    = { 1.00f, 0.00f, 0.00f };
static const rgb_t C_ORANGE = { 1.00f, 0.20f, 0.00f };
static const rgb_t C_GREEN  = { 0.00f, 1.00f, 0.12f };
static const rgb_t C_WARM   = { 1.00f, 0.38f, 0.06f };
static const rgb_t C_YELLOW = { 1.00f, 0.68f, 0.00f };   /* an agent needs the user */
static const rgb_t C_AMBER  = { 1.00f, 0.30f, 0.00f };
/* The idle "on" glow, as the 0-255 values each LED channel gets. It sits only a few steps above
 * off, where one step of green already outshines several of red, so a fraction means that share of
 * the LEDs get one more step (the case diffuses them into one tint). Tune live with "glow R G B". */
static float s_glow_raw[3] = { 12.0f, 7.0f, 3.0f };

/* What the ring shows when nothing is going on: the soft glow, the night light (bright warm yellow)
 * or nothing. A change can fade slowly ("good night"); the mode is saved so a power blip at night
 * doesn't bring the lights back. */
static const rgb_t C_NIGHT_LIGHT = { 1.00f, 0.72f, 0.10f };
static volatile uint8_t s_light_mode = T2_LIGHT_GLOW;
static volatile uint8_t s_light_prev = T2_LIGHT_GLOW;
static int64_t s_off_until = 0;     /* Unix time; 0 = not worked out yet */
static volatile int64_t s_light_change_us = 0;
static volatile float s_light_fade_s = 0.0f;

static led_strip_handle_t s_strip = NULL;
static TaskHandle_t s_led_task = NULL;

/* Agent light strips: four sides of the ring, each optionally owned by an agent. */
typedef struct {
    volatile bool assigned;
    volatile uint8_t r, g, b;
    volatile uint8_t state;      /* t2_strip_state_t */
} t2_strip_slot_t;
static t2_strip_slot_t s_strips[4];
static const struct { uint8_t start, count; } s_strip_sides[4] = {
    { T2_LED_TOP_START,    T2_LED_TOP_COUNT    },  /* slot 0: top    (LED2..LED5)  */
    { T2_LED_RIGHT_START,  T2_LED_RIGHT_COUNT  },  /* slot 1: right  (LED6..LED8)  */
    { T2_LED_BOTTOM_START, T2_LED_BOTTOM_COUNT },  /* slot 2: bottom (LED9..LED12) */
    { T2_LED_LEFT_START,   T2_LED_LEFT_COUNT   },  /* slot 3: left   (LED13..LED16) */
};
static volatile uint16_t s_max_ma = T2_PWR_USBC_SAFE_LED_MA_MAX;
static volatile float s_user_bright = 0.70f;
/* "Dim the lights" at night lasts until morning, then the usual brightness comes back */
static volatile float s_usual_bright = 0.70f;
static volatile int64_t s_dim_until = 0;    /* Unix time; 0 = not dimmed for the night */
static volatile int64_t s_wake_flash_us = 0;
static volatile bool s_forced_off = false;   /* Set before reboot: render loop stops writing */

static inline float clampf(float x, float lo, float hi)
{
    return (x < lo) ? lo : ((x > hi) ? hi : x);
}

static inline float smoothstep(float x)
{
    x = clampf(x, 0.0f, 1.0f);
    return x * x * (3.0f - 2.0f * x);
}

static inline rgb_t rgb_scale(rgb_t c, float k)
{
    return (rgb_t){ c.r * k, c.g * k, c.b * k };
}

static inline rgb_t rgb_mix(rgb_t a, rgb_t b, float k)
{
    k = clampf(k, 0.0f, 1.0f);
    return (rgb_t){
        a.r + (b.r - a.r) * k,
        a.g + (b.g - a.g) * k,
        a.b + (b.b - a.b) * k,
    };
}

/* Circular wrap-around distance on [0, 1) */
static inline float circ_dist(float a, float b)
{
    float d = fabsf(a - b);
    return (d > 0.5f) ? (1.0f - d) : d;
}

static rgb_t light_color(uint8_t mode, int i)
{
    if (mode == T2_LIGHT_NIGHT) return C_NIGHT_LIGHT;
    if (mode == T2_LIGHT_OFF) return (rgb_t){ 0.0f, 0.0f, 0.0f };
    float ch[3];
    for (int c = 0; c < 3; c++) {
        /* A fraction means that share of the LEDs get one more step: LED i gets
         * floor((i+1)f) - floor(i f) extra */
        float f = s_glow_raw[c] - floorf(s_glow_raw[c]);
        float v = floorf(s_glow_raw[c]) + floorf((i + 1) * f + 0.5f) - floorf(i * f + 0.5f);
        /* Undo the output gamma so the LED gets exactly v (at full user brightness) */
        ch[c] = (v > 0.0f) ? powf(v / 255.0f, 1.0f / 2.2f) : 0.0f;
    }
    return (rgb_t){ ch[0], ch[1], ch[2] };
}

static float blocked_pulse(float t)
{
    return 0.25f + 0.75f * (0.5f - 0.5f * cosf(2.0f * (float)M_PI * t / 1.6f));     /* as in the Junto app */
}

static void render_scene(const t2_status_t *s, float t, float age, float wake_age,
                         float *lvl_smooth, rgb_t out[T2_LED_COUNT])
{
    memset(out, 0, sizeof(rgb_t) * T2_LED_COUNT);

    /* Fast-path instant wake bloom (< 10 ms from wake word hit!) overrides briefly */
    if (wake_age >= 0.0f && wake_age < 0.32f) {
        float radius = smoothstep(wake_age / 0.24f) * 1.15f;
        rgb_t col = rgb_mix(C_BLUE, C_CYAN, smoothstep(wake_age / 0.30f));
        for (int i = 0; i < T2_LED_COUNT; i++) {
            float b = smoothstep((radius - s_geom[i].dist_top) * 4.5f + 0.35f);
            out[i] = rgb_scale(col, 0.25f + 0.75f * b);
        }
        return;
    }

    t2_device_state_t scene = s->state;
    /* Nothing ever clears ERROR, so after its flash + fade show the idle scene again (mute ring,
     * offline dot, timers) instead of a dark ring forever */
    if (scene == T2_STATE_ERROR && age >= 1.75f) {
        scene = T2_STATE_IDLE;
    }

    switch (scene) {
        case T2_STATE_BOOT: {
            float fade_in = clampf(age * 2.5f, 0.0f, 1.0f);
            for (int i = 0; i < T2_LED_COUNT; i++) {
                float h = fmodf(s_geom[i].angle_01 + t * 0.55f, 1.0f);
                out[i].r = (0.5f + 0.5f * cosf(2.0f * (float)M_PI * h)) * 0.65f * fade_in;
                out[i].g = (0.5f + 0.5f * cosf(2.0f * (float)M_PI * (h + 0.333f))) * 0.65f * fade_in;
                out[i].b = (0.5f + 0.5f * cosf(2.0f * (float)M_PI * (h + 0.667f))) * 0.65f * fade_in;
            }
            return;
        }

        case T2_STATE_LISTENING: {
            float target = s->mic_rms;
            *lvl_smooth += ((target > *lvl_smooth) ? 0.55f : 0.12f) * (target - *lvl_smooth);
            rgb_t col = (s->tint == T2_TINT_WAITING) ? C_AMBER : C_CYAN;
            float pulse = 0.05f * sinf(t * 3.5f);
            for (int i = 0; i < T2_LED_COUNT; i++) {
                float reach = 0.20f + (*lvl_smooth) * 0.90f;
                float swell = smoothstep((reach - s_geom[i].dist_top) * 3.0f + 0.25f);
                float k = 0.18f + 0.82f * swell * (0.35f + 0.65f * (*lvl_smooth)) + pulse;
                out[i] = rgb_scale(col, clampf(k, 0.0f, 1.0f));
            }
            return;
        }

        case T2_STATE_TRANSCRIBING: {
            for (int i = 0; i < T2_LED_COUNT; i++) {
                float w = 0.5f + 0.5f * sinf(2.0f * (float)M_PI * (s_geom[i].angle_01 * 2.0f - t * 2.0f));
                rgb_t col = rgb_mix(C_CYAN, C_BLUE, w);
                out[i] = rgb_scale(col, 0.20f + 0.80f * w * w);
            }
            return;
        }

        case T2_STATE_THINKING:
        case T2_STATE_WORKING: {
            /* Smooth 360-degree circular comet around the perimeter ring */
            rgb_t col = (s->state == T2_STATE_WORKING) ? C_GOLD : C_VIOLET;
            float head = fmodf(t * 0.95f, 1.0f);
            float tail = fmodf(head + 0.88f, 1.0f);
            for (int i = 0; i < T2_LED_COUNT; i++) {
                float d1 = circ_dist(s_geom[i].angle_01, head);
                float d2 = circ_dist(s_geom[i].angle_01, tail);
                float blob = expf(-(d1 / 0.11f) * (d1 / 0.11f));
                float tr   = 0.40f * expf(-(d2 / 0.17f) * (d2 / 0.17f));
                float k = 0.07f + 0.93f * ((blob > tr) ? blob : tr);
                out[i] = rgb_scale(col, k);
            }
            return;
        }

        case T2_STATE_SPEAKING: {
            float target = s->spk_rms;
            *lvl_smooth += ((target > *lvl_smooth) ? 0.65f : 0.18f) * (target - *lvl_smooth);
            rgb_t col = C_BLUE;
            if (s->tint == T2_TINT_DONE)    col = C_GREEN;
            if (s->tint == T2_TINT_WAITING) col = C_AMBER;
            if (s->tint == T2_TINT_FAILED)  col = C_RED;

            /* Whole ring pulses together with Franklin's voice: a steady glow between words,
             * rising to full on loud syllables */
            float k = 0.18f + 0.82f * smoothstep(*lvl_smooth * 1.15f);
            for (int i = 0; i < T2_LED_COUNT; i++) {
                out[i] = rgb_scale(col, clampf(k, 0.0f, 1.0f));
            }
            return;
        }

        case T2_STATE_ERROR: {
            float k = 0.0f;
            if (age < 0.75f) {
                k = (fmodf(age, 0.36f) < 0.18f) ? 0.90f : 0.0f;
            } else {
                k = clampf(1.0f - (age - 0.75f), 0.0f, 1.0f) * 0.55f;
            }
            for (int i = 0; i < T2_LED_COUNT; i++) {
                out[i] = rgb_scale(C_RED, k);
            }
            return;
        }

        case T2_STATE_ALARM: {
            float freq = s->timer_ringing ? 1.7f : 1.0f;
            float p = sinf((float)M_PI * t * freq);
            p = p * p;
            rgb_t col = s->timer_ringing ? C_GOLD : C_ORANGE;
            for (int i = 0; i < T2_LED_COUNT; i++) {
                out[i] = rgb_scale(col, 0.15f + 0.85f * p);
            }
            return;
        }

        case T2_STATE_SETUP: {
            float head = fmodf(t * 0.65f, 1.0f);
            for (int i = 0; i < T2_LED_COUNT; i++) {
                float d = circ_dist(s_geom[i].angle_01, head);
                float k = 0.05f + 0.75f * expf(-(d / 0.09f) * (d / 0.09f));
                out[i] = rgb_scale(C_AMBER, k);
            }
            return;
        }

        case T2_STATE_IDLE:
        default: {
            float breathe = 0.5f - 0.5f * cosf(2.0f * (float)M_PI * t / 3.0f);
            /* A failed task is a brief red flash, never a permanent ring. The flash starts when
             * both the failure and the idle scene are current (a failure that arrives while T2 is
             * still working/speaking shows when it returns to idle), then clears the stale state. */
            int64_t failed_since_us = s->task_since_us;
            if (s->state_since_us > failed_since_us) failed_since_us = s->state_since_us;
            float failed_age = (float)(esp_timer_get_time() - failed_since_us) / 1e6f;
            bool failed_pulse = (s->task_state == T2_TASK_FAILED && failed_age < 1.75f);
            if (s->task_state == T2_TASK_FAILED && !failed_pulse) {
                t2_status_set_task(T2_TASK_NONE, 0.0f);
            }

            /* "Good night" and "lights off" mean dark. What the user's agents are up to can wait: their lights are
             * there when T2's come back, in the morning or when the user talks to it. (Mute has an LED of its own.) */
            if (s_light_mode == T2_LIGHT_OFF) {
                const float p = smoothstep((float)(esp_timer_get_time() - s_light_change_us) / (s_light_fade_s * 1e6f + 1.0f));
                for (int i = 0; i < T2_LED_COUNT; i++) {
                    out[i] = rgb_scale(light_color(s_light_prev, i), 1.0f - p);
                }
                return;
            }

            /* Priority 1: Hardware mic mute always wins (privacy first!) */
            if (s->muted) {
                for (int i = 0; i < T2_LED_COUNT; i++) {
                    out[i] = rgb_scale(C_RED, 0.22f);
                }
            } else if (s->task_state == T2_TASK_BLOCKED) {
                for (int i = 0; i < T2_LED_COUNT; i++) {
                    out[i] = rgb_scale(C_YELLOW, blocked_pulse(t));
                }
            } else if (s->task_state == T2_TASK_WAITING) {
                float head = fmodf(t * 0.75f, 1.0f);
                for (int i = 0; i < T2_LED_COUNT; i++) {
                    float d = circ_dist(s_geom[i].angle_01, head);
                    out[i] = rgb_scale(C_AMBER, 0.05f + 0.65f * expf(-(d / 0.09f) * (d / 0.09f)));
                }
            } else if (failed_pulse) {
                float k;
                if (failed_age < 0.75f) {
                    k = (fmodf(failed_age, 0.36f) < 0.18f) ? 0.55f : 0.0f;
                } else {
                    k = clampf(1.0f - (failed_age - 0.75f), 0.0f, 1.0f) * 0.35f;
                }
                for (int i = 0; i < T2_LED_COUNT; i++) {
                    out[i] = rgb_scale(C_RED, k);
                }
            } else if (s->task_state == T2_TASK_READY || s->task_state == T2_TASK_DONE) {
                for (int i = 0; i < T2_LED_COUNT; i++) {
                    out[i] = rgb_scale(C_GREEN, 0.10f + 0.45f * breathe);
                }
            } else if (s->task_state == T2_TASK_RUNNING) {
                float prog = clampf(s->task_progress, 0.08f, 1.0f);
                for (int i = 0; i < T2_LED_COUNT; i++) {
                    float frac = (float)i / (float)T2_LED_COUNT;
                    float lit = smoothstep((prog - frac) * (float)T2_LED_COUNT + 0.5f);
                    float edge = expf(-((frac - prog) * 10.0f) * ((frac - prog) * 10.0f))
                               * (0.5f + 0.5f * sinf(t * 5.0f));
                    out[i] = rgb_scale(C_VIOLET, 0.03f + 0.40f * lit + 0.35f * edge * lit);
                }
            } else if (s->timer_frac >= 0.0f) {
                /* Draining warm ring around all 15 LEDs */
                float level = 0.32f;
                if (s->timer_left_s > 0.0f && s->timer_left_s < 10.0f) {
                    level *= 0.55f + 0.45f * (0.5f + 0.5f * sinf(t * 2.0f * (float)M_PI));
                }
                for (int i = 0; i < T2_LED_COUNT; i++) {
                    float frac = (float)i / (float)T2_LED_COUNT;
                    float lit = smoothstep((s->timer_frac - frac) * (float)T2_LED_COUNT + 0.5f);
                    out[i] = rgb_scale(C_WARM, level * lit);
                }
            } else if (s->live_standby) {
                /* Live duplex follow-up window: gentle breathing cyan on the top bar */
                float k = 0.07f + 0.06f * sinf(2.0f * (float)M_PI * t / 2.2f);
                for (int i = T2_LED_TOP_START; i < T2_LED_TOP_START + T2_LED_TOP_COUNT; i++) {
                    out[i] = rgb_scale(C_CYAN, k);
                }
            } else {
                /* Nothing going on: the soft glow, the night light or nothing, faded from the
                 * last one over the requested time */
                float p = 1.0f;
                if (s_light_fade_s > 0.0f) {
                    p = smoothstep((float)(esp_timer_get_time() - s_light_change_us)
                                   / (s_light_fade_s * 1e6f));
                }
                for (int i = 0; i < T2_LED_COUNT; i++) {
                    out[i] = rgb_mix(light_color(s_light_prev, i), light_color(s_light_mode, i), p);
                }
            }

            /* Offline status dot on LED2 (top-left) when Wi-Fi or Core is disconnected */
            if (!s->wifi_connected || !s->core_connected) {
                out[0] = rgb_scale(C_GOLD, 0.12f);
            }
            return;
        }
    }
}

/**
 * Vertical volume overlay on the LEFT strip (LED13..LED16, indices 11..14, bottom->top)
 * directly between SW4 (Volume Down, bottom-left) and SW3 (Volume Up, top-left)!
 */
static void apply_volume_overlay(const t2_status_t *s, int64_t now_us, rgb_t frame[T2_LED_COUNT])
{
    if (s->volume_changed_us == 0) return;
    float age = (float)(now_us - s->volume_changed_us) / 1e6f;
    if (age < 0.0f || age >= 1.6f) return;

    float k = (age < 1.25f) ? 1.0f : (1.0f - (age - 1.25f) / 0.35f);
    k = clampf(k, 0.0f, 1.0f);

    /* Dim non-left LEDs slightly so the vertical volume bar stands out cleanly */
    for (int i = 0; i < T2_LED_COUNT; i++) {
        if (i < T2_LED_LEFT_START || i >= T2_LED_LEFT_START + T2_LED_LEFT_COUNT) {
            frame[i] = rgb_scale(frame[i], 1.0f - 0.55f * k);
        }
    }

    /* Map 0..100% smoothly across the 4 vertical left-side LEDs (LED13 bottom -> LED16 top) */
    float fill_leds = ((float)s->volume_pct / 100.0f) * (float)T2_LED_LEFT_COUNT;
    for (int pos = 0; pos < T2_LED_LEFT_COUNT; pos++) {
        int idx = T2_LED_LEFT_START + pos; /* 11=bottom (Vol-) .. 14=top (Vol+) */
        float frac = clampf(fill_leds - (float)pos, 0.0f, 1.0f);
        /* Bright cyan for the lit segment (white vanished against the white case), faint track */
        rgb_t bar = rgb_scale(C_CYAN, 0.04f + 0.90f * smoothstep(frac));
        frame[idx] = rgb_mix(frame[idx], bar, k);
    }
}

/**
 * Agent light-strip overlay: recolors the LED sides owned by agents (working = a comet cycling
 * along that side in the agent's color, done = green breathing, failed = red, blocked = yellow pulse). Assigned sides
 * at rest show the normal ring color — every side stays the same unless an agent is active.
 * Runs while idle (including muted: the mute-red ring must not cover an active strip).
 */
static void apply_strip_overlay(const t2_status_t *s, float t, rgb_t frame[T2_LED_COUNT])
{
    if (s->state != T2_STATE_IDLE || s_light_mode == T2_LIGHT_OFF) return;
    for (int slot = 0; slot < 4; slot++) {
        if (!s_strips[slot].assigned) continue;
        uint8_t state = s_strips[slot].state;
        if (state == T2_STRIP_IDLE) continue;
        rgb_t agent = { s_strips[slot].r / 255.0f, s_strips[slot].g / 255.0f, s_strips[slot].b / 255.0f };
        int start = s_strip_sides[slot].start;
        int count = s_strip_sides[slot].count;
        if (state == T2_STRIP_WORKING) {
            /* A comet cycles along just this agent's side while it works. */
            float head = fmodf(t * 1.15f, 1.0f) * (float)count;
            for (int j = 0; j < count; j++) {
                float d = fabsf((float)j + 0.5f - head);
                if (d > (float)count / 2.0f) d = (float)count - d;
                float glow = expf(-(d / 0.85f) * (d / 0.85f));
                frame[start + j] = rgb_scale(agent, 0.10f + 0.85f * glow);
            }
            continue;
        }
        rgb_t col;
        float k;
        if (state == T2_STRIP_DONE) {
            float breathe = 0.5f - 0.5f * cosf(2.0f * (float)M_PI * t / 1.8f);
            col = C_GREEN;
            k = 0.30f + 0.70f * breathe;
        } else if (state == T2_STRIP_BLOCKED) {
            col = C_YELLOW;
            k = blocked_pulse(t);
        } else {   /* T2_STRIP_FAILED */
            float pulse = 0.5f + 0.5f * sinf(2.0f * (float)M_PI * t / 1.2f);
            col = C_RED;
            k = 0.22f + 0.55f * pulse;
        }
        for (int i = start; i < start + count; i++) {
            frame[i] = rgb_scale(col, k);
        }
    }
}

static void write_frame_with_power_cap(const rgb_t frame[T2_LED_COUNT], float bright_cap, float max_ma)
{
    uint8_t px[T2_LED_COUNT][3];
    float est_ma = 0.0f;

    for (int i = 0; i < T2_LED_COUNT; i++) {
        float c[3] = { clampf(frame[i].r, 0.0f, 1.0f),
                       clampf(frame[i].g, 0.0f, 1.0f),
                       clampf(frame[i].b, 0.0f, 1.0f) };
        for (int ch = 0; ch < 3; ch++) {
            float g = powf(c[ch], 2.2f) * bright_cap * 255.0f + 0.5f;
            uint8_t v = (g >= 255.0f) ? 255 : (uint8_t)g;
            if (v == 0 && c[ch] > 0.05f) v = 1; /* Keep dim night states barely visible */
            px[i][ch] = v;
            est_ma += ((float)v / 255.0f) * LED_MA_PER_CH_FULL;
        }
    }

    /* Enforce the current cap (USB-C CC tier, tightened while speaking) dynamically per frame */
    if (est_ma > max_ma && est_ma > 0.1f) {
        float scale = max_ma / est_ma;
        for (int i = 0; i < T2_LED_COUNT; i++) {
            px[i][0] = (uint8_t)(px[i][0] * scale);
            px[i][1] = (uint8_t)(px[i][1] * scale);
            px[i][2] = (uint8_t)(px[i][2] * scale);
        }
    }

    for (int i = 0; i < T2_LED_COUNT; i++) {
        led_strip_set_pixel(s_strip, i, px[i][0], px[i][1], px[i][2]);
    }
    led_strip_refresh(s_strip);
}

static void leds_task(void *arg)
{
    (void)arg;
    rgb_t prev[T2_LED_COUNT] = {0};
    rgb_t from[T2_LED_COUNT] = {0};
    rgb_t cur[T2_LED_COUNT]  = {0};
    t2_device_state_t last_state = T2_STATE_BOOT;
    int64_t fade_start_us = esp_timer_get_time();
    int64_t t0_us = fade_start_us;
    float lvl_smooth = 0.0f;

    while (true) {
        uint32_t bits = 0;
        /* Wait at most 16 ms (60 fps), OR wake immediately in microseconds on wake/state change! */
        xTaskNotifyWait(0, UINT32_MAX, &bits, pdMS_TO_TICKS(LED_PERIOD_MS));

        int64_t now_us = esp_timer_get_time();
        t2_status_t st;
        t2_status_get(&st);

        if (st.state != last_state) {
            memcpy(from, prev, sizeof(from));
            fade_start_us = now_us;
            last_state = st.state;
        }

        float t = (float)(now_us - t0_us) / 1e6f;
        float age = (float)(now_us - st.state_since_us) / 1e6f;
        float wake_age = (s_wake_flash_us > 0) ? ((float)(now_us - s_wake_flash_us) / 1e6f) : -1.0f;

        render_scene(&st, t, age, wake_age, &lvl_smooth, cur);

        /* Cross-fade smoothly (220 ms), EXCEPT instant wake bloom & listening transition! */
        float fade = clampf((float)(now_us - fade_start_us) / 220000.0f, 0.0f, 1.0f);
        if (fade < 1.0f && st.state != T2_STATE_LISTENING && !(wake_age >= 0.0f && wake_age < 0.35f)) {
            for (int i = 0; i < T2_LED_COUNT; i++) {
                cur[i] = rgb_mix(from[i], cur[i], fade);
            }
        }

        apply_strip_overlay(&st, t, cur);
        apply_volume_overlay(&st, now_us, cur);
        memcpy(prev, cur, sizeof(prev));

        float bright = st.night_mode ? 0.08f : s_user_bright;
        if (s_forced_off) {
            continue;
        }
        /* The speaker amp's peaks line up with the ring's loudest pulses: at high volume the two
         * together dipped the rail enough to flip the hardware mute latch mid-reply. While
         * speaking, give the ring less of the budget the louder the volume (85% -> 35%). */
        float max_ma = (float)s_max_ma;
        if (st.state == T2_STATE_SPEAKING) {
            max_ma *= clampf(1.20f - (float)st.volume_pct / 100.0f, 0.35f, 1.0f);
        }
        write_frame_with_power_cap(cur, bright, max_ma);
    }
}

esp_err_t t2_leds_init(uint16_t max_current_ma, float user_brightness)
{
    s_max_ma = max_current_ma;
    s_user_bright = s_usual_bright = clampf(user_brightness, 0.05f, 1.0f);
    nvs_handle_t h;
    if (nvs_open("t2leds", NVS_READONLY, &h) == ESP_OK) {
        uint8_t m = 0;
        if (nvs_get_u8(h, "light", &m) == ESP_OK && m <= T2_LIGHT_OFF) {
            s_light_mode = s_light_prev = m;
        }
        nvs_get_i64(h, "until", &s_off_until);
        int64_t dim_until = 0;
        uint8_t dim = 0;
        if (nvs_get_i64(h, "dim_until", &dim_until) == ESP_OK && dim_until > 0 &&
            nvs_get_u8(h, "dim", &dim) == ESP_OK) {
            s_user_bright = clampf((float)dim / 100.0f, 0.05f, 1.0f);
            s_dim_until = dim_until;
        }
        nvs_close(h);
    }

    led_strip_config_t strip_cfg = {
        .strip_gpio_num = T2_LED_DATA_GPIO,
        .max_leds = T2_LED_COUNT,
        .led_model = LED_MODEL_SK6812,
        .color_component_format = LED_STRIP_COLOR_COMPONENT_FMT_GRB,
        .flags = { .invert_out = false },
    };
    led_strip_rmt_config_t rmt_cfg = {
        .clk_src = RMT_CLK_SRC_DEFAULT,
        .resolution_hz = 10 * 1000 * 1000, /* 10 MHz = 100 ns tick */
        .mem_block_symbols = 64,
        .flags = { .with_dma = false },
    };

    esp_err_t err = led_strip_new_rmt_device(&strip_cfg, &rmt_cfg, &s_strip);
    if (err != ESP_OK) {
        ESP_LOGE(TAG, "RMT LED strip init failed: %s", esp_err_to_name(err));
        return err;
    }

    led_strip_clear(s_strip);

    /* High priority (8) on Core 0 so wake bloom fires within ~2 ms even while Core 1 runs ESP-SR */
    xTaskCreatePinnedToCore(leds_task, "t2_leds", 4096, NULL, 8, &s_led_task, 0);
    ESP_LOGI(TAG, "15-LED SK6812 ring ready on GPIO%d (cap=%u mA)", T2_LED_DATA_GPIO, max_current_ma);
    return ESP_OK;
}

void t2_leds_set_power_budget(uint16_t max_current_ma)
{
    s_max_ma = max_current_ma;
    t2_leds_notify_change();
}

void t2_leds_set_light_mode(t2_light_mode_t mode, float fade_s)
{
    if (mode > T2_LIGHT_OFF) return;
    s_light_prev = s_light_mode;
    s_light_fade_s = (fade_s > 0.0f) ? fade_s : 0.25f;
    s_light_change_us = esp_timer_get_time();
    s_light_mode = (uint8_t)mode;
    nvs_handle_t h;
    if (nvs_open("t2leds", NVS_READWRITE, &h) == ESP_OK) {
        nvs_set_u8(h, "light", (uint8_t)mode);
        nvs_commit(h);
        nvs_close(h);
    }
    ESP_LOGI(TAG, "Lights: %s (fade %.1f s)",
             mode == T2_LIGHT_NIGHT ? "night light" : (mode == T2_LIGHT_OFF ? "off" : "glow"),
             s_light_fade_s);
    t2_leds_notify_change();
}

void t2_leds_set_off_until(int64_t unix_s)
{
    s_off_until = unix_s;
    nvs_handle_t h;
    if (nvs_open("t2leds", NVS_READWRITE, &h) == ESP_OK) {
        nvs_set_i64(h, "until", unix_s);
        nvs_commit(h);
        nvs_close(h);
    }
}

static void save_dim(uint8_t pct, int64_t until)
{
    nvs_handle_t h;
    if (nvs_open("t2leds", NVS_READWRITE, &h) != ESP_OK) return;
    nvs_set_u8(h, "dim", pct);
    nvs_set_i64(h, "dim_until", until);
    nvs_commit(h);
    nvs_close(h);
}

void t2_leds_dim_until(float brightness, int64_t unix_s)
{
    s_user_bright = clampf(brightness, 0.05f, 1.0f);
    s_dim_until = unix_s;
    save_dim((uint8_t)lroundf(s_user_bright * 100.0f), unix_s);
    t2_leds_notify_change();
}

float t2_leds_get_brightness(bool *for_tonight)
{
    if (for_tonight) *for_tonight = s_dim_until != 0;
    return s_user_bright;
}

void t2_leds_check_morning(int64_t now_s)
{
    if (s_dim_until != 0 && now_s >= s_dim_until) {
        ESP_LOGI(TAG, "Morning: brightness back to %d%%", (int)lroundf(s_usual_bright * 100.0f));
        t2_leds_set_brightness(s_usual_bright);
    }
    if (s_light_mode != T2_LIGHT_OFF) return;
    if (s_off_until == 0) {
        time_t now = (time_t)now_s;
        struct tm t;
        localtime_r(&now, &t);
        if (t.tm_hour >= 6) t.tm_mday++;
        t.tm_hour = 6;
        t.tm_min = t.tm_sec = 0;
        t.tm_isdst = -1;
        t2_leds_set_off_until((int64_t)mktime(&t));
    }
    if (now_s >= s_off_until) {
        ESP_LOGI(TAG, "Good morning");
        t2_leds_set_light_mode(T2_LIGHT_GLOW, 20.0f);
    }
}

t2_light_mode_t t2_leds_get_light_mode(void)
{
    return (t2_light_mode_t)s_light_mode;
}

void t2_leds_set_glow(float r, float g, float b)
{
    s_glow_raw[0] = clampf(r, 0.0f, 255.0f);
    s_glow_raw[1] = clampf(g, 0.0f, 255.0f);
    s_glow_raw[2] = clampf(b, 0.0f, 255.0f);
}

void t2_leds_get_glow(float out[3])
{
    out[0] = s_glow_raw[0]; out[1] = s_glow_raw[1]; out[2] = s_glow_raw[2];
}

void t2_leds_set_brightness(float user_brightness)
{
    s_user_bright = s_usual_bright = clampf(user_brightness, 0.05f, 1.0f);
    if (s_dim_until != 0) {
        s_dim_until = 0;
        save_dim(0, 0);
    }
    t2_leds_notify_change();
}

void t2_leds_set_strip(int slot, bool assigned, uint8_t r, uint8_t g, uint8_t b)
{
    if (slot < 0 || slot >= 4) return;
    bool changed = s_strips[slot].assigned != assigned
                || (assigned && (s_strips[slot].r != r || s_strips[slot].g != g || s_strips[slot].b != b));
    s_strips[slot].assigned = assigned;
    s_strips[slot].r = r;
    s_strips[slot].g = g;
    s_strips[slot].b = b;
    if (!assigned || changed) {
        s_strips[slot].state = T2_STRIP_IDLE;
    }
    t2_leds_notify_change();
}

void t2_leds_set_strip_state(int slot, t2_strip_state_t state)
{
    if (slot < 0 || slot >= 4) return;
    if (!s_strips[slot].assigned) return;
    if ((int)state < T2_STRIP_IDLE || (int)state > T2_STRIP_BLOCKED) state = T2_STRIP_IDLE;
    s_strips[slot].state = (uint8_t)state;
    t2_leds_notify_change();
}

void t2_leds_clear_strip_states(void)
{
    for (int slot = 0; slot < 4; slot++) {
        s_strips[slot].state = T2_STRIP_IDLE;
    }
    t2_leds_notify_change();
}

bool t2_leds_strip_finished(void)
{
    for (int slot = 0; slot < 4; slot++) {
        if (s_strips[slot].assigned && (s_strips[slot].state == T2_STRIP_DONE || s_strips[slot].state == T2_STRIP_FAILED)) return true;
    }
    return false;
}

void t2_leds_trigger_wake_instant(void)
{
    s_wake_flash_us = esp_timer_get_time();
    if (s_led_task) {
        xTaskNotify(s_led_task, NOTIFY_WAKE, eSetBits);
    }
}

void t2_leds_notify_change(void)
{
    if (s_led_task) {
        xTaskNotify(s_led_task, NOTIFY_CHANGE, eSetBits);
    }
}

void t2_leds_off(void)
{
    /* SK6812s latch their last colour through a reset, so stop the render loop first or it
     * repaints within 16 ms and the ring stays lit until the next boot clears it */
    s_forced_off = true;
    if (s_strip) {
        vTaskDelay(pdMS_TO_TICKS(LED_PERIOD_MS + 4));
        led_strip_clear(s_strip);
    }
}
