/**
 * @file t2_timers.h
 * @brief Timers, alarms and reminders. T2 keeps them itself, saved to flash, so they survive a power
 *        cut and don't depend on which Core (or whether any Core) is connected when they're due.
 */

#pragma once

#include <stdbool.h>
#include <stdint.h>
#include "esp_err.h"

#ifdef __cplusplus
extern "C" {
#endif

#define T2_TIMERS_MAX   16

typedef enum {
    T2_KIND_TIMER = 0,
    T2_KIND_ALARM,
    T2_KIND_REMINDER,
    T2_KIND_COUNT
} t2_timer_kind_t;

/* Something for Core to say: a reminder that's due, or an alarm or timer missed while T2 was off.
 * Return false if there's no Core to say it; T2 keeps it and tries again. */
typedef bool (*t2_timer_say_cb_t)(uint32_t id, t2_timer_kind_t kind, const char *label, int late_s, void *ctx);
/* The list changed (added, cancelled, rang) */
typedef void (*t2_timer_change_cb_t)(void *ctx);

esp_err_t t2_timers_init(t2_timer_say_cb_t say, t2_timer_change_cb_t changed, void *ctx);

/* `at` is Unix time, or 0 to count `seconds` from now. `days` repeats: bit 0 = Sunday, 0 = once. */
bool t2_timers_add(t2_timer_kind_t kind, const char *label, int seconds, int64_t at, uint8_t days);
/* By id, or (id 0) every one of `kind` (-1 = any) with that label (NULL or "" = any). Returns how many. */
int t2_timers_cancel(uint32_t id, int kind, const char *label);
/* A running timer: `seconds` left from now (0 = as it is), and `pause` 1 to stop its countdown, 0 to go on, -1 as it is */
bool t2_timers_change(uint32_t id, int seconds, int pause);
/* Core said it out loud */
void t2_timers_said(uint32_t id);

bool t2_timers_is_ringing(void);
void t2_timers_dismiss_ringing(void);

/* T2 has no clock battery: the time comes from Core or the internet. `tz` is a POSIX TZ string. */
void t2_timers_set_clock(int64_t unix_s, const char *tz);

/* {"type":"timers","items":[...]}; free() it */
char *t2_timers_json(void);

const char *t2_timers_kind_name(t2_timer_kind_t kind);
int t2_timers_kind_from(const char *name);      /* -1 if unknown */

#ifdef __cplusplus
}
#endif
