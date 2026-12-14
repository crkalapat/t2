/**
 * @file t2_timers.h
 * @brief On-device countdown timers & alarms (tick & ring locally even offline).
 */

#pragma once

#include <stdbool.h>
#include "esp_err.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef void (*t2_timer_ring_cb_t)(const char *label, bool is_alarm, void *ctx);

esp_err_t t2_timers_init(t2_timer_ring_cb_t on_ring, void *ctx);
bool t2_timers_add(const char *label, int duration_s, bool is_alarm);
int t2_timers_cancel(const char *label_or_null);
void t2_timers_cancel_all(void);
bool t2_timers_is_ringing(void);
void t2_timers_dismiss_ringing(void);

#ifdef __cplusplus
}
#endif
