/**
 * @file t2_wifi.h
 * @brief Wi-Fi STA (low-latency PS-OFF), SNTP time sync, and SoftAP web setup portal.
 */

#pragma once

#include <stdbool.h>
#include <stddef.h>
#include "esp_err.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef void (*t2_wifi_cb_t)(bool connected, void *ctx);

/* Remembered Wi-Fi networks in NVS (MRU order). Kept small enough to be effectively free:
 * 8 * 128 bytes + header, allocated in PSRAM by t2_wifi_init(). */
#define T2_WIFI_MAX_PROFILES 8

esp_err_t t2_wifi_init(t2_wifi_cb_t on_change, void *ctx);
esp_err_t t2_wifi_connect_sta(const char *ssid, const char *pass);
esp_err_t t2_wifi_connect_saved(void);
esp_err_t t2_wifi_start_setup_portal(void);
void t2_wifi_stop_setup_portal(void);
bool t2_wifi_is_connected(void);
bool t2_wifi_is_setup_active(void);

/* Remembered network list (for `wifi list` / `t2cfg get` and management) */
int t2_wifi_profile_count(void);
bool t2_wifi_profile_ssid(int index, char *out, size_t out_len);
bool t2_wifi_current_ssid(char *out, size_t out_len);
int t2_wifi_forget_profile(const char *ssid);

/**
 * Scan nearby 2.4 GHz Wi-Fi networks and write JSON:
 *   {"networks":[{"ssid":"...","rssi":-54,"auth":true}, ...]}
 */
esp_err_t t2_wifi_scan_json(char *out_buf, size_t out_len);

#ifdef __cplusplus
}
#endif
