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

esp_err_t t2_wifi_init(t2_wifi_cb_t on_change, void *ctx);
esp_err_t t2_wifi_connect_sta(const char *ssid, const char *pass);
esp_err_t t2_wifi_start_setup_portal(void);
void t2_wifi_stop_setup_portal(void);
bool t2_wifi_is_connected(void);
bool t2_wifi_is_setup_active(void);

/**
 * Scan nearby 2.4 GHz Wi-Fi networks and write JSON:
 *   {"networks":[{"ssid":"...","rssi":-54,"auth":true}, ...]}
 */
esp_err_t t2_wifi_scan_json(char *out_buf, size_t out_len);

#ifdef __cplusplus
}
#endif
