/**
 * @file t2_wifi.c
 * @brief Wi-Fi STA (WIFI_PS_NONE for minimal voice jitter), SNTP, and SoftAP setup portal.
 */

#include "t2_wifi.h"
#include "t2_leds.h"
#include "t2_state.h"

#include <ctype.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "cJSON.h"
#include "esp_event.h"
#include "esp_http_server.h"
#include "esp_log.h"
#include "esp_netif.h"
#include "esp_sntp.h"
#include "esp_wifi.h"
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"

static const char *TAG = "t2_wifi";

static t2_wifi_cb_t s_cb = NULL;
static void *s_ctx = NULL;
static volatile bool s_connected = false;
static volatile bool s_setup_active = false;
static volatile bool s_sta_wanted = false;   /* An SSID has been configured and we should (re)connect */
static volatile bool s_scanning = false;     /* Pause auto-reconnect while a scan runs */
static int s_retry_count = 0;
static httpd_handle_t s_httpd = NULL;
static esp_netif_t *s_sta_netif = NULL;
static esp_netif_t *s_ap_netif = NULL;

static const char SETUP_HTML[] =
    "<!doctype html><html><head><meta name=viewport content='width=device-width,initial-scale=1'>"
    "<title>T2 Setup</title><style>body{font-family:system-ui;background:#111;color:#eee;max-width:420px;margin:32px auto;padding:0 16px}"
    "input,select,button{width:100%;box-sizing:border-box;padding:10px;margin:6px 0 14px;border-radius:8px;border:1px solid #333;background:#1d1d1d;color:#fff;font-size:15px}"
    "button{background:#0af;color:#000;font-weight:700;border:none;cursor:pointer}</style></head><body>"
    "<h2>T2 Setup</h2><form method=POST action=/save>"
    "<label>Wi-Fi SSID (2.4 GHz)</label><input name=ssid required>"
    "<label>Wi-Fi Password</label><input name=pass type=password>"
    "<label>Franklin Core URL</label><input name=core placeholder='ws://franklin.local:8790/ws'>"
    "<label>Core Token (optional)</label><input name=tok>"
    "<button type=submit>Save & Connect</button></form></body></html>";

static void url_decode(char *dst, const char *src, size_t max_len)
{
    size_t j = 0;
    for (size_t i = 0; src[i] && j + 1 < max_len; i++) {
        if (src[i] == '+') {
            dst[j++] = ' ';
        } else if (src[i] == '%' && isxdigit((unsigned char)src[i + 1]) && isxdigit((unsigned char)src[i + 2])) {
            char hex[3] = { src[i + 1], src[i + 2], 0 };
            dst[j++] = (char)strtol(hex, NULL, 16);
            i += 2;
        } else {
            dst[j++] = src[i];
        }
    }
    dst[j] = '\0';
}

static bool form_get_field(const char *body, const char *key, char *out, size_t out_len)
{
    size_t klen = strlen(key);
    const char *p = body;
    while (p && *p) {
        if (strncmp(p, key, klen) == 0 && p[klen] == '=') {
            p += klen + 1;
            const char *end = strchr(p, '&');
            size_t len = end ? (size_t)(end - p) : strlen(p);
            char raw[256];
            if (len >= sizeof(raw)) len = sizeof(raw) - 1;
            memcpy(raw, p, len);
            raw[len] = '\0';
            url_decode(out, raw, out_len);
            return true;
        }
        p = strchr(p, '&');
        if (p) p++;
    }
    return false;
}

static esp_err_t http_get_root(httpd_req_t *req)
{
    httpd_resp_set_type(req, "text/html");
    return httpd_resp_send(req, SETUP_HTML, HTTPD_RESP_USE_STRLEN);
}

/* httpd_stop() must not run on the httpd task itself (it waits for that task to exit), so the
 * "save" handler hands the portal shutdown + STA connect to this short-lived task. */
static void portal_finish_task(void *arg)
{
    (void)arg;
    vTaskDelay(pdMS_TO_TICKS(500)); /* let the "Saved!" page reach the phone first */
    t2_wifi_stop_setup_portal();
    t2_config_t cfg;
    t2_config_get(&cfg);
    t2_wifi_connect_sta(cfg.wifi_ssid, cfg.wifi_pass);
    vTaskDelete(NULL);
}

static esp_err_t http_post_save(httpd_req_t *req)
{
    char body[512] = {0};
    int len = httpd_req_recv(req, body, sizeof(body) - 1);
    if (len <= 0) {
        httpd_resp_send_err(req, HTTPD_400_BAD_REQUEST, "Empty body");
        return ESP_FAIL;
    }
    body[len] = '\0';

    t2_config_t cfg;
    t2_config_get(&cfg);
    char tmp[192];
    if (form_get_field(body, "ssid", tmp, sizeof(cfg.wifi_ssid)) && tmp[0]) {
        strncpy(cfg.wifi_ssid, tmp, sizeof(cfg.wifi_ssid) - 1);
    }
    if (form_get_field(body, "pass", tmp, sizeof(cfg.wifi_pass))) {
        strncpy(cfg.wifi_pass, tmp, sizeof(cfg.wifi_pass) - 1);
    }
    if (form_get_field(body, "core", tmp, sizeof(cfg.core_url)) && tmp[0]) {
        strncpy(cfg.core_url, tmp, sizeof(cfg.core_url) - 1);
    }
    if (form_get_field(body, "tok", tmp, sizeof(cfg.core_token)) && tmp[0]) {
        strncpy(cfg.core_token, tmp, sizeof(cfg.core_token) - 1);
    }
    t2_config_set(&cfg);

    httpd_resp_set_type(req, "text/html");
    httpd_resp_send(req, "<html><body style='background:#111;color:#eee;font-family:system-ui;padding:32px'>"
                         "<h3>Saved! Connecting to Wi-Fi...</h3></body></html>",
                    HTTPD_RESP_USE_STRLEN);

    if (xTaskCreate(portal_finish_task, "t2_portal_fin", 4096, NULL, 5, NULL) != pdPASS) {
        ESP_LOGE(TAG, "Could not start portal shutdown task");
    }
    return ESP_OK;
}

static void wifi_event_handler(void *arg, esp_event_base_t base, int32_t id, void *data)
{
    (void)arg;
    if (base == WIFI_EVENT && id == WIFI_EVENT_STA_START) {
        /* STA also gets started just to scan (no SSID yet): only connect when one is configured */
        if (s_sta_wanted && !s_scanning) esp_wifi_connect();
    } else if (base == WIFI_EVENT && id == WIFI_EVENT_STA_DISCONNECTED) {
        bool was = s_connected;
        s_connected = false;
        if (was && s_cb) s_cb(false, s_ctx);
        if (!s_setup_active && s_sta_wanted && !s_scanning) {
            s_retry_count++;
            ESP_LOGW(TAG, "Wi-Fi disconnected (retry %d), reconnecting...", s_retry_count);
            esp_wifi_connect();
        }
    } else if (base == IP_EVENT && id == IP_EVENT_STA_GOT_IP) {
        ip_event_got_ip_t *ev = (ip_event_got_ip_t *)data;
        ESP_LOGI(TAG, "Wi-Fi connected, IP: " IPSTR, IP2STR(&ev->ip_info.ip));
        s_connected = true;
        s_retry_count = 0;

        /* Start SNTP once connected so alarms/logs have real wall-clock time */
        if (!esp_sntp_enabled()) {
            esp_sntp_setoperatingmode(ESP_SNTP_OPMODE_POLL);
            esp_sntp_setservername(0, "pool.ntp.org");
            esp_sntp_init();
        }
        if (s_cb) s_cb(true, s_ctx);
    }
}

esp_err_t t2_wifi_init(t2_wifi_cb_t on_change, void *ctx)
{
    s_cb = on_change;
    s_ctx = ctx;

    ESP_ERROR_CHECK(esp_netif_init());
    ESP_ERROR_CHECK(esp_event_loop_create_default());
    s_sta_netif = esp_netif_create_default_wifi_sta();
    s_ap_netif  = esp_netif_create_default_wifi_ap();

    wifi_init_config_t cfg = WIFI_INIT_CONFIG_DEFAULT();
    ESP_ERROR_CHECK(esp_wifi_init(&cfg));

    ESP_ERROR_CHECK(esp_event_handler_instance_register(WIFI_EVENT, ESP_EVENT_ANY_ID, &wifi_event_handler, NULL, NULL));
    ESP_ERROR_CHECK(esp_event_handler_instance_register(IP_EVENT, IP_EVENT_STA_GOT_IP, &wifi_event_handler, NULL, NULL));

    /* Disable Wi-Fi power saving: saves 100+ ms latency on every voice packet */
    ESP_ERROR_CHECK(esp_wifi_set_ps(WIFI_PS_NONE));
    return ESP_OK;
}

esp_err_t t2_wifi_connect_sta(const char *ssid, const char *pass)
{
    if (!ssid || !ssid[0]) {
        ESP_LOGW(TAG, "No Wi-Fi SSID configured yet — use CLI `wifi <ssid> <pass>` or hold Vol+ & Vol- 3s");
        return ESP_ERR_INVALID_ARG;
    }

    wifi_config_t wc = {0};
    strncpy((char *)wc.sta.ssid, ssid, sizeof(wc.sta.ssid) - 1);
    if (pass) {
        strncpy((char *)wc.sta.password, pass, sizeof(wc.sta.password) - 1);
    }
    wc.sta.threshold.authmode = (pass && pass[0]) ? WIFI_AUTH_WPA2_PSK : WIFI_AUTH_OPEN;

    /* No ESP_ERROR_CHECK here: this runs from the CLI, the conductor and the portal, and a
     * transient Wi-Fi driver error must not reboot the device. */
    s_sta_wanted = true;
    esp_wifi_stop();
    esp_err_t err = esp_wifi_set_mode(WIFI_MODE_STA);
    if (err == ESP_OK) err = esp_wifi_set_config(WIFI_IF_STA, &wc);
    if (err == ESP_OK) err = esp_wifi_start();
    if (err != ESP_OK) {
        ESP_LOGE(TAG, "Wi-Fi STA start failed: %s", esp_err_to_name(err));
        return err;
    }
    esp_wifi_set_ps(WIFI_PS_NONE);
    ESP_LOGI(TAG, "Connecting to Wi-Fi SSID '%s'...", ssid);
    return ESP_OK;
}

esp_err_t t2_wifi_start_setup_portal(void)
{
    if (s_setup_active) return ESP_OK;
    s_setup_active = true;

    wifi_config_t ap = {0};
    strncpy((char *)ap.ap.ssid, "T2-Setup", sizeof(ap.ap.ssid) - 1);
    ap.ap.ssid_len = strlen("T2-Setup");
    ap.ap.max_connection = 4;
    ap.ap.authmode = WIFI_AUTH_OPEN;

    esp_wifi_stop();
    ESP_ERROR_CHECK(esp_wifi_set_mode(WIFI_MODE_AP));
    ESP_ERROR_CHECK(esp_wifi_set_config(WIFI_IF_AP, &ap));
    ESP_ERROR_CHECK(esp_wifi_start());

    httpd_config_t hcfg = HTTPD_DEFAULT_CONFIG();
    if (httpd_start(&s_httpd, &hcfg) == ESP_OK) {
        const httpd_uri_t u_root = { .uri = "/",     .method = HTTP_GET,  .handler = http_get_root };
        const httpd_uri_t u_save = { .uri = "/save", .method = HTTP_POST, .handler = http_post_save };
        httpd_register_uri_handler(s_httpd, &u_root);
        httpd_register_uri_handler(s_httpd, &u_save);
    }

    t2_status_set_state(T2_STATE_SETUP);
    t2_leds_notify_change();
    ESP_LOGI(TAG, "Setup portal active: connect to 'T2-Setup' -> http://192.168.4.1");
    return ESP_OK;
}

void t2_wifi_stop_setup_portal(void)
{
    if (!s_setup_active) return;
    s_setup_active = false;
    if (s_httpd) {
        httpd_stop(s_httpd);
        s_httpd = NULL;
    }
    t2_status_set_state(T2_STATE_IDLE);
    t2_leds_notify_change();
}

bool t2_wifi_is_connected(void)    { return s_connected; }
bool t2_wifi_is_setup_active(void) { return s_setup_active; }

esp_err_t t2_wifi_scan_json(char *out_buf, size_t out_len)
{
    if (!out_buf || out_len < 32) return ESP_ERR_INVALID_ARG;

    wifi_mode_t mode = WIFI_MODE_NULL;
    if (esp_wifi_get_mode(&mode) != ESP_OK || mode == WIFI_MODE_NULL) {
        esp_wifi_set_mode(WIFI_MODE_STA);
        esp_wifi_start();
    } else if (mode == WIFI_MODE_AP) {
        /* Setup portal is AP-only; scanning needs the STA interface too */
        esp_wifi_set_mode(WIFI_MODE_APSTA);
    }

    /* The driver refuses to scan while the STA is mid-connect (it is, constantly, when the saved
     * SSID is wrong or out of range), so pause the reconnect loop for the duration of the scan. */
    s_scanning = true;
    if (!s_connected) {
        esp_wifi_disconnect();
    }

    wifi_scan_config_t sc = {
        .ssid = NULL,
        .bssid = NULL,
        .channel = 0,
        .show_hidden = false,
    };
    esp_err_t err = esp_wifi_scan_start(&sc, true);
    s_scanning = false;
    if (err != ESP_OK) {
        ESP_LOGW(TAG, "Wi-Fi scan failed: %s", esp_err_to_name(err));
    }
    if (!s_connected && s_sta_wanted && !s_setup_active) {
        esp_wifi_connect();
    }
    cJSON *root = cJSON_CreateObject();
    cJSON *arr = cJSON_AddArrayToObject(root, "networks");

    if (err == ESP_OK) {
        uint16_t count = 16;
        wifi_ap_record_t recs[16];
        if (esp_wifi_scan_get_ap_records(&count, recs) == ESP_OK) {
            for (uint16_t i = 0; i < count; i++) {
                const char *ssid = (const char *)recs[i].ssid;
                if (!ssid[0]) continue;
                /* Deduplicate SSIDs (AP records are already sorted strongest-RSSI first) */
                bool dup = false;
                cJSON *item = NULL;
                cJSON_ArrayForEach(item, arr) {
                    const char *prev = cJSON_GetStringValue(cJSON_GetObjectItem(item, "ssid"));
                    if (prev && strcmp(prev, ssid) == 0) { dup = true; break; }
                }
                if (dup) continue;
                cJSON *obj = cJSON_CreateObject();
                cJSON_AddStringToObject(obj, "ssid", ssid);
                cJSON_AddNumberToObject(obj, "rssi", recs[i].rssi);
                cJSON_AddBoolToObject(obj, "auth", recs[i].authmode != WIFI_AUTH_OPEN);
                cJSON_AddItemToArray(arr, obj);
            }
        }
    }

    char *printed = cJSON_PrintUnformatted(root);
    cJSON_Delete(root);
    if (!printed) return ESP_ERR_NO_MEM;

    strncpy(out_buf, printed, out_len - 1);
    out_buf[out_len - 1] = '\0';
    free(printed);
    return err;
}
