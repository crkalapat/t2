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
#include "esp_heap_caps.h"
#include "esp_http_server.h"
#include "esp_log.h"
#include "esp_netif.h"
#include "esp_sntp.h"
#include "esp_wifi.h"
#include "freertos/FreeRTOS.h"
#include "freertos/semphr.h"
#include "freertos/task.h"
#include "nvs.h"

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
static volatile uint32_t s_portal_gen = 0;   /* bumps on every portal start, for its watchdog */

/* Remembered Wi-Fi networks. The list lives in PSRAM and is persisted as one NVS blob in the
 * existing config namespace, so it doesn't grow t2_config_t (which is copied onto several task
 * stacks) or the tight internal heap. New/edited SSIDs go to the front; after a few seconds on one
 * network, the next connection attempt moves on to the next remembered network. */
#define WIFI_NVS_NS                 "t2_cfg"
#define WIFI_NVS_KEY                "wifi_store"
#define T2_WIFI_STORE_VERSION       1u
#define T2_WIFI_TRIES_PER_PROFILE   1   /* one failed association, then try the next SSID */

typedef struct {
    char ssid[64];
    char pass[64];
} wifi_profile_t;

typedef struct {
    uint32_t version;
    uint32_t count;
    wifi_profile_t profiles[T2_WIFI_MAX_PROFILES];
} wifi_store_t;

static SemaphoreHandle_t s_prof_lock = NULL;
static wifi_store_t *s_store = NULL;
static bool s_store_loaded = false;   /* a valid blob exists (even if it is empty) */
static int s_active = -1;             /* index of the profile currently being tried/connected */
static int s_cur_fails = 0;           /* failed attempts on s_active since the last switch */

/* The portal is an open network that accepts new credentials and a new Core URL, and the device
 * is off the home network while it runs: never leave it up unattended. */
#define SETUP_PORTAL_TIMEOUT_MS (10 * 60 * 1000)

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

static void copy_field(char *dst, size_t dst_len, const char *src)
{
    if (!dst || dst_len == 0) return;
    if (!src) {
        dst[0] = '\0';
        return;
    }
    strncpy(dst, src, dst_len - 1);
    dst[dst_len - 1] = '\0';
}

static void profile_to_wifi_config(const wifi_profile_t *p, wifi_config_t *wc)
{
    memset(wc, 0, sizeof(*wc));
    copy_field((char *)wc->sta.ssid, sizeof(wc->sta.ssid), p->ssid);
    copy_field((char *)wc->sta.password, sizeof(wc->sta.password), p->pass);
    wc->sta.threshold.authmode = p->pass[0] ? WIFI_AUTH_WPA2_PSK : WIFI_AUTH_OPEN;
}

static int find_profile_locked(const char *ssid)
{
    if (!s_store || !ssid) return -1;
    for (uint32_t i = 0; i < s_store->count; i++) {
        if (strcmp(s_store->profiles[i].ssid, ssid) == 0) return (int)i;
    }
    return -1;
}

static void profiles_save_locked(void)
{
    if (!s_store) return;
    s_store->version = T2_WIFI_STORE_VERSION;
    nvs_handle_t h;
    esp_err_t err = nvs_open(WIFI_NVS_NS, NVS_READWRITE, &h);
    if (err == ESP_OK) {
        err = nvs_set_blob(h, WIFI_NVS_KEY, s_store, sizeof(*s_store));
        if (err == ESP_OK) err = nvs_commit(h);
        nvs_close(h);
    }
    if (err != ESP_OK) {
        ESP_LOGW(TAG, "Could not save Wi-Fi list: %s", esp_err_to_name(err));
    } else {
        s_store_loaded = true;
    }
}

static void profiles_load(void)
{
    s_store = heap_caps_calloc(1, sizeof(*s_store), MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT);
    if (!s_store) s_store = calloc(1, sizeof(*s_store));
    if (!s_store) {
        ESP_LOGE(TAG, "No memory for the Wi-Fi network list");
        return;
    }

    nvs_handle_t h;
    size_t len = sizeof(*s_store);
    bool ok = false;
    if (nvs_open(WIFI_NVS_NS, NVS_READONLY, &h) == ESP_OK) {
        if (nvs_get_blob(h, WIFI_NVS_KEY, s_store, &len) == ESP_OK &&
            len == sizeof(*s_store) && s_store->version == T2_WIFI_STORE_VERSION &&
            s_store->count <= T2_WIFI_MAX_PROFILES) {
            ok = true;
        }
        nvs_close(h);
    }
    if (!ok) {
        memset(s_store, 0, sizeof(*s_store));
        s_store_loaded = false;
    } else {
        uint32_t out = 0;
        for (uint32_t i = 0; i < s_store->count; i++) {
            wifi_profile_t *p = &s_store->profiles[i];
            if (!memchr(p->ssid, '\0', sizeof(p->ssid)) || !p->ssid[0] ||
                !memchr(p->pass, '\0', sizeof(p->pass))) {
                continue;
            }
            if (out != i) s_store->profiles[out] = *p;
            out++;
        }
        s_store->count = out;
        s_store_loaded = true;
    }
    s_store->version = T2_WIFI_STORE_VERSION;
    ESP_LOGI(TAG, "Saved Wi-Fi networks: %u%s", (unsigned)s_store->count,
             s_store_loaded ? "" : " (none yet; seeding from config)");
}

/* Add or update a network and move it to the front (most recently used). Drops the oldest entry
 * when all T2_WIFI_MAX_PROFILES slots are full. Caller holds s_prof_lock. */
static void profiles_add_mru_locked(const char *ssid, const char *pass)
{
    if (!s_store || !ssid || !ssid[0]) return;
    wifi_profile_t entry = {0};
    copy_field(entry.ssid, sizeof(entry.ssid), ssid);
    copy_field(entry.pass, sizeof(entry.pass), pass);

    int found = find_profile_locked(entry.ssid);
    if (found == 0 && strcmp(s_store->profiles[0].pass, entry.pass) == 0) return;

    uint32_t count = s_store->count;
    int insert_pos;
    if (found < 0) {
        if (count < T2_WIFI_MAX_PROFILES) count++;
        insert_pos = (int)count - 1;
    } else {
        insert_pos = found;
    }
    for (int i = insert_pos; i > 0; i--) {
        s_store->profiles[i] = s_store->profiles[i - 1];
    }
    s_store->profiles[0] = entry;
    s_store->count = count;
    profiles_save_locked();
}

static void profiles_promote_active_locked(void)
{
    if (!s_store || s_active <= 0 || s_active >= (int)s_store->count) return;
    wifi_profile_t active = s_store->profiles[s_active];
    for (int i = s_active; i > 0; i--) {
        s_store->profiles[i] = s_store->profiles[i - 1];
    }
    s_store->profiles[0] = active;
    s_active = 0;
    profiles_save_locked();
}

static esp_err_t wifi_connect_profile_full(int idx)
{
    if (!s_prof_lock) return ESP_ERR_INVALID_STATE;
    wifi_config_t wc = {0};
    char ssid[64] = {0};
    int pos = 0, count = 0;

    xSemaphoreTake(s_prof_lock, portMAX_DELAY);
    if (!s_store || idx < 0 || idx >= (int)s_store->count) {
        xSemaphoreGive(s_prof_lock);
        return ESP_ERR_INVALID_ARG;
    }
    profile_to_wifi_config(&s_store->profiles[idx], &wc);
    copy_field(ssid, sizeof(ssid), s_store->profiles[idx].ssid);
    pos = idx + 1;
    count = (int)s_store->count;
    s_active = idx;
    s_cur_fails = 0;
    xSemaphoreGive(s_prof_lock);

    /* Pause auto-reconnect while reconfiguring the driver, so the disconnect event from
     * esp_wifi_stop() cannot trigger a failover before the new credentials are set. */
    s_sta_wanted = false;
    esp_wifi_stop();
    esp_err_t err = esp_wifi_set_mode(WIFI_MODE_STA);
    if (err == ESP_OK) err = esp_wifi_set_config(WIFI_IF_STA, &wc);
    if (err == ESP_OK) {
        s_sta_wanted = true;
        err = esp_wifi_start();
    }
    if (err != ESP_OK) {
        s_sta_wanted = false;
        ESP_LOGE(TAG, "Wi-Fi STA start failed: %s", esp_err_to_name(err));
        return err;
    }
    esp_wifi_set_ps(WIFI_PS_NONE);
    ESP_LOGI(TAG, "Connecting to Wi-Fi SSID '%s' (%d/%d)...", ssid, pos, count);
    return ESP_OK;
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

static void portal_timeout_task(void *arg)
{
    const uint32_t gen = (uint32_t)(uintptr_t)arg;
    for (int waited = 0; waited < SETUP_PORTAL_TIMEOUT_MS; waited += 1000) {
        vTaskDelay(pdMS_TO_TICKS(1000));
        if (!s_setup_active || s_portal_gen != gen) {
            vTaskDelete(NULL);  /* closed, or a newer portal has its own watchdog */
            return;
        }
    }
    ESP_LOGW(TAG, "Setup portal idle for %d min: closing it", SETUP_PORTAL_TIMEOUT_MS / 60000);
    t2_wifi_stop_setup_portal();
    t2_wifi_connect_saved();
    vTaskDelete(NULL);
}

static esp_err_t http_post_save(httpd_req_t *req)
{
    char body[1024] = {0};      /* a long password and Core address, percent-encoded, don't fit in 512 */
    size_t len = 0;
    if (req->content_len >= sizeof(body)) {
        httpd_resp_send_err(req, HTTPD_400_BAD_REQUEST, "That's too long");
        return ESP_FAIL;
    }
    while (len < req->content_len) {
        int got = httpd_req_recv(req, body + len, req->content_len - len);
        if (got <= 0) break;
        len += (size_t)got;
    }
    if (len == 0 || len < req->content_len) {
        httpd_resp_send_err(req, HTTPD_400_BAD_REQUEST, "The form didn't arrive in one piece");
        return ESP_FAIL;
    }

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
            bool switched = false;
            wifi_config_t wc = {0};
            char ssid[64] = {0};
            int pos = 0, count = 0;

            if (s_prof_lock) {
                xSemaphoreTake(s_prof_lock, portMAX_DELAY);
                if (s_store && s_store->count > 1) {
                    s_cur_fails++;
                    if (s_cur_fails >= T2_WIFI_TRIES_PER_PROFILE) {
                        int next = (s_active >= 0 && s_active < (int)s_store->count)
                                   ? (s_active + 1) % (int)s_store->count : 0;
                        profile_to_wifi_config(&s_store->profiles[next], &wc);
                        copy_field(ssid, sizeof(ssid), s_store->profiles[next].ssid);
                        s_active = next;
                        s_cur_fails = 0;
                        pos = next + 1;
                        count = (int)s_store->count;
                        switched = true;
                    }
                }
                xSemaphoreGive(s_prof_lock);
            }

            if (switched) {
                esp_err_t err = esp_wifi_set_config(WIFI_IF_STA, &wc);
                if (err != ESP_OK) {
                    ESP_LOGW(TAG, "Could not select Wi-Fi '%s': %s", ssid, esp_err_to_name(err));
                } else {
                    ESP_LOGW(TAG, "Wi-Fi disconnected; trying remembered SSID '%s' (%d/%d)...",
                             ssid, pos, count);
                }
            } else {
                ESP_LOGW(TAG, "Wi-Fi disconnected (retry %d), reconnecting...", s_retry_count);
            }
            esp_wifi_connect();
        }
    } else if (base == IP_EVENT && id == IP_EVENT_STA_GOT_IP) {
        ip_event_got_ip_t *ev = (ip_event_got_ip_t *)data;
        s_connected = true;
        s_retry_count = 0;

        if (s_prof_lock) {
            xSemaphoreTake(s_prof_lock, portMAX_DELAY);
            s_cur_fails = 0;
            profiles_promote_active_locked();
            xSemaphoreGive(s_prof_lock);
        }
        char ssid[64] = {0};
        t2_wifi_current_ssid(ssid, sizeof(ssid));
        ESP_LOGI(TAG, "Wi-Fi connected to '%s', IP: " IPSTR, ssid, IP2STR(&ev->ip_info.ip));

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

    s_prof_lock = xSemaphoreCreateMutex();
    if (!s_prof_lock) return ESP_ERR_NO_MEM;
    profiles_load();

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
    if (!s_prof_lock) return ESP_ERR_INVALID_STATE;

    /* Remember it (without dropping the others) and try it first */
    xSemaphoreTake(s_prof_lock, portMAX_DELAY);
    profiles_add_mru_locked(ssid, pass);
    s_active = 0;
    s_cur_fails = 0;
    xSemaphoreGive(s_prof_lock);
    return wifi_connect_profile_full(0);
}

esp_err_t t2_wifi_connect_saved(void)
{
    if (!s_prof_lock) return ESP_ERR_INVALID_STATE;

    /* One-time migration from the single-network config saved by older firmware. */
    t2_config_t cfg;
    t2_config_get(&cfg);

    int idx = 0;
    xSemaphoreTake(s_prof_lock, portMAX_DELAY);
    if (s_store && !s_store_loaded && s_store->count == 0 && cfg.wifi_ssid[0]) {
        profiles_add_mru_locked(cfg.wifi_ssid, cfg.wifi_pass);
    }
    if (!s_store || s_store->count == 0) {
        xSemaphoreGive(s_prof_lock);
        ESP_LOGW(TAG, "No saved Wi-Fi networks — use CLI `wifi <ssid> <pass>` or hold Vol+ & Vol- 3s");
        return ESP_ERR_INVALID_ARG;
    }
    if (s_active < 0 || s_active >= (int)s_store->count) s_active = 0;
    idx = s_active;
    xSemaphoreGive(s_prof_lock);
    return wifi_connect_profile_full(idx);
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

    /* No ESP_ERROR_CHECK: a Wi-Fi driver error here must not reboot the device */
    esp_wifi_stop();
    esp_err_t err = esp_wifi_set_mode(WIFI_MODE_AP);
    if (err == ESP_OK) err = esp_wifi_set_config(WIFI_IF_AP, &ap);
    if (err == ESP_OK) err = esp_wifi_start();
    if (err != ESP_OK) {
        ESP_LOGE(TAG, "Setup portal start failed: %s", esp_err_to_name(err));
        s_setup_active = false;
        t2_wifi_connect_saved();
        return err;
    }

    httpd_config_t hcfg = HTTPD_DEFAULT_CONFIG();
    hcfg.stack_size = 6144;         /* http_post_save holds the form and the settings, and writes to flash */
    if (httpd_start(&s_httpd, &hcfg) == ESP_OK) {
        const httpd_uri_t u_root = { .uri = "/",     .method = HTTP_GET,  .handler = http_get_root };
        const httpd_uri_t u_save = { .uri = "/save", .method = HTTP_POST, .handler = http_post_save };
        httpd_register_uri_handler(s_httpd, &u_root);
        httpd_register_uri_handler(s_httpd, &u_save);
    }

    uint32_t gen = ++s_portal_gen;
    if (xTaskCreate(portal_timeout_task, "t2_portal_to", 3072, (void *)(uintptr_t)gen, 3, NULL) != pdPASS) {
        ESP_LOGW(TAG, "Could not start setup portal timeout");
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

int t2_wifi_profile_count(void)
{
    int n = 0;
    if (s_prof_lock) {
        xSemaphoreTake(s_prof_lock, portMAX_DELAY);
        n = s_store ? (int)s_store->count : 0;
        xSemaphoreGive(s_prof_lock);
    }
    return n;
}

bool t2_wifi_profile_ssid(int index, char *out, size_t out_len)
{
    if (!out || out_len == 0) return false;
    out[0] = '\0';
    if (!s_prof_lock) return false;
    bool ok = false;
    xSemaphoreTake(s_prof_lock, portMAX_DELAY);
    if (s_store && index >= 0 && index < (int)s_store->count) {
        copy_field(out, out_len, s_store->profiles[index].ssid);
        ok = true;
    }
    xSemaphoreGive(s_prof_lock);
    return ok;
}

bool t2_wifi_current_ssid(char *out, size_t out_len)
{
    if (!out || out_len == 0) return false;
    out[0] = '\0';
    if (!s_prof_lock) return false;
    bool ok = false;
    xSemaphoreTake(s_prof_lock, portMAX_DELAY);
    if (s_store && s_store->count > 0) {
        int idx = (s_active >= 0 && s_active < (int)s_store->count) ? s_active : 0;
        copy_field(out, out_len, s_store->profiles[idx].ssid);
        ok = true;
    }
    xSemaphoreGive(s_prof_lock);
    return ok;
}

int t2_wifi_forget_profile(const char *ssid)
{
    if (!s_prof_lock || !ssid || !ssid[0]) return 0;
    int removed = 0;
    bool restart = false;
    bool cleared_all = false;
    int next_idx = 0;

    xSemaphoreTake(s_prof_lock, portMAX_DELAY);
    if (s_store) {
        int idx = find_profile_locked(ssid);
        if (idx >= 0) {
            bool was_active = (idx == s_active);
            if (idx < s_active) s_active--;
            for (int i = idx; i + 1 < (int)s_store->count; i++) {
                s_store->profiles[i] = s_store->profiles[i + 1];
            }
            s_store->count--;
            memset(&s_store->profiles[s_store->count], 0, sizeof(wifi_profile_t));
            if (was_active) {
                if (s_store->count > 0) {
                    s_active = (idx < (int)s_store->count) ? idx : 0;
                    next_idx = s_active;
                    restart = true;
                } else {
                    s_active = -1;
                    cleared_all = true;
                }
            }
            profiles_save_locked();
            removed = 1;
        }
    }
    xSemaphoreGive(s_prof_lock);

    if (restart) {
        wifi_connect_profile_full(next_idx);
    } else if (cleared_all) {
        s_sta_wanted = false;
        bool was = s_connected;
        s_connected = false;
        if (was && s_cb) s_cb(false, s_ctx);
        esp_wifi_disconnect();
    }
    return removed;
}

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
