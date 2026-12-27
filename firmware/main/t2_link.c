/**
 * @file t2_link.c
 * @brief Persistent WebSocket client implementing Franklin Link (binary PCM + JSON).
 */

#include "t2_link.h"
#include "t2_ambient.h"
#include "t2_board.h"
#include "t2_leds.h"
#include "t2_state.h"
#include "t2_usb_link.h"

#include <stdio.h>
#include <string.h>
#include "cJSON.h"
#include "esp_crt_bundle.h"
#include "esp_heap_caps.h"
#include "esp_attr.h"
#include "esp_log.h"
#include "esp_websocket_client.h"
#include "freertos/FreeRTOS.h"
#include "freertos/message_buffer.h"
#include "freertos/semphr.h"
#include "freertos/task.h"

static const char *TAG = "t2_link";

/* Outgoing frames go through a queue and a sender task instead of being written by the caller.
 * The wake preroll is a 45 KB burst; written straight from the audio task with a 40 ms timeout,
 * the first one after an idle spell stalled on Wi-Fi, and esp_websocket_client drops the
 * connection when a write times out (EVT, 2026-12-15). The sender can wait much longer. */
#define TX_QUEUE_BYTES      (256 * 1024)    /* ~8 s of 16 kHz PCM, in PSRAM: what a stall holds back */
#define TX_MSG_MAX          4096
/* A write that times out drops the connection, and with it the conversation; dialing again takes 4-6 s.
 * Wi-Fi stalls of 2-4 s happen (2026-12-26), and TCP picks up again by itself, so sit them out. */
#define TX_SEND_TIMEOUT_MS  7000
#define TX_TYPE_TEXT        0x01
#define TX_TYPE_BIN         0x02

static MessageBufferHandle_t s_tx = NULL;
static SemaphoreHandle_t s_tx_write_lock = NULL;    /* message buffers allow one writer at a time */
static SemaphoreHandle_t s_ws_lock = NULL;          /* sender vs t2_link_stop() destroying s_ws */
static uint8_t *s_tx_scratch = NULL;                /* writer side: [type][payload] */
static uint8_t *s_tx_item = NULL;                   /* sender side */

static esp_websocket_client_handle_t s_ws = NULL;
static t2_link_callbacks_t s_cbs = {0};
static volatile bool s_connected = false;
static bool s_started_once = false;
static char s_auth_header[140];

/* Binary PCM reassembly: esp_websocket_client hands a large frame over in pieces of whatever size
 * the TCP reads returned, so a piece can end in the middle of a 16-bit sample. Carry the odd byte
 * into the next piece and copy into an aligned buffer before treating it as int16. */
static EXT_RAM_BSS_ATTR int16_t s_pcm_rx[1024];
static uint8_t s_pcm_carry = 0;
static bool s_pcm_has_carry = false;

static void deliver_pcm_bytes(const uint8_t *data, size_t len)
{
    while (len > 0) {
        size_t n_bytes = 0;
        uint8_t *dst = (uint8_t *)s_pcm_rx;
        if (s_pcm_has_carry) {
            dst[n_bytes++] = s_pcm_carry;
            s_pcm_has_carry = false;
        }
        size_t room = sizeof(s_pcm_rx) - n_bytes;
        size_t take = (len < room) ? len : room;
        memcpy(dst + n_bytes, data, take);
        n_bytes += take;
        data += take;
        len -= take;
        if (n_bytes & 1) {
            s_pcm_carry = dst[n_bytes - 1];
            s_pcm_has_carry = true;
            n_bytes--;
        }
        if (n_bytes >= 2 && s_cbs.on_audio) {
            s_cbs.on_audio(s_pcm_rx, n_bytes / 2, s_cbs.ctx);
        }
    }
}

/* Fragment reassembly buffer for text JSON frames */
static EXT_RAM_BSS_ATTR char s_txt_buf[2048];
static size_t s_txt_len = 0;

/* Agent lights follow one Core at a time. While USB Link is up, T2 answers only the computer's Core,
 * so the Wi-Fi Core can't know which updates the user already heard. Everything else it sends
 * (a reminder, for example) still gets through. */
static bool is_agent_light_msg(const char *json)
{
    cJSON *root = cJSON_Parse(json);
    const cJSON *type = cJSON_GetObjectItem(root, "type");
    bool lights = cJSON_IsString(type) &&
                  (strcmp(type->valuestring, "strips") == 0 || strcmp(type->valuestring, "strip_state") == 0 ||
                   strcmp(type->valuestring, "strips_clear") == 0 || strcmp(type->valuestring, "task") == 0);
    cJSON_Delete(root);
    return lights;
}

static void hello_json(char *buf, size_t len, bool elsewhere);
static esp_err_t tx_enqueue(uint8_t type, const void *data, size_t len);

static void ws_event_handler(void *arg, esp_event_base_t base, int32_t event_id, void *event_data)
{
    (void)arg; (void)base;
    esp_websocket_event_data_t *d = (esp_websocket_event_data_t *)event_data;

    switch (event_id) {
        case WEBSOCKET_EVENT_CONNECTED:
            ESP_LOGI(TAG, "Franklin Link connected");
            s_connected = true;
            s_txt_len = 0;
            s_pcm_has_carry = false;
            {
                /* Straight to this Core. While USB Link is up everything else goes to the computer's: this went there
                 * too, so that one started over in the middle of a conversation, and this one thought it had T2. */
                char hello[448];
                hello_json(hello, sizeof(hello), t2_usb_link_is_active());
                tx_enqueue(TX_TYPE_TEXT, hello, strlen(hello));
            }
            if (s_cbs.on_connected) s_cbs.on_connected(true, s_cbs.ctx);
            break;

        case WEBSOCKET_EVENT_DISCONNECTED:
        case WEBSOCKET_EVENT_CLOSED:
            if (s_connected) {
                ESP_LOGW(TAG, "Franklin Link disconnected");
            }
            s_connected = false;
            if (s_cbs.on_connected) s_cbs.on_connected(false, s_cbs.ctx);
            break;

        case WEBSOCKET_EVENT_DATA:
            if (!d || d->data_len <= 0) break;
            if (d->op_code == 0x02) {
                /* Binary frame: raw 16 kHz mono signed 16-bit PCM for instant playback */
                if (d->payload_offset == 0) s_pcm_has_carry = false; /* new frame starts aligned */
                deliver_pcm_bytes((const uint8_t *)d->data_ptr, (size_t)d->data_len);
            } else if (d->op_code == 0x01 || d->op_code == 0x00) {
                /* Text JSON message. A big frame arrives in pieces (payload_offset), and a
                 * fragmented message as a 0x01 frame plus 0x00 continuations: only a new 0x01
                 * frame starts a new message, and only the FIN frame's last piece ends it. */
                if (d->op_code == 0x01 && d->payload_offset == 0) s_txt_len = 0;
                size_t copy = (size_t)d->data_len;
                if (s_txt_len + copy >= sizeof(s_txt_buf)) {
                    copy = sizeof(s_txt_buf) - 1 - s_txt_len;
                }
                if (copy > 0) {
                    memcpy(s_txt_buf + s_txt_len, d->data_ptr, copy);
                    s_txt_len += copy;
                    s_txt_buf[s_txt_len] = '\0';
                }
                if (d->fin && d->payload_offset + d->data_len >= d->payload_len && s_txt_len > 0) {
                    if (s_cbs.on_json && !(t2_usb_link_is_active() && is_agent_light_msg(s_txt_buf))) {
                        s_cbs.on_json(s_txt_buf, s_txt_len, s_cbs.ctx);
                    }
                    s_txt_len = 0;
                }
            }
            break;

        case WEBSOCKET_EVENT_ERROR:
            ESP_LOGW(TAG, "Franklin Link WS error");
            break;

        default:
            break;
    }
}

static void tx_task(void *arg)
{
    (void)arg;
    while (true) {
        size_t n = xMessageBufferReceive(s_tx, s_tx_item, TX_MSG_MAX + 1, portMAX_DELAY);
        if (n < 2) continue;
        xSemaphoreTake(s_ws_lock, portMAX_DELAY);
        /* Frames queued before a disconnect are stale: drop them */
        if (s_connected && s_ws && esp_websocket_client_is_connected(s_ws)) {
            if (s_tx_item[0] == TX_TYPE_BIN) {
                esp_websocket_client_send_bin(s_ws, (const char *)s_tx_item + 1, (int)(n - 1),
                                              pdMS_TO_TICKS(TX_SEND_TIMEOUT_MS));
            } else {
                esp_websocket_client_send_text(s_ws, (const char *)s_tx_item + 1, (int)(n - 1),
                                               pdMS_TO_TICKS(TX_SEND_TIMEOUT_MS));
            }
        }
        xSemaphoreGive(s_ws_lock);
    }
}

static esp_err_t tx_init(void)
{
    if (s_tx) return ESP_OK;
    s_tx_write_lock = xSemaphoreCreateMutex();
    s_ws_lock = xSemaphoreCreateMutex();
    s_tx_scratch = heap_caps_malloc(TX_MSG_MAX + 1, MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT);
    s_tx_item = heap_caps_malloc(TX_MSG_MAX + 1, MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT);
    s_tx = xMessageBufferCreateWithCaps(TX_QUEUE_BYTES, MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT);
    if (!s_tx_write_lock || !s_ws_lock || !s_tx_scratch || !s_tx_item || !s_tx) return ESP_ERR_NO_MEM;
    /* Stack in PSRAM: the sender only does socket I/O, never flash operations */
    if (xTaskCreatePinnedToCoreWithCaps(tx_task, "t2_link_tx", 4096, NULL, 5, NULL, 0,
                                        MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT) != pdPASS &&
        xTaskCreatePinnedToCore(tx_task, "t2_link_tx", 4096, NULL, 5, NULL, 0) != pdPASS) {
        return ESP_ERR_NO_MEM;
    }
    return ESP_OK;
}

static esp_err_t tx_enqueue(uint8_t type, const void *data, size_t len)
{
    if (!s_tx || len == 0 || len > TX_MSG_MAX) return ESP_ERR_INVALID_ARG;
    xSemaphoreTake(s_tx_write_lock, portMAX_DELAY);
    s_tx_scratch[0] = type;
    memcpy(s_tx_scratch + 1, data, len);
    size_t put = xMessageBufferSend(s_tx, s_tx_scratch, len + 1, 0);
    xSemaphoreGive(s_tx_write_lock);
    if (put == 0) {
        ESP_LOGW(TAG, "Send queue full, dropped a %u-byte frame", (unsigned)len);
        return ESP_FAIL;
    }
    return ESP_OK;
}

esp_err_t t2_link_start(const char *url, const char *token, const t2_link_callbacks_t *cbs)
{
    if (!url || !url[0]) return ESP_ERR_INVALID_ARG;
    esp_err_t qerr = tx_init();
    if (qerr != ESP_OK) {
        ESP_LOGE(TAG, "Send queue init failed: %s", esp_err_to_name(qerr));
        return qerr;
    }
    if (s_ws) t2_link_stop();
    if (cbs) s_cbs = *cbs;

    esp_websocket_client_config_t cfg = {
        .uri = url,
        .buffer_size = 4096,
        .reconnect_timeout_ms = 2500,
        .network_timeout_ms = 6000,
        .ping_interval_sec = 15,
        .pingpong_timeout_sec = 10,
        .disable_auto_reconnect = false,
        .crt_bundle_attach = esp_crt_bundle_attach,
    };

    if (token && token[0]) {
        snprintf(s_auth_header, sizeof(s_auth_header), "Authorization: Bearer %s\r\n", token);
        cfg.headers = s_auth_header;
    }

    s_ws = esp_websocket_client_init(&cfg);
    if (!s_ws) return ESP_ERR_NO_MEM;

    esp_err_t err = esp_websocket_register_events(s_ws, WEBSOCKET_EVENT_ANY, ws_event_handler, NULL);
    if (err == ESP_OK) {
        ESP_LOGI(TAG, "Starting Franklin Link -> %s", url);
        err = esp_websocket_client_start(s_ws);
    }
    if (err != ESP_OK) {
        ESP_LOGE(TAG, "Franklin Link start failed: %s", esp_err_to_name(err));
        esp_websocket_client_destroy(s_ws);
        s_ws = NULL;
        return err;
    }
    s_started_once = true;
    return ESP_OK;
}

esp_err_t t2_link_restart(const char *url, const char *token)
{
    /* Never started yet: the first Wi-Fi connect will start it with the saved config */
    if (!s_started_once) return ESP_OK;
    bool was_connected = s_connected;
    t2_link_stop();
    if (was_connected && s_cbs.on_connected) s_cbs.on_connected(false, s_cbs.ctx);
    ESP_LOGI(TAG, "Core URL/token changed -> reconnecting Franklin Link");
    return t2_link_start(url, token, NULL);
}

void t2_link_stop(void)
{
    if (s_ws_lock) xSemaphoreTake(s_ws_lock, portMAX_DELAY);
    s_connected = false;
    if (s_ws) {
        esp_websocket_client_stop(s_ws);
        esp_websocket_client_destroy(s_ws);
        s_ws = NULL;
    }
    if (s_ws_lock) xSemaphoreGive(s_ws_lock);
}

bool t2_link_is_connected(void)
{
    if (t2_usb_link_is_active()) return true;
    return s_connected && s_ws && esp_websocket_client_is_connected(s_ws);
}

esp_err_t t2_link_send_pcm(const int16_t *pcm16, size_t samples)
{
    if (!pcm16 || samples == 0) return ESP_ERR_INVALID_ARG;
    /* USB Link always takes priority when attached to a PC */
    if (t2_usb_link_is_active()) {
        return t2_usb_link_send_pcm(pcm16, samples);
    }
    if (!s_connected || !s_ws || !esp_websocket_client_is_connected(s_ws)) return ESP_ERR_INVALID_STATE;
    return tx_enqueue(TX_TYPE_BIN, pcm16, samples * sizeof(int16_t));
}

esp_err_t t2_link_send_json(const char *json)
{
    if (!json) return ESP_ERR_INVALID_ARG;
    if (t2_usb_link_is_active()) {
        return t2_usb_link_send_json(json);
    }
    if (!s_connected || !s_ws || !esp_websocket_client_is_connected(s_ws)) return ESP_ERR_INVALID_STATE;
    return tx_enqueue(TX_TYPE_TEXT, json, strlen(json));
}

/* elsewhere: T2 is on another Core (USB Link), so this one shouldn't speak up */
static void hello_json(char *buf, size_t len, bool elsewhere)
{
    t2_config_t cfg;
    t2_status_t st;
    t2_config_get(&cfg);
    t2_status_get(&st);
    const t2_light_mode_t lights = t2_leds_get_light_mode();
    snprintf(buf, len,
             "{\"type\":\"hello\",\"device\":\"t2\",\"firmware\":\"0.1.0\","
             "\"name\":\"%s\",\"sample_rate\":%d,\"mode\":\"%s\",\"transport\":\"%s\","
             "\"muted\":%s,\"volume\":%u,\"quiet\":%s,\"night\":%s,\"duck\":true,\"schedule\":true,\"lights\":\"%s\",\"ambient\":\"%s\"%s}",
             cfg.device_name, T2_AUDIO_SAMPLE_RATE,
             cfg.voice_mode == T2_VOICE_DUPLEX ? "duplex" : "classic",
             t2_usb_link_is_active() && !elsewhere ? "usb" : "wifi",
             st.muted ? "true" : "false", st.volume_pct,
             st.quiet_mode ? "true" : "false", st.night_mode ? "true" : "false",
             lights == T2_LIGHT_OFF ? "off" : lights == T2_LIGHT_NIGHT ? "night" : "on",
             t2_noise_name(t2_ambient_playing(NULL)),
             elsewhere ? ",\"elsewhere\":true" : "");
}

esp_err_t t2_link_send_hello(void)
{
    char buf[448];
    hello_json(buf, sizeof(buf), false);
    return t2_link_send_json(buf);
}

esp_err_t t2_link_send_wake(const char *source, bool follow_up, bool is_barge_in, int preroll_ms)
{
    char buf[192];
    snprintf(buf, sizeof(buf),
             "{\"type\":\"wake\",\"source\":\"%s\",\"follow_up\":%s,\"barge_in\":%s,\"preroll_ms\":%d}",
             source ? source : "voice",
             follow_up ? "true" : "false",
             is_barge_in ? "true" : "false",
             preroll_ms);
    return t2_link_send_json(buf);
}

esp_err_t t2_link_send_barge_in(const char *source)
{
    char buf[96];
    snprintf(buf, sizeof(buf), "{\"type\":\"barge_in\",\"source\":\"%s\"}", source ? source : "voice");
    return t2_link_send_json(buf);
}

esp_err_t t2_link_send_timing(const char *what, const char *how, int ms)
{
    char buf[112];
    snprintf(buf, sizeof(buf), "{\"type\":\"timing\",\"what\":\"%s\",\"how\":\"%s\",\"ms\":%d}", what, how, ms);
    return t2_link_send_json(buf);
}

esp_err_t t2_link_send_talkover(float leak_db, uint32_t dips, uint32_t stops, const t2_talk_heard_t *heard)
{
    char buf[256];
    snprintf(buf, sizeof(buf), "{\"type\":\"timing\",\"what\":\"talk_over\",\"leak_db\":%.1f,\"dips\":%lu,\"stops\":%lu,"
             "\"ref_db\":%.0f,\"room_db\":%.0f,\"loud_ms\":%d,\"voice_ms\":%d,\"over_ms\":%d,\"dip_talk_ms\":%d}",
             leak_db, (unsigned long)dips, (unsigned long)stops,
             heard->ref_db, heard->room_db, heard->loud_ms, heard->voice_ms, heard->over_ms, heard->dip_talk_ms);
    return t2_link_send_json(buf);
}

esp_err_t t2_link_send_vad(bool speech)
{
    return t2_link_send_json(speech ? "{\"type\":\"vad\",\"speech\":true}"
                                    : "{\"type\":\"vad\",\"speech\":false}");
}

esp_err_t t2_link_send_stop(bool cancel_all)
{
    return t2_link_send_json(cancel_all ? "{\"type\":\"stop\",\"cancel_all\":true}"
                                        : "{\"type\":\"stop\",\"cancel_all\":false}");
}

esp_err_t t2_link_send_mute(bool muted)
{
    return t2_link_send_json(muted ? "{\"type\":\"mute\",\"muted\":true}"
                                   : "{\"type\":\"mute\",\"muted\":false}");
}

esp_err_t t2_link_send_volume(uint8_t pct)
{
    char buf[64];
    snprintf(buf, sizeof(buf), "{\"type\":\"volume\",\"pct\":%u}", pct);
    return t2_link_send_json(buf);
}

esp_err_t t2_link_send_read_held(void)
{
    return t2_link_send_json("{\"type\":\"read_held\"}");
}
