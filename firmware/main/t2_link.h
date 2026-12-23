/**
 * @file t2_link.h
 * @brief "Franklin Link" persistent full-duplex WebSocket client (binary 16 kHz PCM + JSON control).
 */

#pragma once

#include "t2_talkover.h"
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include "esp_err.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef void (*t2_link_connected_cb_t)(bool connected, void *ctx);
typedef void (*t2_link_json_cb_t)(const char *json_str, size_t len, void *ctx);
typedef void (*t2_link_audio_cb_t)(const int16_t *pcm16, size_t samples, void *ctx);

typedef struct {
    t2_link_connected_cb_t on_connected;
    t2_link_json_cb_t      on_json;
    t2_link_audio_cb_t     on_audio;
    void                  *ctx;
} t2_link_callbacks_t;

esp_err_t t2_link_start(const char *url, const char *token, const t2_link_callbacks_t *cbs);
void t2_link_stop(void);
/* Apply a new Core URL / token if the link has been started (no-op before the first start) */
esp_err_t t2_link_restart(const char *url, const char *token);
bool t2_link_is_connected(void);

/* Binary 16 kHz mono PCM16 uplink (zero base64 overhead on ESP32) */
esp_err_t t2_link_send_pcm(const int16_t *pcm16, size_t samples);

/* JSON control uplink helpers */
esp_err_t t2_link_send_json(const char *json);
esp_err_t t2_link_send_hello(void);
esp_err_t t2_link_send_wake(const char *source, bool follow_up, bool is_barge_in, int preroll_ms);
esp_err_t t2_link_send_barge_in(const char *source);
/* How long something took that only T2 can see: "wake_to_light", "interrupt_to_silence" */
esp_err_t t2_link_send_timing(const char *what, const char *how, int ms);
esp_err_t t2_link_send_talkover(float leak_db, uint32_t dips, uint32_t stops, const t2_talk_heard_t *heard);
esp_err_t t2_link_send_vad(bool speech);
esp_err_t t2_link_send_stop(bool cancel_all);
esp_err_t t2_link_send_mute(bool muted);
esp_err_t t2_link_send_volume(uint8_t pct);
esp_err_t t2_link_send_read_held(void);

#ifdef __cplusplus
}
#endif
