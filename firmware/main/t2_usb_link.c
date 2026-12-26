/**
 * @file t2_usb_link.c
 * @brief Framed binary full-duplex Franklin Link over T2's USB serial port: the CDC-ACM port of
 *        the composite USB device, or USB-Serial/JTAG (see t2_usb_dev.h).
 */

#include "t2_usb_link.h"
#include "t2_usb_dev.h"

#include <stdio.h>
#include <string.h>
#include "esp_heap_caps.h"
#include "esp_log.h"
#include "esp_timer.h"
#include "freertos/FreeRTOS.h"
#include "freertos/message_buffer.h"
#include "freertos/semphr.h"
#include "freertos/task.h"

#define USB_SYNC_0          0xA5
#define USB_SYNC_1          0x5A
#define USB_TYPE_JSON       0x01
#define USB_TYPE_AUDIO      0x02
#define USB_TYPE_HEARTBEAT  0x03
#define USB_TYPE_CLOSE      0x04

#define USB_MAX_PAYLOAD     4096
#define USB_TX_PIECE        128     /* bytes per write; must stay under the driver's TX ring */
#define USB_HEARTBEAT_TO_US 4500000LL   /* 4.5 s without host frame -> exit back to CLI + Wi-Fi */

/* A sleeping computer can't answer: go back to Wi-Fi at once instead of being deaf for those 4.5 s */
#define USB_ASLEEP_TO_US    400000LL

#define USB_AUDIO_FRAME     1024
/* Outgoing frames go through a queue and a sender task, as on the Wi-Fi link: PCM comes from the
 * real-time audio task, which must never wait on a slow or stalled host (30 ms per USB write). */
#define USB_TX_QUEUE_BYTES  (96 * 1024)     /* ~3 s of 16 kHz PCM, in PSRAM */

static t2_link_callbacks_t s_cbs = {0};
static SemaphoreHandle_t s_tx_lock = NULL;          /* one frame on the wire at a time */
static SemaphoreHandle_t s_txq_write_lock = NULL;   /* message buffers allow one writer at a time */
static MessageBufferHandle_t s_txq = NULL;
static uint8_t *s_txq_scratch = NULL;               /* writer side: [type][payload] */
static uint8_t *s_txq_item = NULL;                  /* sender side */
static volatile bool s_active = false;

static uint8_t crc8_smbus(uint8_t init, const uint8_t *data, size_t len)
{
    uint8_t crc = init;
    for (size_t i = 0; i < len; i++) {
        crc ^= data[i];
        for (int b = 0; b < 8; b++) {
            crc = (crc & 0x80) ? (uint8_t)((crc << 1) ^ 0x07) : (uint8_t)(crc << 1);
        }
    }
    return crc;
}

static esp_err_t send_frame(uint8_t type, const uint8_t *payload, uint16_t len)
{
    if (!s_active || !s_tx_lock || len > USB_MAX_PAYLOAD) return ESP_ERR_INVALID_STATE;

    uint8_t hdr[5] = {
        USB_SYNC_0,
        USB_SYNC_1,
        type,
        (uint8_t)(len & 0xFF),
        (uint8_t)((len >> 8) & 0xFF),
    };
    uint8_t crc = crc8_smbus(0x00, &hdr[2], 3);
    if (len > 0 && payload) {
        crc = crc8_smbus(crc, payload, len);
    }

    xSemaphoreTake(s_tx_lock, portMAX_DELAY);
    int w = t2_usb_port_write(hdr, sizeof(hdr), 30);
    if (w != (int)sizeof(hdr)) {
        w = -1; /* a partial header must not be followed by payload or CRC bytes */
    } else if (len > 0 && payload) {
        size_t off = 0;
        while (off < len) {
            /* The console's USB-Serial/JTAG driver has a 256-byte TX ring, and a write larger than
             * the ring can never fit: every 512-byte audio piece failed, so only frame headers
             * reached the PC. Keep pieces well under it. */
            size_t chunk = len - off;
            if (chunk > USB_TX_PIECE) chunk = USB_TX_PIECE;
            int n = t2_usb_port_write(payload + off, chunk, 30);
            if (n <= 0) {
                w = -1;
                break;
            }
            off += (size_t)n;
        }
    }
    if (w >= 0) {
        w = t2_usb_port_write(&crc, 1, 20);
    }
    xSemaphoreGive(s_tx_lock);
    return (w >= 0) ? ESP_OK : ESP_FAIL;
}

static void usb_tx_task(void *arg)
{
    (void)arg;
    while (true) {
        size_t n = xMessageBufferReceive(s_txq, s_txq_item, USB_MAX_PAYLOAD + 1, portMAX_DELAY);
        if (n < 1 || !s_active) continue; /* frames queued for a session that has ended are stale */
        send_frame(s_txq_item[0], s_txq_item + 1, (uint16_t)(n - 1));
    }
}

static esp_err_t enqueue_frame(uint8_t type, const uint8_t *payload, size_t len)
{
    if (!s_active || !s_txq) return ESP_ERR_INVALID_STATE;
    if (len > USB_MAX_PAYLOAD) return ESP_ERR_INVALID_SIZE;
    xSemaphoreTake(s_txq_write_lock, portMAX_DELAY);
    s_txq_scratch[0] = type;
    if (len) memcpy(s_txq_scratch + 1, payload, len);
    size_t put = xMessageBufferSend(s_txq, s_txq_scratch, len + 1, 0);
    xSemaphoreGive(s_txq_write_lock);
    return put ? ESP_OK : ESP_FAIL; /* full: drop rather than block the caller */
}

esp_err_t t2_usb_link_init(const t2_link_callbacks_t *cbs)
{
    if (!s_tx_lock) {
        s_tx_lock = xSemaphoreCreateMutex();
        s_txq_write_lock = xSemaphoreCreateMutex();
        s_txq_scratch = heap_caps_malloc(USB_MAX_PAYLOAD + 1, MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT);
        s_txq_item = heap_caps_malloc(USB_MAX_PAYLOAD + 1, MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT);
        s_txq = xMessageBufferCreateWithCaps(USB_TX_QUEUE_BYTES, MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT);
        if (!s_tx_lock || !s_txq_write_lock || !s_txq_scratch || !s_txq_item || !s_txq) return ESP_ERR_NO_MEM;
        /* Stack in PSRAM: the sender only writes to the USB serial port, never flash */
        if (xTaskCreatePinnedToCoreWithCaps(usb_tx_task, "t2_usb_tx", 3072, NULL, 5, NULL, 0,
                                            MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT) != pdPASS &&
            xTaskCreatePinnedToCore(usb_tx_task, "t2_usb_tx", 3072, NULL, 5, NULL, 0) != pdPASS) {
            return ESP_ERR_NO_MEM;
        }
    }
    if (cbs) s_cbs = *cbs;
    return ESP_OK;
}

bool t2_usb_link_is_active(void)
{
    return s_active;
}

esp_err_t t2_usb_link_send_json(const char *json)
{
    if (!s_active || !json) return ESP_ERR_INVALID_STATE;
    size_t len = strlen(json);
    if (len > USB_MAX_PAYLOAD) return ESP_ERR_INVALID_SIZE; /* truncating would send broken JSON */
    /* Queued, not written: it must stay in order with the PCM around it (wake -> preroll -> stop) */
    return enqueue_frame(USB_TYPE_JSON, (const uint8_t *)json, len);
}

esp_err_t t2_usb_link_send_pcm(const int16_t *pcm16, size_t samples)
{
    if (!s_active || !pcm16 || samples == 0) return ESP_ERR_INVALID_STATE;
    size_t bytes = samples * sizeof(int16_t);
    const uint8_t *p = (const uint8_t *)pcm16;
    while (bytes > 0) {
        size_t chunk = (bytes > USB_AUDIO_FRAME) ? USB_AUDIO_FRAME : bytes;
        esp_err_t err = enqueue_frame(USB_TYPE_AUDIO, p, chunk);
        if (err != ESP_OK) return err;
        p += chunk;
        bytes -= chunk;
    }
    return ESP_OK;
}

void t2_usb_link_run_blocking(void)
{
    uint8_t *payload = heap_caps_malloc(USB_MAX_PAYLOAD + 1, MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT);
    if (!payload) payload = malloc(USB_MAX_PAYLOAD + 1);
    if (!payload) return;

    /* The link runs on the console's task (priority 2). Lift it to the Wi-Fi link's level while it
     * runs: on the composite device's CDC port the Mac waits whenever T2's 2 KB buffer is full
     * (USB-Serial/JTAG's 32 KB ring used to hide a starved reader), and while T2 plays speech the
     * wake detectors keep both cores busy enough to starve priority 2. */
    const UBaseType_t prio_before = uxTaskPriorityGet(NULL);
    vTaskPrioritySet(NULL, 5);

    /* Handshake line before entering raw binary framing */
    printf("@T2 {\"usb_link\":true}\n");
    fflush(stdout);

    /* Silence ESP_LOG so log lines never corrupt binary frames on the serial port */
    esp_log_level_set("*", ESP_LOG_NONE);

    /* The Wi-Fi Core stays connected but shouldn't speak up: this computer's Core has T2 now */
    t2_link_send_json("{\"type\":\"elsewhere\"}");
    s_active = true;
    t2_link_send_hello();
    if (s_cbs.on_connected) {
        s_cbs.on_connected(true, s_cbs.ctx);
    }

    enum { ST_SYNC0, ST_SYNC1, ST_TYPE, ST_LEN0, ST_LEN1, ST_PAYLOAD, ST_CRC } state = ST_SYNC0;
    uint8_t ftype = 0;
    uint16_t flen = 0;
    uint16_t fpos = 0;
    uint8_t rx_buf[256];
    int64_t last_rx_us = esp_timer_get_time();
    int64_t awake_us = last_rx_us;

    while (s_active) {
        int n = t2_usb_port_read(rx_buf, sizeof(rx_buf), 50);
        int64_t now_us = esp_timer_get_time();

        if (n <= 0) {
            if ((now_us - last_rx_us) > USB_HEARTBEAT_TO_US) {
                break; /* Host disconnected or stopped heartbeating */
            }
            if (!t2_usb_port_asleep()) {
                awake_us = now_us;
            } else if (now_us - awake_us > USB_ASLEEP_TO_US) {
                break;
            }
            continue;
        }

        awake_us = now_us;

        for (int i = 0; i < n; i++) {
            uint8_t b = rx_buf[i];
            switch (state) {
                case ST_SYNC0:
                    if (b == USB_SYNC_0) state = ST_SYNC1;
                    break;
                case ST_SYNC1:
                    if (b == USB_SYNC_1) state = ST_TYPE;
                    else if (b != USB_SYNC_0) state = ST_SYNC0;
                    break;
                case ST_TYPE:
                    ftype = b;
                    state = ST_LEN0;
                    break;
                case ST_LEN0:
                    flen = b;
                    state = ST_LEN1;
                    break;
                case ST_LEN1:
                    flen |= (uint16_t)b << 8;
                    fpos = 0;
                    if (flen > USB_MAX_PAYLOAD) {
                        state = ST_SYNC0;
                    } else if (flen == 0) {
                        state = ST_CRC;
                    } else {
                        state = ST_PAYLOAD;
                    }
                    break;
                case ST_PAYLOAD:
                    payload[fpos++] = b;
                    if (fpos >= flen) {
                        state = ST_CRC;
                    }
                    break;
                case ST_CRC: {
                    uint8_t meta[3] = { ftype, (uint8_t)(flen & 0xFF), (uint8_t)((flen >> 8) & 0xFF) };
                    uint8_t expect = crc8_smbus(0x00, meta, 3);
                    if (flen > 0) expect = crc8_smbus(expect, payload, flen);
                    state = ST_SYNC0;

                    if (b != expect) {
                        break; /* Bad CRC -> drop frame, resync on next 0xA5 0x5A */
                    }

                    last_rx_us = esp_timer_get_time();
                    if (ftype == USB_TYPE_HEARTBEAT) {
                        send_frame(USB_TYPE_HEARTBEAT, NULL, 0);
                    } else if (ftype == USB_TYPE_CLOSE) {
                        s_active = false;
                        break;
                    } else if (ftype == USB_TYPE_JSON && flen > 0) {
                        payload[flen] = '\0';
                        if (s_cbs.on_json) {
                            s_cbs.on_json((const char *)payload, flen, s_cbs.ctx);
                        }
                    } else if (ftype == USB_TYPE_AUDIO && flen >= 2) {
                        if (s_cbs.on_audio) {
                            s_cbs.on_audio((const int16_t *)payload, flen / 2, s_cbs.ctx);
                        }
                    }
                    break;
                }
            }
            if (!s_active) break;
        }
    }

    s_active = false;
    /* The Wi-Fi Core takes over again: a new hello makes it send the current lights */
    t2_link_send_hello();
    if (s_cbs.on_connected) {
        s_cbs.on_connected(false, s_cbs.ctx);
    }

    free(payload);
    vTaskPrioritySet(NULL, prio_before);
    esp_log_level_set("*", ESP_LOG_INFO);
    printf("\n@T2 {\"usb_link\":false}\n");
    fflush(stdout);
}
