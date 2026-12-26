/**
 * @file t2_usb_dev.c
 * @brief T2's USB personality: composite UAC 2.0 speaker + microphone + CDC-ACM serial port, or
 *        the chip's plain USB-Serial/JTAG port. See t2_usb_dev.h.
 */

#include "t2_usb_dev.h"
#include "t2_audio.h"
#include "t2_board.h"

#include <errno.h>
#include <fcntl.h>
#include <math.h>
#include <stdio.h>
#include <string.h>
#include <sys/stat.h>
#include "driver/gpio.h"
#include "driver/usb_serial_jtag.h"
#include "esp_log.h"
#include "esp_system.h"
#include "esp_timer.h"
#include "esp_vfs.h"
#include "freertos/FreeRTOS.h"
#include "freertos/semphr.h"
#include "freertos/task.h"
#include "hal/usb_serial_jtag_ll.h"
#include "nvs.h"
#include "soc/rtc_cntl_reg.h"
#include "tusb.h"
#include "usb_device_uac.h"
#include "usb/t2_usb_desc.h"

static const char *TAG = "t2_usb";

#define NVS_NS              "t2usb"
#define NVS_KEY_AUDIO       "audio"
#define VFS_PATH            "/dev/t2usb"
#define STREAM_SEEN_US      300000LL    /* A stream counts as running this long after its last packet */
#define VFS_WRITE_MS        50          /* Console output waits this long for a slow host, then drops */

static bool s_composite = false;
static SemaphoreHandle_t s_rx_sem = NULL;   /* given whenever CDC data arrives */
static SemaphoreHandle_t s_tx_lock = NULL;  /* one writer on the CDC port at a time */
static volatile int64_t s_spk_seen_us = 0;
static volatile int64_t s_mic_seen_us = 0;
static volatile int s_host_volume = 100;
static volatile bool s_host_mute = false;
static volatile uint32_t s_spk_samples = 0;
static volatile uint32_t s_mic_samples = 0;
static volatile uint32_t s_mic_padded = 0;
static volatile uint32_t s_spk_late = 0;
static bool s_vfs_cr_seen = false;          /* CR just turned into LF: drop a following LF */

/* ============================================================================
 * Saved choice
 * ============================================================================ */

bool t2_usb_dev_audio_saved(void)
{
    nvs_handle_t h;
    uint8_t on = 1;     /* T2 is a USB speaker and microphone unless told otherwise */
    if (nvs_open(NVS_NS, NVS_READONLY, &h) == ESP_OK) {
        nvs_get_u8(h, NVS_KEY_AUDIO, &on);
        nvs_close(h);
    }
    return on != 0;
}

esp_err_t t2_usb_dev_set_audio_saved(bool on)
{
    nvs_handle_t h;
    esp_err_t err = nvs_open(NVS_NS, NVS_READWRITE, &h);
    if (err != ESP_OK) return err;
    err = nvs_set_u8(h, NVS_KEY_AUDIO, on ? 1 : 0);
    if (err == ESP_OK) err = nvs_commit(h);
    nvs_close(h);
    return err;
}

/* ============================================================================
 * USB audio: the computer's speaker stream into T2's mixer, T2's clean mic out
 * ============================================================================ */

static void apply_host_gain(void)
{
    /* The UAC component maps the computer's -50..0 dB slider to 0-100 */
    float gain = 0.0f;
    if (!s_host_mute && s_host_volume > 0) {
        gain = powf(10.0f, ((float)s_host_volume / 2.0f - 50.0f) / 20.0f);
    }
    t2_audio_host_set_gain(gain);
}

static esp_err_t uac_speaker_cb(uint8_t *buf, size_t len, void *ctx)
{
    (void)ctx;
    const int64_t now_us = esp_timer_get_time();
    const int64_t gap_us = now_us - s_spk_seen_us;
    if (s_spk_seen_us != 0 && gap_us > 2000 && gap_us < 100000) s_spk_late++;
    s_spk_seen_us = now_us;
    s_spk_samples += len / sizeof(int16_t);
    t2_audio_host_play_push((const int16_t *)buf, len / sizeof(int16_t));
    return ESP_OK;
}

static esp_err_t uac_mic_cb(uint8_t *buf, size_t len, size_t *bytes_read, void *ctx)
{
    (void)ctx;
    s_mic_seen_us = esp_timer_get_time();
    size_t want = len / sizeof(int16_t);
    size_t got = t2_audio_host_mic_read((int16_t *)buf, want);
    if (got < want) {
        memset(buf + got * sizeof(int16_t), 0, (want - got) * sizeof(int16_t)); /* keep time: pad */
    }
    s_mic_samples += want;
    s_mic_padded += want - got;
    *bytes_read = want * sizeof(int16_t);
    return ESP_OK;
}

static void uac_volume_cb(uint32_t volume, void *ctx)
{
    (void)ctx;
    s_host_volume = (volume > 100) ? 100 : (int)volume;
    apply_host_gain();
}

static void uac_mute_cb(uint32_t mute, void *ctx)
{
    (void)ctx;
    s_host_mute = mute != 0;
    apply_host_gain();
}

/* ============================================================================
 * CDC serial port
 * ============================================================================ */

void tud_cdc_rx_cb(uint8_t itf)
{
    (void)itf;
    if (s_rx_sem) xSemaphoreGive(s_rx_sem);
}

static void bootloader_task(void *arg)
{
    (void)arg;
    vTaskDelay(pdMS_TO_TICKS(50));      /* let the line-coding request finish */
    t2_usb_dev_reboot_to_bootloader();
}

/* Arduino's convention, so tools that know it can flash T2: open the port at 1200 baud */
void tud_cdc_line_coding_cb(uint8_t itf, cdc_line_coding_t const *coding)
{
    (void)itf;
    if (coding && coding->bit_rate == 1200) {
        xTaskCreate(bootloader_task, "t2_usb_boot", 2048, NULL, 10, NULL);
    }
}

/* When the computer sleeps, TinyUSB can miss it waking up again, or skip getting the port ready for more
 * data because the bus was asleep just then. Nothing retried either, so the port stayed dead both ways
 * until T2 restarted (a closed laptop lid, 2026-12-24). The console and USB Link read all the time: */
static void cdc_heal(void)
{
    static bool watching = false;
    /* The bus only ticks while the computer is awake: the first tick ends "suspended" */
    const bool asleep = tud_suspended();
    if (asleep != watching) {
        tud_sof_cb_enable(asleep);
        watching = asleep;
    }
    uint8_t none;
    tud_cdc_read(&none, 0);             /* asks for more data, unless that's already under way */
}

static int cdc_read(uint8_t *buf, size_t len, uint32_t timeout_ms)
{
    const int64_t deadline_us = esp_timer_get_time() + (int64_t)timeout_ms * 1000;
    cdc_heal();
    while (true) {
        uint32_t avail = tud_cdc_available();
        if (avail > 0) {
            return (int)tud_cdc_read(buf, (avail < len) ? avail : (uint32_t)len);
        }
        int64_t left_us = deadline_us - esp_timer_get_time();
        if (left_us <= 0) return 0;
        TickType_t ticks = pdMS_TO_TICKS(left_us / 1000);
        xSemaphoreTake(s_rx_sem, ticks ? ticks : 1);
    }
}

/* Caller holds s_tx_lock */
static int cdc_write_locked(const uint8_t *buf, size_t len, int64_t deadline_us)
{
    if (!tud_cdc_connected()) return (int)len;  /* nobody has the port open: drop, like a UART */
    size_t off = 0;
    while (off < len) {
        uint32_t room = tud_cdc_write_available();
        if (room == 0) {
            tud_cdc_write_flush();
            if (esp_timer_get_time() > deadline_us || !tud_cdc_connected()) break;
            vTaskDelay(1);
            continue;
        }
        off += tud_cdc_write(buf + off, (room < len - off) ? room : (uint32_t)(len - off));
    }
    tud_cdc_write_flush();
    return (off > 0 || len == 0) ? (int)off : -1;
}

static int cdc_write(const uint8_t *buf, size_t len, uint32_t timeout_ms)
{
    xSemaphoreTake(s_tx_lock, portMAX_DELAY);
    int n = cdc_write_locked(buf, len, esp_timer_get_time() + (int64_t)timeout_ms * 1000);
    xSemaphoreGive(s_tx_lock);
    return n;
}

int t2_usb_port_read(uint8_t *buf, size_t len, uint32_t timeout_ms)
{
    if (!buf || len == 0) return 0;
    if (s_composite) return cdc_read(buf, len, timeout_ms);
    return usb_serial_jtag_read_bytes(buf, len, pdMS_TO_TICKS(timeout_ms));
}

bool t2_usb_port_asleep(void)
{
    return s_composite && tud_mounted() && tud_suspended();
}

int t2_usb_port_write(const uint8_t *buf, size_t len, uint32_t timeout_ms)
{
    if (!buf) return -1;
    if (s_composite) return cdc_write(buf, len, timeout_ms);
    return usb_serial_jtag_write_bytes(buf, len, pdMS_TO_TICKS(timeout_ms));
}

/* ============================================================================
 * stdin/stdout/stderr on the CDC port, so the console and logs work as on USB-Serial/JTAG
 * ============================================================================ */

static int vfs_open(const char *path, int flags, int mode)
{
    (void)path; (void)flags; (void)mode;
    return 0;
}

static int vfs_close(int fd)
{
    (void)fd;
    return 0;
}

static int vfs_fstat(int fd, struct stat *st)
{
    (void)fd;
    memset(st, 0, sizeof(*st));
    st->st_mode = S_IFCHR;
    return 0;
}

static int vfs_fcntl(int fd, int cmd, int arg)
{
    (void)fd; (void)arg;
    return (cmd == F_GETFL) ? O_RDWR : 0;
}

/* Terminals expect CRLF: turn each LF into CRLF */
static ssize_t vfs_write(int fd, const void *data, size_t size)
{
    (void)fd;
    const uint8_t *p = data;
    const int64_t deadline_us = esp_timer_get_time() + VFS_WRITE_MS * 1000LL;
    xSemaphoreTake(s_tx_lock, portMAX_DELAY);
    size_t start = 0;
    for (size_t i = 0; i < size; i++) {
        if (p[i] == '\n') {
            if (i > start) cdc_write_locked(p + start, i - start, deadline_us);
            cdc_write_locked((const uint8_t *)"\r\n", 2, deadline_us);
            start = i + 1;
        }
    }
    if (size > start) cdc_write_locked(p + start, size - start, deadline_us);
    xSemaphoreGive(s_tx_lock);
    return (ssize_t)size;
}

/* Blocks for at least one byte. A lone CR (most terminals' Enter) becomes LF; CRLF becomes one LF. */
static ssize_t vfs_read(int fd, void *dst, size_t size)
{
    (void)fd;
    if (size == 0) return 0;
    uint8_t *out = dst;
    while (true) {
        int n = cdc_read(out, size, 1000);
        if (n <= 0) continue;
        size_t w = 0;
        for (int i = 0; i < n; i++) {
            uint8_t c = out[i];
            if (c == '\n' && s_vfs_cr_seen) {
                s_vfs_cr_seen = false;
                continue;
            }
            s_vfs_cr_seen = (c == '\r');
            out[w++] = (c == '\r') ? '\n' : c;
        }
        if (w > 0) return (ssize_t)w;
    }
}

static esp_err_t redirect_stdio(void)
{
    esp_vfs_t vfs = {
        .flags = ESP_VFS_FLAG_DEFAULT,
        .write = vfs_write,
        .read = vfs_read,
        .open = vfs_open,
        .close = vfs_close,
        .fstat = vfs_fstat,
        .fcntl = vfs_fcntl,
    };
    esp_err_t err = esp_vfs_register(VFS_PATH, &vfs, NULL);
    if (err != ESP_OK) return err;
    fflush(stdout);
    fflush(stderr);
    if (!freopen(VFS_PATH, "r", stdin) || !freopen(VFS_PATH, "w", stdout) ||
        !freopen(VFS_PATH, "w", stderr)) {
        return ESP_FAIL;
    }
    setvbuf(stdin, NULL, _IONBF, 0);
    return ESP_OK;
}

/* ============================================================================
 * Start-up, unplugging and the bootloader
 * ============================================================================ */

static bool vol_down_held(void)
{
    const gpio_config_t io = {
        .pin_bit_mask = 1ULL << T2_BTN_VOL_DOWN_GPIO,
        .mode = GPIO_MODE_INPUT,
        .pull_up_en = GPIO_PULLUP_ENABLE,   /* the board has a 10k pull-up too */
    };
    gpio_config(&io);
    esp_rom_delay_us(50);
    return gpio_get_level(T2_BTN_VOL_DOWN_GPIO) == 0;
}

esp_err_t t2_usb_dev_init(void)
{
    const bool saved = t2_usb_dev_audio_saved();
    const bool held = vol_down_held();
    if (!saved || held) {
        /* After a warm restart from the composite device the internal PHY still belongs to USB-OTG
         * (the routing lives in the RTC domain). Hand it back to USB-Serial/JTAG. */
        usb_serial_jtag_ll_phy_enable_external(false);
        ESP_LOGI(TAG, "USB: serial port only (%s)", held ? "Volume Down held at power-up" : "usbaudio off");
        return ESP_OK;
    }

    s_rx_sem = xSemaphoreCreateBinary();
    s_tx_lock = xSemaphoreCreateMutex();
    if (!s_rx_sem || !s_tx_lock) return ESP_ERR_NO_MEM;

    uac_device_config_t cfg = {
        .skip_tinyusb_init = false,     /* the component starts the OTG PHY, TinyUSB and its task */
        .output_cb = uac_speaker_cb,
        .input_cb = uac_mic_cb,
        .set_mute_cb = uac_mute_cb,
        .set_volume_cb = uac_volume_cb,
        .cb_ctx = NULL,
        .spk_itf_num = T2_ITF_AUDIO_SPK,
        .mic_itf_num = T2_ITF_AUDIO_MIC,
    };
    esp_err_t err = uac_device_init(&cfg);
    if (err != ESP_OK) {
        ESP_LOGE(TAG, "USB audio didn't start (%s): back to the serial port only", esp_err_to_name(err));
        usb_serial_jtag_ll_phy_enable_external(false);
        return err;
    }
    s_composite = true;
    apply_host_gain();

    err = redirect_stdio();
    if (err != ESP_OK) {
        ESP_LOGE(TAG, "Console on the USB serial port failed: %s", esp_err_to_name(err));
        return err;
    }
    ESP_LOGI(TAG, "USB: speaker + microphone (16 kHz mono) and serial port, %04X:%04X",
             T2_USB_VID, T2_USB_PID);
    return ESP_OK;
}

bool t2_usb_dev_is_composite(void)
{
    return s_composite;
}

void t2_usb_dev_unplug(int secs)
{
    if (s_composite) {
        tud_disconnect();
        vTaskDelay(pdMS_TO_TICKS(secs * 1000));
        tud_connect();
    } else {
        usb_serial_jtag_ll_phy_enable_pad(false);
        vTaskDelay(pdMS_TO_TICKS(secs * 1000));
        usb_serial_jtag_ll_phy_enable_pad(true);
    }
}

void t2_usb_dev_reboot_to_bootloader(void)
{
    if (s_composite) {
        tud_disconnect();               /* the computer sees T2 leave before the ROM's port appears */
        vTaskDelay(pdMS_TO_TICKS(100));
    }
    /* The ROM downloads over USB-Serial/JTAG: give it the PHY, and ask it to stay in download mode */
    usb_serial_jtag_ll_phy_enable_external(false);
    REG_WRITE(RTC_CNTL_OPTION1_REG, RTC_CNTL_FORCE_DOWNLOAD_BOOT);
    esp_restart();
}

void t2_usb_dev_get_info(t2_usb_dev_info_t *out)
{
    if (!out) return;
    const int64_t now_us = esp_timer_get_time();
    memset(out, 0, sizeof(*out));
    out->composite = s_composite;
    out->host_volume = s_host_volume;
    out->host_mute = s_host_mute;
    out->speaker_samples = s_spk_samples;
    out->mic_samples = s_mic_samples;
    out->mic_padded = s_mic_padded;
    out->speaker_late = s_spk_late;
    if (s_composite) {
        out->mounted = tud_mounted();
        out->serial_open = tud_cdc_connected();
        out->speaker_active = s_spk_seen_us && (now_us - s_spk_seen_us) < STREAM_SEEN_US;
        out->mic_active = s_mic_seen_us && (now_us - s_mic_seen_us) < STREAM_SEEN_US;
    } else {
        out->mounted = usb_serial_jtag_is_connected();
        out->serial_open = out->mounted;
    }
}
