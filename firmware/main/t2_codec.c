/**
 * @file t2_codec.c
 * @brief Shared I2C + Full-Duplex I2S (STD TX 64-bit frame + TDM RX 4x16-bit frame)
 *        for ES8311 (0x18), ES7210 (0x40), and pop-free PAM8302A amp (GPIO46).
 */

#include "t2_codec.h"
#include "t2_board.h"

#include <string.h>
#include "driver/gpio.h"
#include "driver/i2c_master.h"
#include "driver/i2s_std.h"
#include "driver/i2s_tdm.h"
#include "esp_codec_dev.h"
#include "esp_codec_dev_defaults.h"
#include "esp_log.h"
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"

static const char *TAG = "t2_codec";

static i2c_master_bus_handle_t s_i2c_bus = NULL;
static i2s_chan_handle_t s_tx_chan = NULL;
static i2s_chan_handle_t s_rx_chan = NULL;
static esp_codec_dev_handle_t s_dac_dev = NULL;
static esp_codec_dev_handle_t s_adc_dev = NULL;
static bool s_amp_on = false;
static bool s_ready = false;

static int16_t s_tx_stereo_buf[1024]; /* 512 mono frames -> 1024 stereo samples */

static esp_err_t init_amp_gpio(void)
{
    gpio_config_t cfg = {
        .pin_bit_mask = (1ULL << T2_AMP_EN_GPIO),
        .mode = GPIO_MODE_OUTPUT,
        .pull_up_en = GPIO_PULLUP_DISABLE,
        .pull_down_en = GPIO_PULLDOWN_ENABLE,
        .intr_type = GPIO_INTR_DISABLE,
    };
    ESP_ERROR_CHECK(gpio_config(&cfg));
    gpio_set_level(T2_AMP_EN_GPIO, !T2_AMP_ENABLE_LEVEL);
    s_amp_on = false;
    return ESP_OK;
}

void t2_codec_amp_enable(bool enable)
{
    if (enable == s_amp_on) return;
    gpio_set_level(T2_AMP_EN_GPIO, enable ? T2_AMP_ENABLE_LEVEL : !T2_AMP_ENABLE_LEVEL);
    s_amp_on = enable;
    if (enable) {
        vTaskDelay(pdMS_TO_TICKS(T2_AMP_WAKE_DELAY_MS));
    }
}

bool t2_codec_amp_is_enabled(void)
{
    return s_amp_on;
}

static esp_err_t init_i2c(void)
{
    i2c_master_bus_config_t bus_cfg = {
        .i2c_port = T2_I2C_PORT,
        .sda_io_num = T2_I2C_SDA_GPIO,
        .scl_io_num = T2_I2C_SCL_GPIO,
        .clk_source = I2C_CLK_SRC_DEFAULT,
        .glitch_ignore_cnt = 7,
        .flags.enable_internal_pullup = false, /* Board has external 2.2k pull-ups R10/R11 */
    };
    return i2c_new_master_bus(&bus_cfg, &s_i2c_bus);
}

static esp_err_t init_i2s_full_duplex(void)
{
    /* Shared full-duplex I2S0:
     *   TX (ES8311, STD master): 2 slots x 32-bit slot width (16-bit data) = 64 BCLK/LRCK
     *   RX (ES7210, TDM slave):  4 slots x 16-bit slot width (16-bit data) = 64 BCLK/LRCK
     *   MCLK = 256 * 16000 = 4.096 MHz, BCLK = 64 * 16000 = 1.024 MHz (bclk_div = 4).
     *   ESP-IDF v5.4 automatically binds TX & RX into one sample-synchronous full-duplex bus!
     */
    i2s_chan_config_t chan_cfg = I2S_CHANNEL_DEFAULT_CONFIG(T2_I2S_PORT, I2S_ROLE_MASTER);
    chan_cfg.dma_desc_num = 6;
    chan_cfg.dma_frame_num = 256; /* 16 ms per DMA descriptor -> ~64-96 ms total buffering */
    chan_cfg.auto_clear_after_cb = true;

    esp_err_t err = i2s_new_channel(&chan_cfg, &s_tx_chan, &s_rx_chan);
    if (err != ESP_OK) return err;

    /* 1. Initialize TX first (Master, STD mode, 32-bit slots -> 64 bits/frame) */
    i2s_std_config_t tx_cfg = {
        .clk_cfg = {
            .sample_rate_hz = T2_AUDIO_SAMPLE_RATE,
            .clk_src = I2S_CLK_SRC_DEFAULT,
            .mclk_multiple = I2S_MCLK_MULTIPLE_256,
        },
        .slot_cfg = I2S_STD_PHILIPS_SLOT_DEFAULT_CONFIG(I2S_DATA_BIT_WIDTH_16BIT, I2S_SLOT_MODE_STEREO),
        .gpio_cfg = {
            .mclk = T2_I2S_MCLK_GPIO,
            .bclk = T2_I2S_BCLK_GPIO,
            .ws   = T2_I2S_LRCK_GPIO,
            .dout = T2_I2S_DOUT_GPIO,
            .din  = I2S_GPIO_UNUSED,
            .invert_flags = { false, false, false },
        },
    };
    tx_cfg.slot_cfg.slot_bit_width = I2S_SLOT_BIT_WIDTH_32BIT;

    err = i2s_channel_init_std_mode(s_tx_chan, &tx_cfg);
    if (err != ESP_OK) {
        ESP_LOGE(TAG, "I2S TX STD init failed: %s", esp_err_to_name(err));
        return err;
    }

    /* 2. Initialize RX second (TDM 4x16-bit -> 64 bits/frame, auto-binds as full-duplex slave) */
    i2s_tdm_config_t rx_cfg = {
        .clk_cfg = {
            .sample_rate_hz = T2_AUDIO_SAMPLE_RATE,
            .clk_src = I2S_CLK_SRC_DEFAULT,
            .mclk_multiple = I2S_MCLK_MULTIPLE_256,
        },
        .slot_cfg = I2S_TDM_PHILIPS_SLOT_DEFAULT_CONFIG(
            I2S_DATA_BIT_WIDTH_16BIT,
            I2S_SLOT_MODE_STEREO,
            I2S_TDM_SLOT0 | I2S_TDM_SLOT1 | I2S_TDM_SLOT2 | I2S_TDM_SLOT3
        ),
        .gpio_cfg = {
            .mclk = T2_I2S_MCLK_GPIO,
            .bclk = T2_I2S_BCLK_GPIO,
            .ws   = T2_I2S_LRCK_GPIO,
            .dout = I2S_GPIO_UNUSED,
            .din  = T2_I2S_DIN_GPIO,
            .invert_flags = { false, false, false },
        },
    };

    err = i2s_channel_init_tdm_mode(s_rx_chan, &rx_cfg);
    if (err != ESP_OK) {
        ESP_LOGE(TAG, "I2S RX TDM init failed: %s", esp_err_to_name(err));
        return err;
    }

    /* Do NOT enable the channels here: esp_codec_dev_open() disables, reconfigures (TX ends up
     * 2x32-bit STD, RX 4x16-bit TDM) and re-enables both channels itself. */
    return ESP_OK;
}

static esp_err_t init_codecs(float mic_gain_db, float echo_gain_db)
{
    /* Shared I2S data interface for esp_codec_dev */
    audio_codec_i2s_cfg_t i2s_cfg = {
        .port = T2_I2S_PORT,
        .tx_handle = s_tx_chan,
        .rx_handle = s_rx_chan,
    };
    const audio_codec_data_if_t *data_if = audio_codec_new_i2s_data(&i2s_cfg);
    if (!data_if) return ESP_ERR_NO_MEM;

    /* ---- ES8311 DAC (0x18 7-bit -> 0x30 8-bit) ---- */
    audio_codec_i2c_cfg_t dac_i2c_cfg = {
        .port = T2_I2C_PORT,
        .addr = ES8311_CODEC_DEFAULT_ADDR, /* 0x30 (7-bit 0x18) */
        .bus_handle = s_i2c_bus,
    };
    const audio_codec_ctrl_if_t *dac_ctrl = audio_codec_new_i2c_ctrl(&dac_i2c_cfg);
    const audio_codec_gpio_if_t *gpio_if = audio_codec_new_gpio();

    es8311_codec_cfg_t es8311_cfg = {
        .ctrl_if = dac_ctrl,
        .gpio_if = gpio_if,
        .codec_mode = ESP_CODEC_DEV_WORK_MODE_DAC,
        .pa_pin = -1, /* We manage PAM8302A GPIO46 directly for instant pop-free gating */
        .use_mclk = true,
        .digital_mic = false,
        .invert_mclk = false,
        .invert_sclk = false,
        .hw_gain = { .pa_voltage = 5.0f, .codec_dac_voltage = 3.3f },
        .mclk_div = T2_AUDIO_MCLK_MULTIPLE,
    };
    const audio_codec_if_t *es8311_if = es8311_codec_new(&es8311_cfg);
    if (!es8311_if) {
        ESP_LOGE(TAG, "Failed to create ES8311 codec interface");
        return ESP_FAIL;
    }

    esp_codec_dev_cfg_t dac_dev_cfg = {
        .dev_type = ESP_CODEC_DEV_TYPE_OUT,
        .codec_if = es8311_if,
        .data_if = data_if,
    };
    s_dac_dev = esp_codec_dev_new(&dac_dev_cfg);
    if (!s_dac_dev) return ESP_FAIL;

    esp_codec_dev_sample_info_t dac_fs = {
        .bits_per_sample = T2_AUDIO_BITS,
        .channel = 2,
        .channel_mask = 0,
        .sample_rate = T2_AUDIO_SAMPLE_RATE,
        .mclk_multiple = T2_AUDIO_MCLK_MULTIPLE,
    };
    esp_err_t err = esp_codec_dev_open(s_dac_dev, &dac_fs);
    if (err != ESP_OK) {
        ESP_LOGE(TAG, "ES8311 open failed: %s (check I2C 0x18)", esp_err_to_name(err));
        return err;
    }
    /* Keep ES8311 DAC at high linear headroom (90%) and apply smooth DSP volume + limiter */
    esp_codec_dev_set_out_vol(s_dac_dev, 90);
    esp_codec_dev_set_out_mute(s_dac_dev, false);

    /* ---- ES7210 4-ch ADC (0x40 7-bit -> 0x80 8-bit) ---- */
    audio_codec_i2c_cfg_t adc_i2c_cfg = {
        .port = T2_I2C_PORT,
        .addr = ES7210_CODEC_DEFAULT_ADDR, /* 0x80 (7-bit 0x40) */
        .bus_handle = s_i2c_bus,
    };
    const audio_codec_ctrl_if_t *adc_ctrl = audio_codec_new_i2c_ctrl(&adc_i2c_cfg);

    es7210_codec_cfg_t es7210_cfg = {
        .ctrl_if = adc_ctrl,
        .master_mode = false,
        .mic_selected = ES7210_SEL_MIC1 | ES7210_SEL_MIC2 | ES7210_SEL_MIC3, /* R, L, EchoRef */
        .mclk_src = ES7210_MCLK_FROM_PAD,
        .mclk_div = T2_AUDIO_MCLK_MULTIPLE,
    };
    const audio_codec_if_t *es7210_if = es7210_codec_new(&es7210_cfg);
    if (!es7210_if) {
        ESP_LOGE(TAG, "Failed to create ES7210 codec interface");
        return ESP_FAIL;
    }

    esp_codec_dev_cfg_t adc_dev_cfg = {
        .dev_type = ESP_CODEC_DEV_TYPE_IN,
        .codec_if = es7210_if,
        .data_if = data_if,
    };
    s_adc_dev = esp_codec_dev_new(&adc_dev_cfg);
    if (!s_adc_dev) return ESP_FAIL;

    esp_codec_dev_sample_info_t adc_fs = {
        .bits_per_sample = T2_AUDIO_BITS,
        .channel = T2_TDM_SLOTS,
        /* All 4 slots must be active: the I2S TDM driver only DMAs the slots in this mask, so a
         * 3-slot mask packs 3 samples per frame and breaks the 4-wide [R, Ref, L, Unused] reads. */
        .channel_mask = ESP_CODEC_DEV_MAKE_CHANNEL_MASK(0) |
                        ESP_CODEC_DEV_MAKE_CHANNEL_MASK(1) |
                        ESP_CODEC_DEV_MAKE_CHANNEL_MASK(2) |
                        ESP_CODEC_DEV_MAKE_CHANNEL_MASK(3),
        .sample_rate = T2_AUDIO_SAMPLE_RATE,
        .mclk_multiple = T2_AUDIO_MCLK_MULTIPLE,
    };
    err = esp_codec_dev_open(s_adc_dev, &adc_fs);
    if (err != ESP_OK) {
        ESP_LOGE(TAG, "ES7210 open failed: %s (check I2C 0x40)", esp_err_to_name(err));
        return err;
    }

    t2_codec_set_mic_gain(mic_gain_db);
    t2_codec_set_echo_gain(echo_gain_db);

    ESP_LOGI(TAG, "Audio codecs online: ES8311(0x18) + ES7210(0x40) @ %d Hz TDM", T2_AUDIO_SAMPLE_RATE);
    return ESP_OK;
}

esp_err_t t2_codec_init(float mic_gain_db, float echo_gain_db)
{
    ESP_ERROR_CHECK(init_amp_gpio());
    ESP_ERROR_CHECK(init_i2c());

    int found = t2_codec_i2c_scan(true);
    if (found == 0) {
        ESP_LOGW(TAG, "No I2C codecs detected (expected 0x18 & 0x40). Continuing in degraded mode.");
        return ESP_ERR_NOT_FOUND;
    }

    esp_err_t err = init_i2s_full_duplex();
    if (err != ESP_OK) return err;

    err = init_codecs(mic_gain_db, echo_gain_db);
    if (err != ESP_OK) return err;

    s_ready = true;
    return ESP_OK;
}

esp_err_t t2_codec_set_dac_volume(int vol_pct)
{
    if (!s_dac_dev) return ESP_ERR_INVALID_STATE;
    if (vol_pct < 0) vol_pct = 0;
    if (vol_pct > 100) vol_pct = 100;
    return esp_codec_dev_set_out_vol(s_dac_dev, vol_pct);
}

esp_err_t t2_codec_set_dac_mute(bool mute)
{
    if (!s_dac_dev) return ESP_ERR_INVALID_STATE;
    return esp_codec_dev_set_out_mute(s_dac_dev, mute);
}

esp_err_t t2_codec_set_mic_gain(float gain_db)
{
    if (!s_adc_dev) return ESP_ERR_INVALID_STATE;
    /* Ch1 (bit 0) = Right mic U8, Ch2 (bit 1) = Left mic U6 */
    uint16_t mask = ESP_CODEC_DEV_MAKE_CHANNEL_MASK(T2_ES7210_IN_MIC_RIGHT) |
                    ESP_CODEC_DEV_MAKE_CHANNEL_MASK(T2_ES7210_IN_MIC_LEFT);
    return esp_codec_dev_set_in_channel_gain(s_adc_dev, mask, gain_db);
}

esp_err_t t2_codec_set_echo_gain(float gain_db)
{
    if (!s_adc_dev) return ESP_ERR_INVALID_STATE;
    /* Ch3 (bit 2) = Hardware echo reference */
    uint16_t mask = ESP_CODEC_DEV_MAKE_CHANNEL_MASK(T2_ES7210_IN_ECHO_REF);
    return esp_codec_dev_set_in_channel_gain(s_adc_dev, mask, gain_db);
}

esp_err_t t2_codec_read_tdm(int16_t *dst_tdm, size_t frames, size_t *out_frames, uint32_t timeout_ms)
{
    if (!s_rx_chan || !dst_tdm) return ESP_ERR_INVALID_STATE;
    size_t want_bytes = frames * T2_TDM_SLOTS * sizeof(int16_t);
    size_t got_bytes = 0;
    esp_err_t err = i2s_channel_read(s_rx_chan, dst_tdm, want_bytes, &got_bytes, pdMS_TO_TICKS(timeout_ms));
    if (out_frames) {
        *out_frames = got_bytes / (T2_TDM_SLOTS * sizeof(int16_t));
    }
    return err;
}

esp_err_t t2_codec_write_mono(const int16_t *mono_pcm, size_t frames, uint32_t timeout_ms)
{
    if (!s_tx_chan || !mono_pcm) return ESP_ERR_INVALID_STATE;

    size_t offset = 0;
    while (offset < frames) {
        size_t chunk = frames - offset;
        if (chunk > 512) chunk = 512;
        for (size_t i = 0; i < chunk; i++) {
            int16_t s = mono_pcm[offset + i];
            s_tx_stereo_buf[2 * i]     = s;
            s_tx_stereo_buf[2 * i + 1] = s;
        }
        size_t written = 0;
        esp_err_t err = i2s_channel_write(s_tx_chan, s_tx_stereo_buf,
                                          chunk * 2 * sizeof(int16_t),
                                          &written, pdMS_TO_TICKS(timeout_ms));
        if (err != ESP_OK) return err;
        offset += chunk;
    }
    return ESP_OK;
}

int t2_codec_i2c_scan(bool verbose)
{
    if (!s_i2c_bus) return 0;
    int found = 0;
    for (uint8_t addr = 0x08; addr < 0x78; addr++) {
        if (i2c_master_probe(s_i2c_bus, addr, 25) == ESP_OK) {
            found++;
            if (verbose) {
                const char *name = (addr == T2_ES8311_I2C_ADDR_7BIT) ? "ES8311 DAC" :
                                   (addr == T2_ES7210_I2C_ADDR_7BIT) ? "ES7210 ADC" : "unknown";
                ESP_LOGI(TAG, "I2C device found at 0x%02X (%s)", addr, name);
            }
        }
    }
    return found;
}

bool t2_codec_is_ready(void)
{
    return s_ready;
}
