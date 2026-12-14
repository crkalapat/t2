/**
 * @file t2_power.c
 * @brief USB-C CC1/CC2 ADC1 sensing and dynamic power-budget selection.
 */

#include "t2_power.h"
#include "t2_board.h"

#include "esp_adc/adc_cali.h"
#include "esp_adc/adc_cali_scheme.h"
#include "esp_adc/adc_oneshot.h"
#include "esp_log.h"

static const char *TAG = "t2_power";

static adc_oneshot_unit_handle_t s_adc = NULL;
static adc_cali_handle_t s_cali = NULL;
static bool s_high_power_ok = false;
static t2_power_info_t s_info = {
    .tier = T2_USB_POWER_DEFAULT_500MA,
    .max_led_ma = T2_PWR_DEFAULT_LED_MA_MAX,
    .max_volume_pct = T2_PWR_DEFAULT_VOL_MAX_PCT,
};

static int read_channel_mv(adc_channel_t ch)
{
    /* Average 16 samples: CC sits behind 100k series R37/R38 + ESD cap */
    int sum = 0;
    const int N = 16;
    for (int i = 0; i < N; i++) {
        int raw = 0;
        if (adc_oneshot_read(s_adc, ch, &raw) == ESP_OK) {
            int mv = 0;
            if (s_cali && adc_cali_raw_to_voltage(s_cali, raw, &mv) == ESP_OK) {
                sum += mv;
            } else {
                /* Fallback linear estimate at 12 dB atten (~3.1 V full-scale / 4095) */
                sum += (raw * 3100) / 4095;
            }
        }
    }
    return sum / N;
}

esp_err_t t2_power_init(bool high_power_ok)
{
    s_high_power_ok = high_power_ok;

    adc_oneshot_unit_init_cfg_t unit_cfg = {
        .unit_id = ADC_UNIT_1,
        .ulp_mode = ADC_ULP_MODE_DISABLE,
    };
    esp_err_t err = adc_oneshot_new_unit(&unit_cfg, &s_adc);
    if (err != ESP_OK) {
        ESP_LOGE(TAG, "ADC1 init failed: %s", esp_err_to_name(err));
        return err;
    }

    adc_oneshot_chan_cfg_t chan_cfg = {
        .atten = ADC_ATTEN_DB_12,
        .bitwidth = ADC_BITWIDTH_DEFAULT,
    };
    ESP_ERROR_CHECK(adc_oneshot_config_channel(s_adc, T2_CC1_ADC_CH, &chan_cfg));
    ESP_ERROR_CHECK(adc_oneshot_config_channel(s_adc, T2_CC2_ADC_CH, &chan_cfg));

#if ADC_CALI_SCHEME_CURVE_FITTING_SUPPORTED
    adc_cali_curve_fitting_config_t cali_cfg = {
        .unit_id = ADC_UNIT_1,
        .atten = ADC_ATTEN_DB_12,
        .bitwidth = ADC_BITWIDTH_DEFAULT,
    };
    if (adc_cali_create_scheme_curve_fitting(&cali_cfg, &s_cali) != ESP_OK) {
        s_cali = NULL;
    }
#endif

    return t2_power_sample(NULL);
}

esp_err_t t2_power_sample(t2_power_info_t *out)
{
    if (!s_adc) return ESP_ERR_INVALID_STATE;

    int cc1 = read_channel_mv(T2_CC1_ADC_CH);
    int cc2 = read_channel_mv(T2_CC2_ADC_CH);
    int active = (cc1 > cc2) ? cc1 : cc2;

    t2_usb_power_tier_t tier;
    uint16_t led_ma;
    uint8_t vol_cap;

    if (active >= T2_CC_THRESH_3P0A_MV) {
        tier = T2_USB_POWER_USBC_3P0A;
        led_ma = s_high_power_ok ? T2_PWR_USBC_HIGH_LED_MA_MAX : T2_PWR_USBC_SAFE_LED_MA_MAX;
        vol_cap = s_high_power_ok ? T2_PWR_USBC_HIGH_VOL_MAX_PCT : T2_PWR_USBC_SAFE_VOL_MAX_PCT;
    } else if (active >= T2_CC_THRESH_1P5A_MV) {
        tier = T2_USB_POWER_USBC_1P5A;
        led_ma = s_high_power_ok ? T2_PWR_USBC_HIGH_LED_MA_MAX : T2_PWR_USBC_SAFE_LED_MA_MAX;
        vol_cap = s_high_power_ok ? T2_PWR_USBC_HIGH_VOL_MAX_PCT : T2_PWR_USBC_SAFE_VOL_MAX_PCT;
    } else {
        tier = T2_USB_POWER_DEFAULT_500MA;
        led_ma = T2_PWR_DEFAULT_LED_MA_MAX;
        vol_cap = T2_PWR_DEFAULT_VOL_MAX_PCT;
    }

    s_info.cc1_mv = cc1;
    s_info.cc2_mv = cc2;
    s_info.active_cc_mv = active;
    s_info.tier = tier;
    s_info.max_led_ma = led_ma;
    s_info.max_volume_pct = vol_cap;

    ESP_LOGI(TAG, "USB-C CC1=%d mV CC2=%d mV -> %s (LED cap=%u mA, max vol=%u%%)",
             cc1, cc2, t2_power_tier_name(tier), led_ma, vol_cap);

    if (out) *out = s_info;
    return ESP_OK;
}

void t2_power_get_info(t2_power_info_t *out)
{
    if (out) *out = s_info;
}

const char *t2_power_tier_name(t2_usb_power_tier_t tier)
{
    switch (tier) {
        case T2_USB_POWER_USBC_3P0A:    return "USB-C 3.0A";
        case T2_USB_POWER_USBC_1P5A:    return "USB-C 1.5A";
        case T2_USB_POWER_DEFAULT_500MA:
        default:                        return "Default USB (500mA)";
    }
}
