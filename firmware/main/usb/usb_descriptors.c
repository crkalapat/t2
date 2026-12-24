/**
 * @file usb_descriptors.c
 * @brief USB descriptors for T2: a UAC 2.0 speaker + microphone that macOS, Windows and Linux use
 *        without a driver, and a CDC-ACM serial port for the console and Core's USB link.
 */

#include <stdio.h>
#include <string.h>
#include "esp_mac.h"
#include "tusb.h"
#include "t2_usb_desc.h"

static const tusb_desc_device_t s_desc_device = {
    .bLength            = sizeof(tusb_desc_device_t),
    .bDescriptorType    = TUSB_DESC_DEVICE,
    .bcdUSB             = 0x0200,
    /* Interface Association Descriptors group audio and CDC into one device each */
    .bDeviceClass       = TUSB_CLASS_MISC,
    .bDeviceSubClass    = MISC_SUBCLASS_COMMON,
    .bDeviceProtocol    = MISC_PROTOCOL_IAD,
    .bMaxPacketSize0    = CFG_TUD_ENDPOINT0_SIZE,
    .idVendor           = T2_USB_VID,
    .idProduct          = T2_USB_PID,
    .bcdDevice          = 0x0100,
    .iManufacturer      = 0x01,
    .iProduct           = 0x02,
    .iSerialNumber      = 0x03,
    .bNumConfigurations = 0x01,
};

uint8_t const *tud_descriptor_device_cb(void)
{
    return (uint8_t const *)&s_desc_device;
}

#define CONFIG_TOTAL_LEN    (TUD_CONFIG_DESC_LEN + TUD_AUDIO_DEVICE_DESC_LEN + TUD_CDC_DESC_LEN)

/* Strings 4-6 are the audio function's (control, speaker, microphone), 7 the serial port's */
#define STR_AUDIO           4
#define STR_CDC             7

static const uint8_t s_desc_configuration[] = {
    /* T2 draws its own budget from the USB-C CC pins (t2_power.c); 500 mA is the USB 2.0 ceiling */
    TUD_CONFIG_DESCRIPTOR(1, T2_ITF_TOTAL, 0, CONFIG_TOTAL_LEN, 0x00, 500),
    TUD_AUDIO_DESCRIPTOR(T2_ITF_AUDIO_CONTROL, STR_AUDIO, T2_EP_AUDIO_OUT, T2_EP_AUDIO_IN, T2_EP_AUDIO_FB),
    TUD_CDC_DESCRIPTOR(T2_ITF_CDC, STR_CDC, T2_EP_CDC_NOTIF, 8, T2_EP_CDC_OUT, T2_EP_CDC_IN, CFG_TUD_CDC_EP_BUFSIZE),
};

_Static_assert(T2_ITF_AUDIO_SPK == T2_ITF_AUDIO_CONTROL + 1 && T2_ITF_AUDIO_MIC == T2_ITF_AUDIO_CONTROL + 2,
               "TUD_AUDIO_DESCRIPTOR numbers the streaming interfaces right after the control one");

uint8_t const *tud_descriptor_configuration_cb(uint8_t index)
{
    (void)index;
    return s_desc_configuration;
}

static char s_serial[13];

static const char *const s_strings[] = {
    (const char[]){ 0x09, 0x04 },   /* 0: English (0x0409) */
    "Franklin",                     /* 1: manufacturer */
    "T2",                           /* 2: product: the name macOS shows in Sound settings */
    s_serial,                       /* 3: serial number, from the chip's MAC address */
    "T2",                           /* 4: audio control */
    "T2 Speaker",                   /* 5: speaker stream */
    "T2 Microphone",                /* 6: microphone stream */
    "T2 Serial",                    /* 7: serial port */
};

static uint16_t s_desc_str[32];

uint16_t const *tud_descriptor_string_cb(uint8_t index, uint16_t langid)
{
    (void)langid;
    uint8_t chr_count;

    if (index == 0) {
        memcpy(&s_desc_str[1], s_strings[0], 2);
        chr_count = 1;
    } else {
        if (index >= sizeof(s_strings) / sizeof(s_strings[0])) return NULL;
        if (index == 3 && s_serial[0] == '\0') {
            uint8_t mac[6] = {0};
            esp_read_mac(mac, ESP_MAC_WIFI_STA);
            snprintf(s_serial, sizeof(s_serial), "%02X%02X%02X%02X%02X%02X",
                     mac[0], mac[1], mac[2], mac[3], mac[4], mac[5]);
        }
        const char *str = s_strings[index];
        chr_count = (uint8_t)strlen(str);
        if (chr_count > 31) chr_count = 31;
        for (uint8_t i = 0; i < chr_count; i++) {
            s_desc_str[1 + i] = (uint8_t)str[i];
        }
    }

    s_desc_str[0] = (uint16_t)((TUSB_DESC_STRING << 8) | (2 * chr_count + 2));
    return s_desc_str;
}
