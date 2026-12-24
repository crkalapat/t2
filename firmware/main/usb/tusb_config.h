/**
 * @file tusb_config.h
 * @brief TinyUSB settings for T2's composite device: UAC 2.0 speaker + microphone and a CDC-ACM
 *        serial port. The audio part comes from the usb_device_uac component's headers, sized by
 *        its Kconfig (16 kHz, 16-bit, mono each way: see sdkconfig.defaults).
 */
#pragma once

#ifdef __cplusplus
extern "C" {
#endif

#include "sdkconfig.h"
#include "uac_config.h"
#include "uac_descriptors.h"
#include "tusb_config_uac.h"

#define CFG_TUSB_RHPORT0_MODE       (OPT_MODE_DEVICE | OPT_MODE_FULL_SPEED)
#define CONFIG_USB_HS               0

#ifndef CFG_TUSB_MCU
#error CFG_TUSB_MCU must be defined
#endif

#define CFG_TUSB_OS                 OPT_OS_FREERTOS
#define CFG_TUSB_OS_INC_PATH        freertos/
#define CFG_TUSB_DEBUG              0
#define CFG_TUD_ENABLED             1
#define CFG_TUSB_MEM_SECTION
#define CFG_TUSB_MEM_ALIGN          __attribute__((aligned(4)))
#define CFG_TUD_ENDPOINT0_SIZE      64

/* Serial port: the console and Core's framed USB link. The link streams reply audio at 32 KB/s;
 * CDC holds the host off (NAK) when T2's buffer is full, so nothing is dropped and 2 KB (60 ms of
 * audio) is plenty. These live in internal RAM, which Wi-Fi's encryption needs. */
#define CFG_TUD_CDC                 1
#define CFG_TUD_CDC_RX_BUFSIZE      2048
#define CFG_TUD_CDC_TX_BUFSIZE      2048
#define CFG_TUD_CDC_EP_BUFSIZE      64

#ifdef __cplusplus
}
#endif
