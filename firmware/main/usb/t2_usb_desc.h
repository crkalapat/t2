/**
 * @file t2_usb_desc.h
 * @brief Interfaces and endpoints of T2's composite USB device: a USB speaker and microphone
 *        (UAC 2.0, interfaces 0-2) and a serial port (CDC-ACM, interfaces 3-4).
 */
#pragma once

enum {
    T2_ITF_AUDIO_CONTROL = 0,
    T2_ITF_AUDIO_SPK,       /* computer -> T2's speaker */
    T2_ITF_AUDIO_MIC,       /* T2's microphones -> computer */
    T2_ITF_CDC,             /* console and Core's USB link */
    T2_ITF_CDC_DATA,
    T2_ITF_TOTAL
};

/* The ESP32-S3 has 6 endpoints besides EP0, and only 5 TX FIFOs (EP0 IN takes one), so this uses
 * all 4 IN endpoints it can: speaker feedback, microphone, CDC notify and CDC data. */
#define T2_EP_AUDIO_OUT     0x01
#define T2_EP_AUDIO_FB      0x81
#define T2_EP_AUDIO_IN      0x82
#define T2_EP_CDC_NOTIF     0x83
#define T2_EP_CDC_OUT       0x04
#define T2_EP_CDC_IN        0x84

/* Espressif's vendor ID, and a product ID T2 picked so the serial-only port (0x1001) and the
 * ROM's download port can be told apart from T2 with sound */
#define T2_USB_VID          0x303A
#define T2_USB_PID          0x4001
