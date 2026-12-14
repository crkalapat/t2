/**
 * @file t2_codec.h
 * @brief T2 Audio Hardware Abstraction: I2C, Shared Full-Duplex I2S (STD TX + TDM RX),
 *        ES8311 DAC, ES7210 4-ch ADC (Right Mic, Left Mic, Echo Ref), and PAM8302A Amp.
 */

#pragma once

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include "esp_err.h"

#ifdef __cplusplus
extern "C" {
#endif

esp_err_t t2_codec_init(float mic_gain_db, float echo_gain_db);

/* Pop-free PAM8302A amplifier gating (GPIO46) */
void t2_codec_amp_enable(bool enable);
bool t2_codec_amp_is_enabled(void);

/* ES8311 hardware DAC volume (0..100) & mute */
esp_err_t t2_codec_set_dac_volume(int vol_pct);
esp_err_t t2_codec_set_dac_mute(bool mute);

/* ES7210 channel gains (ch1=Right mic, ch2=Left mic, ch3=Echo ref) */
esp_err_t t2_codec_set_mic_gain(float gain_db);
esp_err_t t2_codec_set_echo_gain(float gain_db);

/**
 * Read 4-slot 16-bit TDM frames from ES7210.
 * @param dst_tdm   Buffer receiving interleaved [R, L, EchoRef, Unused] int16 samples.
 * @param frames    Number of 4-slot frames to read.
 * @param out_frames Actual frames read.
 */
esp_err_t t2_codec_read_tdm(int16_t *dst_tdm, size_t frames, size_t *out_frames, uint32_t timeout_ms);

/**
 * Write mono 16-bit PCM frames to ES8311 (duplicated to stereo L/R internally).
 * @param mono_pcm  Mono 16-bit PCM samples.
 * @param frames    Number of mono samples.
 */
esp_err_t t2_codec_write_mono(const int16_t *mono_pcm, size_t frames, uint32_t timeout_ms);

/**
 * Diagnostic: scan the I2C bus and log found devices (expect 0x18 ES8311, 0x40 ES7210).
 */
int t2_codec_i2c_scan(bool verbose);

bool t2_codec_is_ready(void);

#ifdef __cplusplus
}
#endif
