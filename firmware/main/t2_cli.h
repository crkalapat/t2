/**
 * @file t2_cli.h
 * @brief Interactive USB-Serial/JTAG bring-up, calibration, and configuration CLI.
 */

#pragma once

#include "esp_err.h"

#ifdef __cplusplus
extern "C" {
#endif

esp_err_t t2_cli_init(void);

#ifdef __cplusplus
}
#endif
