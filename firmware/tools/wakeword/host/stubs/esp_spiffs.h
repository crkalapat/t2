#pragma once
#include <stdbool.h>
#include "esp_err.h"
typedef struct { const char *base_path; const char *partition_label; int max_files; bool format_if_mount_failed; } esp_vfs_spiffs_conf_t;
static inline esp_err_t esp_vfs_spiffs_register(const esp_vfs_spiffs_conf_t *c) { (void)c; return ESP_OK; }
/* The model path on T2 is /storage/franklin_mww.bin: read it from $T2_MODEL instead */
#include <stdio.h>
#include <stdlib.h>
static inline FILE *host_fopen(const char *path, const char *mode) { (void)path; return fopen(getenv("T2_MODEL"), mode); }
#define fopen host_fopen
