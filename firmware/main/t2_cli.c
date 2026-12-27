/**
 * @file t2_cli.c
 * @brief Bring-up & configuration console on T2's USB serial port (`status`, `power`, `i2c`,
 *        `mic`, `tone`, `vol`, `leds`, `wifi`, `server`, `mode`, `gain`, `usbaudio`, `reboot`).
 *        The port is the composite device's CDC-ACM port, or USB-Serial/JTAG (t2_usb_dev.h).
 */

#include "t2_cli.h"
#include "t2_ambient.h"
#include "t2_audio.h"
#include "t2_board.h"
#include "t2_codec.h"
#include "t2_leds.h"
#include "t2_link.h"
#include "t2_power.h"
#include "t2_state.h"
#include "t2_timers.h"
#include "t2_usb_dev.h"
#include "t2_usb_link.h"
#include "t2_wifi.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/time.h>
#include <time.h>
#include "cJSON.h"
#include "esp_console.h"
#include "driver/usb_serial_jtag.h"
#include "driver/usb_serial_jtag_vfs.h"
#include "linenoise/linenoise.h"
#include "esp_heap_caps.h"
#include "esp_log.h"
#include "esp_timer.h"
#include "esp_system.h"
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"

static const char *TAG = "t2_cli";

/* top [secs]: each task's share of one core over a few seconds (needs FreeRTOS run-time stats) */
static int cmd_top(int argc, char **argv)
{
#if CONFIG_FREERTOS_GENERATE_RUN_TIME_STATS
    int secs = (argc > 1) ? atoi(argv[1]) : 3;
    if (secs < 1 || secs > 30) secs = 3;
    UBaseType_t n = uxTaskGetNumberOfTasks() + 4;
    TaskStatus_t *a = heap_caps_calloc(n, sizeof(TaskStatus_t), MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT);
    TaskStatus_t *b = heap_caps_calloc(n, sizeof(TaskStatus_t), MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT);
    if (!a || !b) { free(a); free(b); return 1; }
    configRUN_TIME_COUNTER_TYPE ta = 0, tb = 0;
    UBaseType_t na = uxTaskGetSystemState(a, n, &ta);
    vTaskDelay(pdMS_TO_TICKS(secs * 1000));
    UBaseType_t nb = uxTaskGetSystemState(b, n, &tb);
    double span = (double)(tb - ta);   /* run-time counter ticks per core over the interval */
    printf("%-16s core  %%of-core\n", "task");
    for (UBaseType_t i = 0; i < nb; i++) {
        for (UBaseType_t j = 0; j < na; j++) {
            if (a[j].xHandle != b[i].xHandle) continue;
            double pct = span > 0 ? 100.0 * (double)(b[i].ulRunTimeCounter - a[j].ulRunTimeCounter) / span : 0;
            if (pct >= 0.5) {
                int core = (int)b[i].xCoreID;
                printf("%-16s %4s  %6.1f\n", b[i].pcTaskName, core > 1 ? "any" : (core ? "1" : "0"), pct);
            }
            break;
        }
    }
    free(a); free(b);
    return 0;
#else
    printf("Build with CONFIG_FREERTOS_GENERATE_RUN_TIME_STATS=y for 'top'\n");
    return 1;
#endif
}

static int cmd_status(int argc, char **argv)
{
    (void)argc; (void)argv;
    t2_status_t st;
    t2_config_t cfg;
    t2_power_info_t pwr;
    t2_audio_meters_t m;
    t2_status_get(&st);
    t2_config_get(&cfg);
    t2_power_get_info(&pwr);
    t2_audio_get_meters(&m);

    printf("\n=== T2 Status ===\n");
    printf("State:     %s (muted=%d, quiet=%d, night=%d)\n",
           t2_state_name(st.state), st.muted, st.quiet_mode, st.night_mode);
    printf("Task:      %s (progress=%.2f)\n",
           t2_task_state_name(st.task_state), st.task_progress);
    printf("Mode:      %s (live_active=%d, standby=%d)\n",
           cfg.voice_mode == T2_VOICE_DUPLEX ? "duplex" : "classic",
           st.live_active, st.live_standby);
    printf("Network:   wifi=%d core=%d url=%s\n",
           st.wifi_connected, st.core_connected, cfg.core_url);
    printf("Volume:    %u%% (USB-C cap=%u%%)\n", st.volume_pct, st.volume_cap_pct);
    printf("Power:     %s (CC1=%dmV CC2=%dmV, LED cap=%umA)\n",
           t2_power_tier_name(pwr.tier), pwr.cc1_mv, pwr.cc2_mv, pwr.max_led_ma);
    printf("Audio:     codec=%d R=%.1fdBFS L=%.1fdBFS EchoRef=%.1fdBFS Clean=%.1fdBFS VAD=%d\n",
           t2_codec_is_ready(), m.mic_right_dbfs, m.mic_left_dbfs,
           m.echo_ref_dbfs, m.clean_dbfs, m.vad_active);
    uint32_t gaps, gap_total, gap_max;
    t2_audio_get_gap_stats(&gaps, &gap_total, &gap_max);
    uint32_t afe_out = 0, feed_short = 0, afe_gap = 0;
    t2_audio_get_flow(&afe_out, &feed_short, &afe_gap);
    printf("Capture:   %lu clean samples since boot (%lu short mic reads), longest wait %lu ms since last status, uptime %lld ms\n",
           (unsigned long)afe_out, (unsigned long)feed_short, (unsigned long)afe_gap,
           (long long)(esp_timer_get_time() / 1000));
    printf("Playback:  %lu gaps since boot (%lu ms total, longest %lu ms)\n",
           (unsigned long)gaps, (unsigned long)gap_total, (unsigned long)gap_max);
    printf("Free Heap: internal=%lu (lowest %lu, largest block %lu, DMA %lu) PSRAM=%lu\n",
           (unsigned long)esp_get_free_internal_heap_size(),
           (unsigned long)heap_caps_get_minimum_free_size(MALLOC_CAP_INTERNAL),
           (unsigned long)heap_caps_get_largest_free_block(MALLOC_CAP_INTERNAL),
           (unsigned long)heap_caps_get_free_size(MALLOC_CAP_DMA),
           (unsigned long)heap_caps_get_free_size(MALLOC_CAP_SPIRAM));
    t2_usb_dev_info_t usb;
    t2_usb_dev_get_info(&usb);
    if (usb.composite) {
        printf("USB:       speaker+mic+serial (mounted=%d serial_open=%d playing=%d recording=%d host_vol=%d%s)\n",
               usb.mounted, usb.serial_open, usb.speaker_active, usb.mic_active, usb.host_volume,
               usb.host_mute ? " muted" : "");
        uint32_t dry = 0, trims = 0;
        t2_audio_host_get_stats(&dry, &trims);
        printf("USB audio: %lu samples played (%lu late packets, ran dry %lu, skipped ahead %lu), "
               "%lu sent to the computer (%lu of them padding)\n",
               (unsigned long)usb.speaker_samples, (unsigned long)usb.speaker_late, (unsigned long)dry,
               (unsigned long)trims, (unsigned long)usb.mic_samples, (unsigned long)usb.mic_padded);
    } else {
        printf("USB:       serial port only (connected=%d)\n", usb.mounted);
    }
    return 0;
}

static int cmd_power(int argc, char **argv)
{
    (void)argc; (void)argv;
    t2_power_info_t pwr;
    t2_power_sample(&pwr);
    printf("CC1=%d mV, CC2=%d mV -> %s (LED cap=%u mA, vol cap=%u%%)\n",
           pwr.cc1_mv, pwr.cc2_mv, t2_power_tier_name(pwr.tier),
           pwr.max_led_ma, pwr.max_volume_pct);
    return 0;
}

static int cmd_i2c(int argc, char **argv)
{
    (void)argc; (void)argv;
    int n = t2_codec_i2c_scan(true);
    printf("I2C scan complete: %d device(s) found (expect 0x18 ES8311, 0x40 ES7210)\n", n);
    return 0;
}

static int cmd_mic(int argc, char **argv)
{
    int secs = (argc >= 2) ? atoi(argv[1]) : 5;
    if (secs < 1) secs = 1;
    if (secs > 30) secs = 30;
    printf("Live ES7210 meters for %d s (Ch1=Right, Ch2=Left, Ch3=EchoRef)...\n", secs);
    for (int i = 0; i < secs * 4; i++) {
        t2_audio_meters_t m;
        t2_audio_get_meters(&m);
        printf("  R=%6.1f dBFS | L=%6.1f dBFS | EchoRef=%6.1f dBFS | PostAEC=%6.1f dBFS | VAD=%d\n",
               m.mic_right_dbfs, m.mic_left_dbfs, m.echo_ref_dbfs, m.clean_dbfs, m.vad_active);
        vTaskDelay(pdMS_TO_TICKS(250));
    }
    return 0;
}

static int cmd_tone(int argc, char **argv)
{
    float freq = (argc >= 2) ? strtof(argv[1], NULL) : 1000.0f;
    int ms     = (argc >= 3) ? atoi(argv[2]) : 1500;
    float amp  = (argc >= 4) ? strtof(argv[3], NULL) : 0.5f;
    printf("Playing %.0f Hz tone for %d ms (amp=%.2f) — run `mic` to check EchoRef peak (-3..-5 dBFS)\n",
           freq, ms, amp);
    t2_audio_play_test_tone(freq, ms, amp);
    return 0;
}

static int cmd_noise(int argc, char **argv)
{
    if (argc >= 2) t2_ambient_play(t2_noise_from(argv[1]), argc >= 3 ? atoi(argv[2]) : 0);
    int left_s;
    const t2_noise_kind_t kind = t2_ambient_playing(&left_s);
    printf("Sleep sound: %s%s", t2_noise_name(kind), left_s ? "" : "\n");
    if (left_s) printf(", %d s left\n", left_s);
    return 0;
}

static int cmd_bright(int argc, char **argv)
{
    t2_config_t cfg;
    t2_config_get(&cfg);
    if (argc < 2) {
        bool tonight = false;
        const float now = t2_leds_get_brightness(&tonight);
        printf("LED brightness: %d%%%s (usually %d%%; still capped by the USB-C power budget)\n",
               (int)(now * 100.0f + 0.5f), tonight ? " until morning" : "",
               (int)(cfg.led_brightness * 100.0f + 0.5f));
        return 0;
    }
    int pct = atoi(argv[1]);
    if (pct < 5) pct = 5;
    if (pct > 100) pct = 100;
    cfg.led_brightness = (float)pct / 100.0f;
    esp_err_t err = t2_config_set(&cfg);
    t2_leds_set_brightness(cfg.led_brightness);
    t2_leds_notify_change();
    printf("LED brightness set to %d%%%s\n", pct, err == ESP_OK ? "" : " (not saved: flash write failed)");
    return 0;
}

static int cmd_glow(int argc, char **argv)
{
    float g[3];
    if (argc >= 4) {
        t2_leds_set_glow(strtof(argv[1], NULL), strtof(argv[2], NULL), strtof(argv[3], NULL));
        t2_leds_notify_change();
    }
    t2_leds_get_glow(g);
    printf("Idle glow: R=%.2f G=%.2f B=%.2f (LED steps out of 255; not saved)\n", g[0], g[1], g[2]);
    return 0;
}

static int cmd_lights(int argc, char **argv)
{
    static const char *names[] = { "on", "night", "off" };
    if (argc >= 2) {
        int m = -1;
        if (strcmp(argv[1], "on") == 0 || strcmp(argv[1], "glow") == 0) m = T2_LIGHT_GLOW;
        else if (strcmp(argv[1], "night") == 0) m = T2_LIGHT_NIGHT;
        else if (strcmp(argv[1], "off") == 0) m = T2_LIGHT_OFF;
        if (m < 0) {
            printf("Usage: lights on|night|off [fade_s]\n");
            return 1;
        }
        if (m == T2_LIGHT_OFF) t2_leds_set_off_until(argc >= 4 ? (int64_t)time(NULL) + atoi(argv[3]) : 0);
        t2_leds_set_light_mode((t2_light_mode_t)m, argc >= 3 ? strtof(argv[2], NULL) : 0.0f);
    }
    printf("Lights: %s\n", names[t2_leds_get_light_mode()]);
    return 0;
}

static int cmd_vol(int argc, char **argv)
{
    if (argc < 2) {
        t2_status_t st;
        t2_status_get(&st);
        printf("Volume: %u%% (cap %u%%)\n", st.volume_pct, st.volume_cap_pct);
        return 0;
    }
    int v = atoi(argv[1]);
    if (v < 0) v = 0;
    if (v > 100) v = 100;
    t2_status_set_volume((uint8_t)v, true);
    t2_status_t st;
    t2_status_get(&st);
    t2_audio_set_volume(st.volume_pct);
    t2_config_save_volume(st.volume_pct);
    t2_leds_notify_change();
    t2_audio_play_sound(T2_SOUND_TICK);
    printf("Volume set to %u%%\n", st.volume_pct);
    return 0;
}

static int cmd_leds(int argc, char **argv)
{
    if (argc < 2) {
        printf("Usage: leds <idle|wake|listen|think|work|speak|error|alarm|setup>\n");
        return 0;
    }
    const char *s = argv[1];
    if (strcmp(s, "wake") == 0) {
        t2_leds_trigger_wake_instant();
        t2_status_set_state(T2_STATE_LISTENING);
    } else if (strcmp(s, "idle") == 0)   t2_status_set_state(T2_STATE_IDLE);
    else if (strcmp(s, "listen") == 0)   t2_status_set_state(T2_STATE_LISTENING);
    else if (strcmp(s, "think") == 0)    t2_status_set_state(T2_STATE_THINKING);
    else if (strcmp(s, "work") == 0)     t2_status_set_state(T2_STATE_WORKING);
    else if (strcmp(s, "speak") == 0)    t2_status_set_state(T2_STATE_SPEAKING);
    else if (strcmp(s, "error") == 0)    t2_status_set_state(T2_STATE_ERROR);
    else if (strcmp(s, "alarm") == 0)    t2_status_set_state(T2_STATE_ALARM);
    else if (strcmp(s, "setup") == 0)    t2_status_set_state(T2_STATE_SETUP);
    else {
        printf("Unknown LED state: %s\n", s);
        return 1;
    }
    t2_leds_notify_change();
    return 0;
}

static int cmd_wifi(int argc, char **argv)
{
    if (argc < 2) {
        printf("Usage: wifi <ssid> [password] | wifi setup | wifi list | wifi forget <ssid>\n");
        return 0;
    }
    if (strcmp(argv[1], "setup") == 0) {
        t2_wifi_start_setup_portal();
        printf("SoftAP setup portal started (SSID: T2-Setup, http://192.168.4.1)\n");
        return 0;
    }
    if (strcmp(argv[1], "list") == 0) {
        int n = t2_wifi_profile_count();
        if (n == 0) {
            printf("No saved Wi-Fi networks (max %d).\n", T2_WIFI_MAX_PROFILES);
            return 0;
        }
        char active[64];
        bool has_active = t2_wifi_current_ssid(active, sizeof(active));
        printf("Saved Wi-Fi networks (%d/%d, most recent first):\n", n, T2_WIFI_MAX_PROFILES);
        for (int i = 0; i < n; i++) {
            char ssid[64];
            if (!t2_wifi_profile_ssid(i, ssid, sizeof(ssid))) continue;
            printf("  %d. %s%s\n", i + 1, ssid,
                   (has_active && strcmp(active, ssid) == 0) ? " (current)" : "");
        }
        return 0;
    }
    if (strcmp(argv[1], "forget") == 0) {
        if (argc < 3) {
            printf("Usage: wifi forget <ssid>\n");
            return 1;
        }
        if (t2_wifi_forget_profile(argv[2])) {
            printf("Forgot Wi-Fi network '%s'. %d saved remaining.\n", argv[2], t2_wifi_profile_count());
            return 0;
        }
        printf("No saved Wi-Fi network named '%s'.\n", argv[2]);
        return 1;
    }
    t2_config_t cfg;
    t2_config_get(&cfg);
    strncpy(cfg.wifi_ssid, argv[1], sizeof(cfg.wifi_ssid) - 1);
    cfg.wifi_ssid[sizeof(cfg.wifi_ssid) - 1] = '\0';
    if (argc >= 3) {
        strncpy(cfg.wifi_pass, argv[2], sizeof(cfg.wifi_pass) - 1);
        cfg.wifi_pass[sizeof(cfg.wifi_pass) - 1] = '\0';
    } else {
        cfg.wifi_pass[0] = '\0';
    }
    t2_config_set(&cfg);
    printf("Saved Wi-Fi SSID '%s' (remembers up to %d networks). Connecting...\n",
           cfg.wifi_ssid, T2_WIFI_MAX_PROFILES);
    t2_wifi_connect_sta(cfg.wifi_ssid, cfg.wifi_pass);
    return 0;
}

static int cmd_server(int argc, char **argv)
{
    if (argc < 2) {
        t2_config_t cfg;
        t2_config_get(&cfg);
        printf("Core URL: %s (token set=%d)\n", cfg.core_url, cfg.core_token[0] != '\0');
        printf("Usage: server <ws://host:port/ws> [token]\n");
        return 0;
    }
    t2_config_t cfg;
    t2_config_get(&cfg);
    strncpy(cfg.core_url, argv[1], sizeof(cfg.core_url) - 1);
    cfg.core_url[sizeof(cfg.core_url) - 1] = '\0';
    if (argc >= 3) {
        strncpy(cfg.core_token, argv[2], sizeof(cfg.core_token) - 1);
        cfg.core_token[sizeof(cfg.core_token) - 1] = '\0';
    }
    t2_config_set(&cfg);
    t2_link_restart(cfg.core_url, cfg.core_token);
    printf("Saved Core URL '%s' (reconnecting if Wi-Fi is up).\n", cfg.core_url);
    return 0;
}

static int cmd_mode(int argc, char **argv)
{
    if (argc < 2) {
        t2_config_t cfg;
        t2_config_get(&cfg);
        printf("Voice mode: %s (use: mode duplex | mode classic)\n",
               cfg.voice_mode == T2_VOICE_DUPLEX ? "duplex" : "classic");
        return 0;
    }
    t2_config_t cfg;
    t2_config_get(&cfg);
    if (strcmp(argv[1], "duplex") == 0) cfg.voice_mode = T2_VOICE_DUPLEX;
    else if (strcmp(argv[1], "classic") == 0) cfg.voice_mode = T2_VOICE_CLASSIC;
    else {
        printf("Unknown mode (expected duplex or classic)\n");
        return 1;
    }
    t2_config_set(&cfg);
    t2_link_send_hello(); /* Core reads the voice mode from hello; resend so it switches now */
    printf("Voice mode set to %s\n", argv[1]);
    return 0;
}

static int cmd_gain(int argc, char **argv)
{
    if (argc < 3) {
        printf("Usage: gain <mic|echo> <dB>\n");
        return 0;
    }
    float db = strtof(argv[2], NULL);
    t2_config_t cfg;
    t2_config_get(&cfg);
    if (strcmp(argv[1], "mic") == 0) {
        cfg.mic_gain_db = db;
        t2_codec_set_mic_gain(db);
    } else if (strcmp(argv[1], "echo") == 0) {
        cfg.echo_gain_db = db;
        t2_codec_set_echo_gain(db);
    } else {
        printf("Specify 'mic' or 'echo'\n");
        return 1;
    }
    t2_config_set(&cfg);
    printf("Set %s gain to %.1f dB\n", argv[1], db);
    return 0;
}

static int cmd_timer(int argc, char **argv)
{
    if (argc >= 2 && strcmp(argv[1], "clear") == 0) {
        printf("Cancelled %d.\n", t2_timers_cancel(0, -1, NULL));
    } else if (argc >= 2 && atoi(argv[1]) > 0) {
        int kind = argc >= 3 ? t2_timers_kind_from(argv[2]) : T2_KIND_TIMER;
        if (kind < 0 || !t2_timers_add((t2_timer_kind_t)kind, argc >= 4 ? argv[3] : NULL, atoi(argv[1]), 0, 0)) {
            printf("Usage: timer [<secs> [timer|alarm|reminder] [label] | clear]\n");
        }
    }
    char *json = t2_timers_json();
    time_t now = time(NULL);
    struct tm tm;
    localtime_r(&now, &tm);
    printf("Clock: %04d-%02d-%02d %02d:%02d:%02d (%lld)\n%s\n", tm.tm_year + 1900, tm.tm_mon + 1, tm.tm_mday,
           tm.tm_hour, tm.tm_min, tm.tm_sec, (long long)now, json ? json : "");
    free(json);
    return 0;
}

/* From the moment T2 hears its name, not only once Core has opened the conversation a second later: a Mac that woke
 * up in between took T2 over and lost the question. */
static bool in_conversation(void)
{
    t2_status_t st;
    t2_status_get(&st);
    return st.live_active || t2_audio_is_streaming() || st.state == T2_STATE_LISTENING ||
           st.state == T2_STATE_TRANSCRIBING || st.state == T2_STATE_THINKING || st.state == T2_STATE_WORKING ||
           st.state == T2_STATE_SPEAKING;
}

static int cmd_t2cfg(int argc, char **argv)
{
    if (argc < 2) {
        printf("@T2 {\"error\":\"usage: t2cfg <get|scan|set> [json]\"}\n");
        return 1;
    }
    if (strcmp(argv[1], "get") == 0) {
        t2_config_t cfg;
        t2_status_t st;
        t2_power_info_t pwr;
        t2_config_get(&cfg);
        t2_status_get(&st);
        t2_power_get_info(&pwr);

        cJSON *root = cJSON_CreateObject();
        cJSON_AddStringToObject(root, "device", "t2");
        cJSON_AddStringToObject(root, "firmware", "0.1.0");
        cJSON_AddStringToObject(root, "name", cfg.device_name);
        char active_ssid[64] = {0};
        t2_wifi_current_ssid(active_ssid, sizeof(active_ssid));
        cJSON_AddStringToObject(root, "wifi_ssid", active_ssid);
        cJSON_AddBoolToObject(root, "wifi_connected", st.wifi_connected);
        cJSON *wifi_list = cJSON_AddArrayToObject(root, "wifi_networks");
        int wifi_count = t2_wifi_profile_count();
        for (int i = 0; i < wifi_count; i++) {
            char ssid[64];
            if (t2_wifi_profile_ssid(i, ssid, sizeof(ssid))) {
                cJSON_AddItemToArray(wifi_list, cJSON_CreateString(ssid));
            }
        }
        cJSON_AddStringToObject(root, "core_url", cfg.core_url);
        cJSON_AddBoolToObject(root, "core_connected", st.core_connected);
        cJSON_AddStringToObject(root, "transport", t2_usb_link_is_active() ? "usb" : "wifi");
        cJSON_AddBoolToObject(root, "usb_audio", t2_usb_dev_is_composite());
        cJSON_AddStringToObject(root, "state", t2_state_name(st.state));
        cJSON_AddBoolToObject(root, "in_conversation", in_conversation());
        cJSON_AddStringToObject(root, "mode", cfg.voice_mode == T2_VOICE_DUPLEX ? "duplex" : "classic");
        cJSON_AddNumberToObject(root, "volume", st.volume_pct);
        cJSON_AddNumberToObject(root, "vol_cap", st.volume_cap_pct);
        cJSON_AddBoolToObject(root, "muted", st.muted);
        cJSON_AddBoolToObject(root, "quiet", st.quiet_mode);
        cJSON_AddBoolToObject(root, "night", st.night_mode);
        cJSON_AddStringToObject(root, "power_tier", t2_power_tier_name(pwr.tier));
        cJSON_AddNumberToObject(root, "cc1_mv", pwr.cc1_mv);
        cJSON_AddNumberToObject(root, "cc2_mv", pwr.cc2_mv);

        char *s = cJSON_PrintUnformatted(root);
        cJSON_Delete(root);
        if (s) {
            printf("@T2 %s\n", s);
            free(s);
        }
        return 0;
    }

    if (strcmp(argv[1], "scan") == 0) {
        char *buf = malloc(1536);
        if (!buf) return 1;
        t2_wifi_scan_json(buf, 1536);
        printf("@T2 %s\n", buf);
        free(buf);
        return 0;
    }

    if (strcmp(argv[1], "set") == 0 && argc >= 3) {
        /* Reassemble JSON argument in case spaces split argv */
        char raw[1024] = {0};
        size_t pos = 0;
        for (int i = 2; i < argc && pos + 2 < sizeof(raw); i++) {
            if (i > 2) raw[pos++] = ' ';
            size_t l = strlen(argv[i]);
            if (pos + l >= sizeof(raw)) l = sizeof(raw) - 1 - pos;
            memcpy(raw + pos, argv[i], l);
            pos += l;
        }
        raw[pos] = '\0';

        cJSON *root = cJSON_Parse(raw);
        if (!root) {
            /* The console strips bare double quotes: they must be sent as \" */
            printf("@T2 {\"ok\":false,\"error\":\"invalid_json\",\"hint\":\"escape quotes: t2cfg set {\\\"volume\\\":50}\"}\n");
            return 1;
        }
        t2_config_t cfg;
        t2_config_get(&cfg);
        t2_config_t old_cfg = cfg;
        bool wifi_changed = false;
        const char *v = NULL;
        if ((v = cJSON_GetStringValue(cJSON_GetObjectItem(root, "wifi_ssid"))) != NULL) {
            strncpy(cfg.wifi_ssid, v, sizeof(cfg.wifi_ssid) - 1);
            cfg.wifi_ssid[sizeof(cfg.wifi_ssid) - 1] = '\0';
            wifi_changed = true;
        }
        if ((v = cJSON_GetStringValue(cJSON_GetObjectItem(root, "wifi_pass"))) != NULL) {
            strncpy(cfg.wifi_pass, v, sizeof(cfg.wifi_pass) - 1);
            cfg.wifi_pass[sizeof(cfg.wifi_pass) - 1] = '\0';
            wifi_changed = true;
        }
        if ((v = cJSON_GetStringValue(cJSON_GetObjectItem(root, "core_url"))) != NULL) {
            strncpy(cfg.core_url, v, sizeof(cfg.core_url) - 1);
            cfg.core_url[sizeof(cfg.core_url) - 1] = '\0';
        }
        if ((v = cJSON_GetStringValue(cJSON_GetObjectItem(root, "core_token"))) != NULL) {
            strncpy(cfg.core_token, v, sizeof(cfg.core_token) - 1);
            cfg.core_token[sizeof(cfg.core_token) - 1] = '\0';
        }
        if ((v = cJSON_GetStringValue(cJSON_GetObjectItem(root, "mode"))) != NULL) {
            cfg.voice_mode = (strcmp(v, "classic") == 0) ? T2_VOICE_CLASSIC : T2_VOICE_DUPLEX;
        }
        cJSON *vol = cJSON_GetObjectItem(root, "volume");
        if (cJSON_IsNumber(vol)) {
            int vp = vol->valueint;
            if (vp < 0) vp = 0;
            if (vp > 100) vp = 100;
            /* The status layer applies the USB-C power cap: play and save the capped value */
            t2_status_set_volume((uint8_t)vp, true);
            t2_status_t vst;
            t2_status_get(&vst);
            cfg.volume_pct = vst.volume_pct;
            t2_audio_set_volume(vst.volume_pct);
        }
        cJSON_Delete(root);
        esp_err_t save_err = t2_config_set(&cfg);
        if (strcmp(old_cfg.core_url, cfg.core_url) != 0 || strcmp(old_cfg.core_token, cfg.core_token) != 0) {
            t2_link_restart(cfg.core_url, cfg.core_token);
        }
        if (wifi_changed && cfg.wifi_ssid[0]) {
            t2_wifi_connect_sta(cfg.wifi_ssid, cfg.wifi_pass);
        }
        printf(save_err == ESP_OK ? "@T2 {\"ok\":true}\n" : "@T2 {\"ok\":false,\"error\":\"nvs\"}\n");
        return 0;
    }

    printf("@T2 {\"error\":\"unknown subcommand\"}\n");
    return 1;
}

static int cmd_usb_link(int argc, char **argv)
{
    (void)argc; (void)argv;
    /* Asked again here: the user can say "Franklin" right after a computer's `t2cfg get` */
    if (!t2_usb_link_is_active() && in_conversation()) {
        printf("@T2 {\"usb_link\":false,\"in_conversation\":true}\n");
        return 0;
    }
    t2_usb_link_run_blocking();
    return 0;
}

/* The last few KB of the log, kept in PSRAM. T2 on a wall charger has no computer to print to, so
 * `unplug` turns USB off for a while (as a charger looks to T2) and `log` shows what happened. */
#define LOG_KEEP    (32 * 1024)
#define LOG_LINE    256
static char *s_log = NULL;
static size_t s_log_wr = 0;
static bool s_log_wrapped = false;
static SemaphoreHandle_t s_log_lock = NULL;

static int log_keep_vprintf(const char *fmt, va_list ap)
{
    if (xSemaphoreTake(s_log_lock, 0) == pdTRUE) {
        va_list copy;
        va_copy(copy, ap);
        if (s_log_wr + LOG_LINE > LOG_KEEP) {
            memset(s_log + s_log_wr, 0, LOG_KEEP - s_log_wr);
            s_log_wr = 0;
            s_log_wrapped = true;
        }
        int n = vsnprintf(s_log + s_log_wr, LOG_LINE, fmt, copy);
        va_end(copy);
        if (n > 0) s_log_wr += (n < LOG_LINE) ? n : LOG_LINE - 1;
        xSemaphoreGive(s_log_lock);
    }
    return vprintf(fmt, ap);
}

static void log_keep_init(void)
{
    s_log = heap_caps_calloc(1, LOG_KEEP + 1, MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT);
    s_log_lock = xSemaphoreCreateMutex();
    if (s_log && s_log_lock) esp_log_set_vprintf(log_keep_vprintf);
}

static int cmd_log(int argc, char **argv)
{
    (void)argc; (void)argv;
    if (!s_log || !s_log_lock) return 0;
    xSemaphoreTake(s_log_lock, portMAX_DELAY);
    size_t end = s_log_wr;
    for (size_t i = s_log_wrapped ? end : 0, n = 0; n < (s_log_wrapped ? LOG_KEEP : end); n++) {
        char c = s_log[i];
        if (c) putchar(c);
        i = (i + 1) % LOG_KEEP;
    }
    xSemaphoreGive(s_log_lock);
    fflush(stdout);
    return 0;
}

static int cmd_unplug(int argc, char **argv)
{
    int secs = (argc >= 2) ? atoi(argv[1]) : 30;
    if (secs < 1) secs = 1;
    if (secs > 600) secs = 600;
    printf("USB off for %d s...\n", secs);
    fflush(stdout);
    vTaskDelay(pdMS_TO_TICKS(200));
    t2_usb_dev_unplug(secs);
    return 0;
}

/* usbaudio [on|off]: whether T2 shows up as a USB speaker and microphone (saved; restarts T2) */
static int cmd_usbaudio(int argc, char **argv)
{
    if (argc < 2) {
        printf("USB speaker + microphone: %s now, %s from the next start\n",
               t2_usb_dev_is_composite() ? "on" : "off", t2_usb_dev_audio_saved() ? "on" : "off");
        return 0;
    }
    bool on;
    if (strcmp(argv[1], "on") == 0) {
        on = true;
    } else if (strcmp(argv[1], "off") == 0) {
        on = false;
    } else {
        printf("Usage: usbaudio [on|off]\n");
        return 1;
    }
    if (t2_usb_dev_set_audio_saved(on) != ESP_OK) {
        printf("Not saved: flash write failed\n");
        return 1;
    }
    if (on == t2_usb_dev_is_composite()) {
        printf("USB speaker + microphone %s (saved)\n", on ? "on" : "off");
        return 0;
    }
    printf("USB speaker + microphone %s: restarting T2...\n", on ? "on" : "off");
    fflush(stdout);
    t2_leds_off();
    vTaskDelay(pdMS_TO_TICKS(200));
    esp_restart();
    return 0;
}

/* bootloader: restart into the ROM's download mode so `idf.py flash` can reach T2 */
static int cmd_bootloader(int argc, char **argv)
{
    (void)argc; (void)argv;
    printf("Restarting into the bootloader: flash on the USB-Serial/JTAG port that appears\n");
    fflush(stdout);
    t2_leds_off();
    vTaskDelay(pdMS_TO_TICKS(200));
    t2_usb_dev_reboot_to_bootloader();
    return 0;
}

static int cmd_reboot(int argc, char **argv)
{
    if (argc >= 2 && strcmp(argv[1], "cold") == 0) {     /* a power cut also loses the time */
        struct timeval zero = { 0 };
        settimeofday(&zero, NULL);
    }
    printf("Rebooting T2...\n");
    t2_leds_off();
    vTaskDelay(pdMS_TO_TICKS(100));
    esp_restart();
    return 0;
}

static void register_cmds(void)
{
    const esp_console_cmd_t cmds[] = {
        { .command = "status", .help = "Show full T2 status & audio meters", .func = cmd_status },
        { .command = "power",  .help = "Sample USB-C CC1/CC2 & power tier",   .func = cmd_power },
        { .command = "i2c",    .help = "Scan I2C bus (0x18 ES8311, 0x40 ES7210)", .func = cmd_i2c },
        { .command = "mic",    .help = "Print live ES7210 R/L/EchoRef dBFS [secs]", .func = cmd_mic },
        { .command = "bright", .help = "LED brightness: bright [5-100] (saved)", .func = cmd_bright },
        { .command = "lights", .help = "Idle lights: lights on|night|off [fade_s] [back on after secs] (saved)", .func = cmd_lights },
        { .command = "glow",   .help = "Idle glow: glow <R> <G> <B> (0-255 steps, fractions dither)", .func = cmd_glow },
        { .command = "tone",   .help = "Play test tone [freq_hz] [ms] [amp]", .func = cmd_tone },
        { .command = "noise",  .help = "Sleep sounds: noise off|white|pink|brown|fan|rain|ocean|fire [secs]", .func = cmd_noise },
        { .command = "vol",    .help = "Get/set volume percentage (0-100)",   .func = cmd_vol },
        { .command = "leds",   .help = "Preview LED state (wake/listen/think/work/speak/...)", .func = cmd_leds },
        { .command = "wifi",   .help = "Set Wi-Fi: wifi <ssid> [pass] | wifi setup", .func = cmd_wifi },
        { .command = "server", .help = "Set Core URL: server <ws://...> [token]", .func = cmd_server },
        { .command = "mode",   .help = "Set voice mode: duplex | classic",    .func = cmd_mode },
        { .command = "gain",   .help = "Tune ES7210 PGA: gain <mic|echo> <dB>", .func = cmd_gain },
        { .command = "timer",    .help = "Timers, alarms, reminders: timer [<secs> [kind] [label] | clear]", .func = cmd_timer },
        { .command = "t2cfg",    .help = "Machine JSON setup API: t2cfg <get|scan|set> [json] (escape quotes: {\\\"volume\\\":50})", .func = cmd_t2cfg },
        { .command = "usb_link", .help = "Enter framed binary USB Franklin Link mode", .func = cmd_usb_link },
        { .command = "top",      .help = "CPU use per task: top [secs]",       .func = cmd_top },
        { .command = "log",      .help = "Show the last of the log, kept in memory", .func = cmd_log },
        { .command = "unplug",   .help = "Turn USB off for a while, like a wall charger: unplug [secs]", .func = cmd_unplug },
        { .command = "usbaudio", .help = "Be a USB speaker + microphone: usbaudio [on|off] (saved, restarts)", .func = cmd_usbaudio },
        { .command = "bootloader", .help = "Restart into the ROM's download mode, for idf.py flash", .func = cmd_bootloader },
        { .command = "reboot",   .help = "Restart; reboot cold forgets the time too, like a power cut",                    .func = cmd_reboot },
    };

    for (size_t i = 0; i < sizeof(cmds) / sizeof(cmds[0]); i++) {
        esp_console_cmd_register(&cmds[i]);
    }
}

/* The console on the composite device's CDC-ACM port. IDF's REPL only drives its own ports, so this
 * is its loop on stdin/stdout (t2_usb_dev.c points them at the port). Always the simple line mode:
 * Core is the usual reader, and at boot nobody may be there to answer the terminal probe. */
static void cdc_repl_task(void *arg)
{
    (void)arg;
    linenoiseSetDumbMode(1);
    linenoiseSetMaxLineLen(1024);
    while (true) {
        char *line = linenoise("t2> ");
        if (!line) continue;    /* empty line */
        int ret = 0;
        esp_err_t err = esp_console_run(line, &ret);
        if (err == ESP_ERR_NOT_FOUND) {
            printf("Unrecognized command\n");
        } else if (err == ESP_OK && ret != ESP_OK) {
            printf("Command returned non-zero error code: 0x%x (%s)\n", ret, esp_err_to_name(ret));
        } else if (err != ESP_OK && err != ESP_ERR_INVALID_ARG) {
            printf("Internal error: %s\n", esp_err_to_name(err));
        }
        linenoiseFree(line);
    }
}

static esp_err_t cli_start_on_cdc(void)
{
    esp_console_config_t con_cfg = ESP_CONSOLE_CONFIG_DEFAULT();
    /* `t2cfg set {...}` with SSID + password + URL + token easily passes 256 chars */
    con_cfg.max_cmdline_length = 1024;
    esp_err_t err = esp_console_init(&con_cfg);
    if (err != ESP_OK) return err;
    esp_console_register_help_command();
    register_cmds();
    /* usb_link's RX loop, JSON parsing and Wi-Fi scans (16 AP records) all run on this task */
    if (xTaskCreate(cdc_repl_task, "console_repl", 8192, NULL, 2, NULL) != pdPASS) {
        return ESP_ERR_NO_MEM;
    }
    ESP_LOGI(TAG, "CLI ready on the USB serial port (type 'status' or 'help')");
    return ESP_OK;
}

esp_err_t t2_cli_init(void)
{
    log_keep_init();
    if (t2_usb_dev_is_composite()) {
        return cli_start_on_cdc();
    }

    esp_console_repl_t *repl = NULL;
    esp_console_repl_config_t repl_cfg = ESP_CONSOLE_REPL_CONFIG_DEFAULT();
    repl_cfg.prompt = "t2> ";
    /* `t2cfg set {...}` with SSID + password + URL + token easily passes 256 chars */
    repl_cfg.max_cmdline_length = 1024;
    /* usb_link's RX loop, JSON parsing and Wi-Fi scans (16 AP records) all run on this task */
    repl_cfg.task_stack_size = 8192;

    esp_console_dev_usb_serial_jtag_config_t usb_cfg = ESP_CONSOLE_DEV_USB_SERIAL_JTAG_CONFIG_DEFAULT();
    esp_err_t err = esp_console_new_repl_usb_serial_jtag(&usb_cfg, &repl_cfg, &repl);
    if (err != ESP_OK) {
        ESP_LOGW(TAG, "USB-Serial-JTAG REPL init skipped: %s", esp_err_to_name(err));
        return err;
    }

    register_cmds();

    /* The console installs the USB-Serial/JTAG driver with 256-byte rings. USB Link streams the
     * reply audio through the RX ring, and its ISR drops whatever doesn't fit: replies came out
     * garbled and sped up. Reinstall it with roomy rings (over 4 KB, so they land in PSRAM). */
    usb_serial_jtag_vfs_use_nonblocking();
    usb_serial_jtag_driver_uninstall();
    usb_serial_jtag_driver_config_t usj_cfg = { .tx_buffer_size = 8192, .rx_buffer_size = 32768 };
    if (usb_serial_jtag_driver_install(&usj_cfg) != ESP_OK) {
        usb_serial_jtag_driver_config_t usj_def = USB_SERIAL_JTAG_DRIVER_CONFIG_DEFAULT();
        usb_serial_jtag_driver_install(&usj_def);
    }
    usb_serial_jtag_vfs_use_driver();

    ESP_ERROR_CHECK(esp_console_start_repl(repl));
    ESP_LOGI(TAG, "USB-Serial-JTAG CLI ready (type 'status' or 'help')");
    return ESP_OK;
}
