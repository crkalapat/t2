idf_component_register(
    SRCS
        "main.c"
        "t2_state.c"
        "t2_power.c"
        "t2_dsp.c"
        "t2_sounds.c"
        "t2_codec.c"
        "t2_wake.c"
        "t2_neural_wake.c"
        "t2_audio.c"
        "t2_talkover.c"
        "t2_noise.c"
        "t2_ambient.c"
        "t2_leds.c"
        "t2_buttons.c"
        "t2_timers.c"
        "t2_wifi.c"
        "t2_link.c"
        "t2_usb_link.c"
        "t2_usb_dev.c"
        "t2_cli.c"
    INCLUDE_DIRS "."
    EMBED_FILES "wifi_connect_error.pcm"
    LDFRAGMENTS "linker.lf"
    REQUIRES
        driver
        esp_adc
        esp_event
        esp_http_server
        esp_netif
        esp_timer
        esp_wifi
        nvs_flash
        spiffs
        console
        json
        mbedtls
        esp-sr
        esp_codec_dev
        led_strip
        esp_websocket_client
        usb_device_uac
        tinyusb
        vfs
)

# T2 supplies TinyUSB's config and descriptors (CONFIG_USB_DEVICE_UAC_AS_PART): TinyUSB itself, the
# UAC component and this component all need main/usb/ and the UAC component's descriptor macros.
idf_component_get_property(tusb_lib espressif__tinyusb COMPONENT_LIB)
idf_component_get_property(uac_dir usb_device_uac COMPONENT_DIR)
target_include_directories(${tusb_lib} PUBLIC "${COMPONENT_DIR}/usb" "${uac_dir}/tusb_uac")
# The descriptor callbacks live in TinyUSB's library, which is what calls them: in main's archive the
# linker would never pull them in
target_sources(${tusb_lib} PRIVATE "${COMPONENT_DIR}/usb/usb_descriptors.c")
