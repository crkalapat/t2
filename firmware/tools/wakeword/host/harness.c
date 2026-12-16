/* Runs firmware/main/t2_neural_wake.c on a Mac: raw 16 kHz int16 PCM on stdin, the model in $T2_MODEL.
 * Prints one line per network run: "<frame index> <score> <hit>", frame index counted from 0 like
 * features.py. Used to check the C and the Python trainer agree. */
#include <stdio.h>
#include <stdint.h>
#include "t2_neural_wake.h"
#include "t2_wake.h"

static t2_wake_backend_t s_be;
esp_err_t t2_wake_register_custom_backend(const t2_wake_backend_t *b) { s_be = *b; return ESP_OK; }

int main(void)
{
    if (t2_neural_wake_try_init() != ESP_OK || !s_be.feed) { fprintf(stderr, "model load failed\n"); return 1; }
    int16_t hop[160];
    long frame = 0;
    float prev = -1.0f;
    while (fread(hop, sizeof(int16_t), 160, stdin) == 160) {
        bool hit = s_be.feed(s_be.ctx, hop, 160);
        float sc = t2_neural_wake_last_score();
        if (sc != prev || hit) printf("%ld %.6f %d\n", frame, sc, hit ? 1 : 0);
        prev = sc;
        frame++;
    }
    return 0;
}
