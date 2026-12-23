/* Runs firmware/main/t2_neural_wake.c on a Mac: raw 16 kHz int16 PCM on stdin, the model in $T2_MODEL.
 * Prints one line per network run: "<frame index> <score> <hit: 0, 1, or 2 for a maybe>", frame index counted from 0 like
 * features.py. Used to check the C and the Python trainer agree. */
#include <stdio.h>
#include <stdint.h>
#include "t2_neural_wake.h"
#include "t2_wake.h"

static t2_wake_backend_t s_be;
static bool evaluated;
static float score;
void t2_host_observe_inference(float value) { evaluated = true; score = value; }
esp_err_t t2_wake_register_custom_backend(const t2_wake_backend_t *b) { s_be = *b; return ESP_OK; }

int main(void)
{
    if (t2_neural_wake_try_init() != ESP_OK || !s_be.feed) { fprintf(stderr, "model load failed\n"); return 1; }
    int16_t hop[160];
    long frame = 0;
    while (fread(hop, sizeof(int16_t), 160, stdin) == 160) {
        evaluated = false;
        int hit = s_be.feed(s_be.ctx, hop, 160);
        if (evaluated || hit) printf("%ld %.9g %d\n", frame, score, hit);
        frame++;
    }
    return 0;
}
