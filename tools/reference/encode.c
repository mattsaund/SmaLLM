// Test vectors for the quantizer: rows of weights, and the blocks that ggml
// makes of them in every format.
//
//   encode OUT.bin [ROWS SEED]
//
// The file holds, all little-endian:
//
//   the number of rows and of columns, 32 bits each
//   the weights, as 32-bit floats
//   how much each column matters, as 32-bit floats: an importance matrix
//   for each format, once without the importance and once with it:
//     ggml's number of the format, 1 with importance or else 0, and the
//     number of bytes that follow, 32 bits each, and the blocks
//
// A format that needs an importance matrix is in it once. src/quantize checks
// that SmaLLM writes the same blocks. README.md in this folder says how to build
// it: GCC fuses multiplications and additions on ARM unless it is told not to, and
// the blocks are to be those of an x86 PC.
#include "ggml.h"

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define COLS 256

static const enum ggml_type TYPES[] = {
    GGML_TYPE_F16,     GGML_TYPE_BF16,   GGML_TYPE_F8_E4M3,
    GGML_TYPE_Q4_0,    GGML_TYPE_Q4_1,   GGML_TYPE_Q5_0,  GGML_TYPE_Q5_1,
    GGML_TYPE_Q8_0,    GGML_TYPE_IQ4_NL,
    GGML_TYPE_Q2_K,    GGML_TYPE_Q3_K,   GGML_TYPE_Q4_K,  GGML_TYPE_Q5_K,
    GGML_TYPE_Q6_K,
    GGML_TYPE_IQ2_XXS, GGML_TYPE_IQ2_XS, GGML_TYPE_IQ2_S,
    GGML_TYPE_IQ3_XXS, GGML_TYPE_IQ3_S,
    GGML_TYPE_IQ1_S,   GGML_TYPE_IQ1_M,
    GGML_TYPE_IQ4_XS,
    GGML_TYPE_TQ1_0,   GGML_TYPE_TQ2_0,  GGML_TYPE_PTQ1_0,
    GGML_TYPE_MXFP4,   GGML_TYPE_NVFP4,  GGML_TYPE_Q1_0,  GGML_TYPE_Q2_0,
};

// A small xorshift generator, so that every run writes the same vectors.
static uint64_t state = 0x9e3779b97f4a7c15ull;

static uint64_t next_random(void) {
    state ^= state << 13;
    state ^= state >> 7;
    state ^= state << 17;
    return state;
}

// A float in [-1, 1).
static float uniform(void) {
    return (float) (next_random() >> 40) / (float) (1 << 23) - 1.0f;
}

// Close to a normal distribution, as weights are.
static float normal(void) {
    float sum = 0.0f;
    for (int i = 0; i < 6; i++) sum += uniform();
    return sum * 0.7071f;
}

// One row, of a kind that tells one thing about an encoder.
static void fill(float * x, int row) {
    // Magnitudes from about 1/20 to 20.
    const float size = expf(3.0f * uniform());
    for (int j = 0; j < COLS; j++) {
        // Groups of 32 and of 16 with scales of their own.
        const float group = size * (1.0f + 0.5f * (float) (j / 32 % 3) + 0.25f * (float) (j / 16 % 2));
        switch (row % 12) {
            // What a model has mostly.
            case 0: case 1: x[j] = 0.02f * normal(); break;
            case 2: x[j] = group * normal(); break;
            // Weights that were 16-bit floats, of which many are the same.
            case 3: x[j] = (float) (int) (normal() * 40.0f) / 512.0f; break;
            // A few that are far from the others.
            case 4: x[j] = 0.05f * normal() * (next_random() % 64 == 0 ? 20.0f : 1.0f); break;
            // Nothing below zero, or nothing above it.
            case 5: x[j] = group * (1.5f + uniform()); break;
            case 6: x[j] = -group * fabsf(normal()); break;
            // Groups of zeros, and groups that are zero but for one weight.
            case 7: x[j] = (j / 16) % 3 == 0 ? 0.0f : (j / 16) % 3 == 1 ? (j % 16 == 5 ? -group : 0.0f) : group * uniform(); break;
            // Weights near -1, 0 and 1 times one number.
            case 8: x[j] = size * ((float) ((int) (next_random() % 3) - 1) + 0.1f * uniform()); break;
            // As small as weights that do nothing.
            case 9: x[j] = 1e-7f * normal() * (j < 128 ? 1.0f : 1e-6f); break;
            // The same one everywhere, then its opposite here and there.
            case 10: x[j] = (j / 32) % 2 == 0 ? size : (j % 5 == 0 ? -size : size); break;
            // Nothing at all in one, many sizes in another.
            case 11: x[j] = row % 24 == 11 ? 0.0f : expf(4.0f * uniform()) * (j % 2 ? -0.01f : 0.01f); break;
        }
    }
}

// Writes a 32-bit integer, least significant byte first.
static void put_u32(FILE * f, uint32_t value) {
    unsigned char bytes[4] = {
        (unsigned char) value, (unsigned char) (value >> 8),
        (unsigned char) (value >> 16), (unsigned char) (value >> 24),
    };
    fwrite(bytes, 1, 4, f);
}

static void put_floats(FILE * f, const float * x, size_t n) {
    for (size_t i = 0; i < n; i++) {
        uint32_t bits;
        memcpy(&bits, &x[i], sizeof bits);
        put_u32(f, bits);
    }
}

int main(int argc, char ** argv) {
    if (argc != 2 && argc != 4) {
        fprintf(stderr, "usage: encode OUT.bin [ROWS SEED]\n");
        return 2;
    }
    const int rows = argc == 4 ? atoi(argv[2]) : 12;
    if (argc == 4) state ^= strtoull(argv[3], NULL, 10) * 0x2545f4914f6cdd1dull;
    const size_t n = (size_t) rows * COLS;
    float * source = malloc(n * sizeof(float));
    for (int i = 0; i < rows; i++) fill(source + (size_t) i * COLS, i);
    // The mean squares of what each column of a matrix is multiplied with. Some
    // columns have never been used.
    float importance[COLS];
    for (int j = 0; j < COLS; j++) {
        const float x = normal();
        importance[j] = j % 37 == 11 ? 0.0f : x * x * (j % 50 == 3 ? 100.0f : 1.0f);
    }

    FILE * f = fopen(argv[1], "wb");
    if (!f) {
        fprintf(stderr, "cannot write %s\n", argv[1]);
        return 1;
    }
    put_u32(f, (uint32_t) rows);
    put_u32(f, COLS);
    put_floats(f, source, n);
    put_floats(f, importance, COLS);
    for (size_t t = 0; t < sizeof TYPES / sizeof TYPES[0]; t++) {
        const enum ggml_type type = TYPES[t];
        const size_t size = (size_t) rows * ggml_row_size(type, COLS);
        uint8_t * blocks = malloc(size);
        ggml_quantize_init(type);
        for (int with = ggml_quantize_requires_imatrix(type) ? 1 : 0; with < 2; with++) {
            const float * imatrix = with ? importance : NULL;
            // Row by row, as it does not matter to any format.
            const size_t written = ggml_quantize_chunk(type, source, blocks, 0, rows, COLS, imatrix);
            if (written != size) {
                fprintf(stderr, "%s: %zu bytes, expected %zu\n", ggml_type_name(type), written, size);
                return 1;
            }
            put_u32(f, (uint32_t) type);
            put_u32(f, (uint32_t) with);
            put_u32(f, (uint32_t) size);
            fwrite(blocks, 1, size, f);
        }
        free(blocks);
    }
    fclose(f);
    printf("wrote %s\n", argv[1]);
    free(source);
    ggml_quantize_free();
    return 0;
}
