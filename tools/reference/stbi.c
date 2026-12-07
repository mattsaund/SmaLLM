// The pixels llama.cpp's stb_image makes of image files, for the tests of
// SmaLLM's own PNG and JPEG decoders.
//
//   stbi FILE...
//
// For each file this prints its name, its width and height, and an FNV-1a
// hash (64 bits) of the RGB bytes stb_image decodes it to, three channels
// as llama.cpp asks for them. A file it cannot decode is printed with
// "error" and stb_image's reason. tests/images.rs holds SmaLLM's decoders to
// the same hashes.
//
//   stbi --raw FILE > pixels.rgb
//
// writes the pixels themselves, for finding where two decoders differ.
//
// Build it against stb_image.h from llama.cpp's source (vendor/stb):
//
//   cc -O2 tools/reference/stbi.c -o stbi -Illama.cpp/vendor/stb -lm
#define STB_IMAGE_IMPLEMENTATION
#include "stb_image.h"

#include <stdint.h>
#include <stdio.h>
#include <string.h>

// FNV-1a over 64 bits.
static uint64_t fnv1a(const unsigned char *bytes, size_t n) {
    uint64_t hash = 0xcbf29ce484222325ULL;
    for (size_t i = 0; i < n; i++) {
        hash ^= bytes[i];
        hash *= 0x100000001b3ULL;
    }
    return hash;
}

int main(int argc, char **argv) {
    int raw = argc > 1 && strcmp(argv[1], "--raw") == 0;
    for (int i = 1 + raw; i < argc; i++) {
        int width, height, channels;
        unsigned char *pixels = stbi_load(argv[i], &width, &height, &channels, 3);
        if (!pixels) {
            printf("%s error %s\n", argv[i], stbi_failure_reason());
            continue;
        }
        size_t n = (size_t) width * height * 3;
        if (raw) {
            fwrite(pixels, 1, n, stdout);
        } else {
            // The name without the folders.
            const char *name = strrchr(argv[i], '/');
            name = name ? name + 1 : argv[i];
            printf("%s %d %d %016llx\n", name, width, height,
                   (unsigned long long) fnv1a(pixels, n));
        }
        stbi_image_free(pixels);
    }
    return 0;
}
