// The llama.cpp side of SmaLLM's images and sounds: drives llama.cpp's
// libmtmd as llama-mtmd-cli does, on the CPU.
//
//   media rows   MODEL MMPROJ FILE OUTFILE         the rows llama.cpp's
//                                                  encoder makes of an image
//                                                  or a sound, as raw f32,
//                                                  every piece of media after
//                                                  the other, and the time it
//                                                  took on standard error
//   media logits MODEL MMPROJ FILE TEXTFILE OUTFILE
//                                                  the logits after a prompt
//                                                  with the image or sound,
//                                                  as raw f32
//   media greedy MODEL MMPROJ FILE TEXTFILE N      N greedy tokens after the
//                                                  prompt, as the line of a
//                                                  golden file
//
// FILE is an image (PNG, JPEG and the others stb_image reads) or a sound (a
// WAV, MP3 or FLAC file, which llama.cpp resamples to 16 kHz). TEXTFILE is
// the prompt's text with <__media__> where it goes, read with the model's
// start token and its control tokens. Every mode prints the pieces of the
// prompt first: the ids of each run of text, and the rows of each piece of
// media. tests/compare.rs and tests/golden.rs say how SmaLLM is held to
// them. It is built as ref.c is built, with mtmd's headers and library too
// (README.md): -Illama.cpp/tools/mtmd and -lmtmd.
//
// REF_CPU_BACKEND names the CPU backend to load, as for ref.c, and
// REF_THREADS the threads (8 by default). REF_FLASH=0 turns off flash
// attention in the encoders, which mtmd turns on where it can. It rounds
// the keys and values to 16 bits, which moves some rows of deep encoders.
#include "llama.h"
#include "ggml-backend.h"
#include "mtmd.h"
#include "mtmd-helper.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#pragma GCC diagnostic ignored "-Wdeprecated-declarations"

static void quiet_log(enum ggml_log_level level, const char * text, void * user) {
    (void) user;
    if (level >= GGML_LOG_LEVEL_ERROR) fputs(text, stderr);
}

static char * read_file(const char * path) {
    FILE * f = fopen(path, "rb");
    if (!f) { fprintf(stderr, "cannot open %s\n", path); exit(1); }
    fseek(f, 0, SEEK_END);
    long n = ftell(f);
    fseek(f, 0, SEEK_SET);
    char * buf = malloc(n + 1);
    if (fread(buf, 1, n, f) != (size_t) n) { fprintf(stderr, "short read\n"); exit(1); }
    buf[n] = 0;
    fclose(f);
    return buf;
}

// Prints the pieces of a prompt: the ids of each run of text, and the rows
// of each piece of media.
static void print_chunks(const mtmd_input_chunks * chunks) {
    for (size_t i = 0; i < mtmd_input_chunks_size(chunks); i++) {
        const mtmd_input_chunk * chunk = mtmd_input_chunks_get(chunks, i);
        if (mtmd_input_chunk_get_type(chunk) == MTMD_INPUT_CHUNK_TYPE_TEXT) {
            size_t n = 0;
            const llama_token * tokens = mtmd_input_chunk_get_tokens_text(chunk, &n);
            printf("text");
            for (size_t k = 0; k < n; k++) printf(" %d", tokens[k]);
            printf("\n");
        } else {
            printf("media %zu\n", mtmd_input_chunk_get_n_tokens(chunk));
        }
    }
}

int main(int argc, char ** argv) {
    if (argc < 6) { fprintf(stderr, "usage: see the top of media.c\n"); return 2; }
    const char * mode = argv[1];
    const int rows = strcmp(mode, "rows") == 0;
    const int logits = strcmp(mode, "logits") == 0;
    const int greedy = strcmp(mode, "greedy") == 0;
    if (!rows && !logits && !greedy) { fprintf(stderr, "the mode is rows, logits or greedy\n"); return 2; }
    if (!rows && argc < 7) { fprintf(stderr, "%s MODEL MMPROJ FILE TEXTFILE OUT\n", mode); return 2; }
    const char * threads_text = getenv("REF_THREADS");
    const int threads = threads_text ? atoi(threads_text) : 8;

    llama_log_set(quiet_log, NULL);
    mtmd_helper_log_set(quiet_log, NULL);
    const char * cpu = getenv("REF_CPU_BACKEND");
    if (!cpu) { fprintf(stderr, "set REF_CPU_BACKEND to a libggml-cpu-*.so\n"); return 2; }
    if (!ggml_backend_load(cpu)) { fprintf(stderr, "cannot load backend %s\n", cpu); return 1; }
    llama_backend_init();

    struct llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = 0;
    struct llama_model * model = llama_model_load_from_file(argv[2], mp);
    if (!model) { fprintf(stderr, "cannot load model\n"); return 1; }

    struct mtmd_context_params params = mtmd_context_params_default();
    params.use_gpu = false;
    params.print_timings = false;
    params.n_threads = threads;
    params.warmup = false;
    const char * flash = getenv("REF_FLASH");
    if (flash && strcmp(flash, "0") == 0) params.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
    mtmd_context * ctx = mtmd_init_from_file(argv[3], model, params);
    if (!ctx) { fprintf(stderr, "cannot load the encoder\n"); return 1; }
    struct mtmd_helper_bitmap_wrapper media =
        mtmd_helper_bitmap_init_from_file(ctx, argv[4], false, mtmd_helper_init_opt_default());
    if (!media.bitmap) { fprintf(stderr, "cannot load the image or sound\n"); return 1; }

    // The prompt: the text of the file, or the media alone.
    char * text = rows ? strdup(mtmd_default_marker()) : read_file(argv[5]);
    struct mtmd_input_text input = { text, strlen(text), true, true };
    const mtmd_bitmap * bitmaps[1] = { media.bitmap };
    mtmd_input_chunks * chunks = mtmd_input_chunks_init();
    // A spectrogram is made here or when a chunk is encoded: time both.
    const int64_t start = ggml_time_us();
    if (mtmd_tokenize(ctx, chunks, &input, bitmaps, 1) != 0) { fprintf(stderr, "cannot tokenize\n"); return 1; }
    print_chunks(chunks);

    if (rows) {
        FILE * out = fopen(argv[5], "wb");
        if (!out) { fprintf(stderr, "cannot write the output\n"); return 1; }
        const int width = llama_model_n_embd_inp(model);
        for (size_t i = 0; i < mtmd_input_chunks_size(chunks); i++) {
            const mtmd_input_chunk * chunk = mtmd_input_chunks_get(chunks, i);
            if (mtmd_input_chunk_get_type(chunk) == MTMD_INPUT_CHUNK_TYPE_TEXT) continue;
            if (mtmd_encode_chunk(ctx, chunk) != 0) { fprintf(stderr, "cannot encode\n"); return 1; }
            const float * values = mtmd_get_output_embd(ctx);
            fwrite(values, sizeof(float), (size_t) width * mtmd_input_chunk_get_n_tokens(chunk), out);
        }
        fclose(out);
        fprintf(stderr, "encoded in %.2f s\n", (ggml_time_us() - start) / 1e6);
        return 0;
    }

    struct llama_context_params cp = llama_context_default_params();
    cp.n_ctx = 8192;
    // Rows that see each other, as Gemma 3's of an image, are read in one
    // batch.
    cp.n_batch = cp.n_ubatch = 4096;
    cp.n_threads = cp.n_threads_batch = threads;
    cp.no_perf = true;
    struct llama_context * lctx = llama_init_from_model(model, cp);
    if (!lctx) { fprintf(stderr, "cannot make context\n"); return 1; }
    llama_pos n_past = 0;
    if (mtmd_helper_eval_chunks(ctx, lctx, chunks, 0, 0, (int32_t) cp.n_batch, true, &n_past) != 0) {
        fprintf(stderr, "cannot evaluate\n");
        return 1;
    }
    const struct llama_vocab * vocab = llama_model_get_vocab(model);
    const int n_vocab = llama_vocab_n_tokens(vocab);

    if (logits) {
        FILE * out = fopen(argv[6], "wb");
        if (!out) { fprintf(stderr, "cannot write the output\n"); return 1; }
        fwrite(llama_get_logits_ith(lctx, -1), sizeof(float), n_vocab, out);
        fclose(out);
        printf("%d positions\n", (int) n_past);
        return 0;
    }

    // Greedy tokens after the prompt, up to an end token.
    const int n = atoi(argv[6]);
    printf("greedy");
    for (int i = 0; i < n; i++) {
        const float * scores = llama_get_logits_ith(lctx, -1);
        llama_token best = 0;
        for (int t = 1; t < n_vocab; t++) {
            if (scores[t] > scores[best]) best = t;
        }
        printf(" %d", best);
        if (llama_vocab_is_eog(vocab, best)) break;
        struct llama_batch batch = llama_batch_get_one(&best, 1);
        if (llama_decode(lctx, batch) != 0) { fprintf(stderr, "decode failed\n"); return 1; }
    }
    printf("\n");
    return 0;
}
