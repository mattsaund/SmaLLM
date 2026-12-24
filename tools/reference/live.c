// The llama.cpp side of SmaLLM's live transcripts: what a model writes while
// it listens, through the audio streams of libmtmd, on the CPU.
//
//   live MODEL MMPROJ FILE [PROMPTFILE]
//
// FILE is a sound (a WAV, MP3 or FLAC file, which llama.cpp resamples to 16
// kHz). PROMPTFILE is the text that LFM3-Audio's "asr" template makes of no
// messages, read with its control tokens. Voxtral Realtime takes none.
//
// The token is always the likeliest one, as the models' makers have it.
// llama.cpp's server draws it at random unless it is told not to. The output
// is the end of a golden file of tests/golden/live: how many tokens were
// chosen, and the text. LIVE_STEPS names a file for a line with each of the
// tokens and its score, and LIVE_ROWS one for the rows that the model read, as
// raw f32. LIVE_SILENCE is the milliseconds of silence to put before the sound:
// SmaLLM has 640 of them before what LFM3-Audio hears. It is built as media.c is
// built (README.md).
//
// REF_CPU_BACKEND names the CPU backend to load, as for ref.c, and
// REF_THREADS the threads (8 by default).
#include "llama.h"
#include "ggml-backend.h"
#include "mtmd.h"
#include "mtmd-helper.h"

#include <math.h>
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

int main(int argc, char ** argv) {
    if (argc < 4) { fprintf(stderr, "usage: live MODEL MMPROJ FILE [PROMPTFILE]\n"); return 2; }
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
    struct llama_model * model = llama_model_load_from_file(argv[1], mp);
    if (!model) { fprintf(stderr, "cannot load model\n"); return 1; }
    const struct llama_vocab * vocab = llama_model_get_vocab(model);
    const int n_vocab = llama_vocab_n_tokens(vocab);
    const int width = llama_model_n_embd_inp(model);

    struct llama_context_params cp = llama_context_default_params();
    cp.n_ctx = 8192;
    cp.n_threads = threads;
    cp.n_threads_batch = threads;
    struct llama_context * ctx = llama_init_from_model(model, cp);
    if (!ctx) { fprintf(stderr, "cannot create a context\n"); return 1; }

    struct mtmd_context_params params = mtmd_context_params_default();
    params.use_gpu = false;
    params.print_timings = false;
    params.n_threads = threads;
    params.warmup = false;
    mtmd_context * mctx = mtmd_init_from_file(argv[2], model, params);
    if (!mctx) { fprintf(stderr, "cannot load the encoder\n"); return 1; }
    if (!mtmd_support_audio_stream(mctx)) { fprintf(stderr, "this model does not listen live\n"); return 1; }
    struct mtmd_helper_bitmap_wrapper sound =
        mtmd_helper_bitmap_init_from_file(mctx, argv[3], false, mtmd_helper_init_opt_default());
    if (!sound.bitmap || !mtmd_bitmap_is_audio(sound.bitmap)) { fprintf(stderr, "cannot load the sound\n"); return 1; }

    struct mtmd_audio_stream_params sp = mtmd_audio_stream_params_default();
    llama_token prompt[256];
    if (argc > 4) {
        const char * text = read_file(argv[4]);
        const int n = llama_tokenize(vocab, text, strlen(text), prompt, 256, false, true);
        if (n < 0) { fprintf(stderr, "the prompt is too long\n"); return 1; }
        sp.prompt = prompt;
        sp.n_prompt = n;
    }
    mtmd_audio_stream * stream = mtmd_audio_stream_init(mctx, sp);
    if (!stream) { fprintf(stderr, "cannot start a stream\n"); return 1; }
    // Tokens that the model must not write here.
    llama_logit_bias bias[32];
    const int n_bias = mtmd_helper_audio_stream_get_logit_bias(mctx, model, bias, 32);

    const char * silence = getenv("LIVE_SILENCE");
    const size_t before = silence ? (size_t) atoi(silence) * 16 : 0;
    float * zeros = calloc(before + 1, sizeof(float));
    mtmd_audio_stream_push(stream, zeros, before);
    mtmd_audio_stream_push(stream, (const float *) mtmd_bitmap_get_data(sound.bitmap),
                           mtmd_bitmap_get_n_bytes(sound.bitmap) / sizeof(float));
    mtmd_audio_stream_flush(stream, true);
    FILE * steps = getenv("LIVE_STEPS") ? fopen(getenv("LIVE_STEPS"), "w") : NULL;
    FILE * read = getenv("LIVE_ROWS") ? fopen(getenv("LIVE_ROWS"), "wb") : NULL;
    char * text = calloc(1 << 20, 1);
    size_t len = 0;
    int tokens = 0;
    llama_pos pos = 0;
    llama_token last = LLAMA_TOKEN_NULL;
    int rows;
    while ((rows = mtmd_audio_stream_step(stream, last)) > 0) {
        if (mtmd_audio_stream_is_seq_start(stream)) {
            llama_memory_clear(llama_get_memory(ctx), true);
            pos = 0;
        }
        const float * values = mtmd_audio_stream_get_output_embd(stream);
        if (read) fwrite(values, sizeof(float), (size_t) rows * width, read);
        struct llama_batch batch = llama_batch_init(rows, width, 1);
        batch.n_tokens = rows;
        memcpy(batch.embd, values, (size_t) rows * width * sizeof(float));
        for (int i = 0; i < rows; i++) {
            batch.pos[i] = pos++;
            batch.n_seq_id[i] = 1;
            batch.seq_id[i][0] = 0;
            batch.logits[i] = i == rows - 1;
        }
        if (llama_decode(ctx, batch) != 0) { fprintf(stderr, "cannot evaluate\n"); return 1; }
        llama_batch_free(batch);
        float * logits = llama_get_logits_ith(ctx, -1);
        for (int i = 0; i < n_bias && i < 32; i++) logits[bias[i].token] = -INFINITY;
        last = 0;
        for (int t = 1; t < n_vocab; t++) if (logits[t] > logits[last]) last = t;
        tokens++;
        char piece[256];
        int n = llama_token_to_piece(vocab, last, piece, sizeof piece, 0, true);
        if (steps) fprintf(steps, "%d %.4f %.*s\n", last, logits[last], n > 0 ? n : 0, piece);
        n = llama_token_to_piece(vocab, last, piece, sizeof piece, 0, false);
        if (n > 0 && len + n < 1 << 20) { memcpy(text + len, piece, n); len += n; }
    }
    if (rows == -2) { fprintf(stderr, "the stream failed\n"); return 1; }
    printf("tokens %d\ntext %s\n", tokens, text);
    if (steps) fclose(steps);
    if (read) fclose(read);
    return 0;
}
