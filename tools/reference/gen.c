// The llama.cpp side of SmaLLM's synthesizers: drives the generation of
// audio of llama.cpp's libmtmd (mtmd_gen_audio_process), as llama-tts does,
// on the CPU.
//
//   gen info  MODEL MMPROJ                    the kind of the synthesizer,
//                                             its rate and its channels
//   gen wav   MODEL MMPROJ INPUT OUT.f32      one GEN_WAV step: the samples of
//                                             the wave of INPUT, as raw f32,
//                                             channels alternating
//   gen code  MODEL MMPROJ CODE0 STATE.f32 OUT.f32 [CODES]
//                                             one GEN_CODE step from a hidden
//                                             state of the language model and
//                                             the code it chose: prints the
//                                             codes, and writes the hidden
//                                             state to feed back, then any
//                                             rows, as raw f32
//   gen listen MODEL MMPROJ IN.f32 OUT.f32  the loop of a model that listens
//                                             as it speaks (Moshi), as
//                                             llama-server's realtime frames
//                                             run it, on raw f32 samples at
//                                             its rate, each text token and
//                                             code the most likely one: prints
//                                             the tokens, writes the samples
//   gen speak MODEL MMPROJ TEXTFILE OUT.f32 [STATES.f32]
//                                             the whole loop of llama-tts,
//                                             each token the most likely one:
//                                             prints the text's ids and the
//                                             tokens, writes the samples and
//                                             the hidden states given to the
//                                             synthesizer
//
// INPUT is a file of raw f32 rows when its name ends in .f32, and of codes,
// numbers with spaces between, otherwise. CODES is such a file of codes, for
// a GEN_CODE step that takes those known so far. TEXTFILE holds the text to
// speak. LFM3's loop takes a prompt, which llama-tts renders with the "tts"
// chat template of the model. A C program cannot run the template, so speak
// writes LFM3's prompt as the template does in its own language and voice,
// English and female. tests/compare.rs holds SmaLLM to what these write.
// Build it as media.c is built (README.md).
//
// REF_CPU_BACKEND names the CPU backend to load, as for ref.c, REF_THREADS
// the threads (8 by default), and REF_SEED the seed of the synthesizer's
// random numbers (42 by default). REF_SPEAKER names a recording of the
// voice that speak speaks in, for a model that clones one (Pocket TTS):
// give it at the model's rate, as llama.cpp resamples others its own way.
#include "llama.h"
#include "ggml-backend.h"
#include "mtmd.h"
#include "mtmd-helper.h"

#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#pragma GCC diagnostic ignored "-Wdeprecated-declarations"

static void quiet_log(enum ggml_log_level level, const char * text, void * user) {
    (void) user;
    if (level >= GGML_LOG_LEVEL_ERROR) fputs(text, stderr);
}

// The bytes of a file, with a zero after them, and their count.
static char * read_file(const char * path, size_t * size) {
    FILE * f = fopen(path, "rb");
    if (!f) { fprintf(stderr, "cannot open %s\n", path); exit(1); }
    fseek(f, 0, SEEK_END);
    long n = ftell(f);
    fseek(f, 0, SEEK_SET);
    char * buf = malloc(n + 1);
    if (fread(buf, 1, n, f) != (size_t) n) { fprintf(stderr, "short read\n"); exit(1); }
    buf[n] = 0;
    fclose(f);
    if (size) *size = (size_t) n;
    return buf;
}

// The numbers of a file of codes.
static int32_t * read_codes(const char * path, size_t * count) {
    char * text = read_file(path, NULL);
    size_t n = 0, cap = 1024;
    int32_t * codes = malloc(cap * sizeof(int32_t));
    char * at = text;
    for (;;) {
        char * end;
        long value = strtol(at, &end, 10);
        if (end == at) break;
        if (n == cap) codes = realloc(codes, (cap *= 2) * sizeof(int32_t));
        codes[n++] = (int32_t) value;
        at = end;
    }
    free(text);
    *count = n;
    return codes;
}

static void write_floats(const char * path, const float * values, size_t n) {
    FILE * out = fopen(path, "wb");
    if (!out || fwrite(values, sizeof(float), n, out) != n) { fprintf(stderr, "cannot write %s\n", path); exit(1); }
    fclose(out);
}

static int ends_with(const char * text, const char * end) {
    size_t a = strlen(text), b = strlen(end);
    return a >= b && strcmp(text + a - b, end) == 0;
}

static const char * kind_name(enum mtmd_gen_audio_type type) {
    switch (type) {
        case MTMD_GEN_AUDIO_TYPE_QWEN3TTS:       return "qwen3tts";
        case MTMD_GEN_AUDIO_TYPE_POCKETTTS:      return "pockettts";
        case MTMD_GEN_AUDIO_TYPE_SOPRANO:        return "soprano";
        case MTMD_GEN_AUDIO_TYPE_LFM3A:          return "lfm3a";
        case MTMD_GEN_AUDIO_TYPE_CHATTERBOX:     return "chatterbox";
        case MTMD_GEN_AUDIO_TYPE_DRAMA3:         return "drama3";
        case MTMD_GEN_AUDIO_TYPE_ZONOS3:         return "zonos3";
        case MTMD_GEN_AUDIO_TYPE_YUE2:           return "yue2";
        case MTMD_GEN_AUDIO_TYPE_MINIMAX_MUSIC3: return "minimax_music3";
        case MTMD_GEN_AUDIO_TYPE_FISH_S2:        return "fish_s2";
        case MTMD_GEN_AUDIO_TYPE_MOSHI:          return "moshi";
        case MTMD_GEN_AUDIO_TYPE_KOKORO:         return "kokoro";
        case MTMD_GEN_AUDIO_TYPE_TINY_VOCA:      return "tiny_voca";
        case MTMD_GEN_AUDIO_TYPE_VOXCPM2:        return "voxcpm2";
        default:                                 return "none";
    }
}

// The most likely token. The first of equals wins, as in SmaLLM.
static llama_token greedy(const float * logits, int n_vocab) {
    llama_token best = 0;
    for (int t = 1; t < n_vocab; t++) {
        if (logits[t] > logits[best]) best = t;
    }
    return best;
}

int main(int argc, char ** argv) {
    if (argc < 4) { fprintf(stderr, "usage: see the top of gen.c\n"); return 2; }
    const char * mode = argv[1];
    const int info = strcmp(mode, "info") == 0;
    const int wav = strcmp(mode, "wav") == 0;
    const int code = strcmp(mode, "code") == 0;
    const int speak = strcmp(mode, "speak") == 0;
    const int listen = strcmp(mode, "listen") == 0;
    if (!info && !wav && !code && !speak && !listen) { fprintf(stderr, "the mode is info, wav, code, speak or listen\n"); return 2; }
    if ((wav || speak || listen) && argc < 6) { fprintf(stderr, "%s MODEL MMPROJ IN OUT.f32\n", mode); return 2; }
    if (code && argc < 7) { fprintf(stderr, "code MODEL MMPROJ CODE0 STATE.f32 OUT.f32 [CODES]\n"); return 2; }
    const char * threads_text = getenv("REF_THREADS");
    const int threads = threads_text ? atoi(threads_text) : 8;
    const char * seed_text = getenv("REF_SEED");
    const uint32_t seed = seed_text ? (uint32_t) strtoul(seed_text, NULL, 10) : 42;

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
    // Warmed up as llama-tts does. Without it, the first step builds its
    // graph lazily from what it is given, and a GEN_WAV step first gives a
    // GEN_CODE graph (Pocket TTS's, Moshi's) a placeholder too small for it.
    params.warmup = true;
    mtmd_context * ctx = mtmd_init_from_file(argv[3], model, params);
    if (!ctx) { fprintf(stderr, "cannot load the mmproj file\n"); return 1; }
    const struct mtmd_gen_audio_info about = mtmd_gen_audio_get_info(ctx);
    if (about.type == MTMD_GEN_AUDIO_TYPE_NONE) { fprintf(stderr, "the file makes no sound\n"); return 1; }
    printf("kind %s, %d Hz, %d channels\n", kind_name(about.type), about.sample_rate, about.n_channels);
    if (info) return 0;

    const int n_embd = llama_model_n_embd(model);
    if (wav || code) {
        struct mtmd_gen_state_params sp = mtmd_gen_state_params_default();
        sp.seed = seed;
        mtmd_gen_state * state = mtmd_gen_state_init(ctx, sp);
        if (!state) { fprintf(stderr, "cannot make the state\n"); return 1; }
        struct mtmd_gen_inp inp = mtmd_gen_inp_default(ctx);
        struct mtmd_gen_out out;
        memset(&out, 0, sizeof(out));
        if (wav) {
            inp.type = MTMD_GEN_PROCESS_TYPE_GEN_WAV;
            size_t size = 0;
            if (ends_with(argv[4], ".f32")) {
                inp.feats = (const float *) read_file(argv[4], &size);
                inp.n_feats = size / sizeof(float);
            } else {
                inp.codes = read_codes(argv[4], &inp.n_codes);
            }
            const int64_t start = ggml_time_us();
            if (mtmd_gen_audio_process(ctx, state, &inp, &out) != 0) { fprintf(stderr, "GEN_WAV failed\n"); return 1; }
            fprintf(stderr, "GEN_WAV took %.3f s\n", (ggml_time_us() - start) / 1e6);
            write_floats(argv[5], out.audio, out.n_samples);
            printf("%zu samples\n", out.n_samples);
            return 0;
        }
        size_t size = 0;
        float * hidden = (float *) read_file(argv[5], &size);
        if (size != (size_t) n_embd * sizeof(float)) { fprintf(stderr, "the state is not %d floats\n", n_embd); return 1; }
        inp.type = MTMD_GEN_PROCESS_TYPE_GEN_CODE;
        inp.code0 = atoi(argv[4]);
        inp.embd = hidden;
        if (argc > 7) inp.codes = read_codes(argv[7], &inp.n_codes);
        if (mtmd_gen_audio_process(ctx, state, &inp, &out) != 0) { fprintf(stderr, "GEN_CODE failed\n"); return 1; }
        printf("codes");
        for (size_t i = 0; i < out.n_codes; i++) printf(" %d", out.codes[i]);
        printf("\n%zu rows of floats after the state%s\n", out.n_feats, out.is_eos ? ", the end" : "");
        FILE * f = fopen(argv[6], "wb");
        if (!f) { fprintf(stderr, "cannot write the output\n"); return 1; }
        if (out.embd) fwrite(out.embd, sizeof(float), n_embd, f);
        if (out.n_feats) fwrite(out.feats, sizeof(float), out.n_feats, f);
        fclose(f);
        return 0;
    }

    // A model that listens as it speaks, a frame at a time, as the duplex
    // frames of llama-server's realtime API run it: the row of the stream
    // and of what was said last, the text token, then the codes said.
    if (listen) {
        struct llama_context_params cp = llama_context_default_params();
        cp.n_threads = cp.n_threads_batch = threads;
        cp.embeddings = true;
        cp.no_perf = true;
        struct llama_context * lctx = llama_init_from_model(model, cp);
        if (!lctx) { fprintf(stderr, "cannot make context\n"); return 1; }
        const int n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(model));
        size_t size = 0;
        const float * heard = (const float *) read_file(argv[4], &size);
        mtmd_audio_stream * stream = mtmd_audio_stream_init(ctx, mtmd_audio_stream_params_default());
        if (!stream) { fprintf(stderr, "the file hears no stream\n"); return 1; }
        mtmd_audio_stream_push(stream, heard, size / sizeof(float));
        mtmd_audio_stream_flush(stream, true);
        mtmd_helper_gen_audio * gen = mtmd_helper_gen_audio_init(lctx, ctx);
        if (!gen) { fprintf(stderr, "the context cannot run this synthesizer\n"); return 1; }
        struct mtmd_helper_gen_audio_inp inp = mtmd_helper_gen_audio_inp_default();
        inp.seq_id = 0;
        inp.temp = 0.0f;
        inp.seed = seed;
        inp.stream = true;
        inp.out_type = MTMD_HELPER_GEN_AUDIO_OUTTYPE_PCM;
        if (mtmd_helper_gen_audio_set_input(gen, &inp) != 0) { fprintf(stderr, "set_input failed\n"); return 1; }
        const int n_in = llama_model_n_embd_inp(model);
        float * said = calloc((size_t) n_in, sizeof(float));
        struct llama_batch batch = llama_batch_init(1, n_in, 1);
        FILE * out = fopen(argv[5], "wb");
        if (!out) { fprintf(stderr, "cannot write the output\n"); return 1; }
        llama_token sampled = LLAMA_TOKEN_NULL;
        int frames = 0;
        const int64_t start = ggml_time_us();
        printf("tokens");
        for (;;) {
            if (mtmd_audio_stream_step(stream, sampled) <= 0) break;
            const float * row = mtmd_audio_stream_get_output_embd(stream);
            for (int i = 0; i < n_in; i++) batch.embd[i] = row[i] + said[i];
            batch.n_tokens = 1;
            batch.pos[0] = frames;
            batch.n_seq_id[0] = 1;
            batch.seq_id[0][0] = 0;
            batch.logits[0] = 1;
            if (llama_decode(lctx, batch) != 0) { fprintf(stderr, "\nframe %d failed\n", frames); return 1; }
            // The token that starts the stream has no logit of its own.
            sampled = greedy(llama_get_logits_ith(lctx, -1), n_vocab - 1);
            printf(" %d", sampled);
            const float * next = NULL;
            bool stop = false;
            if (mtmd_helper_gen_audio_step_gen(gen, sampled, llama_get_embeddings_ith(lctx, -1), &next, &stop) != 0 || !next) {
                fprintf(stderr, "\nthe codes of frame %d failed\n", frames);
                return 1;
            }
            memcpy(said, next, (size_t) n_in * sizeof(float));
            int32_t rate = 0;
            const char * data = NULL;
            size_t bytes = 0;
            if (mtmd_helper_gen_audio_get_output(gen, &rate, &data, &bytes, NULL) == 0 && bytes > 0) {
                fwrite(data, 1, bytes, out);
            }
            frames++;
        }
        printf("\n%d frames in %.2f s\n", frames, (ggml_time_us() - start) / 1e6);
        fclose(out);
        return 0;
    }

    // The whole loop, as llama-tts runs it with --temp 0.
    struct llama_context_params cp = llama_context_default_params();
    cp.n_threads = cp.n_threads_batch = threads;
    cp.embeddings = true;
    cp.no_perf = true;
    struct llama_context * lctx = llama_init_from_model(model, cp);
    if (!lctx) { fprintf(stderr, "cannot make context\n"); return 1; }
    const struct llama_vocab * vocab = llama_model_get_vocab(model);
    const int n_vocab = llama_vocab_n_tokens(vocab);
    char * text = read_file(argv[4], NULL);
    size_t length = strlen(text);
    while (length > 0 && (text[length - 1] == '\n' || text[length - 1] == '\r')) text[--length] = 0;
    // The text's own tokens, as a pipeline that tokenizes it without
    // special tokens reads them.
    {
        int n = -llama_tokenize(vocab, text, (int32_t) length, NULL, 0, false, false);
        llama_token * ids = malloc((size_t) (n > 0 ? n : 1) * sizeof(llama_token));
        n = llama_tokenize(vocab, text, (int32_t) length, ids, n, false, false);
        printf("text");
        for (int i = 0; i < n; i++) printf(" %d", ids[i]);
        printf("\n");
        free(ids);
    }

    // LFM3's prompt: what its "tts" template makes of the text.
    if (about.type == MTMD_GEN_AUDIO_TYPE_LFM3A) {
        char bos[64];
        int n = llama_token_to_piece(vocab, llama_vocab_bos(vocab), bos, sizeof(bos) - 1, 0, true);
        bos[n > 0 ? n : 0] = 0;
        const char * head = "<|im_start|>system\nPerform TTS in American English using a female voice."
                            "<|im_end|>\n<|im_start|>user\n";
        const char * tail = "<|im_end|>\n<|im_start|>assistant\n<think></think><|audio_start|>";
        size_t size = strlen(bos) + strlen(head) + length + strlen(tail) + 1;
        char * prompt = malloc(size);
        snprintf(prompt, size, "%s%s%s%s", bos, head, text, tail);
        free(text);
        text = prompt;
        length = strlen(text);
        // The prompt's ids, as the loop reads them, with control tokens.
        int count = -llama_tokenize(vocab, text, (int32_t) length, NULL, 0, false, true);
        llama_token * ids = malloc((size_t) (count > 0 ? count : 1) * sizeof(llama_token));
        count = llama_tokenize(vocab, text, (int32_t) length, ids, count, false, true);
        printf("prompt");
        for (int i = 0; i < count; i++) printf(" %d", ids[i]);
        printf("\n");
        free(ids);
    }
    mtmd_helper_gen_audio * gen = mtmd_helper_gen_audio_init(lctx, ctx);
    if (!gen) { fprintf(stderr, "the context cannot run this synthesizer\n"); return 1; }
    struct mtmd_helper_gen_audio_inp inp = mtmd_helper_gen_audio_inp_default();
    inp.seq_id = 0;
    inp.prompt = text;
    inp.prompt_len = length;
    inp.temp = 0.0f;
    inp.seed = seed;
    inp.out_type = MTMD_HELPER_GEN_AUDIO_OUTTYPE_PCM;
    const char * speaker = getenv("REF_SPEAKER");
    if (speaker) {
        struct mtmd_helper_bitmap_wrapper voice =
            mtmd_helper_bitmap_init_from_file(ctx, speaker, false, mtmd_helper_init_opt_default());
        if (!voice.bitmap) { fprintf(stderr, "cannot read the speaker %s\n", speaker); return 1; }
        inp.speaker_ref = voice.bitmap;
    }
    if (mtmd_helper_gen_audio_set_input(gen, &inp) != 0) { fprintf(stderr, "set_input failed\n"); return 1; }
    const int64_t start = ggml_time_us();
    for (;;) {
        int32_t left = mtmd_helper_gen_audio_step_prompt(gen, (int32_t) llama_n_batch(lctx));
        if (left < 0) { fprintf(stderr, "the prompt failed\n"); return 1; }
        if (left == 0) break;
    }
    FILE * states = argc > 6 ? fopen(argv[6], "wb") : NULL;
    const int32_t most = mtmd_helper_gen_audio_max_frames(gen);
    llama_token sampled = greedy(llama_get_logits_ith(lctx, -1), n_vocab);
    const float * hidden = llama_get_embeddings_ith(lctx, -1);
    // The state given to a step, kept: the step overwrites where it was.
    float * given = malloc((size_t) n_embd * sizeof(float));
    int frames = 0;
    printf("tokens");
    for (bool stop = false; !stop && (most <= 0 || frames < most);) {
        printf(" %d", sampled);
        memcpy(given, hidden, (size_t) n_embd * sizeof(float));
        const float * next = NULL;
        if (mtmd_helper_gen_audio_step_gen(gen, sampled, hidden, &next, &stop) != 0) {
            fprintf(stderr, "\nstep %d failed\n", frames);
            return 1;
        }
        if (!next) break;
        if (states) fwrite(given, sizeof(float), n_embd, states);
        frames++;
        hidden = next;
        sampled = greedy(llama_get_logits_ith(lctx, -1), n_vocab);
    }
    printf("\n");
    if (states) fclose(states);
    int32_t rate = 0;
    const char * data = NULL;
    size_t bytes = 0;
    int64_t samples = 0;
    if (mtmd_helper_gen_audio_get_output(gen, &rate, &data, &bytes, &samples) != 0) { fprintf(stderr, "no output\n"); return 1; }
    write_floats(argv[5], (const float *) data, bytes / sizeof(float));
    printf("%d frames, %lld samples at %d Hz in %.2f s\n", frames, (long long) samples, rate,
           (ggml_time_us() - start) / 1e6);
    return 0;
}
