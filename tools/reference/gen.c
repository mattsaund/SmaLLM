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
// Build it as media.c is built (README.md), with -ldl.
//
// ZONOS3's GEN_WAV makes its wave a piece at a time, and is flushed after
// the step, as its loop flushes it, so that `wav` writes all of the wave.
//
// `speak` speaks with the model's first voice, as llama-tts does, where the
// mmproj file has voices. Where the helper picks the codes of each frame
// itself (ZONOS3), it shows none of them, so every step it runs is traced
// here: `speak` prints a `row` line of the codes of each row of a frame the
// language model reads, and a `wav` line of the codes of the frames each
// GEN_WAV step decodes. For ZONOS3, STATES.f32 then holds the state that
// each frame's codes were read off, the last one too.
//
// REF_CPU_BACKEND names the CPU backend to load, as for ref.c, REF_THREADS
// the threads (8 by default), and REF_SEED the seed of the synthesizer's
// random numbers (42 by default). REF_TEMP sets the temperature of the
// codes the helper draws (0, the most likely, by default), REF_VOICE the
// voice to speak with, and REF_SPEAKER a sound file whose voice to clone
// instead. REF_FLASH=0 turns off flash attention in the synthesizer, which
// mtmd turns on where it can and which rounds keys and values to 16 bits.
#define _GNU_SOURCE
#include "llama.h"
#include "ggml-backend.h"
#include "mtmd.h"
#include "mtmd-helper.h"

#include <dlfcn.h>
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

// Whether `speak` traces the steps of the helper, where the states of
// ZONOS3's GEN_CODE steps go, and how wide they are: the language model's.
static bool trace = false;
static FILE * head_states = NULL;
static int traced_width = 0;

// Prints `prefix` and the codes of a step.
static void print_codes(const char * prefix, const int32_t * codes, size_t n) {
    printf("%s", prefix);
    for (size_t i = 0; i < n; i++) printf(" %d", codes[i]);
    printf("\n");
}

// Every step of a synthesizer passes through here, the helper's too: an
// executable's definition of a function takes the place of the library's
// for the library's own calls, which go through its procedure linkage
// table. The step is libmtmd's, found with dlsym. While `trace` is on, it
// prints the codes each step reads, and writes the state that a GEN_CODE
// step without codes reads off its codes to `head_states`.
int32_t mtmd_gen_audio_process(mtmd_context * ctx, mtmd_gen_state * state,
                               const struct mtmd_gen_inp * inp, struct mtmd_gen_out * out) {
    typedef int32_t (*process_fn)(mtmd_context *, mtmd_gen_state *, const struct mtmd_gen_inp *, struct mtmd_gen_out *);
    static process_fn process = NULL;
    if (!process) {
        process = (process_fn) dlsym(RTLD_NEXT, "mtmd_gen_audio_process");
        if (!process) { fprintf(stderr, "cannot find libmtmd's mtmd_gen_audio_process\n"); exit(1); }
    }
    if (trace && inp->codes && inp->n_codes > 0) {
        print_codes(inp->type == MTMD_GEN_PROCESS_TYPE_GEN_WAV ? "wav" : "row", inp->codes, inp->n_codes);
    }
    if (trace && head_states && inp->type == MTMD_GEN_PROCESS_TYPE_GEN_CODE && !inp->codes && inp->embd) {
        fwrite(inp->embd, sizeof(float), (size_t) traced_width, head_states);
    }
    return process(ctx, state, inp, out);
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
    if (!info && !wav && !code && !speak) { fprintf(stderr, "the mode is info, wav, code or speak\n"); return 2; }
    if ((wav || speak) && argc < 6) { fprintf(stderr, "%s MODEL MMPROJ IN OUT.f32\n", mode); return 2; }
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
    params.warmup = false;
    const char * flash = getenv("REF_FLASH");
    if (flash && strcmp(flash, "0") == 0) params.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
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
            size_t n_samples = out.n_samples;
            float * samples = malloc((n_samples > 0 ? n_samples : 1) * sizeof(float));
            memcpy(samples, out.audio, n_samples * sizeof(float));
            // Without codes, a step of ZONOS3's flushes what its stream holds.
            if (about.type == MTMD_GEN_AUDIO_TYPE_ZONOS3) {
                struct mtmd_gen_inp flush = mtmd_gen_inp_default(ctx);
                flush.type = MTMD_GEN_PROCESS_TYPE_GEN_WAV;
                memset(&out, 0, sizeof(out));
                if (mtmd_gen_audio_process(ctx, state, &flush, &out) != 0) { fprintf(stderr, "the flush failed\n"); return 1; }
                samples = realloc(samples, (n_samples + out.n_samples + 1) * sizeof(float));
                memcpy(samples + n_samples, out.audio, out.n_samples * sizeof(float));
                n_samples += out.n_samples;
            }
            fprintf(stderr, "GEN_WAV took %.3f s\n", (ggml_time_us() - start) / 1e6);
            write_floats(argv[5], samples, n_samples);
            printf("%zu samples\n", n_samples);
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
    const char * temp_text = getenv("REF_TEMP");
    inp.temp = temp_text ? (float) atof(temp_text) : 0.0f;
    inp.seed = seed;
    inp.out_type = MTMD_HELPER_GEN_AUDIO_OUTTYPE_PCM;
    // A clip to clone, or a voice of the file: the one REF_VOICE names, or
    // the first, as llama-tts takes them.
    const char * speaker = getenv("REF_SPEAKER");
    const char * voice = getenv("REF_VOICE");
    if (speaker) {
        struct mtmd_helper_bitmap_wrapper clip = mtmd_helper_bitmap_init_from_file(ctx, speaker, false, mtmd_helper_init_opt_default());
        if (!clip.bitmap) { fprintf(stderr, "cannot read %s\n", speaker); return 1; }
        inp.speaker_ref = clip.bitmap;
        printf("speaker %s\n", speaker);
    } else if (about.n_voices > 0) {
        if (!voice) voice = mtmd_gen_audio_voice_name(ctx, 0);
        inp.speaker_ref = mtmd_gen_audio_get_voice(ctx, voice);
        if (!inp.speaker_ref) { fprintf(stderr, "no voice %s\n", voice); return 1; }
        printf("voice %s\n", voice);
    }
    FILE * states = argc > 6 ? fopen(argv[6], "wb") : NULL;
    // ZONOS3's helper reads each frame's codes off the state itself.
    trace = true;
    traced_width = n_embd;
    if (about.type == MTMD_GEN_AUDIO_TYPE_ZONOS3) {
        head_states = states;
        states = NULL;
    }
    if (mtmd_helper_gen_audio_set_input(gen, &inp) != 0) { fprintf(stderr, "set_input failed\n"); return 1; }
    const int64_t start = ggml_time_us();
    for (;;) {
        int32_t left = mtmd_helper_gen_audio_step_prompt(gen, (int32_t) llama_n_batch(lctx));
        if (left < 0) { fprintf(stderr, "the prompt failed\n"); return 1; }
        if (left == 0) break;
    }
    const int32_t most = mtmd_helper_gen_audio_max_frames(gen);
    llama_token sampled = greedy(llama_get_logits_ith(lctx, -1), n_vocab);
    const float * hidden = llama_get_embeddings_ith(lctx, -1);
    // The state given to a step, kept: the step overwrites where it was.
    float * given = malloc((size_t) n_embd * sizeof(float));
    int frames = 0;
    // The tokens are printed after the loop, so that the lines its trace
    // prints stay whole.
    llama_token * tokens = malloc((size_t) (most > 0 ? most + 1 : 65536) * sizeof(llama_token));
    int n_tokens = 0;
    for (bool stop = false; !stop && (most <= 0 || frames < most);) {
        if (n_tokens < (most > 0 ? most + 1 : 65536)) tokens[n_tokens++] = sampled;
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
    printf("tokens");
    for (int i = 0; i < n_tokens; i++) printf(" %d", tokens[i]);
    printf("\n");
    if (states) fclose(states);
    int32_t rate = 0;
    const char * data = NULL;
    size_t bytes = 0;
    int64_t samples = 0;
    if (mtmd_helper_gen_audio_get_output(gen, &rate, &data, &bytes, &samples) != 0) { fprintf(stderr, "no output\n"); return 1; }
    trace = false;
    if (head_states) fclose(head_states);
    write_floats(argv[5], (const float *) data, bytes / sizeof(float));
    printf("%d frames, %lld samples at %d Hz in %.2f s\n", frames, (long long) samples, rate,
           (ggml_time_us() - start) / 1e6);
    return 0;
}
