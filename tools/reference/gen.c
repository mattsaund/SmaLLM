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
//   gen ref   MODEL MMPROJ OUT.f32            the rows that the encoder of
//                                             the speaker of REF_VOICE gives
//                                             the language model, as raw
//                                             f32, and prints the codes of the
//                                             reference that it keeps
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
// random numbers (42 by default).
//
// REF_VOICE is the speaker for synthesizers that take one (Chatterbox): a
// voice of the file by its name, raw 32-bit samples at the encoder's rate
// in a file whose name ends in .f32, or a sound file. Without it they take
// the file's first voice. The greedy pick leaves out the model's suppressed
// tokens, as llama-tts's sampler does. REF_PENALTY, above 1, divides the
// logits of the tokens picked so far by it (multiplies those below zero)
// before each pick, as Chatterbox's own code does: the speech start token
// before the first. The context holds 4096 positions.
//
// REF_FLASH=0 turns off the flash attention of the synthesizers' graphs,
// which rounds keys and values to 16 bits, as for media.c.
//
// REF_DUMP names a folder, and REF_DUMP_NAMES the tensors of the graphs to
// write there as raw f32, separated by commas: name.f32 for the first time
// a graph computes one, name.1.f32 for the second and so on. An input of a
// graph is written when a step reads it.
#include "llama.h"
#include "ggml-backend.h"
#include "mtmd.h"
#include "mtmd-helper.h"

#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>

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

// The tensors of REF_DUMP_NAMES that were written, and how often each.
#define MAX_DUMPS 64
static char dump_names[MAX_DUMPS][64];
static int dump_counts[MAX_DUMPS];
static int dump_count = 0;
static const char * dump_dir = NULL;

// The place of `name` among the names to write, or -1.
static int dump_index(const char * name) {
    for (int i = 0; i < dump_count; i++) {
        if (strcmp(dump_names[i], name) == 0) return i;
    }
    return -1;
}

// Writes `t`, a tensor of floats, as the next file of its name.
static void dump_tensor(struct ggml_tensor * t, int index) {
    if (t->type != GGML_TYPE_F32 || !ggml_is_contiguous(t)) {
        fprintf(stderr, "%s is not contiguous f32, not written\n", t->name);
        return;
    }
    char path[1024];
    if (dump_counts[index] == 0) snprintf(path, sizeof(path), "%s/%s.f32", dump_dir, t->name);
    else snprintf(path, sizeof(path), "%s/%s.%d.f32", dump_dir, t->name, dump_counts[index]);
    dump_counts[index]++;
    const size_t n = ggml_nelements(t);
    float * values = malloc(n * sizeof(float));
    ggml_backend_tensor_get(t, values, 0, n * sizeof(float));
    FILE * out = fopen(path, "wb");
    if (!out || fwrite(values, sizeof(float), n, out) != n) { fprintf(stderr, "cannot write %s\n", path); exit(1); }
    fclose(out);
    free(values);
    fprintf(stderr, "wrote %s: %lld x %lld x %lld\n", path, (long long) t->ne[0], (long long) t->ne[1], (long long) t->ne[2]);
}

// The scheduler's callback: asks to see every step, and writes the steps,
// and the inputs they read, whose names were asked for. An input is
// written once a graph.
static struct ggml_tensor * dumped_inputs[MAX_DUMPS];
static bool dump_callback(struct ggml_tensor * t, bool ask, void * user) {
    (void) user;
    if (ask) return true;
    for (int s = 0; s < GGML_MAX_SRC; s++) {
        struct ggml_tensor * src = t->src[s];
        if (!src || (src->flags & GGML_TENSOR_FLAG_INPUT) == 0) continue;
        const int index = dump_index(src->name);
        if (index < 0 || dumped_inputs[index] == src) continue;
        dumped_inputs[index] = src;
        dump_tensor(src, index);
    }
    const int index = dump_index(t->name);
    if (index >= 0) dump_tensor(t, index);
    return true;
}

// Reads REF_DUMP and REF_DUMP_NAMES.
static void dump_setup(void) {
    dump_dir = getenv("REF_DUMP");
    const char * names = getenv("REF_DUMP_NAMES");
    if (!dump_dir || !names) { dump_dir = NULL; return; }
    mkdir(dump_dir, 0755);
    const char * at = names;
    while (*at && dump_count < MAX_DUMPS) {
        const char * end = strchr(at, ',');
        size_t len = end ? (size_t) (end - at) : strlen(at);
        if (len > 0 && len < sizeof(dump_names[0])) {
            memcpy(dump_names[dump_count], at, len);
            dump_names[dump_count][len] = 0;
            dump_count++;
        }
        if (!end) break;
        at = end + 1;
    }
}

// The speaker of REF_VOICE as a bitmap: a voice of the file, raw samples,
// or a sound file. NULL where the file has no voice and none is named.
static mtmd_bitmap * speaker_bitmap(mtmd_context * ctx) {
    const char * voice = getenv("REF_VOICE");
    if (!voice) {
        const char * first = mtmd_gen_audio_voice_name(ctx, 0);
        return first ? mtmd_gen_audio_get_voice(ctx, first) : NULL;
    }
    mtmd_bitmap * named = mtmd_gen_audio_get_voice(ctx, voice);
    if (named) return named;
    if (ends_with(voice, ".f32")) {
        size_t size = 0;
        float * samples = (float *) read_file(voice, &size);
        mtmd_bitmap * bitmap = mtmd_bitmap_init_from_audio(size / sizeof(float), samples);
        free(samples);
        return bitmap;
    }
    struct mtmd_helper_bitmap_wrapper wrapped =
        mtmd_helper_bitmap_init_from_file(ctx, voice, false, mtmd_helper_init_opt_default());
    if (!wrapped.bitmap) { fprintf(stderr, "cannot read the voice %s\n", voice); exit(1); }
    return wrapped.bitmap;
}

// Encodes the speaker `bitmap` as the pipelines of llama-tts do, which keeps
// the reference that mtmd_gen_state_set_ref() copies. Returns the rows the
// encoder gives the language model, and their count.
static float * encode_speaker(mtmd_context * ctx, struct llama_model * model, mtmd_bitmap * bitmap, size_t * n_rows) {
    const char * marker = mtmd_get_marker(ctx);
    mtmd_input_text text = { marker, strlen(marker), false, true };
    mtmd_input_chunks * chunks = mtmd_input_chunks_init();
    const mtmd_bitmap * bitmaps[1] = { bitmap };
    if (mtmd_tokenize(ctx, chunks, &text, bitmaps, 1) != 0) { fprintf(stderr, "cannot read the speaker\n"); exit(1); }
    const size_t width = (size_t) llama_model_n_embd_inp(model);
    for (size_t i = 0; i < mtmd_input_chunks_size(chunks); i++) {
        const mtmd_input_chunk * chunk = mtmd_input_chunks_get(chunks, i);
        if (mtmd_input_chunk_get_type(chunk) != MTMD_INPUT_CHUNK_TYPE_AUDIO) continue;
        if (mtmd_encode_chunk(ctx, chunk) != 0) { fprintf(stderr, "the speaker's encoder failed\n"); exit(1); }
        *n_rows = mtmd_input_chunk_get_n_tokens(chunk);
        float * rows = malloc(*n_rows * width * sizeof(float));
        memcpy(rows, mtmd_get_output_embd(ctx), *n_rows * width * sizeof(float));
        mtmd_input_chunks_free(chunks);
        return rows;
    }
    fprintf(stderr, "the speaker made no sound chunk\n");
    exit(1);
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

// The tokens that the model's sampler never picks
// (tokenizer.ggml.suppress_tokens), as flags.
static bool * suppressed = NULL;

// The tokens that REF_PENALTY weighs down, as flags, and the penalty.
static bool * penalized = NULL;
static float penalty = 1.0f;

// The most likely token that is not suppressed, after the penalty. The
// first of equals wins, as in SmaLLM.
static llama_token greedy(const float * logits, int n_vocab) {
    llama_token best = -1;
    float best_score = 0.0f;
    for (int t = 0; t < n_vocab; t++) {
        if (suppressed && suppressed[t]) continue;
        float score = logits[t];
        if (penalized && penalized[t]) score = score > 0.0f ? score / penalty : score * penalty;
        if (best < 0 || score > best_score) { best = t; best_score = score; }
    }
    return best < 0 ? 0 : best;
}

int main(int argc, char ** argv) {
    if (argc < 4) { fprintf(stderr, "usage: see the top of gen.c\n"); return 2; }
    const char * mode = argv[1];
    const int info = strcmp(mode, "info") == 0;
    const int wav = strcmp(mode, "wav") == 0;
    const int code = strcmp(mode, "code") == 0;
    const int speak = strcmp(mode, "speak") == 0;
    const int ref = strcmp(mode, "ref") == 0;
    if (!info && !wav && !code && !speak && !ref) { fprintf(stderr, "the mode is info, wav, code, speak or ref\n"); return 2; }
    if ((wav || speak) && argc < 6) { fprintf(stderr, "%s MODEL MMPROJ IN OUT.f32\n", mode); return 2; }
    if (ref && argc < 5) { fprintf(stderr, "ref MODEL MMPROJ OUT.f32\n"); return 2; }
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
    dump_setup();
    if (dump_dir) {
        params.cb_eval = dump_callback;
        params.cb_eval_user_data = NULL;
    }
    mtmd_context * ctx = mtmd_init_from_file(argv[3], model, params);
    if (!ctx) { fprintf(stderr, "cannot load the mmproj file\n"); return 1; }
    const struct mtmd_gen_audio_info about = mtmd_gen_audio_get_info(ctx);
    if (about.type == MTMD_GEN_AUDIO_TYPE_NONE) { fprintf(stderr, "the file makes no sound\n"); return 1; }
    printf("kind %s, %d Hz, %d channels\n", kind_name(about.type), about.sample_rate, about.n_channels);
    if (info) return 0;

    const int n_embd = llama_model_n_embd(model);
    {
        const struct llama_vocab * vocab = llama_model_get_vocab(model);
        int32_t n_suppress = 0;
        const llama_token * suppress = llama_vocab_get_suppress_tokens(vocab, &n_suppress);
        if (n_suppress > 0) {
            suppressed = calloc((size_t) llama_vocab_n_tokens(vocab), sizeof(bool));
            for (int32_t i = 0; i < n_suppress; i++) suppressed[suppress[i]] = true;
        }
    }
    mtmd_bitmap * speaker = about.type == MTMD_GEN_AUDIO_TYPE_CHATTERBOX || getenv("REF_VOICE") ? speaker_bitmap(ctx) : NULL;
    if (ref) {
        if (!speaker) { fprintf(stderr, "no speaker: set REF_VOICE\n"); return 1; }
        size_t n_rows = 0;
        float * rows = encode_speaker(ctx, model, speaker, &n_rows);
        write_floats(argv[4], rows, n_rows * (size_t) llama_model_n_embd_inp(model));
        printf("%zu rows\n", n_rows);
        struct mtmd_gen_state_params sp = mtmd_gen_state_params_default();
        sp.seed = seed;
        mtmd_gen_state * state = mtmd_gen_state_init(ctx, sp);
        if (state && mtmd_gen_state_set_ref(ctx, state) == 0) {
            size_t n_codes = 0;
            const int32_t * codes = mtmd_gen_state_get_ref_codes(state, &n_codes);
            printf("codes");
            for (size_t i = 0; i < n_codes; i++) printf(" %d", codes[i]);
            printf("\n");
        }
        return 0;
    }
    if (wav || code) {
        struct mtmd_gen_state_params sp = mtmd_gen_state_params_default();
        sp.seed = seed;
        mtmd_gen_state * state = mtmd_gen_state_init(ctx, sp);
        if (!state) { fprintf(stderr, "cannot make the state\n"); return 1; }
        if (speaker) {
            size_t n_rows = 0;
            free(encode_speaker(ctx, model, speaker, &n_rows));
            if (mtmd_gen_state_set_ref(ctx, state) != 0) { fprintf(stderr, "the speaker left no reference\n"); return 1; }
        }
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

    // The whole loop, as llama-tts runs it with --temp 0.
    struct llama_context_params cp = llama_context_default_params();
    cp.n_threads = cp.n_threads_batch = threads;
    cp.n_ctx = 4096;
    cp.n_batch = 4096;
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
    inp.speaker_ref = speaker;
    inp.out_type = MTMD_HELPER_GEN_AUDIO_OUTTYPE_PCM;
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
    const char * penalty_text = getenv("REF_PENALTY");
    penalty = penalty_text ? (float) atof(penalty_text) : 1.0f;
    if (penalty > 1.0f) {
        penalized = calloc((size_t) n_vocab, sizeof(bool));
        // Before the first pick, the speech start token, the model's BOS.
        penalized[llama_vocab_bos(vocab)] = true;
        sampled = greedy(llama_get_logits_ith(lctx, -1), n_vocab);
        penalized[llama_vocab_bos(vocab)] = false;
    }
    const float * hidden = llama_get_embeddings_ith(lctx, -1);
    // The state given to a step, kept: the step overwrites where it was.
    float * given = malloc((size_t) n_embd * sizeof(float));
    int frames = 0;
    printf("tokens");
    for (bool stop = false; !stop && (most <= 0 || frames < most);) {
        printf(" %d", sampled);
        if (penalized) penalized[sampled] = true;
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
