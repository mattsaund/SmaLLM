// The llama.cpp side of SmaLLM's synthesizers: drives the generation of
// audio of llama.cpp's libmtmd (mtmd_gen_audio_process), as llama-tts does,
// on the CPU.
//
//   gen info  MODEL MMPROJ                    the kind of the synthesizer,
//                                             its rate and its channels
//   gen wav   MODEL MMPROJ INPUT OUT.f32 [ROWS.f32]
//                                             one GEN_WAV step: the samples of
//                                             the wave of INPUT, as raw f32,
//                                             channels alternating. ROWS goes
//                                             with codes, for the synthesizers
//                                             that read both (Kokoro, tiny-voca)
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
//   gen reply MODEL MMPROJ PROMPTFILE MODE OUT.f32 [STATES.f32]
//                                             the loop of a model that answers
//                                             a conversation in text and
//                                             speech (LFM3-Omni), as
//                                             llama-server's realtime API runs
//                                             it: MODE is auto, text, audio or
//                                             mixed, each text token the most
//                                             likely one. Prints a line for
//                                             each token and each frame, and
//                                             writes the samples and the
//                                             hidden state that each was
//                                             picked from
//   gen ref   MODEL MMPROJ OUT.f32            the rows that the encoder of
//                                             the speaker gives the language
//                                             model, as raw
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
// Build it as media.c is built (README.md), with -ldl.
//
// PROMPTFILE holds a whole prompt, control tokens and all, that starts with the
// model's BOS. `reply` reads that token itself, since the helper goes on only
// from a context that holds something. It prints `token` and its id for a token
// of the answer, and `frame` for a frame of speech, which a `wav` line with its
// codes follows, unless it is the end of the speech. REF_FRAMES is the most of
// both.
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
// Drama 3's codebook tower runs on every row, and a `tower` line shows each
// step of it: the main code it was given (-1 for a row of the prompt), how
// many codes it read and those codes, and how many it picked and those.
// STATES.f32 then holds the hidden state of each step, and after that of a
// step that picked codes the row that the language model reads next.
//
// YuE2's loop draws its tokens itself, the score's always at a temperature
// of 0.7 and the codes at REF_TEMP's. TEXTFILE holds the whole prompt, which
// prompt.cpp writes with the model's "tts" template. The `tokens` line has
// all that the language model reads after it, and STATES.f32 the latents of
// the song. REF_FRAMES ends the loop after that many of its tokens, those of
// the score too.
//
// MiniMax Music 3's loop is such a one too. A `frame` line has the codes of
// each frame, the first of which is not sung, and STATES.f32 the hidden
// states of each, one of the prompt and one of what guides it, and then its
// condition. `wav` reads the conditions of a window. REF_STEPS sets the steps
// of the flow for both of these models.
//
// Reverb's loop writes no tokens. It decides the codes of a whole speech in a
// number of passes, REF_STEPS and two more. A `row` line has the codes of all
// the frames before each pass, eight for a frame, with 1024 for one that is
// still open, and STATES.f32 the hidden states of all the frames after each.
// The codes of the speech are those of the last `wav` lines, whose frames
// overlap by 16 on each side of 64.
//
// REF_CPU_BACKEND names the CPU backend to load, as for ref.c, REF_THREADS
// the threads (8 by default), and REF_SEED the seed of the synthesizer's
// random numbers (42 by default). REF_TEMP sets the temperature of what the
// helper draws itself (0, the most likely, by default). Some helpers draw
// at a temperature of their own whatever it says: REF_TOP_K=1 has
// Qwen3-TTS's pick the most likely codes, and Fish S2's and Drama 3's all
// but their main codes, which they draw in any case. Drama 3's helper has
// no such setting, so its steps are given it here.
//
// Who speaks: REF_VOICE names a voice of the file, and REF_SPEAKER a
// recording whose voice to clone instead, a sound file, or raw 32-bit
// samples at the encoder's rate where its name ends in .f32. Give sound
// files at the model's rate, since llama.cpp resamples others its own way.
// REF_SPEAKER_TEXT has the words of the recording, for the models that read
// them. Without either, the file's first voice speaks, as in llama-tts, if it
// has one. REF_SPEED says how fast (1 by default), and REF_LANG in which
// language, for the models that are told: llama.cpp takes English for Reverb,
// whatever the voice speaks.
//
// The greedy pick leaves out the model's suppressed tokens, as llama-tts's
// sampler does. REF_PENALTY, above 1, divides the logits of the tokens
// picked so far by it (multiplies those below zero) before each pick, as
// Chatterbox's own code does: the speech start token before the first. The
// context holds 4096 positions, or all that YuE2 was trained with.
//
// REF_FLASH=0 turns off flash attention in the synthesizers' graphs and in
// the language models, as for media.c. It rounds keys and values to 16 bits.
//
// REF_DUMP names a folder, and REF_DUMP_NAMES the tensors of the graphs to
// write there as raw f32, separated by commas: name.f32 for the first time
// a graph computes one, name.1.f32 for the second and so on. An input of a
// graph is written when a step reads it. Without names, every tensor whose
// name starts with "out_" or "inp_" goes there, numbered in their order.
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

// Writes the outputs of mtmd's graphs to the folder REF_DUMP names.
static bool dump_outputs(struct ggml_tensor * t, bool ask, void * user) {
    const char * folder = (const char *) user;
    const char * name = ggml_get_name(t);
    const int wanted = (strncmp(name, "out_", 4) == 0 || strncmp(name, "inp_", 4) == 0) && t->type == GGML_TYPE_F32;
    if (ask) return wanted;
    if (!wanted) return true;
    static int count = 0;
    char path[1024];
    snprintf(path, sizeof(path), "%s/%02d-%.40s.f32", folder, count++, name);
    const size_t n = ggml_nelements(t);
    float * data = malloc(n * sizeof(float));
    ggml_backend_tensor_get(t, data, 0, n * sizeof(float));
    write_floats(path, data, n);
    free(data);
    return true;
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

// Who speaks, as a bitmap: the recording of REF_SPEAKER, the voice of the
// file that REF_VOICE names, or the file's first voice. NULL where the file
// has no voice and none is named.
static mtmd_bitmap * speaker_bitmap(mtmd_context * ctx) {
    const char * speaker = getenv("REF_SPEAKER");
    if (speaker && ends_with(speaker, ".f32")) {
        size_t size = 0;
        float * samples = (float *) read_file(speaker, &size);
        mtmd_bitmap * bitmap = mtmd_bitmap_init_from_audio(size / sizeof(float), samples);
        free(samples);
        return bitmap;
    }
    if (speaker) {
        struct mtmd_helper_bitmap_wrapper clip =
            mtmd_helper_bitmap_init_from_file(ctx, speaker, false, mtmd_helper_init_opt_default());
        if (!clip.bitmap) { fprintf(stderr, "cannot read the speaker %s\n", speaker); exit(1); }
        return clip.bitmap;
    }
    const char * voice = getenv("REF_VOICE");
    const char * name = voice ? voice : mtmd_gen_audio_voice_name(ctx, 0);
    mtmd_bitmap * named = name ? mtmd_gen_audio_get_voice(ctx, name) : NULL;
    if (voice && !named) { fprintf(stderr, "no voice %s\n", voice); exit(1); }
    return named;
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
        case MTMD_GEN_AUDIO_TYPE_REVERB:         return "reverb";
        default:                                 return "none";
    }
}

// Whether `speak` traces the steps of the helper, where the states of
// ZONOS3's and Drama 3's GEN_CODE steps go, and how wide they are: the
// language model's. Drama 3's steps are those of a tower.
static bool trace = false;
static bool trace_tower = false;
static int tower_top_k = 0;
static FILE * head_states = NULL;
static int traced_width = 0;

// Whether the model is guided by a second sequence. llama.cpp has it in a
// header for C++ (src/llama-ext.h), so it goes by its name in C++.
static bool is_guided(const struct llama_model * model) {
    typedef bool (*guided_fn)(const struct llama_model *);
    guided_fn guided = (guided_fn) dlsym(RTLD_DEFAULT, "_Z36llama_model_classifier_free_guidancePK11llama_model");
    return guided && guided(model);
}

// Where the latents of YuE2's GEN_CODE steps go, or the hidden states and
// the condition of MiniMax Music 3's, and whether the steps are the latter's,
// whose codes are printed.
static FILE * song_latents = NULL;
static bool trace_frames = false;

// The tokens given to the first sequence of the language model, while
// `trace_read` is on, for a helper that draws its tokens itself. An
// executable's definition takes the place of the library's here as well, see
// mtmd_gen_audio_process() below.
static bool trace_read = false;
static llama_token * tokens_read = NULL;
static size_t n_tokens_read = 0;

int32_t llama_batch_ext_add_token(struct llama_batch_ext * batch, llama_seq_id seq_id, llama_token id) {
    typedef int32_t (*add_fn)(struct llama_batch_ext *, llama_seq_id, llama_token);
    static add_fn add = NULL;
    if (!add) {
        add = (add_fn) dlsym(RTLD_NEXT, "llama_batch_ext_add_token");
        if (!add) { fprintf(stderr, "cannot find libllama's llama_batch_ext_add_token\n"); exit(1); }
    }
    if (trace_read && seq_id == 0) {
        if (n_tokens_read % 4096 == 0) {
            tokens_read = realloc(tokens_read, (n_tokens_read + 4096) * sizeof(llama_token));
        }
        tokens_read[n_tokens_read++] = id;
    }
    return add(batch, seq_id, id);
}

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
    if (trace && trace_tower && inp->type == MTMD_GEN_PROCESS_TYPE_GEN_CODE) {
        struct mtmd_gen_inp step = *inp;
        if (tower_top_k > 0) step.top_k = tower_top_k;
        const int32_t failed = process(ctx, state, &step, out);
        if (failed) return failed;
        const size_t n_out = inp->code0 >= 0 ? out->n_codes : 0;
        printf("tower %d %zu", inp->code0, inp->n_codes);
        for (size_t i = 0; i < inp->n_codes; i++) printf(" %d", inp->codes[i]);
        printf(" %zu", n_out);
        for (size_t i = 0; i < n_out; i++) printf(" %d", out->codes[i]);
        printf("\n");
        if (head_states) {
            fwrite(inp->embd, sizeof(float), (size_t) traced_width, head_states);
            if (n_out > 0) fwrite(out->embd, sizeof(float), (size_t) traced_width, head_states);
        }
        return failed;
    }
    if (trace && inp->codes && inp->n_codes > 0) {
        print_codes(inp->type == MTMD_GEN_PROCESS_TYPE_GEN_WAV ? "wav" : "row", inp->codes, inp->n_codes);
    }
    if (trace && head_states && inp->type == MTMD_GEN_PROCESS_TYPE_GEN_CODE && !inp->codes) {
        if (inp->embd) fwrite(inp->embd, sizeof(float), (size_t) traced_width, head_states);
        // Reverb's heads read the states of all the frames at once.
        else if (inp->feats) fwrite(inp->feats, sizeof(float), inp->n_feats, head_states);
    }
    const int32_t failed = process(ctx, state, inp, out);
    if (!failed && song_latents && inp->type == MTMD_GEN_PROCESS_TYPE_GEN_CODE) {
        if (trace_frames) fwrite(inp->feats, sizeof(float), inp->n_feats, song_latents);
        fwrite(out->feats, sizeof(float), out->n_feats, song_latents);
    }
    if (!failed && trace_frames && inp->type == MTMD_GEN_PROCESS_TYPE_GEN_CODE) {
        print_codes("frame", out->codes, out->n_codes);
    }
    return failed;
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
    const int listen = strcmp(mode, "listen") == 0;
    const int ref = strcmp(mode, "ref") == 0;
    const int reply = strcmp(mode, "reply") == 0;
    if (!info && !wav && !code && !speak && !listen && !ref && !reply) {
        fprintf(stderr, "the mode is info, wav, code, speak, listen, reply or ref\n");
        return 2;
    }
    if (reply && argc < 7) { fprintf(stderr, "reply MODEL MMPROJ PROMPTFILE MODE OUT.f32\n"); return 2; }
    if ((wav || speak || listen) && argc < 6) { fprintf(stderr, "%s MODEL MMPROJ IN OUT.f32\n", mode); return 2; }
    if (ref && argc < 5) { fprintf(stderr, "ref MODEL MMPROJ OUT.f32\n"); return 2; }
    if (code && argc < 7) { fprintf(stderr, "code MODEL MMPROJ CODE0 STATE.f32 OUT.f32 [CODES]\n"); return 2; }
    const char * threads_text = getenv("REF_THREADS");
    const int threads = threads_text ? atoi(threads_text) : 8;
    const char * seed_text = getenv("REF_SEED");
    const uint32_t seed = seed_text ? (uint32_t) strtoul(seed_text, NULL, 10) : 42;
    const char * speed_text = getenv("REF_SPEED");
    const float speed = speed_text ? (float) atof(speed_text) : 1.0f;
    const char * steps_text = getenv("REF_STEPS");
    const int32_t steps = steps_text ? atoi(steps_text) : 0;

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
    const char * flash = getenv("REF_FLASH");
    const int no_flash = flash && strcmp(flash, "0") == 0;
    if (no_flash) params.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
    const char * dump = getenv("REF_DUMP");
    dump_setup();
    // Warmed up as llama-tts does. Without it, the first step builds its
    // graph lazily from what it is given, and a GEN_WAV step first gives a
    // GEN_CODE graph (Pocket TTS's, Moshi's) a placeholder too small for it.
    // A warm-up would be written with the tensors that are asked for.
    params.warmup = !dump;
    if (dump_dir) {
        params.cb_eval = dump_callback;
    } else if (dump) {
        params.cb_eval = dump_outputs;
        params.cb_eval_user_data = (void *) dump;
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
    mtmd_bitmap * speaker = speaker_bitmap(ctx);
    if (ref) {
        if (!speaker) { fprintf(stderr, "no speaker: set REF_VOICE or REF_SPEAKER\n"); return 1; }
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
        // Chatterbox's synthesizer speaks in the voice of a reference.
        if (speaker && about.type == MTMD_GEN_AUDIO_TYPE_CHATTERBOX) {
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
            if (argc > 6) {
                inp.feats = (const float *) read_file(argv[6], &size);
                inp.n_feats = size / sizeof(float);
            }
            inp.speed = speed;
            inp.n_steps = steps;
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
        // MiniMax Music 3's step takes a second state, which guides it.
        const bool pair = about.type == MTMD_GEN_AUDIO_TYPE_MINIMAX_MUSIC3;
        const size_t one = (size_t) n_embd * sizeof(float);
        if (size != one && !(pair && size == 2 * one)) { fprintf(stderr, "the state is not %d floats\n", n_embd); return 1; }
        inp.type = MTMD_GEN_PROCESS_TYPE_GEN_CODE;
        inp.code0 = atoi(argv[4]);
        if (pair) {
            inp.feats = hidden;
            inp.n_feats = size / sizeof(float);
            const char * temp = getenv("REF_TEMP");
            inp.temp = temp ? (float) atof(temp) : 0.0f;
        } else {
            inp.embd = hidden;
        }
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

    // The answer of a model that writes and speaks in turns, as llama-server's
    // realtime API runs it.
    if (reply) {
        struct llama_context_params cp = llama_context_default_params();
        cp.n_threads = cp.n_threads_batch = threads;
        cp.n_ctx = cp.n_batch = 4096;
        cp.embeddings = true;
        cp.no_perf = true;
        if (no_flash) cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
        struct llama_context * lctx = llama_init_from_model(model, cp);
        if (!lctx) { fprintf(stderr, "cannot make context\n"); return 1; }
        const struct llama_vocab * vocab = llama_model_get_vocab(model);
        const int n_vocab = llama_vocab_n_tokens(vocab);
        const char * prompt = read_file(argv[4], NULL);
        char bos[64];
        llama_token first = llama_vocab_bos(vocab);
        const int n = llama_token_to_piece(vocab, first, bos, sizeof(bos) - 1, 0, true);
        bos[n > 0 ? n : 0] = 0;
        if (n <= 0 || strncmp(prompt, bos, (size_t) n) != 0) { fprintf(stderr, "the prompt does not start with %s\n", bos); return 1; }
        if (llama_decode(lctx, llama_batch_get_one(&first, 1)) != 0) { fprintf(stderr, "the first token failed\n"); return 1; }
        mtmd_helper_gen_audio * gen = mtmd_helper_gen_audio_init(lctx, ctx);
        if (!gen) { fprintf(stderr, "the context cannot run this synthesizer\n"); return 1; }
        struct mtmd_helper_gen_audio_inp inp = mtmd_helper_gen_audio_inp_default();
        inp.seq_id = 0;
        inp.n_past = 1;
        inp.prompt = prompt + n;
        inp.prompt_len = strlen(prompt + n);
        const char * form = argv[5];
        inp.out_mode = strcmp(form, "text") == 0    ? MTMD_HELPER_GEN_AUDIO_OUT_TEXT
                       : strcmp(form, "audio") == 0 ? MTMD_HELPER_GEN_AUDIO_OUT_AUDIO
                       : strcmp(form, "mixed") == 0 ? MTMD_HELPER_GEN_AUDIO_OUT_MIXED
                                                    : MTMD_HELPER_GEN_AUDIO_OUT_AUTO;
        const char * temp = getenv("REF_TEMP");
        inp.temp = temp ? (float) atof(temp) : 0.0f;
        inp.seed = seed;
        inp.out_type = MTMD_HELPER_GEN_AUDIO_OUTTYPE_PCM;
        if (mtmd_helper_gen_audio_set_input(gen, &inp) != 0) { fprintf(stderr, "set_input failed\n"); return 1; }
        const int64_t start = ggml_time_us();
        for (;;) {
            const int32_t left = mtmd_helper_gen_audio_step_prompt(gen, (int32_t) llama_n_batch(lctx));
            if (left < 0) { fprintf(stderr, "the prompt failed\n"); return 1; }
            if (left == 0) break;
        }
        size_t n_bias = 0;
        const llama_logit_bias * bias = mtmd_helper_gen_audio_get_logit_bias(gen, &n_bias);
        float * logits = malloc((size_t) n_vocab * sizeof(float));
        const float * hidden = llama_get_embeddings_ith(lctx, -1);
        const char * most_text = getenv("REF_FRAMES");
        const int most = most_text ? atoi(most_text) : 1024;
        int slots = 0;
        FILE * states = argc > 7 ? fopen(argv[7], "wb") : NULL;
        trace = true;
        for (bool stop = false; !stop && slots < most; slots++) {
            llama_token sampled = LLAMA_TOKEN_NULL;
            if (mtmd_helper_gen_audio_next_is_text(gen)) {
                memcpy(logits, llama_get_logits_ith(lctx, -1), (size_t) n_vocab * sizeof(float));
                for (size_t i = 0; i < n_bias; i++) logits[bias[i].token] += bias[i].bias;
                sampled = greedy(logits, n_vocab);
                printf("token %d\n", sampled);
            } else {
                printf("frame\n");
            }
            if (states) fwrite(hidden, sizeof(float), (size_t) n_embd, states);
            const float * next = NULL;
            if (mtmd_helper_gen_audio_step_gen(gen, sampled, hidden, &next, &stop) != 0) { fprintf(stderr, "slot %d failed\n", slots); return 1; }
            hidden = next;
        }
        trace = false;
        if (states) fclose(states);
        int32_t rate = 0;
        const char * data = NULL;
        size_t bytes = 0;
        if (mtmd_helper_gen_audio_get_output(gen, &rate, &data, &bytes, NULL) != 0) { fprintf(stderr, "no output\n"); return 1; }
        write_floats(argv[6], (const float *) data, bytes / sizeof(float));
        printf("%d slots, %zu samples in %.2f s\n", slots, bytes / sizeof(float), (ggml_time_us() - start) / 1e6);
        return 0;
    }

    // The whole loop, as llama-tts runs it with --temp 0.
    struct llama_context_params cp = llama_context_default_params();
    cp.n_threads = cp.n_threads_batch = threads;
    const bool music3 = about.type == MTMD_GEN_AUDIO_TYPE_MINIMAX_MUSIC3;
    const bool song = about.type == MTMD_GEN_AUDIO_TYPE_YUE2 || music3;
    cp.n_ctx = song ? (uint32_t) llama_model_n_ctx_train(model) : 4096;
    cp.n_batch = 4096;
    // Reverb's prompt, and the frames of a pass, see each other in one batch.
    if (about.type == MTMD_GEN_AUDIO_TYPE_REVERB) cp.n_ubatch = 2048;
    cp.embeddings = true;
    cp.no_perf = true;
    if (is_guided(model)) {
        // What guides a sequence is a second one, as in common.cpp.
        cp.kv_unified = true;
        cp.n_seq_max = 2;
    }
    if (no_flash) cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
    struct llama_context * lctx = llama_init_from_model(model, cp);
    if (!lctx) { fprintf(stderr, "cannot make context\n"); return 1; }
    const struct llama_vocab * vocab = llama_model_get_vocab(model);
    const int n_vocab = llama_vocab_n_tokens(vocab);
    char * text = read_file(argv[4], NULL);
    size_t length = strlen(text);
    while (length > 0 && (text[length - 1] == '\n' || text[length - 1] == '\r')) text[--length] = 0;
    // The text's own tokens, as a pipeline that tokenizes it without
    // special tokens reads them. Kokoro and tiny-voca read phonemes, a
    // token for each, which their vocabularies cannot tokenize as text.
    const bool phonemes = about.type == MTMD_GEN_AUDIO_TYPE_KOKORO || about.type == MTMD_GEN_AUDIO_TYPE_TINY_VOCA;
    if (!phonemes) {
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
    inp.speed = speed;
    inp.seq_id = 0;
    inp.prompt = text;
    inp.prompt_len = length;
    const char * temp_text = getenv("REF_TEMP");
    inp.temp = temp_text ? (float) atof(temp_text) : 0.0f;
    const char * top_k_text = getenv("REF_TOP_K");
    if (top_k_text) inp.top_k = tower_top_k = atoi(top_k_text);
    inp.seed = seed;
    inp.speaker_ref = speaker;
    inp.speaker_ref_text = getenv("REF_SPEAKER_TEXT");
    inp.lang = getenv("REF_LANG");
    inp.flow_steps = steps;
    inp.out_type = MTMD_HELPER_GEN_AUDIO_OUTTYPE_PCM;
    FILE * states = argc > 6 ? fopen(argv[6], "wb") : NULL;
    // ZONOS3's helper reads each frame's codes off the state itself, and
    // Drama 3's runs its tower on the rows of the prompt too.
    trace = true;
    traced_width = n_embd;
    trace_tower = about.type == MTMD_GEN_AUDIO_TYPE_DRAMA3;
    if (about.type == MTMD_GEN_AUDIO_TYPE_ZONOS3 || about.type == MTMD_GEN_AUDIO_TYPE_REVERB || trace_tower) {
        head_states = states;
        states = NULL;
    }
    if (song) {
        trace_read = !music3;
        trace_frames = music3;
        song_latents = states;
        states = NULL;
    }
    if (mtmd_helper_gen_audio_set_input(gen, &inp) != 0) { fprintf(stderr, "set_input failed\n"); return 1; }
    const int64_t start = ggml_time_us();
    for (;;) {
        int32_t left = mtmd_helper_gen_audio_step_prompt(gen, (int32_t) llama_n_batch(lctx));
        if (left < 0) { fprintf(stderr, "the prompt failed\n"); return 1; }
        if (left == 0) break;
    }
    const char * frames_text = getenv("REF_FRAMES");
    const int32_t most = frames_text ? atoi(frames_text) : mtmd_helper_gen_audio_max_frames(gen);
    // What the helper reads from here on is what it wrote.
    n_tokens_read = 0;
    // Encoders that read the whole prompt at once (Kokoro, tiny-voca) have
    // no logits, and choose no token.
    const float * logits = llama_get_logits_ith(lctx, -1);
    llama_token sampled = logits ? greedy(logits, n_vocab) : LLAMA_TOKEN_NULL;
    const char * penalty_text = getenv("REF_PENALTY");
    penalty = penalty_text ? (float) atof(penalty_text) : 1.0f;
    if (penalty > 1.0f && logits) {
        penalized = calloc((size_t) n_vocab, sizeof(bool));
        // Before the first pick, the speech start token, the model's BOS.
        penalized[llama_vocab_bos(vocab)] = true;
        sampled = greedy(logits, n_vocab);
        penalized[llama_vocab_bos(vocab)] = false;
    }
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
        if (penalized) penalized[sampled] = true;
        // Reverb's prompt is all it reads, and leaves no state.
        if (hidden) memcpy(given, hidden, (size_t) n_embd * sizeof(float));
        const float * next = NULL;
        if (mtmd_helper_gen_audio_step_gen(gen, sampled, hidden, &next, &stop) != 0) {
            fprintf(stderr, "\nstep %d failed\n", frames);
            return 1;
        }
        if (!next) break;
        if (states) fwrite(given, sizeof(float), n_embd, states);
        frames++;
        hidden = next;
        logits = llama_get_logits_ith(lctx, -1);
        sampled = logits ? greedy(logits, n_vocab) : LLAMA_TOKEN_NULL;
    }
    trace_read = false;
    if (song) {
        print_codes("tokens", tokens_read, n_tokens_read);
    } else {
        print_codes("tokens", tokens, (size_t) n_tokens);
    }
    if (states) fclose(states);
    int32_t rate = 0;
    const char * data = NULL;
    size_t bytes = 0;
    int64_t samples = 0;
    if (mtmd_helper_gen_audio_get_output(gen, &rate, &data, &bytes, &samples) != 0) { fprintf(stderr, "no output\n"); return 1; }
    trace = false;
    if (head_states) fclose(head_states);
    if (song_latents) fclose(song_latents);
    write_floats(argv[5], (const float *) data, bytes / sizeof(float));
    printf("%d frames, %lld samples at %d Hz in %.2f s\n", frames, (long long) samples, rate,
           (ggml_time_us() - start) / 1e6);
    return 0;
}
