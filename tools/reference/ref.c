// Reference harness: drives the llama.cpp library that is already installed
// on this machine, to produce ground truth for SmaLLM tests.
//
//   ref tok    MODEL TEXTFILE [special]        token ids of the text
//   ref tokraw MODEL TEXTFILE                  the same, without start and end tokens
//   ref gen    MODEL TEXTFILE N [threads]      greedy generation: ids and text
//   ref logits MODEL TEXTFILE OUTFILE          raw f32 logits after the prompt
//   ref ids    MODEL IDSFILE OUTFILE [LORA SCALE]
//                                              raw f32 logits after the token
//                                              ids listed in IDSFILE, with a
//                                              LoRA adapter if one is given,
//                                              and without flash attention if
//                                              REF_NO_FLASH is set. A model
//                                              with an encoder reads them with
//                                              it, and decodes its start token
//                                              and the same ids again. One whose
//                                              encoder is in a file of its own
//                                              gets as many rows as there are
//                                              ids, each float the cosine of
//                                              its place
//   ref embed  MODEL TEXTFILE OUTFILE [POOLING] [LORA SCALE]
//                                              the pooled output of a text as
//                                              raw f32. POOLING is mean, cls,
//                                              last, or rank for a reranker's
//                                              scores. The default is the
//                                              model's own, also named by own
//   ref states MODEL INPUT OUTFILE             the final hidden state of every token as
//                                              raw f32, then the logits after the last
//                                              one, if the model has logits. INPUT has
//                                              the ids of tokens, or rows of floats in
//                                              the place of their embeddings if its
//                                              name ends in .rows
//   ref decide MODEL IDSFILE ORDERSFILE OUTFILE
//                                              the scores of a decision model's
//                                              options as raw f32. ORDERSFILE
//                                              has a number for each id: 1 to 3
//                                              for the text of a question (noul,
//                                              choice, score), 4 for that of an
//                                              option, and 0 for the rest
//   ref draft  MODEL DRAFT IDSFILE OUTFILE N   the scores that a draft model
//                                              gives N tokens, as raw f32. The
//                                              model reads the ids but the last
//                                              one, and the tokens come after
//                                              that: each is the best by the
//                                              scores before it. Where DRAFT
//                                              is a model with a block for
//                                              multi-token prediction, as MODEL
//                                              itself may be, that block drafts
//   ref mem    MODEL N_CTX N_TOKENS THREADS    memory in use after loading,
//                                              with a context, and after
//                                              reading tokens (Linux only)
#include "llama.h"
#include "ggml-backend.h"
#include "gguf.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

// From llama.cpp's llama-ext.h, which only C++ can include. Decision models
// are told what a token belongs to by a number for each token, or, in newer
// builds, by spans of tokens. A build has one of the two.
extern bool set_decision_order(struct llama_batch_ext * batch, int32_t idx, int order)
    __asm__("_Z34llama_batch_ext_set_decision_orderP15llama_batch_exti20llama_decision_order")
    __attribute__((weak));
extern bool set_span(struct llama_batch_ext * batch, int32_t idx, int32_t span)
    __asm__("_Z29llama_batch_ext_set_pool_spanP15llama_batch_extii") __attribute__((weak));
extern bool set_span_type(struct llama_batch_ext * batch, int32_t span, int type)
    __asm__("_Z34llama_batch_ext_set_pool_span_typeP15llama_batch_exti20llama_pool_span_type")
    __attribute__((weak));
extern float * span_result(struct llama_context * ctx, int32_t span)
    __asm__("_Z30llama_get_embeddings_pool_spanP13llama_contexti") __attribute__((weak));

static void quiet_log(enum ggml_log_level level, const char * text, void * user) {
    (void) user;
    if (level >= GGML_LOG_LEVEL_ERROR) fputs(text, stderr);
}

static char * read_file(const char * path, size_t * len) {
    FILE * f = fopen(path, "rb");
    if (!f) { fprintf(stderr, "cannot open %s\n", path); exit(1); }
    fseek(f, 0, SEEK_END);
    long n = ftell(f);
    fseek(f, 0, SEEK_SET);
    char * buf = malloc(n + 1);
    if (fread(buf, 1, n, f) != (size_t) n) { fprintf(stderr, "short read\n"); exit(1); }
    buf[n] = 0;
    fclose(f);
    *len = (size_t) n;
    return buf;
}

// Prints what this process holds in memory, from /proc/self/status.
// "own" is memory the process allocated. "file" is the part of the mapped
// model file that is in memory, which the system can drop and read again.
static void print_memory(const char * when) {
    FILE * f = fopen("/proc/self/status", "r");
    if (!f) { printf("%s: no /proc/self/status on this system\n", when); return; }
    char line[256];
    long own = 0, file = 0, shared = 0;
    while (fgets(line, sizeof line, f)) {
        sscanf(line, "RssAnon: %ld", &own);
        sscanf(line, "RssFile: %ld", &file);
        // A model on a memory file system is counted here instead.
        sscanf(line, "RssShmem: %ld", &shared);
    }
    fclose(f);
    printf("%-18s own %8.1f MB   file %8.1f MB\n", when, own / 1024.0, (file + shared) / 1024.0);
}

// Adds a LoRA adapter to what the model does.
static int use_adapter(struct llama_model * model, struct llama_context * ctx, const char * path, const char * strength) {
    struct llama_adapter_lora * lora = llama_adapter_lora_init(model, path);
    if (!lora) { fprintf(stderr, "cannot load the adapter\n"); return 0; }
    float scale = atof(strength);
    if (llama_set_adapters_lora(ctx, &lora, 1, &scale)) { fprintf(stderr, "cannot use the adapter\n"); return 0; }
    return 1;
}

static int argmax(const float * v, int n) {
    int best = 0;
    for (int i = 1; i < n; i++) if (v[i] > v[best]) best = i;
    return best;
}

// Whether a file has a tensor of this name.
static bool gguf_has(const char * path, const char * name) {
    struct gguf_init_params params = { true, NULL };
    struct gguf_context * file = gguf_init_from_file(path, params);
    const bool has = file && gguf_find_tensor(file, name) >= 0;
    if (file) gguf_free(file);
    return has;
}

// Adds a token, a row in its place, or both to a batch. The state is what goes with it.
static void add(struct llama_batch_ext * batch, llama_token token, llama_pos pos, bool output,
                const float * row, int width, const float * state, int state_width) {
    llama_pos places[4] = { pos, pos, pos, 0 };
    struct llama_embd embd = { row, 1, (size_t) width }, more = { state, 1, (size_t) state_width };
    int at = token >= 0 ? llama_batch_ext_add_token(batch, 0, token) : llama_batch_ext_add_embd(batch, 0, embd);
    if (at < 0 || !llama_batch_ext_set_pos(batch, at, places) ||
        (output && !llama_batch_ext_set_output_logits(batch, at, true)) ||
        (token >= 0 && row && !llama_batch_ext_set_embd_token(batch, at, embd)) ||
        (state && !llama_batch_ext_set_embd_state(batch, at, more))) {
        fprintf(stderr, "cannot fill the batch\n");
        exit(1);
    }
}

static void run(struct llama_context * ctx, enum llama_process_type type, struct llama_batch_ext * batch) {
    if (llama_process(ctx, type, batch)) { fprintf(stderr, "a draft model's batch failed\n"); exit(1); }
    llama_batch_ext_clear(batch);
}

// Writes the scores that the draft model gives `count` tokens that follow `n` tokens and `next`, as
// common/speculative.cpp drafts them.
static void draft(struct llama_model * model, struct llama_model * draft_model, const char * draft_path,
                  const llama_token * toks, int n, llama_token next, int count, FILE * out) {
    char arch[64] = "", text[64];
    llama_model_meta_val_str(draft_model, "general.architecture", arch, sizeof arch);
    const int eagle = strcmp(arch, "eagle3") == 0, assists = strcmp(arch, "gemma4-assistant") == 0;
    const int predicts = !assists && llama_model_n_layer_nextn(draft_model) > 0;
    const int d = llama_model_n_embd(model), own = llama_model_n_embd(draft_model);
    const int n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(draft_model));
    const int n_layer = llama_model_n_layer(model);
    const int32_t * layers = llama_model_target_layer_ids(draft_model);
    const int n_read = llama_model_target_layer_ids_n(draft_model), width = (predicts ? 1 : n_read) * d;

    struct llama_context_params cp = llama_context_default_params();
    cp.n_ctx = n + count + 64;
    cp.n_batch = cp.n_ubatch = n + 64;
    cp.n_threads = cp.n_threads_batch = 4;
    cp.n_outputs_max = cp.n_batch;
    cp.no_perf = true;
    struct llama_context * ctx = llama_init_from_model(model, cp);
    if (ctx) cp.ctx_other = ctx;
    if (assists || predicts) cp.ctx_type = LLAMA_CONTEXT_TYPE_MTP;
    struct llama_context * dft = ctx ? llama_init_from_model(draft_model, cp) : NULL;
    if (!dft) { fprintf(stderr, "cannot make the contexts\n"); exit(1); }

    // What the model gives away while it reads.
    for (int i = 0; i < n_read; i++) {
        if (eagle && layers[i] == n_layer) llama_set_embeddings_nextn(ctx, true, false);
        else llama_set_embeddings_layer_inp(ctx, layers[i], true);
    }
    if (assists || predicts) llama_set_embeddings_nextn(ctx, true, assists);
    llama_set_embeddings_nextn(dft, true, true);
    if (llama_decode(ctx, llama_batch_get_one((llama_token *) toks, n))) { fprintf(stderr, "decode failed\n"); exit(1); }
    float * read = malloc(sizeof(float) * (width + 1) * n);
    for (int i = 0; i < n_read; i++) {
        const float * given = eagle && layers[i] == n_layer
            ? llama_get_embeddings_nextn(ctx) : llama_get_embeddings_layer_inp(ctx, layers[i]);
        for (int row = 0; row < n; row++) memcpy(read + row * width + i * d, given + row * d, d * sizeof(float));
    }
    if (predicts) memcpy(read, llama_get_embeddings_nextn(ctx), sizeof(float) * d * n);
    struct llama_batch_ext * batch = llama_batch_ext_init(dft);

    if (eagle || assists || predicts) {
        const float * row;
        float * state = malloc(sizeof(float) * (own > d ? own : d));
        const int carried = eagle ? own : d;
        if (eagle) {
            // The rows of the first model become those of the second, which go with the next tokens.
            for (int i = 0; i < n; i++) add(batch, -1, i, true, read + i * width, width, NULL, 0);
            run(dft, LLAMA_PROCESS_TYPE_ENCODE, batch);
            float * fused = malloc(sizeof(float) * own * n);
            memcpy(fused, llama_get_embeddings_nextn(dft), sizeof(float) * own * n);
            for (int i = 0; i + 1 < n; i++) add(batch, toks[i + 1], i, false, fused + i * own, own, NULL, 0);
            if (n > 1) run(dft, LLAMA_PROCESS_TYPE_DECODE, batch);
            row = fused + (n - 1) * own;
        } else if (predicts) {
            // What the model made of each token goes with the next one. llama.cpp's driver also has the
            // first token go with a row of zeros, which the block never saw in training.
            for (int i = 0; i + 1 < n; i++) add(batch, toks[i + 1], i, false, NULL, 0, read + i * d, d);
            if (n > 1) run(dft, LLAMA_PROCESS_TYPE_DECODE, batch);
            row = read + (n - 1) * d;
        } else {
            row = llama_get_embeddings_nextn_ith(ctx, n - 1);
        }
        memcpy(state, row, sizeof(float) * carried);
        for (int i = 0; i < count; i++) {
            if (eagle) add(batch, next, n - 1 + i, true, state, own, NULL, 0);
            else add(batch, next, predicts ? n - 1 + i : n, true, NULL, 0, state, d);
            run(dft, LLAMA_PROCESS_TYPE_DECODE, batch);
            const float * scores = llama_get_logits_ith(dft, 0);
            fwrite(scores, sizeof(float), n_vocab, out);
            next = argmax(scores, n_vocab);
            memcpy(state, llama_get_embeddings_nextn_ith(dft, 0), sizeof(float) * carried);
        }
        return;
    }
    // A block of masks behind the token.
    const llama_token mask = llama_vocab_mask(llama_model_get_vocab(draft_model));
    const bool causal = llama_model_meta_val_str(draft_model, "dflash.attention.causal", text, sizeof text) >= 0 &&
        strcmp(text, "true") == 0;
    llama_set_causal_attn(dft, causal);
    // LiLiCorr reads what was made of the last token before the block, and whole blocks only.
    const bool lattice = llama_model_meta_val_str(draft_model, "lilicorr.candidate_topk", text, sizeof text) >= 0;
    const int top_k = lattice ? atoi(text) : llama_model_dflash_selector_top_k(draft_model);
    const int size = llama_model_meta_val_str(draft_model, "dflash.block_size", text, sizeof text) >= 0 ? atoi(text) : 0;
    // DSpark may guess in the place of the last token.
    const bool chain = gguf_has(draft_path, "markov_w1.weight");
    const bool at_last = chain && (llama_model_meta_val_str(draft_model, "dflash.sample_from_anchor", text, sizeof text) < 0 ||
        strcmp(text, "true") == 0);
    if (top_k > 0 || chain) llama_set_embeddings_nextn(dft, true, false);
    for (int i = 0; i < n; i++) add(batch, -1, i, false, read + i * width, width, NULL, 0);
    run(dft, LLAMA_PROCESS_TYPE_DECODE, batch);
    float * state = NULL;
    if (lattice) {
        state = malloc(sizeof(float) * own);
        memcpy(state, llama_get_embeddings_nextn(dft) + (size_t) (n - 1) * own, sizeof(float) * own);
    }
    const int block = lattice ? size : count + !at_last;
    for (int i = 0; i < block; i++) add(batch, i == 0 ? next : mask, n + i, !lattice, NULL, 0, state, own);
    run(dft, LLAMA_PROCESS_TYPE_DECODE, batch);
    if (chain && gguf_has(draft_path, "conf_proj.weight")) {
        // How likely it finds each guess right.
        const float * sure = llama_get_embeddings_nextn(dft);
        printf("sure");
        for (int i = !at_last; i < block; i++) printf(" %.5f", sure[(size_t) i * own]);
        printf("\n");
    }
    if (top_k > 0) {
        // DFlash 2 and LiLiCorr have a row for each place: the best tokens, and what they are worth
        // after each of the best of the place before.
        const float * rows = llama_get_embeddings_nextn(dft);
        float * scores = malloc(sizeof(float) * n_vocab);
        for (int i = 1, before = 0; i <= count; i++) {
            const float * best = rows + (size_t) i * own, * worth = best + top_k + before * top_k;
            for (int token = 0; token < n_vocab; token++) scores[token] = -INFINITY;
            for (int k = 0; k < top_k; k++) scores[(int) best[k]] = worth[k];
            fwrite(scores, sizeof(float), n_vocab, out);
            before = argmax(worth, top_k);
        }
        return;
    }
    for (int i = !at_last; i < block; i++) fwrite(llama_get_logits_ith(dft, i), sizeof(float), n_vocab, out);
}

int main(int argc, char ** argv) {
    if (argc < 4) { fprintf(stderr, "usage: see the top of ref.c\n"); return 2; }
    const char * mode = argv[1];
    const char * model_path = argv[2];

    llama_log_set(quiet_log, NULL);
    const char * cpu = getenv("REF_CPU_BACKEND");
    if (!cpu) { fprintf(stderr, "set REF_CPU_BACKEND to a libggml-cpu-*.so\n"); return 2; }
    if (!ggml_backend_load(cpu)) { fprintf(stderr, "cannot load backend %s\n", cpu); return 1; }
    llama_backend_init();

    struct llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = 0;
    /* Tokenizing needs only the vocabulary, so a vocabulary file will do. */
    const int tokenize_only = strcmp(mode, "tok") == 0 || strcmp(mode, "tokraw") == 0;
    mp.vocab_only = tokenize_only;
    struct llama_model * model = llama_model_load_from_file(model_path, mp);
    if (!model) { fprintf(stderr, "cannot load model\n"); return 1; }
    const struct llama_vocab * vocab = llama_model_get_vocab(model);
    const int n_vocab = llama_vocab_n_tokens(vocab);

    if (strcmp(mode, "mem") == 0) {
        if (argc < 6) { fprintf(stderr, "mem MODEL N_CTX N_TOKENS THREADS\n"); return 2; }
        int n_ctx = atoi(argv[3]), n_tokens = atoi(argv[4]), threads = atoi(argv[5]);
        print_memory("model loaded");
        struct llama_context_params cp = llama_context_default_params();
        cp.n_ctx = n_ctx;
        cp.n_threads = threads;
        cp.n_threads_batch = threads;
        cp.no_perf = true;
        struct llama_context * ctx = llama_init_from_model(model, cp);
        if (!ctx) { fprintf(stderr, "cannot make context\n"); return 1; }
        print_memory("context ready");
        llama_token * toks = malloc(sizeof(llama_token) * (n_tokens + 1));
        for (int i = 0; i < n_tokens; i++) toks[i] = 1 + (i * 7919) % (n_vocab > 1000 ? 1000 : n_vocab - 1);
        for (int done = 0; done < n_tokens; done += 32) {
            int n = n_tokens - done < 32 ? n_tokens - done : 32;
            if (llama_decode(ctx, llama_batch_get_one(toks + done, n))) { fprintf(stderr, "decode failed\n"); return 1; }
        }
        print_memory("tokens read");
        return 0;
    }

    if (strcmp(mode, "embed") == 0) {
        if (argc < 5) { fprintf(stderr, "embed MODEL TEXTFILE OUTFILE\n"); return 2; }
        size_t len;
        char * text = read_file(argv[3], &len);
        int cap = (int) len * 4 + 16;
        llama_token * toks = malloc(sizeof(llama_token) * cap);
        int n = llama_tokenize(vocab, text, (int) len, toks, cap, true, true);
        if (n < 0) { fprintf(stderr, "tokenize failed\n"); return 1; }
        struct llama_context_params cp = llama_context_default_params();
        cp.n_ctx = n + 8;
        cp.n_batch = n + 8;
        cp.n_ubatch = n + 8;
        cp.n_threads = 4;
        cp.n_threads_batch = 4;
        cp.embeddings = true;
        cp.no_perf = true;
        /* A reranker is only ranked when asked, as llama-server's --reranking does. */
        const char * pooling = argc > 5 ? argv[5] : "own";
        if (strcmp(pooling, "mean") == 0) cp.pooling_type = LLAMA_POOLING_TYPE_MEAN;
        if (strcmp(pooling, "cls") == 0) cp.pooling_type = LLAMA_POOLING_TYPE_CLS;
        if (strcmp(pooling, "last") == 0) cp.pooling_type = LLAMA_POOLING_TYPE_LAST;
        if (strcmp(pooling, "rank") == 0) cp.pooling_type = LLAMA_POOLING_TYPE_RANK;
        struct llama_context * ctx = llama_init_from_model(model, cp);
        if (!ctx) { fprintf(stderr, "cannot make context\n"); return 1; }
        if (argc > 7 && !use_adapter(model, ctx, argv[6], argv[7])) return 1;
        /* A context without memory, as BERT's, encodes when asked to decode. T5's encoder has to
           be asked to encode: decoding, it would only look back. */
        struct llama_batch batch = llama_batch_get_one(toks, n);
        if (llama_model_has_encoder(model) ? llama_encode(ctx, batch) : llama_decode(ctx, batch)) {
            fprintf(stderr, "decode failed\n");
            return 1;
        }
        const float * embedding = llama_get_embeddings_seq(ctx, 0);
        if (!embedding) { fprintf(stderr, "no pooled output\n"); return 1; }
        int width = llama_pooling_type(ctx) == LLAMA_POOLING_TYPE_RANK
            ? (int) llama_model_n_cls_out(model) : llama_model_n_embd_out(model);
        FILE * out = fopen(argv[4], "wb");
        fwrite(embedding, sizeof(float), width, out);
        fclose(out);
        printf("tokens:");
        for (int i = 0; i < n; i++) printf(" %d", toks[i]);
        printf("\n%d values\n", width);
        return 0;
    }

    if (strcmp(mode, "states") == 0) {
        if (argc < 5) { fprintf(stderr, "states MODEL INPUT OUTFILE\n"); return 2; }
        size_t len;
        char * input = read_file(argv[3], &len);
        const char * dot = strrchr(argv[3], '.');
        const int rows = dot && strcmp(dot, ".rows") == 0;
        const int d = llama_model_n_embd(model), width = llama_model_n_embd_inp(model);
        llama_token * toks = malloc(sizeof(llama_token) * (len + 1));
        int n = rows ? (int) (len / sizeof(float) / d) : 0;
        if (!rows) for (char * word = strtok(input, " \n"); word; word = strtok(NULL, " \n")) toks[n++] = atoi(word);
        struct llama_context_params cp = llama_context_default_params();
        cp.n_ctx = cp.n_batch = cp.n_ubatch = n + 8;
        cp.n_threads = 4;
        cp.n_threads_batch = 4;
        cp.embeddings = true;
        cp.pooling_type = LLAMA_POOLING_TYPE_NONE;
        cp.no_perf = true;
        struct llama_context * ctx = llama_init_from_model(model, cp);
        if (!ctx) { fprintf(stderr, "cannot make context\n"); return 1; }
        struct llama_batch_ext * batch = llama_batch_ext_init(ctx);
        /* Some models take wider rows, with what later blocks add for images. Sound has none of it. */
        float * row = calloc(width, sizeof(float));
        for (int i = 0; i < n; i++) {
            /* Sound moves along every axis of a position alike. */
            llama_pos pos[4] = { i, i, i, i };
            if (rows) memcpy(row, (float *) input + (size_t) i * d, d * sizeof(float));
            struct llama_embd embd = { row, 1, (size_t) width };
            int at = rows ? llama_batch_ext_add_embd(batch, 0, embd) : llama_batch_ext_add_token(batch, 0, toks[i]);
            if (at < 0 || !llama_batch_ext_set_pos(batch, at, pos) || !llama_batch_ext_set_output_embd(batch, at, true)) {
                fprintf(stderr, "cannot fill the batch\n");
                return 1;
            }
        }
        if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch)) { fprintf(stderr, "decode failed\n"); return 1; }
        FILE * out = fopen(argv[4], "wb");
        for (int i = 0; i < n; i++) {
            const float * state = llama_get_embeddings_ith(ctx, i);
            if (!state) { fprintf(stderr, "no hidden states\n"); return 1; }
            fwrite(state, sizeof(float), llama_model_n_embd_out(model), out);
        }
        const float * logits = llama_get_logits_ith(ctx, -1);
        if (logits) fwrite(logits, sizeof(float), n_vocab, out);
        fclose(out);
        printf("%d positions\n", n);
        return 0;
    }

    if (strcmp(mode, "decide") == 0) {
        if (argc < 6) { fprintf(stderr, "decide MODEL IDSFILE ORDERSFILE OUTFILE\n"); return 2; }
        size_t len, orders_len;
        char * list = read_file(argv[3], &len);
        char * orders = read_file(argv[4], &orders_len);
        llama_token * toks = malloc(sizeof(llama_token) * (len + 1));
        int * order = calloc(len + 1, sizeof(int));
        int n = 0, n_orders = 0, n_options = 0;
        for (char * word = strtok(list, " \n"); word; word = strtok(NULL, " \n")) toks[n++] = atoi(word);
        for (char * word = strtok(orders, " \n"); word && n_orders < n; word = strtok(NULL, " \n")) {
            order[n_orders] = atoi(word);
            n_options += order[n_orders] == 4 && (n_orders == 0 || order[n_orders - 1] != 4);
            n_orders++;
        }
        struct llama_context_params cp = llama_context_default_params();
        cp.n_ctx = cp.n_batch = cp.n_ubatch = n + 8;
        cp.n_threads = 4;
        cp.n_threads_batch = 4;
        cp.embeddings = true;
        cp.pooling_type = LLAMA_POOLING_TYPE_NONE;
        cp.no_perf = true;
        struct llama_context * ctx = llama_init_from_model(model, cp);
        if (!ctx) { fprintf(stderr, "cannot make context\n"); return 1; }
        struct llama_batch_ext * batch = llama_batch_ext_init(ctx);
        // The number of a token's span, and whether each span is an option.
        int span = 0;
        bool * is_option = calloc(n + 2, sizeof(bool));
        for (int i = 0; i < n; i++) {
            llama_pos pos = i;
            int at = llama_batch_ext_add_token(batch, 0, toks[i]);
            bool ok = at >= 0 && llama_batch_ext_set_pos(batch, at, &pos) &&
                      llama_batch_ext_set_output_embd(batch, at, true);
            if (ok && set_decision_order) {
                ok = set_decision_order(batch, at, order[i]);
            } else if (ok && order[i] != 0) {
                bool begins = i == 0 || order[i - 1] != order[i];
                span += begins;
                is_option[span] = order[i] == 4;
                ok = set_span(batch, at, span) && (!begins || set_span_type(batch, span, order[i]));
            }
            if (!ok) {
                fprintf(stderr, "cannot fill the batch\n");
                return 1;
            }
        }
        if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch)) { fprintf(stderr, "decode failed\n"); return 1; }
        FILE * out = fopen(argv[5], "wb");
        if (set_decision_order) {
            fwrite(llama_get_embeddings(ctx), sizeof(float), n_options, out);
        }
        for (int i = 1; i <= span; i++) {
            if (is_option[i]) fwrite(span_result(ctx, i), sizeof(float), 1, out);
        }
        fclose(out);
        printf("%d tokens, %d options\n", n, n_options);
        return 0;
    }

    if (strcmp(mode, "draft") == 0) {
        if (argc < 7) { fprintf(stderr, "draft MODEL DRAFT IDSFILE OUTFILE N\n"); return 2; }
        mp.load_mtp = true;
        struct llama_model * draft_model = llama_model_load_from_file(argv[3], mp);
        if (!draft_model) { fprintf(stderr, "cannot load the draft model\n"); return 1; }
        size_t len;
        char * list = read_file(argv[4], &len);
        llama_token * toks = malloc(sizeof(llama_token) * (len + 1));
        int n = 0;
        for (char * word = strtok(list, " \n"); word; word = strtok(NULL, " \n")) toks[n++] = atoi(word);
        FILE * out = fopen(argv[5], "wb");
        draft(model, draft_model, argv[3], toks, n - 1, toks[n - 1], atoi(argv[6]), out);
        fclose(out);
        printf("%d tokens read, %s drafted\n", n - 1, argv[6]);
        return 0;
    }

    if (strcmp(mode, "ids") == 0) {
        if (argc < 5) { fprintf(stderr, "ids MODEL IDSFILE OUTFILE [LORA SCALE]\n"); return 2; }
        size_t len;
        char * list = read_file(argv[3], &len);
        llama_token * toks = malloc(sizeof(llama_token) * (len + 2));
        int n = 0;
        for (char * word = strtok(list, " \n"); word; word = strtok(NULL, " \n")) toks[n++] = atoi(word);
        struct llama_context_params cp = llama_context_default_params();
        cp.n_ctx = n + 8;
        cp.n_batch = n > 512 ? n : 512;
        cp.n_threads = 4;
        cp.n_threads_batch = 4;
        cp.no_perf = true;
        /* Some graphs of llama.cpp only run without flash attention. */
        if (getenv("REF_NO_FLASH")) cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
        struct llama_context * ctx = llama_init_from_model(model, cp);
        if (!ctx) { fprintf(stderr, "cannot make context\n"); return 1; }
        if (argc > 6 && !use_adapter(model, ctx, argv[5], argv[6])) return 1;
        if (llama_model_has_encoder(model)) {
            struct llama_batch batch = llama_batch_get_one(toks, n);
            char arch[64] = "";
            llama_model_meta_val_str(model, "general.architecture", arch, sizeof(arch));
            if (strcmp(arch, "cohere_asr_v2") == 0) {
                size_t floats = (size_t) n * llama_model_n_embd(model);
                batch.embd = malloc(sizeof(float) * floats);
                for (size_t i = 0; i < floats; i++) batch.embd[i] = (float) cos((double) i);
                batch.token = NULL;
            }
            if (llama_encode(ctx, batch)) { fprintf(stderr, "encode failed\n"); return 1; }
            memmove(toks + 1, toks, n * sizeof(llama_token));
            toks[0] = llama_model_decoder_start_token(model);
            n++;
        }
        if (llama_decode(ctx, llama_batch_get_one(toks, n))) { fprintf(stderr, "decode failed\n"); return 1; }
        FILE * out = fopen(argv[4], "wb");
        fwrite(llama_get_logits_ith(ctx, -1), sizeof(float), n_vocab, out);
        fclose(out);
        printf("%d tokens, %d logits\n", n, n_vocab);
        return 0;
    }

    size_t text_len;
    char * text = read_file(argv[3], &text_len);
    const int special = (argc > 4 && strcmp(argv[4], "special") == 0) || !tokenize_only;
    /* tokraw adds no start and end tokens, like the tokenizer test files. */
    const int add_special = strcmp(mode, "tokraw") != 0;

    int cap = (int) text_len + 16;
    llama_token * toks = malloc(sizeof(llama_token) * cap);
    int n = llama_tokenize(vocab, text, (int) text_len, toks, cap, add_special, special);
    if (n < 0) { fprintf(stderr, "tokenize failed\n"); return 1; }

    if (tokenize_only) {
        for (int i = 0; i < n; i++) printf("%d%c", toks[i], i + 1 < n ? ' ' : '\n');
        if (n == 0) printf("\n");
        return 0;
    }

    int n_gen = (strcmp(mode, "gen") == 0 && argc > 4) ? atoi(argv[4]) : 0;
    int threads = (strcmp(mode, "gen") == 0 && argc > 5) ? atoi(argv[5]) : 4;
    struct llama_context_params cp = llama_context_default_params();
    cp.n_ctx = n + n_gen + 8;
    cp.n_batch = n > 512 ? n : 512;
    cp.n_threads = threads;
    cp.n_threads_batch = threads;
    cp.no_perf = true;
    struct llama_context * ctx = llama_init_from_model(model, cp);
    if (!ctx) { fprintf(stderr, "cannot make context\n"); return 1; }

    if (llama_decode(ctx, llama_batch_get_one(toks, n))) { fprintf(stderr, "decode failed\n"); return 1; }
    const float * logits = llama_get_logits_ith(ctx, -1);

    if (strcmp(mode, "logits") == 0) {
        FILE * out = fopen(argv[4], "wb");
        fwrite(logits, sizeof(float), n_vocab, out);
        fclose(out);
        printf("prompt:");
        for (int i = 0; i < n; i++) printf(" %d", toks[i]);
        printf("\nargmax %d\n", argmax(logits, n_vocab));
        return 0;
    }

    printf("prompt:");
    for (int i = 0; i < n; i++) printf(" %d", toks[i]);
    printf("\ngenerated:");
    char piece[256];
    char * out_text = malloc(n_gen * 64 + 1);
    size_t out_len = 0;
    for (int i = 0; i < n_gen; i++) {
        llama_token next = argmax(logits, n_vocab);
        printf(" %d", next);
        if (llama_vocab_is_eog(vocab, next)) break;
        int k = llama_token_to_piece(vocab, next, piece, sizeof(piece), 0, true);
        if (k > 0) { memcpy(out_text + out_len, piece, k); out_len += k; }
        if (llama_decode(ctx, llama_batch_get_one(&next, 1))) { fprintf(stderr, "decode failed\n"); return 1; }
        logits = llama_get_logits_ith(ctx, -1);
    }
    out_text[out_len] = 0;
    printf("\ntext: %s\n", out_text);
    return 0;
}
