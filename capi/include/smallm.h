/*
 * SmaLLM C API.
 *
 * Link against libsmallm (shared or static) and include this header.
 *
 * Rules that hold for every function:
 *
 * - Objects are opaque pointers. Each is made by a _load or _new function
 *   and released by the matching _free function.
 * - A function that can fail returns NULL or a negative smallm_status.
 *   smallm_last_error() then describes the failure for the calling thread.
 * - Strings are UTF-8. Input strings end with a NUL byte unless a length is
 *   passed alongside.
 * - Passing NULL where an object is required is reported as an error.
 * - A model, an image and a sound may be used from several threads at once. A
 *   session or a sampler may be used from one thread at a time.
 *
 * The shortest complete program:
 *
 *     smallm_model *model = smallm_model_load("model.gguf");
 *     smallm_session *session = smallm_session_new(model, NULL);
 *     smallm_generate(session, "Once upon a time", NULL, print, NULL, NULL);
 *     smallm_session_free(session);
 *     smallm_model_free(model);
 *
 * where print is a smallm_text_callback that writes its text to stdout.
 */

#ifndef SMALLM_H
#define SMALLM_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* A loaded model. Sessions share it, so it may be freed while they live. */
typedef struct smallm_model smallm_model;

/* One conversation with a model: its context and its scratch memory. */
typedef struct smallm_session smallm_session;

/* A token sampler. */
typedef struct smallm_sampler smallm_sampler;

/* What a model reads of an image or a sound. */
typedef struct smallm_media smallm_media;

/* Makes embeddings, or scores documents. */
typedef struct smallm_embedder smallm_embedder;

/* Result codes. Zero is success, negative values are failures. */
typedef enum smallm_status {
    SMALLM_OK = 0,
    SMALLM_INVALID = -1,        /* An argument was null or out of range. */
    SMALLM_CONTEXT_FULL = -2,   /* The context window has no room left. */
    SMALLM_UNSUPPORTED = -3,    /* The model needs something not implemented. */
    SMALLM_BAD_FILE = -4,       /* The model file is missing or not valid. */
    SMALLM_NO_CHAT_FORMAT = -5  /* The model has no recognized chat format. */
} smallm_status;

/* Options for a new session. Zero means "choose for me" in every field. */
typedef struct smallm_session_params {
    uint32_t n_ctx;     /* Context window in tokens. Any size is accepted. */
    uint32_t n_threads; /* Threads to generate with. */
    uint32_t n_batch;   /* Prompt tokens evaluated together. 0 picks 64, or
                           128 for models with experts, and 512 on GPUs, or
                           up to 2048 on a card while no other session of the
                           model waits. */
    uint32_t device;    /* Where to compute. 0 is the CPU, and others are the
                           GPUs, from 1 on. SMALLM_DEVICE_AUTO takes the
                           graphics cards, as far as they run the model. */
    uint32_t n_threads_batch; /* Threads to read prompts with. 0 picks every
                                 physical core, or n_threads when that is set. */
    uint32_t cache_type; /* What the key/value cache keeps: 0 for 16-bit
                            floats, 1 for 32-bit floats, twice the memory,
                            2 for 8-bit integers, about half, 3 for 4-bit
                            integers, about a third. GPUs keep 16-bit
                            floats. */
    uint32_t n_gpu_layers; /* Layers that run on a GPU, counted from the
                              model's end. 0 is for as many as fit. */
} smallm_session_params;

/* A device that leaves the choice to the library. */
#define SMALLM_DEVICE_AUTO UINT32_MAX

/* Options for choosing tokens. */
typedef struct smallm_sampler_params {
    float temperature;     /* Randomness. 0 always picks the likeliest. */
    int32_t top_k;         /* Keep the k likeliest tokens. 0 keeps all. */
    float top_p;           /* Keep tokens within this probability mass. */
    float min_p;           /* Drop tokens below this share of the best. */
    float repeat_penalty;  /* Penalty on recent tokens. 1 for none. */
    int32_t repeat_last_n; /* Tokens the penalties look back. */
    uint64_t seed;         /* The same seed repeats the same choices. */
    float frequency_penalty; /* Taken off a score per recent use. 0 for none. */
    float presence_penalty;  /* Taken off the score of any recent token. */
} smallm_sampler_params;

/* Options for smallm_generate and smallm_chat. */
typedef struct smallm_generate_params {
    int32_t max_tokens;            /* Stop after this many. 0 for no limit. */
    smallm_sampler_params sampler;
    const char *const *stop;       /* Strings that end the output, or NULL. */
    size_t n_stop;                 /* Number of entries in stop. */
} smallm_generate_params;

/* Why a generation ended. */
typedef enum smallm_finish {
    SMALLM_FINISH_END = 0,      /* The model finished its answer. */
    SMALLM_FINISH_LENGTH = 1,   /* The token limit was reached. */
    SMALLM_FINISH_STOP = 2,     /* A stop string appeared. */
    SMALLM_FINISH_CONTEXT = 3,  /* The context window is full. */
    SMALLM_FINISH_CANCELED = 4 /* The callback returned false. */
} smallm_finish;

/* What a generation did. */
typedef struct smallm_stats {
    int32_t prompt_tokens;
    int32_t reused_tokens;    /* Prompt tokens already in the context. */
    int32_t generated_tokens;
    double prompt_seconds;
    double generate_seconds;
    int32_t finish;           /* A smallm_finish value. */
} smallm_stats;

/*
 * Receives each piece of generated text. The text is len bytes long and
 * is not NUL-terminated. Return false to stop the generation.
 */
typedef bool (*smallm_text_callback)(const char *text, size_t len, void *user);

/* What a piece of an answer is. */
typedef enum smallm_piece {
    SMALLM_PIECE_TEXT = 0,
    SMALLM_PIECE_REASONING = 1, /* What the model thinks before it answers. */
    /* Calls, as OpenAI's tool_calls in JSON. Where the token limit ended the
       answer in one, its arguments end there too. */
    SMALLM_PIECE_TOOL_CALLS = 2
} smallm_piece;

/*
 * Receives each piece of an answer, which is a smallm_piece value. The text
 * is len bytes long and is not NUL-terminated. Return false to stop.
 */
typedef bool (*smallm_piece_callback)(int32_t kind, const char *text,
                                      size_t len, void *user);

/* The version of the library, such as "0.1.0". */
const char *smallm_version(void);

/* How many GPUs there are that models can run on. */
size_t smallm_gpu_count(void);

/*
 * Writes the name of a GPU, counted from 1, to a buffer, as much of it as fits
 * with a zero byte after it. Returns the length of the whole name, or 0 when
 * there is no such GPU.
 */
size_t smallm_gpu_name(uint32_t number, char *buffer, size_t size);

/*
 * Has everything in this process compute on at most so many threads from now
 * on, or on as many as each session was made with if it is 0. For less heat, or
 * a supply that gets weak. Any thread may call it at any time, also while others
 * generate, and it takes effect within a token. The answers stay the same.
 *
 * On Linux and Android fewer threads take part on their own when the process
 * gets fewer cores.
 */
void smallm_limit_threads(size_t threads);

/*
 * The message of the last failure on this thread. Valid until the next
 * call into the library from the same thread.
 */
const char *smallm_last_error(void);

/* ---- Models ----------------------------------------------------------- */

/* Opens a GGUF model file. Returns NULL on failure. */
smallm_model *smallm_model_load(const char *path);

/*
 * Adds a LoRA adapter for this model, a GGUF file or a folder with the two
 * files that Hugging Face's PEFT library makes of one, to what the model
 * does. scale is how much of it, 1 being as it was trained. Several adapters
 * add up. Call it before making sessions: afterwards it fails. Returns 0, or
 * a negative status.
 */
int32_t smallm_model_load_adapter(smallm_model *model, const char *path,
                                  float scale);

/*
 * Adds a control vector, a GGUF file with a direction for each block, as
 * smallm_model_load_adapter adds an adapter.
 */
int32_t smallm_model_load_control_vector(smallm_model *model,
                                         const char *path, float scale);

/* Releases a model. Sessions made from it stay valid. */
void smallm_model_free(smallm_model *model);

/* Number of tokens in the vocabulary, or a negative status. */
int32_t smallm_model_n_vocab(const smallm_model *model);

/* The context length the model was trained with, or a negative status. */
int32_t smallm_model_n_ctx_train(const smallm_model *model);

/* Total number of weights in the model. */
uint64_t smallm_model_n_params(const smallm_model *model);

/*
 * Copies a metadata value of the model file into buf as text, for example
 * the value of "general.name". Returns the length of the value, which may
 * exceed len, or 0 when the key is missing.
 */
size_t smallm_model_meta(const smallm_model *model, const char *key, char *buf, size_t len);

/* True when the model has a chat format that smallm_chat can use. */
bool smallm_model_has_chat_format(const smallm_model *model);

/* ---- Tokens ----------------------------------------------------------- */

/*
 * Converts text to tokens. Writes up to max_tokens ids and returns how many
 * the text has. When that is more than max_tokens, call again with a
 * larger buffer. Returns a negative status on failure.
 *
 * add_special adds the beginning and end tokens the model expects.
 * parse_special turns control token text such as "<|im_end|>" into the
 * control token. Leave it off for text that comes from a user.
 */
int32_t smallm_tokenize(const smallm_model *model, const char *text, size_t text_len, int32_t *tokens,
                        size_t max_tokens, bool add_special, bool parse_special);

/*
 * Copies the bytes a token stands for into buf and returns their count,
 * which may exceed len. Control tokens are empty unless special is set.
 * The bytes of one token are not always whole UTF-8 characters.
 */
int32_t smallm_token_to_piece(const smallm_model *model, int32_t token, char *buf, size_t len, bool special);

/* True when the token ends a generation. */
bool smallm_token_is_end(const smallm_model *model, int32_t token);

/* ---- Sessions --------------------------------------------------------- */

/* Session options with every field set to "choose for me". */
smallm_session_params smallm_session_default_params(void);

/* Starts an empty conversation. params may be NULL. NULL on failure. */
smallm_session *smallm_session_new(const smallm_model *model, const smallm_session_params *params);

/*
 * Starts another conversation that shares the threads and buffers of
 * session, with the same settings. Sessions that share may be used from
 * different threads, and what they generate at the same time is computed
 * together. NULL on failure.
 */
smallm_session *smallm_session_sibling(const smallm_session *session);

/* Releases a session. */
void smallm_session_free(smallm_session *session);

/*
 * Sets how much of each LoRA adapter of the model is added to what the session
 * reads from here on. scales has count numbers, one for each adapter in the
 * order they were loaded, and 0 leaves one out. A conversation that goes on is
 * read again with them. Without this call adapters have the scales they were
 * loaded with. Returns SMALLM_OK or a negative status.
 */
int32_t smallm_session_set_adapters(smallm_session *session, const float *scales, size_t count);

/*
 * Lets the block for multi-token prediction that some models have in their
 * file, such as Qwen3.5's, guess the next tokens of the session. Guesses are
 * checked, so answers come faster and stay the same. It takes some memory.
 * Returns 1 when the model has such a block, 0 when it has none that can guess
 * here, or a negative status.
 */
int32_t smallm_session_use_predictor(smallm_session *session);

/*
 * Writes the context to a file, or replaces it with one that was saved from
 * the same model and settings. Returns SMALLM_OK or a negative status.
 *
 * A file that is there already stays as it is until the new one is whole and on
 * the drive, so a power cut leaves one or the other. The new one is written to
 * the same path with ".part" after it. A file that was damaged on the drive
 * gives a negative status when it is loaded, and leaves an empty context.
 */
int32_t smallm_session_save(const smallm_session *session, const char *path);
int32_t smallm_session_load(smallm_session *session, const char *path);

/* The context window in tokens, or a negative status. */
int32_t smallm_session_n_ctx(const smallm_session *session);

/* Number of tokens in the context, or a negative status. */
int32_t smallm_session_n_tokens(const smallm_session *session);

/* Removes every token from position n_tokens on. 0 empties the context. */
void smallm_session_truncate(smallm_session *session, size_t n_tokens);

/*
 * Appends tokens to the context and computes the logits for the token
 * after them. Returns SMALLM_OK or a negative status.
 */
int32_t smallm_eval(smallm_session *session, const int32_t *tokens, size_t n);

/*
 * The scores for the next token, one float per vocabulary entry. Valid
 * until the session is next changed.
 */
const float *smallm_logits(const smallm_session *session);

/* ---- Sampling --------------------------------------------------------- */

/* The sampling options most chats use. */
smallm_sampler_params smallm_sampler_default_params(void);

/* Creates a sampler. params may be NULL. */
smallm_sampler *smallm_sampler_new(const smallm_sampler_params *params);

/* Releases a sampler. */
void smallm_sampler_free(smallm_sampler *sampler);

/* Picks the next token from a session's logits, or a negative status. */
int32_t smallm_sample(smallm_sampler *sampler, const smallm_session *session);

/* ---- Generation ------------------------------------------------------- */

/* Generation options with no token limit and the default sampler. */
smallm_generate_params smallm_generate_default_params(void);

/*
 * Completes prompt as plain text, with no chat format. callback receives
 * each piece of output. params, callback and stats may be NULL.
 * Returns SMALLM_OK or a negative status.
 */
int32_t smallm_generate(smallm_session *session, const char *prompt, const smallm_generate_params *params,
                        smallm_text_callback callback, void *user, smallm_stats *stats);

/*
 * Answers a conversation in the model's own chat format. roles and
 * contents each hold n_messages strings. A role is "system", "user" or
 * "assistant".
 *
 * The session keeps its context between calls, so a conversation that grew
 * by one message only pays for that message. When the conversation
 * outgrows the context window, the oldest turns are left out.
 */
int32_t smallm_chat(smallm_session *session, const char *const *roles, const char *const *contents,
                    size_t n_messages, const smallm_generate_params *params, smallm_text_callback callback,
                    void *user, smallm_stats *stats);

/*
 * Answers a request in the form of OpenAI's API, as JSON text. One with
 * "messages" is a chat, and one with "prompt" a text to complete:
 *
 *     {"messages": [{"role": "user", "content": "Name three colors."}],
 *      "temperature": 0.2, "max_tokens": 100,
 *      "response_format": {"type": "json_object"}}
 *
 * It takes what the server takes: sampling settings, response_format,
 * grammar, tools, tool_choice, reasoning_effort, chat_template_kwargs and
 * the rest. What it leaves out is as the model's file recommends. Messages may
 * hold images and sounds, as image_url and input_audio parts, once the model has
 * its encoders. callback and stats may be NULL. Returns SMALLM_OK or a negative
 * status.
 */
int32_t smallm_request(smallm_session *session, const char *request, smallm_piece_callback callback,
                       void *user, smallm_stats *stats);

/* ---- Images and sounds ------------------------------------------------ */

/*
 * Opens what a model sees or hears through, llama.cpp's mmproj file for it. Any
 * thread may call it at any time, once for a model, and all of its sessions have
 * them from then on. Zero threads picks one per physical core. Returns SMALLM_OK
 * or a negative status.
 */
int32_t smallm_model_load_encoders(const smallm_model *model, const char *path, uint32_t n_threads);

/*
 * The same, with most of the work on a device, which is numbered as in
 * smallm_session_params. What the GPU cannot do, or has no room for, runs on the
 * threads.
 */
int32_t smallm_model_load_encoders_on(const smallm_model *model, const char *path, uint32_t n_threads,
                                      uint32_t device);

/* Whether the model sees images, or hears sounds, once its encoders are open. */
bool smallm_model_sees(const smallm_model *model);
bool smallm_model_hears(const smallm_model *model);

/*
 * What the model sees of width by height pixels, which are three bytes each, red,
 * green and blue, row after row from the top, as a camera gives them. This is the
 * work of the encoder. Requests may use the result as often as they like. NULL on
 * failure.
 */
smallm_media *smallm_media_new_image(const smallm_model *model, const uint8_t *pixels, uint32_t width,
                                     uint32_t height);

/* The same of count samples between -1 and 1, one channel at rate a second. */
smallm_media *smallm_media_new_sound(const smallm_model *model, const float *samples, size_t count,
                                     uint32_t rate);

/* The same of a file of len bytes in memory: a PNG or JPEG image, or a WAV sound. */
smallm_media *smallm_media_load(const smallm_model *model, const void *file, size_t len);

/*
 * How many places of a context it takes, without the few that the model expects
 * before and after it.
 */
size_t smallm_media_rows(const smallm_media *media);

/* Releases an image or a sound. */
void smallm_media_free(smallm_media *media);

/*
 * Like smallm_request, about count images and sounds that were made before:
 *
 *     {"messages": [{"role": "user", "content": "What is on <__media__>?"}]}
 *
 * Each <__media__> in the texts says where the next one goes. Those without a
 * place go before what the user said last. A second question about the same image
 * does not read it again. A request with images or sounds of its own takes no
 * others.
 */
int32_t smallm_request_media(smallm_session *session, const char *request, const smallm_media *const *media,
                             size_t count, smallm_piece_callback callback, void *user, smallm_stats *stats);

/* ---- Embeddings ------------------------------------------------------- */

/*
 * Prepares to make embeddings with a model, or to score documents with a
 * reranking one. pooling is how the output becomes one vector: "mean", "cls"
 * or "last". It is "none" for a vector of every token, and NULL for what the
 * model's file says. Zero threads picks one per physical core. NULL on
 * failure.
 */
smallm_embedder *smallm_embedder_new(const smallm_model *model, const char *pooling, uint32_t n_threads);

/*
 * The same, with the work on a device, which is numbered as in
 * smallm_session_params. What does not fit on a GPU runs on the threads.
 */
smallm_embedder *smallm_embedder_new_on(const smallm_model *model, const char *pooling, uint32_t n_threads,
                                        uint32_t device);

/* Releases an embedder. */
void smallm_embedder_free(smallm_embedder *embedder);

/*
 * Writes the embedding of text, of length one, to out and returns its number
 * of floats, or a negative status. When that is more than len, nothing is
 * written. The vectors of every token are written one after the other, as
 * they are.
 */
int32_t smallm_embed(smallm_embedder *embedder, const char *text, float *out, size_t len);

/*
 * Writes the embeddings of count texts to out, each of length one and one after the
 * other. Returns how many floats each has, or a negative status. When out, which has
 * room for len floats, is too small for all of them, nothing is written. Many short
 * texts are read together, which takes less time than one after the other. The
 * pooling "none" gives each text another number of vectors and is not for this.
 */
int32_t smallm_embed_many(smallm_embedder *embedder, const char *const *texts, size_t count, float *out,
                          size_t len);

/*
 * Writes how well document answers query to score, by a reranking model.
 * Returns SMALLM_OK or a negative status.
 */
int32_t smallm_rerank(smallm_embedder *embedder, const char *query, const char *document, float *score);

/*
 * Writes how well each of count documents answers query to scores. Short documents
 * are read together. Returns SMALLM_OK or a negative status.
 */
int32_t smallm_rerank_many(smallm_embedder *embedder, const char *query, const char *const *documents,
                           size_t count, float *scores);

#ifdef __cplusplus
}
#endif

#endif /* SMALLM_H */
