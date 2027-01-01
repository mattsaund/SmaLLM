# The SmaLLM library

The engine as a library that any language can call. It comes in two forms
with the same functions:

| File | Use it when |
|---|---|
| `libsmallm.so`, `libsmallm.dylib`, `smallm.dll` | The program loads the engine at run time. This is what bindings in other languages use. |
| `libsmallm.a`, `smallm.lib` | The engine is linked into the program, which then ships as one file. |

[include/smallm.h](include/smallm.h) declares every function and documents
it. This page shows how the pieces fit.

## Get it

Each [release](https://github.com/mattsaund/SmaLLM/releases) has a
`libsmallm-<target>` package for Linux, macOS and Windows, on x86-64 and
ARM64. Or build it:

```sh
cargo build --release -p smallm-capi
```

The libraries land in `target/release`. The shared library is 2 to 3 MB
and depends on nothing but the system's C library.

## From C

```c
#include <stdio.h>
#include "smallm.h"

static bool print(const char *text, size_t len, void *user) {
    (void)user;
    fwrite(text, 1, len, stdout);
    return true;
}

int main(void) {
    smallm_model *model = smallm_model_load("model.gguf");
    if (!model) {
        fprintf(stderr, "%s\n", smallm_last_error());
        return 1;
    }
    smallm_session *session = smallm_session_new(model, NULL);

    const char *roles[] = {"user"};
    const char *contents[] = {"Why is the sky blue?"};
    smallm_chat(session, roles, contents, 1, NULL, print, NULL, NULL);

    smallm_session_free(session);
    smallm_model_free(model);
    return 0;
}
```

```sh
cc chat.c -Iinclude -Llib -lsmallm -o chat
```

[examples/chat.c](examples/chat.c) is a complete chat program that keeps a
conversation going.

## From Python

[smallm.py](../bindings/python/smallm.py) is one file with no requirements
beyond Python itself. Put it next to your program with the shared library,
or set `SMALLM_LIB` to the library's path.

```python
import smallm

model = smallm.Model("model.gguf")
session = model.session()

messages = [{"role": "user", "content": "Why is the sky blue?"}]
answer = session.chat(messages, on_text=lambda piece: print(piece, end="", flush=True))

messages += [{"role": "assistant", "content": answer}, {"role": "user", "content": "And at sunset?"}]
session.chat(messages, on_text=lambda piece: print(piece, end="", flush=True))
```

The second call only reads the new messages. The session still holds the
first exchange.

`session.request` takes everything else, in the form of OpenAI's API:

```python
reply = session.request(
    messages=[{"role": "user", "content": "Two colors, please."}],
    response_format={"type": "json_schema", "json_schema": {"schema": {
        "type": "array", "items": {"type": "string"}, "maxItems": 2}}},
    temperature=0.2,
)
print(reply["text"])
```

Images and sounds are files, or pixels and samples in memory:

```python
model.load_encoders("mmproj-model.gguf")
frame = model.image(pixels, width=640, height=480)   # or model.media("photo.jpg")
reply = session.request(messages=[{"role": "user", "content": "Is the pad free?"}], media=[frame])
```

## From any other language

Everything a binding needs is in the header: opaque pointers, plain structs
of numbers, NUL-terminated UTF-8 strings and two callback types. The Python
binding is about 600 lines and is a fair model for one in another language.

## The parts

| Object | Made by | Holds |
|---|---|---|
| `smallm_model` | `smallm_model_load` | The model file, mapped into memory. Shared by its sessions. |
| `smallm_session` | `smallm_session_new` | One conversation: the context, its cache and the threads. |
| `smallm_sampler` | `smallm_sampler_new` | The state of a random token choice. Only for the low-level loop. |
| `smallm_embedder` | `smallm_embedder_new`, `_new_on` | What makes embeddings or scores documents. |
| `smallm_media` | `smallm_media_new_image`, `_new_sound`, `smallm_media_load` | What a model reads of an image or a sound. |

There are three ways to run a model.

**The short way.** `smallm_generate` completes a text, and `smallm_chat`
answers a conversation in the model's own chat format. Both stream the
output to a callback and fill in a `smallm_stats`.

**Requests.** `smallm_request` takes a request as JSON, in the form of
OpenAI's API. That is where grammars, JSON schemas, tools, reasoning and
every sampling setting are. The pieces of the answer say whether they are
text, reasoning or tool calls.

**Images and sounds.** A model sees and hears through its encoders, an `mmproj`
file that `smallm_model_load_encoders` opens. Then requests may hold images and
sounds as the server takes them. A program that has pixels or samples in memory
gives them to `smallm_media_new_image` or `smallm_media_new_sound`, and asks about
them with `smallm_request_media`. `smallm_model_load_encoders_on` has a GPU do most
of the work:

```c
smallm_model_load_encoders(model, "mmproj-model.gguf", 0);
smallm_media *frame = smallm_media_new_image(model, pixels, 640, 480);
smallm_request_media(session, "{\"messages\": [{\"role\": \"user\", \"content\": \"Is the pad free?\"}]}",
                     (const smallm_media *const[]){frame}, 1, print, NULL, NULL);
smallm_media_free(frame);
```

**Embeddings.** `smallm_embed` makes one vector of a text, and `smallm_rerank` says how
well a document answers a query. `smallm_embed_many` and `smallm_rerank_many` take many
texts in one call and read the short ones together, which takes less time than one after
the other. `smallm_embedder_new_on` has a GPU do the work:

```c
smallm_embedder *embedder = smallm_embedder_new_on(model, NULL, 0, SMALLM_DEVICE_AUTO);
const char *texts[] = {"The engine is hot.", "It rains.", "The motor overheats."};
float vectors[3 * 384];
int32_t width = smallm_embed_many(embedder, texts, 3, vectors, 3 * 384);
```

**The low-level loop.** `smallm_tokenize`, `smallm_eval`, `smallm_logits`,
`smallm_sample` and `smallm_token_to_piece` are the steps the short way is
made of. Use them to drive generation yourself.

## Rules

- **Errors.** A function that can fail returns `NULL` or a negative
  `smallm_status`. `smallm_last_error()` then has the reason, for the
  calling thread.
- **Threads.** A model can be used from several threads at once. A session
  or a sampler belongs to one thread at a time. A session runs its own
  worker threads, so one session already uses every core it is given. For
  several conversations at once, make the others with
  `smallm_session_sibling`: they share those threads, and what they generate
  at the same time is computed together. `smallm_limit_threads` has everything
  run on fewer threads, for less heat or power. It may be called at any time.
- **Speed.** Generation guesses what is likely to follow from what the context
  holds already, and checks it. Some models can guess more, such as Qwen3.5 in
  files with its block for multi-token prediction. `smallm_session_use_predictor`
  turns that on. The answers are the same either way.
- **Memory.** Whatever a `_load` or `_new` function returns is released by
  its `_free` function. A model may be freed while its sessions live.
  Strings and buffers you pass in are only read during the call.
- **Text.** Strings are UTF-8. The callback's text is not NUL-terminated.
  Use its length.
- **Devices.** `smallm_session_params.device` selects where to compute. 0 is
  the CPU, 1 and up are the GPUs that `smallm_gpu_count` counts and
  `smallm_gpu_name` names, and `SMALLM_DEVICE_AUTO` takes the graphics cards as
  far as they run the model. `n_gpu_layers` limits the layers that run there.
- **Stability.** Until version 1.0 the functions may change between
  versions. `smallm_version()` says which one is loaded.
