# SmaLLM

SmaLLM is an inference engine for language models in GGUF format. Much of
its design is for low-power hardware (single-board computers, mini PCs, old
laptops), and it runs just as well on desktops and GPUs. It reads the same
model files and serves the same APIs as llama.cpp's server and Ollama, so it
works as a drop-in replacement for either. One binary of 3.80 to 7.94 MB, no
dependencies, no required configuration.

Website: https://msaunders.dev/smallm/

**Binary size, release builds:**\
6.06 MB Linux (x86_64), 4.56 MB Linux (arm64)\
6.47 MB and 4.96 MB for the same with GPUs\
4.65 MB Linux (armv7), 4.74 MB Linux (armv6), 3.80 MB Linux (riscv64)\
6.11 MB macOS (Intel), 4.88 MB macOS (Apple silicon)\
6.75 MB Windows (x86_64), 5.21 MB Windows (arm64)\
6.18 to 6.37 MB FreeBSD, OpenBSD and NetBSD (x86_64), 4.79 to 4.84 MB (arm64)\
7.46 MB DragonFly BSD, 7.94 MB illumos

**Anonymous memory, Llama 3.2 1B, 4,096-token context:**\
7.9 MB beyond the mapped model file

**Speed, Llama 3.2 1B Q4_K_M, prompt and generation in tokens per second:**\
1,251 and 53.3 on 8 cores of an Intel Core i7-14700K\
27,316 and 372 on an NVIDIA RTX 5060 Ti\
129 and 14.2 on a Raspberry Pi 5\
54.7 and 11.4 on the two Cortex-A76 cores of an Allwinner A733

Comparisons with llama.cpp and Ollama on the same hardware, the details of
each test and how the memory stays small are in
[docs/BENCHMARKS.md](docs/BENCHMARKS.md).

## Install

**Linux, macOS, illumos, Solaris, Haiku**

```sh
curl -fsSL https://raw.githubusercontent.com/mattsaund/SmaLLM/main/install.sh | sh
```

**FreeBSD, DragonFly BSD**

```sh
fetch -qo - https://raw.githubusercontent.com/mattsaund/SmaLLM/main/install.sh | sh
```

**OpenBSD, NetBSD**

```sh
ftp -Vo - https://raw.githubusercontent.com/mattsaund/SmaLLM/main/install.sh | sh
```

**Windows**

```powershell
irm https://raw.githubusercontent.com/mattsaund/SmaLLM/main/install.ps1 | iex
```

Downloads the newest [release](https://github.com/mattsaund/SmaLLM/releases)
for the machine and verifies it against the release's SHA-256 checksums.
Installs one binary to `~/.local/bin`. Linux binaries are static and run on
any distribution. A static program cannot open a GPU driver, so a machine with
a graphics card, Vulkan and glibc 2.35 gets a Linux binary that can.
`SMALLM_GPU=0` or `1` in front of `sh` decides it by hand. Where there is no
release for the machine, it builds SmaLLM from source. What is missing is
installed after a prompt: curl for model downloads, and Rust and a C compiler
for a build. [docs/PLATFORMS.md](docs/PLATFORMS.md) lists the systems and
processors, and how each is tested.

`smallm uninstall` removes the binary, downloaded models and settings.
What changed: [CHANGELOG](CHANGELOG.md).

## Use

```sh
smallm pull bartowski/SmolLM2-135M-Instruct-GGUF   # download a model, 105 MB
smallm run SmolLM2-135M                            # chat with it
smallm run SmolLM2-135M "Why is the sky blue?"     # one answer, then exit
smallm serve SmolLM2-135M                          # an OpenAI-compatible API
smallm run Qwen3-VL-2B --image photo.jpg "What is in it?"
smallm speak Kokoro-82M "Hello there."             # writes speech.wav
```

A model is a `.gguf` file, or the name of a downloaded model. Part of the
name is enough when it singles one out.

| Command | Does |
|---|---|
| `run <model> [prompt]` | Answers a prompt, or opens a chat when none is given |
| `serve [model...]` | Serves OpenAI's API (`/v1/chat/completions`, `/v1/responses`, `/v1/completions`, `/v1/embeddings`, `/v1/audio/speech`, `/v1/audio/transcriptions`, `/v1/realtime`, `/v1/models`), Anthropic's (`/v1/messages`), Ollama's (`/api/chat` and others), llama.cpp's own (`/completion`, `/infill` for code, `/tts`, `/props` and others), and `/v1/rerank`. Several models, or all that are downloaded, load when a request wants them |
| `batch <model> <requests> <results>` | Answers a file of requests. A job that was stopped, killed or lost its power goes on where it was, with the same results |
| `embed <model> [text...]` | Prints the embedding of each text, one JSON array per line |
| `rerank <model> <query> <document>...` | Scores how well each document answers the query, best first |
| `speak <model> [text]` | Says a text with a speech model, such as Kokoro or Qwen3-TTS, into a WAV file. `--voice` picks a voice, or clones one from a recording |
| `pull <user/repo>` | Downloads a model from Hugging Face, all its files, and its encoder of images or sounds when the repository has one. `user/repo:q8_0` picks a quantization |
| `list`, `rm <model>` | Lists downloaded models, deletes one |
| `info <model>` | Shows what a model is: size, layers, weight format, chat format |
| `bench <model>` | Measures speed on this machine. `--profile` shows where the time goes |
| `devices` | Lists the GPUs that models can run on |
| `convert <folder>` | Makes a GGUF file of a model as Hugging Face has them, the same file as llama.cpp's converter without Python. `convert <folder> Q4_K_M` quantizes it as well |
| `quantize <model> <type>` | Writes a model with fewer bits for each weight, such as `Q4_K_M`, with the options of `llama-quantize` and the same files |
| `imatrix <model> -f <file>` | Finds out which weights matter most by running the model over a text, for `quantize --imatrix` |
| `perplexity <model> -f <file>` | Measures how well a model predicts a text, or how many questions it answers right |
| `tokenize <model> <text>` | Shows how a model reads a text |
| `config` | Shows the settings and where they are kept. `--reset` restores the defaults |
| `uninstall` | Removes the program, its downloaded models and its settings |

`smallm <command> --help` lists the options of a command, and `man smallm`
has them all. GPUs run through Vulkan and Metal, without CUDA or another
toolkit, and `--device cpu` stays on the CPU. Images, sounds and speech go
through the model's `mmproj` file, which `smallm pull` fetches with it.
Settings live in `smallm.conf` (`smallm config`).
[docs/FEATURES.md](docs/FEATURES.md) has the rest: reasoning, JSON schemas and
grammars, LoRA adapters, the context window, and the full list of models.

## What it runs

- **Models:** 190 of the 191 architectures that llama.cpp b13642 names, GPT-J
  among them. Transformers, mixtures of experts, hybrids, Mamba, RWKV,
  diffusion, draft, embedding and reranking models.
- **Images and sounds:** all 81 kinds of encoders that llama.cpp's
  `mmproj` files have for them, and Gemma 3n's encoder of sounds. PNG, JPEG and WAV
  are read without a library.
- **Speech:** Kokoro, tiny-voca, Pocket TTS, Phonon, Qwen3-TTS, VoxCPM2,
  ZONOS3, Chatterbox Turbo, Fish S2 Pro, Drama 3, Reverb, LFM3-Omni, Soprano
  and OuteTTS. YuE2 and MiniMax Music 3 sing, and Hibiki says in English what
  it hears in French.
- **Weights:** 31 formats, F32 down to the 1-bit Q1_0, bit-exact with ggml and
  read in place from the mapped file.
- **Tokenizers:** SentencePiece, byte-level BPE (71 families), WordPiece,
  Unigram and RWKV's.
- **Platforms:** Linux, macOS, Windows, FreeBSD, OpenBSD, NetBSD, DragonFly
  BSD, illumos, Solaris and Haiku ([docs/PLATFORMS.md](docs/PLATFORMS.md)).
  AVX2, NEON and RISC-V vector kernels, portable code elsewhere, GPUs through
  Vulkan and Metal.
- **APIs:** OpenAI's, Anthropic's and Ollama's, with tool calls and JSON
  schemas.

Tested against llama.cpp's output on 60 models.
[docs/FEATURES.md](docs/FEATURES.md) lists every model by name.

## Use it from your code

SmaLLM is a library first. The program is one user of it.

**Rust**

```rust
use std::sync::Arc;
use smallm::{generate, Model, Session, SessionConfig};

let model = Arc::new(Model::load("model.gguf")?);
let mut session = Session::new(model, SessionConfig::default())?;
let options = generate::Options { max_tokens: 64, ..Default::default() };
generate::run(&mut session, "Once upon a time", &options, |piece| {
    print!("{piece}");
    true
})?;
```

**C, and every language that can call C**

```c
#include "smallm.h"

smallm_model *model = smallm_model_load("model.gguf");
smallm_session *session = smallm_session_new(model, NULL);
smallm_generate(session, "Once upon a time", NULL, print, NULL, NULL);
```

**Python**

```python
import smallm

model = smallm.Model("model.gguf")
session = model.session()
print(session.chat([{"role": "user", "content": "Hello!"}]))
```

JSON schemas, tools, reasoning and every sampling setting go through
`session.request` (`smallm_request` in C), which takes what the server takes.

**Anything that speaks HTTP**

```sh
smallm serve model.gguf
curl http://127.0.0.1:8080/v1/chat/completions \
  -d '{"messages": [{"role": "user", "content": "Hello!"}]}'
```

Each release has the library for Linux, macOS and Windows, shared and
static, with the header and the Python binding.
[capi/README.md](capi/README.md) covers the C API, and
[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) how the engine works.

## Status

Version 0.8.4. [docs/TODO.md](docs/TODO.md) lists what is done and what is
left, and [docs/PARITY.md](docs/PARITY.md) compares SmaLLM with llama.cpp
and Ollama area by area, with measurements.

## Build from source

Rust 1.85 or newer, and nothing else.

```sh
git clone https://github.com/mattsaund/SmaLLM
cd SmaLLM
cargo build --release                  # target/release/smallm
cargo build --release -p smallm-capi   # the C library, beside it
cargo test --workspace
```

The smaller build that the releases use needs a nightly compiler.
`.github/workflows/release.yml` has the exact flags.

## License and credits

Created by Matthew Saunders, https://msaunders.dev

MIT. See [LICENSE](LICENSE). SmaLLM has no dependencies, so nothing else is
compiled in. The GGUF format and the layouts of the quantized weights come
from [llama.cpp](https://github.com/ggml-org/llama.cpp) (MIT), whose output
is the reference this engine is tested against. The character tables in
`src/tokenizer/unicode_tables.rs` are derived from the Unicode Character
Database.
