# Parity with llama.cpp and Ollama

Where SmaLLM stands against the engines it is measured against, area by
area. This page tracks the work toward parity, and [TODO.md](TODO.md) turns
its gaps into a list. Update it when a gap closes, and when the competitors
move.

State as of SmaLLM 0.5.0 (2026-11-30).

- **llama.cpp:** counted from the source of b11846, and of b12711 where that
  is named (see "Keeping this page current" below).
- **Ollama:** from what is known of its features, not checked against its
  source. Treat that column as approximate.

## Measured

x86 CPU, Intel Core i7-14700K, 8 threads, llama.cpp b11846 with its
`alderlake` backend, engines taking turns, best of two runs.

| | SmaLLM | llama.cpp | Ollama |
|---|---|---|---|
| Binary size | 1.08 to 1.74 MB, no dependencies | 8.3 MB of CPU libraries, 23.6 MB with its server (b12711) | Much larger, bundles GPU runtimes |
| Anonymous memory, Llama 3.2 1B, 4K context | 24 MB | 636 MB | Not measured (built on llama.cpp) |
| Anonymous memory, gpt-oss-20b | 59 MB | 9,966 MB | Not measured |
| Generation speed | Faster on 15 of 15 models, by 8 to 64% | 5% faster on one thread (Llama 3.2 1B) | Not measured |
| Prompt speed | Faster on 14 of 15, by 15 to 113%, RWKV-7 0.97x | | Not measured |
| Four clients at once, Llama 3.2 1B | 132 tokens per second together | 126 (b12711) | Not measured |
| ARM speed (A733, see below) | Q4_K_M prompts 1.8x as fast, generation 9% ahead. Q4_0 prompts 9% behind on 2 cores, ahead on all 8, generation 1% ahead | Mature NEON, i8mm and SVE kernels | llama.cpp's |

Speed by model, tokens per second, 256-token prompt, 64 generated:

| Model | Prompt: SmaLLM | Prompt: llama.cpp | Generation: SmaLLM | Generation: llama.cpp |
|---|---|---|---|---|
| Llama 3.2 1B | 814 | 658 | 51.4 | 45.0 |
| Qwen3 0.6B | 1581 | 1221 | 98.9 | 74.4 |
| Gemma 2 2B | 368 | 296 | 23.2 | 20.8 |
| Phi-4-mini 3.8B | 252 | 193 | 16.6 | 15.3 |
| gpt-oss-20b (MXFP4) | 187 | 103 | 15.9 | 14.3 |
| DeepSeek-Coder-V2-Lite | 189 | 162 | 24.5 | 21.2 |
| Granite 4.0 H 1B | 474 | 406 | 39.2 | 32.7 |
| Mamba 2.8B | 214 | 141 | 24.3 | 20.3 |
| RWKV-7 1.5B | 423 | 435 | 43.8 | 33.5 |
| Inkling 2 Mini (UD-Q2_K_XL) | 43.7 | 38.1 | 6.6 | 5.8 |

The architectures added in 0.5.0, against llama.cpp b12711:

| Model | Prompt: SmaLLM | Prompt: llama.cpp | Generation: SmaLLM | Generation: llama.cpp |
|---|---|---|---|---|
| Qwen3.5 0.8B | 988 | 622 | 49 | 35 |
| Falcon-H1 0.5B | 1025 | 673 | 79 | 50 |
| OLMo 2 1B | 610 | 367 | 34.5 | 27 |
| Pythia 160M | 4953 | 3712 | 318 | 194 |
| Gemma 3n E2B | 386 | 181 | 23 | 18 |

Inkling 2 Mini is newer than b11846, so it was measured against llama.cpp
b12711, while the desktop was in use (load 6 to 8). SmaLLM reads prompts 64
tokens at a time, and 128 for the models with experts (gpt-oss, DeepSeek
and Inkling). At 32 tokens, as in 0.3.0, gpt-oss and DeepSeek read prompts
at 130 and 132 tokens per second.

Anonymous memory (RssAnon) with a 4,096-token context and 256 tokens read:

| Model | SmaLLM | llama.cpp |
|---|---|---|
| Llama 3.2 1B | 24 MB | 658 MB |
| Qwen3 0.6B | 41 MB | 723 MB |
| Gemma 2 2B | 43 MB | 1,403 MB |
| Phi-4-mini 3.8B | 51 MB | 1,831 MB |
| gpt-oss-20b | 59 MB | 9,966 MB |
| DeepSeek-Coder-V2-Lite | 72 MB | 6,699 MB |
| Granite 4.0 H 1B | 134 MB | 787 MB |
| Mamba 2.8B | 92 MB | 1,450 MB |
| RWKV-7 1.5B | 43 MB | 723 MB |
| Inkling 2 Mini (UD-Q2_K_XL) | 154 MB | 1,450 MB |

These figures leave out the mapped model file, which both engines need in
memory at full speed. The README's Memory section has the trade-offs. The
larger prompt batches cost 2 to 6 MB of scratch memory on the dense models,
and 26 MB (gpt-oss) and 44 MB (DeepSeek) on the expert models.

## Measured on ARM

Allwinner A733 (2 Cortex-A76, 6 Cortex-A55, dot product, no i8mm, 12 GB),
prompt and generation on the two A76 cores, 2 threads, tokens per second,
against llama.cpp b12711 (its prebuilt `ubuntu-arm64` build). A 128-token
prompt and 64 generated tokens, the engines alternating, each run started at
the same temperature, best of three. [DEVELOPMENT.md](DEVELOPMENT.md) has
the details.

| Model (format) | Prompt: SmaLLM | Prompt: llama.cpp | Generation: SmaLLM | Generation: llama.cpp |
|---|---|---|---|---|
| LFM3-1.7B (Q4_0) | 40.6 | 44.6 | 8.8 | 8.7 |
| Nemotron 3.5 Bolt E4B (Q4_K_M) | 15.0 | 8.5 | 2.9 | 2.7 |

Generation on this board is limited by memory, which reads 9.9 GB/s with
one core or two. LFM3 reads 1.07 GB per token, so about 9.2 tokens per
second is the most an engine gets here.

With prompts on all 8 cores, its default, SmaLLM reads them at 50.3 (LFM3)
and 19.1 (Nemotron) tokens per second. llama.cpp got slower when the A55s
joined. Anonymous memory after the prompt: SmaLLM 26 MB (LFM3) and 38 MB
(Nemotron), llama.cpp 1.3 GB and 6.8 GB.

## Hardware

| | SmaLLM | llama.cpp | Ollama |
|---|---|---|---|
| x86 CPU | AVX2, AVX-VNNI, AVX-512 VNNI at 256 bits | AVX2, AVX-512, AMX and more | Yes (llama.cpp) |
| ARM64 CPU | NEON, dot product | NEON, dot product, i8mm, SVE, KleidiAI | Yes (llama.cpp) |
| ARMv7, RISC-V | Portable code | Vector kernels for RISC-V | No builds |
| GPU | None | CUDA, HIP, Metal, Vulkan, SYCL, OpenCL, MUSA, WebGPU | CUDA, ROCm, Metal, Vulkan |
| NPU | None | Hexagon, OpenVINO, CANN | None |
| Split across machines | No | Yes (RPC) | No |
| CPU affinity option | Yes (`--cpus`, Linux and Android) | Yes | No |
| Locking weights in memory | Yes (`--mlock`, Unix) | Yes (`--mlock`) | Yes |

## Models and formats

| | SmaLLM | llama.cpp | Ollama |
|---|---|---|---|
| Architectures | 89 decoders and 5 encoders | 190 names in b12711, including vision, audio and TTS | Most popular families |
| Missing from SmaLLM | DeepSeek V3.2 and V4, Kimi Linear, MiniMax M3, GLM-5, Step 3.5, SmallThinker, Bloom, MPT, T5, RWKV's distillations of Qwen and more | Has them | Has some |
| Image and audio input | No | Yes | Images |
| Weight formats | 28: every common one, NVFP4, Q1_0 and Q2_0 included, bit-exact with ggml | Same, plus F8_E4M3 | Same as llama.cpp |
| Models in several files | Yes, downloaded and loaded | Yes | Yes |
| Tokenizers | SentencePiece, BPE (71 families), WordPiece, Unigram, RWKV | Same, plus PLaMo 2 | Same |
| Embeddings | BERT, nomic-bert, ModernBERT, EuroBERT, NeoBERT, EmbeddingGemma, Qwen3-Embedding, and any decoder with a chosen pooling | The same, and Jina's | Yes |
| Reranking | Yes | Yes | No |

## Generation

| | SmaLLM | llama.cpp | Ollama |
|---|---|---|---|
| Chat formats | Jinja engine that runs the model's template, and 16 built in | Jinja engine, and 54 built in | Go templates per model |
| Samplers | Temperature, top-k, top-p, min-p, typical, top-n-sigma, XTC, dynamic temperature, Mirostat, DRY, adaptive-p, penalties, logit bias, in any order | The same | Most of llama.cpp's |
| Grammar and JSON schema | GBNF (no token literals) and JSON schema | GBNF and JSON schema | JSON schema |
| Tool calls | Yes, syntax learned from the model's template | Yes | Yes |
| Reasoning kept separate | Yes | Yes | Yes |
| Speculative decoding | Lookup (on by default), grammar, draft model | Draft model, EAGLE3, lookup | No |
| LoRA, control vectors | Yes | Yes | LoRA |
| Key/value cache | 32- or 16-bit floats or 8-bit integers, allocated on demand | Down to 4-bit, reserved up front | 16, 8 or 4 bits |
| Save and restore a session | Yes | Yes | No |
| Full context | Keeps the start or slides, keys rotated | Context shift | Truncation or shift |
| Token probabilities | Yes, and scoring a prompt (`echo`) | Yes | Yes |
| Sampling defaults from the model file | Yes | Yes | Own model parameters |
| Thinking switch | Qwen3, LFM3, SmolLM3, RWKV-7 G1, Gemma 4, gpt-oss, Inkling 2 | Yes | Yes |

## Server and tools

| | SmaLLM | llama.cpp | Ollama |
|---|---|---|---|
| OpenAI chat and completions, streaming | Yes | Yes | Yes |
| Other APIs | Embeddings, rerank, Anthropic Messages, Ollama | Plus OpenAI Responses, infill, transcription, TTS, without Ollama's | Its own, Anthropic Messages |
| Parallel requests | Yes, in shared batches (`--parallel`, 4 by default) | Yes (slots, continuous batching) | Yes |
| Several models, loaded on demand | Yes (`smallm serve a.gguf b.gguf`, or all that are downloaded) | Yes | Yes |
| Web UI, metrics | Metrics (`/metrics`) | Both | Desktop app |
| Model download | Hugging Face, checksummed | Hugging Face | Own registry and Hugging Face |
| Convert and quantize | No | Yes, with importance matrices | Quantize on create |
| Perplexity and evaluation | Perplexity | Perplexity, HellaSwag and more | No |
| Benchmark | `bench`, with a per-stage profile | `llama-bench` | Timings only |
| C API | Yes | Yes | No, HTTP only |
| Bindings | Python | Many, mostly community | HTTP clients |

## Summary

**Ahead:** memory (6 to 170 times less anonymous memory), size (a fifth
of llama.cpp's libraries, a fifteenth with its server), and CPU speed on x86, with one client and
with several.

**At parity:** CPU inference for the most-used model families, every
common weight format, tokenizers, chat templates, tools, grammars and JSON
schemas, samplers, speculative decoding, LoRA and control vectors, the OpenAI,
Anthropic and Ollama APIs, requests at the same time, several models in one
server, embeddings and reranking, reasoning output, and full-context
handling.

**Behind, ordered by how much each blocks users:**

1. No GPU or NPU backend. It decides speed on any machine with a GPU.
2. No image or audio input. About half of llama.cpp's architectures, with
   the widely used ones among them.
3. Converting and quantizing models.

**On ARM** (one board so far, the A733): memory is as far ahead as on x86.
On Q4_K_M SmaLLM reads prompts 1.8 times as fast as llama.cpp and generates
9 percent faster. On Q4_0, llama.cpp's current release reads prompts 10
percent faster on the two fast cores (it was 3.5 times as fast before the
NEON work), while SmaLLM is ahead with all 8 cores, its default. Both
generate at the board's memory limit, SmaLLM 1 percent ahead. Q4_0 prompts on
the fast cores are the largest gap left on the target hardware. See
[DEVELOPMENT.md](DEVELOPMENT.md).

## Keeping this page current

- **SmaLLM:** tick [TODO.md](TODO.md) and change this page in the same
  commit when a gap closes.
- **Speed and memory:** `smallm bench <model> -p 256 -n 64 -r 1 -t 8`
  against `ref bench <model> 256 64 8`, and
  `smallm bench <model> -c 4096 -p 240 -n 16 -r 1 -t 4` against
  `ref mem <model> 4096 256 4`, the engines taking turns.
  [tools/reference/README.md](../tools/reference/README.md) builds `ref`.
- **llama.cpp:** count from its source when updating the reference version:

  ```sh
  sed -n '/LLM_ARCH_NAMES = {/,/^};/p' src/llama-arch.cpp | grep -c '{ LLM_ARCH_'
  sed -n '/LLM_CHAT_TEMPLATES = {/,/^};/p' src/llama-chat.cpp | grep -c '{ "'
  ls -d ggml/src/ggml-*/                     # backends
  grep -o 'llama_sampler_init_[a-z0-9_]*' include/llama.h | sort -u
  ```

- **Ollama:** check its release notes. Mark anything unconfirmed as
  approximate.
