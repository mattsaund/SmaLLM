# Benchmarks

SmaLLM's speed, memory and size, measured beside llama.cpp and Ollama on the
same machines.
[PARITY.md](PARITY.md) has the rest of the measurements, area by area, and
[DEVELOPMENT.md](DEVELOPMENT.md) the single-board computers.

## Speed

Llama 3.2 1B, Q4_K_M, in tokens per second:

| Threads | Prompt: SmaLLM | llama.cpp | Ollama | Generation: SmaLLM | llama.cpp | Ollama |
|---|---|---|---|---|---|---|
| 1 | **181** | 103 | 104 | 27.1 | 27.2 | **27.6** |
| 2 | **356** | 201 | 206 | **43.2** | 40.6 | 42.4 |
| 4 | **688** | 392 | 402 | **50.4** | 47.3 | 48.6 |
| 8 | **1,251** | 745 | 743 | **53.3** | 50.0 | 51.5 |
| 2, ARM board | **53.7** | 29.2 | 43.1 | **11.6** | 10.1 | 10.8 |

Intel Core i7-14700K under Linux, every engine on the fast cores, and an
Allwinner A733's two Cortex-A76 cores. Release builds of llama.cpp b12870
(b12858 on the board) and Ollama 0.40.18 on the CPU, a 256-token prompt (128
on the board) and 64 tokens generated after it, the best of five runs (three),
the engines taking turns. With its threads tuned, llama.cpp reaches 747 and
51.4 on 8 threads.
[PARITY.md](PARITY.md) has 28 more models and formats.

On GPUs, a 512-token prompt (about 500 for Ollama) and 128 tokens generated:

| GPU | Prompt: SmaLLM | llama.cpp | Ollama | Generation: SmaLLM | llama.cpp | Ollama |
|---|---|---|---|---|---|---|
| RTX 5060 Ti | **27,316** | 19,346 | 18,816 | **372** | 338 | 324 |
| RTX 3060 | **12,352** | 11,422 | 10,659 | **294** | 266 | 255 |
| Apple M4 | **1,538** | 1,475 | 1,361 | **116** | 110 | 113 |

Vulkan and Metal, against llama.cpp b12870's CUDA build (its Vulkan build is
slower) and Metal, and Ollama 0.40.18, the best of ten runs. The two cards are
on PCIe 3.0 x1 links, which SmaLLM crosses with only the most likely tokens'
logits when the sampler needs no more. The M4's Ollama numbers are from
0.7.0.

**Guessing ahead.** Where an answer repeats its context, as in edits of code,
summaries and lists, or where a grammar leaves one way to go on, the next
tokens are guessed and evaluated together. Guesses are checked, so the
answer is the same byte for byte. Llama 3.2 1B, 8 threads, in tokens per
second:

| Task | One at a time | Guessing ahead |
|---|---|---|
| Rename a variable in 30 lines of code | 54 | **104** |
| A JSON list of five records, with a schema | 54 | **71** |
| A 250-word explanation | 53 | **57** |

`--draft-max 0` turns it off, and `--model-draft` adds a small model that
guesses.

Speech, in seconds of work for a second of sound (below 1 is faster than it
is heard):

| Model | SmaLLM | llama.cpp |
|---|---|---|
| tiny-voca | **0.006** | 0.007 |
| Pocket TTS, a cloned voice | **0.04** | 0.08 |
| Kokoro 82M | **0.14** | 0.20 |
| ZONOS3-Mini (Q8_0) | 0.24 | **0.22** |
| Chatterbox Turbo (Q8_0) | **0.43** | 0.76 |
| Qwen3-TTS 1.7B (Q4_K_M) | **0.88** | 1.12 |
| Drama 3 35B (Q3_K_M, Q4_K tower) | **1.60** | 2.01 |
| VoxCPM2 (Q8_0) | 2.12 | **1.91** |
| Fish S2 Pro (Q3_K_M) | **4.77** | 5.79 |

SmaLLM 0.8.2 and llama.cpp b12870, on the 8 performance cores of the
i7-14700K, a sentence of four to six seconds, without the time to load, the
best of three runs (two for the last four), the engines taking turns. tiny-voca
and Drama 3 are of SmaLLM 0.8.3, and tiny-voca said 76 seconds, since a sentence
takes it 0.04.

## Memory

Weights are never copied out of the model file, and nothing is allocated
before it is used. Anonymous memory (RssAnon), Llama 3.2 1B Q4_K_M:

| | Model loaded | Session, 4,096-token context | After 256 tokens |
|---|---|---|---|
| SmaLLM | **7.7 MB** | **7.9 MB** | **25 MB** |
| llama.cpp | 508 MB | 637 MB | 670 MB |

As servers, after the same request, SmaLLM holds 29 MB, llama.cpp 695 MB and
Ollama 1,041 MB. The difference grows with the weights. On gpt-oss-20b (MXFP4)
the servers hold 64 MB, 9,957 MB and 11,810 MB.

### How it works

- **Weights are read in place.** The GGUF file is memory mapped, and the
  kernels read its quantized blocks in the file's layout. llama.cpp repacks
  most weight tensors into an interleaved layout in anonymous memory at
  load, which is most of its 508 MB. SmaLLM packs a few rows into a
  cache-sized tile per prompt batch instead, the packing step of BLAS-style
  matrix multiplication (GotoBLAS, BLIS). Generation reads the file layout
  directly.
- **The key/value cache is allocated on demand**, in 256-position chunks of
  16-bit floats. llama.cpp allocates the whole context window when the
  session starts. Memory scales with the tokens in the context, not with
  the configured window. Layers that attend over a sliding window (Gemma,
  gpt-oss, LFM2) also free the chunks that fall behind it. `--cache-type q8`
  keeps 8-bit integers in 56 percent of the memory.
- **Small working set.** Scratch buffers are sized for a 64-token batch,
  or 128 for models with experts. The vocabulary is read from the mapped
  file.
  Logits are computed for the last token only.
- **Per-architecture state.** DeepSeek's latent attention caches one
  compressed row per position and layer. Mamba and RWKV keep a fixed-size
  recurrent state and one saved copy of it. Gemma 4's shared layers have no
  cache of their own.

### Use cases

- **Low-RAM boards.** RAM goes to the model's pages and to other processes.
- **Models close to RAM size, especially mixtures of experts.** A token
  reads only its routed experts. The kernel evicts the pages of cold experts
  and faults them back in when they are needed.
- **Several processes on one model.** Mapped file pages are shared through
  the page cache, so every process uses the same copy of the weights.
- **Millisecond loads.** Nothing is copied or repacked at load.

On a graphics card the weights are in its memory. A server with Llama 3.2 1B
then holds 35 MB of its own and 836 MiB of the card's, llama.cpp's CUDA build
304 MB and 1,112 MiB. On an Apple GPU the weights stay in the mapped file: 126
MB against 270.

### Trade-offs

- **Total memory still includes the model.** The figures above leave out
  file-backed pages, and full speed needs the file resident. The total for
  a server with Llama 3.2 1B is 0.80 GB for SmaLLM, 1.48 GB for llama.cpp and
  1.09 GB for Ollama, which does not map the file.
- **Under memory pressure, speed depends on storage.** The kernel evicts
  file pages and faults them back in on access. That is workable on NVMe or
  eMMC and slow on an SD card. llama.cpp's repacked copy is anonymous memory
  and can only go to swap. `--mlock` keeps the whole file resident instead,
  which costs reading all of it at load and needs a locked-memory limit
  (`ulimit -l`) as large as the file.
- **No up-front check.** A context window too large for the machine fails
  when the conversation reaches it, not when the session starts.
- **Packing on every prompt batch.** Tiles are packed per batch, not once at
  load. On x86 the kernels absorb the cost (see [Speed](#speed)). On an
  Allwinner A733's Cortex-A76 cores packing takes about 6 percent of a
  prompt's time, and Q4_0 prompts run 7 percent behind llama.cpp on the two
  fast cores ([PARITY.md](PARITY.md)). Q4_K_M prompts run 1.5 to 3.5
  times as fast there.

Measured with `smallm bench`, which prints these figures on Linux, against
llama.cpp b12870 on an Intel Core i7-14700K with a 4,096-token context.

## Size

The program (chat, server, downloader) is 3.13 to 6.79 MB depending on the
platform. The engine as a shared library is 1.98 to 2.71 MB. llama.cpp
b12858's CPU-only libraries total 8.5 MB on the same machine, and 27 MB with
the ones its server and chat need. Ollama's program is 45 MB, next to 65 MB of
CPU libraries. Both have features SmaLLM lacks, listed in
[TODO.md](TODO.md).

Release builds compile the standard library for size (`-Z build-std` with
`optimize_for_size`), which saves about 20 percent. The program around the
engine is always compiled for size. A source build with stable Rust is about
6.6 MB.
