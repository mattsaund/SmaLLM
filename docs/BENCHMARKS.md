# Benchmarks

SmaLLM's speed, memory and size, measured beside llama.cpp and Ollama on the
same machines.
[PARITY.md](PARITY.md) has the rest of the measurements, area by area, and
[DEVELOPMENT.md](DEVELOPMENT.md) the single-board computers.

## Speed

Llama 3.2 1B, Q4_K_M, in tokens per second:

| Threads | Prompt: SmaLLM | llama.cpp | Ollama | Generation: SmaLLM | llama.cpp | Ollama |
|---|---|---|---|---|---|---|
| 1 | **185** | 103 | 103 | **26.3** | **26.3** | 26.2 |
| 2 | **358** | 200 | 204 | **42.7** | 40.0 | 40.8 |
| 4 | **687** | 386 | 393 | **53.8** | 47.2 | 48.8 |
| 8 | **1,241** | 730 | 734 | **56.0** | 51.2 | 53.3 |
| 4, Raspberry Pi 5 | **131** | 77.2 | 98.2 | **14.9** | 13.7 | 13.7 |
| 2, Allwinner A733 | **55.7** | 29.5 | 42.9 | **11.5** | 10.1 | 10.8 |

Intel Core i7-14700K under Linux, every engine on the fast cores, a Raspberry Pi
5's four Cortex-A76 cores and an Allwinner A733's two. SmaLLM 0.8.5 on
2027-01-02, and release builds of llama.cpp b12870 and Ollama 0.40.18 on the CPU
(b13642 and 0.40.26 on the boards). A 256-token prompt (128 on the boards) and 64
tokens generated after it, the best of five runs (three), the engines taking
turns. With its threads tuned, llama.cpp reaches 731 and 52.8 on 8 threads.
[PARITY.md](PARITY.md) has 28 more models and formats.

On GPUs, a 512-token prompt (about 500 for Ollama) and 128 tokens generated:

| GPU | Prompt: SmaLLM | llama.cpp | Ollama | Generation: SmaLLM | llama.cpp | Ollama |
|---|---|---|---|---|---|---|
| RTX 4070 | **30,612** | 27,692 | 26,412 | **461** | 453 | 422 |
| RTX 5060 Ti | **27,316** | 19,346 | 18,816 | **372** | 338 | 324 |
| RTX 3060 | **12,352** | 11,422 | 10,659 | **294** | 266 | 255 |
| Apple M4 | **1,538** | 1,475 | 1,361 | **116** | 110 | 113 |

Vulkan and Metal, against llama.cpp b12870's CUDA build (its Vulkan build is
slower) and Metal, and Ollama 0.40.18, the best of ten runs. The RTX 4070 ran
SmaLLM 0.8.5 and drew the desktop at the same time. The other GPUs ran 0.7.8. The
RTX 5060 Ti and RTX 3060 are on PCIe 3.0 x1 links, which SmaLLM crosses with only
the most likely tokens' logits when the sampler needs no more. The M4's Ollama
numbers are from 0.7.0.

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
guesses. Models with a block for multi-token prediction guess with that as well.

Speech, in seconds of work for a second of sound (below 1 is faster than it
is heard):

| Model | SmaLLM | llama.cpp |
|---|---|---|
| tiny-voca | **0.005** | 0.009 |
| Pocket TTS, a cloned voice | **0.05** | 0.08 |
| Kokoro 82M | **0.11** | 0.17 |
| ZONOS3-Mini (Q8_0) | **0.18** | 0.20 |
| Chatterbox Turbo (Q8_0) | **0.54** | 0.66 |
| Qwen3-TTS 1.7B (Q4_K_M) | **0.75** | 0.99 |
| VoxCPM2 (Q8_0) | **1.35** | 1.72 |
| Drama 3 35B (Q3_K_M, Q4_K tower) | **1.74** | 2.13 |
| Fish S2 Pro (Q3_K_M) | **5.03** | 5.45 |
| YuE2 3B (Q8_0), a song without a score | **6.8** | 8.9 |

SmaLLM 0.8.4 and llama.cpp b12870, on the 8 performance cores of the
i7-14700K, a sentence of four to six seconds, without the time to load, the
best of three or four runs, the engines taking turns. tiny-voca said 76
seconds, since a sentence takes it 0.03, and YuE2 sang ten.

Images and sounds, in milliseconds until the encoder has read one:

| Encoder | Reads a | SmaLLM | llama.cpp |
|---|---|---|---|
| LFM2.5-Audio 1.5B (Q8_0) | sound | **60** | 82 |
| Qwen3-ASR 0.6B (Q8_0) | sound | **138** | 240 |
| Gemma 4 E2B (Q8_0) | sound | **207** | 250 |
| Granite Speech 4.1 2B (F16) | sound | **604** | 1,077 |
| Voxtral Mini 3B (Q8_0) | sound | **2,460** | 3,497 |
| Ultravox 0.5 1B (F16) | sound | **2,526** | 4,713 |
| LFM2-VL 450M (Q8_0) | photo | **268** | 282 |
| Janus Pro 1B (Q8_0) | photo | **481** | 525 |
| Gemma 4 E2B (Q8_0) | photo | **507** | 860 |
| Gemma 3n E2B (F16) | photo | **1,412** | 4,169 |
| LightOnOCR 2 1B (Q8_0) | photo | **1,677** | 2,970 |
| MiniCPM-V 4.6 (Q8_0) | photo | **1,867** | 1,940 |
| PaddleOCR-VL 1.8 (BF16) | photo | **2,057** | 3,114 |
| InternVL3 1B (Q8_0) | photo | **3,807** | 5,300 |
| dots.ocr (Q8_0) | photo | **4,349** | 5,864 |
| MiniCPM-V 4 (F16) | photo | **5,651** | 6,158 |

SmaLLM 0.8.4 and llama.cpp b12870, on the same 8 cores, with a photo of
640 by 488 pixels or 11 seconds of speech, the best of four runs, the engines
taking turns. llama.cpp rounds what an encoder's 8-bit weights meet to 8 bits,
and SmaLLM keeps it in floats ([why](ARCHITECTURE.md#seeing)).

## Memory

Weights are never copied out of the model file, and nothing is allocated
before it is used. Anonymous memory (RssAnon), Llama 3.2 1B Q4_K_M:

| | Model loaded | Session, 4,096-token context | After 256 tokens |
|---|---|---|---|
| SmaLLM | **7.7 MB** | **8.0 MB** | **26 MB** |
| llama.cpp | 508 MB | 637 MB | 670 MB |

As servers, after the same request, SmaLLM holds 31 MB, llama.cpp 695 MB and
Ollama 1,041 MB. The difference grows with the weights. On gpt-oss-20b (MXFP4)
the servers hold 65 MB, 9,957 MB and 11,810 MB.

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
  keeps 8-bit integers in 56 percent of the memory, and `q4` 4-bit integers in
  29 percent when the context is long.
- **Small working set.** Scratch buffers are sized for a 64-token batch,
  or 128 for models with experts, and for twice that on more than 8 threads.
  The vocabulary is read from the mapped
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

On a graphics card the weights are in its memory. On an RTX 4070, a server of
0.8.5 with Llama 3.2 1B holds 106 MB of its own and 929 MiB of the card's after
one answer, llama.cpp's CUDA build 282 MB and 1,144 MiB. On an Apple GPU the
weights stay in the mapped file: 126 MB against 270.

On Linux, 0.8.5 comes to hold about 300 MB there after many answers. NVIDIA's
driver compiles shaders on several threads, and leaves pieces behind in the pool
of memory that glibc gives each of them. Later versions have one pool for all
threads beside a card: 79 MB after one answer and 90 after many.
`MALLOC_ARENA_MAX=1` in the environment does the same for 0.8.5, and for other
programs that use the library.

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

The program (chat, server, downloader) is 4.87 to 10.48 MB depending on the
platform. The engine as a shared library is 3.75 to 5.22 MB. llama.cpp
b13642's CPU-only libraries total 8.9 MB on the same machine, and 29 MB with
the ones its server and chat need. Ollama's program is 45 MB, next to 65 MB of
CPU libraries. Both have features SmaLLM lacks, listed in
[TODO.md](TODO.md).

Release builds compile the standard library for size (`-Z build-std` with
`optimize_for_size`), which saves about 20 percent. The program around the
engine is always compiled for size. A source build with stable Rust is about
10 MB.
