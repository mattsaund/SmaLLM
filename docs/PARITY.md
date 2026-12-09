# Parity with llama.cpp and Ollama

Where SmaLLM stands against the engines it is measured against, area by
area. This page tracks the work toward parity, and [TODO.md](TODO.md) turns
its gaps into a list. Update it when a gap closes, and when the competitors
move.

State as of SmaLLM 0.7.3 (2026-12-06), against llama.cpp b12870 and Ollama
0.40.18. The GPU tables of mixtures of experts and hybrids are 0.7.2's on the
RTX 5060 Ti and 0.7.3's on the M4, Gemma's on the RTX 3060 those of 0.7.8 before
its release, the other GPU tables 0.7.0's. The CPU tables below are 0.6.1's, against llama.cpp
b12858, except the Raspberry Pi 5's, which is 0.7.3's against b12870. 0.7.0's CPU
speed was compared with 0.6.1's on twelve models on the desktop and four on the
board. It is the same within noise, except that Qwen3 0.6B's prompts are about 2
percent slower on the desktop and Granite 3.1's 4 percent faster. Features of llama.cpp are counted from its source (see "Keeping this
page current" below). Ollama's were tried on 0.40.18 or read in its release
notes where that was possible. The rest is what is known of it.

## Measured

Intel Core i7-14700K under Linux, 8 threads on its performance cores. SmaLLM
and llama.cpp are their release builds, and Ollama is its release on the CPU.
All numbers come from `tools/reference/speed.py`, which runs the engines in
turns and keeps the best of five runs: a 256-token prompt, and 64 tokens
generated after it. "Tuned" is llama.cpp with `OMP_WAIT_POLICY=active`,
`OMP_PROC_BIND=true` and `OMP_PLACES=cores`, the fastest setting found for it.

| | SmaLLM | llama.cpp | Ollama |
|---|---|---|---|
| Binary size | 1.54 to 2.90 MB (Linux x86-64 2.39, with GPUs 2.69, ARM64 1.89), no dependencies | 8.5 MB of CPU libraries, 27 MB with its server. 43 MB more for Vulkan, 231 MB and NVIDIA's 582 MB more for CUDA | 45 MB, with 65 MB of CPU libraries. 2.5 GB with its GPU libraries |
| A server's own memory, Llama 3.2 1B | 32 MB | 695 MB | 1,038 MB |
| A server's own memory, gpt-oss-20b | 66 MB | 9,957 MB | 11,817 MB |
| Prompt speed, 29 models and formats | The fastest on all 29 | SmaLLM is 1.48 times as fast on average, 1.44 times tuned | SmaLLM is 1.52 times as fast |
| Generation speed | Ahead of llama.cpp on 28, of llama.cpp tuned on 20, of Ollama on 21 | SmaLLM is 1.18 times as fast on average, 1.03 times tuned | SmaLLM is 1.04 times as fast |
| Four clients at once, Llama 3.2 1B | 183 tokens per second together | 169, 177 tuned | 177 |

Tokens per second, the fastest in bold:

| Model | Prompt: SmaLLM | llama.cpp | tuned | Ollama | Generation: SmaLLM | llama.cpp | tuned | Ollama |
|---|---|---|---|---|---|---|---|---|
| SmolLM2 135M | **5,824** | 2,788 | 2,830 | 2,753 | **428** | 261 | 380 | 371 |
| Pythia 160M | **6,365** | 5,984 | 6,096 | 5,637 | **524** | 390 | 501 | 471 |
| Gemma 3 270M | **5,670** | 2,968 | 3,021 | 2,490 | 167 | 150 | **175** | 170 |
| ERNIE 4.5 0.3B | **3,671** | 2,417 | 2,424 | 2,301 | **178** | 145 | 163 | 160 |
| LFM2.5 350M | **3,560** | 2,387 | 2,421 | 2,315 | **200** | 169 | 191 | 193 |
| Granite 4.0 H 350M | **2,561** | 1,960 | 2,035 | 1,852 | **168** | 120 | 151 | 151 |
| Hunyuan 0.5B | **2,035** | 1,438 | 1,482 | 1,342 | **112** | 92.1 | 104 | 103 |
| Falcon-H1 0.5B | **1,590** | 1,221 | 1,251 | 1,116 | **114** | 79.4 | 107 | 106 |
| Qwen3 0.6B | **1,845** | 1,362 | 1,371 | 1,303 | **102** | 82.0 | 93.0 | 90.9 |
| Qwen3.5 0.8B | **1,541** | 1,080 | 1,111 | 1,014 | **72.8** | 62.1 | 70.4 | 63.6 |
| Llama 3.2 1B | **1,196** | 734 | 737 | 722 | **53.0** | 49.0 | 51.4 | 50.6 |
| OLMo 2 1B | **979** | 655 | 666 | 637 | **49.4** | 45.3 | 47.9 | 47.5 |
| Granite 4.0 H 1B | **704** | 470 | 480 | 446 | **42.4** | 34.9 | 38.7 | 38.1 |
| Granite 3.1 1B A400M (MoE) | **1,751** | 1,068 | 1,077 | 1,080 | **149** | 110 | 140 | 140 |
| Mamba 2 130M (Q8_0) | **3,893** | 3,255 | 3,337 | 3,069 | **278** | 203 | 268 | 271 |
| RWKV-7 0.1B (Q8_0) | **4,088** | 3,714 | 3,819 | 3,659 | **290** | 182 | 272 | 271 |
| LFM3 1.7B | **820** | 477 | 483 | 462 | **38.8** | 35.6 | 37.6 | 36.7 |
| Gemma 2 2B | **573** | 320 | 340 | 324 | **24.0** | 22.4 | 23.3 | 23.4 |
| Gemma 3n E2B | **584** | 276 | 297 | 285 | **26.8** | 22.7 | 25.2 | 25.1 |
| Gemma 4 E2B (Q4_0) | **1,254** | 923 | 921 | 887 | 26.9 | 25.8 | 27.1 | **27.5** |
| Phi-4-mini 3.8B | **363** | 211 | 220 | 221 | **16.7** | 16.0 | 16.4 | 16.5 |
| Llama 3.2 1B (Q2_K) | **975** | 693 | 703 | 712 | 69.7 | 68.9 | 73.0 | **74.7** |
| Llama 3.2 1B (Q3_K_M) | **1,017** | 748 | 762 | 678 | 60.3 | 58.4 | 61.0 | **61.9** |
| Llama 3.2 1B (IQ3_M) | **918** | 710 | 752 | 748 | **60.1** | 53.4 | 56.2 | 55.3 |
| Llama 3.2 1B (IQ2_M) | **954** | 730 | 745 | 744 | 77.3 | 73.6 | **78.5** | 78.2 |
| Llama 3.2 1B (IQ2_XXS) | **939** | 751 | 767 | 763 | 82.3 | 81.1 | 86.9 | **88.5** |
| Llama 3.2 1B (IQ1_M) | **917** | 727 | 738 | 735 | 70.6 | 79.1 | 84.4 | **85.5** |
| gpt-oss-20b (MXFP4) | **235** | 116 | 123 | 120 | 16.1 | 15.9 | **16.7** | **16.7** |
| Inkling 2 Mini (UD-Q2_K_XL) | **98.6** | 64.5 | 66.9 | 62.1 | **12.9** | 10.9 | **12.9** | 12.5 |

Files are Q4_K_M where nothing else is named. Generation reads the whole
model once per token, and this machine's memory delivers 46 GB/s at most, so
on most models all engines generate near the same ceiling, 57 tokens per
second for Llama 3.2 1B. Prompts are arithmetic.

Comparisons in earlier versions of this page used a program on llama.cpp's
library that measured it too slow, by 2 to 8 percent in generation and by up to
38 percent in the prompts of small models. The ones here replace them.

What each engine's server holds in memory of its own (`RssAnon`) after one
request of about 256 tokens and 64 generated, with a 4,096-token context and
one request at a time, and in brackets with the pages of the model file it has
mapped:

| Model | SmaLLM | llama.cpp | Ollama |
|---|---|---|---|
| SmolLM2 135M | 15 MB (117) | 142 MB (256) | 251 MB (287) |
| Qwen3 0.6B | 53 MB (433) | 747 MB (1,133) | 931 MB (967) |
| Llama 3.2 1B | 32 MB (804) | 695 MB (1,473) | 1,038 MB (1,074) |
| OLMo 2 1B | 61 MB (849) | 1,090 MB (1,994) | 1,523 MB (1,559) |
| Granite 4.0 H 1B | 129 MB (990) | 868 MB (1,737) | 1,114 MB (1,150) |
| Gemma 2 2B | 54 MB (1,685) | 1,467 MB (3,106) | 2,191 MB (2,227) |
| Gemma 3n E2B | 44 MB (1,491) | 1,377 MB (4,273) | 3,401 MB (3,437) |
| Phi-4-mini 3.8B | 70 MB (2,448) | 1,883 MB (4,240) | 3,040 MB (3,076) |
| gpt-oss-20b (MXFP4) | 66 MB (7,050) | 9,957 MB (21,450) | 11,817 MB (11,851) |
| Inkling 2 Mini (UD-Q2_K_XL) | 171 MB (5,277) | 1,083 MB (9,554) | 9,470 MB (9,497) |

Mapped pages can be dropped and read again, and every process that maps the
file shares them. The README's Memory section has the trade-offs.

## Measured on ARM

Allwinner A733 (2 Cortex-A76 at 2.0 GHz and 6 Cortex-A55, dot product, no
i8mm, 12 GB), on the two A76 cores with 2 threads. The same engines and method,
with a 128-token prompt, each run started below 62°C, best of three. llama.cpp
is the same within 1 percent with its threads tuned.
[DEVELOPMENT.md](DEVELOPMENT.md) has the details.

| Model | Prompt: SmaLLM | llama.cpp | Ollama | Generation: SmaLLM | llama.cpp | Ollama |
|---|---|---|---|---|---|---|
| SmolLM2 135M | **414** | 120 | 129 | **61.2** | 55.4 | 56.4 |
| Gemma 3 270M | **437** | 139 | 148 | 31.7 | **31.8** | 31.6 |
| LFM2.5 350M | **179** | 111 | 144 | **37.7** | 33.8 | 35.6 |
| Granite 4.0 H 350M | **140** | 95.4 | 112 | **31.9** | 25.4 | 25.8 |
| Falcon-H1 0.5B | **86.3** | 57.2 | 69.3 | **23.3** | 18.4 | 18.6 |
| Qwen3 0.6B | **103** | 66.2 | 85.4 | **20.4** | 16.7 | 17.2 |
| Qwen3.5 0.8B | **80.4** | 48.9 | 57.4 | **15.3** | 12.7 | 13.1 |
| Llama 3.2 1B | **53.6** | 29.2 | 41.7 | **11.4** | 10.0 | 10.7 |
| LFM3 1.7B (Q4_0) | 41.5 | **44.5** | 42.6 | **8.9** | 8.5 | 8.6 |
| Nemotron 3.5 Bolt E4B | **19.5** | 8.4 | Not measured | **2.9** | 2.6 | Not measured |
| Llama 3.2 1B (Q2_K) | **49.5** | 13.4 | Not measured | **10.7** | 8.6 | Not measured |
| Llama 3.2 1B (Q3_K_M) | **52.3** | 13.3 | Not measured | **10.1** | 8.0 | Not measured |
| Llama 3.2 1B (IQ3_M) | **47.7** | 7.2 | Not measured | **4.9** | 4.8 | Not measured |
| Llama 3.2 1B (IQ2_XXS) | **51.6** | 10.1 | Not measured | **7.6** | 6.9 | Not measured |

With prompts on all 8 cores, its default, SmaLLM reads them at 70.7 (Llama
3.2 1B), 148 (Qwen3 0.6B), 56.9 (LFM3) and 24.7 (Nemotron) tokens per second.
llama.cpp with 8 threads reads them at 46.9, 88.6 and 61.5 (the first three).
Four clients at once get 18.3 tokens per second together from Llama 3.2 1B on
the two fast cores, and 17.8 from llama.cpp, whose server holds 1,377 MB of
its own then, SmaLLM's 37 MB.

Memory reads 9.9 GB/s on this board with one core or two, so generation is
near its ceiling on every engine.

On 0.7.0, Llama 3.2 1B holds 24 MB of its own in a server on this board and
llama.cpp's 1,370 MB after one request.

Raspberry Pi 5 (4 Cortex-A76 at 2.4 GHz, dot product, no i8mm, 8 GB), on all
four cores with 4 threads. SmaLLM 0.7.3's published static program against
llama.cpp b12870 and Ollama 0.40.18, the same method, each run started below
60°C, best of three. llama.cpp is the same within 1.2 percent with its threads
tuned. The board dropped off twice under four threads on its 3 A power
supply, so two models and the runs on two threads are still to come
([DEVELOPMENT.md](DEVELOPMENT.md)).

| Model | Prompt: SmaLLM | llama.cpp | Ollama | Generation: SmaLLM | llama.cpp | Ollama |
|---|---|---|---|---|---|---|
| SmolLM2 135M | **902** | 277 | 300 | **100** | 92.9 | 92.5 |
| Qwen3 0.6B | **229** | 153 | 182 | **27.5** | 25.0 | 25.0 |
| Qwen3.5 0.8B | **176** | 111 | 126 | **18.8** | 15.9 | 15.5 |
| Llama 3.2 1B | **126** | 76.6 | 101 | **14.6** | 14.0 | 14.1 |

## Measured on GPUs

A 512-token prompt and 128 tokens generated, the best of ten runs in two
rounds. llama.cpp is b12870's `llama-bench`, CUDA and Vulkan, all layers on the
GPU and flash attention on. SmaLLM is its Vulkan program. Ollama 0.40.18 uses
CUDA, with prompts of 500 to 590 tokens. The cards are on PCIe x1 links, which
slows loading.

| NVIDIA RTX 5060 Ti | Prompt: SmaLLM | CUDA | Vulkan | Ollama | Generation: SmaLLM | CUDA | Vulkan | Ollama |
|---|---|---|---|---|---|---|---|---|
| SmolLM2 135M | **79,739** | 49,884 | 35,167 | 37,864 | **902** | 803 | 636 | 722 |
| Qwen3 0.6B | **39,088** | 26,721 | 24,765 | 22,228 | 396 | **408** | 357 | 354 |
| Llama 3.2 1B | **27,362** | 19,372 | 16,849 | 18,462 | **359** | 345 | 311 | 323 |
| OLMo 2 1B | **19,294** | 17,681 | 15,959 | Not measured | 342 | **346** | 302 | Not measured |
| Gemma 2 2B | **14,860** | 10,144 | 9,204 | 5,338 | **165** | 152 | 145 | 144 |
| Phi-4-mini 3.8B | **8,073** | 6,673 | 6,458 | Not measured | **133** | **133** | 120 | Not measured |

| NVIDIA RTX 3060 | Prompt: SmaLLM | CUDA | Vulkan | Ollama | Generation: SmaLLM | CUDA | Vulkan | Ollama |
|---|---|---|---|---|---|---|---|---|
| SmolLM2 135M | **51,274** | 29,840 | 25,837 | 22,076 | **718** | 579 | 539 | 513 |
| Qwen3 0.6B | **19,513** | 16,213 | 14,246 | 13,221 | **341** | 297 | 294 | 260 |
| Llama 3.2 1B | **12,467** | 11,298 | 10,030 | 10,691 | 262 | **272** | 255 | 254 |
| OLMo 2 1B | 10,065 | **10,173** | 9,387 | Not measured | 258 | **269** | 251 | Not measured |
| Gemma 2 2B | **6,278** | 5,686 | 5,145 | 3,294 | 117 | **119** | 110 | 110 |
| Phi-4-mini 3.8B | **4,272** | 3,623 | 3,448 | Not measured | **94.0** | 88.1 | 82.9 | Not measured |

Mixtures of experts and hybrids on the RTX 5060 Ti, new in 0.7.1 and measured
for 0.7.8, the best of two rounds of five runs. Every engine generates after
the 512-token prompt here, llama.cpp with `-d 512`, so its cache is as full as
SmaLLM's. The Vulkan build was measured on 0.7.2, and runs Mamba 1 on the CPU.
Ollama was not measured.

| NVIDIA RTX 5060 Ti | Prompt: SmaLLM | CUDA | Vulkan | Generation: SmaLLM | CUDA | Vulkan |
|---|---|---|---|---|---|---|
| LFM2.5 350M | **74,120** | 46,381 | 38,442 | 744 | **757** | 599 |
| LFM3 1.7B | **17,531** | 13,427 | 11,871 | 234 | **260** | 222 |
| Granite 4.0 H 350M | **33,987** | 24,474 | 19,495 | **522** | 485 | 348 |
| Granite 4.0 H 1B | **13,077** | 10,417 | 7,576 | 244 | **253** | 197 |
| Falcon-H1 0.5B | **20,262** | 18,815 | 13,717 | **450** | 394 | 308 |
| Mamba 2 130M (Q8_0) | 44,648 | **49,578** | 30,847 | **1,088** | 920 | 640 |
| Mamba 370M (Q8_0) | **28,883** | 19,210 | 401 | **504** | 426 | 28.4 |
| Qwen3.5 0.8B | **24,156** | 20,664 | 17,734 | **310** | 307 | 240 |
| Granite 3.1 1B A400M (MoE) | **28,743** | 26,441 | 19,219 | 536 | **554** | 409 |
| LFM2 8B A1B (MoE) | 9,437 | **10,153** | 7,227 | 274 | **312** | 253 |
| gpt-oss-20b (MoE, MXFP4) | 3,878 | **5,681** | 2,954 | **126** | 119 | 110 |

Prompts are ahead of CUDA on 9 of these 11 models and of the Vulkan build on
all. Generation is ahead of CUDA on six. The machine had other work while these
ran, and the card's clocks follow its warmth, so a model's runs spread by up to
10 percent: LFM3 took the same GPU time a token as in 0.7.3 (4.13 against 4.10
ms, by timestamps), though the best runs differ more. The mixtures trail by 3 to
12 percent in generation, where each layer chooses its experts in a step of its
own. gpt-oss's prompts are behind because the experts' tiles are about 70
percent full and CUDA multiplies 8-bit integers where the matrix units here
multiply half floats ([DEVELOPMENT.md](DEVELOPMENT.md)).

Gemma 4, Gemma 3n and latent attention on the RTX 3060, new in 0.7.8. The best
of five runs, of two rounds where there were two, on a busy machine and a card
that ran hot. Generation follows the 512-token prompt in both engines
(llama.cpp with `-d 512`). Only CUDA was measured, whose MiniCPM3 is slow.

| NVIDIA RTX 3060 | Prompt: SmaLLM | CUDA | Generation: SmaLLM | CUDA |
|---|---|---|---|---|
| Gemma 4 E2B (Q4_0) | **8,630** | 7,808 | 103 | **118** |
| Gemma 3n E2B (Q4_K_M) | **4,914** | 2,282 | **97.4** | 87.1 |
| MiniCPM3 4B (Q4_K_M) | **252** | 147 | **57.1** | 1.17 |

Apple M4 (MacBook Air, 24 GB), Metal in all three, Ollama's prompts 510 to 600
tokens:

| Apple M4 | Prompt: SmaLLM | llama.cpp | Ollama | Generation: SmaLLM | llama.cpp | Ollama |
|---|---|---|---|---|---|---|
| SmolLM2 135M | 9,390 | **9,486** | 7,017 | **461** | 336 | 322 |
| Qwen3 0.6B | **2,819** | 2,679 | 2,324 | **203** | 180 | 169 |
| Llama 3.2 1B | **1,537** | 1,451 | 1,361 | **121** | 112 | 113 |
| Gemma 2 2B | **728** | 676 | 634 | **54.4** | 54.0 | 53.2 |

Mixtures of experts and hybrids on the M4, new in 0.7.3, the best of three
runs with time to cool between them. Both engines generate after a 512-token
prompt (llama.cpp with `-d 512`). Ollama was not measured.

| Apple M4 | Prompt: SmaLLM | llama.cpp | Generation: SmaLLM | llama.cpp |
|---|---|---|---|---|
| LFM2.5 350M | **5,045** | 4,615 | **335** | 302 |
| Granite 4.0 H 350M | **4,248** | 2,167 | **240** | 141 |
| Mamba 2 130M (Q8_0) | **10,022** | 4,091 | **410** | 202 |
| Mamba 370M (Q8_0) | **3,558** | 1,815 | **185** | 137 |
| Qwen3.5 0.8B | **2,393** | 2,029 | **131** | 130 |
| Granite 3.1 1B A400M (MoE) | **3,020** | 2,931 | **223** | 211 |

What a server holds after one request, with a 4,096-token context and one
request at a time. The first number is memory of its own (`RssAnon`, on the M4
`footprint`), the second the card's, on the RTX 5060 Ti:

| | SmaLLM | llama.cpp CUDA | llama.cpp Vulkan | M4: SmaLLM | M4: llama.cpp |
|---|---|---|---|---|---|
| Llama 3.2 1B | 83 MB, 848 MiB | 305 MB, 1,120 MiB | 174 MB, 999 MiB | 124 MB | 270 MB |
| Gemma 2 2B | 72 MB, 1,755 MiB | 316 MB, 2,280 MiB | 180 MB, 2,172 MiB | 192 MB | 579 MB |

Ollama reports 1,005 and 2,005 MB of the card's memory for the two. The first
answer of Llama 3.2 1B comes 2.6 seconds after the start (CUDA 1.8), and Gemma
2 2B's after 3.9 (3.1).

## Hardware

| | SmaLLM | llama.cpp | Ollama |
|---|---|---|---|
| x86 CPU | AVX2, AVX-VNNI, AVX-512 VNNI at 256 bits | AVX2, AVX-512, AMX and more | Yes (llama.cpp) |
| ARM64 CPU | NEON, dot product | NEON, dot product, i8mm, SVE, KleidiAI | Yes (llama.cpp) |
| ARMv7, RISC-V | Portable code | Vector kernels for RISC-V | No builds |
| Low-bit formats (Q2_K, Q3_K, IQ1 to IQ3) | SIMD on x86 and ARM64 | SIMD on x86 and ARM64 | llama.cpp's |
| GPU | Vulkan (tried on NVIDIA's cards, and on the Raspberry Pi 5's, where it is far slower than the CPU): plain models, mixtures of experts and hybrids. Metal: the same. The rest on the CPU | CUDA, HIP, Metal, Vulkan, SYCL, OpenCL, MUSA, WebGPU | CUDA, ROCm, Metal, Vulkan |
| NPU | None | Hexagon, OpenVINO, CANN | None |
| Split across machines | No | Yes (RPC) | No |
| CPU affinity option | Yes (`--cpus`, Linux and Android) | Yes | No |
| Locking weights in memory | Yes (`--mlock`, Unix) | Yes (`--mlock`) | Yes |

## Models and formats

| | SmaLLM | llama.cpp | Ollama |
|---|---|---|---|
| Architectures | 181 of llama.cpp's 183 names. Speech models other than OuteTTS without their audio side, and image models other than Gemma 3, SmolVLM and Qwen-VL without their encoders | 183 names, including vision, audio and TTS | Most popular families |
| Missing from SmaLLM | Gemma 4 with experts, some DFlash draft models, `clip` and `gptj` (llama.cpp has no text graph for these two) | Has them, except those two | Has some |
| Image input | Gemma 3, SmolVLM, Qwen2-VL, Qwen2.5-VL and Qwen3-VL, PNG and JPEG, on the CPU. Encoding an image: 2.2 to 2.6 times as fast as llama.cpp's CPU build with SmolVLM's and Qwen's encoders, 1.2 times with Gemma 3's in 16-bit floats | Those, and LFM2-VL, Pixtral, InternVL, MiniCPM-V, Gemma 4, LLaVA and others, on GPUs too | For some models |
| Audio input | Through Whisper's encoder: Ultravox, Voxtral, Qwen2-Audio and Qwen2.5-Omni | Those, and the encoders of Gemma 4, Qwen3-ASR, Granite Speech, LFM and others | For some models |
| Text to speech | OuteTTS 0.2 and 0.3, through the WavTokenizer vocoder | Qwen3-TTS, Kokoro, Chatterbox and ten more, through libmtmd. OuteTTS until August 2026 | For some models |
| Weight formats | 28: every common one, NVFP4, Q1_0 and Q2_0 included, bit-exact with ggml | Same, plus F8_E4M3 | Same as llama.cpp |
| Models in several files | Yes, downloaded and loaded | Yes | Yes |
| Tokenizers | SentencePiece, BPE (71 families), WordPiece, Unigram, RWKV, PLaMo 2 | Same | Same |
| Embeddings | BERT, nomic-bert, Jina's, ModernBERT, EuroBERT, NeoBERT, EmbeddingGemma, Qwen3-Embedding, and any decoder with a chosen pooling | The same | Yes |
| Reranking | Yes | Yes | No |

## Generation

| | SmaLLM | llama.cpp | Ollama |
|---|---|---|---|
| Chat formats | Jinja engine that runs the model's template, and 16 built in | Jinja engine, and 54 built in | Go templates per model |
| Samplers | Temperature, top-k, top-p, min-p, typical, top-n-sigma, XTC, dynamic temperature, Mirostat, DRY, adaptive-p, penalties, logit bias, in any order | The same | Most of llama.cpp's |
| Grammar and JSON schema | GBNF (no token literals, no triggers) and JSON schema | GBNF and JSON schema | JSON schema |
| Tool calls | Yes, syntax learned from the model's template | Yes | Yes |
| Reasoning kept separate | Yes | Yes | Yes |
| Speculative decoding | Lookup (on by default), grammar, draft model, EAGLE-3, DFlash, Gemma 4's assistant | Draft model, EAGLE-3, DFlash and three kinds made from it, multi-token prediction, five kinds of lookup | Draft models |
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
| Other APIs | Embeddings, rerank, Anthropic Messages, Ollama, speech, transcription | Plus OpenAI Responses, realtime, infill, LoRA scales per request, without Ollama's | Its own, Anthropic Messages, OpenAI Responses, transcription, speech |
| Parallel requests | Yes, in shared batches (`--parallel`, 4 by default), with answers that do not depend on what else runs | Yes (slots, continuous batching) | Yes |
| Several answers to one request (`n`) | Yes | Yes | No |
| Several models, loaded on demand | Yes (`smallm serve a.gguf b.gguf`, or all that are downloaded) | Yes | Yes |
| Web UI, metrics | Metrics (`/metrics`) | Both | Desktop app |
| Model download | Hugging Face, checksummed | Hugging Face | Own registry and Hugging Face |
| Convert and quantize | No | Yes, with importance matrices | Quantize on create |
| Perplexity and evaluation | Perplexity | Perplexity, HellaSwag and more | No |
| Benchmark | `bench`, with a per-stage profile | `llama-bench` | Timings only |
| C API | Yes | Yes | No, HTTP only |
| Bindings | Python | Many, mostly community | HTTP clients |

## Summary

**Ahead:** memory (6 to 150 times less of a process's own on CPUs, 2 to 4 times
on GPUs), size (a quarter of llama.cpp's CPU libraries, a tenth with its
server), and prompts. Those are 1.4 to 1.5 times as fast on average on x86, and
1.2 to 7 times on ARM's Q4_K_M and low-bit files. On GPUs they are ahead of the
best llama.cpp build on 14 of 16 measurements of plain models, on 8 of 11
mixtures of experts and hybrids on NVIDIA's cards and on all 6 on the M4, and
of Ollama on all 12 it was measured on.
Generation is ahead of llama.cpp's release on 28 of 29 models and formats on x86,
on 13 of 14 on the A733 and on all 4 on the Raspberry Pi 5, and with four
clients. On the M4 it is ahead on all four models, by 1 to 37 percent.

**At parity:** generation against Ollama and a tuned llama.cpp (1.03 to 1.04
times as fast on average on x86, ahead of Ollama on 21 of 29 there and on 13 of
13 on ARM). Generation on NVIDIA's cards against CUDA (ahead on 6 of 12
measurements, level on 1, and 1 to 4 percent behind on 5). Architectures (181 of
183 names), every common weight format, tokenizers, chat templates, tools,
grammars and JSON schemas, samplers, speculative decoding, LoRA and control
vectors, the OpenAI, Anthropic and Ollama APIs, requests at the same time,
several models in one server, embeddings and reranking, reasoning output, and
full-context handling.

**Behind, ordered by how much each blocks users:**

1. Images and sounds through the encoders of only a few families, and the
   encoders themselves on the CPU alone.
2. Models that run on the CPU, also where there is a GPU: RWKV, sparse
   attention and encoders, and on Apple's GPUs Gemma 3n and 4, latent
   attention and media. Low-bit formats other than MXFP4 take more of a GPU's
   memory than their files.
3. No NPU backend, and GPUs other than NVIDIA's and Apple's were not tried,
   but for the Raspberry Pi 5's, which computes right but far slower than the
   board's CPU, as llama.cpp's Vulkan build does.
4. Converting and quantizing models.
5. Generation against the faster of Ollama and a tuned llama.cpp on x86, on
   one thread (4 percent) and on 8 with IQ1 (17 percent), IQ2_XXS and Q2_K
   (7), Gemma 3 270M (5), gpt-oss (4), and Q3_K_M, IQ2_M and Gemma 4 (1 to 3).
6. Q4_0 prompts on ARM (7 percent on two cores).
7. The first answer after a start on a GPU (2.6 seconds against CUDA's 1.8).
8. Generation with hybrids and mixtures of experts on NVIDIA's cards, 4 to 11
   percent behind CUDA on 8 of 11 models, and the prompts of gpt-oss (35
   percent), LFM2 8B A1B (11) and Mamba 2 130M (9).

More encoders of images and sounds, the audio sides of more speech models, NPUs,
splitting models across machines, and the models that do not run on GPUs yet
are next ([TODO.md](TODO.md)).

## Keeping this page current

- **SmaLLM:** tick [TODO.md](TODO.md) and change this page in the same
  commit when a gap closes.
- **Speed:** `tools/reference/speed.py`, described in
  [tools/reference/README.md](../tools/reference/README.md), with the release
  builds of all three engines on a quiet machine.
- **Memory:** `RssAnon` and `RssFile` of each server's processes after the
  same request.
- **llama.cpp:** count from its source when updating the reference version:

  ```sh
  sed -n '/LLM_ARCH_NAMES = {/,/^};/p' src/llama-arch.cpp | grep -c '{ LLM_ARCH_'  # and (unknown)
  sed -n '/LLM_CHAT_TEMPLATES = {/,/^};/p' src/llama-chat.cpp | grep -c '{ "'
  ls -d ggml/src/ggml-*/                     # backends
  grep -o 'llama_sampler_init_[a-z0-9_]*' include/llama.h | sort -u
  ```

- **Ollama:** check its release notes, and ask a test server for each API.
  Mark anything unconfirmed as approximate.
