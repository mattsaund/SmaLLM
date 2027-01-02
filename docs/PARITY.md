# Parity with llama.cpp and Ollama

Where SmaLLM stands against the engines it is measured against, area by
area. This page tracks the work toward parity, and [TODO.md](TODO.md) turns
its gaps into a list. Update it when a gap closes, and when the competitors
move.

State as of SmaLLM 0.8.5 (2027-01-02), against llama.cpp b12870 and Ollama
0.40.18. The speed on x86 and on the RTX 4070 was measured for 0.8.5 on a quiet
machine, and that of the two ARM boards as well, against b13642 and Ollama
0.40.26. The tables of memory, of the other two cards and of the M4 are 0.7.8's
(2026-12-09). The rows of files that were not kept (Llama 3.2 1B in five low-bit
formats, and LFM3 in Q4_0 and Nemotron on the A733) are 0.6.1's against b12858,
and Ollama on the M4 is 0.7.0's. Features of llama.cpp are
counted from its source (see "Keeping this page current" below). Ollama's were
tried on 0.40.18 or read in its release notes where that was possible. The
rest is what is known of it.

## Measured

Intel Core i7-14700K under Linux, 8 threads, every engine kept on the 8
performance cores. SmaLLM and llama.cpp b12870 are their release builds, and
Ollama is its release on the CPU. All numbers come from
`tools/reference/speed.py`, which runs the engines in turns and keeps the best
of five runs: a 256-token prompt, and 64 tokens generated after it. "Tuned" is
llama.cpp with `OMP_WAIT_POLICY=active`, `OMP_PROC_BIND=true` and
`OMP_PLACES=cores`, the fastest setting found for it. Five rows of Llama 3.2 1B
in low-bit formats, all but IQ3_M, are 0.6.1's against b12858: their files were
not kept. Ollama ended LFM2.5's answers early, so that row has no number for it.

| | SmaLLM | llama.cpp | Ollama |
|---|---|---|---|
| Binary size | 4.87 to 10.48 MB (Linux x86-64 7.53, with GPUs 8.13, ARM64 5.71), no dependencies | 8.9 MB of CPU libraries, 29 MB with its server. 43 MB more for Vulkan, 231 MB and NVIDIA's 582 MB more for CUDA | 45 MB, with 65 MB of CPU libraries. 2.5 GB with its GPU libraries |
| A server's own memory, Llama 3.2 1B | 31 MB | 695 MB | 1,041 MB |
| A server's own memory, gpt-oss-20b | 65 MB | 9,957 MB | 11,810 MB |
| Prompt speed, 29 models and formats | The fastest on all 29 | SmaLLM is 1.57 times as fast on average, 1.55 times tuned | SmaLLM is 1.61 times as fast |
| Generation speed | Ahead of llama.cpp on 27 and level on 1, of llama.cpp tuned on 22 and level on 1, of Ollama on 20 of 28 | SmaLLM is 1.17 times as fast on average, 1.04 times tuned | SmaLLM is 1.04 times as fast |
| Four clients at once, Llama 3.2 1B | 174 tokens per second together | 169, 169 tuned | 155 |
| Reading a photo or a sound, 16 encoders | [Ahead on all 16](BENCHMARKS.md#speed) (0.8.4) | SmaLLM is 1.46 times as fast on average | Not measured |

Tokens per second, the fastest in bold:

| Model | Prompt: SmaLLM | llama.cpp | tuned | Ollama | Generation: SmaLLM | llama.cpp | tuned | Ollama |
|---|---|---|---|---|---|---|---|---|
| SmolLM2 135M | **6,625** | 2,801 | 2,822 | 2,808 | **464** | 277 | 400 | 381 |
| Pythia 160M | **8,067** | 6,030 | 6,102 | 5,677 | **568** | 420 | 515 | 494 |
| Gemma 3 270M | **7,004** | 2,981 | 3,048 | 2,817 | **181** | 156 | 176 | 173 |
| ERNIE 4.5 0.3B | **3,924** | 2,417 | 2,436 | 2,340 | **198** | 151 | 165 | 167 |
| LFM2.5 350M | **3,810** | 2,410 | 2,416 | Not measured | **205** | 173 | 193 | Not measured |
| Granite 4.0 H 350M | **2,582** | 2,005 | 2,041 | 1,846 | **165** | 124 | 154 | 156 |
| Hunyuan 0.5B | **2,288** | 1,483 | 1,482 | 1,454 | **121** | 99.1 | 109 | 107 |
| Falcon-H1 0.5B | **1,608** | 1,227 | 1,247 | 1,145 | **118** | 85.6 | 109 | 110 |
| Qwen3 0.6B | **2,073** | 1,361 | 1,363 | 1,370 | **101** | 87.3 | 95.6 | 96.4 |
| Qwen3.5 0.8B | **1,550** | 1,084 | 1,095 | 1,025 | **72.1** | 64.2 | 70.9 | 66.1 |
| Llama 3.2 1B | **1,241** | 724 | 727 | 736 | **53.8** | 50.6 | 52.1 | 52.1 |
| OLMo 2 1B | **1,069** | 658 | 661 | 670 | **51.0** | 46.9 | 48.5 | 49.3 |
| Granite 4.0 H 1B | **699** | 472 | 475 | 447 | **42.4** | 36.5 | 39.5 | 39.8 |
| Granite 3.1 1B A400M (MoE) | **1,945** | 1,052 | 1,054 | 1,052 | **155** | 114 | 139 | 140 |
| Mamba 2 130M (Q8_0) | **3,818** | 3,269 | 3,301 | 3,008 | **272** | 212 | 270 | 269 |
| RWKV-7 0.1B (Q8_0) | **5,414** | 3,583 | 3,800 | 3,669 | **303** | 192 | 278 | 259 |
| LFM3 1.7B | **804** | 469 | 474 | 445 | **39.2** | 36.0 | 37.4 | 37.4 |
| Gemma 2 2B | **582** | 330 | 334 | 326 | **25.2** | 23.2 | 23.8 | 24.1 |
| Gemma 3n E2B | **651** | 283 | 292 | 284 | **27.6** | 23.6 | 25.5 | 26.2 |
| Gemma 4 E2B (Q4_0) | **1,539** | 943 | 936 | 915 | 28.0 | 26.7 | 28.0 | **28.6** |
| Phi-4-mini 3.8B | **364** | 210 | 216 | 219 | 17.0 | 16.4 | 16.7 | **17.1** |
| gpt-oss-20b (MXFP4) | **245** | 120 | 122 | 120 | 16.5 | 16.5 | 17.0 | **17.4** |
| Inkling 2 Mini (UD-Q2_K_XL) | **113** | 64.6 | 66.9 | 61.6 | **13.4** | 10.4 | 12.9 | 12.9 |
| Llama 3.2 1B (Q2_K) | **975** | 693 | 703 | 712 | 69.7 | 68.9 | 73.0 | **74.7** |
| Llama 3.2 1B (Q3_K_M) | **1,017** | 748 | 762 | 678 | 60.3 | 58.4 | 61.0 | **61.9** |
| Llama 3.2 1B (IQ3_M) | **935** | 739 | 746 | 659 | **61.3** | 55.2 | 56.8 | 56.8 |
| Llama 3.2 1B (IQ2_M) | **954** | 730 | 745 | 744 | 77.3 | 73.6 | **78.5** | 78.2 |
| Llama 3.2 1B (IQ2_XXS) | **939** | 751 | 767 | 763 | 82.3 | 81.1 | 86.9 | **88.5** |
| Llama 3.2 1B (IQ1_M) | **917** | 727 | 738 | 735 | 70.6 | 79.1 | 84.4 | **85.5** |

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
mapped. SmaLLM is 0.8.5's published program with the graphics cards, run on the CPU
on 2027-01-02:

| Model | SmaLLM | llama.cpp | Ollama |
|---|---|---|---|
| SmolLM2 135M | 15 MB (118) | 142 MB (260) | 248 MB (294) |
| Qwen3 0.6B | 59 MB (440) | 748 MB (1,138) | 924 MB (969) |
| Llama 3.2 1B | 31 MB (804) | 695 MB (1,478) | 1,041 MB (1,087) |
| OLMo 2 1B | 58 MB (846) | 1,098 MB (2,006) | 1,527 MB (1,572) |
| Granite 4.0 H 1B | 153 MB (1,015) | 868 MB (1,741) | 1,113 MB (1,158) |
| Gemma 2 2B | 53 MB (1,685) | 1,467 MB (3,111) | 2,190 MB (2,236) |
| Gemma 3n E2B | 44 MB (1,507) | 1,378 MB (4,278) | 3,418 MB (3,464) |
| Phi-4-mini 3.8B | 73 MB (2,452) | 1,883 MB (4,244) | 3,055 MB (3,101) |
| gpt-oss-20b (MXFP4) | 65 MB (9,702) | 9,957 MB (21,510) | 11,810 MB (11,855) |
| Inkling 2 Mini (UD-Q2_K_XL) | 188 MB (7,259) | 1,092 MB (9,567) | 9,506 MB (9,552) |

Mapped pages can be dropped and read again, and every process that maps the
file shares them. [BENCHMARKS.md](BENCHMARKS.md#trade-offs) has the trade-offs.

## Measured on ARM

Allwinner A733 (2 Cortex-A76 at 2.0 GHz and 6 Cortex-A55, dot product, no
i8mm, 12 GB), on the two A76 cores with 2 threads. The same method, on
2027-01-02: SmaLLM 0.8.5's published static program against llama.cpp b13642's
ARM64 build and Ollama 0.40.26, a 128-token prompt, each run started below 62°C,
best of three. llama.cpp is the same within 2 percent with its threads tuned.
Ollama ended LFM2.5's answers before 64 tokens. The last six rows are older,
SmaLLM 0.6.1 against llama.cpp b12858, since those models were not kept.
[DEVELOPMENT.md](DEVELOPMENT.md) has the details.

| Model | Prompt: SmaLLM | llama.cpp | Ollama | Generation: SmaLLM | llama.cpp | Ollama |
|---|---|---|---|---|---|---|
| SmolLM2 135M | **424** | 121 | 131 | **60.8** | 55.8 | 56.6 |
| Gemma 3 270M | **443** | 139 | 149 | 31.7 | **31.9** | **31.9** |
| LFM2.5 350M | **182** | 111 | Not measured | **38.7** | 34.4 | Not measured |
| Granite 4.0 H 350M | **142** | 95.5 | 111 | **31.9** | 25.7 | 26.0 |
| Falcon-H1 0.5B | **87.5** | 57.4 | 68.6 | **23.9** | 18.6 | 18.9 |
| Qwen3 0.6B | **109** | 66.6 | 85.0 | **21.2** | 16.9 | 17.3 |
| Qwen3.5 0.8B | **81.3** | 49.4 | 57.9 | **15.8** | 13.0 | 13.7 |
| Llama 3.2 1B | **55.7** | 29.5 | 42.9 | **11.5** | 10.1 | 10.8 |
| LFM3 1.7B (Q4_0) | 41.5 | **44.5** | 42.6 | **8.9** | 8.5 | 8.6 |
| Nemotron 3.5 Bolt E4B | **19.5** | 8.4 | Not measured | **2.9** | 2.6 | Not measured |
| Llama 3.2 1B (Q2_K) | **49.5** | 13.4 | Not measured | **10.7** | 8.6 | Not measured |
| Llama 3.2 1B (Q3_K_M) | **52.3** | 13.3 | Not measured | **10.1** | 8.0 | Not measured |
| Llama 3.2 1B (IQ3_M) | **47.7** | 7.2 | Not measured | **4.9** | 4.8 | Not measured |
| Llama 3.2 1B (IQ2_XXS) | **51.6** | 10.1 | Not measured | **7.6** | 6.9 | Not measured |

With prompts on all 8 cores, its default, SmaLLM reads them at 70.7 (Llama
3.2 1B), 148 (Qwen3 0.6B), 56.9 (LFM3) and 24.7 (Nemotron) tokens per second.
llama.cpp with 8 threads reads them at 46.9, 88.6 and 61.5 (the first three).
Four clients at once get 18.4 tokens per second together from Llama 3.2 1B on
the two fast cores, and 17.9 from llama.cpp, whose server holds 1,377 MB of
its own then, SmaLLM's 40 MB. Those prompts on 8 cores are 0.6.1's.

Memory reads 9.9 GB/s on this board with one core or two, so generation is
near its ceiling on every engine.

On 0.7.8, Llama 3.2 1B holds 23 MB of its own in a server on this board and
llama.cpp's 1,370 MB after one request. The board restarted three times under
full load during these runs (power or heat), and each run was done again.

Raspberry Pi 5 (4 Cortex-A76 at 2.4 GHz, dot product, no i8mm, 8 GB), on all
four cores with 4 threads. The same versions and method on the same day, each run
started below 60°C. llama.cpp is the same within 1 percent with its threads tuned.

| Model | Prompt: SmaLLM | llama.cpp | Ollama | Generation: SmaLLM | llama.cpp | Ollama |
|---|---|---|---|---|---|---|
| SmolLM2 135M | **931** | 284 | 306 | **99.8** | 91.1 | 92.0 |
| Gemma 3 270M | **904** | 318 | 337 | **46.8** | 44.7 | 43.7 |
| LFM2.5 350M | **414** | 258 | Not measured | **52.1** | 48.4 | Not measured |
| Granite 4.0 H 350M | **306** | 213 | 231 | **37.3** | 29.9 | 30.5 |
| Falcon-H1 0.5B | **187** | 128 | 144 | **27.9** | 21.7 | 21.8 |
| Qwen3 0.6B | **245** | 154 | 189 | **27.7** | 25.4 | 25.3 |
| Qwen3.5 0.8B | **175** | 112 | 123 | **19.3** | 15.7 | 15.4 |
| Llama 3.2 1B | **131** | 77.2 | 98.2 | **14.9** | 13.7 | 13.7 |

SmaLLM finds by itself how many of its threads generate the fastest here, mostly two
or three of the four. That is 4 to 10 percent faster than on all four.
[DEVELOPMENT.md](DEVELOPMENT.md) has the runs on two threads, and what a token
costs in power.

## Measured on GPUs

A 512-token prompt and 128 tokens generated after it, the best of ten runs in
two rounds, the engines taking turns and each run started with the card below
60°C. llama.cpp is b12870's `llama-bench`, CUDA and Vulkan, all layers on the
GPU, flash attention on, generating after the prompt (`-d 512`). SmaLLM is its
Vulkan program. Ollama 0.40.18 uses CUDA, with prompts of about 512 tokens, the
best of three. These two cards are on PCIe 3.0 x1 links, which slows loading and the
logits of every token: where the sampler needs no more, SmaLLM reads only the
128 most likely tokens, and llama.cpp reads them all. NVIDIA's driver is 620.85.
Since 620.73, every Vulkan program generates slower on these cards: 0.7.0's own
program makes 778 tokens per second of SmolLM2 where it made 902.

| NVIDIA RTX 5060 Ti | Prompt: SmaLLM | CUDA | Vulkan | Ollama | Generation: SmaLLM | CUDA | Vulkan | Ollama |
|---|---|---|---|---|---|---|---|---|
| SmolLM2 135M | **79,237** | 50,591 | 35,223 | 46,755 | **848** | 777 | 609 | 717 |
| Qwen3 0.6B | **38,997** | 26,889 | 24,701 | 24,464 | **422** | 385 | 329 | 355 |
| Llama 3.2 1B | **27,316** | 19,346 | 16,864 | 18,816 | **372** | 338 | 301 | 324 |
| OLMo 2 1B | **19,464** | 17,742 | 16,047 | Not measured | **336** | 327 | 284 | Not measured |
| Gemma 2 2B | **14,965** | 10,196 | 9,182 | 5,697 | **167** | 149 | 140 | 144 |
| Phi-4-mini 3.8B | **8,163** | 6,689 | 6,446 | Not measured | **136** | 130 | 117 | Not measured |

| NVIDIA RTX 3060 | Prompt: SmaLLM | CUDA | Vulkan | Ollama | Generation: SmaLLM | CUDA | Vulkan | Ollama |
|---|---|---|---|---|---|---|---|---|
| SmolLM2 135M | **50,752** | 29,424 | 25,307 | 25,790 | **708** | 566 | 509 | 517 |
| Qwen3 0.6B | **19,461** | 16,376 | 14,309 | 14,116 | **359** | 278 | 275 | 269 |
| Llama 3.2 1B | **12,352** | 11,422 | 10,034 | 10,659 | **294** | 266 | 248 | 255 |
| OLMo 2 1B | 10,068 | **10,263** | 9,418 | Not measured | **273** | 256 | 241 | Not measured |
| Gemma 2 2B | **6,328** | 5,925 | 5,308 | 3,765 | **126** | 119 | 109 | 116 |
| Phi-4-mini 3.8B | **4,468** | 3,970 | 3,601 | Not measured | **105** | 101 | 90.9 | Not measured |

Mixtures of experts and hybrids on the RTX 5060 Ti, new in 0.7.1, measured the
same way. The Vulkan build runs Mamba 1 on the CPU. Ollama was not measured.

| NVIDIA RTX 5060 Ti | Prompt: SmaLLM | CUDA | Vulkan | Generation: SmaLLM | CUDA | Vulkan |
|---|---|---|---|---|---|---|
| LFM2.5 350M | **75,013** | 47,688 | 38,235 | **828** | 760 | 601 |
| LFM3 1.7B | **17,772** | 13,727 | 11,816 | 256 | **260** | 224 |
| Granite 4.0 H 350M | **34,384** | 25,214 | 19,378 | **631** | 489 | 349 |
| Granite 4.0 H 1B | **13,240** | 10,557 | 7,572 | **271** | 254 | 197 |
| Falcon-H1 0.5B | **20,515** | 19,328 | 13,692 | **451** | 396 | 305 |
| Mamba 2 130M (Q8_0) | 45,263 | **51,550** | 30,917 | **1,182** | 925 | 649 |
| Mamba 370M (Q8_0) | **29,246** | 19,404 | 445 | **526** | 427 | 31.2 |
| Qwen3.5 0.8B | **24,563** | 21,040 | 17,798 | **425** | 308 | 239 |
| Granite 3.1 1B A400M (MoE) | **28,930** | 26,714 | 19,193 | 542 | **557** | 409 |
| LFM2 8B A1B (MoE) | 9,482 | **10,273** | 7,263 | 281 | **312** | 255 |
| gpt-oss-20b (MoE, MXFP4) | 3,898 | **5,799** | 3,005 | **134** | 120 | 111 |

Prompts are ahead of CUDA on 8 of these 11 models and of the Vulkan build on
all. Generation is ahead of CUDA on eight, by up to 38 percent (Qwen3.5), and
of the Vulkan build on all. LFM3 and Granite 3.1 1B A400M trail CUDA in
generation by 2 and 3 percent and LFM2 8B A1B by 10, where each layer is more
steps that wait for each other: a mixture chooses its experts in one of its
own. gpt-oss's prompts are
behind because the experts' tiles are about 70 percent full and CUDA multiplies
8-bit integers where the matrix units here multiply half floats
([DEVELOPMENT.md](DEVELOPMENT.md)).

Gemma 4, Gemma 3n and latent attention on the RTX 5060 Ti, new in 0.7.8, the
same way. llama.cpp's Vulkan build was not measured on MiniCPM3, whose CUDA
build generates about a token a second.

| NVIDIA RTX 5060 Ti | Prompt: SmaLLM | CUDA | Vulkan | Generation: SmaLLM | CUDA | Vulkan |
|---|---|---|---|---|---|---|
| Gemma 4 E2B (Q4_0) | 10,547 | **10,995** | 9,757 | 152 | **161** | 139 |
| Gemma 3n E2B (Q4_K_M) | **8,940** | 5,184 | 4,577 | **144** | 140 | 98.6 |
| MiniCPM3 4B (Q4_K_M) | **511** | 285 | Not measured | **88.9** | 1.38 | Not measured |

Against 0.7.3 on the same card, 0.7.8 generates 5 to 54 percent faster: 372
tokens per second of Llama 3.2 1B instead of 347, 422 of Qwen3 0.6B instead of
349, 425 of Qwen3.5 0.8B instead of 276, and 631 of Granite 4.0 H 350M instead
of 469. LFM2 8B A1B is the same. Prompts are the same within 3 percent, but
for Qwen3.5's, 4 percent faster, and those of mixtures of experts, 4 to 8
percent faster. On the RTX 3060, 0.7.8 generates the six plain models 9 to 17
percent faster than 0.7.3: Llama 3.2 1B 294 instead of 252.

The RTX 4070, measured the same way on 2027-01-02 with SmaLLM 0.8.5. This card is on
a PCIe 4.0 x16 link and drew the desktop at the same time. Ollama's numbers are the
best of five runs.

| NVIDIA RTX 4070 | Prompt: SmaLLM | CUDA | Vulkan | Ollama | Generation: SmaLLM | CUDA | Vulkan | Ollama |
|---|---|---|---|---|---|---|---|---|
| SmolLM2 135M | **106,572** | 64,024 | 44,819 | 62,180 | **1,278** | 951 | 913 | 877 |
| Qwen3 0.6B | **45,374** | 36,103 | 31,739 | 34,478 | **582** | 535 | 548 | 498 |
| Llama 3.2 1B | **30,612** | 27,692 | 24,312 | 26,412 | **461** | 453 | 445 | 422 |
| OLMo 2 1B | 26,552 | **27,094** | 22,460 | Not measured | 410 | **414** | 409 | Not measured |
| Gemma 2 2B | **14,946** | 14,845 | 12,789 | 10,501 | 196 | **203** | 202 | 193 |
| Phi-4-mini 3.8B | 9,526 | **9,710** | 8,961 | Not measured | 151 | **159** | 152 | Not measured |

| NVIDIA RTX 4070 | Prompt: SmaLLM | CUDA | Vulkan | Generation: SmaLLM | CUDA | Vulkan |
|---|---|---|---|---|---|---|
| LFM2.5 350M | **82,839** | 64,726 | 52,485 | **1,141** | 1,024 | 951 |
| LFM3 1.7B | **19,181** | 18,913 | 16,276 | 321 | **328** | 313 |
| Granite 4.0 H 350M | **40,274** | 32,467 | 23,920 | **810** | 616 | 554 |
| Granite 4.0 H 1B | **14,598** | 14,556 | 10,332 | **321** | 286 | 273 |
| Falcon-H1 0.5B | **27,484** | 23,257 | 18,108 | **606** | 418 | 418 |
| Qwen3.5 0.8B | 29,209 | **29,625** | 23,787 | **519** | 477 | 434 |
| Granite 3.1 1B A400M (MoE) | **37,098** | 33,634 | 28,064 | **745** | 638 | 592 |
| LFM2 8B A1B (MoE) | 11,484 | **14,303** | 10,709 | 343 | **370** | 350 |
| Mamba 2 130M (Q8_0) | **71,201** | 67,546 | 39,009 | **1,486** | 1,182 | 997 |
| Gemma 4 E2B (Q4_0) | 26,769 | **28,562** | 23,354 | 201 | **211** | 204 |
| Gemma 3n E2B | **15,352** | 7,553 | 7,839 | **187** | 176 | 157 |

Generation is ahead of the better llama.cpp build on 11 of these 17 models, by up to
45 percent (Falcon-H1). With OLMo 2 1B, Gemma 2 2B, Phi-4-mini, LFM3, LFM2 8B A1B and
Gemma 4 it is 1 to 7 percent behind CUDA. Prompts are ahead on 12 of the 17, and
furthest behind with LFM2 8B A1B (20 percent).

Apple M4 (MacBook Air, 24 GB, macOS 26.6), Metal in both engines, every model
and engine measured again for 0.7.8. SmaLLM is the best of six runs in two
rounds, three in one process, so that Metal's compiling of its shaders is not
timed. llama.cpp is the best of three rounds of `llama-bench`, which warms up
first, generating after the 512-token prompt (`-d 512`). Each run started after
half a minute of rest, since the Mac has no fan. Ollama is not on the Mac any
more: its numbers are 0.7.0's, when it made 7,017 and 322 tokens per second of
SmolLM2, 2,324 and 169 of Qwen3, 1,361 and 113 of Llama 3.2 1B, and 634 and
53.2 of Gemma 2. Since then the Mac generates slower with both engines:
0.7.0's own program makes 350 tokens per second of SmolLM2 now, where it made
461, and llama.cpp 318 where it made 336. 0.7.0, 0.7.3 and 0.7.8 are the same
to a token per second on all four.

| Apple M4 | Prompt: SmaLLM | llama.cpp | Generation: SmaLLM | llama.cpp |
|---|---|---|---|---|
| SmolLM2 135M | 9,476 | **9,600** | **350** | 318 |
| Qwen3 0.6B | **2,818** | 2,696 | 160 | **162** |
| Llama 3.2 1B | **1,538** | 1,475 | **116** | 110 |
| Gemma 2 2B | **729** | 694 | 48.3 | **52.8** |
| LFM2.5 350M | **5,050** | 4,617 | **336** | 299 |
| Granite 4.0 H 350M | **4,257** | 2,172 | **240** | 141 |
| Mamba 2 130M (Q8_0) | **9,954** | 4,117 | **411** | 201 |
| Mamba 370M (Q8_0) | **3,560** | 1,826 | **185** | 137 |
| Qwen3.5 0.8B | **2,400** | 2,042 | **131** | 130 |
| Granite 3.1 1B A400M (MoE) | **3,039** | 2,970 | **224** | 211 |

What a server holds after one request, with a 4,096-token context and one
request at a time. The first number is memory of its own (`RssAnon`, on the M4
`footprint`), the second the card's, on the RTX 5060 Ti with SmaLLM 0.7.8:

| | SmaLLM | llama.cpp CUDA | llama.cpp Vulkan | M4: SmaLLM | M4: llama.cpp |
|---|---|---|---|---|---|
| Llama 3.2 1B | 35 MB, 836 MiB | 304 MB, 1,112 MiB | 99 MB, 985 MiB | 126 MB | 270 MB |
| Gemma 2 2B | 54 MB, 1,866 MiB | 309 MB, 2,272 MiB | 98 MB, 2,161 MiB | 204 MB | 581 MB |

On the RTX 4070, Llama 3.2 1B takes 106 MB and 929 MiB with 0.8.5, 282 MB and
1,144 MiB with CUDA and 166 MB and 986 MiB with Vulkan. Batches of 2,048 tokens,
with which 0.8.5 reads long prompts, take 102 MiB of it. What the memory of its own
comes to after many answers is in [BENCHMARKS.md](BENCHMARKS.md#how-it-works).

In 0.7.0, Ollama reported 1,005 and 2,005 MB of the card's memory for the two.
The first answer of Llama 3.2 1B comes 1.7 seconds after the start (CUDA 1.7,
Vulkan 1.8), and Gemma 2 2B's after 3.5 (3.0 and 3.6). On the M4, 1.5 and 2.9
seconds (llama.cpp 1.3 and 2.3).

## Hardware

| | SmaLLM | llama.cpp | Ollama |
|---|---|---|---|
| x86 CPU | AVX2, AVX-VNNI, AVX-512 VNNI at 256 bits | AVX2, AVX-512, AMX and more | Yes (llama.cpp) |
| ARM64 CPU | NEON, dot product | NEON, dot product, i8mm, SVE, KleidiAI | Yes (llama.cpp) |
| RISC-V | Vectors of version 1.0, for registers of any size, not timed on a board yet | Vectors, and SpacemiT's matrix instructions | No builds |
| 32-bit ARM, LoongArch, POWER | Portable code | Kernels for each | No builds |
| Low-bit formats (Q2_K, Q3_K, IQ1 to IQ3) | SIMD on x86 and ARM64 | SIMD on x86 and ARM64 | llama.cpp's |
| GPU | Vulkan (tried on NVIDIA's cards, and on the Raspberry Pi 5's, where it is far slower than the CPU): plain models, mixtures of experts and hybrids. Metal: the same. The rest on the CPU | CUDA, HIP, Metal, Vulkan, SYCL, OpenCL, MUSA, WebGPU | CUDA, ROCm, Metal, Vulkan |
| NPU | None | Hexagon, OpenVINO, CANN | None |
| Split across machines | No | Yes (RPC) | No |
| Ready-made programs | Linux (x86-64, ARM64, ARMv7, ARMv6, RISC-V), macOS, Windows, FreeBSD, OpenBSD, NetBSD, DragonFly BSD and illumos. [PLATFORMS.md](PLATFORMS.md) has the systems it is built from source on | Linux (x86-64, ARM64, IBM Z), macOS on Apple silicon, Windows and Android (b13598) | Linux, macOS and Windows (0.40.25) |
| CPU affinity option | Yes (`--cpus`, Linux and Android) | Yes | No |
| Commands of `llama-server` and `llama-cli` | Taken as they are, for the options that both have, and the server's `LLAMA_ARG_` variables | Yes | No |
| Models by their place on Hugging Face | Yes (`hf.co/user/name:quantization`, `-hf`, `HF_TOKEN` for gated ones, `HF_ENDPOINT` for mirrors) | Yes (`-hf`) | Yes (`hf.co/...`) |
| Locking weights in memory | Yes (`--mlock`) | Yes (`--mlock`) | Yes |

## Models and formats

| | SmaLLM | llama.cpp | Ollama |
|---|---|---|---|
| Architectures | 190 of the 191 names of llama.cpp b13642, GPT-J included, which llama.cpp names but cannot run. The last one is `clip`, llama.cpp's encoder files, whose 104 kinds all run: 81 encoders of images and sounds, and 23 that speech models need | 191 names, including vision, audio and TTS, but no graph for GPT-J | Most popular families |
| Missing from SmaLLM | Gemma 4 with experts, the DSpark head of Inkling 2 | Has them, but GPT-J | Has some |
| Image input | Gemma 3, Gemma 3n, Gemma 4, SmolVLM, Llama 4, Qwen2-VL, Qwen2.5-VL, Qwen3-VL, Qwen2.5-Omni, Ling 3 VL, EXAONE 4.5, Youtu-VL, Phi-4-reasoning-vision, Inkling 2, Muse Glimmer and Muse Spark, DeepSeek-V4 and V4.1, GLM-4V and GLM-5.3-Flash, MiniCPM-V 2.5 to 4.7, MiniCPM-OCR 1.0, LFM2-VL, LFM3, D1-Omni, InternVL, Pixtral (with Mistral Small 3.1 and Ministral 3), LightOnOCR and LLaVA's graph (LLaVA 1.5 and 1.6, Yi-VL, MobileVLM and MobileVLM V2, moondream2, Granite Vision, GLM-Edge), Granite Vision 4.1, Nemotron, Kimi-VL, Kimi K2.5 and K3.1, PaddleOCR-VL, dots.ocr, DeepSeek-OCR and OCR 2, HunyuanOCR, Hy4, Step3-VL, dots3-note, MiniMax-M3, Reka Edge, SenseNova U1, Command A, MiMo-V2.5, Nemotron Omni, CogVLM and CogVLM2 (whose files need the converter fix in tools/reference/standard.patch), Mage-VL, Janus Pro, PNG and JPEG, on the CPU or on a Vulkan GPU. LLaVA 1.5's and Yi-VL's older files, which llama.cpp no longer loads, are read too. CLIP's class row and depth (LLaVA, Yi-VL, MobileVLM), MiniCPM-V's and MiniCPM-OCR's slices, Llama 4's pixel shuffle and tile separators, and DeepSeek-OCR's positions, GELU and padding follow the models and their processors, where llama.cpp departs from them. DeepSeek-OCR's rows match its own code in double precision to 1.000000, llama.cpp's 0.989, and come 1.3 times as fast. DeepSeek-OCR 2's match it to 1.000000 too, llama.cpp's 0.998, and come 1.06 to 1.09 times as fast. HunyuanOCR's match Tencent's code to 1.000000, llama.cpp's 0.996, and come 1.2 times as fast. Encoders keep their rows as floats against quantized weights, where llama.cpp rounds them to 8 bits: that way 31 of 51 encoders tried in Q8_0 leave a row of a photo or a sound under 0.95 of the float row. Encoding an image: 1.3 to 1.7 times as fast as llama.cpp's CPU build computing in floats from the same weights (SmolVLM 1.5, Qwen2.5-VL 1.7, Qwen3-VL 1.3). Against its 8-bit rows SmaLLM takes the same time with SmolVLM's encoder, 12 percent less with Qwen2.5-VL's and 28 percent more with Qwen3-VL's. With Gemma 3's in 16-bit floats it is 1.15 times as fast | Those, and MiniCPM-V and others, on GPUs too | For some models |
| Audio input | Through Whisper's encoder: Ultravox, Voxtral, Qwen2-Audio, Qwen2.5-Omni, GLM-ASR, Higgs Audio, MERaLiON and Music Flamingo. Qwen3-ASR, Gemma 4 (a Conformer), LFM2.5-Audio, D1-Omni, Granite Speech and Nemotron (NVIDIA's FastConformer and Parakeet), LFM3, Muse Spark, Gemma 3n (which llama.cpp has no graph for), VibeVoice-ASR, dots3-note, MiMo-V2.5, Nemotron Transcribe, Fish Realtime, Cohere Transcribe 2 (sounds of any length, where llama.cpp's server takes 35 seconds) and Voxtral Realtime (which transcribes as it hears) through their own. Encoding a sound: 1.4 times as fast as llama.cpp's CPU build with Ultravox's encoder in 16-bit floats, and with Voxtral's in Q8_0 1.4 times as fast as llama.cpp computing in floats, 15 percent slower than its 8-bit rows | Those, and the encoders of Gemma 3n, Granite Speech, LFM and others | For some models |
| Text to speech | All 15 of llama.cpp's synthesizers through their mmproj files: Kokoro, tiny-voca, Pocket TTS and Phonon, Qwen3-TTS, VoxCPM2, ZONOS3, Chatterbox Turbo, Fish S2 Pro, Drama 3, Reverb (whose last passes lean on the voice, as its own code has it and llama.cpp not yet), LFM3-Omni, Soprano, songs with YuE2 and MiniMax Music 3, and Moshi's Hibiki, which speaks while it listens to a recording. LFM3-Omni also answers a conversation aloud (`smallm run --speech`). Eight of them clone a voice from a recording, and four of those read its words too. OuteTTS 0.2 and 0.3 speak through the WavTokenizer vocoder. The ten measured are 1.1 to 1.8 times as fast as in llama.cpp ([BENCHMARKS.md](BENCHMARKS.md#speed)) | The same 15, through libmtmd. OuteTTS until August 2026 | For some models |
| Weight formats | 31: every common one, NVFP4, Q1_0, Q2_0, PTQ1_0 and F8_E4M3 included, bit-exact with ggml, and Prism ML's PQ2_0 | The same without PQ2_0, which Prism ML's fork has | Same as llama.cpp |
| Weights stored times a Hadamard matrix (Bonsai 2) | Any matrix, on the CPU | In eight architectures, on GPUs too | For some models |
| Decision models | The same 18 kinds, with images and sounds | 18 kinds, some with videos | No |
| Models in several files | Yes, downloaded and loaded | Yes | Yes |
| Tokenizers | SentencePiece, BPE (71 families), WordPiece, Unigram, RWKV, PLaMo 2, Carbon's for DNA. Composes characters (NFC) for all 18 families whose own tokenizers do. Splits the text of Falcon 3 and H1, GigaChat, Laguna, Youtu, Cohere's Tiny Aya and North, Granite 3, Phi-3 and Phi-4 as in training | Same, but composes for one of those 18, and makes other tokens for the rest at some places | Same |
| Embeddings | BERT, nomic-bert, Jina's, ModernBERT, EuroBERT, NeoBERT, EmbeddingGemma, Qwen3-Embedding, and any decoder with a chosen pooling. Many texts are read at once, on graphics cards too | The same | Yes |
| Reranking | Yes | Yes | No |

## Generation

| | SmaLLM | llama.cpp | Ollama |
|---|---|---|---|
| Chat formats | Jinja engine that runs the model's template, and 16 built in | Jinja engine, and 54 built in | Go templates per model |
| Samplers | Temperature, top-k, top-p, min-p, typical, top-n-sigma, XTC, dynamic temperature, Mirostat, DRY, adaptive-p, penalties, logit bias, in any order | The same | Most of llama.cpp's |
| Grammar and JSON schema | GBNF, also from a trigger on (a token or a word), and JSON schema | GBNF, also from a trigger on (a pattern as well), and JSON schema | JSON schema |
| Tool calls | Yes, syntax learned from the model's template, and held to the tools' schemas | Yes, held to the schemas in most syntaxes | Yes |
| Reasoning kept separate | Yes, by marks learned from the model's template | Yes, the same | Yes |
| Speculative decoding | Lookup and the multi-token prediction of Qwen3.5 and NemoChonk (on by default), grammar, draft model, EAGLE-3, DFlash and three kinds made from it, Gemma 4's assistant | Draft model, EAGLE-3, DFlash and three kinds made from it, multi-token prediction of 20 architectures, five kinds of lookup | Draft models |
| LoRA, control vectors | Yes, with scales per request, and adapters that tokens turn on (aLoRA). On graphics cards through Vulkan | Yes, the same | No (0.40 refuses adapters) |
| Key/value cache | 32- or 16-bit floats, 8- or 4-bit integers, allocated on demand. On graphics cards 16-bit floats, and through Vulkan 8- or 4-bit integers | Down to 4-bit, reserved up front | 16, 8 or 4 bits |
| Save and restore a session | Yes | Yes | No |
| Full context | Keeps the start or slides, keys rotated | Context shift | Truncation or shift |
| Token probabilities | Yes, and scoring a prompt (`echo`) | Yes | Yes |
| Sampling defaults from the model file | Yes | Yes | Own model parameters |
| Thinking switch | Yes, learned from the model's template | Yes | Yes |
| Earlier reasoning in a chat | Kept where the template allows it, with a switch | The same | As the template does by itself |

## Server and tools

| | SmaLLM | llama.cpp | Ollama |
|---|---|---|---|
| OpenAI chat and completions, streaming | Yes | Yes | Yes |
| Other APIs | OpenAI Responses, embeddings, rerank, Anthropic Messages, Ollama, llama.cpp's own (`/completion`, `/infill` for code and others), transcription, conversations and live transcripts in real time (`/v1/realtime`), in which the server can find the turns (`server_vad`), and speech at `/v1/audio/speech` and `/tts` with every model that speaks, streamed, in named and cloned voices | The same, without Ollama's and without `server_vad` | Its own, Anthropic Messages, OpenAI Responses, transcription, speech |
| Parallel requests | Yes, in shared batches (`--parallel`, 4 by default), with answers that do not depend on what else runs | Yes (slots, continuous batching) | Yes |
| The same answer to the same request every time, with its prompt in the cache | Yes (`--repeatable`, or in a request) | Not promised, `cache_prompt: false` reads all of it again | Seed only |
| Several answers to one request (`n`) | Yes | Yes | No |
| Several models, loaded on demand, and unloaded when nobody uses them | Yes (`smallm serve a.gguf b.gguf`, or all that are downloaded, and `--unload-after`) | Yes | Yes |
| Unloading some when the memory has no room for another | Yes, for memory and graphics cards (`--models-memory-margin`) | For graphics cards (`--models-memory-margin`) | Yes |
| Loading and unloading them by request, with events of what becomes of them | Yes, llama.cpp's requests (`/models/load`, `/models/unload`, `/models/sse`), and Ollama's `keep_alive` | Yes | `keep_alive` |
| Downloading, copying, deleting and making models over the network | Yes (Ollama's `/api/pull`, `/api/copy`, `/api/delete` and `/api/create`, llama.cpp's `POST` and `DELETE /models`), from Hugging Face or of files that the client sends | Downloading and deleting, from Hugging Face | Yes, also from its own registry |
| Options of their own for the models of a server | Yes (`--models-preset`, llama.cpp's file, and Modelfiles) | Yes (`--models-preset`) | Yes, Modelfiles |
| Models with a system message, settings and adapters of their own | Yes, Modelfiles, for the command line and jobs as well | Settings and adapters, for a server | Yes, Modelfiles |
| Web UI, metrics | Metrics (`/metrics`) | Both | Desktop app |
| Jobs from a file that go on after a crash or a power cut, with the same results | Yes (`smallm batch`) | No | No |
| Tells a program that hangs from one that takes long | Yes (`/health`, systemd's messages, `--stall-limit`) | `/health` says that it runs | No |
| Model download | Hugging Face, checksummed, also when a client asks for it (`/api/pull`) | Hugging Face | Own registry and Hugging Face |
| Quantize | Yes, to all 36 types, and it measures the importance of weights. The files are the same as llama.cpp's | Yes | Quantize on create |
| Convert from other formats | Hugging Face's, for 65 families of language models and LoRA adapters for them (`smallm convert`). The files are the same as llama.cpp's | Hugging Face's, for nearly every family that it runs, their encoders and LoRA adapters | Yes |
| Perplexity and evaluation | Perplexity, KL divergence, HellaSwag, WinoGrande, multiple choice | The same | No |
| Benchmark | `bench`, with a per-stage profile | `llama-bench` | Timings only |
| C API | Yes, with images and sounds from files or memory | Yes, with libmtmd for media | No, HTTP only |
| Bindings | Python | Many, mostly community | HTTP clients |

## Summary

**Ahead:** memory (7 to 156 times less of a process's own on CPUs, 2 to 9
times on GPUs), size (85 percent of llama.cpp's CPU libraries, about a quarter
with its server), and prompts. Those are about 1.6 times as fast on average on
x86, and 1.4 to 7 times on ARM's Q4_K_M and low-bit files. On GPUs they are ahead
of the best llama.cpp build on 18 of 22 measurements of plain models, on 15 of
20 of mixtures of experts and hybrids on NVIDIA's cards and on all 6 on the M4,
and of Ollama on all 16 it was measured on.
Generation is ahead of llama.cpp's release on 27 of 29 models and formats on
x86 and level on one, on 13 of 14 on the A733 and level on one, on all 8 on the Raspberry Pi 5,
and with four clients. Encoders of images and sounds are ahead on all 16 measured
on x86, 1.46 times as fast on average, and on all 11 on the Raspberry Pi 5, 1.1 to
5.1 times as fast. On NVIDIA's cards generation is ahead of the best
llama.cpp build on 15 of 18 measurements of plain models, by 2 to 34 percent, and
of Ollama on all 12, and on 15 of 20 of mixtures of experts and hybrids, by up to 45
percent. Where a card is behind a slow bus, as two of the three are, only the most
likely tokens' logits cross it. On the M4 it is ahead on Llama 3.2 1B, SmolLM2 and all
six hybrids and mixtures.

**At parity:** generation against Ollama and a tuned llama.cpp on x86 (1.04
times as fast as either on average, ahead of Ollama on 20 of 28 there, and on 14
of 15 on ARM and level on one). Architectures (all 191 names, and
all 104 kinds of encoder files that one of them stands for), every common weight
format, tokenizers, chat templates, tools, grammars and JSON schemas, samplers,
speculative decoding, LoRA and control vectors, the OpenAI, Anthropic and Ollama
APIs, requests at the same time, several models in one server, embeddings and
reranking, reasoning output, and full-context handling.

**Behind, ordered by how much each blocks users:**

1. Encoders of images and sounds that are neither a transformer nor a Conformer,
   which do most of their work on the CPU, and synthesizers, which do all of it
   there. The others run on graphics cards through Vulkan, but not on Apple's.
2. Models that run on the CPU, also where there is a GPU: RWKV, sparse
   attention and T5's encoder, and on Apple's GPUs Gemma 3n and 4, latent
   attention, text encoders, media, and models with LoRA adapters. Experts
   with adapters stay on the CPU beside any GPU. Low-bit formats other than
   MXFP4 take more of a GPU's memory than their files.
3. No NPU backend, and GPUs other than NVIDIA's and Apple's were not tried,
   but for the Raspberry Pi 5's, which computes right but far slower than the
   board's CPU, as llama.cpp's Vulkan build does.
4. Converting models of rarer families, encoders and adapters from Hugging Face's format.
5. Generation on GPUs with LFM3, the two smaller mixtures of experts and
   Gemma 4, 2 to 10 percent behind CUDA on an RTX 5060 Ti, and the prompts of
   gpt-oss (33 percent), Mamba 2 130M (12), LFM2 8B A1B (8) and Gemma 4 (4).
   On an RTX 4070, generation also with OLMo 2 1B, Gemma 2 2B and Phi-4-mini, 1 to
   6 percent, and LFM2 8B A1B's prompts (20).
   On the M4, generation with Gemma 2 2B (9 percent) and Qwen3 0.6B (1), and
   SmolLM2's prompts (1).
6. Generation against the faster of Ollama and a tuned llama.cpp on x86, on
   one thread (2 percent) and on 8 with IQ1 (17 percent), IQ2_XXS and Q2_K
   (7), gpt-oss (5), and Q3_K_M, Gemma 4, IQ2_M and Phi-4-mini (1 to 3).
7. Q4_0 prompts on ARM (7 percent on two cores).
8. The first answer after a start on a GPU with Gemma 2 2B (3.5 seconds
   against CUDA's 3.0). Llama 3.2 1B's is level, at 1.7.

The rest of the encoders on GPUs, NPUs, splitting models across machines, and the
models that do not run on GPUs yet are next ([TODO.md](TODO.md)).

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
