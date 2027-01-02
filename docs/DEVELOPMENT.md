# Developing on single-board computers

SmaLLM is built for small machines, and most of what is left to learn about
its speed can only be learned on one. This page says what is known, what to
measure first on a board, and the open questions a board can answer. The
rules for changes and the map of the files are in
[CONTRIBUTING.md](CONTRIBUTING.md).

## Where things stand

SmaLLM is developed on an x86-64 desktop, an Intel Core i7-14700K. The
first ARM board was measured on 2026-11-24: an Allwinner A733 (results
below). The second was a Raspberry Pi 5, on 2026-12-08, with its GPU. CI
runs every NEON kernel against the portable one on ARM runners, and the
engine matches llama.cpp on real models there.

- **Kernels.** AVX2, AVX2 with VNNI (Intel's and AVX-512's), NEON, and NEON
  with the dot product extension. The RK3588's cores have that extension, so
  expect the engine to report `neon+dotprod`.
- **Two routes through a quantized matrix** (see `src/model/matmul.rs`).
  The direct route takes one vector at a time, which is generation. Tiles
  take a batch of 8 or more vectors, which is prompt reading, with 4 rows
  per tile on NEON, met by four vectors at a time with the dot product
  extension.
- **Threads.** Generation runs on the performance cores, prompts on every
  physical core. `default_threads` and `default_batch_threads` in
  `src/threads.rs` count them, by `cpu_capacity` on Linux, among the CPUs
  in the process's affinity mask. Physical cores are told apart by their
  sibling lists, since some boards number each cluster's cores from zero.
- **Memory.** The key/value cache keeps 16-bit floats, or 8- or 4-bit
  integers with `--cache-type q8` or `q4`, and grows in chunks of 256
  positions as the context fills. Recurrent models (Mamba, RWKV)
  keep a fixed state plus one saved copy of it.

The desktop's numbers against llama.cpp are in the README.

0.6.1 was measured on the A733 (see "0.6.1" below), and 0.8.5 on both boards. All
tests passed on both on 2027-01-02, the ones against real models too. Only the two
largest models were left out on the Raspberry Pi 5.

## Measure first

Nothing below is worth changing until it is measured on the board.

```sh
cargo build --release
lscpu                                    # which cores, which features
smallm pull bartowski/SmolLM2-135M-Instruct-GGUF
smallm pull bartowski/Llama-3.2-1B-Instruct-GGUF
smallm bench SmolLM2-135M                # check the 'engine' line
smallm bench SmolLM2-135M --profile
smallm bench Llama-3.2-1B --profile
cargo test --release --lib kernel_speed -- --ignored --nocapture
```

`kernel_speed` prints, for every weight format, picoseconds per weight of
the direct kernel, of filling a tile, and of the tile kernel, and on NEON
with the dot product extension of the tile kernel for four vectors at once
(`tile4`, per weight and vector). Then the Q4_0 tile kernel against a whole
batch of 64 vectors, and the direct kernels over a matrix too large for
the caches, as generation reads it. On the desktop the tile kernel takes 6
to 8, the fill 20 to 30, and the direct kernels 21 to 47. The same numbers
on the board decide most of what follows.

Then compare with llama.cpp and Ollama, the way
[tools/reference/README.md](../tools/reference/README.md) describes. On a
board, keep the engines on the fast cores and start each run cool:

```sh
python3 tools/reference/speed.py --smallm target/release/smallm \
    --llama llama-b12858 --tuned --cpus 6,7 -t 2 -p 128 --cool 62 model.gguf
```

Run the tests on the board too. The golden tests want model files:

```sh
SMALLM_TEST_MODELS=~/.local/share/smallm cargo test --release --workspace
```

Keep large models on disk, not in `/tmp`, which is often memory.

## First board: Allwinner A733

Orange Pi Zero 3W with an Allwinner A733: 2 Cortex-A76 cores at 2.0 GHz
(cpu6 and cpu7) and 6 Cortex-A55 cores at 1.8 GHz (cpu0 to cpu5), the dot
product extension but no i8mm, 12 GB of LPDDR5, an SD card reading about 65
MB/s, and Armbian's 6.6 vendor kernel. Measured 2026-11-24 with SmaLLM
0.3.0, which picked the `neon+dotprod` kernels, against llama.cpp v0.9.0
built on the board.

Matched runs, same lengths, prompt and generation on the two A76 cores, 2
threads, tokens per second:

| Model (format) | Prompt: SmaLLM | Prompt: llama.cpp | Generation: SmaLLM | Generation: llama.cpp | SmaLLM, prompts on 8 cores |
|---|---|---|---|---|---|
| LFM3-1.7B (Q4_0), 128 prompt, 64 generated | 12.5 | 44.5 | 7.4 | 8.0 | 18.3 |
| Nemotron 3.5 Bolt E4B (Q4_K_M), 64 prompt, 32 generated | 8.4 | 8.3 | 2.7 | 2.5 | 12.6 |

Anonymous memory: SmaLLM 12 to 21 MB, llama.cpp 1.3 GB (LFM3) and 6.8 GB
(Nemotron). Pinning the generation threads to the A76s changed nothing:
the scheduler already keeps them there.

Measured again after 0.3.0, against llama.cpp b12711 (its prebuilt
`ubuntu-arm64` build, which picks its `armv8.2_2` CPU variant here). Both
models with a 128-token prompt and 64 generated tokens on the two A76
cores, the engines alternating, each run started under 62°C, best of three.
The rounds agreed to within 1 percent.

| Model (format) | Prompt: SmaLLM | Prompt: llama.cpp | Generation: SmaLLM | Generation: llama.cpp |
|---|---|---|---|---|
| LFM3-1.7B (Q4_0) | 12.8 | 44.6 | 7.5 | 8.7 |
| Nemotron 3.5 Bolt E4B (Q4_K_M) | 8.9 | 8.5 | 2.8 | 2.7 |

This llama.cpp generates Q4_0 faster than the build measured first (8.7
against 8.0), which doubles the Q4_0 generation gap.

Findings:

- **Q4_0 prompt reading is 3.6 times slower than llama.cpp.** About 96
  percent of the prompt time is in the matrix multiplies (feed-forward up
  48, down 26, query, key and value 17). The batch size is not the cause:
  32, 64, 128 and 256 give 17.7, 18.8, 18.0 and 16.3 tokens per second on 8
  cores, so packing tiles per batch is not the main cost. llama.cpp's Q4_0
  GEMM for this CPU keeps a block of 4 rows by 4 tokens of 32-bit
  accumulators and uses `sdot` by lane, so each loaded weight register
  serves four tokens. The NEON tile kernel's register blocking is the first
  place to look. (Done: see "After the NEON work" below.)
- **Generation is memory-bound, and Q4_0 falls behind.** Against the build
  measured first, Q4_0 was 7 percent behind (7.4 against 8.0) and Q4_K_M 8
  percent ahead (2.7 against 2.5). Against b12711, Q4_0 is 14 percent
  behind (7.5 against 8.7) and Q4_K_M 4 percent ahead (2.8 against 2.7). On
  Q4_0, SmaLLM reads weights at about 7.7 GB/s, so the Q4_0 matrix-vector
  kernel leaves bandwidth unused. In LFM3's generation profile the
  feed-forward up projection takes 40 percent, down 21, the logits 18 (a
  tied 128,000 by 2,048 Q6_K embedding, about 215 MB per token) and query,
  key and value 13. (Closed below: both engines now sit near the board's
  memory limit.)
- **Prompts on every core pay off.** On mixed cores the work-claiming pool
  read Nemotron's prompt 46 percent faster on 8 threads than on 2 (12.6
  against 8.4). llama.cpp got slower when the A55s joined. This is a
  strength to keep.
- **Thread counts were wrong** in 0.3.0. The A76s report `core_id` 0 and 1
  in package 0, like the first two A55s (their `cluster_id` is 1), and were
  counted as their hardware threads. SmaLLM counted 6 physical cores
  instead of 8 and read prompts on 6 threads: 15.6 tokens per second on
  LFM3's 128-token prompt, against 18.3 with `--threads-batch 8`. The fast
  core count came out right only by chance. Thread counts also ignored the
  affinity mask: under `taskset -c 0-5` (the six A55s) SmaLLM still found
  two fast cores and generated on 2 threads, where 6 was right. Both are
  fixed in 0.4.0.
- **A prompt batch of 64 does not pay here.** The first runs showed 64 6
  percent faster than 32 (18.8 against 17.7 tokens per second), but those
  runs followed each other and heated the board. Alternated, each started
  under 62°C, best of three on all 8 cores, a 128-token prompt: LFM3 read
  19.3 tokens per second at both sizes, and Nemotron 11.9 at 32 against
  11.5 at 64. 64 took 4.7 MB (LFM3) and 6.4 MB (Nemotron) more. ARM kept
  32, and x86, where 64 is faster, moved to 64 (in 0.4.0). The faster
  NEON kernels below changed that, and ARM moved to 64 as well.
- **Heat decides back-to-back measurements.** The A76 cluster starts idle
  injection at 70°C (`cpub_idle_zone`) and throttles at 90°C, and the board
  idles at 60°C with its fan at full speed. One run of a 128-token prompt
  takes it to 81 to 84°C. Over a series of runs without pauses, LFM3's
  generation fell from 7.4 to 6.2 tokens per second. Alternate what is
  compared, and start each run at the same temperature: wait until
  `/sys/class/thermal/thermal_zone0/temp` is under 62000.
- **Storage.** Weights are mapped, so under memory pressure their pages are
  dropped and read again from the card: Nemotron's 6.2 GB takes about 95
  seconds at 65 MB/s. `--mlock` (opt-in, added in 0.4.0) keeps the
  weights in memory instead. It needs a locked-memory limit as large as the
  file, and the board's is 8 MB (`ulimit -l`), so a service needs
  `LimitMEMLOCK=infinity`. A cold start is fine: LFM3's first token
  (1.05 GB of weights) took 18.7 seconds straight off the card through page
  faults, against 16.1 to read the file in order and 1.2 warm. Since then a
  thread reads the weights ahead in the order of their use, see
  [Cold starts from an SD card](#cold-starts-from-an-sd-card).
- **Thinking costs a lot here.** At about 7 tokens per second on two A76
  cores, LFM3 reasons for tens of seconds before every answer. 0.3.0 had no
  switch to turn that off. `--think off` does now (added in 0.4.0).
  `--max-tokens` counts reasoning tokens too, so a small limit can end
  before the answer starts.
- **Sampling settings in the file were ignored** in 0.3.0. Nemotron 3.5
  Bolt E4B's file asks for temperature 1.0, top-k 64 and top-p 0.95, where
  SmaLLM used its own 0.8, 40 and 0.95. They are the defaults now.
- **The GPU would not help generation.** The PowerVR BXM-4-64 (vendor DDK
  24.2) measures 5.27 GB/s and 37 GFLOPS with clpeak at its 600 MHz, below
  the CPU's 8 GB/s. Its Vulkan shader compiler fails on 16-bit storage
  (llama.cpp's kernels stop at `createComputePipeline: ErrorUnknown`), and
  it has 16 KB of shared memory, a subgroup size of 1 and no integer dot
  product. A Vulkan backend meant for board GPUs needs 32-bit storage
  fallbacks and small shared-memory tiles.
- **The NPU does not fit language models.** The VeriSilicon VIP9000's
  runtime (VIPLite) runs only NBG graphs, compiled ahead of time on an x86
  PC with VeriSilicon's ACUITY tools, with static shapes and no key/value
  cache. Language models stop at SmolLM2 in 16-bit integers with a 32-token
  window, so it suits vision models, not SmaLLM's.

### After the NEON work

Measured 2026-11-25 as above: a 128-token prompt and 64 generated tokens on
the two A76 cores, 2 threads, the engines alternating, each run started
under 62°C, best of three, against llama.cpp b12711. Tokens per second:

| Model (format) | Prompt: SmaLLM | Prompt: llama.cpp | Generation: SmaLLM | Generation: llama.cpp |
|---|---|---|---|---|
| LFM3-1.7B (Q4_0) | 40.6 | 44.6 | 8.8 | 8.7 |
| Nemotron 3.5 Bolt E4B (Q4_K_M) | 15.0 | 8.5 | 2.9 | 2.7 |

On all 8 cores, its default for prompts, SmaLLM reads LFM3's prompt at
50.3 tokens per second and Nemotron's at 19.1 (19.3 and 11.9 before).
Nemotron's rounds varied, 11.7 to 15.0 for SmaLLM and 8.0 to 8.5 for
llama.cpp: with llama.cpp's 6.8 GB and a 6.2 GB file on a 12 GB board, the
mapped weights were partly read again from the card.

What changed, with `kernel_speed` on one A76 in picoseconds per weight:

- **Four vectors per pass over a tile.** `sdot` by lane repeats four bytes
  of one vector across the register, so each weight register loaded serves
  four vectors. With signed tiles (below), Q4_0's tile kernel went from
  99.7 to 38.1 per weight and vector.
- **Signed tiles.** `sdot` multiplies signed bytes, so zero points come off
  the weights at fill time, and most formats lose the offset pass that
  x86's unsigned byte multiply needs.
- **32 columns per scale.** Formats with one scale per 32 weights or more
  sum 32 columns as integers before they scale: 38.8 to 28.5.
- **One `sdot` chain per vector.** The A76 forwards `sdot`'s accumulator: a
  dependent `sdot` issues the next cycle, and four chains reach two per
  cycle (by lane and mixed with other work, about 1.74). Two chains per
  vector, added at the end, only cost the additions: 28.5 to 27.0.
- **Row kernels four blocks at a time** for the 32-weight formats. Four
  block sums go into one register, four scales are gathered through general
  registers and converted together, and a format's bias comes out in
  integers through the activations' sums. Q4_0 went from 119 to 76 in the
  cache and from 121 to 85 from memory.
- **Q6_K's row kernel** merges its 6-bit values with shifts that insert
  (`sli`, `sri`) and scales four sub-blocks with one multiply-add: 152 to
  110 in the cache, 160 to 125 from memory. The tied output layers of
  Q4_K_M files and LFM3 use it.
- **Tile fills** store four rows' columns with one `st4` and the scales and
  offsets as whole registers: Q4_0 162 to 123, Q8_0 144 to 99.
- **The next tile's rows are prefetched** while the current tile meets the
  batch, since four rows read at once are four streams.
- **NEON attention, softmax, gates and quantizing.** These were still the
  portable loops, and took 9 percent of a prompt token. Widening the 16-bit
  keys and values with `fcvtl` (four per instruction, where the portable
  conversion takes several instructions per value) took attention from
  1.52 to 0.38 ms per prompt token. The SiLU gate went from 0.39 to 0.26
  ms, and quantizing from 0.40 to 0.32, both now held back by streaming the
  batch's 7680-wide activations through memory. Generation gained too:
  8.6 to 8.8 tokens per second.
- **Tiles in sets.** The Q4_0 tile kernel runs at 26.5 picoseconds per
  weight and vector with four vectors in the nearest cache, but 29.2 to
  29.5 against a batch of 64 vectors of 2048 columns, whose 128 KB of
  activations come from the second-level cache. A thread now fills up to
  three tiles, as many as fit in 32 KB, and passes each group of four
  vectors over all of them: 28.0 with two tiles, 27.6 with three. About 1
  percent on LFM3's prompt.
- **Zeroing sums with `fmov` from `xzr`.** `movi` takes a slot on the vector
  pipes, and a bare copy of the tile kernel's step ran 4 percent faster
  with `fmov`. In the real kernel it gave 27.0 to 26.6. Elsewhere (the row
  kernels, Q6_K's tile kernel) the assembly kept the compiler from moving
  it and cost more than it saved, so only the paired tile loops use it.
- **A batch of 64 on ARM too.** With the faster kernels, LFM3 reads a
  128-token prompt at 37.0 tokens per second at 64, against 34.7 at 32 and
  35.9 at 128 (best of two), for 4.7 MB more.

Findings:

- **Generation is at the memory limit.** The board reads 9.9 GB/s with one
  core or two, and 8.2 with all eight. LFM3 reads 1.07 GB per generated
  token, so no engine passes about 9.2 tokens per second here. Both are
  close. A faster kernel shows on one core, and on chips with more
  bandwidth.
- **One stream beats several from memory.** Four rows of Q4_0 read at once
  were 20 percent faster than one row from the cache, but 20 percent slower
  from memory (Q8_0: 55 percent slower). Prefetching ahead within the rows
  changed nothing. Prefetching the next group of four rows recovered Q4_0
  but not Q8_0. So the row kernels read one row at a time.
- **The batch's activations cost 5 to 15 percent.** The Q4_0 tile kernel
  runs at 27.0 with four vectors in the nearest cache, 28.3 against 64
  vectors of 2048 columns, and 32.1 against 64 vectors of 7680 columns
  (LFM3's feed-forward down). Sharing each group of vectors between 2 or 4
  tiles gained nothing at 2048 columns. Splitting the columns of wide
  matrices is what is left there.
- **Tried and dropped.** Splitting the columns of wide matrices, so that a
  tile of LFM3's feed-forward down fits the nearest cache, made that
  multiply 36 percent slower (6.7 to 9.2 ms per token): its rows were then
  read in halves 4 KB apart, which stream badly. Spreading the next tile's
  prefetches over the passes, instead of asking for them at once, changed
  nothing. Prefetching activations a few steps ahead inside the tile
  kernel made it slower everywhere, 26.6 to 28.6 even in the cache.
- **Per core, the gap is the same.** On one A76, SmaLLM reads LFM3's prompt
  at 21.1 tokens per second and llama.cpp at 22.8. Both scale by 1.9 to
  two cores. What is left: interleaving four vectors' activations, 16
  bytes of each in turn, so that a pass reads one stream instead of four
  (27.2 against 27.8 in a test, 2 to 3 percent of the multiplies), and
  doing the tile fill inside the passes over the previous tiles. The fill
  is limited by its stores, the passes by the vector pipes, so they could
  overlap: about 3 percent.
- **The rest of the prompt gap is in the multiplies.** LFM3 spends about
  32 picoseconds per weight and vector on each core in its multiplies. The
  tile kernel accounts for 28 to 32 of that, the fill for 1.9 at a batch
  of 64, and the rest is threads and memory. The fill is limited by its
  stores, 192 bytes per block of four rows: the A76 writes 16 bytes per
  cycle into its nearest cache with `stp` or `st1`, and 10.7 with `st4`.
  In a copy of the loop, its loads, stores and arithmetic barely
  overlapped, and storing through shuffles and `st1` instead of `st4`
  gained nothing.

### 0.6.1

Measured 2026-11-30 on the A733, against llama.cpp b12858 and Ollama 0.40.18.
[PARITY.md](PARITY.md) has the tables.

- **Measure what ships.** The ready-made 0.5.0 program read LFM3's prompt at
  17.9 tokens per second where a build from source read 41.0. Releases are
  built with less inlining, and that had turned an array's `map` in the tile
  kernel into a function call per 32 columns. A build from source uses the
  same setting now, and `tools/check_kernels.py` looks for calls in kernels.
- **Offsets were half of Q4_K's time.** Its tile kernel took 49.1 picoseconds
  per weight and vector, and Q4_0's 27.2. The difference was a pass of its
  own for the offsets, with every offset loaded again for each vector. The
  two halves of 32 columns share theirs, so one multiply-add in the main loop
  does the same work: 30.2. Llama 3.2 1B's prompts went from 39 to 54 tokens
  per second, Nemotron's from 15 to 19.5. Ollama's build of llama.cpp reads
  Q4_K_M prompts 1.4 times as fast as llama.cpp's own release here, which is
  how the gap was found.
- **The order of operations matters on an A76.** It looks ahead 128
  instructions, about one pass of 32 columns for four vectors. Scaling the sums
  by one more dependent operation made Q4_0 7 percent slower.
- **Low-bit formats had no kernels.** Row kernels, picoseconds per weight
  before and after: Q2_K 522 and 111, Q3_K 621 and 167, IQ3_XXS 793 and 272,
  IQ3_S 782 and 375, IQ2_S 752 and 257, IQ2_XS 873 and 245, IQ2_XXS 838 and
  218, IQ1_S 667 and 217, IQ1_M 781 and 296.
- **A load that covers several fresh stores waits** for all of them to reach
  the cache. Building a register through a small array costs more than
  joining its parts in general registers.
- **`--cache-type q8` is free here.** Qwen3 0.6B with a 1,500-token prompt
  reads 44.1 and generates 13.0 tokens per second, and 43.4 and 12.9 with
  16-bit floats, in 116 MB instead of 206 MB.
- **Four clients at once** compute rather than wait for memory. A row kernel
  that unpacks a row once for four vectors takes 60 picoseconds per weight and
  vector for Q4_K where four single calls take 89: 18.3 tokens per second
  together, 13.9 before, llama.cpp 17.8.
- **All 8 cores** read Q4_K_M prompts 1.4 times as fast as the two A76s, 70.7
  against 53.6 for Llama 3.2 1B. llama.cpp now gains from them too.

### 0.7.0

The same method, with 2 threads on the A76 cores. Prompt and generation, in
tokens per second:

| Model | SmaLLM | llama.cpp | Ollama |
|---|---|---|---|
| Llama 3.2 1B | 55.5 / 11.6 | 29.2 / 10.2 | 43.0 / 10.8 |
| Qwen3 0.6B | 103 / 20.6 | 66.1 / 16.9 | 80.8 / 17.4 |
| SmolLM2 135M | 413 / 60.7 | 120 / 55.8 | 131 / 56.8 |
| Qwen3.5 0.8B | 81.2 / 15.3 | 49.0 / 12.7 | 59.4 / 13.1 |
| LFM2.5 350M | 179 / 38.3 | 110 / 34.1 | 144 / 35.5 |
| Granite 4.0 H 350M | 142 / 31.8 | 95.4 / 25.5 | 111 / 25.8 |

Against 0.6.1, best of three in turns: Llama 3.2 1B 55.1 and 11.7 (0.6.1 55.6
and 11.7), Granite 3.1 1B A400M 105.5 and 29.4 (105.2 and 29.4), Gemma 4 E2B 72.1
and 6.5 (the same) and Mamba 2 130M 326 and 51.3 (326 and 51.6). Four clients of
Llama 3.2 1B get 18.3 tokens per second together in 41 MB of own memory,
llama.cpp 17.9 in 1,377 MB.

### 0.7.8

The same, with 0.7.8's published ARM64 program from the release dry run:

| Model | SmaLLM | llama.cpp | Ollama |
|---|---|---|---|
| Llama 3.2 1B | 53.7 / 11.6 | 29.2 / 10.1 | 43.1 / 10.8 |
| Qwen3 0.6B | 101 / 20.6 | 66.2 / 16.8 | 80.6 / 17.3 |
| SmolLM2 135M | 412 / 60.8 | 120 / 55.7 | 131 / 56.8 |
| Qwen3.5 0.8B | 80.7 / 15.5 | 48.8 / 12.7 | 59.3 / 13.1 |
| LFM2.5 350M | 179 / 38.2 | 110 / 33.7 | 144 / 35.6 |
| Granite 4.0 H 350M | 141 / 31.9 | 95.2 / 25.5 | 112 / 25.6 |
| Gemma 3 270M | 432 / 31.9 | 139 / 31.8 | 148 / 31.7 |
| Falcon-H1 0.5B | 86.0 / 23.4 | 57.2 / 18.3 | 68.5 / 18.6 |

Against 0.7.3, best of three in turns, the same within about 1 percent: Llama
3.2 1B 54.1 and 11.6 (0.7.3 54.7 and 11.6), Granite 3.1 1B A400M 105 and 29.6
(105 and 29.5), Gemma 4 E2B 71.7 and 6.5 (71.4 and 6.5) and Mamba 2 130M 325
and 51.4 (324 and 51.4). Four clients of Llama 3.2 1B get 18.4 tokens per
second together in 40 MB of own memory, llama.cpp 17.9 in 1,377 MB. The board
restarted three times under full load that night, during the measurements and
a run of the tests, so the runs were done again; power or heat, since the
logs are kept in memory and were lost with each restart.

### 0.8.1

The published ARM64 programs of 0.7.8, 0.8.0 and 0.8.1, Llama 3.2 1B on the
two A76 cores, a 128-token prompt and 64 tokens generated, best of three, in
turns, each run started below 62 °C: 0.8.1 reads 55.1 tokens a second and
generates 11.7, 0.8.0 52.9 and 11.6, 0.7.8 55.6 and 11.7. The encoders and
speech that 0.8.0 and 0.8.1 add leave text where it was. 0.8.0 had not run on
the board before.

### 0.8.1 to 0.8.5

The published ARM64 programs on the two A76 cores, a 128-token prompt and 64 tokens
generated, tokens a second, best of three rounds in which the programs took turns. The
first four rows were measured on 2026-12-31, the last two on 2027-01-02:

| Program | Llama 3.2 1B, reads / generates | Qwen3 0.6B | Gemma 3 270M |
|---|---|---|---|
| 0.8.1 | 54.4 / 11.2 | 102.9 / 20.1 | 434.2 / 31.1 |
| 0.8.2 | 54.3 / 11.2 | 103.1 / 20.1 | 433.0 / 31.0 |
| 0.8.3 | 54.8 / 11.2 | 103.3 / 20.5 | 432.1 / 31.1 |
| 0.8.4 | 54.6 / 11.2 | 107.0 / 20.1 | 435.9 / 31.2 |
| 0.8.4, again | 54.0 / 11.4 | 106.4 / 20.5 | 435.1 / 31.8 |
| 0.8.5 | 55.3 / 11.6 | 106.5 / 21.2 | 440.4 / 31.8 |

All three models are Q4_K_M. No version got slower on this board. 0.8.5 helps other
work more: encoders, models in 16-bit floats and long contexts (see the parts on them
under "Raspberry Pi 5" below).

### What instructions cost, and rows for several requests

Vector instructions alone, on this board's two kinds of cores, measured on 2026-12-31.
"Each cycle" is how many of them start in one, "then" the cycles until the next one can
use the result. For those that add to a sum it is the time until the next one can add to
the same sum.

| Instruction | Cortex-A76: each cycle | then | Cortex-A55: each cycle | then |
|---|---|---|---|---|
| `sdot` | 2 | 1 | 1 | 1 |
| `mla` of 32-bit numbers | 0.5 | 2 | 1 | 1 |
| `smlal` to 32 bits | 1 | 1 | 1 | 1 |
| `addp`, `add`, `and`, `bit`, `tbl`, `cmtst`, `zip1`, `ext` | 2 | 2 | 1 | 1 to 3 |
| shifts, also `sli`, `sri`, `usra` and `uxtl` | 1 | 1 to 2 | 1 | 1 to 2 |
| `movi` of zero | 3.7 | | 1 | |
| `fmla` | 2 | 2 | 1 | 4 |
| `scvtf`, `fcvtl` | 0.5 | 4 | 1 | 4 |
| a load of 16 bytes | 2 | | 0.5 | |

So clearing a register costs an A76 nothing but an A55 a whole instruction, shifts are
to be avoided on the A76, and an A55 spends more than a third of a row kernel's time on
loads.

The row kernels were gone through with that. Picoseconds for each weight in the
nearest cache, one vector at a time, and for each weight and vector with four of them:

| Format | A76, one: before | now | A76, four: before | now | A55, one: before | now | A55, four: before | now |
|---|---|---|---|---|---|---|---|---|
| Q4_K | 86 | 75 | 60 | 49 | 389 | 320 | 248 | 222 |
| Q5_K | 123 | 100 | 123 | 63 | 470 | 383 | 470 | 264 |
| IQ4_XS | 89 | 89 | 89 | 63 | 383 | 383 | 383 | 230 |
| Q3_K | 165 | 165 | 165 | 71 | 650 | 650 | 650 | 295 |
| IQ3_S | 371 | 371 | 371 | 120 | 1119 | 1119 | 1119 | 418 |
| IQ2_XXS | 202 | 202 | 202 | 76 | 696 | 697 | 696 | 279 |
| IQ1_M | 298 | 181 | 298 | 82 | 885 | 628 | 885 | 303 |
| Q1_0 | 118 | 84 | 118 | 50 | 417 | 365 | 417 | 232 |

- **Every format has a kernel for four vectors now**, which unpacks a row once for
  several requests or guesses. Where there was none before, four at once are 1.3 to 3.6
  times as fast as one after the other on the A76, and 1.2 to 2.9 times on the A55. Only
  TQ2_0 gains less on the A76 (1.06), since it has nearly nothing to unpack.
- **Q4_K and Q5_K** read their scales and minimums with table lookups, and add four
  sub-blocks across their lanes before the one multiplication that scales them. One
  running sum for all sub-blocks, with fewer instructions, was slower: 83 picoseconds
  on the Raspberry Pi's A76, 62 now and 71 before. Each step waited for the last one.
- **Q5_K's fifth bits** take one comparison and one instruction that joins them with
  a nibble. The weights are 16 too small that way, which comes off through the sums
  of the activations.
- **IQ1's grid** holds every group of eight weights twice, with the bit that adds one
  to all of them or takes one off. Before, that bit was spread over eight bytes and
  added for each group.

Whole models on the Raspberry Pi 5: four clients of a server, each with 128 tokens of
Qwen3 0.6B to come, in tokens per second for all four together. The better of two runs.

| Format | Before | Now | llama-server b13642 |
|---|---|---|---|
| Q4_K_M | 69.8 | 78.2 | 69.0 |
| Q5_K_M | 54.0 | 67.1 | 68.1 |
| IQ4_XS | 61.4 | 68.0 | 64.1 |
| IQ2_M | 29.6 | 58.3 | 30.3 |
| IQ1_M | 30.1 | 59.9 | 33.5 |

A single stream gains where the kernels for one vector do: IQ1_M generates 31.6 tokens
per second in place of 25.2 (llama.cpp 26.2), and Q5_K_M 27.5 in place of 26.2 on two
threads. The other formats stay as they were.

## Second board: Raspberry Pi 5

Raspberry Pi 5 with 8 GB: four Cortex-A76 cores at 2.4 GHz with the dot
product extension but no i8mm, 512 KB of L2 cache each and 2 MB of L3,
LPDDR4X memory, an SD card that reads about 90 MB/s, and Debian 13 with
Raspberry Pi's 6.18 kernel for every model, whose pages have 4 KB. Measured
first on 2026-12-08 with SmaLLM 0.7.3, and again on 2027-01-02 with 0.8.5.

**It needs its 5 A supply.** On one that gives 3 A
(`/proc/device-tree/chosen/power/max_current`), four threads pulled the 5 V input
down to 4.76 V, and the board dropped off the network twice within ten minutes.
On 5 A the input stays above 5.05 V, and hours of runs went through.

**Four busy threads heat it to 80°C in about 70 seconds**, with its fan at full
speed. The firmware begins to slow the cores there. A run for a table is
short and starts below 60°C.

Everything passes there: clippy, the check with Rust 1.85, the tests of the
workspace, and the golden tests of the models that the desktop keeps.
gpt-oss-20b (12.1 GB) and Inkling 2 Mini (9.1 GB) are larger than the board's
memory and pass too, reading their pages again from the SD card, in 300 seconds
for both.

The last full run was on 2027-01-02: 1,103 tests of the library, 87 golden tests, and
236 of the command line and the server, none failed. The two models above were left
out of that one.

**The kernel with 16 KB pages is as fast.** Raspberry Pi OS starts that one on a Pi 5
unless `config.txt` says otherwise. All 1,048 unit tests and the 15 golden tests that
were tried pass with it. Prompt / generation in tokens per second:

| Model | 16 KB pages | 4 KB, after a fresh start | 4 KB, after 18 hours |
|---|---|---|---|
| SmolLM2 135M | 948 / 102 | 947 / 106 | 943 / 103 |
| Qwen3 0.6B | 246 / 30.2 | 246 / 30.1 | 247 / 28.9 |
| Llama 3.2 1B | 130 / 16.1 | 130 / 16.0 | 129 / 15.4 |

### Against llama.cpp and Ollama

SmaLLM 0.8.5's published static program, which the installer gives a Pi,
against llama.cpp b13642's `ubuntu-arm64` release (its `armv8.2_2` CPU
variant) and Ollama 0.40.26, with `tools/reference/speed.py`: a 128-token
prompt and 64 tokens generated after it, the engines in turns, each run
started under 60°C, best of three. Tokens per second, prompt / generation, on
all four cores:

| Model | SmaLLM | llama.cpp | llama.cpp, tuned | Ollama |
|---|---|---|---|---|
| SmolLM2 135M | **931** / **99.8** | 284 / 91.1 | 283 / 91.0 | 306 / 92.0 |
| Gemma 3 270M | **904** / **46.8** | 318 / 44.7 | 318 / 44.7 | 337 / 43.7 |
| LFM2.5 350M | **414** / **52.1** | 258 / 48.4 | 258 / 48.4 | Not measured |
| Granite 4.0 H 350M | **306** / **37.3** | 213 / 29.9 | 213 / 29.8 | 231 / 30.5 |
| Falcon-H1 0.5B | **187** / **27.9** | 128 / 21.6 | 128 / 21.7 | 144 / 21.8 |
| Qwen3 0.6B | **245** / **27.7** | 154 / 25.3 | 154 / 25.4 | 189 / 25.3 |
| Qwen3.5 0.8B | **175** / **19.3** | 112 / 15.6 | 112 / 15.7 | 123 / 15.4 |
| Llama 3.2 1B | **131** / **14.9** | 77.2 / 13.7 | 77.1 / 13.7 | 98.2 / 13.7 |

And with two threads on two of the cores:

| Model | SmaLLM | llama.cpp | llama.cpp, tuned | Ollama |
|---|---|---|---|---|
| SmolLM2 135M | **539** / **80.6** | 147 / 74.9 | 147 / 74.9 | 160 / 77.7 |
| Gemma 3 270M | **555** / 43.2 | 170 / **43.3** | 170 / **43.3** | 183 / 42.7 |
| LFM2.5 350M | **227** / **54.1** | 137 / 49.0 | 137 / 48.7 | Not measured |
| Granite 4.0 H 350M | **176** / **40.7** | 117 / 37.0 | 118 / 36.8 | 138 / 32.5 |
| Falcon-H1 0.5B | **108** / **30.1** | 70.5 / 26.8 | 70.5 / 26.8 | 84.6 / 23.8 |
| Qwen3 0.6B | **135** / **29.2** | 82.2 / 24.3 | 82.1 / 24.3 | 105 / 25.1 |
| Qwen3.5 0.8B | **100** / **20.6** | 63.4 / 17.5 | 63.4 / 17.3 | 72.5 / 18.7 |
| Llama 3.2 1B | **69.4** / **15.5** | 41.4 / 14.0 | 41.4 / 14.1 | 54.4 / 14.7 |

SmaLLM reads prompts 1.4 to 3.3 times as fast as llama.cpp on four threads, and
1.5 to 3.7 times on two. It generates 5 to 29 percent faster on four, where it takes
fewer of them if that is faster (see below). On two it is level for Gemma 3 270M, and
8 to 20 percent faster for the others. Ollama ended LFM2.5's answers before 64 tokens.

### How many threads generate the fastest

With a fixed number of threads, six of the eight models above generate faster on two
than on four. The memory gives 13 to 14 GB/s, whatever asks for it, and two cores
ask for as much. More of them read in more places at once, between which the memory
has to switch. Tokens per second by the number of threads, 64 tokens after a prompt
of 32:

| Model | 1 | 2 | 3 | 4 | 3, small pieces | 4, small pieces |
|---|---|---|---|---|---|---|
| SmolLM2 135M | 52.1 | 82.7 | 99.2 | 99.2 | 98.7 | **104** |
| Gemma 3 270M | 34.5 | 43.7 | 45.9 | 44.6 | 47.0 | **47.1** |
| Llama 3.2 1B | 9.6 | **15.7** | 15.1 | 14.3 | 15.6 | 15.6 |
| LFM2.5 350M | 32.0 | **54.2** | 52.6 | 50.4 | | |
| Granite 4.0 H 350M | 28.7 | **40.3** | 37.0 | 36.0 | | |
| Falcon-H1 0.5B | 21.3 | **30.0** | 28.0 | 26.8 | | |
| Qwen3 0.6B | 18.3 | **30.4** | 29.3 | 28.0 | | |
| Qwen3.5 0.8B | 13.2 | **20.1** | 19.3 | 18.4 | | |
| Granite 3.1 1B A400M | 24.6 | **42.2** | 41.2 | 39.0 | | |

A thread takes 1/32 of a matrix at a time. A small piece is 16 KB of it, so that
threads read next to each other. Pieces of 8 KB are no faster and those of 4 KB
slower, since handing them out costs time too. With two threads small pieces lose 3
to 11 percent.

So SmaLLM finds the way by itself since 0.8.5 (`src/model/pace.rs`). It times steps
in turns, since the memory slows down by 4 percent within the first seconds, as it
gets warm. Tokens per second with that, for 128 tokens after a prompt of 128, best
of two, and the threads it was on in the end:

| Model | 4 threads, as before | Finds its way | Threads |
|---|---|---|---|
| SmolLM2 135M | 97.1 | **100.6** | 4, small pieces |
| Gemma 3 270M | 42.9 | **44.8** | 3 |
| LFM2.5 350M | 49.0 | **52.6** | 2 |
| Granite 4.0 H 350M | 35.5 | **39.2** | 2 |
| Falcon-H1 0.5B | 26.1 | **28.2** | 2 |
| Qwen3 0.6B | 26.4 | **28.5** | 3 |
| Qwen3.5 0.8B | 17.8 | **19.3** | 2 |
| Llama 3.2 1B | 14.1 | **15.2** | 2 |
| Granite 3.1 1B A400M | 37.2 | **39.6** | 3 |

Prompts are read as fast as before. A token costs less power too. These are the
watts that the board's own regulators give, 3.1 to 3.3 of them when it is idle.
What the power supply loses comes on top:

| Model | 4 threads, as before | Finds its way |
|---|---|---|
| Llama 3.2 1B | 7.9 W, 0.55 J a token | 7.0 W, **0.44 J** |
| Qwen3 0.6B | 7.7 W, 0.30 J | 7.5 W, **0.27 J** |
| Falcon-H1 0.5B | 7.1 W, 0.28 J | 6.6 W, **0.24 J** |

On the A733 the first guess, its two Cortex-A76 cores, is the right one. The search
costs 2 percent there of the first 64 tokens of SmolLM2 135M, and 0.2 of 256.

### Long contexts, batches and guesses

All on four threads, the best of three runs.

**A smaller key/value cache.** Tokens per second for a prompt of 3,000, and for 64
generated after it. Eight bits take 56 percent of the memory of sixteen, and four
bits 29:

| Cache | Qwen3 0.6B | Llama 3.2 1B |
|---|---|---|
| `f16` | 120.7 / 14.1 | 98.7 / 12.3 |
| `q8` | 119.5 / 15.0 | 97.5 / 12.0 |
| `q4` | 110.3 / 14.0 | 94.6 / 11.6 |

**The tokens of a prompt go through the cache together.** `attention_speed` times
that on one core. It is 1.2 to 2.0 times as fast as one token after the other with
64 positions in the cache, and 1.7 to 5.3 times with 4,096, for four shapes of
attention and all three types of cache. So no core needs a limit of its own here.

**A prompt's batch.** Tokens per second for a prompt of 512:

| Batch | Granite 3.1 1B A400M | Llama 3.2 1B |
|---|---|---|
| 32 | 172.5 | 116.0 |
| 64 | 195.5 | 126.3 |
| 128 | 210.4 | 130.0 |
| 256 | 218.7 | 125.8 |

The defaults are 128 for models with experts and 64 for others.

**Guessing ahead** is never slower here. Tokens per second for 200 tokens, without
guesses and with them. The code was a class to write again with comments:

| Model | Code | A story |
|---|---|---|
| Qwen3 0.6B | 27.8, 28.3 | 28.5, 29.1 |
| Llama 3.2 1B | 14.8, 15.9 | 14.9, 14.9 |

### Models in 16-bit floats

For a generated token the kernels can take one, two or four rows of a matrix at a time
(`lone_rows` in `src/kernels/arm.rs`). Two were a guess before a board had measured it.
One is the best on every set of cores. Tokens per second for SmolLM2 135M in F16 and
Qwen3 0.6B in BF16, the middle of three runs:

| Board | Cores | Model | 1 row | 2 rows | 4 rows |
|---|---|---|---|---|---|
| Raspberry Pi 5 | 1 | SmolLM2 135M | **26.0** | 25.0 | 24.9 |
| | 2 | | **46.2** | 40.9 | 40.5 |
| | 4 | | 41.2 | **42.8** | 42.4 |
| | 1 | Qwen3 0.6B | **6.9** | 6.1 | 5.8 |
| | 2 | | **10.8** | 9.2 | 8.9 |
| | 4 | | **10.5** | 10.3 | 10.2 |
| A733 | 1 Cortex-A76 | SmolLM2 135M | **20.2** | 16.5 | 16.3 |
| | 2 Cortex-A76 | | **31.7** | 25.9 | 25.7 |
| | 6 Cortex-A55 | | **18.3** | 11.4 | 11.3 |
| | all 8 | | **26.2** | 23.3 | 23.1 |
| | 2 Cortex-A76 | Qwen3 0.6B | **7.7** | 6.0 | 5.7 |

Four threads want more than the Raspberry Pi's memory gives, so the number of rows
matters little there, and two threads are faster than four. Against llama.cpp b13642 on
the Raspberry Pi 5, for a prompt of 256 and 48 tokens after it. SmaLLM finds its number
of threads, and llama.cpp has four, which is its best here. With BF16, which it has no
fast kernel for on this core, it was given 32 and 16 tokens:

| Model | Prompt: SmaLLM | llama.cpp | Generation: SmaLLM | llama.cpp |
|---|---|---|---|---|
| SmolLM2 135M (F16) | **477** | 106 | **44.1** | 41.5 |
| Qwen3 0.6B (BF16) | **113** | 4.4 | **10.4** | 3.4 |

### Cold starts from an SD card

A board that has just started has nothing of a model in memory. The Pi's card reads
91 MB/s in large pieces, so the 808 MB of Llama 3.2 1B take it 9 seconds, and that
is what the first token waits for. Seconds from the start of `smallm batch` until it
is ready, and until it has answered with one token, before and after the weights were
read in the order of their use. The middle of three runs, the two in turns:

| Model | Prompt | Ready: before | after | Answered: before | after |
|---|---|---|---|---|---|
| SmolLM2 135M (105 MB) | short | 1.28 | **0.32** | 1.38 | 1.40 |
| | 600 tokens | 1.25 | **0.31** | 2.05 | **1.81** |
| Qwen3 0.6B (397 MB) | short | 4.47 | **0.38** | 4.62 | 4.80 |
| | 600 tokens | 4.48 | **0.37** | 6.91 | **5.40** |
| Llama 3.2 1B (808 MB) | short | 5.63 | **0.28** | 9.26 | 9.15 |
| | 600 tokens | 5.63 | **0.28** | 13.16 | **10.75** |

The A733's card is slower, 62 MB/s for one request of half a megabyte after the other:

| Model | Prompt | Ready: before | after | Answered: before | after |
|---|---|---|---|---|---|
| Qwen3 0.6B | short | 5.93 | **0.57** | 6.16 | 6.41 |
| | 600 tokens | 5.94 | **0.53** | 9.67 | **7.92** |
| Llama 3.2 1B | short | 11.79 | **0.49** | 12.62 | 12.62 |
| | 600 tokens | 11.62 | **0.45** | 19.52 | **16.22** |

A server with Llama 3.2 1B on the Pi took requests after 0.4 to 8.8 seconds, and does
after 0.2. Its answer to a prompt of 600 tokens came after 14.1, and comes after 11.5.

What was in the way, as `/proc/PID/stack`, `mincore` and the counts of requests in
`/sys/block/mmcblk0/stat` showed it:

- **The order.** A model is made of its norms and other small vectors, which are all
  over the file. While other weights were read ahead of each other, each of those
  waited for about a quarter of a second. Linux's scheduler for such a card
  (`mq-deadline`) goes on in one direction while there is more to read there, and
  gives anything else its turn after 500 ms. Those vectors come first now.
- **A queue that never ran empty.** 64 pieces of 128 KB were on their way at all
  times. Now there are two requests of half a megabyte, the one that the card works on
  and the next. A single page that is missing elsewhere comes after 9 ms, and after 12
  at most, in place of 546. Longer requests give 3 to 10 percent more, and such a page
  waits two to three times as long then.
- **Threads that fetch for themselves.** Each asks for 128 KB around the page that it
  misses. Between portions that broke up the large requests, and the card gave 73 to
  80 MB/s in place of 87. A thread waits for its matrix now.
- **Reading in jumps.** What a thread waited for went before everything else at first.
  Four threads want four places at a time, so the A733's card got requests of 370 KB
  from all over a block and gave 58 MB/s. A matrix only goes first now when it is more
  than 64 MB away in the order of use, and the card gives 63.
- **What a job calls a model.** `smallm batch` reads 256 pieces of 4 KB all over the
  file to tell it from others. One after another they took up to 9 seconds while
  something else used the card. Eight threads read them now.

A long prompt gains more than a short one. Its tokens go through the first blocks
while the last ones are still on their way, and the table that scores tokens comes
at the end, when a short prompt has nothing left to do but wait for it.

The Pi's card pauses now and then. For four seconds it gives 3 MB/s in place of 88,
about once in 8 GB of reading, and `dd` meets that as well as SmaLLM does (2 of 40
reads of Qwen3). The kernel has no error to report, and a trace of its block layer shows
that each request waits at the card. A start that takes four seconds longer than the
others is no fault of the program, so look at the middle of several.

### Encoders of images and sounds

Milliseconds for a photo of 640 by 488 pixels or 11 seconds of speech, on four
threads, the best of two or three runs. llama.cpp b13642's time is the one that
its `llama-mtmd-cli` prints:

| Encoder | Reads a | SmaLLM 0.8.4 | Now | llama.cpp |
|---|---|---|---|---|
| LFM2.5-Audio 1.5B (Q8_0) | sound | 230 | **144** | 251 |
| Qwen3-ASR 0.6B (Q8_0) | sound | 672 | **470** | 607 |
| Gemma 4 E2B (Q8_0) | sound | 952 | **561** | 784 |
| LFM2-VL 450M (Q8_0) | photo | 2,758 | **1,890** | 2,292 |
| Gemma 4 E2B (Q8_0) | photo | 6,605 | **4,741** | 5,234 |
| Qwen3-VL 2B (Q8_0) | photo | 13,297 | **8,673** | 10,973 |
| HunyuanOCR (Q8_0) | photo | 16,757 | **11,650** | 25,068 |
| MiniCPM-V 4.6 (Q8_0) | photo | 18,496 | **12,610** | 26,756 |
| LightOnOCR 2 1B (Q8_0) | photo | 24,029 | **16,188** | 18,729 |
| InternVL3 1B (Q8_0) | photo | 51,434 | **34,720** | 48,745 |
| Gemma 3n E2B (F16) | photo | 14,742 | **12,078** | 61,612 |

Two changes made that. The step for floats loads a tile's weights for four steps of
each row together, since a Cortex-A76 starts two multiply-adds in a cycle and each
takes four to finish. That is the whole gain for F16. A matrix in Q8_0 stays in
bytes, and the rows get whole numbers of 16 bits in place of floats, which
[ARCHITECTURE.md](ARCHITECTURE.md#seeing) explains. A product of a weight and an
input takes a Cortex-A76 at 2 GHz 41 picoseconds in place of 63, and a Cortex-A55
195 in place of 206.

The 16 bits cost little next to the 8 bits of the weights. These are the cosines of
the worst row and of the one in the middle to those of the encoder in F16, for the
photo. MiniCPM-V's worst row loses the most:

| Encoder | Floats | 16 bits |
|---|---|---|
| MobileVLM | 0.98904, 0.999863 | 0.98848, 0.999864 |
| MobileVLM V2 | 0.97417, 0.999826 | 0.97414, 0.999827 |
| Gemma 4 E2B | 0.99201, 0.999843 | 0.99204, 0.999844 |
| InternVL3 1B | 0.99390, 0.999932 | 0.99384, 0.999933 |
| Qwen3-VL 2B | 0.97143, 0.999686 | 0.97134, 0.999689 |
| MiniCPM-V 4.6 | 0.92750, 0.999890 | 0.91876, 0.999890 |
| LightOnOCR 2 1B | 0.4163, 0.999925 | 0.4110, 0.999925 |

### Its GPU

The VideoCore VII is a V3D 7.1.7 (16 QPUs in 4 slices, 4 TMUs, 960 MHz),
which Mesa's V3DV 26.2.8 drives with Vulkan 1.3. It has what SmaLLM's shaders
need: subgroups of 16 with arithmetic, buffer device addresses, scalar layouts,
and 8- and 16-bit storage. It lacks 64-bit integers. It has no matrix units,
so prompts go through the matrix-vector shader eight rows at a time. Its 32 KB of
shared memory is main memory that the TMUs reach, and an allocation may have
up to 1 GB, in a heap of 4 GB. Vulkan counts it as device 0
(`SMALLM_TEST_GPU=0`), and `smallm devices` lists it as 1 (`--device 1`).
`--device auto` leaves it to the CPU, since it is an integrated GPU.

It computes right, and it is far too slow to use. SmolLM2 135M reads a
32-token prompt at 1.9 tokens per second on it and generates 1.3, against 823
and 102 on the CPU. llama.cpp b12870's Vulkan build does no better: 3.05 and
0.38. A build that left named kernels out shows where a generated token's
770 ms go:

- **Matrix-vector products: 745 ms**, in 214 dispatches. A matrix of 8,192
  by 2,048 takes 377 ms in Q4_K and 341 ms in F32, 0.03 to 0.2 GB/s. The
  time follows the work of each invocation, not the bytes: workgroups of 128
  invocations instead of 16 make it 5.7 times as fast, and four vectors take
  3.6 times as long as one. The shader keeps about 64 values alive, so V3D's
  compiler fails at 4 threads per QPU and falls back to 2 threads, without
  unrolling loops, and for Q4_K to its last strategy, which does not overlap
  the loads of the TMUs either (`V3D_DEBUG=perf,shaderdb` shows it). It also
  puts the sums of the rows in scratch memory, since a loop indexes them,
  but sums kept in variables of their own were no faster. What each
  invocation waits for was not pinned down. V3DV has V3D's performance
  counters (`VK_KHR_performance_query`), which would show it.
- **Attention: 22 ms**, 0.7 ms for each of 30 dispatches. Its shader has
  3,000 instructions and spills 124 values.
- **Each dispatch costs 56 microseconds** of the above, even with nothing to
  do. V3DV hands every dispatch to the kernel as a job of its own, which
  cleans the GPU's caches after it. A token has 306 of them, 17 ms.

So the GPU would need shaders of its own: few enough live values for 4
threads per QPU, more invocations to a row, `V8DOT` (four 8-bit products in
one instruction) instead of unpacking to floats, attention without spills,
and a layer in a few dispatches. Even then it could at best match the CPU.
`V8DOT` makes at most about 246 billion 8-bit products a second here (16
QPUs, 4 lanes, 4 products, 960 MHz), and the four A76 cores at most 307
billion with `sdot`, from the same memory. What the GPU could offer is a CPU
kept free for other work.

Mesa's V3DV also adds every block of memory that shaders reach by address to
each job of a program when it runs, and never takes one out. A program that
ran before a block was freed then names it the next time, and the kernel
refuses the job: the device is lost. Two device tests found it, where a
conversation's cache was cut back or freed. SmaLLM records such programs
again before they run after a free, on Broadcom's GPUs only (`keeps_freed` in
`src/gpu/vulkan/mod.rs`).

`tools/v3dv/stale.c` shows the fault without SmaLLM. It runs a small program,
frees a block that the program never used, and runs it again. On the Raspberry
Pi 5 the second run fails every time. It works when nothing is freed, when the
program is recorded again, and when a new block takes the number of the freed
one. That is why real programs fail only now and then. `tools/v3dv/watch.c`
stands between the driver and the kernel and prints which block it is. It can
also take that block out of the list, and then the same job works. Mesa's main
branch had the same code on December 31, 2026. Once `stale` passes with a newer
driver, the workaround can go.

## Questions the board can answer

1. **Is the tile route a win on these cores, and from which batch size?**
   `TILE_BATCH` in `src/model/matmul.rs` is 8, chosen on x86. A tile costs
   one fill and then one kernel call per vector. If the NEON fill is slow,
   the break-even is higher. `kernel_speed` gives both costs. To switch
   tiles off for a test, set `tile_rows` to 0 in `src/kernels/arm.rs`.
2. **Are the thread counts right?** An RK3588 should generate on its 4 fast
   cores and read prompts on all 8, and the A733 on its 2 A76s and all 8.
   Check what `smallm bench` reports, then time other counts with
   `--threads` and `--threads-batch`.
3. **Is generation limited by memory or by the kernels?** Compare
   `kernel_speed` with the time per weight that `bench --profile` implies.
   On the desktop, generation waits for memory, and a faster kernel would
   not help. On slower cores with slower memory it may be the other way
   around, and then the direct NEON kernels in `src/kernels/arm.rs` are
   where to look.
4. **What does the prompt profile say?** Anything that is not a matrix
   multiply and takes more than a few percent is a target. On the A733 the
   portable attention kernels took 6 percent of a prompt token, so NEON
   has its own now, with the softmax, the gates and `quantize` (see "After
   the NEON work"). `sum_squares` and `to_half` are still portable.
5. **Are the prompt batch sizes right here?** The defaults are 64 tokens,
   and 128 for models with experts, whose batch is split among the experts
   its tokens are routed to. Where prompts have more than 8 threads both are
   twice as large, which was measured on x86, where 20 threads found too
   little to share out. The dense default was measured on the A733, and
   both on the Raspberry Pi 5. Time `-b 32`, `64`,
   `128` and `256` on an expert model on a board, alternating and starting
   each run at the same temperature, and watch the memory `bench` reports.
6. **Memory.** `smallm bench` prints what the process holds. Compare with
   `ref mem`. Models of 10 to 12 GB, such as gpt-oss-20b and
   DeepSeek-V2-Lite at Q4_K_M, leave a 12 GB board little room. The
   weights are memory mapped, so the system can page them. See how fast
   they run when it does.

## Known unfinished work

- **Q4_0 prompt reading on NEON** is 7 percent behind llama.cpp on the
  A733's two A76 cores (41.5 against 44.5 tokens per second; it was 3.6
  times slower), and 2 to 8 percent on all eight. See "After the NEON work"
  above for what is left.
- **Row kernels for four vectors** exist for every format on ARM and x86. RISC-V has
  none, so a row is unpacked once per vector there when several requests run together.
- **32-bit ARM**, LoongArch and POWER run portable code only.
- **RISC-V's vectors** have no kernels for the low-bit formats' own layouts:
  those are decoded by portable code, and multiplied with vectors.
- **Long contexts with latent attention** (DeepSeek). A token that sees
  more than 256 rows takes them in blocks of 256, each with a softmax of its
  own, merged in order, and threads share the blocks of a generated token
  (`forward/rows.rs`). MiniCPM3 4B generates 3 percent faster at 2,048
  tokens and 6 at 4,096 on 4 threads, and on 8 threads 25 percent faster at
  4,096 and 47 at 8,192. Still to measure on a board.
- **Encoders on x86 keep their rows as floats** against every format. Whole numbers
  of 16 bits, which ARM has for Q8_0 (see "Encoders of images and sounds" above),
  would fit AVX2's multiply-add of such numbers, for about 1.5 times the products.
- **RWKV's low-rank maps** take about 13 percent of single-threaded prompt
  time, because their rows are short floats that the engine's float route
  handles one dot product at a time.
- **Mamba 1** keeps a 32-bit copy of its decay rates, 21 MB for the 2.8B
  model.
- **GPUs of boards.** The Raspberry Pi 5's VideoCore VII computes every model
  right but slowly: SmolLM2 135M generates 1.3 tokens per second on it and 102
  on the board's CPU. Its matrix-vector products take 97 percent of the time,
  each dispatch costs 56 microseconds, and attention spills registers. Shaders
  of its own would be needed, and even those could at best match the CPU (see
  "Its GPU" under "Raspberry Pi 5" above). The RK3588 has a Mali GPU, which
  Vulkan may reach. NPUs have no backend yet ([TODO.md](TODO.md)).
- **Generating with mixtures of experts on GPUs** trails llama.cpp's CUDA
  build on an RTX 5060 Ti by 2 percent (Granite 3.1 1B A400M) and 9 (LFM2 8B
  A1B), LFM3 by 2 and Gemma 4 E2B by 6: their layers are more steps that wait
  for each other. Two ways to save a step were tried on Vulkan and lost: the
  gate and norm of a recurrent block computed in its output projection (each
  workgroup reads three times the input), and Choose computing the router's
  scores, with the last workgroup choosing (the atomic count and one
  workgroup's choice cost as much as the step). Metal has none of 0.7.8's
  paths for few rows yet (the capabilities in `src/gpu/mod.rs`).
- **Plain models on the M4** generate 5 to 25 percent slower than when 0.7.0
  was measured, on macOS 26.6, with 0.7.0's own program as much as 0.7.8's,
  and llama.cpp 2 to 10 percent slower. Qwen3 0.6B now trails llama.cpp by 1
  percent and Gemma 2 2B by 9. Many small steps a token is what lost the
  most, so fewer of them is where to look.
- **Vulkan on NVIDIA's driver 620.85** generates slower than on 620.73 with
  every program: 0.7.0's makes 778 tokens per second of SmolLM2 on the RTX
  5060 Ti where it made 902, and llama.cpp's Vulkan build lost 3 to 8 percent.
  CUDA lost 2 to 6. Two things about it need care. It compiles shaders again while
  they run, so their calculations are marked (`src/gpu/vulkan/exact.rs`). And it may
  crash where several threads make the first shaders of a process, so one is made alone
  before (`FIRST` in `src/gpu/vulkan/mod.rs`).
- **gpt-oss's prompts on GPUs** run at about 68 percent of llama.cpp's CUDA
  build. The experts' tiles of 64 rows are about 70 percent full, and the
  matrix units multiply half floats where llama.cpp's multiply 8-bit integers.
  Tiles of 32 rows were 20 percent slower, since each weight is unpacked for
  half as many rows.
- **LFM2's accuracy with the CPU's default kernels.** Their 8-bit activations
  move LFM2's logits far more than other models' (a divergence of about 0.1
  from exact math, where a GPU's single rows give 1e-7). LFM2.5 350M's
  perplexity on a text of the docs is 433 with them, 369 with
  `SMALLM_KERNELS=exact`.

## RISC-V

The kernels for RISC-V's vectors (`src/kernels/riscv.rs`) were written
without a board. QEMU runs every kernel against the portable one with
registers of 128, 256, 512 and 1024 bits, and three models give llama.cpp's
results. That shows they are right, and nothing about their speed, since an
emulator takes longer for a vector than for the loop it replaces.

LLVM has a model of the cores in SpacemiT's K1, whose registers hold 256
bits, and it chose between ways to write the tile kernel. These are its
estimates for the inner loop, in products of a weight and an activation for
each cycle of a core:

| Inner loop | Products a cycle |
|---|---|
| One vector, two columns at a time (`tile_dot`) | 4.9 |
| Four vectors, each column before the next | 7.1 |
| Four vectors, the next column loading meanwhile (`tile_dot4`) | 10.7 |

By that model a load of 32 bytes takes three cycles and a multiply of as
many two, so sharing each load between four vectors is most of the gain.

To run the tests with vectors, with QEMU's `qemu-riscv64`:

```sh
export CARGO_TARGET_RISCV64GC_UNKNOWN_LINUX_MUSL_LINKER=rust-lld
export CARGO_TARGET_RISCV64GC_UNKNOWN_LINUX_MUSL_RUSTFLAGS="-C target-feature=+crt-static"
export CARGO_TARGET_RISCV64GC_UNKNOWN_LINUX_MUSL_RUNNER="qemu-riscv64 -cpu rv64,v=true,vlen=256,zvfhmin=true,rvv_ta_all_1s=true,rvv_ma_all_1s=true,rvv_vl_half_avl=true,rvv_vsetvl_x0_vill=true"
cargo test --release --target riscv64gc-unknown-linux-musl -p smallm --lib kernels::
```

The last four settings make QEMU as strict as a processor may be. It fills the
lanes that an instruction leaves out with ones. It hands out half the lanes
asked for where the standard allows that, between one and two vectors' worth.
It refuses a change of the element size that keeps the count but not the
number of lanes that fit. Without them it is lenient, and hides a kernel that
relies on more than the standard promises.

A thread's stack may be 8 bytes off in these programs. musl 1.2.5, which Rust
puts into them, starts threads without aligning it to 16 bytes. Whether it is
right by chance depends on the size of all thread-local variables together, so
a new one of those can change it. (musl's repository has the repair since
February 2025.) Only types that want a multiple of 16 bytes notice, which are
`i128` and `u128` here. A debug build ends with "unsafe precondition(s)
violated" when something like `sort_by` moves one on the stack. So the whole
numbers of JSON and of templates are kept in two halves (`Whole` in
`text/src/json.rs`), and nothing else that is kept has such a type.

What a board with vectors of version 1.0 has to answer first:

- What `smallm bench` reports for its kernels (`rvv256` on a K1), and its
  speed beside `SMALLM_KERNELS=scalar` and llama.cpp.
- Whether tiles of 32 rows are right. One of 2,048 columns takes 64 KB, twice
  the first cache of a K1's core. Half the rows would fit, with half the
  products from each instruction.
- What packing a tile costs next to 64 vectors meeting it.
- How many of the K1's eight cores help a generated token, which waits for
  memory.
- SpacemiT's own matrix instructions, which four of those cores have. One of
  them multiplies 4 by 8 bytes with 8 by 4. No emulator has them, so they
  wait for the board as well.

## Working on GPUs

- `smallm devices` lists them, and `smallm bench --device 2` measures one.
- The device tests compare models on a GPU with exact math on the CPU. They are
  ignored by default, and return at once unless `SMALLM_TEST_GPU` names a
  device, counted from 0 in Vulkan's order:
  `SMALLM_TEST_GPU=0 cargo test --release --lib model::device -- --ignored`.
  The test of a model split between two takes one twice, or the second of two
  numbers (`SMALLM_TEST_GPU=0,1`).
- In tests, what a step works in and all new memory of a device is filled with what is no
  number (`Program::spoil`). A shader that reads what nobody has written shows then, and
  does not depend on what was there. Products read whole groups of 32 numbers, so whatever
  writes their input fills its rows up (`clear_rest` in `src/model/device/record.rs`).
- `scan_speed` and `matmul_speed` in `src/gpu/vulkan/tests.rs` time the scans
  of recurrent blocks and the products of tiles, in shapes that variables set
  (`KERNEL=delta`, `HEADS`, `CHUNK`, `FORMAT`, `TILE`, `ACROSS` and others).
- Mesa's lavapipe is a Vulkan driver for CPUs, which CI uses. Point
  `VK_DRIVER_FILES` at its `.json` file to test without a GPU.
- A changed shader is compiled with `tools/shaders.py`, which needs `glslc`. A
  test fails while the packed shaders are not those of the sources.
- What Vulkan has and another backend does not is a `Feature` in
  `src/gpu/mod.rs`, which `Backend::has` answers for each backend. Metal has
  none of them yet: Gemma 4 and 3n's blocks (the `Inputs`, `Streams` and
  `Sparse` kernels, the norm's scale of a block, the gate's plain up rows),
  media (its attention shaders have to read each row's end), experts
  chosen in groups or by their scores (`choose`), latent attention (the
  `Latent` kernel, each head's own matrix in `matvec`, and attention whose
  values are its keys) and control vectors (the norm's kernel with an
  update one row long). Port the shaders, run the device tests on a Mac,
  then say yes there.
- Latent attention's prompts take rows of floats after the projections:
  MiniCPM3 4B reads 508 tokens a second on an RTX 5060 Ti. Its heads' products
  through the matrix units would be the next step.
- Measure on both cards. A shape that won on the RTX 5060 Ti (workgroups of
  two rows for products with one vector) lost up to 30 percent on the RTX
  3060, which is why the first steps of one row now time both
  (`Tuning` in `model/device/runner.rs`). The `Top` feature, the device
  picking the 128 most likely tokens, is on where the runner measures the
  copy of a vocabulary's logits at over 150 microseconds, and in tests.
- Small random models amplify rounding in places. The device tests hold a
  GPU to twice what the CPU's fast kernels move the logits by, or to 0.02.
  Random weights of Q4_K make values that half floats cannot hold in some
  models (OLMo 2, LFM2, Mamba 1, Gemma 4 and the inputs of a tied Gemma 3n),
  which those tests leave out. The released models stay far below that.
- On a Mac, stop it from sleeping (`caffeinate`) and wait a few seconds between
  runs: a machine without a fan slows down when it is warm.

## How the desktop numbers were measured

- Speed: `tools/reference/speed.py` with `--tuned`, six rounds, a prompt of
  256 tokens and 64 generated after it.
- Memory: the three servers, each asked to read about 256 tokens and to
  generate 64 with a 4,096-token context, one request at a time. The figure
  is `RssAnon` of the server's processes in `/proc/PID/status`.
- A busy machine only makes runs slower, so the best run is the honest
  one. Check `uptime` before trusting a number.

## When you have numbers

Put the board's results in the README next to the desktop's, with the
board's name and how they were measured. Update
[ARCHITECTURE.md](ARCHITECTURE.md) if a finding changes the design, and the
[CHANGELOG](../CHANGELOG.md) for anything a user would notice.
