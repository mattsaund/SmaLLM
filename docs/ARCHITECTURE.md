# How SmaLLM works

This page follows a prompt through the engine, from the model file to the
next token, and says why each part is built the way it is.
[CONTRIBUTING.md](CONTRIBUTING.md) has the map of the files.

## The layers

```
text ──> tokenizer ──> forward pass ──> sampler ──> tokenizer ──> text
                           │
            ┌──────────────┼──────────────┐
          matmul        attention      key/value
            │              │             cache
         kernels  <────────┘
            │
      model file (memory mapped)
```

Each module depends only on the ones below it in this list:

| Module | Role |
|---|---|
| `error` | The error type. |
| `json` | Reads and writes JSON. |
| `gguf` | Reads the model file: metadata and the tensor table. |
| `tensor` | Tensor types and the bit layout of quantized blocks. |
| `kernels` | Dot products, scalar and SIMD, picked at startup. |
| `threads` | The thread pool that runs the kernels in parallel. |
| `image` | PNG and JPEG files decoded to pixels. |
| `audio` | Fourier transforms, WAV files, resampling and spectrograms. |
| `tokenizer` | Text to token ids and back. |
| `grammar` | Output that follows a grammar or a JSON schema. |
| `model` | Weights, the forward pass and the key/value cache. |
| `media` | Images and sounds in prompts, and their encoders. |
| `sampler` | Picks the next token from the logits. |
| `jinja` | Runs the chat templates that model files carry. |
| `chat` | Formats a conversation the way a model was trained on. |
| `generate` | The generation loop: prompt in, text out. |
| `evaluate` | Perplexity, KL divergence, and tests with questions. |
| `speech` | Text to speech: OuteTTS's codes and their wave, and models that speak through synthesizers. |

The program in `cli` and the C API in `capi` are two users of
this library. Neither reaches past its public functions.

`error`, `json`, `grammar`, `jinja` and `chat` are in a crate of their own,
`text/`, which the library shows as modules. Nothing in them takes long next
to a model that takes milliseconds for a token, so they are compiled for
size, at about half of what they would take otherwise. So is the program in
`cli/`. Its `main` is in a third crate, `program/`, which is compiled for
speed, because the linker optimizes everything the way the last crate is
compiled.

## Loading a model

A GGUF file is a header, a list of metadata, a table of tensors and then the
tensor data. SmaLLM maps the file into memory and parses the first three
parts. Nothing large is copied:

- **Weights** stay in the mapping, in the format they were stored in. A
  weight matrix is an offset, a row count and a row size.
- **The vocabulary** stays in the mapping too. The tokenizer records where
  each token's text sits and builds a hash table of 4-byte slots over it.
- **Small vectors**, the norm weights and biases, are expanded to floats.

This is why a model loads in a few milliseconds. The pages of the file are
shared with the system's page cache, so the weights cost no memory of the
process's own, and a second program on the same model shares them.

A page that is not in the cache yet has to come from the drive, and a thread
that meets one waits for it. On Linux and Android a thread of its own reads the
weights ahead of the first token (`gguf/ahead.rs`), so that the drive has much to
do at once. The order is that of their use (`Gguf::read_ahead`): the small vectors
that a model is made of, then one block after another, then what scores the tokens.
So the first tokens go through a block while the next one comes. The weights of
experts are left out: a token meets a few of them, and reading them all ahead made
the first token of LFM2 8B A1B come later. So is a model that does not fit in the
memory that is free.

An SD card is slow in ways of its own, and this was written for one:

- It reads large pieces faster than small ones. So a matrix that is still on its way
  is waited for as a whole (`Mapping::wait_for`). Threads that fetch the pages they
  miss would break up what the card reads.
- It reads fastest in the order of the file. So a matrix that somebody waits for only
  goes before the others when more than 64 MB would come first.
- Linux goes on in one direction while there is more to read, and what is missing
  elsewhere waits, for up to half a second. So there are two requests of half a
  megabyte at a time, the one that the card works on and the one that its driver
  holds ready. Whatever else a program misses comes after these, in about 10
  milliseconds.

A drive that reads more than a gigabyte in a second sorts nothing. It gets two
portions of 4 MB at a time.

From the SD card of a Raspberry Pi 5, a server with Llama 3.2 1B takes requests after
0.2 seconds in place of up to 9. [DEVELOPMENT.md](DEVELOPMENT.md) has the numbers.

A LoRA adapter is a GGUF file too, with two narrow matrices for each weight
matrix it changes. The multiply adds their product to the matrix's output,
one vector at a time (`model/adapter.rs`). Merging them into the weights
would take a copy of the weights. A control vector is added to the outputs
of the blocks.

On a graphics card the narrow matrices lie beside the model's, and the shaders that
multiply by those multiply by them as well (`model/device/adapters.rs`). The first of
the two products runs at the same time as the one it belongs to, and the second is
added to that afterwards. So an adapter makes each step of a block wait once more. The
scales are part of what a program is recorded for.

Every conversation has scales of its own for the adapters. What a context holds
is good only for the scales it was read with, so the context knows the scales of
each of its places (`Applied`). A new prompt goes on from the first place where
the tokens or the scales differ, and a saved context has them in its file. In
one batch all conversations have the same scales, and those with others wait
their turn. An adapter that tokens turn on (aLoRA) is a change of scales in the
middle of a prompt: nothing before the tokens, and the adapter from the first of
them on, as PEFT trains it. llama.cpp begins one token earlier.

A large model comes in several files (`name-00001-of-00004.gguf`). They are
mapped one after another into a single range of addresses, each from a
multiple of 64 KB on, and their tensor tables become one. A tensor is still
an offset, so nothing past the loader knows of the files.

A model file is untrusted input. Every read goes through a cursor that
checks its bounds, sizes are checked before they are multiplied, and each
tensor's shape is checked against the configuration before the forward pass
may index it. The tests truncate a file at every byte and flip every byte of
its header to make sure a broken file is an error and never a crash.

## Text to tokens

Two tokenizer kinds cover the supported models. SentencePiece models rank a
merge by the score of the token it forms. Byte-level BPE models rank it by
its place in the model's merge list. One loop serves both: it starts from
characters and joins the best adjacent pair until none is left. A heap keeps
the cost of a long word near `n log n` steps instead of `n * n`.

BPE models split text into words first, and each model family defines a
word with its own regular expressions. `tokenizer/pretok_table.rs` holds the
expressions of every family llama.cpp knows, generated from its source by
`tools/gen_pretok.py`. A small backtracking regex engine in
`tokenizer/regex.rs` runs them. The common ones are also written out as
scanners in `tokenizer/pretok.rs`, which are several times faster, and a
test checks every scanner against its expression on thousands of texts.
Gemma 4 has a family of its own: it splits only at newlines and merges raw
UTF-8 bytes with spaces written as `▁`.

A model reads best what it was trained on, and a GGUF file only has the name of
such a family. For some models the name leads to other words than their own
tokenizer makes, in llama.cpp as well. `pretok_own.rs` has the expressions of
those, from their `tokenizer.json`, and `amend.rs` has what a file cannot say. The
chat marks of Phi-3 take the white space after them away, for one. Its chat
format has a line end after each, which the model has never seen. Where the files
of a model contradict each other, the model itself was asked. The logarithms of the
probabilities of four chats add up to -1960 for Phi-3.5 mini with these line ends,
and to -792 without them.

Eighteen families have tokenizers that compose characters before anything
else (NFC), so that an `e` and an accent after it are one `é`. `compose.rs`
does the same, and leaves text that is composed already where it is.

Embedding models bring two more kinds. WordPiece (BERT) cleans the text,
lowercasing it and stripping accents with tables taken from llama.cpp, cuts
it into words, and covers each word from the left with the longest tokens
that fit. Unigram (T5, XLM-RoBERTa) first rewrites the text with the map of
replacements the model carries, then picks, of all the ways to cover the
text with tokens, the one whose token scores add up highest. From each
character on it tries longer and longer texts, and stops where no token goes
on. Two bits for each beginning of a token say so, at a place that its hash
gives, without a look at the vocabulary.

Control tokens such as `<|im_end|>` are only recognized in text the engine
trusts. A chat is rendered as a list of parts, markup and message text
apart, and only markup is searched for control tokens. Somebody typing
`<|im_end|>` into a chat gets those characters, not the end of the turn.

## The forward pass

Every supported architecture is a stack of the same block, so there is one
forward pass and no per-architecture code:

```
h      = norm(x)
x     += [norm] mix(h)                   attention or a short convolution
h      = norm(x)
x     += [norm] ((act(h * Wgate) * (h * Wup)) * Wdown)
```

Most blocks mix positions with attention:

```
q k v  = h * Wq, h * Wk, h * Wv          (optional per-head norms)
q k    = rotate by position (RoPE)
a      = softmax(q . K) . V               over the visible positions
mix    = [gate] a * Wo
```

The LFM models replace some of them with a short convolution, which looks
at the last few positions only:

```
b c s  = h * Wb, h * Wc, h * Ws
y      = sum over taps i of kernel[i] * (b * s)[position - taps + 1 + i]
mix    = (c * y) * Wout
```

Quark runs both on the same input in three of four blocks, and blends what
they put out with a share for each channel. Its blocks also take parts of the
first block's values for the same token (`model/forward/values.rs`).

Mamba blocks (Mamba, Falcon Mamba, Mamba 2, and most blocks of Granite 4.0
H, Jamba and Nemotron-H) carry a state of fixed size from one position to
the next. Pure Mamba models have no feed-forward network. Falcon-H1 runs a
Mamba block beside attention in every layer, on the same input:

```
x z    = h * Wx, h * Wz
x      = silu(conv(x) + bias)            over the last few positions
dt     = softplus(time step)             per head and token
s      = s * exp(dt * A) + dt * x * B    a row of the state per channel
mix    = [norm] ((s . C + D * x) * silu(z)) * Wout
```

The scan runs the tokens in order, but its heads are independent, so the
threads split it by heads, and each takes its heads through the whole
batch while their state stays in its cache. The projections around it read
the batch at once, like every other multiply. `model/forward/mamba.rs` has
the details.

Qwen3.5 and Qwen3-Next replace three of four attention layers with gated
delta nets. Each head keeps a square matrix that maps keys to values. A token
decays it, corrects what it answers for the token's key, and reads it with
the token's query:

```
q k v  = silu(conv(h * Wqkv))            q and k of unit length per head
S      = S * exp(a * softplus(h * Walpha + bias))
S      = S + beta * (v - S k) k^T        beta = sigmoid(h * Wbeta)
mix    = (norm(S q) * silu(h * Wz)) * Wout
```

It is split between threads like Mamba's scan, and the same kernel does the
work in both: scale a row, add to it, and read it. NemoChonk's delta products
correct the matrix three times for a token, each time by another key, value and
beta, and their values are half as wide as their keys. `model/forward/delta.rs`
has the details.

Most architectures change the block a little. Switches cover them, not
code of their own. `model/config/arch.rs` sets them, with an arm per
architecture. Some of them:

- Norms are RMS norms or LayerNorms, with or without gains and biases. OLMo
  2 and EXAONE 4 normalize what each half of a block puts out, not what it
  reads, and Gemma, GLM-4 and PLaMo 3 do both. BitNet also normalizes what
  the output and down projections read.
- Attention and the feed-forward network run one after the other, or side by
  side on the same input (Phi-2, Command-R, Falcon), or side by side behind
  norms of their own (GPT-NeoX). In Nemotron-H a layer is one of them alone.
- Queries and keys are normalized per head or all together, before they
  rotate or after (Hunyuan), or clamped (OLMo). Those of Mistral 3 and Llama 4
  grow with the log of the position.
- Gemma 2 caps attention scores, `cap * tanh(score / cap)`. gpt-oss gives
  each head a learned score, a sink, that joins the softmax with no value
  behind it, so a head can attend to nothing. Qwen3.5 and AFMoE scale every
  element of the attention output by a gate, LFM3 every head.
- The feed-forward network has a gate or none (`down(act(up(h)))`). gpt-oss
  gives its experts biases and OpenAI's SwiGLU, which clamps the gate and the
  up projection.

Rotation is plain, linearly scaled, or stretched for long contexts in one
of two ways. LongRoPE (Phi-3) divides each frequency by a factor from the
file, from a short set or a long one by the length of the context. YaRN
(gpt-oss, DeepSeek) scales the low frequencies, keeps the high ones, blends
the two along a ramp in between, and scales the rotated values up a little.

RWKV models have no attention. Each head keeps a square matrix that every
token decays and writes its key and value into, and the token's output is
that matrix read with its receptance. RWKV-7 also removes what the matrix
held for a key before it writes the new value. The blocks normalize with
layer norms, and every input moves part of the way toward the previous
token's. They run a path of their own, in `model/rwkv.rs`.

Gemma 3n carries four residual streams at once. One is active, and attention
and the network work on it. A learned router mixes the streams into a
prediction of each before a block, and after it corrects all of them by what
the block changed in the active one. `model/forward/altup.rs` has that path.

Inkling 2 (Thinking Machines) runs a path of its own too, in
`model/forward/inkling.rs`, with its weights bound by `model/inkling.rs`. Its
blocks read more than one residual stream. The first block of every group
of six keeps its input aside and starts a new stream, and the inputs of each
block's attention and experts attend over depth: the kept streams and the
current one are normalized, scored against a learned query, and summed with
the softmax of the scores. Attention has no rotation. Each head also makes a
short relative query that dots with a learned row per distance, and that
bias, minus a sink score per head, joins the scores after their scale.
Queries and keys are capped in length, values are normalized, and short
convolutions with a residual run over the keys, the values and both block
outputs. Inkling 2 Mini runs layers 6 to 17 three times. Each later pass
starts from the same input, takes gated messages mixed from the previous
pass's outputs, and keeps its own key/value cache and convolution state, so
the 24 layers have 48 cache slots.

`model/config.rs` turns the architecture name and its metadata into
model-wide switches (how positions are rotated, the activation, embedding
and logit scaling) and one `LayerSpec` per block. A layer's spec says how it
mixes positions, how many heads it has and how wide they are, how much of
each head rotates and with which base, how far back it looks, and whether
it reads another layer's keys and values. Layers can differ in all of
these, which is what Gemma 4 and the LFM models need. Gemma 4 also gives
each block a small input of its own, looked up per token.

In a mixture of experts, the feed-forward network is many small networks.
A router scores them for each token, the best few run, and their outputs
are summed with the router's weights. The tokens of a batch are sorted by
expert, so each expert multiplies all of its tokens at once, and every
expert in use runs in the same multiply. A generated token wakes the
threads twice per layer, whatever the number of experts it uses.

Embedding and reranking models put out one vector for a text instead of a
next token: the mean of all positions, or the first or last one
(`model/embed.rs`). Encoders (BERT, nomic-bert) read the whole text at once,
with attention that looks both ways, through `model/encoder.rs`, and many texts
at once on a graphics card. Decoders
(Qwen3-Embedding) read it like a prompt, and EmbeddingGemma runs as a decoder
whose attention looks both ways, in one batch. A reranker reads a query and a
document together and scores the pair with a small classifier on that vector.

Decoders read several short texts in one batch (`Session::eval_texts`). The texts
stand one after the other in the cache, positions begin anew with each, and a row
sees none before its own text. That holds where attention is all that tokens learn
of each other by. Convolutions and recurrent states go on from one row to the next.
On the CPU a text gives the same bits in any company, unless the model has experts.
The blocks that attention is computed in are counted from the beginning of each text
for that, and texts of fewer than eight tokens are read alone.

On the CPU a text that begins like the one before it is read on from there, where the
result is made of the last token alone. The pairs of a reranking decoder begin with the
same instruction and question, which are most of a pair when the document is short. The
rest is read in batches that end where those of the whole text would, so that it gives
the same bits (`reusable` in `model/embed.rs`).

Three choices keep it fast:

- **Matrices that read the same input run together.** The query, key and
  value projections share one input, and so do the two halves of the
  feed-forward gate. The input is prepared once and the threads are woken
  once for the group.
- **The last layers do less.** Only the final token's logits are read.
  Once no later layer keeps anything for later tokens, only that token goes
  on through the rest of the model. That is the last layer in most models,
  and more than half of Gemma 4, whose last twenty layers reuse the caches
  of earlier ones.
- **Positions are exact.** Rotation angles are computed in 64-bit floats,
  which keeps them accurate hundreds of thousands of tokens in.

## Multiplying by quantized weights

Nearly all the time goes to one operation: a weight matrix times an
activation vector. The weights are quantized, typically to 4 or 5 bits each.
SmaLLM never expands them to floats. It does the multiply in integers:

1. The activation vector is quantized to 8-bit integers, once per multiply.
   It is cut into groups that match the weight format, 32 or 256 values, and
   each group gets its own scale so that its largest value maps to 127. A
   few formats have blocks of 64 or 128 that span several groups of 32, as
   they do in ggml.
2. Each weight row is reduced against it with integer dot products, 32
   weights at a time in one register.
3. One floating-point multiply per block applies the weight scale and the
   activation scale.

Every weight format reduces to the same shape, which is what makes one plan
fit all of them:

```
weight[i] = scale[i / 16] * q[i] + offset[i / 16]
```

`q` is a small integer, and the scales and offsets are floats shared by 16
weights. The `q` part becomes the integer dot product. The offset part needs
only the sum of each 16 activations, which is computed once when the vector
is quantized.

The i-quants (IQ1 to IQ3) store indices into grids of eight or four values
each, which `tensor/iq_tables.rs` holds, generated from ggml's source. Their
grid values become `q`. The ternary formats store -1, 0 and 1, and MXFP4
stores 4-bit floats with a power-of-two scale for every 32 weights. NVFP4
stores the same 4-bit floats with an 8-bit float scale for every 16, Q2_0
stores 2-bit values with a scale for every 64, and Q1_0 stores only signs,
with a scale for every 128. They all fit the same shape. `tests/quant.rs`
checks every format against ggml's own expansion, number for number.

`tensor/quant.rs` is the single description of each format's bit layout, as
plain scalar code. All of them are written again with SIMD in
`kernels/x86.rs` and `kernels/arm.rs`, and the tests hold every kernel to the
scalar result on random blocks, on extreme values and on every row length.

TQ1_0 packs five ternary digits in a byte, as a fraction of 256 whose first
digit is the most significant. A digit is zero below a third and two above two
thirds, so two comparisons count it, for every byte of a register at once.
Three times the byte, without what goes over, is the fraction that begins with
the next digit. PTQ1_0 packs them the same way in blocks of 128 weights, whose
last 8 are in two bytes of four digits. PQ2_0 is Q2_0 in blocks of 128. Both
come from Prism ML, and ggml has only the first.

The low-bit formats with blocks of 256 weights (Q2_K, Q3_K, IQ1, IQ2 and
IQ3) share one kernel shape on each CPU. Their weights are small integers
times an integer factor per 16 or 32 weights, so a block is summed as
integers and scaled once. `tensor/low.rs` gathers the factors and where the
weights lie in a grid. The grids are packed to two bits per value in the
program, and written out to eight bytes per entry, 2 to 16 KB, the first
time a kernel needs them.

A helper of a kernel has to be inlined into it. The program is compiled
with little inlining, to be small, and a helper that is called instead has
once made prompts 2.3 times slower without changing a result.
`tools/check_kernels.py` looks for such calls in every release.

| Backend | Runs on | Byte multiply |
|---|---|---|
| `scalar` | Everything. The reference for the others. | Plain loops the compiler vectorizes. |
| `avx2` | x86-64 with AVX2, FMA and F16C | `vpmaddubsw`, `vpmaddwd` |
| `avx2+vnni` | x86-64 with AVX-VNNI as well: Intel since the 12th generation and the N100, AMD since Zen 5 | `vpdpbusd` for tiles |
| `avx2+avx512vnni` | x86-64 with AVX-512's form of it: AMD's Zen 4, Intel's 10th and 11th generation Core | `vpdpbusd` for tiles, in registers of 256 bits |
| `neon` | Every ARM64 CPU | `smull` and pairwise adds |
| `neon+dotprod` | ARM64 with the dot product extension, such as the Raspberry Pi 5 and the RK3588 | `sdot` |
| `rvv128`, `rvv256`, `rvv512`, `rvv1024` | 64-bit RISC-V with vectors of version 1.0, in registers of that many bits | `vwmacc.vx` for tiles, `vwmul.vv` for rows |
| `exact` | Everything. For measuring accuracy. | None: weights are expanded to floats. |

The backend is chosen once, when the process starts, from what the CPU
reports. `SMALLM_KERNELS=scalar` or `SMALLM_KERNELS=exact` overrides the
choice.

A backend is a table of function pointers, `kernels::Kernels`. That table is
the seam for other devices. A session takes its kernels as a parameter, and
the C API already carries a `device` field for choosing one.

## Reading a prompt: tiles

Generating a token multiplies each weight row by one vector. Reading a
prompt multiplies it by a batch of them, 64 by default, or 128 for a model
with experts, and that changes what is worth doing.

The kernels above unpack a row's blocks while they multiply. For a batch
that would unpack every row once per vector. So a batch of 8 or more
vectors takes another route:

1. A few rows are unpacked once into a **tile**: 8 rows with AVX2, 4 with
   NEON. Unpacking 6-bit weights costs the same as multiplying them, so
   paying it once per row instead of once per vector is most of the gain.
2. The rows of a tile are interleaved. Columns are taken four at a time,
   and for each run of four the tile holds those weights of its first row,
   then of its second, and so on. A register loaded from that spot has one
   32-bit lane per row.
3. One multiply then serves every row of the tile: the four activation
   bytes are repeated in every lane, and each lane's sum is one row's
   result. Nothing is added across lanes at the end, which is what a
   row-at-a-time kernel spends a third of its time on.

x86's byte multiply takes unsigned weights, so on x86 signed weights are
shifted to be zero or more when a tile is filled, and the shift moves into
the tile's offsets. NEON's `sdot` multiplies signed bytes, so NEON tiles go
the other way: a format's zero point (8 for Q4_0, 32 for Q6_K) comes off the
weights at fill time, and the tiles of most formats need no offset term.

RISC-V's vectors have no multiply that adds four bytes in a lane, so their
tiles take one column at a time instead of four. A register holds a weight
of each row, as many rows as it has bytes (32 on a CPU with registers of 256
bits), and one multiply takes a whole column times one activation. The
products are added in 16 bits for as long as the format's weights let them
fit: 32 columns of Q4_0, 2 of Q8_0. Rust has no intrinsics for these
instructions, so the kernels are inline assembly, built for three sizes of
registers and chosen when the process starts.

A tile meets four vectors at once, with AVX2 and with NEON's dot product
extension, so each weight register loaded serves four. On NEON `sdot` by
lane repeats four bytes of one vector across the register. On x86 they are
broadcast. Formats with one scale per 32 weights or more (Q4_0, Q8_0, Q4_K
and others) sum 32 columns as integers before scaling, where the tile's
scale layout steps every 16, and their offsets join the same loop with one
multiply-add per 32 columns, times the sum of the activations there. A
single vector, which is what a batch may have left over, takes the same
operations in the same order, so a token's results never depend on how its
batch was grouped.

A thread fills up to three tiles at a time, as many as fit in about 32 KB,
and each group of vectors meets all of them before the next group. A
batch's activations outgrow the nearest cache, so this way they come from
further out once for several tiles instead of once for each.

A tile lives in a few kilobytes of scratch memory per thread, so this route
costs no memory to speak of. The weights stay in the model file. llama.cpp
gets its batch speed from a rearranged copy of the weights that it keeps in
memory, which is why it holds hundreds of megabytes of its own for a model
that SmaLLM runs in a few.

`tensor/quant.rs` has the portable way to fill a tile, and each backend
fills the common formats with its own instructions. A test holds those to
the portable fill bit for bit.

Generation does not use tiles, and neither do prompts with fewer than 8
tokens left to read. One vector per row leaves nothing to share the unpacking with, and at
that point speed is set by how fast memory delivers the weights, not by the
multiply. The row kernels add their floats in another order than the tiles, so
the last digits of a result differ between the two. A prompt that is mostly in
the context already has few tokens left to read, and may then be answered in
other words than one that is read whole. A request that must not depend on what
came before it sets `repeatable`: it goes on from whole batches in the cache
alone, whose tokens took the tiles (`shared_start` in `src/generate.rs`). With
`cache_prompt` set to false it reads all of its prompt. The row kernels read each row
from start to end, one stream that the hardware prefetcher follows well.
On NEON they take four blocks of 32 at a time and scale them together:
four sums in the lanes of one register, four scales gathered and converted
at once, and the format's zero point taken off through the activations'
sums. Reading four rows at once shares more work, but four streams 1 KB
apart came from memory 20 to 50 percent slower on a Cortex-A76.

### Rows of floats

Weights that are floats, in 32 bits, 16 or 8, are multiplied as they are
(`mul_f32` and its kin in each backend). Those in 8 bits have factors beside
them, one for a matrix or one for each of its rows, which the outputs are
multiplied by at the end. Every output is one running sum with as many lanes as
a register has. It is the same sum whatever else is computed beside it, so a
token's results do not depend on its batch here either.

A sum alone leaves a core waiting: a multiply-add takes four cycles, and two
can start in each. So a batch's outputs are made in blocks whose sums fill the
registers, three rows with four vectors on AVX2 and four with four on NEON.
Rows of smaller floats are widened once for the whole batch. The inputs are
taken 1,024 at a time, which keeps the vectors in the first cache and a set of
24 rows in the second. A lone vector meets four rows at a time on x86, and each
row is read from its start to its end, since few long streams come from memory
faster than many short ones. ARM's cores do best with one stream, so there it
is one row after the other.

Qwen2.5 0.5B in 16-bit floats reads its prompt at 1,104 tokens per second this
way on eight cores of an i7-14700K. One row and one vector at a time gave 532,
and llama.cpp's 712.

### Folded weights

When a weight may only be -1, 0 or 1 times a scale that a group shares, one
large weight sets the scale and its neighbors become zero. The ternary models
of Prism ML (Bonsai 2) avoid that. Each row was multiplied by signs and by a
Hadamard matrix, block by block, before it was rounded. All entries of such a
matrix have the same size, so every weight is spread over its whole block and
none stands out.

Signs and a Hadamard matrix undo themselves. So a matrix times `x` is the
stored matrix times `x` with the same signs and the same transform, and the
weights are used as they are. `gguf/fold.rs` reads from the metadata
(`prism.hadamard`) which matrices are stored so and how. `Engine::multiply`
folds an input before it is rounded to 8 bits, once for all matrices that read
it. The fast transform takes one addition per element for each time a block can
be halved, 10 for blocks of 1,024. That is 2 percent of the time of a token
with the 27B model, and with the rounding 6 percent of a prompt's.

Adapters read the input as it is, since they are trained on weights that are not
folded. A row that is read alone, as the embedding of a token, is folded back
instead. The value heads of a gated delta net are in another order in the file
than they were when its output was folded, so they change places first.

## Attention and the key/value cache

Each layer stores one key and one value vector for every position it has
seen, per key/value head. A new token's attention is two passes over that
history: a dot product of its query with every key, then a weighted sum of
every value. Models share one key/value head between several query heads,
and the kernels handle all the query heads of a group in one pass over the
keys.

A prompt's tokens would each read the whole history again. They go through it
together instead, 64 positions at a time (`forward/attend.rs`). The keys and
values of such a block are unpacked to floats once for up to 48 queries. The
matrix multiply of the image encoders then computes sixteen scores of six
queries at a time, and sixteen elements of six sums. The softmax is taken
block by block. A query keeps its highest score so far and the sums under
weights relative to it, which shrink when a higher score comes. So a thread
needs room for one block, however long the context is. Writing the keys and
values is shared out as well, a head of the cache to each thread.

The cache is allocated in chunks of 256 positions, as positions are filled:

- Memory follows the tokens actually in the context, not the configured
  window.
- The window has no built-in maximum. It ends where memory does.
- Nothing is reserved up front, which matters on systems that do not
  overcommit memory and in 32-bit address spaces.

Keys and values are stored as 16-bit floats, as llama.cpp stores them, so
a position costs `key/value heads x head size x 4` bytes for every layer
that has a cache. That halves both the memory and what attention reads, and
at a 4,096-token context generation is about 14 percent faster than with
32-bit floats. `--cache-type f32` keeps them exact, which the tests that
compare against exact math use. DeepSeek's latent attention caches one
compressed row per position instead of a key and a value per head. Layers
that reuse another layer's cache, as the last twenty of Gemma 4 do, and
convolution layers cost nothing per position. A conversation can be rolled
back to any earlier position, which is how a chat that shares its beginning
with the last one skips the shared part.

`--cache-type q8` keeps 8-bit integers with a scale for every 32, which
takes 56 percent of the memory. The query is rounded the same way, and the
scores are integer products. Keys are rotated before they are rounded
(`to_q8` in `kernels/mod.rs`): the Hadamard transform spreads an element
that stands out over the whole row, where it no longer takes the precision
of the 31 others in its group. Queries are rotated too, so the products stay
the same. llama.cpp does this as well. On Qwen3 0.6B the rounding costs three
times as much without it. Values are not rotated, since it made no difference
there.

`--cache-type q4` keeps 4-bit integers, in 29 percent of the memory when the
context is long. Rounding each key to 4 bits as it comes ruins some models:
the perplexity of Qwen3 0.6B goes from 24 to 111. In its first layers one of
128 elements makes up more than nine tenths of a key, and it is nearly the
same for every token. The error follows the size of the whole key and drowns
what tells the tokens apart. So the cache does more (`Packed` in
`model/kv.rs`):

- A chunk of 256 positions has 8 bits while it is written. It is packed when 32
  more positions have followed, which is further back than a step ever goes. A
  step of guesses ends before the position that packs one, since those before it
  still attend to the 8 bits (`KvCache::rows_alike`).
- The mean of a chunk's keys is taken out and kept once.
- The first 4 rows of the context stay in 8 bits. Models rest most of their
  attention on the first token, so an error there reaches every answer.
- Values are rotated as well, and the sum of them is turned back.
- The scale of every 32 is the best of eight attempts.
- A chunk that is opened again, since the conversation was cut back within it,
  knows what its rows were packed as. The rows that stay get the same bits
  again. The start that many requests share would otherwise be rounded anew
  for each and wear down.

| Qwen3 0.6B (Q4_K_M) | f32 | f16 | q8 | q4 |
|---|---|---|---|---|
| Perplexity (20,480 tokens of WikiText-2) | 16.90 | 16.90 | 16.93 | 16.94 |
| Mean KL divergence from f32 | 0 | 0.0102 | 0.0122 | 0.0156 |
| Cache for 8,000 tokens | 1,879 MB | 940 MB | 529 MB | 276 MB |
| Prompt of 2,000 tokens, tokens/s | | 1,140 | 1,127 | 1,087 |
| Generation after it, tokens/s | | 64.3 | 75.1 | 81.5 |
| Prompt of 8,000 tokens, tokens/s | | 523 | 511 | 473 |
| Generation after it, tokens/s | | 27.6 | 37.8 | 48.0 |

The 0.0102 is what any change in rounding does to this model (i7-14700K, 6
threads, best of several runs while the desktop was in use). The same
divergence for other models, with 8 and with 4 bits:

| Model (Q4_K_M) | q8 | q4 |
|---|---|---|
| Llama 3.2 1B | 0.0027 | 0.0049 |
| Qwen3.5 0.8B | 0.0035 | 0.0050 |
| LFM2.5 1.2B | 0.0042 | 0.0059 |
| Gemma 2 2B | 0.0055 | 0.0060 |
| Phi-4-mini | 0.0045 | 0.0054 |
| Granite 3.1 1B MoE | 0.0110 | 0.0139 |
| DeepSeek Coder V2 Lite | 0.0124 | 0.0146 |
| Gemma 3 270M | 0.0148 | 0.0259 |

Layers that attend over a window (Gemma 2, 3 and 4, gpt-oss, LFM2, Inkling)
free the chunks that fall behind it. How far back a chunk may still be
needed depends on the conversation, so the generation loop tells the
session: while a prompt is read, only the window counts, and from the point
where an answer starts, so does everything after that point, since the next
turn goes back to it. The first 256 positions always stay, so that a short
system prompt is found again. A cut-back to where data was freed reads the
tokens again from the start, as a recurrent model does. Shifting a full
context checks that the windows at the new length are held, and otherwise
also reads the remaining tokens again. A cache read by several layers keeps
what the widest of their windows needs.

DeepSeek V2 and V3 attend through a latent. Each position keeps one small
latent vector and one rotary key that every head shares: 576 floats per
layer in DeepSeek V2 Lite, where its heads' keys and values would take
5,120. A head's key and value are projections of the latent, but the engine
never computes them. It moves each query into the latent space instead,
through the key half of the head's projection, and scores the latents
directly. The weighted sum of latents then goes through the value half.
Older files store both halves in one matrix, whose key rows are read
transposed, one row at a time. Newer files store the key half transposed
already. `model/forward/mla.rs` has the details.

A convolution layer keeps the inputs of its last few positions instead of
a cache, a few kilobytes. Rolling it back needs inputs that are gone, so
`model/conv.rs` keeps the last eight positions' inputs as well, and saves
every layer's state each 256 positions. A short rollback costs nothing. A
longer one restores the last saved state before the cut and reads the
tokens after it again.

A recurrent block (Mamba, RWKV) folds each token into a state of fixed
size, a matrix per head, so it needs no cache that grows. A state cannot be
taken apart again, though. `model/recurrent.rs` saves every block's state
before the last token of each prompt, and keeps one copy. Going back into a
reply restores the state after the prompt before it, and the reply is read
again as one batch, which is quick.

Guesses are taken back at every other step, and need no copy. A block leaves
them out of its state. It runs them through a copy of one head's matrix at a
time, which stays in a core's cache, and keeps what each of them would put into
the state: a key, a value and a few factors. The next batch takes in the guesses
that stayed, before its own tokens. The state is then the one that single tokens
would have made, to the last bit.

When the window is full, the session drops the oldest tokens after a kept
start: the first token, or the conversation's opening. The tokens after the
gap move down, and their cached keys are rotated back by the size of the
gap, which is all a rotary position embedding needs to place a key at a new
position. Nothing is read again, and the kept tokens still carry what they
took from the dropped ones, as in llama.cpp's context shift.

**Saved contexts.** `model/state.rs` writes what the model keeps of the
tokens to a file, as it is in memory: cache chunks, convolution states and
recurrent states. A fingerprint of the model file, the rotary tables and the
cache type keeps a file from being loaded where it would not fit. What the
file says is checked before it is used, and a file that ends early leaves an
empty context.

## Threads

A forward pass runs a few hundred short parallel loops per token, so the
cost of starting a loop matters more than anything else in the pool:

- Workers spin for 200 microseconds after a loop ends before they sleep. The
  next loop usually arrives within that time and starts in nanoseconds.
- Work is cut into chunks that the threads claim from a shared counter. A
  fast core takes more chunks than a slow one, so mixed CPUs are used
  evenly without knowing which core is which.
- Small jobs run on the calling thread. Waking the pool for them would cost
  more than the work.
- The steps around the matrices run in parallel too once a batch is large:
  rounding the activations to 8 bits, and the gate of the feed-forward
  network. Left serial, they were a fifth of the time on eight threads.
- No more threads take part than there are cores for them, which may change
  while the program runs. The pool asks the system once in 256 loops, a short
  call for each thread, and those that are too many sleep. Two threads on one
  core would wait for each other in every loop. A loop is cut as before, so the
  results do not follow from who takes part.

Generation and prompt reading get separate pools of threads, because
they are limited by different things. Generating one token reads every
weight once, so it waits on memory: one thread per performance core, and
the slow cores would only add threads for the fast ones to wait on. A
prompt is read in batches, where each weight serves many tokens, so it is
arithmetic and every core helps: one thread per physical core, slow cores
included. On an Intel Core i7-14700K that reads a prompt 28 percent faster
than the eight performance cores alone. Two hardware threads on one core
help neither.

Fewer threads can generate faster still. On a Raspberry Pi 5 two cores ask for
all that its memory gives, and two more only have it switch between more places.
Three threads or more switch less when each takes small pieces of 16 KB in
turns, since they then read next to each other. Which way is the fastest depends
on the memory, on the model and on what else runs. So steps of one token are
timed in other ways now and then, two steps of each in turns, and the fastest
way stays (`model/pace.rs`). It starts with all threads, tries small pieces, and
then a fourth fewer threads each time, as long as that is no slower. The threads
that are left out sleep. A number that `--threads` names stays, and only the
pieces change. What is computed is the same.

## Sampling and the generation loop

The sampler narrows the candidates in llama.cpp's default order: logit
bias, the repetition, frequency and presence penalties, DRY, top-n-sigma,
top-k, typical, top-p, min-p and XTC. Then the temperature, fixed or moved with the
entropy of what is left, and a random draw. A step whose setting is off is
skipped, and a temperature of zero takes the best token. Mirostat replaces
the truncating steps: it keeps the tokens whose surprise is under a running
estimate, which it moves after each choice toward a target.

The defaults come from the model file where it recommends them
(`general.sampling.*`), below the settings file and the command line.

The loop in `generate.rs` does the bookkeeping around it:

- **It reuses the context.** When a new prompt starts with the tokens
  already in the session, only the rest is evaluated. Every turn of a chat
  after the first works this way.
- **It streams whole characters.** A token can end in the middle of a UTF-8
  character. The text is held back until the character is complete.
- **It holds back possible stop strings.** Text that could be the start of a
  stop string is not shown until it is clear that it is not one.
- **It trims long chats.** When a conversation outgrows the window, the
  oldest turns are left out and the system message is kept.
- **It keeps reasoning apart.** Thinking models write their reasoning
  between `<think>` tags, in Gemma 4's `<|channel>thought` block, in
  Inkling 2's `<|content_thinking|>` messages, in OpenAI's Harmony format on a
  channel other than the final one or, in Muse's messages, to themselves
  (`to=self`). Others have marks of their own, which are read off the model's
  chat template. A small state machine follows them, so the reasoning can be
  shown faint, sent as its own field, or left out, and the marks never reach the
  output. Most marks are a token each. Where the vocabulary has none for them, or
  they have a word in them such as Kimi K3's `<|open|>think<|sep|>`, their text is
  followed (`generate/marks.rs`), and held back while it may be the beginning of
  one.

### Answers that follow a grammar

`grammar/` keeps an answer to a grammar, given in llama.cpp's GBNF or as a
JSON schema, which `schema.rs` turns into one. Rules are compiled to byte
ranges, so a token that ends in the middle of a character needs no special
case. What may come next is a set of stacks, as in llama.cpp: the next byte
range on top, and under it the places to return to.

The states a grammar reaches are numbered as they are met, and the moves
between them kept in tables. Most of a JSON document is in the same few
states, so nearly every byte is one look at a table. The tables are dropped
when there are more than 2,048 states, which only a grammar with long
counted repeats reaches.

GBNF can ask for tokens too, by number or by name (`<think>`). Those stand on a
stack like a byte range does, and a token passes them as a whole. A token that
is asked for anywhere is never met by its text, as in llama.cpp. Control tokens
write nothing, so no class of characters lets them through, but a literal that
spells one out, such as `"<|channel|>final<|message|>"`, is met by the tokens. A
grammar with the tokens around the reasoning holds the reasoning as well, and
any other the answer alone. One may also wait for a trigger: the answer is free
until that is written, and then the grammar follows what was written since.

The members of a JSON document come in the order of its schema. The arguments of
a tool call may come in any order, each at most once, and none that is required
may be missing at the end. Rules for every order would be too many, so there is a
step of its own for that. While it is on a stack, the entries under it say which
members came.

The sampler picks a token freely first, and the grammar checks it, which
takes about a microsecond. Only if it does not fit is the whole vocabulary
masked and a second token picked. Drawing by probability, the two steps
together choose each token as often as drawing from the fitting ones alone
would. The mask walks the vocabulary in sorted order, so tokens with the
same beginning share its work, and a beginning that does not fit skips all
of them. For Llama 3's 128,256 tokens that takes 0.7 ms on average and 3 ms
inside a string (Intel Core i7-14700K), and the masks of 64 states are kept.

Reasoning is not constrained, when it is told from the answer. A mark before
the answer that is spelled in letters is let through, and held to its text. An answer
that nothing can follow ends at once, without evaluating the model again for
an end token.

### Guessing ahead

Generating one token reads every weight from memory, and on most machines
that is what takes the time. A batch of a few tokens reads the weights once
for all of them. So when the next tokens can be guessed, the loop evaluates
the last token and its guesses together (`Session::eval_rows`) and takes the
logits after each. The sampler then picks the tokens one by one, as always.
The first pick that differs from the guess ends the batch, and the context
is cut back to there.

A batch of guesses, a token and up to 15 after it, is multiplied row by row
as a single token is. Tiles would be faster for so many and round in another
way, so the batch says that it does not want them (`Engine::tiles`). Its
logits are the same to the last bit, and the random draws come in the same
order too. An answer is the same byte for byte with and without guesses. Tests
check that for every architecture, and the golden tests for every real model.

A guess is the only way a grammar leaves, the tokens of a draft model, or
what followed the longest earlier match of the end of the context, at least
three tokens long. How far it goes depends on what it is worth. The loop
measures what a guessed token adds to the time of a batch (`model/cost.rs`), and
how often each kind of guess was right of late. A token is guessed while the
chance that it is reached and right is worth more than what it adds. The first
few add little, since their arithmetic fits in the time that a token waits for
memory, and those after the seventh have a cost of their own. The times of
batches jump about where other programs run, so each one changes what is known
by no more than it can tell. What a guess adds shows only where some are made.
So the longer there were none, the less it is taken to add, until one is tried.
A match gets longer with each guess that is right, and longer matches are right
more often.
Models with a recurrent state guess too. Their blocks leave guesses out of the
state until it is known which of them stay (see [the cache](#attention-and-the-keyvalue-cache)).

A draft model says how likely each of its tokens is, and is believed as far as
it was right before. It is asked where it wins more than a look at the context
would. When it has cost more time than it won, it rests for a few tokens.

A draft model can be any small one with the same vocabulary. Others are
trained for one big model, and read what its layers make of each token, which
the session keeps for them (`model/given.rs`). EAGLE-3 goes on from there token
by token. DFlash guesses a block at once: the last token and a row of masks
attend to the text and to each other, and each mask scores the token in its
place. In DFlash 2 the tokens of a block also look at the one before them. What
attention and the network of each layer read and put out of a token takes in a
share of its neighbor's, with weights that the token makes itself
(`model/draft.rs`).

Some models bring a block of their own for this, trained with them (multi-token
prediction). Qwen3.5's comes after its last block, and models with experts have
one too. It reads what the model made of a token and the embedding of the token
after it, and scores the one after that with the model's own output matrix. Its
output is what the next guess goes on from. The program and the server use it
without being asked (`Session::use_predictor`). It may also have a file of its
own, for `--model-draft`.

Such a block is small, and the output matrix is not. Qwen3.5 0.8B has 248,320
tokens, and scoring them reads two fifths of its file. So a block scores only
those that the text is likely to use, 256 at a time (`model/draft/listed.rs`):
those near the tokens it had so far, and the common ones, which come first in a
vocabulary. In English and in code that is an eighth of them, with 95 of 100
tokens that come. A guess takes 5 to 10 percent of a token's time then, where
it took 40. A token that is not scored is not guessed, and the model finds it
anyway.

The masks of a block know nothing of what the others settle on, and a word that
fits in its place may not fit after the one chosen before it. So the later
kinds go through the places in turn (`model/draft/heads.rs`). DFlash 2 weighs
the best tokens of each place by the last one, and DSpark all of them. DSpark
also says how likely its guess is right, which held to within a tenth on the
three models tried. In LiLiCorr a small transformer reads the best tokens
of all places at once, and makes two rows of each: what should stand before it
and what after.

A block has as many masks as there were right guesses in a row of late, and
three more. Each one takes time. They also see each other, and with one of the
models tried, more of them made the first ones worse.

### Answers that go on after a break

A job of `smallm batch` that is broken off goes on in the middle of an answer. The
first time nothing of the model's state is saved for that, only the tokens that were
written. They are a few bytes each, where a context takes megabytes. The next run
reads the prompt again and takes the tokens as guesses, 15 at a time. A guess is
checked by computing what the model writes there, so the loop comes out in the state
it was in, with the context, the random draws, the grammar and the text all as they
were. A token that would not have been written, because the file is damaged or
another device computes now, is noticed. Llama 3.2 1B goes through its tokens 2.5
times as fast as it wrote them, on four efficiency cores of an i7-14700K. They are
kept in a `Record` (`generate/record.rs`).

The result is the same to the byte, because of three more rules:

- **A prompt is read in the same batches each time.** Its last digits depend on
  them. A context that holds part of a prompt already only counts as far as it was
  read in whole batches from the first token (`Whole` in `model/context.rs`), and
  not past a chunk that has been packed into 4 bits since. The size of a batch does
  not follow the number of threads (`SessionConfig::steady`), nor who else waits
  (`Session::read_evenly`).
- **Nothing else of the run gets into an answer**: not how many requests there are
  at once, which the engine sees to, nor the clock. Templates that state the date
  are told when the job began. Names and seeds come from a hash of the request, the
  model and the settings.
- **The files on the drive always fit together.** Results are written in order, so
  the file is at any time the beginning of what it will be. What is not in it yet is
  in a journal. Each line of that has a checksum and stands for itself, so a damaged
  one costs what it says and no more.

A bit may flip in all the hours that a job takes, and an answer with another letter
in it looks as good as before. So a result gets a CRC-32 as soon as it is made, and
the journal keeps those of the results in the file until the job is done. The file is
held against them when a job goes on and before it ends. A result that does not fit
is made again, and the good ones after it wait in the journal until then. The
checksum of the whole file (`--sum`) is put together from those of its lines
(`crc32.rs`), so nothing that was read back is in it.

`batch/tests.rs` cuts both files at many places, flips bits in every line of them,
and compares the results.

### Contexts that outlast the power

Where a prompt takes longer to read than the power lasts, its tokens are no help. So
once a request was broken off, the next run keeps its context on the drive as it
grows (`model/kept.rs`), and the one after that goes on from there.

- **Only what is new is written.** A part of the file has the keys and values since
  the part before it, and the states of recurrent blocks as they are now. Packed
  chunks of the cache come once more where they have changed. A file that is twice as
  long as the context is in memory is written anew.
- **The length of a part is written last**, after its checksum. A part without one was
  broken off. A drive may not keep that order, and then the checksum is wrong. What
  comes before such a part counts. With `--check-weights` the length waits for a check
  of the model too, since nobody would notice what a wrong weight has computed.
- **Within a prompt a save comes after a whole batch**, so the next run reads the rest
  in the same batches and with the same last digits.
- **Within an answer it comes between two steps.** A note says which token is next and
  what the sampler has come to. All else follows from the tokens, which go through the
  loop once more without the model (`generate/left.rs`): the text, the reasoning, where
  the grammar stands, and the calls of tools.
- **Saves take 5 percent of the time at most.** Each waits 20 times as long as the last
  one took. The first comes after one batch, and the next ones after twice the time
  each, up to `--save-every`. So a short run keeps at least half of what it did.

The tests break an answer off at every save, for models of all kinds, and compare it
with one that ran through. In a test with the real program it was killed every 6
seconds, on four efficiency cores of an i7-14700K. Two prompts of 2,440 tokens for
Qwen3 0.6B take longer than that there. The job was done after 9 runs and 53 seconds,
where it takes 31 in one go, and the results were the same to the byte.

### A bit that flips in the model

On the CPU the weights are used where the system has the file in its cache, so a
page with a flipped bit is there for every program until it is dropped. With
`--check-weights` it is found by two kinds of checksum:

- **CRC-32 at the start** (`cli/src/weights.rs`), against a file that the user can
  make or check with other programs. What does not fit is dropped from the cache and
  read again, before the model is opened. No thread uses the pages at that time, and
  a damaged header does no harm.
- **A sum of words while the program works** (`gguf/integrity.rs`), against what it
  was at the start. For each eighth 64-bit word it has their sum, and the sum of what
  that was after each one. The compiler makes vector code of it that is as fast as
  the memory: 29 GB/s on four efficiency cores of an i7-14700K, where XXH64 has 18.

A check says that a bit has flipped since the last one, and not when. So the journal
of a job gets a mark after each check that went well, and what stands below the last
mark does not count. The next check waits 50 times as long as the last one took. A
save in between brings everything to the drive, for the next check to confirm.

The program does not repair itself. It ends, and all that has to be done is done in
order at the next start, which has to work after a power cut anyway. In a test two
bits were flipped in the file cache during each of six jobs with SmolLM2 135M. All
were found, and the results were right. Without the check all jobs ended with status
0 and wrong answers from the first flip on, also those that began after it.

### Telling a long computation from one that hangs

Every parallel loop counts, and so does each wait for a GPU (`pulse.rs`). A loop
over the rows of a long prompt can take a second on a slow board, so the thread
that began it counts each share of it that it takes as well. What is long and runs
on one thread has signs of its own: merging the tokens of a long text, decoding and
resizing an image, locking a model in memory, saving a context.

What comes from the drive counts as well, each 128 KB that are read ahead and each
tensor that a model is made of. A thread that waits for weights counts what comes
for others too, since its own come after that. So a slow card is told from one that
has died. No more than 64 such pieces are on their way at a time (`gguf/ahead.rs`).
Where the queue of a card is full, the thread that asks cannot even be stopped, so a
program that gave up on a dead card did not end when the whole file was asked for at
once.

A thread carries the pulse of the request it works for, and that is what counts.
So each request can be told from the others. One that waits says for what: its
turn, or a client. `cli/src/watch/` looks at all of them once a second. All is
well once each request that is due has moved since the last time that all was.
Requests that wait for their turn are not due while others go on. When all of them
wait, each for the others, they are stuck.

The thread that looks does none of the work, so it would go on in a program that
hangs. It only says that all is well after it saw the work move. It counts its own
looks and not the time, so a program that was stopped for an hour is not taken for
one that hung for an hour.

### Several conversations at once

Sessions can share what runs the model, its threads and buffers
(`Session::sibling`), and be used from different threads. The server keeps
four contexts that way and answers as many requests at once.

Each thread runs the generation loop for its own session and knows nothing
of the others. They meet in `model/shared.rs`. A step, one token or a few
guesses, waits there for the steps of the others, and one of the waiting
threads runs all of them as one batch. Streaming the weights past the cores
takes most of the time, and it is done once for all. Everything else, such
as a part of a prompt, runs alone, and the two take turns. So a long prompt
holds up the others for one batch of it at a time.

A graphics card reads prompts faster in larger batches, and the others would wait
longer. So a batch has 512 tokens there as long as another session runs, waits or
generates, and up to 2,048 while none does. Who comes meanwhile waits for the end of
one. That is never long, since a batch only has as many tokens as the card reads in a
quarter of a second, by what the last ones took (`Shared::rows_to_read`). The buffers
for so many are made where they take a small part of what is free on the card.

Sessions that generate come back for their next step as soon as their token
is sampled. The first one waits for those that were there the last time, at
most an eighth of what the last step took and never more than 4 ms. One that
stays away longer is not waited for until it comes back.

Draft models run on the same threads. They take turns with everything else, and
a step waits for those that run or are about to. Without that, sessions that
guess fell out of step, and each paid for batches of its own: two of them came
at half the speed that they have without guesses. With many sessions a token
costs little, as they share the weights, so a guess has to win more to be worth
its time. With eight or more most draft models rest. What a row and a guess take
is known to all sessions together, so a new answer does not learn it again.

A batch of steps has at most 16 rows, seven where layers run on a GPU. They are
computed exactly as single tokens are, like guesses. So an answer does not
depend on what else runs, which a test checks to the last bit for every
architecture. With several sessions the guesses of each are cut to what fits.
RWKV's and Inkling's blocks run one conversation at a time, so their steps take
turns.

On Llama 3.2 1B (i7-14700K, 8 threads) one session generates 45 tokens per
second, two 86 together, four 150 and six 188. Sixteen get 396 from LFM2.5
1.2B, where they got 246 in batches of seven.

Conversations that begin with the same tokens, such as the instructions of an
app, share them. When a request is done, the server keeps the start of its
context (`Session::start`): the whole chunks of its cache, which are counted
references and cost nothing. A new conversation goes on from the start that
has the most of its prompt (`Session::go_on_from`). A chunk is copied when
one of its users writes to it, so what two conversations have in common is
in memory once. Models with recurrent states, convolutions or windows have
more to a position than its chunks, and do not share.

### Chat formats

A model file describes its chat format as a Jinja program, and `jinja/` runs
it: a lexer with Jinja's white space rules, a parser, and an interpreter for
the part of the language that templates use. On the 78 templates in
llama.cpp's repository it writes what Python's jinja2 writes, byte for byte
(`tools/reference/jinja.py`). A template can only compute a text, and how
long it runs, how deep it nests and how much it makes is limited.

Control tokens must be read from the template's markup and never from what
people, tools or documents said. So every string in the interpreter knows
which of its bytes came in with the variables. Joining, cutting and replacing
keep that, and the tokenizer reads control tokens from the rest only.

What a template can do differs, and is found out when it loads, by having it
write a few short conversations and looking for the texts in them
(`chat/own.rs`). Most take one system message, at the start, and refuse others
or leave them out without a word. Several at the start are joined for those. A
later one, or any where a template knows none, is said by the user, together with
what the user says next to it. A template that cannot list tools has them
described in plain words. Arguments of tool calls are passed as objects or as
text, whichever comes out right.

Where a file has no template that runs, one of sixteen formats built in is
used, recognized from the template text and written out by hand
(`chat/builtin.rs`). Those write each model's switch for thinking themselves.
For a model's own template the switch is a variable, such as `enable_thinking`,
`disable_reasoning`, `thinking_mode` or `reasoning_effort`. Templates have words of
their own for an effort, and some refuse those that they do not know. So each is
tried when the template loads, and the nearest one that it takes stands for one that
it does not. `response_format` tells it what JSON the answer is held to.

The template is given an answer with reasoning as well. It may look for that in a
field of the message, `reasoning_content` or `reasoning`, or in the content, as a part
(Mistral) or a block (Apertus) of its own. What it writes around the reasoning are
the marks of the model (`chat/thoughts.rs`). Where it writes none, the marks it
speaks of are taken.

### Tool calls

Every family of models writes tool calls in its own way, and `chat/tools.rs`
knows none of them by name. It has the template write a call with a name and
arguments it made up, next to a plain answer, and reads the syntax off the
difference: JSON objects after a marker, a name and JSON with a marker
between them, markers around each argument, or calls as Python writes them.
Writing two calls shows what comes between them, and a value of several lines
whether its marker stands on a line of its own. Where the marker after a value
names the argument again, as in MiniMax M3's `<days>3</days>`, lists and objects
are elements in elements, and `chat/tools/elements.rs` reads those by the tool's
schema. gpt-oss, Inkling, Gemma 4 and Muse have notations of their own.

While an answer is written, `generate/calls.rs` holds back text that could be
the beginning of a call. From a call on, nothing is answer any more. The call is
held to a grammar, which `chat/tools/held.rs` makes of the tools and the notation,
so it always names a tool there is, with arguments that tool takes. gpt-oss,
Inkling and Muse name the tool in the header of a message, and are held from there
on. A model that has to call a tool finds its call begun at the end of the prompt.

`grammar/schema.rs` writes the values of a schema in each notation: JSON,
Python's literals, Gemma 4's, values between markers, and elements. A text
between markers stands as it is, so it may have the marker of its own end in it.
It ends where another argument or the end of the call follows that marker
(`until.rs`). In an element it ends at the tag with the element's name. What a
tool's schema says that cannot be followed is left open, and the rest of it holds.

A stream sends calls while they are written, which `chat/tools/live.rs` reads
from the text so far. It turns every notation into JSON arguments that only
grow. What is not certain is held back: a number that may have more digits, or
a `<` in a text that may be the beginning of the marker after it. When the
answer ends, the whole text is read as usual, and calls that were sent stay as
they were.

## Images and sounds in a prompt

An encoder turns an image or a sound into rows of embeddings, one for each
place it takes in the context, and the language model reads them where
tokens would go. The encoders come from llama.cpp's `mmproj` files, which
`media/projector.rs` opens. The images and sounds of a request reach them as a
list of files (`media/files.rs`), from the server, the C API and the decision
models alike. What an encoder makes of one image is a list of
pieces: rows of media, and the markup the model expects around them, such as
Gemma 3's `<start_of_image>`. Models that cut an image into tiles have text
between the tiles as well.

A conversation holds an attachment as a marker in the text of a message, a
string of its own that no one types. The chat template writes the messages
as usual, and the rendered text is cut at the markers, as llama.cpp's
`mtmd` does: each run of text is tokenized on its own, and each marker
becomes its attachment's pieces.

In a prompt and in a context, each row of media stands as a number in the
list of tokens: one bit above any vocabulary, and the rest made of a hash of
the media and the row's place in it (`model/media.rs`). Two prompts with the
same image have the same numbers there. So everything that reuses a context
by comparing tokens, the generation loop from one turn of a chat to the next
and the server's pool of contexts, does so for media as it does for text.

The rows go through the forward pass like tokens, with four differences:

- **Positions.** Models that rotate by the place in an image (M-RoPE: the
  Qwen VL models) give each row of an image four numbers: the image's place
  in the context, its line, its column and zero. Each pair of a head turns by
  one of them, in sections that follow each other or, in Qwen3-VL, take
  turns. An image takes as many positions as its longer side, so the text
  after it is placed that many after its start, as llama.cpp counts.
- **Rows that see each other.** The rows of Gemma 3's images attend to each
  other both ways, and to what came before. They are read in one batch,
  for which the buffers grow if they must. A GPU's cannot, so there they
  have to fit into its largest batch. That is 2,048 rows on a card with room for
  them and 512 elsewhere, unless `--batch` says otherwise.
- **Rows wider than the model.** A row of Qwen3-VL's images is four rows of
  the model's width side by side: the embedding, and one that each of the
  first three blocks adds to what it puts out (deepstack).
- **Keeping them.** The context keeps the rows of its media. A cut-back that
  has to rebuild a convolution or a recurrent state, or a shift that cannot
  move a windowed cache, reads them again like tokens. Media is never cut
  apart: a cut that falls among its rows takes all of them. A saved context
  holds its media too.

## GPUs

`src/gpu/` knows devices and `src/model/device/` knows models. A model's last
layers, all of them when they fit, are recorded as a program: a list of steps
that name the memory they read and write, from which the barriers follow. A
backend translates it. It is recorded once for each number of rows and run
again for every token. What changes is in memory that the CPU writes first:
where the rows stand, the rotary tables and the tokens.

- **Support is a closed list.** `support.rs` names every field of the
  configuration and the weights, so a new one does not compile until someone
  decides whether the GPU knows it. What it does not know runs on the CPU.
  What came to Vulkan's shaders later is a `Feature` that each backend says
  it has or not, so a backend without those shaders keeps those layers on
  the CPU.
- **A token is a few steps.** Steps that wait for each other cost microseconds,
  so a layer is five of them for a few rows: norms are taken apart, the
  activation is computed as inputs are loaded, and attention writes the cache.
  One row and several take the same shaders and agree to the last bit. A
  product with one row waits for memory, and how many rows a workgroup of it
  takes depends on the card: two kept an RTX 5060 Ti busier, four an RTX
  3060, by up to 30 percent. So the first steps of one row take turns in
  each, and the faster stays.
- **Nothing waits for a guess's shaders.** The driver compiles a shader for each
  format of weights and each number of rows up to eight. The first time takes it
  40 to 150 ms for each, and it may forget them again. So several threads make those
  that a program needs. The first of a device is made alone, since NVIDIA's driver
  620.85 may crash where several threads come first. A batch of guesses would wait for
  a second to win a few milliseconds. Its shaders are made beside the steps that run,
  and until they are there, guesses are cut to a number of rows that has some.
- **Every digit is decided by the source.** NVIDIA's driver watches how a shader
  does while it runs, compiles it again in the background, and goes back and forth
  between the two. A compiler may fuse a product with a sum or add in another order,
  so the two differ in the last digits. Now and then the same request got another
  answer that way, most of all with a small cache, whose rounding makes a difference
  larger. So every calculation of a shader is marked as one that has to be done as
  written (`NoContraction` in SPIR-V) while it is loaded for that driver. `exact.rs`
  does it. The compiler no longer fuses anything by itself then, so a shader says
  `fma` where a product meets a sum in a loop that counts. A sum of products stays a
  vector until the end of its loop, since `dot` would leave its sums to the compiler.
- **A prompt is arithmetic.** Matrix units multiply tiles of 16 by 16 half
  floats, whose layout all the shaders of a prompt share. Of the last layer,
  only the wanted rows are computed, as a few rows are.
- **The cache** is pages of 256 positions, which shaders find through a table
  of addresses. So it grows without moving, and conversations share pages. A
  page that does not fit into the device's memory is in the system's. With
  `--cache-type q8` keys and values are rotated and rounded as the CPU does it, so a
  saved context goes on in either place. The integers stand where the half floats
  would, and the scales of a layer follow them. A prompt's shader unpacks 64 positions
  of a head at a time into shared memory, where the matrix units take them as half
  floats. Queries are not rounded there.
- **Pages are packed into 4 bits** with `--cache-type q4`, by the rules of the CPU's
  cache: once a page is full and 32 positions follow it, with the same attempts for
  each scale, and with the mean taken out of its keys. `pack.comp` does that before the
  step that needs it, a head at a time. The packed page has memory of its own, and the
  open one serves the next page. So a conversation has two or three pages of 8 bits
  while it answers, and as many as a batch is long while its prompt is read. The lowest
  bit of a page's address in the table says whether it is packed. What was taken out of
  the keys adds the same to all scores that a row has in a page. A single row works that
  out once for each page, and for a prompt the matrix units do so for eight pages at a
  time. Values are rotated in this cache. What attention makes of them is rotated back,
  which `turn.comp` does after the matrix units. A page that is written to again is
  opened first, and the packed one is kept until the rows that stayed are packed again,
  so that they get the same bits.
- **Rows of a prompt share what they read of the cache.** At a long context a prompt's
  time goes into loading keys and values, so a workgroup does 64 rows of a head at
  once. Their queries are in shared memory, since the registers have room for half as
  many. Scores are sums of half floats, which matrix units add up twice as fast as
  floats, and which are right to eleven bits. Scores of Pythia 160M and Phi-2 reach
  100,000 and more, and there that is too coarse. So queries are 64 times smaller, and
  a block of 64 positions whose large scores matter is scored again with sums of
  floats, as distances from the row's largest score (`attend_many.comp`).
- **Workgroups share out a long context.** A single row has one workgroup for each
  head of the model, and that keeps 16 of an RTX 4070's 46 cores busy with Qwen3 0.6B.
  So several take a part of the context each. They leave their sums in memory and count
  themselves there, and the last one to finish adds the sums up in the order of the
  positions. So no step has to wait for that. How many there are follows from the
  cores, the heads and the length of the context, and not from the rows of the batch.
  A token gets the same bits alone and in company. After 16,000 tokens the card's
  memory is the limit then, and generation is 1.5 times as fast (`attend.comp`).
- **Experts** are chosen on the device, by one subgroup for each row. The
  same projection of every expert is one matrix. For a few rows, each pair of
  a row and an expert it chose is a row of the products, which starts at that
  expert's rows, and on Vulkan the last projection adds what a row's experts
  put out to it. For a prompt, the pairs are sorted by expert into tiles, so
  that each expert's weights are unpacked once for all of its rows, and what
  the experts put out is mixed back into the rows. Biases of experts join
  the activation and that mix.
- **Recurrent blocks** (short convolutions, Mamba and delta nets) keep their
  states in each conversation's memory on the device, in the CPU's layout. So
  a conversation is saved to the same file, cut back, and split between the
  CPU and a GPU as one with attention is. A prompt's rows go through a scan a
  chunk at a time, staged in shared memory, which the scans read four floats
  at a time. For a few rows on Vulkan, the norm before such a block is taken
  apart as attention's is: the convolution, the scan and the gate apply its
  scale to the projections they read. A delta net's scan convolves a single
  row's inputs itself, and attention beside a Mamba block runs beside its
  convolution and scan.
- **Inputs of layers and streams** (Gemma 4 and 3n): the device that runs
  the first layer makes each layer's own input from the embeddings. The CPU
  looks up each row's own embeddings for them, in a table of 1.3 GB in Gemma
  4 E2B that stays off the card. Gemma 3n's other residual streams are a
  buffer beside the hidden state, and all of its layers run on one device.
- **Latent attention** keeps one row for each position, the key that every
  head shares and the latent, as the CPU does. Every head attends to it as
  one wide head whose values are its keys. Each head's query moves into the
  latent space, and its result out of it, through a product of the head's
  own matrix, one pair of a row and a head at a time.
- **Media** is rows that the CPU writes where the embeddings of tokens would
  be, as it does when it runs the first layers. Each row says how far it
  sees, so the rows of an image may attend to each other both ways. What
  deepstack blocks add to their output the CPU writes too, a row for each row
  of the batch and each such block, with zeros for tokens.
- **Encoders** of images and sounds have the blocks of a language model that
  reads both ways, so the same programs run them (`device/blocks.rs`). The CPU
  makes the first rows. What follows the last block of most encoders is a step of
  the same program (`device/ends.rs`): a norm, a few rows side by side in one, and
  two or three maps with an activation between them. Qwen3-VL has that after blocks
  in the middle too. The rows go to the card in the order in which they stand side by
  side at the end, since no block minds their order, and so a norm can write them
  there as it goes. Only what comes out of the last map is read, a quarter of the rows
  or fewer. Other large products go to the card one by one and come back
  (`device/maps.rs`). The rows of an
  image come in one batch, as many as it has patches, and the buffers grow with
  the largest image so far. All blocks write their keys and values to the cache
  of one layer, since nothing is kept between images. Where a rope turns the two
  halves of a head by themselves, or a part of a head alone, the rows of the
  query and key matrices are loaded in another order, so one shader does for
  every kind. A block that sees windows of the image reads another list of rows,
  which says for each where its window begins and ends. The blocks run a few at a
  time, so that no program keeps a slow card for seconds. They are loaded with
  the first image, if the card has room for them besides what the conversation
  may still grow to, and otherwise the CPU runs them. It also runs those with
  parts that have no shader (`media/vit/card.rs`).
- **Conformers**, which most encoders of sounds are, have such blocks with more in
  them (`device/conformer.rs`): half a network before attention, a convolution over the
  rows after it, and often a norm at the end. Two shaders of their own do what no other
  block needs. One is attention whose scores also depend on how far two rows are apart
  (`relative.comp`). The models have that in three ways, which are one formula with other
  numbers in it, so the shader knows that formula alone. The rows for the distances are
  given, or a map makes them of sines, as a step of the program. The other convolves
  every channel over the rows with weights of its own, behind a gate (`convolve.comp`).
  A batch norm after it is folded into those weights and a bias. The convolutions before
  the blocks are the first steps of the same program (`device/front.rs`, `places.comp`).
  What the first of them makes can be 64 times as large as the spectrogram, so none of it
  crosses the bus. The shader gathers what the kernels read at each place into a row, and
  the matrix units multiply the rows by the kernels of all channels. A band of lines at a
  time goes through all of them, as on the CPU, so long sounds take no more memory for
  it. The CPU makes the spectrogram alone.
- **Text encoders** (BERT's relatives) run through the same programs
  (`encoder/card.rs`). Their blocks normalize what each half adds up to, where the
  others normalize before it. The sum of a half and the norm after it are the same as
  a norm that begins the next half and leaves its result as the rows, so every norm
  moves on by one place, and the CPU does the one after the last block. Up to 2,048
  rows of several texts go to the card together, one text after the other, and each
  row sees its own text alone. 256 short texts take an eighteenth of the time that they
  take one by one, since a batch of a few rows leaves most of a card idle.
- **Encoders are added up in whole floats.** What their networks put out is
  often far smaller than some of the numbers it is the sum of, and a matrix unit
  that adds in half floats loses it. Even one that adds in whole floats keeps
  only some 13 bits below the largest number on an RTX 4070. So each unit adds
  up 32 products from zero, and the shader adds those sums itself. That is as
  near to the unrounded encoder as the CPU comes. Language models do not need it.
- **The shape of a product follows its rounds.** Whole sums take twice the
  registers of half ones, so two subgroups that share a core hold parts of 64 rows
  by 48 vectors each, where they would hold 64 by 128. An RTX 4070 runs 184
  workgroups of two subgroups at once, and a second round with a few of them takes
  as long as a full one. There are four shapes, and each product takes the one
  that needs the least time by its number of rounds (`Units::part`). The blocks of
  Qwen3-VL take a fifth less time with that than with one shape for all.
- **Attention leaves room between rows in shared memory.** That memory has 32
  banks on NVIDIA's cards, and each gives one number at a time. Rows of scores that
  begin 64 floats apart have a whole column in one bank, and the subgroup that reads
  it waits for each number. With 16 bytes of room after every row, attention over many
  rows takes half the time (`attend_many.comp`). Less would not do, since matrices are
  only loaded from multiples of 16 bytes. An RTX 4070 loads something else without a
  word where that is not so.
- **Logits on a slow bus.** Where reading a vocabulary's logits takes longer
  than 150 microseconds, as on a card behind a PCIe x1 link, they are copied
  in pieces while the rest are computed. And where the sampler's pick
  depends only on the most likely tokens, the device sorts them out and
  sends those 128, 1 KB, in place of 600 KB for Qwen3: the greedy pick, and
  llama.cpp's default order, whose top-k of 40 comes before the steps that
  weigh the rest. The others are negative infinity, so the pick is the one
  that all the logits give. Grammars, biases, penalties, probabilities and
  rows guessed ahead still get every logit. `top.comp` sorts parts of 2,048
  logits in shared memory and keeps the best of each, in passes, until one
  list is left.
- **Vulkan** packs weights into 16-byte units, exactly. Its shaders are checked
  in compiled (`tools/shaders.py`). **Metal** reads the weights where the file
  is mapped, in the file's layouts, and compiles its shaders when they are used.
- **Several GPUs** run the layers one after another. The hidden state goes
  through the system's memory between them.

The drivers are opened at run time. A static Linux program cannot do that, so
those have no GPUs, and releases have a second Linux program that does.

## Accuracy

Float models are computed exactly: the engine's logits equal a slow 64-bit
reference to rounding error. Quantized models add one approximation, the
8-bit activations of the integer multiply. llama.cpp makes the same
approximation in a slightly different way.

The table measures it: the root mean square difference between each
engine's logits and the logits computed with exact activations, at the end
of a test prompt. A logit is a natural-log score, so 0.1 moves a token's
probability by about ten percent of itself.

| Model | SmaLLM | llama.cpp |
|---|---|---|
| stories260K (F32) | 0.000 | 0.002 |
| stories15M (Q4_0) | 0.057 | 0.030 |
| SmolLM2 135M (Q4_K_M) | 0.197 | 0.278 |
| Qwen2.5 0.5B (Q4_K_M) | 0.171 | 0.186 |
| Qwen3 0.6B (Q4_K_M) | 0.245 | 0.202 |
| Llama 3.2 1B (Q4_K_M) | 0.130 | 0.123 |
| TinyLlama 1.1B (Q4_K_M) | 0.124 | 0.163 |
| Gemma 3 270M (Q4_K_M) | 4.17 | 1.68 |

The two engines are equally close to exact, each ahead on some models.
Gemma 3 270M is the outlier for both. At the measured position that model
amplifies rounding: moving SmaLLM's rounding point by half a percent swings
its number between 0.8 and 4.2. Its greedy output still matches llama.cpp's
token for token.

The golden tests in `tests/golden.rs` hold the engine to llama.cpp on real
models. Tokens must match exactly. Generation is checked one step at a time
along llama.cpp's own output: each of its tokens must be the engine's
choice, or within a small margin of it at the few steps where two tokens
are nearly tied.

## Speech

OuteTTS is a text model whose vocabulary has a token for each code of
WavTokenizer, `<|0|>` to `<|4099|>`. Its prompt (`speech.rs`) shows it how a
speaker said thirty words, each word on a line with its length and codes,
after a list of those words and the words to say. The model goes on with a
line like those for each new word. Its codes go to the vocoder, which makes
a frame of 1,282 floats for each: the logs of the magnitudes and the phases
of a spectrum of 641 bins.

`Vocoder::wave` turns each frame into 1,280 samples with an inverse Fourier
transform (`audio/istft.rs`, on the mixed radix transform of `audio/fft.rs`,
since 1,280 is no power of two), weighs them with a Hann window and adds
them up where they overlap, three quarters of each. Dividing by the sum of
the squared windows evens out the overlaps. Each code makes 320 samples,
1/75 of a second at 24 kHz. The transform counts the first and the last bin
twice, as llama.cpp's did, so that its waves agree with llama.cpp's to 70 dB.

The prompt, the cleaning of the text and the choice of the next code follow
llama.cpp's former `tts` tool, which `tools/reference/tts.cpp` keeps for the
golden test.

Other models speak through a synthesizer in their mmproj file, as llama.cpp
runs them with `llama-tts`. The file's side that makes sound is read beside
its encoders (`media/projector.rs`), and `media/synth/` binds it by its kind.
A family's loop in `speech/` runs the language model and its synthesizer
together, and `speech::Voice` picks the loop by the kind. Synthesizers that
draw noise draw it from `std::mt19937` and libstdc++'s distributions, which
`media/synth/random.rs` follows to the bit, so that a seed makes the noise
llama.cpp makes.

A loop tells a `Reporter` of every token, with the sound there is so far, and
whoever listens gets what is new of it. With `Options::stream`, the loops of
codecs that decode as a stream make the sound in pieces of a third to half a
second between the tokens. The pieces are the samples that the whole speech
has, to the last bit or the one before it. The server's `/v1/audio/speech` and
`smallm speak --stream` pass them on. A `Voice` is cloned for a request that
speaks as someone else: the copies share the model and the synthesizer, and
each has a speaker, a language and a pace of its own
(`cli/src/server/speech.rs`).

Soprano is a Qwen3 of 80 million parameters whose vocabulary is 8,000
tokens of speech and some letters. After `[STOP][TEXT]`, the text and
`[START]`, it writes speech tokens until `[STOP]`. What is spoken is not the
tokens but the hidden states that chose them, after the model's last norm.
Its synthesizer, a Vocos decoder, stretches them to four rows each along the
line from one to the next, runs them through eight ConvNeXt blocks, and
makes a spectrum of 1,025 bins of each row. The inverse transform of those,
512 samples apart, is 2,048 samples a token at 32 kHz. Soprano's own code
drops the first and the last bin before the transform and chooses each token
as the most likely one after a penalty of 1.2 on what was said already. The
engine does both, where llama.cpp does neither. Given the same states, the
waves of the two engines agree to 110 dB when llama.cpp computes in floats.
The decoder turns the smallest differences of the states into differences of
phase, so the two engines' whole waves agree less than their spectra do.

The model learned from texts in lowercase whose numbers, abbreviations and
symbols are words, so a text is rewritten that way first (`speech/clean.rs`).
The rules are Soprano's own, regular expressions one after another. Where the
model was heard to say something else than the text does, they differ: Soprano's
own code makes "covid minus nineteen" of "COVID-19". llama.cpp leaves a text as
it is.

LFM3-Omni speaks in frames of 80 ms, each twelve codes of a liquid codec.
After its "tts" prompt, which names a language and a female or a male voice,
every step of the language model is a frame. A depth
decoder (`media/synth/lfm3speech.rs`) maps the hidden state to a row for each
codebook, adds the embedding of each code that is known and a mask where it
is not, and runs three LFM3 layers in which every row sees every other. Each
row's codebook scores its codes, and four codebooks are drawn at a time, in
an order that `std::shuffle` draws from the seed (MaskGIT). The sum of the
frame's codes in another table is what the language model reads next, a row
in the place of a token. The codec (`media/synth/lfm3codec.rs`) turns each
code into four numbers of a finite scalar quantizer, maps a frame to six
rows, and runs eight LFM3 layers of short convolutions and attention to the
30 rows up to each, both causal, so that it decodes a frame at a time with
what it keeps of the frames before. Each row ends as a spectrum of 641 bins,
and the inverse transform makes it 320 samples at 24 kHz.

It answers a conversation in the same way (`speech/reply.rs`), and switches
between text and speech by itself. The token `<|mixed_start|>` starts six tokens
of text and twelve frames of speech by turns, `<|text_end|>` ends the text and
leaves the speech to go on alone, and the end of the speech brings back text, most
often only the token that ends the answer. The text is the same loop as every
other answer's, with its sampling, stop strings and tools. A caller who wants
speech has the answer open with `<|mixed_start|>`, and one who wants text alone
bars it. The context keeps the row of each frame as it keeps those of an image,
under a number made from its codes. So the next question goes on from the answer
without reading it again, and a context that lost it can read it anew. Along
llama.cpp's own answer, with both engines in floats, the states of the two agree
to 77 dB and every code drawn from them is the same.

These models run a few rows at a time, 12 in the depth decoder and 6 a frame
in the codec, against weights in Q8_0. Their multiply turns each row of the
weights into floats once and takes its dot products with every row there,
since the packed matrix multiply of the encoders costs more than the
products when there are so few rows. The rows stay floats.

Pocket TTS writes no tokens. Its transformer reads a voice, the text and
`<|audio_bos|>`, and each hidden state after the model's last norm goes
through a flow: a network of six blocks, each a layer norm shifted and scaled
by the state and two times, that turns noise into a latent of 32 floats in
one step. A head on the state scores the end of the speech, and a map turns
the latent into the next row the model reads. Kyutai's Mimi codec
(`media/synth/mimi.rs`) makes the sound: a transposed convolution from 12.5
rows a second to 200, a transformer whose rows see the 249 rows before them,
and SEANet's transposed convolutions up to 24 kHz. Every step of Mimi is
causal, so it streams: each convolution keeps the end of a call for the
next, and the transformer the keys and values of its last rows. The voice is
the rows that Mimi's encoder and a map make of a recording, or one of the
file's own. Given the same latents, the waves of the two engines agree to
65 dB. llama.cpp rounds the rows to 16 bits before its convolutions.

Gradium's Phonon is the same model with a third of the weights. Its flow has
another norm of the times, its end of speech another threshold, and both of
its transformers the exact GELU, where llama.cpp computes Pocket TTS's tanh
form. The texts of both are tidied up and cut into pieces of up to 50 tokens
by the rules of the models' own code (`speech/pocket/text.rs`). They know that
"Dr." and "3.14" end no sentence, and that a closing quote stays with what it
closes.

Moshi listens and speaks at once. Mimi's encoder turns each 80 ms of what it
hears into a code of each of its codebooks, eight for Hibiki, and its
language model reads the rows of those codes and of the text token it
wrote. A depformer, a small transformer over the codebooks with weights of
its own for each step, draws the codes it speaks, and Mimi's decoder makes
their sound. Both sides agree with llama.cpp's: the codes of what Hibiki
hears are the same, and so are the most likely codes it speaks.
`speech::Listener` runs them a frame at a time, as llama.cpp's realtime API
does: each frame's row is the text token, the codes heard and the codes said
last, and each frame is said two frames later, once its codes of sound are
drawn. A stream has no end. Once the context holds the two minutes that the
model looks back, the first three rows stay and a sixth of the others goes. A
recording is heard as Kyutai's own code hears one: its first frame twice, and
after the last the codes that stand for the end, on which Hibiki says what is
left and ends its text.

Qwen3-TTS, Fish S2 Pro and ZONOS3 speak in frames of codes. Their language
model picks the first code of a frame, or all ten for ZONOS3, whose heads
read them off one hidden state with a delay of a frame each. A small
transformer picks the others one after another (`media/synth/predictor.rs`),
and the sum of their rows is what the language model reads next. A codec
makes the sound: a transformer over a window of frames and a DAC of
SnakeBeta activations for the first two (`dac.rs`), and one that ends in two
spectra for ZONOS3 (`zac.rs`, `zacwave.rs`).

Drama 3 speaks in frames too, but its small transformer, the codebook tower,
looks back over every row the language model read, the prompt's as well
(`drama3.rs`). It runs once a row, and each of its layers picks one more code
of the frame. The language model writes 4,096 codes and the end of its turn,
out of a vocabulary of 252,288 tokens, so `Session::logits_among` scores
those alone.

Both of Fish Audio's models say a long text in parts, as turns of one
conversation (`speech/turns.rs`). Fish S2 Pro goes on in the same session, and
drops the parts between the first and the latest when the context is full.
Drama 3 always reads those two again before the next, as its makers' servers
do.

Reverb writes nothing in order. Its language model is a Qwen3 that reads both
ways, and decides the codes of a whole speech in passes over all of its frames,
each of eight codes. The prompt, the words and the frames of the voice, does not
see the speech. So it is read once, and its keys and values stay in the cache
(`Session::that_keeps`). Each pass reads the frames after it, which see each
other, and leaves nothing behind (`eval_together`). Eight main passes decide the
first two codes of each frame, the surest ones first, and open some again that
the model has come to doubt. Two more passes fill in the other six, and in those
the speech pays more attention to the voice: `Session::lean_on` adds a bias to
the scores of its places before the softmax. How long a speech is follows from
the letters of the text and the pace of the voice (`speech/reverbtext.rs`). The
sound is made by the decoder of Higgs Audio's codec, an Oobleck. With both
engines in floats, and llama.cpp given the bias that it lacks, a text gets the
same codes to the last one.

VoxCPM2 and Chatterbox Turbo match flows: noise becomes latents, or a mel
spectrogram, in a few steps of a small transformer. VoxCPM2 does that for
each hidden state of its language model, 0.16 seconds at a time, and its
AudioVAE makes 48 kHz sound of the latents. Chatterbox's GPT-2 writes all its
speech tokens first, then `cfm.rs` makes the spectrogram of them and
`hift.rs` the wave. It does so for a sentence at a time where the sound is
streamed, and for a few at a time where the text is long.

Kokoro is no language model. Its template turns the text into phonemes, an
ALBERT reads them at once, and StyleTTS 2 predicts how long each lasts, its
pitch and its energy, and makes the wave (`kokoro.rs`). It needs no session,
so `Voice::say` speaks without one. tiny-voca works the same way at a tenth of
the size. A small network says the words its dictionary does not have
(`lettersound.rs`), and the wave is pulses at the pitch and noise, each through
a filter that changes with the sound (`tinyvoca.rs`).

YuE2 sings. Its language model writes a score in ABC notation, which is
ordinary text, and then the codes of the song, 25 for a second. A second
transformer of the same shape goes on from the first one's keys and values as
if they were its own. It makes latents out of noise in 32 steps, each of whose
rows attends to the whole song, so a stream of it can only begin once they are
done. `Session::beside` opens such a model on the cache of another, so the song
is neither read nor kept twice. A stack of upsamplers (`oobleck.rs`) turns the
latents into stereo sound, a piece at a time, exactly as it would the whole.
Without a score the song is guided: the same codes are read after two prompts,
and what the style adds is made stronger. `Session::eval_hidden_pair` reads
both as one batch, which is nearly twice as fast as one after the other.

MiniMax Music 3 sings too, a frame each 40 ms. Its language model picks the
first of a frame's eight codes, and a small transformer the others, both guided
as YuE2 is (`Stack::cache_of` runs the pair side by side). The sound is not
made of the codes but of the eight hidden states behind them. A flow turns
noise into latents beside those, in 30 steps of a transformer of 36 blocks,
over windows of eight seconds. Each window starts from the latents that the
one before has there, and only the middle of its sound is kept. The windows
are made while the song is written, so a long song needs no more memory than a
short one.

A voice to clone is read by an encoder of speakers beside the synthesizer:
Mimi's for Pocket TTS, an ECAPA-TDNN for Qwen3-TTS, MECT-B2 for ZONOS3 and
the AudioVAE's own for VoxCPM2. Its rows go into the prompt. Fish S2 Pro and
Drama 3 read the recording as codes of their own codec (`dacencoder.rs`), as if
they had said it themselves. Qwen3-TTS does so too where the words of the
recording are given, with an encoder and a quantizer built like Mimi's. Its
decoder goes on from the recording as well, so that the new speech follows the
old without a seam. Reverb's encoder (`higgs.rs`) hears a recording twice, as a
wave for how it sounds and through a HuBERT for what it says, and eight codebooks
write both down, each what the ones before it left. It reads the first layers a
second at a time, which gives the same codes and keeps their memory small.
Chatterbox Turbo needs three encoders: one tells the talker
who speaks (`voiceencoder.rs`), one writes the recording as speech tokens
(`s3tokenizer.rs`), and one tells the flow whose voice to make (`campplus.rs`).

## Hearing

A sound reaches a model the way llama.cpp's `mtmd` takes it there for the
encoders that come from Whisper:

1. **Samples.** WAV files of any rate, size of sample and number of channels
   are read and mixed to one channel (`audio/wav.rs`), and resampled to
   16 kHz through a sinc filter under a Hann window (`audio/resample.rs`).
2. **Spectrogram.** Frames of 400 samples, 160 apart, are weighed by a Hann
   window, and the power of their spectra is summed into 128 bands on the
   mel scale, whose logs are kept within 8 of the largest (`audio/mel.rs`).
   Like Whisper, the sound is padded with 200 samples mirrored before it and
   30 seconds of silence after it, and read 3,000 frames, 30 seconds, at a
   time. No frame depends on another one, so the threads share them out.
3. **Encoder.** Two convolutions over time, the second of stride two, leave
   1,500 rows. Learned positions are added, and blocks of attention, every
   row to every row, and of GELU networks follow (`media/whisper.rs`).
4. **Projector.** It makes rows of the language model's width. Ultravox
   stacks eight rows into one and has a SwiGLU network between RMS norms:
   187 rows for 30 seconds. Voxtral averages pairs of rows, stacks four and
   has a GELU network: 187 rows too. Qwen2-Audio, and Qwen2.5-Omni with it,
   average pairs and map each: 750 rows.

The rows of each 30 seconds are media of their own, between the markup the
model expects around a sound, such as Voxtral's `[BEGIN_AUDIO]`. How many
rows a sound makes is known from its length alone, so the server and the
command line refuse a sound too long for the context before the work.
The maps take the matrix multiply of the encoders of images
(`media/gemm.rs`, see Seeing), whatever their weights are stored as.

The golden tests hold Ultravox with Llama 3.2 1B and Voxtral Mini to
llama.cpp, with `tools/reference/media.c`: the same tokens and rows of media
in the prompt, and the answer step by step.

### Writing down live

Voxtral Realtime and LFM3-Audio learned to write while they listen. A
`media::Scribe` takes their sound in pieces of any size and gives the text as
it comes (`media/scribe.rs`). The text is the same whatever the pieces are.
Neither the memory nor the work for a second of sound grows with its length.

**The encoders go on from where they were.** No row of theirs sees what comes
after it, so a sound may come in stretches. Each block keeps what the next
rows still see of the last ones: the ends of its convolutions, and the keys and
values of its attention. Voxtral's blocks look back 750 rows, which is 200 MB
for its 32 blocks. Moving that along for each stretch took longer than the
rest of the encoder. So they lie in a ring, packed as the matrix multiply reads
them, and a new row takes the place of the oldest (`media/window.rs`).

**Voxtral Realtime** has a row for every 80 ms and chooses a token for each. Its
next row is the sum of the next 80 ms and that token. Most tokens only say that
there is nothing to write yet. While rows wait, that is the guess for them, and
up to four are read together, as in [Guessing ahead](#guessing-ahead). When the
context is full, the first rows stay and half of the others go.

**LFM3-Audio** hears twelve rows, 0.96 seconds, writes what was said in them,
and hears the next twelve (`media/lfm3a.rs`). It learned that on sounds of up to
30 seconds, so the oldest chunks leave the context when it holds more. In a long
silence a chunk without text takes the place of the one before it. Silence
would pile up otherwise, and the model would write nothing when someone speaks
again. Before the sound come 640 ms of silence. Without them the model has to
begin at once, and it often began French and German in English.

The token is always the likeliest one. The golden tests hold both models to
llama.cpp's streams, with `tools/reference/live.c`.

**Cohere Transcribe** is another kind of model. The rows of the sound are not in
its prompt. Each block of its decoder attends to them with weights of their own,
as T5's decoder does to a text (`model/cross.rs`). The keys and values of the rows
are computed once, by `Session::encode_media`, and only the text takes places in
the context. The encoder sees all rows at once, 35 seconds of them at most, so
such a model writes only after it heard a piece. A long sound is cut at the
quietest tenth of a second of the last five that a piece may have, which is
Cohere's own rule (`media/cohereasr.rs`). The scribe needs no more of the sound
than that to know where a piece ends, so a recording gives the same text while it
is made as afterwards.

## Conversations in real time

`/v1/realtime` is a WebSocket on which both sides send events
(`cli/src/server/realtime/`). One thread reads those of the client into a queue,
and another answers them in order. So a `response.cancel` counts while a
response is still written. Events are numbered, and a cancel is for the
responses that were asked for before it.

A conversation is a list of messages and the rows of its sounds. Each answer
makes a prompt of all of it and takes a context of the pool, as a request of a
chat does. The pool gives it the context that has read most of the prompt, and
only the new turn is read. A client that says nothing keeps its messages, and
no context. Once the conversation does not fit any more, half of the context is
made free at once. What follows a gap has to be read again, and that should not
happen at every turn. What someone says before an answer is one message for the
model, and the older half of it goes when it alone is too long. Messages that
could not fit beside the newer ones are forgotten as those come in, so a client
that never asks for an answer fills no memory.

A client may leave the turns to the server (`turn_detection`). Then the sound that
comes in goes through `audio/vad.rs` of the engine, which measures two things of
each hundredth of a second: how far ten bands of frequencies stand out from the
noise of the room, and how well the sound repeats itself as a voice does, 75 to 400
times a second. The noise of a band is the least that was in it in the last second
and a half. A turn begins with six loud and voiced frames among twenty, and the
breath before them belongs to it. It ends after a silence. There is no model in
this, and a second of sound takes 3 milliseconds on one core of an i7-14700K.
`intake.rs` keeps the sound until it is a message. While an answer is written, what
came in is listened to after every token, so that the answer can end when someone
speaks up. An answer is made faster than it is played, so the client then says how
much of it was heard. The rest of its frames of speech leaves the conversation,
and the context is read again from there.

Hibiki and Moshi run in a loop of their own (`duplex.rs`). What they heard is in
the context and nowhere else, so a response of theirs keeps it until it ends.
Live transcripts do the same from the first sound to the end of the session
(`live.rs`). Sound that waits is read in one piece, so
a machine that falls behind catches up when it can.

Browsers let any page connect to this machine, and say in the `Origin` header
which site the page is from. A server without an API key refuses those of other
sites.

## Seeing

An image reaches a model the way llama.cpp's `mtmd` takes it there:

1. **Pixels.** PNG and JPEG files are decoded with the standard library
   alone, to the pixels that llama.cpp's `stb_image` makes of them
   (`image/`): DEFLATE, PNG's filters, palettes and interlacing, and
   baseline and progressive JPEG with any chroma sampling. A photo that EXIF
   says is turned is turned upright. Sizes are checked before anything is
   allocated, since images come from the network.
2. **Size.** The image is resized as Pillow resizes, in fixed point
   (`media/resize.rs`), to what the encoder reads: Gemma 3's square of 896
   pixels, padded to keep the shape, SmolVLM's tiles of 512 pixels and the
   whole image in one more, or for the Qwen VL models the nearest size in
   whole squares of 28 or 32 pixels, between a least and a most number of
   them. LFM2-VL's sizes are found the same way, as torchvision resizes, and
   a large image is also cut into tiles of 512 pixels with the whole after
   them (`media/lfm2.rs`). The pixels are normalized by the file's means and
   deviations.
3. **Encoder.** A convolution turns each patch of 14 or 16 pixels into a row,
   and blocks of attention and networks follow (`media/vit.rs`). Gemma 3's
   patches have learned positions. The Qwen models turn queries and keys by
   a patch's line and column, Qwen2.5-VL attends within windows of 8 by 8
   merged rows in most blocks, and Qwen3-VL adds learned positions resized
   to the image (`media/qwen.rs`).
4. **Projector.** Gemma 3 averages squares of 4 by 4 patches, normalizes and
   projects them: 256 rows. SmolVLM puts squares of 4 by 4 patches side by
   side and projects them: 64 rows a tile, with text before each that names
   its row and column. The Qwen models merge squares of 2 by 2 patches
   into a row: a photo of 640 by 480 pixels is 300 rows. Qwen3-VL passes the
   rows of three of its blocks on beside the merger's (deepstack). LFM2-VL
   resizes its learned positions to the image, merges squares of 2 by 2
   patches side by side, and normalizes and projects them through a GELU
   network. Gemma 4 averages squares of 3 by 3 patches, scales and
   normalizes them, and projects them (`media/gemma4.rs`). InternVL reads
   tiles of 448 pixels, the grid that keeps most of the image, then the whole
   image, and merges squares of 2 by 2 patches (`media/internvl.rs`).
   Pixtral turns queries and keys by line and column, maps every patch
   through a GELU network and puts `[IMG_BREAK]` after each line. Mistral
   Small 3.1, Ministral 3 and LightOnOCR merge squares of 2 by 2 patches
   first (`media/pixtral.rs`). LLaVA's family maps every patch through a
   GELU network. CLIP's class row goes first, at the first position, as
   CLIP was trained, all the blocks of the file run, and the patches' rows
   are kept. llama.cpp puts the class row after the patches and runs one
   block fewer than the file has, and SmaLLM does not follow it there.
   MobileVLM V2 averages squares of 2 by 2 rows and adds a depthwise
   convolution of them (`media/llava.rs`). DeepSeek-OCR runs two encoders in
   turn: SAM's ViT-B, whose blocks add positions relative to the query to
   their scores, then a CLIP ViT-L that reads SAM's output in place of
   patches. The two are mapped side by side (`media/deepseekocr.rs`).
   DeepSeek-OCR 2 reads SAM's output with a Qwen2 instead, whose learned
   queries are what come out. HunyuanOCR merges squares of 2 by 2 patches
   with a convolution and puts a newline row after each line and a learned
   row before and after the image, and its model places the rows between by
   column and line (`media/hunyuan.rs`).

The maps of an encoder meet the thousands of patches of an image as a
matrix multiply that keeps its sums in registers (`media/gemm.rs`): a panel
of 16 rows of a matrix, packed so that one step of its depth holds a float
of each, meets six patches at a time (`Kernels::gemm`). Quantized weights
are turned into floats as they are packed, so the rows stay floats. The
engine's multiply would round the rows to 8 bits first, as llama.cpp does
for an encoder's quantized weights, and that leaves some rows of most
encoders far from what floats give: of 51 encoders tried in Q8_0, 31 had a
row of a photo or a sound under 0.95 of the float row, LLaVA 1.5's at
-0.02. Ollama keeps the weights of encoders unquantized for the same
reason, in files twice the size. The step runs at about 90 percent of what a
core can do, which makes up for the floats: photos and sounds are read faster
than llama.cpp reads them ([BENCHMARKS.md](BENCHMARKS.md#speed)).

On ARM a matrix in Q8_0 stays in bytes, where the processor has a dot product
of bytes (`kernels/gemm_q8.rs`). That makes four times as many products in an
instruction as a multiply-add of floats. A row gets whole numbers of 16 bits,
with a step for each 256 inputs that is a 32,512th of the largest of them. Each
number is split into a high and a low byte. The weights meet the high bytes, the
sums move up by a byte, and the weights meet the low bytes. What comes out is
the sum for the 16-bit numbers, to the bit, in two thirds of the time of the
floats. Next to what the weights lost when they became Q8_0, the rows lose
little: a cosine of 0.98904 to the row of the unrounded encoder becomes 0.98848
for the worst row of MobileVLM's photo, and for the row in the middle it stays
at 0.99986.

Attention takes the same steps as the maps, against keys and values packed the
same way (`media/vit.rs`). A group of queries comes with the keys it can see:
all of them, a window, or a band of rows around each. Keys that a query cannot
see are left out, not scored at minus infinity. What the softmax makes of such
a score is a number so small that many CPUs multiply with it at a fraction of
their speed. Convolutions (`media/convolve.rs`) gather what each place reads
into rows for the matrix multiply, or go tap by tap where every channel has a
kernel of its own. Conformers begin with two or more of them, the first of which
makes far more than it reads, up to 98 MB for 30 seconds of sound. So a band of
lines at a time goes through all of them, as much as the caches hold.
Activations, norms and sums take the vector kernels, and all of it runs on all
threads.

`tests/compare.rs` holds the encoders to llama.cpp's, with
`tools/reference/media.c`: the rows of an image, and the logits after a
prompt with one.

## What the engine does not do

- NPUs, and some kinds of models on GPUs.
- Of encoders that are neither a transformer nor a Conformer, such as SAM and
  MobileNet, only the large products run on a GPU. Synthesizers run on the CPU
  alone.
- It is little-endian only, like the GGUF files themselves.

[TODO.md](TODO.md) has the full list of what is left.
