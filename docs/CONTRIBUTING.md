# Contributing to SmaLLM

Issues and pull requests are welcome. This page covers the AI policy, how to
build and test, how to work, where things live, and the rules every change
is held to. [DEVELOPMENT.md](DEVELOPMENT.md) is about running and measuring
SmaLLM on single-board computers, and [ARCHITECTURE.md](ARCHITECTURE.md)
explains how the engine works.

## AI policy

I am open to AI and agentic coding, but the code written needs to follow
specific guidelines:

1. MUST be human readable, acceptable variable/function names.
2. Easily traceable, following a good program flow.
3. Contributors MUST look at and document code and code changes. You need to
   understand the code that is being written.

## Build and test

SmaLLM needs Rust 1.85 or newer and nothing else.

```sh
cargo build --release                 # the smallm program, in target/release
cargo build --release -p smallm-capi  # the C library, in target/release
cargo test --workspace                # every test
cargo clippy --workspace --all-targets -- -D warnings
cargo fmt --all -- --check
```

CI runs all of these on Linux, macOS and Windows, on x86-64 and ARM. It also
runs the tests and `install.sh` on the BSDs, illumos, Solaris and Haiku, each
in a virtual machine, and `install.sh` on nine Linux distributions. The processors
that GitHub has no machine for are emulated, RISC-V's vectors at four sizes.
The oldest supported Rust has to build everything without warnings.
[PLATFORMS.md](PLATFORMS.md) lists all of it.

### Tests that need model files

The golden tests compare SmaLLM with llama.cpp on real models. Model files
are not in the repository. Point `SMALLM_TEST_MODELS` at a folder that holds
them and the tests run. Models that are missing are skipped.

```sh
SMALLM_TEST_MODELS=~/models cargo test --release --test golden
```

`tests/golden.rs` lists the models. CI downloads the three smallest ones.
The C API and the Python binding have tests of their own that use the same
folder.
[tools/reference](../tools/reference/README.md) explains how the golden files
are made.

### Measuring speed

```sh
smallm bench model.gguf             # prompt and generation speed
smallm bench model.gguf --profile   # where generation time goes, by stage
cargo test --release --lib kernel_speed -- --ignored --nocapture
```

The last command times each row kernel on a matrix that stays in the CPU
cache. Use it when you change a kernel. Builds inline little, to be small
(`.cargo/config.toml`), so mark a kernel's helpers `#[inline(always)]`, or
`#[inline]` where they have a `#[target_feature]`, and do not give closures
to an array's `map` in an inner loop. `tools/check_kernels.py` finds the
calls that are left. It needs a build with its symbols:

```sh
CARGO_PROFILE_RELEASE_STRIP=false cargo build --release --target-dir target/symbols
python3 tools/check_kernels.py target/symbols/release/smallm
```

Measure before and after a change to a hot path, on a quiet machine, and
take the best of several runs: a busy machine only makes a run slower.
[DEVELOPMENT.md](DEVELOPMENT.md) has the recipes used for the published
numbers, including the comparison with llama.cpp.

## Project map

```
SmaLLM/
├── src/                     the engine, as a library
│   ├── lib.rs               the module list, in dependency order
│   ├── gguf/                reads model files
│   │   ├── mod.rs           header, metadata and the tensor table
│   │   ├── reader.rs        bounds-checked little-endian cursor
│   │   ├── fold.rs          weights stored times a Hadamard matrix, and their inputs
│   │   ├── split.rs         the names of models in several files
│   │   ├── integrity.rs     tells whether a bit of a model has flipped in memory
│   │   ├── ahead.rs         reads weights from the drive before they are used
│   │   ├── write.rs         the part of a new file that comes before its weights
│   │   └── mmap.rs          memory maps the files on each system
│   ├── tensor/              weight formats
│   │   ├── mod.rs           the list of element types and their sizes
│   │   ├── quant.rs         the bit layout of every quantized block
│   │   ├── iq_tables.rs     the IQ formats' grids, from tools/gen_iq_tables.py
│   │   ├── low.rs           what the SIMD kernels of the low-bit formats share
│   │   └── f16.rs           half-float conversion
│   ├── sha256.rs            SHA-256, for downloads and to recognize vocabularies
│   ├── memory.rs            how much memory is free for another model
│   ├── convert/             makes GGUF files of the models of Hugging Face
│   │   ├── mod.rs           a new file from a folder, and the writing
│   │   ├── family.rs        the families of models, and their usual settings
│   │   ├── config.rs        reads config.json
│   │   ├── known.rs         the same settings, from a GGUF file of the model
│   │   ├── settings.rs      what the new file says about how to run the model
│   │   ├── rope.rs          the part of that about positions
│   │   ├── gemmas.rs        what is special about each Gemma
│   │   ├── experts.rs       GLM-4.5, DeepSeek and those like them
│   │   ├── hybrids.rs       models with recurrent layers
│   │   ├── older.rs         GPT-2, GPT-NeoX, StableLM and Phi 2
│   │   ├── weights.rs       reads safetensors files
│   │   ├── names.rs         what a tensor is called in a GGUF file
│   │   ├── tensors.rs       the new file's tensors, and where their values are
│   │   ├── apart.rs         tensors that are taken apart or turned
│   │   ├── packed.rs        gpt-oss's experts, which have 4 bits already
│   │   ├── rows.rs          the rows of a tensor, in a new order or changed
│   │   ├── adapter.rs       LoRA adapters, whose matrices follow those rows
│   │   ├── vocab.rs         the vocabulary, and how it splits text
│   │   ├── special.rs       tokens with a purpose, and the chat template
│   │   ├── pieces.rs        reads tokenizer.model
│   │   ├── checks.rs        how llama.cpp recognizes vocabularies, from tools/gen_checks.py
│   │   ├── about.rs         the model's name, authors and origins
│   │   ├── yaml.rs          reads the settings at the top of a model card
│   │   ├── facts.rs         the new file's metadata
│   │   ├── samples.rs       small models that the tests convert
│   │   ├── damaged.rs       the same with something in them changed by chance
│   │   └── tests.rs         whole files against llama.cpp's
│   ├── quantize/            writes models with fewer bits for each weight
│   │   ├── mod.rs           a new file: what becomes of each tensor, and the writing
│   │   ├── rows.rs          packs the rows of one tensor, on several threads
│   │   ├── plan.rs          which type each tensor gets in a mix like Q4_K_M
│   │   ├── importance.rs    reads importance matrices
│   │   ├── measure.rs       makes them: runs a model over a text
│   │   ├── search.rs        finds the scale of a group of weights
│   │   ├── blocks.rs        rows of weights to blocks, for the formats without a grid
│   │   ├── grids.rs         the same for IQ1, IQ2 and IQ3
│   │   └── tests.rs         blocks and whole files against llama.cpp's
│   ├── kernels/             the hot loops
│   │   ├── mod.rs           the kernel table and backend selection
│   │   ├── scalar.rs        portable kernels, the reference for the rest
│   │   ├── x86.rs           AVX2 kernels
│   │   ├── arm.rs           NEON kernels
│   │   ├── gemm_q8.rs       encoders' rows times a matrix in Q8_0, with whole numbers of 16 bits
│   │   ├── riscv.rs         vectors of version 1.0, in inline assembly, for any size of register
│   │   └── tests.rs         every backend against the scalar one
│   ├── threads.rs           the thread pool
│   ├── walk.rs              how the kernels of convolutions go over pictures
│   ├── pulse.rs             a count that moves while anything is computed, for watchers
│   ├── files.rs             files that a power cut leaves whole
│   ├── checksum.rs          XXH64, which tells a saved context that was damaged
│   ├── image/               PNG and JPEG files to pixels, as stb_image makes them
│   │   ├── mod.rs           the Image type, size limits, turning by EXIF
│   │   ├── png.rs           chunks, filters, palettes, interlacing
│   │   ├── inflate.rs       the zlib compression of PNG
│   │   └── jpeg.rs          baseline and progressive JPEG
│   ├── audio.rs             sound: Fourier transforms, WAV files, spectrograms
│   ├── audio/
│   │   ├── fft.rs           fast Fourier transforms of any length, and of reals
│   │   ├── istft.rs         frames of a spectrum back into a wave, as vocoders end
│   │   ├── wav.rs           WAV files and raw samples, read and written
│   │   ├── resample.rs      sound at another rate, through a windowed sinc
│   │   ├── loudness.rs      how loud speech is (BS.1770), and where it starts and ends
│   │   ├── vad.rs           when someone begins to speak in a stream, and when they stop
│   │   ├── mel.rs           the log-mel spectrograms of Whisper's encoders
│   │   └── fbank.rs         Kaldi's filter banks, which speaker encoders read
│   ├── tokenizer/           text to tokens and back
│   │   ├── mod.rs           the Tokenizer type, special tokens
│   │   ├── amend.rs         what GGUF files leave out of the vocabularies of Phi and Granite
│   │   ├── compose.rs       characters composed (NFC), and which models do that
│   │   ├── dna.rs           the Carbon models' pieces of DNA, beside BPE
│   │   ├── infill.rs        the tokens and prompts that have a model fill a gap in code
│   │   ├── merge.rs         the pair merging loop both kinds share
│   │   ├── pretok.rs        word splitting: fast scanners and the families
│   │   ├── pretok_table.rs  each BPE family's rules, from tools/gen_pretok.py
│   │   ├── pretok_own.rs    those of models that llama.cpp splits in another way
│   │   ├── regex.rs         the regular expressions those rules are written in
│   │   ├── vocab.rs         vocabulary lookup without copying it
│   │   ├── wordpiece.rs     WordPiece, the tokenizer of BERT models
│   │   ├── unigram.rs       Unigram, the tokenizer of T5 and XLM-RoBERTa models
│   │   ├── rwkv.rs          RWKV World, the longest token over raw bytes
│   │   ├── plamo.rs         PLaMo, the tokens that score highest together
│   │   ├── unicode.rs       character classes, the byte-level alphabet
│   │   ├── unicode_tables.rs  generated by tools/gen_unicode.py
│   │   └── unicode_maps.rs  lowercase letters, and what characters are composed of, from
│   │                        tools/gen_unicode_maps.py
│   ├── model/               the neural networks
│   │   ├── mod.rs           the Model type
│   │   ├── config.rs        hyperparameters, the shape of every layer
│   │   ├── config/
│   │   │   ├── arch.rs      the architectures, and the rules of each one
│   │   │   ├── meta.rs      reading metadata under an architecture's prefix
│   │   │   ├── hyper.rs     the settings of hyper-connections
│   │   │   ├── indexer.rs   those of indexers, which choose what a token attends to
│   │   │   ├── blocks.rs    those of rows for blocks of positions
│   │   │   ├── draft.rs     those of draft models
│   │   │   ├── engram.rs    those of Engram, and its hashes
│   │   │   └── tests.rs     its tests
│   │   ├── weights.rs       binds tensors to their roles, checks shapes
│   │   ├── head_norm.rs     the norms of queries and keys
│   │   ├── session.rs       the Session type: one conversation
│   │   ├── shared.rs        sessions that share their threads and run together
│   │   ├── cost.rs          what a batch of a few tokens takes, and a draft model
│   │   ├── context.rs       what a model keeps of one conversation
│   │   ├── adapter.rs       LoRA adapters and control vectors
│   │   ├── kv.rs            the key/value cache
│   │   ├── media.rs         rows of images and sounds in the places of tokens
│   │   ├── conv.rs          short convolution state, with rollback
│   │   ├── recurrent.rs     recurrent block states, with saved copies
│   │   ├── state.rs         saves a context to a file and loads it
│   │   ├── kept.rs          a context on the drive that grows with the one in memory
│   │   ├── rwkv.rs          RWKV blocks: time and channel mixing with a state
│   │   ├── inkling.rs       Inkling 2's weights
│   │   ├── hyper.rs         the weights of hyper-connections
│   │   ├── blocks.rs        those of indexers, and of rows for blocks of positions
│   │   ├── engram.rs        those of Engram
│   │   ├── metis.rs         Metis 16's weights
│   │   ├── embed.rs         embedding and reranking, with either kind of model
│   │   ├── vocoder.rs       spectrogram frames from codes of sound (WavTokenizer)
│   │   ├── draft.rs         draft models, which guess for another model
│   │   ├── draft/heads.rs   how a block of guesses becomes tokens
│   │   ├── draft/listed.rs  which tokens a draft model scores
│   │   ├── draft/tests.rs   its tests
│   │   ├── given.rs         the hidden states that one gives to its draft model
│   │   ├── decide.rs        what the options of decision models score, and their heads
│   │   ├── decide/joint.rs  the head of Clef, which answers all questions together
│   │   ├── decide/marked.rs those of Kev, Laya and D1 Omni, with a token for each option
│   │   ├── decide/tests.rs  its tests
│   │   ├── encoder.rs       encoder models (BERT), and T5's encoder
│   │   ├── encoder/pass.rs  the pass through an encoder's blocks
│   │   ├── encoder/card.rs  the same on a graphics card, for many texts at once
│   │   ├── encoder/stack.rs blocks of one that read rows: tiny-voca's, and heads of decision models
│   │   ├── encoder/tests.rs its tests
│   │   ├── distance.rs      attention scores that change with the distance
│   │   ├── cross.rs         decoders that attend to what an encoder made: T5 with its own,
│   │   │                    and Cohere Transcribe, whose encoder hears
│   │   ├── cross/tests.rs   T5's tests
│   │   ├── cross/tests/     tests about rows of a sound
│   │   ├── device.rs        the layers that run on GPUs
│   │   ├── device/support.rs  what of a model runs there at all
│   │   ├── device/plan.rs   which layers go to which GPU
│   │   ├── device/load.rs   weights in device memory
│   │   ├── device/bind.rs   the weights of layers, by what they are for
│   │   ├── device/cache.rs  the key/value cache there
│   │   ├── device/states.rs what convolutions and recurrent blocks keep there
│   │   ├── device/record.rs the layers as programs
│   │   ├── device/adapters.rs  what LoRA adapters add to products there
│   │   ├── device/mixers.rs convolutions and recurrent blocks as programs
│   │   ├── device/latent.rs latent attention as programs
│   │   ├── device/streams.rs  Gemma 3n's residual streams as programs
│   │   ├── device/blocks.rs the blocks of an encoder of images or sounds there
│   │   ├── device/conformer.rs  what the blocks of a Conformer have besides those of others
│   │   ├── device/front.rs  the convolutions before the blocks of encoders of sounds there
│   │   ├── device/ends.rs   what follows some blocks of an encoder there
│   │   ├── device/maps.rs   single large products of an encoder there
│   │   ├── device/runner.rs some layers on one GPU, and how they are run
│   │   ├── device/tests.rs  models on a GPU against the CPU's exact math
│   │   ├── device/tests/adapters.rs  LoRA adapters there against the CPU's
│   │   ├── device/tests/hybrids.rs  the states of recurrent blocks there
│   │   ├── device/tests/long.rs  long contexts there, which several workgroups share out
│   │   ├── device/tests/scores.rs  scores that half floats are too coarse for
│   │   ├── device/tests/small.rs  caches of 8-bit and 4-bit integers there against the CPU's
│   │   ├── matmul.rs        the parallel matrix multiply
│   │   ├── inputs.rs        what goes into each matrix, added up on demand
│   │   ├── rope.rs          rotary positions
│   │   ├── pace.rs          how many threads generate the fastest, and in which pieces
│   │   ├── profile.rs       where the time of the passes goes
│   │   ├── forward.rs       the forward pass
│   │   ├── forward/altup.rs Gemma 3n's residual streams
│   │   ├── forward/attend.rs  attention: token by token, and prompts in blocks
│   │   ├── forward/cross.rs reading with T5's encoder, and attending to that
│   │   ├── forward/delta.rs delta nets (Qwen3.5, Qwen3-Next, Kimi Linear, NemoChonk)
│   │   ├── forward/indexer.rs  sparse attention: choosing what a token attends to
│   │   ├── forward/mamba.rs Mamba blocks: the convolution and the scan
│   │   ├── forward/mla.rs   latent attention (DeepSeek V2 and V3)
│   │   ├── forward/inkling.rs  Inkling 2: its loop, its convolutions, relative bias
│   │   ├── forward/join.rs  how the halves of blocks join the hidden state
│   │   ├── forward/mixture.rs  experts in latent spaces, early routers, second mixtures
│   │   ├── forward/hyper.rs  hyper-connections between several residual streams
│   │   ├── forward/compress.rs  DeepSeek V4: a window, and rows for blocks
│   │   ├── forward/residuals.rs  attention over depth: Inkling, Kimi K3, ZONOS3
│   │   ├── forward/rows.rs  attention over rows that all heads share
│   │   ├── forward/pool.rs  blocks of positions pooled into one row each
│   │   ├── forward/engram.rs  Engram: n-grams looked up in a table
│   │   ├── forward/cca.rs   convolutions over queries and keys (ZAYA1)
│   │   ├── forward/depth.rs  routers that pass a state on (ZAYA1)
│   │   ├── forward/lightning.rs  lightning attention (MiniMax-01)
│   │   ├── forward/metis.rs  Metis 16: streams, a memory across depth, its experts
│   │   ├── forward/passes.rs  blocks that run several times (Nanbeige, HRM-Text)
│   │   ├── forward/switch.rs  built-in adapters that tokens switch on (Granite Switch)
│   │   ├── forward/taps.rs  dense connections between blocks (Limite)
│   │   ├── forward/values.rs  values that are more than a projection
│   │   ├── plain.rs         small models, plain math and damaged files, for tests
│   │   ├── tests.rs         the forward pass against a slow oracle
│   │   ├── tests/adapters.rs  LoRA adapters and control vectors, against merged weights
│   │   ├── tests/inputs.rs  what goes into each matrix, against the oracle
│   │   ├── tests/kept.rs    contexts that were kept, in parts and with damage
│   │   ├── tests/media.rs   media in a context, against the oracle
│   │   ├── tests/streams.rs  models with hyper-connections, against one of their own
│   │   ├── tests/unusual.rs  the models with parts of their own
│   │   └── tests/unusual/speech.rs  the text sides of speech models
│   ├── media/               images and sounds in prompts
│   │   ├── mod.rs           attachments, and the prompts they make
│   │   ├── projector.rs     llama.cpp's mmproj files of encoders
│   │   ├── vision.rs        the encoders of images by the kind of projector: SigLIP's,
│   │   │                    Gemma 3's and SmolVLM's
│   │   ├── qwen.rs          Qwen2-VL's, Qwen2.5-VL's, Qwen3-VL's, GLM-4V's, EXAONE 4.5's,
│   │   │                    Ling 3 VL's and Youtu-VL's
│   │   ├── lfm2.rs          LFM2-VL's, at the image's own size and in tiles
│   │   ├── gemma4.rs        Gemma 4's, with positions by column and line
│   │   ├── internvl.rs      InternVL's, on tiles and the whole image
│   │   ├── pixtral.rs       Pixtral's and LightOnOCR's, with a 2D rope
│   │   ├── llama4.rs        Llama 4's ViT with a 2D rope and a pixel shuffle
│   │   ├── llava.rs         LLaVA's graph: LLaVA, Yi-VL, MobileVLM V2, Granite Vision
│   │   ├── minicpmv.rs      MiniCPM-V's slices, resampler and mergers
│   │   ├── granite4v.rs     Granite Vision 4.1's SigLIP and Q-Former streams
│   │   ├── deepseekocr.rs   DeepSeek-OCR's SAM, with CLIP or with OCR 2's Qwen2
│   │   ├── deepseekv4.rs    DeepSeek-V4's and V4.1's ViT, aligner and blocks of rows
│   │   ├── hunyuan.rs       HunyuanOCR's and Hy4's ViT and convolution projector
│   │   ├── magevl.rs        Mage-VL's ViT, whose pairs turn by two angles
│   │   ├── phi4.rs          Phi-4-reasoning-vision's SigLIP 2 at the image's own size
│   │   ├── inkling.rs       Inkling 2's ViT with a class row and a 2D rope
│   │   ├── glimmer.rs       Muse Glimmer's ViT, in windows of 32 by 32 patches
│   │   ├── step3.rs         Step3-VL's ViT on windows and an overview, shrunk by convolutions
│   │   ├── minimax.rs       MiniMax-M3's ViT, with a rope on part of each head and a merger
│   │   ├── yasa.rs          Reka Edge's ConvNeXt V2, on tiles and on the whole image
│   │   ├── sensenova.rs     SenseNova U1's two convolutions, whose rows turn by their place
│   │   ├── cohere.rs        Command A's SigLIP on tiles, with a gated network
│   │   ├── mimovl.rs        MiMo-V2.5's ViT, whose banded blocks read lines or columns
│   │   ├── cogvlm.rs        CogVLM's EVA2-CLIP, with norms after attention and the network
│   │   ├── mobilenet.rs     Gemma 3n's MobileNetV5, a convolutional network
│   │   ├── lfm3vl.rs        LFM3's, with gated convolutions and attention
│   │   ├── nemotron.rs      Nemotron's, a ViT with registers
│   │   ├── kimi.rs          Kimi-VL's, K2.5's and K3.1's MoonViT, with a 2D rope
│   │   ├── paddle.rs        PaddleOCR-VL's and dots.ocr's, with a 2D rope
│   │   ├── vit.rs           the blocks of a vision transformer, which they share
│   │   ├── vit/card.rs      those blocks on a graphics card
│   │   ├── vit/ends.rs      the norms and maps that follow them in most encoders
│   │   ├── gemm.rs          many rows times a matrix of any format, as good as with floats
│   │   ├── convolve.rs      convolutions over images and over time, for all encoders
│   │   ├── resize.rs        images made the size an encoder reads, as Pillow and
│   │   │                    torchvision resize
│   │   ├── hearing.rs       which encoder of sounds a file has, and what it gives the model
│   │   ├── whisper.rs       Whisper's encoder of sounds, and the projectors after it
│   │   ├── qwen3a.rs        Qwen3-ASR's encoder of sounds, and Fish Realtime's
│   │   ├── gemma4a.rs       Gemma 4's and Gemma 3n's encoders of sounds, Conformers
│   │   ├── granite.rs       Granite Speech's Conformer and Q-Former
│   │   ├── conformer.rs     NVIDIA's FastConformer: LFM2-Audio's and Parakeet, encoders of sounds
│   │   ├── conformers.rs    the blocks of all Conformers on a graphics card
│   │   ├── lfm3a.rs         LFM3's encoder of sounds, built like LFM2's layers, and
│   │   │                    LFM3-Audio's writing in turns with the sound
│   │   ├── cohereasr.rs     Cohere Transcribe's Conformer, where it cuts a long sound, and
│   │   │                    how the pieces are written down
│   │   ├── dots3a.rs        dots3-note's encoder of sounds: convolutions over the mel, then blocks
│   │   ├── spark.rs         Muse Spark's encoder of sounds, from the waveform
│   │   ├── vibevoice.rs     VibeVoice-ASR's two causal ConvNeXt towers over the waveform
│   │   ├── transcribe.rs    Nemotron Transcribe's encoders of speech and of speakers, with a cache
│   │   ├── mimoaudio.rs     MiMo-V2.5's audio tokenizer, its codes and the small Qwen2 that reads them
│   │   ├── voxtralrt.rs     Voxtral Realtime's encoder, and the loop that transcribes with it
│   │   ├── window.rs        attention over a window that moves along with a sound
│   │   ├── scribe.rs        writes down what someone says while they say it
│   │   └── synth/           synthesizers: the sound that text-to-speech models make
│   │       ├── mod.rs       the kinds llama.cpp has, and which this engine binds
│   │       ├── random.rs    llama.cpp's noise: std::mt19937 and libstdc++'s distributions
│   │       ├── soprano.rs   Soprano's Vocos: hidden states to spectra, and their wave
│   │       ├── lfm3speech.rs  LFM3's depth decoder, which picks the codes of its speech,
│   │       │                and the layers it shares with the codec
│   │       ├── lfm3codec.rs LFM3's liquid codec: codes of speech to 24 kHz sound, a frame
│   │       │                at a time
│   │       ├── stack.rs     the small transformers inside synthesizers, with a cache
│   │       ├── predictor.rs the small transformer that picks the rest of a frame's codes
│   │       ├── conv.rs      convolutions over time, and transposed ones, in one pass
│   │       ├── waveconv.rs  those that carry a signal on in pieces, and SnakeBeta
│   │       ├── mimi.rs      Kyutai's Mimi codec both ways, as a stream: SEANet, a windowed
│   │       │                transformer, codebooks
│   │       ├── pocket.rs    Pocket TTS's flow from hidden states to latents, Mimi's way to sound,
│   │       │                and its encoder of voices
│   │       ├── moshi.rs     Moshi's ear, Mimi's codes of what it hears, and its voice, the
│   │       │                depformer that speaks
│   │       ├── oobleck.rs   latents to a wave in pieces: the decoder of YuE2, MiniMax Music 3
│   │       │                and Reverb
│   │       ├── yue2.rs      YuE2: from noise to latents, with a transformer that reads the
│   │       │                language model's cache
│   │       ├── music3.rs    MiniMax Music 3: the codes of a frame, and its flow of windows
│   │       ├── dac.rs       codes to a wave: Qwen3-TTS's decoder, and Fish S2's and Drama 3's
│   │       ├── windowed.rs  the transformer inside it, whose rows look back over a window
│   │       ├── dacencoder.rs  its encoder of sound to codes, to clone a voice with
│   │       ├── qwen3tts.rs  Qwen3-TTS: its code predictor and decoder
│   │       ├── ecapa.rs     Qwen3-TTS's encoder of speakers, an ECAPA-TDNN
│   │       ├── fish.rs      Fish Audio S2 Pro: its fast AR and the Fish DAC
│   │       ├── drama3.rs    Fish Audio Drama 3: its codebook tower, which runs on every row
│   │       ├── reverb.rs    Reverb's rows and scores of codes, its voices, and its codec
│   │       ├── higgs.rs     its encoder of sound to codes, Higgs Audio's, to clone a voice with
│   │       ├── zonos3.rs    ZONOS3's heads of codes, its voices, and its codec
│   │       ├── zac.rs       ZONOS3's codec decoder: codes to spectra, a piece at a time
│   │       ├── zacwave.rs   ZONOS3's two spectra to one wave at 44.1 kHz
│   │       ├── mect.rs      ZONOS3's speaker encoder, MECT-B2: a clip to the row of its speaker
│   │       ├── voxcpm2.rs   VoxCPM2's patches of latents by flow matching, and their rows
│   │       ├── audiovae.rs  VoxCPM2's AudioVAE: latents to 48 kHz sound, and 16 kHz sound
│   │       │                to latents
│   │       ├── kokoro.rs    Kokoro's StyleTTS 2: durations, pitch and energy, and its iSTFTNet
│   │       ├── tinyvoca.rs  tiny-voca: durations and pitch, and pulses and noise in filters
│   │       ├── lettersound.rs  its network that says words no dictionary has
│   │       ├── chatterbox.rs  Chatterbox's S3Gen: speech tokens to mel frames, and a wave
│   │       ├── chattervoice.rs  the voice of a recording, for Chatterbox
│   │       ├── voiceencoder.rs  its LSTM that tells the talker who is speaking
│   │       ├── s3tokenizer.rs  its tokenizer of speech
│   │       ├── campplus.rs  its encoder of speakers for the flow, CAM++
│   │       ├── cfm.rs       its flow: noise to mel frames, by flow matching
│   │       └── hift.rs      its vocoder, HiFT: mel frames to a wave with a source of sines
│   ├── gpu/                 GPUs, whatever a model asks of them
│   │   ├── mod.rs           which there are, and what a backend does
│   │   ├── program.rs       lists of steps, and what waits for what
│   │   ├── pack.rs          weights in the layouts that Vulkan's shaders read
│   │   ├── vulkan/          NVIDIA, AMD, Intel and ARM GPUs
│   │   │   ├── mod.rs       devices, pipelines, running programs
│   │   │   ├── exact.rs     marks calculations that have to be done as written
│   │   │   ├── ffi.rs       the part of Vulkan that is used
│   │   │   ├── memory.rs    device memory
│   │   │   ├── shaders/     the shaders, in GLSL
│   │   │   ├── spirv/       the same compiled, by tools/shaders.py
│   │   │   └── tests.rs     its tests
│   │   └── metal/           Apple's GPUs
│   │       ├── mod.rs       pipelines, running programs
│   │       ├── objc.rs      the Objective-C runtime
│   │       ├── shaders/     the shaders, in Metal's language
│   │       └── tests.rs     its tests
│   ├── sampler.rs           picks the next token
│   ├── sampler/dry.rs       the penalty on repeated sequences
│   ├── sampler/infill.rs    the step that ends what fills a gap in code
│   ├── request.rs           requests as JSON, for the server and the C API
│   ├── decide.rs            decision models: questions answered without text
│   ├── decide/              its parts
│   │   ├── family.rs        what sets the families of these models apart
│   │   ├── request.rs       the questions, images and sounds of a request
│   │   ├── texts.rs         texts as the models were trained to read them
│   │   ├── labels.rs        the labels of options, and their tokens
│   │   ├── spans.rs         prompts with marks around questions and options
│   │   ├── marks.rs         prompts of Kev, Laya and D1 Omni, with a token for each option
│   │   ├── h2o.rs           what H2O Lightning's template is told
│   │   ├── nemotron.rs      Nemotron Decision's prompts
│   │   ├── d1.rs            prompts of D1 on LFM3, which several questions share
│   │   ├── typed.rs         numbers, boxes and more that D1 on LFM3 can be asked
│   │   ├── answer.rs        answers from scores
│   │   └── tests.rs         its tests
│   ├── evaluate.rs          measures of a model: how well it predicts a text
│   ├── evaluate/            the other measures
│   │   ├── saved.rs         probabilities in a file, and how far others are from them
│   │   └── questions.rs     HellaSwag, WinoGrande and multiple choice
│   ├── diffuse.rs           diffusion models, which fill in a whole answer
│   ├── diffuse/tests.rs     its tests
│   ├── generate.rs          the generation loop
│   ├── generate/            what the loop is made of
│   │   ├── channels.rs      tells reasoning from the answer
│   │   ├── marks.rs         the same by marks that are more than a token each
│   │   ├── calls.rs         tells tool calls from the answer
│   │   ├── stream.rs        token bytes to text, stop strings
│   │   ├── rail.rs          keeps an answer to a grammar
│   │   ├── record.rs        the tokens of an answer, for one that is broken off and goes on
│   │   ├── left.rs          goes on from the context that an earlier run left
│   │   └── guess.rs         guesses tokens ahead (speculative decoding)
│   ├── speech.rs            text to speech: OuteTTS's prompt and codes
│   ├── speech/
│   │   ├── text.rs          the words of a text as OuteTTS reads them
│   │   ├── speaker.rs       how a speaker said some words, which the prompt shows
│   │   ├── voice.rs         models that speak through the synthesizer of an mmproj file
│   │   ├── prompt.rs        the prompt of a model's "tts" template, with the dictionaries
│   │   │                    of its file
│   │   ├── soprano.rs       Soprano's loop: speech tokens, and the states that chose them
│   │   ├── clean.rs         its texts: numbers, abbreviations and symbols as words
│   │   ├── lfm3.rs          LFM3's loop: a frame of codes from each state, fed back as a row
│   │   ├── reply.rs         its answers to a conversation, in text and speech by turns
│   │   ├── pocket.rs        Pocket TTS's and Phonon's loop: a voice, a text, and a latent of each state
│   │   ├── pocket/text.rs   their texts: what is tidied up, and where a long one is cut
│   │   ├── qwen3tts.rs      Qwen3-TTS's loop: a prompt of rows, the talker's codes, frames
│   │   ├── voxcpm2.rs       VoxCPM2's loop: a patch of sound for each state, a voice to clone
│   │   ├── zonos3.rs        ZONOS3's loop: a voice, the text, and frames of ten codes
│   │   ├── turns.rs         the parts that Fish Audio's models say a text in, by its speakers
│   │   ├── fish.rs          Fish S2 Pro's loop: semantic codes, and the fast AR's frames
│   │   ├── drama3.rs        Drama 3's: main codes, and the codebook tower's frames
│   │   ├── reverb.rs        Reverb's: the codes of a whole text, decided in passes over all of it
│   │   ├── reverbtext.rs    its texts: their marks, how long they last, where a long one is cut
│   │   ├── yue2.rs          YuE2's: a score, the codes of a song, and its sound in one go
│   │   ├── music3.rs        MiniMax Music 3's: a song's frames, and its sound window by window
│   │   ├── chatterbox.rs    Chatterbox Turbo's loop: a voice's rows, the text, speech tokens
│   │   ├── kokoro.rs        Kokoro's: phonemes from its template, spoken a piece at a time
│   │   ├── tinyvoca.rs      tiny-voca's: the same, a sentence at a time
│   │   └── moshi.rs         Moshi's loop, which listens as it speaks: Hibiki on a stream
│   ├── testing.rs           synthetic models for unit tests
│   ├── testing/mixture.rs   those with experts that other models do not have
│   └── testing/quark.rs     Quark, with convolutions beside attention
├── cli/                     the program around the engine, as a crate compiled for size
│   └── src/
│       ├── lib.rs           command dispatch and help
│       ├── args.rs          option parsing
│       ├── names.rs         the names and variables that llama.cpp has for options, and what
│       │                    they are here
│       ├── commands/        run, serve, batch, embed, speak, pull, info, bench, devices,
│       │                    perplexity, convert, quantize, imatrix, config, uninstall,
│       │                    diffuse, which run
│       │                    answers with for diffusion models, aloud, which has it
│       │                    say its answers, sound and image, which give run and
│       │                    serve the sounds a model hears and the images it sees,
│       │                    and encoders, which finds and opens a model's mmproj
│       │                    file for both
│       ├── batch/           the jobs of smallm batch, which go on after a break
│       │   ├── mod.rs       who works on what, and why the results are the same
│       │   ├── request.rs   the requests, a line each
│       │   ├── reply.rs     a response of the server as a line of results
│       │   ├── book.rs      the results and the journal, kept in step
│       │   ├── journal.rs   what is kept beside the results while a job runs
│       │   ├── contexts.rs  what the model has come to in requests begun before
│       │   ├── sum.rs       says what the results have to be, once they are done
│       │   ├── lock.rs      keeps two programs from working on the same job
│       │   └── tests.rs     jobs broken off at every kind of moment
│       ├── crc32.rs         the checksum of a job's results, and of a model
│       ├── weights.rs       finds a bit of the model that has flipped
│       ├── watch/           tells whether the work gets anywhere
│       │   ├── mod.rs       the pieces of work, and who is stuck
│       │   └── notify.rs    messages to systemd, or whatever else watches
│       ├── failure.rs       whether it helps to start a command again
│       ├── server/          the HTTP API
│       │   ├── http.rs      reads HTTP requests and writes responses
│       │   ├── websocket.rs WebSockets, for the realtime API
│       │   ├── hub.rs       the models, loaded when a request wants them
│       │   ├── idle.rs      how long one stays loaded that nobody uses
│       │   ├── room.rs      unloads some when the memory has no room for another
│       │   ├── about.rs     what lists tell of a model
│       │   ├── api.rs       the endpoints of a model
│       │   ├── response.rs  the responses in OpenAI's form
│       │   ├── responses.rs OpenAI's Responses API
│       │   ├── native.rs    llama.cpp's own API: completions, infill, embeddings
│       │   ├── anthropic.rs Anthropic's Messages API
│       │   ├── ollama.rs    Ollama's API
│       │   ├── library.rs   the part of it that downloads and deletes models
│       │   ├── create.rs    the part of it that makes models of others or of files
│       │   ├── router.rs    llama.cpp's way to load, unload, download and delete them
│       │   ├── speech.rs    says texts: /v1/audio/speech and /tts
│       │   ├── audio.rs     writes down sounds, and hears those of chats
│       │   ├── realtime/    conversations over a WebSocket, /v1/realtime
│       │   │   ├── mod.rs       a connection and its two threads
│       │   │   ├── events.rs    the events both ways, and those that wait
│       │   │   ├── settings.rs  what session.update changes
│       │   │   ├── intake.rs    the sound that comes in, and the turns in it
│       │   │   ├── talk.rs      the conversation, or the writing down of sounds
│       │   │   ├── answer.rs    the events of a response
│       │   │   ├── live.rs      transcripts while someone still speaks
│       │   │   └── duplex.rs    models that speak while they listen
│       │   ├── form.rs      reads forms, which files come in
│       │   ├── pool.rs      the contexts, and which request gets which
│       │   ├── slots.rs     shows, saves and loads the contexts
│       │   ├── adapters.rs  shows and sets the scales of LoRA adapters
│       │   └── testing.rs   requests and servers for the tests of the endpoints
│       ├── models.rs        where downloaded models live
│       ├── modelfile.rs     Ollama's Modelfiles, which make models of others
│       ├── presets.rs       llama.cpp's options for each model of a server
│       ├── config.rs        the settings file, smallm.conf
│       ├── screen.rs        the log and progress bar of downloads
│       └── term.rs          Ctrl+C and other signals, colors and the terminal width
├── program/                 the program's main, a crate compiled for speed
│   └── tests/watched.rs     the program as whoever starts it sees it: killed, watched
├── text/                    what works on text, as a crate compiled for size
│   └── src/
│       ├── lib.rs           the module list
│       ├── error.rs         the error type
│       ├── json.rs          reads and writes JSON
│       ├── grammar/         output that follows a grammar
│       │   ├── mod.rs       compiled grammars, and the states of one
│       │   ├── gbnf.rs      reads llama.cpp's grammar notation
│       │   ├── schema.rs    turns a JSON schema into a grammar, for JSON and tool calls
│       │   ├── pattern.rs   the patterns and formats of strings in a schema
│       │   ├── until.rs     texts that go on up to a marker
│       │   ├── prune.rs     takes out ways that lead nowhere
│       │   ├── constraint.rs  which tokens may follow: states and masks
│       │   └── tests.rs     grammars, schemas and masks against slow readings
│       ├── jinja/           runs chat templates
│       │   ├── mod.rs       the Template type
│       │   ├── lexer.rs     tokens, and the rules about white space
│       │   ├── parser.rs    the tree of a template
│       │   ├── text.rs      strings that know what came from outside
│       │   ├── value.rs     values, printed and compared as Python does
│       │   ├── eval.rs      runs the tree
│       │   ├── filters.rs   filters, tests, methods and functions
│       │   ├── speech.rs    the functions of llama.cpp's "tts" templates
│       │   ├── pattern.rs   the matching language that those functions have
│       │   ├── clock.rs     the date and time
│       │   └── tests.rs     against what Python's jinja2 gives
│       ├── chat.rs          messages, and the format of a conversation
│       └── chat/            how conversations are written
│           ├── own.rs       the template of the model file
│           ├── builtin.rs   the formats built in
│           ├── thoughts.rs  the marks that a template writes around reasoning
│           ├── tools.rs     how tool calls are written, and reading them
│           ├── tools/elements.rs  reading calls made of elements in elements (MiniMax M3)
│           ├── tools/live.rs  reading them while they are written
│           └── tools/held.rs  the grammars that calls are held to
├── capi/                    the C API
│   ├── README.md            how to use the library
│   ├── src/lib.rs           the exported functions and their tests
│   ├── include/smallm.h     the header, with the usage rules
│   └── examples/chat.c      a chat program in C
├── bindings/python/         a Python binding on the C API
│   ├── smallm.py            the binding, one file
│   └── test_smallm.py       its test, run against a real model
├── tests/                   integration tests
│   ├── golden.rs            agreement with llama.cpp on real models
│   ├── golden/              reference results, prompts and texts
│   │   ├── vocab/           tokenizer results for vocabularies llama.cpp has none for
│   │   ├── images/          small PNG and JPEG files, and stb_image's hashes of them
│   │   ├── speech/          prompts, codes and a wave from llama.cpp's former tts tool
│   │   ├── hear/            a sound, prompts, and what llama.cpp's encoders make of them
│   │   ├── live/            what llama.cpp writes down while it hears that sound
│   │   ├── tts/             texts, and the prompts that speech models' templates make of them
│   │   └── quant/           blocks and the floats ggml expands them to
│   ├── compare.rs           logits and embeddings against llama.cpp's, by hand
│   ├── images.rs            PNG and JPEG decoded to stb_image's pixels, damaged files
│   ├── structured.rs        answers kept to a grammar, on real models
│   ├── quant.rs             weight formats expanded exactly as ggml does
│   ├── tokenizers.rs        llama.cpp's tokenizer test texts
│   └── writing.rs           the writing rules below, enforced
├── tools/
│   ├── gen_unicode.py       writes the Unicode tables
│   ├── gen_pretok.py        writes the BPE families from llama.cpp's source
│   ├── gen_unicode_maps.py  writes the tables of lowercase letters and composed characters
│   ├── gen_iq_tables.py     writes the IQ grids from ggml's source
│   ├── gen_checks.py        writes the vocabularies that llama.cpp's converter knows
│   ├── check_kernels.py     checks that a build's kernels call no other functions
│   ├── cross_bsd.sh         builds for FreeBSD, OpenBSD and NetBSD on Linux, against their own libraries
│   ├── test_system.sh       what CI runs in a virtual machine: the installer, the program, every test
│   ├── man.py               writes the manual page from the program's help
│   ├── shaders.py           compiles the Vulkan shaders
│   ├── v3dv/stale.c         the fault of the Raspberry Pi's graphics driver, without SmaLLM
│   ├── v3dv/watch.c         shows which blocks of memory that driver names to the kernel
│   └── reference/           makes the golden files from llama.cpp
│       ├── ref.c            the llama.cpp side of the golden tests
│       ├── golden.sh        runs ref over the models
│       ├── own_tokens.py    the tokens of the models that llama.cpp splits text for in other ways
│       ├── jinja.py         renders chat templates with Python's jinja2
│       ├── tiny.py          tiny random models of many architectures, to
│       │                    compare the engines on
│       ├── hf.py            the same against transformers, for what llama.cpp
│       │                    cannot run (GPT-J)
│       ├── tts.cpp          the OuteTTS side of llama.cpp's former tts tool
│       ├── media.c          images and sounds through llama.cpp's encoders, for
│       │                    tests/golden/hear and tests/compare.rs
│       ├── live.c           llama.cpp's transcripts of a stream, for tests/golden/live
│       ├── gen.c            the sound of llama.cpp's synthesizers, for tests/compare.rs
│       ├── prompt.cpp       the prompts of speech models' templates, for tests/golden/tts
│       ├── sampling.py      odds after llama.cpp's sampling steps, for
│       │                    tests/golden/sampling.json
│       ├── decide.py        answers of decision models in llama.cpp's server,
│       │                    for tests/golden/decide.json
│       ├── embed.py         vectors of texts and scores of documents from
│       │                    llama.cpp's server, for tests/golden/embed.json
│       ├── standard.patch   llama.cpp's encoders as the models were trained
│       ├── quant.c          the vectors in tests/golden/quant
│       └── stbi.c           the hashes in tests/golden/images, from stb_image
├── docs/
│   ├── ARCHITECTURE.md      how the engine works and why
│   ├── BENCHMARKS.md        speed, memory and size against llama.cpp and Ollama
│   ├── CONTRIBUTING.md      this page
│   ├── DEVELOPMENT.md       running and measuring on single-board computers
│   ├── FEATURES.md          every model SmaLLM runs, and how each feature is used
│   ├── PARITY.md            where SmaLLM stands against llama.cpp and Ollama
│   ├── PLATFORMS.md         the systems and processors it runs on, and how each is tested
│   ├── TODO.md              what is done and what is left
│   └── smallm.1             the manual page, from tools/man.py
├── install.sh, install.ps1  the one-line installers
├── .cargo/config.toml       static C runtime for Windows builds
└── .github/workflows/       CI and releases
```

[ARCHITECTURE.md](ARCHITECTURE.md) follows one token through the
engine and explains the design choices.

## Common changes

| To | Edit |
|---|---|
| support a new architecture | `ARCHITECTURES` and the `match` in `model/config/arch.rs`, which sets the model-wide switches and each layer's `LayerSpec`. New tensors go in `model/weights.rs`, new math in `model/forward.rs` and the oracle in `model/tests.rs`. Add an entry to `tools/reference/tiny.py`, which compares it with llama.cpp on a random model, and a golden file from a real model |
| support a new weight format | `TensorType` in `tensor/mod.rs`, a decoder in `tensor/quant.rs`, and a row in `kernels/scalar.rs`. The scalar row is enough to be correct. Add the format to `tools/reference/quant.c` and `tests/quant.rs` to check it against ggml. To write it too, an encoder in `quantize/blocks.rs` or `grids.rs`, its line in `encoder` (`quantize/mod.rs`), and the format in `tools/reference/encode.c` |
| convert another family of models | a `Family` in `convert/family.rs`, its tensors in `convert/names.rs`, and in `convert/settings.rs` what its files say beyond the usual. `convert/rope.rs` has what they say about positions. `convert/hybrids.rs`, `gemmas.rs`, `experts.rs` and `older.rs` have what is special about some. Then a small model in `convert/samples.rs`. The head of `convert/tests.rs` says how to record what llama.cpp makes of it |
| speed up a weight format | a kernel in `kernels/x86.rs` or `kernels/arm.rs`. `kernels/tests.rs` checks it against the scalar one without further work |
| add a built-in chat format | `Template` in `text/src/chat/builtin.rs`: detection, rendering and a test. Only needed for models whose template does not run |
| run more of Jinja | a filter, test, method or function in `text/src/jinja/filters.rs`, with a case in its `tests.rs` that jinja2 confirms |
| read another kind of tool call | `Syntax` in `text/src/chat/tools.rs`: learning it, reading it whole and in `tools/live.rs` while it grows, its grammar in `tools/held.rs`, and a case in the tests of `own.rs` |
| add a sampler | `SamplerConfig` and `Sampler::sample` in `sampler.rs`, with a test. The option goes in `SAMPLER_SPECS` and `sampler_config` (`cli/src/commands/mod.rs`), the setting in `config.rs`, and the request field in `Job::from_json` (`request.rs`) |
| follow another JSON schema keyword | `Converter` in `text/src/grammar/schema.rs`, with a case in its `tests.rs` |
| add a word splitting rule | add it to `LATER` in `tools/gen_pretok.py`, and run that on llama.cpp b12870. A rule that is common and slow can get a scanner in `tokenizer/pretok.rs` |
| add a command | a file in `cli/src/commands/` and a line in `lib.rs`. Then run `tools/man.py`, which writes the manual page |
| add or change an option | its `Spec` in the command's file, and what llama.cpp calls it in `cli/src/names.rs` if that is something else. Then run `tools/man.py`: a test fails while the manual page lacks it |
| add an API endpoint | `route` in `cli/src/server/api.rs` |
| add a C function | `capi/src/lib.rs` and `capi/include/smallm.h`, together |

## Rules

1. **No dependencies.** The engine, the program and the C API use the Rust
   standard library only. A feature that needs a crate needs a discussion
   first.
2. **Small and fast come first.** Measure before and after a change to a hot
   path, and say what you measured in the pull request.
3. **Model files are untrusted input.** Parsing never panics and never reads
   out of bounds. Add a test with a broken file when you touch the reader.
4. **Unsafe code states its contract.** Every `unsafe` block has a `SAFETY`
   comment that says why it is sound.
5. **Comment the code.** Say what a function is for and why it is written
   the way it is. Describe formats and algorithms where they are implemented.
6. **Write plainly.** Short sentences, one idea each, in comments, docs and
   messages. No run-on sentences.
7. **American English.** Color, behavior, canceled, normalize.
8. **No em dashes and no middle dots as separators.** Use commas, periods,
   colons or parentheses. `tests/writing.rs` checks rules 7 and 8.
9. **Keep the map true.** A new file gets a line in the project map above.
10. **No AI attribution in git.** Commit messages and pull requests carry no
    `Co-Authored-By` trailer or "generated with" line for an AI tool.
11. **Rust 1.85 builds it without warnings.** That is the Rust that Debian 13
    and Raspberry Pi OS ship. An intrinsic newer than that goes through
    inline assembly. CI checks this.

## Commits and pull requests

- Branch from `main`, and keep a pull request to one change.
- A commit message says what changed in one short line, like
  "Add the Q4_1 kernel for NEON". Add a body when the reason is not obvious.
- CI must pass. A change to a kernel or the forward pass needs a test that
  fails without it.
- Every kernel is tested against the portable one in `src/kernels/tests.rs`.
  A new kernel is covered by adding it to its backend's table.
- A change to the forward pass keeps `tests/golden.rs` passing on real
  models. A new architecture is checked with `tests/compare.rs` first.
- `gh workflow run ci --ref <branch>` runs CI on a branch before a pull
  request.

## Releases

1. Set `version` in the five `Cargo.toml` files (and in the `smallm-text` line
   of the first), run `cargo build` for `Cargo.lock` and `python3 tools/man.py`
   for the manual page, and give the version a section in `CHANGELOG.md`.
2. Push to `main`, and wait for `ci` and `release` to pass. Every push runs
   the release build without publishing it.
3. Tag it: `git tag v0.1.0 && git push origin v0.1.0`.

The release workflow builds the program and the C library for every
platform, writes `SHA256SUMS`, and publishes them with the changelog section
as the notes. The packages for the BSDs and illumos are first installed with
`install.sh`, each on its own system. The installers download from the newest
release.
