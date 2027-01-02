# To do

What SmaLLM has and what it lacks. The open items are features llama.cpp,
Ollama or other engines have today, and the gaps the measurements show.
[PARITY.md](PARITY.md) has the comparison they come from. What is planned
for the next release comes first.

Finished items are ticked, not deleted. When one lands, tick it here,
update PARITY.md, and add it to the [CHANGELOG](../CHANGELOG.md), in the
same commit. Heavy items are planned as optional parts of the build, so the
default binary stays small.

## Planned next

The leads in speed, memory and size have to hold. These come first:

- [ ] A smaller program. 0.8.5 is a quarter larger than 0.8.4, and its C library two thirds. `convert` and `quantize`
      take 0.67 MB of 8.7 in a build for x86-64, since they are compiled for speed. In a crate of their own they can be
      compiled for size, as the server is. The largest parts are the encoders of images and sounds (1.9 MB) and the
      models (1.6 MB).
- [x] Images as input through the encoders of Gemma 3, SmolVLM, Qwen2-VL, Qwen2.5-VL and Qwen3-VL, with PNG and JPEG read
      without a library: `smallm run --image`, the chat's `/image`, `image_url` parts and Ollama's `images`.
- [x] LFM2-VL's encoder: SigLIP 2 at the image's own size, resized as torchvision resizes, with its learned positions
      resized to the image, and in tiles of 512 pixels with a thumbnail when large. Qwen2.5-Omni's images too, whose
      files misstate the width of the encoder's networks.
- [x] Gemma 4's encoder of images: positions by column and line, blocks with norms around attention and the network,
      clamped maps, and squares of 3 by 3 patches pooled.
- [x] InternVL's encoder: InternViT on the tiles of the grid that keeps most of the image, and on the whole image.
- [x] Pixtral's encoder, with Mistral Small 3.1's merge of patches, for Pixtral, Mistral Small, Ministral 3 and
      LightOnOCR: a 2D rope by line and column, and `[IMG_BREAK]` after each line.
- [x] LLaVA's graph: CLIP or SigLIP, LLaVA 1.6's tiles, Granite Vision's layers side by side, and the projectors of
      LLaVA, Yi-VL, MobileVLM V2 and GLM-Edge.
- [x] Gemma 3n's encoder of images: MobileNetV5, with edge and inverted residual blocks, multi-query attention and
      the fusion of two stages.
- [x] LFM3's encoder of images: gated depthwise convolutions and attention with grouped keys in turn, a 2D rope.
- [x] Nemotron's encoder of images (`nemotron_v2_vl`): a ViT with registers, a 2 by 2 merge, squared ReLU.
- [x] Kimi-VL's MoonViT: resized learned positions and a 2D rope by column and line.
- [x] PaddleOCR-VL's encoder: SigLIP with resized positions and a 2D rope, for its M-RoPE model.
- [x] dots.ocr's encoder: 42 blocks with RMS norms and a 2D rope, a stretched image, an exact GELU.
- [x] MobileVLM's first projector (`ldp`): two blocks of MobileNet with squeeze and excitation.
- [x] Llama 4's encoder: tiles of 336, a ViT with a 2D rope and the class row last, and a pixel shuffle.
- [x] CLIP's class row first, all the blocks of CLIP's files, Llama 4's pixel shuffle and separators, and MiniCPM-V's
      slices and image numbers as the models and their processors have them, where llama.cpp departs from them
      (`tools/reference/standard.patch` for the comparisons).
- [x] Llama 4's tiles as Meta's own processor cuts them: up to 16, in the grid that enlarges the image least, with its
      size kept where it fits. llama.cpp cuts them as it cuts LLaVA 1.6's.
- [x] Granite Speech's encoder: a Conformer with Shaw's relative positions, a CTC head and a Q-Former.
- [x] MiniCPM-V's resampler (2.5 to 4.5, MiniCPM-o 2.6): slices of 448, a SigLIP ViT and learned queries.
- [x] Granite Vision 4.1: SigLIP, eight Q-Former streams, and the deepstack the language model adds them with.
- [x] MiniCPM-OCR 1.0's: MiniCPM-V's SigLIP and slices with a merger of 2 by 2 patches.
- [x] DeepSeek-OCR's: SAM's ViT-B with windows and relative positions, whose places stand in for the patches of a
      CLIP ViT-L, on tiles of 640 and the whole image. Its rows match DeepSeek's own code in double precision to
      1.000000 on PNG images, where llama.cpp's come to 0.989 on the whole image and scramble the tiles' positions.
      Rows meet its Q8_0 maps as floats: rounded to 8 bits, as llama.cpp rounds them, a few rows of SAM's fall
      under 0.7 (0.62 in one photo). That costs 40 percent of its time, and it still encodes 1.3 times as fast as
      llama.cpp.
- [x] DeepSeek-OCR 2's: the same SAM with tiles of 768, and a Qwen2 whose learned queries read its places through a
      mask of their own. Its rows match DeepSeek's code to 1.000000, llama.cpp's to 0.998 (one row of a tiled image
      at 0.89), and it encodes 1.06 to 1.09 times as fast. Its Qwen2 with rows rounded to 8 bits would take 10
      percent less time, at 0.9994.
- [x] HunyuanOCR's: a ViT with its positions resized as Tencent's code resizes them, a projector of convolutions
      with a newline after each line and learned rows around, placed by the model by column and line (XD-RoPE).
      Tencent's code resizes images with a bicubic filter and has exact GELUs, where llama.cpp uses Lanczos and
      tanh. Its rows match Tencent's code to 1.000000 with float rows (0.9992 rounded to 8 bits), llama.cpp's to
      0.996 (a photo's worst row 0.84), and it encodes 1.2 times as fast.
- [x] Rows as floats for every encoder (decided 2026-12-14). Of 51 encoders tried in Q8_0 (27 files of their own
      and Q8_0 copies of 24 more), 31 had a row of a photo or a sound under 0.95 of the float row with 8-bit rows,
      as llama.cpp rounds them: LLaVA 1.5's at -0.02, Pixtral's at -0.04, Llama 4's at 0.08. Floats only for the
      rows with outliers did not do (Pixtral stayed at 0.96 with 85 percent of its rows in floats), nor floats
      for only some kinds of maps. Floats take 1.4 to 3.3 times as long as 8-bit rows on x86, about 2 for images.
- [x] On ARM, whole numbers of 16 bits in place of floats against Q8_0, in two passes of 8-bit dot products.
      Nearly as close to the encoder in F16 as floats are. With a faster step for floats, a Raspberry Pi 5 takes 28 to
      41 percent less time than with 0.8.4 for files in Q8_0, and is ahead of llama.cpp with all 11 encoders measured.
- [ ] The same on x86, with AVX2's multiply-add of 16-bit numbers.
- [x] MiniCPM-V 4.6's: SigLIP with a merger of 2 by 2 patches inside it, after the block the file names, and
      MiniCPM-OCR's merger after it. Its rows agree with llama.cpp's to 0.999999 on the same weights in floats.
      Rounded to 8 bits its rows end 0.9994 from exact on the text, one row of the photo at 0.89.
- [x] Mage-VL's: a ViT whose pairs turn by two angles each (Microsoft's interleaved rotation over angles laid out
      for halves), read in squares of 2 by 2 patches. With float rows it matches llama.cpp computing in floats to
      1.000000, where 8-bit rows end 0.985 from exact on a small image (one row 0.71). It encodes a photo 1.2 times as
      fast as llama.cpp, and a small image about as fast.
- [x] The other encoders of images that llama.cpp has (0.8.1): Step3-VL, dots3-note, MiniMax-M3, MiniCPM-V 4.7 (4.6's
      with a 2D canvas of positions in its model), GLM-5.3-Flash, Reka Edge, SenseNova U1, DeepSeek-V4, Command A,
      Hy4, MiMo-V2.5, Nemotron Omni, CogVLM and CogVLM2, each following its model's code where llama.cpp departs.
- [x] The language models that read images with more than rows (0.8.1): CogVLM's visual experts, SenseNova's turns
      by line and column, DeepSeek V4's and V4.1's routing of image rows and V4's two-way block, and Hy 4 Flash's
      M-RoPE and Engram.
- [x] The model that reads images and sounds on a Vulkan GPU.
- [x] The encoders there too: the blocks of every one that is a plain transformer, and the large products of the others.
- [x] The Conformers of most encoders of sounds there: LFM2-Audio's, D1-Omni's, Parakeet, Granite Speech's,
      Gemma 3n's and 4's and Cohere Transcribe's.
- [ ] The rest of those others on GPUs: SAM's attention with relative positions (DeepSeek-OCR), Gemma 3n's MobileNetV5,
      Mage-VL's two angles, LFM3's gated convolutions, the Q-Formers of Granite, and the encoders of sounds of Muse
      Spark, VibeVoice and Voxtral Realtime. Synthesizers. Everything on Apple's GPUs.
- [ ] What comes before the blocks of a Conformer there as well: the spectrogram and the first convolutions.
- [x] What follows the blocks of most encoders in the same program as those: the last norm and the projector.
- [ ] What comes before them there too: the patches and the positions. Several tiles of an image at once. The ends
      with parts of their own: a norm after the projector, averages of four squares, gates.
- [ ] What an encoder makes of an image, without a question and an answer: its rows as numbers, in a file or from a
      server, for programs that compare images or have a model of their own.
- [ ] CogVLM's blocks and DeepSeek V4's choice of experts for the rows of images on GPUs, which keep both on the CPU when
      they are shown one.
- [x] Audio as input through Whisper's encoder (Ultravox, Voxtral, Qwen2-Audio, Qwen2.5-Omni): `smallm run --audio`,
      `input_audio` parts and `/v1/audio/transcriptions`.
- [x] Qwen3-ASR's encoder of sounds: windows of 800 frames, convolutions over chunks of 100, positions per chunk.
- [x] Gemma 4's encoder of sounds: a Conformer with local attention, relative positions and a causal convolution.
- [x] LFM2-Audio's encoder of sounds: NVIDIA's FastConformer, with NeMo's spectrogram and relative positions.
- [x] LFM3's encoder of sounds: a downsampler, causal short convolutions and attention in a window of 32 rows.
- [x] Parakeet, Nemotron's encoder of sounds: the FastConformer with the file's filters, a running batch norm and
      attention to a window past 8,192 rows.
- [x] The projectors of GLM-ASR, Higgs Audio (pieces of 4 seconds), MERaLiON and Music Flamingo on Whisper's encoder.
- [x] D1-Omni's encoders: LFM2-VL's tiles without their names and the FastConformer with a residual network.
- [x] Janus Pro's encoder: SigLIP on a square of gray and a GELU network.
- [x] Kimi K2.5's encoder: Kimi-VL's with its own sizing, bicubic positions and an exact GELU.
- [x] Kimi K3.1's: Kimi K2.5's with RMS norms, wider heads, bilinear positions and a normed projector.
- [x] EXAONE 4.5's: Qwen2.5-VL's with fewer heads of keys and values.
- [x] Ling 3 VL's: Qwen3-VL's without the deepstack, a norm of each patch before the merger.
- [x] Youtu-VL's: SigLIP 2's blocks in Qwen2.5-VL's windows, the whole image in the blocks its file lists, sized
      and resized as Tencent's processor does it.
- [x] Phi-4-reasoning-vision's: SigLIP 2 at the image's own size, sized as Microsoft's processor does it, an exact
      GELU in the projector. Rows only: its model of 15B is too large to keep for a golden test.
- [x] Inkling 2's: a ViT with a class row, resized positions, layer scales and a 2D rope, padded to whole squares
      and merged in them. Rows only: its model, 17.6 GB, is too large to keep for a golden test.
- [x] Muse Glimmer's: fifty blocks with a 2D rope in windows of 32 by 32 patches, a channel-first pixel shuffle and
      a three-map adapter. Rows only, against llama.cpp and a computation in double precision.
- [x] Muse Glimmer 1.5's, with a patch kernel for each of two frames, and its positions the other way around. The rows
      are those of a patched llama.cpp, and the 30B model answers questions about a photo as llama.cpp b13642 does.
- [x] Muse Spark's encoder of sounds: a pyramid of causal convolutions over the waveform at 24 kHz. Rows only.
- [x] DeepSeek-V4.1's: a ViT with Qwen's 2D rope, an aligner of 3 by 3 squares and a block with start, newline and
      end rows from the file. Rows only. DeepSeek-V4's (`deepseek4v`, the same with another block) has no file
      published.
- [x] GLM-4V's encoder (GLM-4.1V to GLM-4.6V): Qwen's with a norm of the patches, bicubic positions and a
      convolution merger.
- [x] The other encoders of sounds that llama.cpp has (0.8.1): VibeVoice-ASR, dots3-note, MiMo-V2.5, Nemotron
      Transcribe and Voxtral Realtime, which transcribes as it hears. Gemma 3n's too, which llama.cpp names but has
      no graph for, checked against transformers.
- [x] Encoders of sounds with weights in 16-bit floats as fast as with 8-bit ones, and every encoder measured ahead
      of llama.cpp ([the table](BENCHMARKS.md#speed)): attention, convolutions, activations and norms on the vector
      kernels and on all threads.
- [x] Speech as output with OuteTTS 0.2 and 0.3 and the WavTokenizer vocoder: `smallm speak` and `/v1/audio/speech`,
      as llama.cpp's former `tts` tool spoke.
- [x] Soprano through the synthesizer of its mmproj file, with `smallm speak --mmproj`, and what llama.cpp's other
      synthesizers share: their files, its random numbers, WAV files of two channels and `tools/reference/gen.c`.
- [x] LFM3-Omni through its mmproj file: its depth decoder, its liquid codec a frame at a time, and the orders of
      `std::shuffle`.
- [x] LFM3-Omni's voices and languages as options: `--voice male`, `--lang de`.
- [x] LFM3-Omni's answers in speech and its text by turns, in a conversation: `smallm run --speech`.
- [x] `/v1/audio/speech` and llama.cpp's `/tts` through the synthesizers of mmproj files, as `smallm speak` speaks,
      with the voice, a recording to clone, the language, pace and loudness of each request. The sound is streamed as
      it is made, by `smallm speak -o - --stream` too.
- [x] Streams of Chatterbox's speech by the sentence: the first of four is heard after 1.5 s in place of 5.1 on eight
      cores of an i7-14700K. Its texts may be longer than 40 seconds now, in parts. YuE2's sound comes in pieces too,
      but only after the flow, which reads the whole song and takes nearly all of the time.
- [x] Soprano's cleaning of text: numbers, abbreviations and symbols as words, by its own rules, but for those that
      made it say something else than the text does.
- [x] Kokoro, Pocket TTS, Qwen3-TTS, VoxCPM2, ZONOS3, Chatterbox Turbo and Fish S2 Pro through the synthesizers of
      their mmproj files, with `--voice`, `--lang` and `--speed`, and voices cloned from a recording with four of them.
- [x] Moshi's ear, voice and loop, which listens and speaks at once, on a recording: `speech::Listener`.
- [x] The last six kinds of speech files (0.8.3): the encoders of speakers of Fish S2 Pro and Chatterbox, Drama 3,
      tiny-voca, YuE2 and MiniMax Music 3.
- [x] A command that runs Hibiki on a recording: `smallm speak hibiki-1b --audio talk.wav`.
- [x] The realtime API over a WebSocket (`/v1/realtime`), as llama.cpp's server has it: conversations in text and
      speech, tools, transcription, and Hibiki and Moshi, which speak while they listen.
- [x] Transcripts while someone still speaks, with Voxtral Realtime and LFM3-Audio: `smallm run --audio -` and
      `/v1/realtime?intent=transcription`. Recordings longer than the context are written down the same way.
- [ ] The sound of a conversation read while it still comes in, as llama.cpp's server reads it. The encoder and the
      model start after the commit here, so the first word of an answer to a long question comes later. That counts
      most on boards.
- [x] Turn detection in realtime sessions (`server_vad`): the server notices that someone stopped speaking, and answers.
      llama.cpp's server does not, but many clients of OpenAI's count on it. Someone who speaks up ends an answer.
- [ ] A turn that is over by what was said and not by a silence alone (`semantic_vad`), which needs a small model. A
      silence of a length that goes with `eagerness` stands in for it.
- [x] Fish S2 Pro's and Drama 3's other way to clone a voice, which also reads what is said in the recording:
      `--voice-text`.
- [x] The same for Qwen3-TTS, with the `mmproj` files that have the encoder of its codes.
- [x] Long texts of Fish S2 Pro in parts, with several speakers, as Drama 3's.
- [x] ZONOS3 and VoxCPM2 as fast as llama.cpp: they are 1.1 and 1.3 times as fast now, on eight cores of an i7-14700K,
      by the faster multiply of floats and the activations on the vector kernels. The ten measured are all ahead.
- [ ] NPUs. Every vendor has its own toolkit (Rockchip RKNN, Qualcomm QNN and Hexagon, Intel OpenVINO, Huawei CANN,
      Apple Core ML), so each one is a backend of its own. Apple's Neural Engine is the first candidate here. The
      A733's NPU cannot run language models ([DEVELOPMENT.md](DEVELOPMENT.md) says why).
- [ ] A model split across machines over the network, as llama.cpp's RPC backend does.
- [x] Ready-made programs for FreeBSD, OpenBSD and NetBSD on x86-64 and ARM64, and for DragonFly BSD and illumos on
      x86-64, each run on its system before it is released.
- [x] More systems and processors, tested and not only compiled ([PLATFORMS.md](PLATFORMS.md)): the BSDs on ARM64,
      FreeBSD on RISC-V, OpenIndiana, Solaris, Haiku, Android, LoongArch, POWER, ARMv6, 32-bit x86, and x86-64 without
      AVX2. Physical cores counted on the BSDs and illumos, where half of the hardware threads was the guess.
      `install.sh` tried on nine Linux distributions with every change.
- [ ] RISC-V's vector kernels timed on a board, against the portable ones and llama.cpp, and with every release from
      then on. The first is to be an Orange Pi with SpacemiT's K1.
- [ ] SpacemiT's matrix instructions, which four of the K1's eight cores have. They need the board.
- [x] RISC-V vectors for rows of NVFP4, Q1_0 and Q2_0, the last formats that were left to portable code.
- [ ] RISC-V vectors for the low-bit formats without decoding them first.

### Every model on GPUs

Also for the next release. These run on the CPU today, even where there is a GPU. Each one is for both Vulkan and Metal.
Most of the list is from `src/model/device/support.rs`, which decides what a GPU runs.

- [x] Mixtures of experts on Vulkan (gpt-oss, Mixtral, Qwen3-MoE, Granite MoE, OLMoE, LFM2-MoE, Llama 4 and the
      others whose experts are chosen by a softmax, a sigmoid or a softplus).
- [x] Mixtures of experts on Metal.
- [x] Experts chosen in groups (DeepSeek V3) or by their scores (Kolibri) on Vulkan.
- [ ] The same on Metal (`Feature::Routing`), and the rarer kinds of experts on GPUs: routers that pass a state on or
      read the block's input, experts in a latent space, and a second mixture (GroveMoE).
- [x] Gemma 4 and Gemma 3n on Vulkan: inputs per layer, scales of blocks, heads of 512, several residual streams and
      sparse gates.
- [ ] Gemma 4 and Gemma 3n on Metal (`Feature::Gemma` in `src/gpu/mod.rs` names the shaders). Gemma 4 with experts as
      well, which the CPU refuses too.
- [x] Hybrids on Vulkan: short convolutions (LFM2, LFM2.5, LFM3), Mamba (Granite 4.0 H, Jamba, Nemotron-H, PLaMo 2, and
      beside attention in Falcon-H1), delta nets (Qwen3.5, Qwen3-Next) and lightning attention (MiniMax-01).
- [x] Models without attention on Vulkan: Mamba and Mamba 2.
- [x] Hybrids and Mamba on Metal.
- [ ] Kimi Linear's delta attention, and RWKV-6, RWKV-7 and RWKV's distillations.
- [x] Latent attention on Vulkan (DeepSeek V2 and V3, Kimi K2, MiniCPM3), in files of either layout.
- [ ] Latent attention on Metal (`Feature::Latent`), with gates or sinks (Ling 3, Hy 4), and its prompts through the
      matrix units after the projections as well. Sparse attention (DeepSeek V3.2, GLM-5, Mistral Large 4, MiniMax M3).
- [ ] Several residual streams: hyper-connections (DeepSeek V4, Hunyuan V4 and others) and attention over depth (Kimi
      K3). The blocks of Inkling 2 and Metis 16.
- [x] Attention by distance on Vulkan (BLOOM, Jais, Refact).
- [ ] The same on Metal (`Feature::Alibi`), Baichuan 13B tried, and MPT, whose norms of queries and keys keep it on
      the CPU.
- [x] Text encoders on Vulkan: BERT and its relatives, nomic's and Jina's, with many texts in a batch.
- [ ] Those of T5, with experts (nomic-bert-moe) and with norms of queries and keys (some of Jina's), and all of them
      on Metal.
- [x] A device for the embedders of the C API and of Python, and many texts in one call.
- [x] Many texts in a batch for decoders that make embeddings, such as Qwen3-Embedding.
- [x] What the pairs of a reranking decoder begin with, read once for all on the CPU.
- [x] Larger batches for long prompts on graphics cards while nobody else waits, up to 2,048 tokens in place of 512.
- [ ] The same on Apple's GPUs, if it gains anything there. Their buffers are the system's memory.
- [x] Control vectors on Vulkan.
- [x] LoRA adapters on graphics cards through Vulkan, in every kind of block that runs there.
- [ ] The same on Metal (`Feature::Adapters`: a product that is added to another, kind 3 of `MatMul`), and control
      vectors there (`Feature::Steering`).
- [ ] Adapters of what is a matrix for each expert or head (`Loader::stack`), and of text encoders, on cards.
- [ ] Draft models (EAGLE-3, DFlash, Gemma 4's assistant, prediction blocks), and the hidden states that they read of a
      model on a GPU.
- [x] Embeddings and media as input on Vulkan, also the rows of an image that attend to each other both ways.
- [ ] The same on Metal (`Feature::Embeddings`): its attention shaders read the end of each row.
- [ ] What few models have: norms inside of blocks (BitNet), blocks that run several times (Nanbeige, HRM-Text), adapters
      that are part of the model (Granite Switch), scores of some tokens (Moshi, Qwen3-TTS), and the parts of ZAYA1,
      Limite, K2 Horizon, Muse Spark, Arctic, Beam, Deci, Talkie, Raon 1 and ZONOS3.

### Later, for GPUs

- [x] MXFP4 in its own layout on Vulkan, so gpt-oss-20b fits a 16 GB card, and as the file has it on Metal.
- [ ] The other compact formats in their own layouts on GPUs: IQ1 to IQ4, NVFP4 and the ternary ones. They are kept
      as 8-bit integers there today, which takes more memory.
- [ ] Weights stored times a Hadamard matrix (Bonsai 2) on GPUs, which takes a shader for the transform.
- [x] Generation with hybrids on GPUs as fast as llama.cpp's CUDA build: norms taken apart before recurrent blocks,
      and a single row convolved inside the scan.
- [x] Only the most likely tokens read from a GPU behind a slow bus, where the sampler needs no more.
- [ ] Generation with LFM3, the mixtures of experts (LFM2 8B A1B, Granite 3.1 1B A400M) and Gemma 4 on GPUs as fast
      as llama.cpp's CUDA build: fewer steps that wait for each other in their layers
      ([DEVELOPMENT.md](DEVELOPMENT.md)).
- [ ] Generation with OLMo 2 1B, Gemma 2 2B and Phi-4-mini on an RTX 4070 as fast as llama.cpp's CUDA build, which is
      1 to 6 percent ahead there. On an RTX 5060 Ti and an RTX 3060 they are ahead of it.
- [ ] gpt-oss's prompts on GPUs as fast as llama.cpp's CUDA build: fuller tiles of experts.
- [x] An 8-bit key/value cache on graphics cards, in 56 percent of the memory of 16-bit floats, rounded as on the CPU.
      Through Vulkan only so far.
- [x] A 4-bit key/value cache on graphics cards: a program packs each page once it is full, as the CPU does. Through
      Vulkan only so far.
- [x] Attention of a single row at long contexts on GPUs: several workgroups share out the context. After 16,000 tokens
      an RTX 4070 generates 1.4 to 2 times as fast as before. Through Vulkan only so far.
- [x] Prompts at long contexts on GPUs: more rows share what is loaded of the cache, and sums are half floats where
      those are exact enough. An RTX 4070 reads 16,000 tokens 10 to 40 percent faster than before. Through Vulkan only so
      far.
- [ ] A cache of 8-bit integers loses much with Pythia 160M, on the CPU as on a card (a KL divergence of 0.30, where half
      floats have 0.03). Large parts of its keys are the same for all tokens. The 4-bit cache takes the mean out of a
      chunk once it is full. Rows that are still written to could have that of the chunk before taken out.
- [ ] Guessing ahead that pays on GPUs. A batch of guesses takes about as long there as its tokens one by one: Llama 3.2
      1B copies a list at 358 tokens a second on an RTX 5060 Ti with 376 of 420 guesses right, and at 365 without.
      The logits of every guessed row are read back whole, where a single row gives its best 128. And a few rows cost
      too much to compute: on an RTX 4070 four rows of Qwen3-VL 2B take 7.3 ms and seven 15.1 ms, where one takes
      3.2 ms, though all of them multiply the same weights. Draft models and several conversations at once would gain
      from this as well.
- [ ] Prompts on Vulkan devices without matrix units, where they are computed eight rows at a time.
- [ ] Vulkan tried on AMD's and Intel's cards and on more board GPUs. It was tested on three drivers: NVIDIA's, on
      two cards, Mesa's for CPUs, and Mesa's V3DV on the Raspberry Pi 5. Its GPU computes right but generates about
      80 times slower than its CPU. It would need shaders of its own (fewer live values, 8-bit dot products,
      attention without spills, fewer dispatches), and could then at best match the CPU and keep it free
      ([DEVELOPMENT.md](DEVELOPMENT.md)).
- [ ] The matrix units of Apple's CPUs (SME) and the 8-bit matrix instructions (i8mm).
- [x] The NEON `axpy` kernel, slower than a plain loop on a Cortex-A76. Four vectors a step, all loaded before any
      is stored: 287 to 169 picoseconds per element on an A76 (the compiler's loop takes 218), and 51 to 45 on the
      i7-14700K, 62 to 41 for rows of 64.
- [ ] LFM2's accuracy with the CPU's default kernels, whose 8-bit activations move its logits far more than other
      models' ([DEVELOPMENT.md](DEVELOPMENT.md)).

### Later, for models

- [x] The first part of what llama.cpp has gained between b12870 and b13642: the architectures `aion` and
      `bienenelfe1`, the weight format PTQ1_0, and weights stored times a Hadamard matrix (Bonsai 2).
- [x] The architecture `ergo`, whose experts have a norm each.
- [x] The decision models Clef 2 and Clef Omni, images and sounds in Clef's questions, and images for Qwen 4 Exp.
- [x] The architecture `quark`, whose blocks run a short convolution beside attention and take parts of the first
      block's values.
- [x] Gradium's Phonon, a small speech model made like Pocket TTS, with its own rules for texts.
- [x] The settings of images that files have since: OpenCV's bicubic filter, LFM3's filter, D1's limit of pixels, and
      no more tokens than the most for a very thin image.
- [x] The architecture `nemochonk` (Mistral's NemoChonk Nano and Flash), with its block for multi-token prediction.
- [x] Cohere Transcribe 2: the architecture `cohere_asr_v2`, whose decoder attends to a sound, and its encoder, for
      sounds of any length, whole or while they are recorded.
- [x] Fish Realtime's encoder of sounds, `fish_rt_a`.
- [ ] Rows of Fish Realtime's encoder while someone speaks, a second at a time, as llama.cpp's streams make them.
- [x] Reverb: its voices, and the encoder of its speakers, `reverb_spkenc`.
- [ ] Numbers, amounts and dates as words before Phonon, Pocket TTS and Reverb read them, as Phonon's own runtime
      does and Verbalis for Reverb.
- [x] Decision models that answer with a label: OpenJev, Lev, Nimble, PPLX Decider, H2O Lightning, Granite Switch,
      vLLM's D3, Nemotron Decision, D1 on LFM2 and LFM3, and D1 Omni on LFM3.
- [x] Decision models with a head of their own: Kev, Laya, MiniCPM-OCR-Jev and D1 Omni on LFM2.
- [ ] Videos in the questions to decision models, which most kinds take in llama.cpp's server.
- [ ] D3, Nemotron Decision, Laya and D1 on GPUs with prompts that are longer than a batch. They read a prompt both
      ways, so all of it has to be in one. D1 on LFM3 also has layers that look back only, and D1 Omni on LFM2 has
      convolutions that read what comes after a token. GPUs can do neither yet.
- [x] Tokens that a file says are never to be written (`tokenizer.ggml.suppress_tokens`), as Gemma 4's and MiniMax's
      do.
- [x] How words begin where a file says it (`tokenizer.ggml.metaspace.prepend_scheme`), and the tokenizer of the Carbon
      models, which cuts DNA into pieces of six letters.
- [ ] Decision making models (DMMs): decision models that are not language models. SmaLLM is to run them and to quantize
      them. Experiments, taken slowly. The input of each layer should be a multiple of 256 values wide, or of 32 for
      Q8_0 and the like, since a row of quantized weights is a whole number of blocks. `smallm quantize` packs them
      already, since it needs to know nothing about a kind of model.
- [ ] The DSpark head of Inkling 2, which carries a state from place to place, and draft models for targets with several
      residual streams.
- [x] `gptj`, which llama.cpp names but has no graph for: written from Hugging Face's GPT-J and checked against
      transformers (`tools/reference/hf.py`) and AI BunCho's Japanese novel model of 6B.
- [x] `clip`: llama.cpp's encoder files, 99 kinds: 78 encoders of images and sounds, and the 21 that speech models
      need.

## Done

- [x] GGUF loading by memory map, with every read bounds-checked
- [x] 182 of llama.cpp's 183 architectures, and GPT-J, which it names but cannot run: mixtures of experts, hybrids, the state-space and RWKV families, sparse
      attention, hyper-connections, diffusion, decision, draft and speech models
- [x] GPUs: Vulkan and Metal, several at once, and models split between GPUs and the CPU, without a dependency
- [x] The numbers of llama.cpp's Vulkan, CUDA and Metal builds and of Ollama, on the same GPUs, in PARITY.md
- [x] 31 weight formats, float, quantized, i-quants, ternary, MXFP4, NVFP4, Q1_0 and Q2_0, each expanding
      exactly as in ggml
- [x] Kernels for AVX2, AVX-VNNI, AVX-512 VNNI, NEON and the ARM dot product extension
- [x] Prompt reading in packed tiles
- [x] Anonymous memory in megabytes, with weights read in place from the mapped file
- [x] A half-precision key/value cache, allocated as the context fills
- [x] SentencePiece and byte-level BPE tokenizers for every word splitting family llama.cpp knows, RWKV's, and
      the encoder tokenizers WordPiece and Unigram, matching it token for token on its test texts
- [x] The tokens of the models' own tokenizers where llama.cpp's rules make others, as for Falcon 3, Granite 3's chat
      models and Phi-3. All 93 vocabularies that its converter knows were compared with Hugging Face's library on 416
      texts, and so were 88 models.
- [x] Sixteen chat formats, recognized from the model file
- [x] Embedding and reranking models, from the command line and the server
- [x] Reasoning output separated from the answer in the chat, in pipes and in the server, by marks that are read
      off the model's template: a token each, with words between them, or spelled in letters
- [x] A context window that slides or keeps its start when it fills, chosen with `--overflow`
- [x] A context window with no built-in limit, tested at 262,144 tokens
- [x] A separate thread count for reading prompts, every core by default
- [x] One settings file for everything, with a reset to the defaults
- [x] Chat, one-shot answers, model downloads and benchmarks from one program
- [x] An OpenAI-compatible server with streaming
- [x] A C API as a shared and a static library, and a Python binding. Both show a model images and sounds, from files
      or from memory (`smallm_media_new_image`, `smallm_request_media`).
- [x] One-line installers that bring what SmaLLM needs, a full uninstall, and static Linux binaries for x86-64,
      ARM64, ARMv7, ARMv6 and RISC-V
- [x] CI on Linux, macOS and Windows, on x86-64 and ARM, with ARMv7 and RISC-V under emulation
- [x] FreeBSD, OpenBSD, NetBSD, DragonFly BSD, illumos, Solaris and Haiku: `install.sh` installs it there, and CI runs
      the tests in virtual machines
- [x] Tagged releases, the latest 0.8.5

## Fixes from board testing

Bugs the first board found (the Allwinner A733, 2026-11-24).

- [x] Physical cores counted wrong on boards whose clusters number their cores from zero, which cost 15 percent on
      prompts. Cores are now named by the CPUs that share them.
- [x] Thread counts ignored the CPU affinity mask, so `taskset` did not limit them.
- [x] `smallm list --help` and `smallm rm --help` answered "unknown option".
- [x] `smallm rm` deleted without asking. It asks now, and `--yes` skips the question.
- [x] `docs/ARCHITECTURE.md` listed fourteen architectures, ten chat formats and no embeddings.

## Measurement

- [x] Speed and memory measured on a first ARM board, the Allwinner A733. Results in
      [DEVELOPMENT.md](DEVELOPMENT.md).
- [x] Thread counts right on boards whose clusters number their cores from zero, and within the CPU affinity mask.
- [x] Llama 3.2 1B measured on a board, for the README's tables.
- [x] A second board, the Raspberry Pi 5: the tests, speed against llama.cpp and Ollama on four threads, and its GPU.
      Results in [DEVELOPMENT.md](DEVELOPMENT.md).
- [x] The Raspberry Pi 5's speed with eight models, on four threads and on two, on its 5 A power supply. On one that
      gives 3 A the board dropped off under four threads.
- [ ] More boards: the RK3588.
- [x] The model-by-model comparison in PARITY.md repeated on ARM, against llama.cpp's release and Ollama.
- [x] A comparison that anyone can repeat (`tools/reference/speed.py`), with the release builds of all three engines,
      each from the same depth of context. The earlier one measured llama.cpp too slow.
- [x] A check that released kernels call no other functions, after 0.5.0's ARM programs shipped with one that did.
- [ ] Round the scales of 32-element activation groups to 16 bits, as ggml does. SmaLLM keeps them in 32 bits, which
      leaves its logits a little apart from llama.cpp's on the formats that use these groups (Q4_0, Q8_0, MXFP4,
      NVFP4, Q2_0). Rounding them moved Inkling 2 Mini's UD-Q2_K_XL logits from a cosine similarity of 0.9997 to
      0.99994 against llama.cpp b12711. It changes every such model's numbers a little, so it waits for a decision.

## Hardware

What is left for GPUs and NPUs is at the top of this page.

- [x] Vulkan compute, and Metal for Apple's GPUs.
- [x] Several GPUs, and some layers on GPUs (`--device`, `--gpu-layers`, `smallm devices`).
- [x] A Linux program that uses GPUs, beside the static one, which cannot open a driver.

- [ ] CUDA, where it outperforms Vulkan on NVIDIA's cards.
- [ ] OpenCL, for the mobile GPUs llama.cpp reaches that way (Qualcomm Adreno).
- [ ] TPUs. Google's Coral Edge TPU cannot hold a language model: it runs small, fully 8-bit TensorFlow Lite graphs
      and keeps about 8 MB of weights. Support waits for hardware that can.
- [ ] AVX-512 kernels 512 bits wide (VNNI runs at 256 bits today), and AMX on Intel Xeon.
- [ ] ARM i8mm (8-bit matrix multiply) and SVE kernels, which llama.cpp uses on newer ARM cores.
- [x] Vector kernels for RISC-V, for version 1.0 of the extension and registers of any size.
- [ ] NEON kernels for 32-bit ARM.
- [x] NEON kernels for IQ1, IQ2, IQ3, Q1_0, Q2_K and Q3_K, and AVX2 kernels for Q1_0.
- [x] NEON kernels for the ternary formats, TQ1_0 and TQ2_0, and an AVX2 one for TQ1_0, which was decoded by the
      portable code: 131 to 25 picoseconds per weight on the i7-14700K.
- [x] Tile fills for these two, Q1_0, Q4_1 and Q5_1 on both, the last formats that took the portable one. They take
      18 to 45 picoseconds per weight on the i7-14700K, from 516 to 1,070, and prompts come 1.2 to 1.4 times as fast.
- [x] Those timed on an ARM board. On a Cortex-A76 at 2.4 GHz a tile that meets four vectors takes 22 picoseconds
      per weight for each of these formats, as for Q4_0, once it is filled.
- [x] `--cpus`, to run on a chosen set of CPUs (one cluster) without `taskset`, as llama.cpp's `--cpu-range` does.
      Linux and Android.
- [x] `--mlock`, opt-in, to keep the weights resident on boards with slow storage. On an SD card, pages dropped
      under memory pressure are slow to read again (6.2 GB takes about 95 seconds at 65 MB/s). Unix systems only.
- [x] `--mlock` on Windows, through `VirtualLock`.
- [x] Reading ahead at load, on Linux and Android, in the order in which the weights are needed. From the SD card of
      a Raspberry Pi 5 a job is ready after 0.3 seconds in place of 1.3 to 5.6, and prompts of 600 tokens are answered
      12 to 22 percent sooner. The slower card of the A733 gains as much. The first token of a model that is not in
      memory yet came 10 to 50 percent sooner from an NVMe drive with the first version of this.
- [ ] The present version from an NVMe drive.

## Models

- [x] Every architecture that llama.cpp b12870 has a graph for, each compared with it on a small random model.

- [x] Mixture-of-experts models: Mixtral, Qwen2-MoE, Qwen3-MoE, OLMoE, Granite MoE and LFM2-MoE.
- [x] Hybrids of attention and short convolutions: LFM2, LFM2.5 and LFM3.
- [x] More architectures: Phi, Gemma 2, the MoE models of DeepSeek and gpt-oss, and the families that are not
      transformers (RWKV, Mamba).
- [x] Encoder tokenizers (WordPiece and Unigram), which only the encoder models use.
- [x] Encoder models, for embeddings and reranking.
- [x] Inkling 2 and Inkling 2 Mini (Thinking Machines): attention over the outputs of earlier blocks, a learned bias
      on distances instead of rotation, short convolutions on keys, values and block outputs, and Mini's loop of
      layers 6 to 17, run three times with 48 cache slots. Its tokenizer, chat format and reasoning markers too.
- [ ] Inkling's image input (its vision tower) and its multi-token prediction head (DSpark, for speculative
      decoding).
- [x] Inkling's tool messages and tool calls, through its own template, and any effort with
      `--chat-template-kwargs '{"reasoning_effort": 0.1}'`. Not tried on the real model.
- [x] The remaining weight formats: IQ1, IQ2, IQ3, IQ4_XS, the ternary ones, and MXFP4.
- [x] Current architectures in wide use: Llama 4, Qwen3.5 and Qwen3.5-MoE, Qwen3-Next, GLM-4 and its MoE
      (GLM-4.5, 4.6), Gemma 3n, Mistral 3, OLMo 2 and 3, Command-R and Cohere 2, ERNIE 4.5, MiniMax M2, EXAONE 4,
      Hunyuan, InternLM2, MiniCPM, Phi-MoE and about thirty more. Each one's logits match llama.cpp b12711's on a
      small random model (`tools/reference/tiny.py`). Qwen3.5 0.8B, ERNIE 4.5 0.3B, Hunyuan 0.5B, OLMo 2 1B,
      Falcon-H1 0.5B, Pythia 160M and Gemma 3n E2B are golden tests.
- [x] MiniCPM 5's mixture of experts.
- [x] The other hybrids: Falcon-H1, Jamba and Nemotron-H.
- [x] Older families still in circulation: GPT-2, GPT-NeoX (Pythia), Falcon, StableLM, StarCoder and StarCoder2.
- [x] BitNet, as llama.cpp runs it. Microsoft's own files (`i2_s`) are not read.
- [x] Decoder-based embedding and reranking models: Qwen3-Embedding, Qwen3-Reranker, EmbeddingGemma, and any other
      decoder with `--pooling mean`, `cls` or `last`.
- [x] More encoders: ModernBERT with its rerankers, EuroBERT and NeoBERT. ModernBERT's tokens and embeddings match
      llama.cpp b12711's on modernbert-embed-base and gte-reranker-modernbert-base.
- [x] LoRA adapters (`--lora file.gguf:scale`), read in place. The logits of five architectures with a random adapter
      match llama.cpp b12711's (`tools/reference/tiny.py`).
- [x] Adapters of embeddings and of stacked experts, whose logits match llama.cpp's (c2d2fc6) in floats, adapters that
      a sequence of tokens turns on (aLoRA), and scales per request and for the server (`lora`, `/lora-adapters`).
- [ ] Conversations with adapters of different scales in one batch. They take turns today, as in llama-server.
- [x] Control vectors (`--control-vector file.gguf:scale`), checked against llama.cpp b12711 on four architectures.
- [x] The weight formats NVFP4, Q1_0 and Q2_0, with AVX2 and NEON kernels for NVFP4 and Q2_0.
- [x] The weight format F8_E4M3, with the factors of its rows. The logits of a dense model and of one with experts
      match llama.cpp's (c2d2fc6).
- [x] Models split across several GGUF files (`-00001-of-00004.gguf`), the way large models ship. `pull` gets all
      the files, and they are mapped as one.

## Generation

- [x] Sliding the context window when it fills, or keeping its start and dropping the middle.
- [x] A half-precision key/value cache, to halve the memory of long contexts.
- [x] Grammar-constrained output (GBNF), and JSON that follows a schema, from the command line (`--grammar`,
      `--json-schema`) and in the server (`response_format`, `grammar`, `json_schema`). A check takes about a
      microsecond per token, and masking 128,256 tokens 0.7 ms.
- [x] Grammars, tools, every sampler, the thinking switch and the model file's sampling defaults in the C API and the
      Python binding: `smallm_request` takes the server's JSON requests. Also sibling sessions, saved contexts,
      embeddings and reranking.
- [x] Token literals in GBNF (`<[1234]>`, `<think>`), and grammars that only start at a trigger, a token or a word
      (`grammar_lazy`, `grammar_triggers`).
- [x] Forced text evaluated ahead. Where a grammar leaves one choice, such as the names of a JSON object, the tokens
      are guessed and evaluated together.
- [x] Jinja chat templates, the default for every model whose template runs. On llama.cpp's 78 templates the output
      is jinja2's, and prompts are llama-server's on eight models. `--no-jinja` goes back to the built-in formats.
- [x] Reasoning shown to the model again in a chat, where its template asks for it, and kept in later turns where the
      template has a switch for that (LFM3, GLM-4.7, DeepSeek V4, Nemotron 3 Nano), as in llama.cpp. LFM3's context is
      used again as it is then: 200 of 200 tokens in a third turn, against 44 of 134.
- [x] More samplers: Mirostat 1 and 2, typical, XTC, top-n-sigma, dynamic temperature, presence and frequency
      penalties, and a bias on chosen tokens, in llama.cpp's order and with its option names.
- [x] DRY, llama.cpp's sampler against repeated sequences, and adaptive-p. DRY's penalties match llama.cpp b12711's
      on 60 random histories.
- [x] Token probabilities in the server (`logprobs`, `top_logprobs`, `n_probs`), and `echo` to score a prompt.
- [x] The order of the samplers as an option (`--samplers`, and `samplers` in the server).
- [x] Speculative decoding by prompt lookup, on by default (`--draft-max`), and with a small draft model
      (`--model-draft`). Guessed tokens are evaluated in batches that compute exactly as single tokens do, so the
      answer is the same byte for byte. On Llama 3.2 1B a code edit came out 2.5 times as fast and a JSON list 1.8
      times, and prose no slower (i7-14700K, 8 threads).
- [x] Guessing measured on ARM boards, where the arithmetic of a wrong guess costs more. What a guess costs is
      measured while generating, so it stops where it does not pay. On a Raspberry Pi 5 code comes up to 7 percent
      faster and a story no slower.
- [x] EAGLE-3, DFlash, DFlash 2, DSpark, LiLiCorr and Gemma 4's assistant as draft models (`--model-draft`). All are
      checked against llama.cpp on small random models. Real files were tried of DFlash 2 (Muse Glimmer 1.5) and DSpark
      (LFM2.5 1.2B, LFM3 1.7B, MiniCPM5 2B). No small one of LiLiCorr was found.
- [x] Guessing with recurrent states: Qwen3.5, Granite 4 H, Falcon-H1, Mamba, RWKV and others. Those that make
      one row of a few in their cache (DeepSeek V4, Hy 4, Qwen 4 Exp) still take one token at a time, and so do recurrent
      blocks on GPUs.
- [x] Up to 15 guesses at a time, and 16 conversations in a batch. Both were bound to 7 rows, since more took the
      prompts' kernels, which round in another way.
- [ ] The same bits from the prompts' kernels and from those for single tokens on x86 and ARM, as on RISC-V. They
      multiply the same whole numbers and add their floats in another order, and the next layers' rounding makes more
      of that. So a prompt that is in the cache already may be answered in other words than one that is read whole,
      at temperature 0 too, if a small model wavers between two words. `--repeatable` avoids it, and reads the
      model's own answers again for that.
- [x] Guessing with a draft model only as far as it pays. With the three DSpark models the answers to six questions take
      12 to 17 percent less time than with a fixed threshold, reckoned from the times of single steps.
- [x] Multi-token prediction heads as drafters, for Qwen3.5 to 3.8 with and without experts: the block in a model's
      own file by default, one in a file of its own with `--model-draft`. Checked against llama.cpp on small random
      models, and on Qwen3.5 0.8B and 2B.
- [x] Draft models with several conversations at once. They take turns with the steps, which wait for them.
- [ ] The same heads of the 18 other architectures that llama.cpp runs them for: Qwen3-Next, GLM, DeepSeek, Hunyuan,
      MiMo V2, Step 3.5, Nemotron, Cohere 2 MoE, Mellum and others.
- [ ] Draft models of several conversations run as one batch, where eight or more get nothing from them today.
- [x] Saving a session's context to a file and loading it again: `--session` and `/save` in a chat, `/slots` in the
      server (`--slot-save-path`), `Session::save` in the library. 2,311 tokens of Llama 3.2 1B are back in 0.3 seconds
      instead of 3.8.
- [x] Saved contexts that a power cut leaves whole, with a checksum. A server that was killed twelve times while it
      saved had a file that loads each time, seven of them in the middle of writing.
- [x] An 8-bit key/value cache (`--cache-type q8`), in 56 percent of the memory and with the perplexity of the 16-bit
      one. Keys are rotated before they are rounded, as in llama.cpp. Qwen3 0.6B generates 12 percent faster with it
      at 2,000 tokens and reads prompts 9 percent slower, Llama 3.2 1B 2 and 3 percent (i7-14700K, 6 threads).
- [x] The 8-bit cache measured on an ARM board. It is free on the A733: Qwen3 0.6B with a 1,500-token prompt reads
      44.1 and generates 13.0 tokens per second, and 43.4 and 12.9 with 16-bit floats, in 116 MB instead of 206 MB.
- [x] Faster attention for prompts, with every type of cache: some tokens go through the context together, 64
      positions at a time, with the matrix multiply of the image encoders. On one core of an i7-14700K attention takes
      1.5 to 2.5 times less time. The threads also share out the writing of keys and values, which makes the 8-bit cache
      as fast as the 16-bit one: 1,095 and 1,117 tokens per second for 2,000 tokens of Qwen3 0.6B on 6 threads, 820 and
      890 before.
- [x] A 4-bit key/value cache (`--cache-type q4`), in 29 percent of the memory at long contexts. Full chunks of 256
      positions are packed without the mean of their keys, and the first rows and the latest chunk stay in 8 bits. The
      perplexity of nine models moves by less than half a percent. At 8,000 tokens Qwen3 0.6B writes 48.0 tokens per
      second with it, 37.8 with 8 bits and 27.6 with 16, and reads the prompt 10 percent slower than with 16
      (i7-14700K, 6 threads).
- [x] The 4-bit cache measured on an ARM board. After 3,000 tokens a Raspberry Pi 5 generates as fast with it as with
      16 bits for Qwen3 0.6B and 6 percent slower for Llama 3.2 1B, and reads the prompt 4 to 9 percent slower.
- [x] Freeing the cache of sliding-window layers past their window (Gemma 2, Gemma 3, Gemma 4, gpt-oss, LFM2,
      Inkling), as llama.cpp does. A context that may still be cut back keeps its window and everything after the
      point where the answer starts. On Gemma 3 270M, 84 MB became 38 MB at 3,964 tokens. High value on boards:
      Gemma 4 and Nemotron 3.5 Bolt keep 512-position windows in 35 of their 42 layers, and 40 of Inkling 2 Mini's
      48 cache slots look back 1,024 positions (4 KB per position and slot).
- [ ] Inkling's cache freeing checked on the real model. It has only synthetic tests.
- [x] Saved convolution states capped at 16 MB together, the oldest dropped first. Inkling 2 Mini's are 3.8 MB each
      and grew to 61 MB at 4,096 tokens. It keeps four now, LFM2 dozens.
- [x] Sampling defaults from the model file (`general.sampling.*`: temperature, top-k, top-p, min-p, repetition
      penalty and its window, XTC and Mirostat), below `smallm.conf` and the command line. Nemotron 3.5 Bolt E4B's
      file asks for temperature 1.0 and top-k 64, where SmaLLM used 0.8 and 40.
- [x] A switch for thinking: `--think`, and `chat_template_kwargs.enable_thinking` and `reasoning_effort` in the
      server. Off is written the way the model's own template writes it, found in that template: Qwen3's
      `<think>\n\n</think>\n\n`, LFM3's `<think></think>`, SmolLM3's and RWKV-7 G1's. Gemma 4 is turned on with
      `<|think|>`, and gpt-oss takes low, medium or high on its Harmony `Reasoning:` line. On a board, a thinking
      model can spend tens of seconds before its answer. What each choice does is tried on the template.
- [x] SmolLM3's system block (`## Metadata`, with its reasoning mode), which its own template writes.
- [x] `--reasoning-budget`, which ends the reasoning after so many tokens. `--max-tokens` then counts the answer
      alone, so that a small limit does not end before the answer begins.

## Speed

Gaps the measurements in PARITY.md and DEVELOPMENT.md show.

- [x] Q4_0 prompt reading on NEON with the dot product extension, 3.5 times slower than llama.cpp b12711 on the
      A733's A76 cores. A four-vector tile kernel (`sdot` by lane), signed tiles, 32 columns per scale and faster
      fills took it from 12.8 to 39.1 tokens per second. Nemotron's Q4_K_M prompts went from 8.9 to 14.3.
- [x] NEON attention, softmax, gates and activation quantizing. The portable loops took 9 percent of a prompt
      token on the A733. With 16-bit keys and values widened by `fcvtl`, attention went from 1.52 to 0.38 ms per
      token, the SiLU gate from 0.39 to 0.26 and quantizing from 0.40 to 0.32. `quantize` gives exactly the
      portable bytes.
- [ ] Q4_0 prompt reading on NEON, still 7 percent behind llama.cpp b12858 on the A733's two A76 cores (41.5
      against 44.5 tokens per second), and 2 to 8 percent on all 8 (56.9 against 57.5, or 61.5 tuned). What was
      tried and what is left, in DEVELOPMENT.md:
      - [x] Zero the paired tile loops' sums with `fmov` from `xzr` instead of `movi`: 27.0 to 26.6 picoseconds
            per weight. In the other loops it cost more than it saved.
      - [x] Share each group of vectors between up to three tiles: 29.2 to 28.0 against a batch of 64, about 1
            percent end to end.
      - [ ] Interleave four vectors' activations, 16 bytes of each in turn, so that a pass reads one stream
            instead of four: 2 to 3 percent of the multiplies in a test.
      - [ ] Fill the next tiles inside the passes over the current ones. The fill is limited by its stores and
            the passes by the vector pipes, so they could overlap: about 3 percent.
      - [x] Run the norms on every thread.
      - [ ] Skip the tile offsets' stores when they are all zero: under 1 percent.
      - [ ] Fuse the gate with quantizing for the down projection: both stream the batch's 7680-wide activations
            through memory.
      - Splitting the columns of wide matrices was tried and made LFM3's feed-forward down 36 percent slower:
        rows read in halves stream badly.
      - An opt-in repack at load stays possible for boards with memory to spare.
- [x] Q4_0 generation on NEON, 14 percent behind llama.cpp b12711 on the A733. Row kernels that take four blocks at
      a time, Q6_K's for the tied output layer, and the NEON attention kernels made it 8.8 against 8.7 tokens per
      second. Both engines are now at the board's memory limit (9.9 GB/s, about 9.2 tokens per second for LFM3).
- [x] Q6_K's NEON row kernel, which the tied output layers of LFM3 and of Q4_K_M files use: 152 to 110 picoseconds
      per weight on an A76.
- [x] The default prompt batch on ARM. With the faster NEON kernels, 64 reads LFM3's prompt 7 percent faster than
      32 on the A733 for 4.7 MB more, and 128 is slower again, so every machine now defaults to 64. x86 moved to 64
      first: prompts up to 11 percent faster for 2 to 6 MB.
- [x] Prompt reading for mixtures of experts. A default batch of 128 tokens for models with experts: on x86
      DeepSeek reads prompts at 189 tokens per second against llama.cpp's 162 (0.83x before, at 32), and gpt-oss at
      187 against 103, for 44 and 26 MB of scratch memory.
- [x] Tiles that meet four vectors at once on x86, and scales and offsets per 32 columns there: 26 to 38 percent
      less time per weight, up to 46 percent faster prompts.
- [x] The offsets of Q4_K, Q5_K, Q4_1 and Q5_1 on NEON in the main loop of the tile kernel: 49 to 30 picoseconds
      per weight on an A76, prompts of Q4_K_M files 36 to 40 percent faster.
- [x] Kernels for the low-bit formats, Q2_K, Q3_K, Q1_0 and IQ1 to IQ3, on x86 and NEON. They were decoded by the
      portable code: 160 to 250 picoseconds per weight on the i7-14700K, 32 to 77 now, and 520 to 870 on an A76, 110
      to 375 now.
- [x] Inkling 2 Mini, which the newest llama.cpp read and generated faster: 48.6 and 8.1 tokens per second, 100 and
      12.8 now (llama.cpp b12858: 64 and 10.9, or 67 and 12.9 with its threads tuned).
- [x] Norms and residual additions on every thread.
- [x] Row kernels for four vectors (Q4_K and Q6_K, x86 and NEON), which unpack a row once for several requests or
      guesses: 40 percent less time per vector on x86 and 32 on an A76. Four clients of Llama 3.2 1B get 183 tokens
      per second together (164 before, llama.cpp 169 to 177, Ollama 177), and 18.3 on the A733 (13.9, 17.8).
- [x] The same for rows of floats (F32, F16, BF16) and the 32-weight block formats (Q4_0, Q4_1, Q5_0, Q5_1, Q8_0,
      IQ4_NL, MXFP4), on x86 and NEON. Four vectors take 22 to 56 percent less time per weight and vector than
      four single calls on the i7-14700K, and 25 to 53 percent less on an A76, with the same results to the bit.
- [x] The same for Q5_K, the low-bit formats, IQ4_XS, NVFP4, the ternary ones, Q1_0 and Q2_0 on NEON: four
      vectors take 21 to 72 percent less time per weight and vector than four single calls on an A76, and TQ2_0,
      which has nearly nothing to unpack, 5 percent less. Q4_K's got 18 percent faster, and for one vector Q4_K
      takes 13 percent less time than before, Q5_K 19 and Q1_0 29.
- [x] The same on x86: four vectors take 16 percent (NVFP4) to 60 percent (IQ3_S) less time than four single
      calls on a slow core of the i7-14700K.
- [ ] The same on RISC-V, once there is a board to measure it on.
- [ ] IQ1_M generation on x86, 10 percent behind llama.cpp. A grid that has the bit for each group in it takes 26
      percent off the kernel on a slow core of the i7-14700K and 39 on an A76. To measure with whole models.
- [x] IQ3 on NEON, whose words were put together in general registers. Each grid word now loads straight into its
      lane, signs multiply by a table of ones, and a run's halves are summed before they are scaled. On an A76
      IQ3_S takes 367 picoseconds per weight (379 before) and IQ3_XXS 263 (272), IQ2_XXS 205 (218) and IQ1_S 207
      (217), against 88 for Q4_K, so generating with them still waits on the arithmetic, not on memory. Llama 3.2
      1B in IQ3_M on the A733's two A76 cores: 4.9 tokens per second, llama.cpp 4.96, and prompts at 48.1 (47.2
      before) against llama.cpp's 7.2. Reading a run's eight index bytes in one load instead of eight made IQ3_S 1
      percent and IQ3_XXS 4 percent slower on the A76, and x86 15 percent slower: the loads are not what it
      waits on. The rest is the instructions that join each run's sixteen words.
- [ ] Generation of models under about 1 GB, 84 to 93 percent of the memory's speed on the desktop. The bus is idle
      while one thread works between the multiplies and while loops start. The other threads could fetch what the
      next multiply reads: at most 10 percent for Qwen3 0.6B and 7 for Llama 3.2 1B.
- [x] The prompt batch for expert models on ARM boards. Granite 3.1 1B A400M reads 8 percent faster on a Raspberry
      Pi 5 with the default of 128 than with 64, and 4 percent faster again with 256.
- [x] RWKV-7's low-rank maps, about 13 percent of single-threaded prompt time, because the float route handles
      their short rows one dot product at a time. Rows of floats meet four vectors at once now, each widened once and
      every vector's sums made in the order of a single one: prompts 5 percent faster on one thread of the i7-14700K,
      10 on four, and 10 percent on the A733's two A76 cores (318 to 349 tokens per second). A matrix multiply that
      keeps its sums in registers made them 8 to 11 percent faster on x86, but adds in another order, which would let
      a token's results depend on its batch.
- [x] Long contexts with latent attention (DeepSeek). Each unit of work reads a layer's whole latent cache, and
      attention takes 29 percent of generation time at 3,000 tokens. Rows past 256 are taken in blocks of 256 now,
      each with a softmax of its own, merged in order, and threads share a generated token's blocks: MiniCPM3 4B
      generates 3 percent faster at 2,048 tokens and 6 at 4,096 (i7-14700K, 4 threads), and 25 percent faster at
      4,096 and 47 at 8,192 on 8 threads (best of two runs each, prompts unchanged). A token's result is the same
      to the bit in any batch and on any number of threads.
- [x] Mamba 1's scan on x86, whose exponentials ran on plain x86-64's four lanes. The step is a kernel now, built for
      AVX2: the scan and convolution went from 594 to 425 microseconds per prompt token of Mamba 370M, and prompts
      are about 20 percent faster (i7-14700K, 4 threads).

## Server

- [x] Endpoints for embeddings and reranking.
- [x] Several requests at once, each in a context of its own, with their tokens in one batch. Four clients of Llama
      3.2 1B get 183 tokens per second together where one gets 53, against llama-server's 169 and 49 (i7-14700K, 8
      threads), and 16 of LFM2.5 1.2B get 396. An answer does not depend on what else runs.
- [ ] Batches of several conversations for RWKV and Inkling, whose steps take turns today.
- [x] A prompt's beginning, such as the same instructions, shared between contexts instead of read again in each, and
      its memory too. Four chats at once that begin with 1,200 tokens of instructions take 1.7 seconds instead of 6.7
      on Llama 3.2 1B, and 86 MB instead of 180 (i7-14700K, 8 threads). Models with windows or states cannot yet.
- [x] Several answers to one request (`n`), at the same time, from one reading of the prompt. Four take 0.47 seconds
      where one takes 0.17 (Llama 3.2 1B, short answers, i7-14700K, 8 threads).
- [x] Tool calls (`tools`, `tool_choice`, `parallel_tool_calls`), in a syntax learned from each model's template. Tried
      on Qwen3, Qwen3.5, Llama 3.2, LFM2, LFM2.5, LFM3, Granite 4.0, Gemma 4, gpt-oss and Inkling 2 Mini, and on Gemma
      3 and SmolLM2, whose templates have no tools.
- [x] Calls held to the tools' schemas in every notation: JSON, markers around each argument (LFM3, Qwen3-Coder, GLM),
      elements in elements (MiniMax M3), Python's (LFM2), Gemma 4's, and those that a header announces (gpt-oss,
      Inkling, Muse). What the 88 chat templates in llama.cpp's repository write of calls fits, and is read back as it
      was.
- [x] The messages of Muse Glimmer and Muse Spark, which say to whom they go: themselves, the user or a tool. Tried on
      Muse Glimmer 1.5 30B.
- [x] The schema of a JSON answer shown to the models whose templates have a place for it.
- [x] Calls in MiniMax M3's notation, learned from its template: the name of an argument is in the end of its tag as
      well, and lists and objects are tags within tags. Tried on the templates of M3 and M3.1 Flash alone, since the
      smallest files of the models take 129 GB.
- [ ] Tool calls tried on real Mistral and DeepSeek models. Their syntax is learned from their templates, and the tests
      cover reading it.
- [x] Arguments of a tool call streamed as they are written, in OpenAI's, Anthropic's and the realtime API. Ollama's API
      has whole calls.
- [ ] Tools in the chat and the one-shot command, with MCP servers.
- [x] Filling gaps in code: `/infill`, a `suffix` in OpenAI's and Ollama's requests, and the sampling step for it. On
      three models the prompts are llama.cpp's to the token.
- [x] llama.cpp's own endpoints, with its fields and answers: `/completion`, `/embedding` and the rest. Several prompts
      in one request, as texts or tokens.
- [x] The Anthropic Messages API, with tools, thinking and streams, and counting tokens.
- [x] The OpenAI Responses API, with tools, reasoning, images and streams, and counting tokens. Responses are not
      stored.
- [x] Text to speech (`/v1/audio/speech`), as WAV or 16-bit samples.
- [x] Transcription (`/v1/audio/transcriptions`), as JSON or text, whole or as it is written, with the models above.
      Those that learned to transcribe are asked in the words they learned.
- [x] The Realtime API, over a WebSocket. Its other way to connect, WebRTC, needs encryption and Opus.
- [x] Several models, loaded and unloaded on demand: `smallm serve a.gguf b.gguf`, or `smallm serve` for every one that
      is downloaded. A request's `model` says which, `--models-max` stay loaded, and one loads in about 20 ms. One that
      nobody uses goes after the time of `--unload-after`, or of a request's `keep_alive` in Ollama's API.
- [x] The Ollama API next to the OpenAI one: chat, generate, embeddings, tags, show, ps and version.
- [x] The rest of its fields: conversations that go on from the tokens of an answer (`context`), `truncate`, `shift`,
      `logprobs`, `dimensions`, and all of the metadata in `/api/show`.
- [ ] Templates in the language that Ollama has for them, which is Go's, in its requests and in Modelfiles.
- [x] Models that a client downloads, copies and deletes, in Ollama's API (`/api/pull`, `/api/copy`, `/api/delete`). That
      takes the API key, a program on the same machine, or `--manage`.
- [x] Models that a client makes (`/api/create`): from another one with instructions and settings of its own, or from
      files that it sends (`/api/blobs`), GGUF or safetensors. The first kind is a Modelfile in the folder of the models,
      which people can also write themselves.
- [ ] Models from Ollama's own registry, by names such as `llama3.2`. Only Hugging Face is asked for models now.
- [x] llama.cpp's own requests for the models of a server: `POST /models` and `DELETE /models`, `/models/load` and
      `/models/unload`, the events of `/models/sse`, and options for each in the file of `--models-preset`.
- [x] As many models loaded as the memory holds, in place of a number (`--models-memory-margin`, as in llama.cpp, but
      for the computer's own memory as well). The systems that say what is free are in `src/memory.rs`.
- [x] A PEFT adapter alone for a model that is here as GGUF, whose file says what its `config.json` does. A folder of
      one is good for `--lora`, a Modelfile and `/api/create`. Falcon-H1 has factors that are in no GGUF file.
- [x] Sampling options on `serve`, as defaults for requests.
- [x] Metrics for Prometheus (`/metrics`).
- [x] Fewer threads when a program gets fewer cores while it runs, or when `threads::limit` says so, with the same
      results to the bit.
- [x] Jobs from a file that go on after a crash or a power cut, in the middle of an answer too, with the same results to
      the byte (`smallm batch`). Results that were damaged meanwhile are made again.
- [x] Such jobs get to their end even where a prompt takes longer to read than the power lasts, since the context of a
      request that was broken off is kept on the drive as it grows.
- [ ] The same for what an encoder made of an image or a sound. The next run encodes those of the prompt again, all of
      them, before it goes on from the context. On four efficiency cores of an i7-14700K a photo takes ten seconds for
      Qwen3-VL 2B, so a job with several in one request needs power for longer than all of them take.
- [x] A check of the model for bits that flip in memory, for jobs and servers on computers without ECC memory
      (`--check-weights`). Not for contexts, and not for what is on a graphics card.
- [x] A count that moves while anything is computed, in `/health`, `/metrics` and systemd's messages, so that a watcher
      can tell a server that hangs from one that takes long. `--stall-limit` ends it.
- [ ] A built-in web page.

## Tools

- [x] `smallm quantize` writes a model with fewer bits for each weight, in all 36 types of llama.cpp and with an
      importance matrix where there is one. The files are those of `llama-quantize` on x86 to the byte, which 568 files
      of nine small models check (`src/quantize/tests.rs`).
- [x] `smallm imatrix` measures how much each column of the weights matters, as `llama-imatrix` does. Each program
      reads the files of the other.
- [ ] The rest of quantizing: types for a size that was asked for (`--target-size`).
- [x] `smallm convert` makes a GGUF file of a model in Hugging Face's format, and quantizes it in the same step if
      asked to. It knows 65 families. The files are those of llama.cpp's `convert_hf_to_gguf.py` to the byte
      (`src/convert/tests.rs`).
- [x] LoRA adapters of Hugging Face's PEFT library, for the same families. Converting one and then adding it gives what
      merging it into the original model and converting that gives.
- [ ] More families for it: Qwen4, DeepSeek 3 with its 8-bit floats, K-EXAONE, Cohere 2 and Hunyuan with experts, and
      BERT. Encoders of images and sounds. Vocabularies that only have `vocab.json` and `merges.txt`, and models that only
      have PyTorch's `.bin` files.
- [ ] EXAONE 3 and 3.5 were trained on text in Unicode's plainest form (NFKC), where `²` is `2` and a wide letter is a
      usual one. Neither this nor llama.cpp does that to a prompt.
- [x] `smallm perplexity`, which scores a text as `llama-perplexity` does. On eight models the two agree within
      0.2 percent, and within 2 percent on LFM2.5 350M, whose rounding noise is that large in both engines.
- [x] The other evaluation tools: HellaSwag, WinoGrande, multiple choice (MMLU, ARC, TruthfulQA) and the KL divergence,
      from llama.cpp's files. With Qwen3 0.6B in floats, 100 questions of HellaSwag get llama.cpp's answers one by one.
      With the Q4_K_M file they take 22 seconds instead of 30 (i7-14700K, 8 threads, best of two).
- [ ] Bindings beyond Python, starting with Node.js and Go.
- [ ] A `no_std` core, for boards without an operating system.
