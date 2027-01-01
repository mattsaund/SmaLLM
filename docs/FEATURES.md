# Features

Everything SmaLLM runs and does, in full. The [README](../README.md) has the
short version, and `man smallm` has every command, option and chat command.

## What it runs

**Models.** 190 of the 191 architectures that llama.cpp b13642 names, GPT-J
included, which llama.cpp names but cannot run. The last one is `clip`, the
encoders and synthesizers in `mmproj` files. All 104 of its kinds run: 81
encoders of images and sounds, and 23 that speech models need.

- Transformers: Llama, Mistral 3, Qwen to Qwen3 (the language models of
  Qwen-VL included), Gemma to Gemma 4 and Gemma 3n, Phi-2 to Phi-4, OLMo to
  OLMo 3, GLM-4, ERNIE 4.5, Hunyuan, EXAONE, InternLM2, MiniCPM, Command-R,
  Granite, SmolLM3, Seed-OSS, Apertus, Aion, Nemotron, StableLM, StarCoder 1
  and 2, Falcon, GPT-NeoX (Pythia), GPT-J, GPT-2, BLOOM, MPT, T5, BitNet and more.
- Mixtures of experts: gpt-oss, Mixtral, Llama 4, the MoE models of Qwen,
  GLM-4.5, ERNIE, Hunyuan, Granite, LFM2, OLMo, Phi and Arcee, Ling, GroveMoE,
  Bienenelfe, Ergo, dots.llm1, MiniMax M2 and M3, MiniCPM 5, Kimi K3, Grok, DBRX,
  MiMo V2, Hunyuan V4, DeepSeek from MoE to V4 with latent and sparse attention
  and hyper-connections, and Inkling 2 and Inkling 2 Mini, whose blocks attend
  over the outputs of earlier blocks and whose middle layers run three times.
- Hybrids and models that are not transformers: Qwen3.5 and Qwen3-Next
  (gated delta nets and attention), Mistral's NemoChonk (gated delta products,
  sparse attention and experts), LFM2, LFM3 and Quark (short convolutions and
  attention), Granite 4.0 H, Falcon-H1, Nemotron-H and Jamba (Mamba and
  attention), Kimi Linear, MiniMax-01, PLaMo 2, Mamba, Mamba 2, RWKV-6 and
  RWKV-7.
- Ternary models: BitNet, and Prism ML's Bonsai 2 and 2.5, whose weights are
  stored times a Hadamard matrix.
- Diffusion models (Dream, LLaDA).
- Decision models: Clef, Clef 2, Clef Omni, vLLM's Decision 2 and D3, OpenJev,
  Lev, Nimble, PPLX Decider, H2O Lightning, Granite Switch, Nemotron Decision,
  Kev, Laya, MiniCPM-OCR-Jev, and D1 and D1 Omni on LFM2 and on LFM3.
- Draft models (EAGLE-3, DFlash, DFlash 2, DSpark, LiLiCorr, Gemma 4's
  assistant, and the blocks for multi-token prediction that Qwen3.5 to 3.8 and
  NemoChonk have in their own files or in one apart), and the text sides of
  image and speech models.
- Speech: OuteTTS 0.2 and 0.3 say texts through the WavTokenizer vocoder, as
  llama.cpp's former `tts` tool did. Kokoro, tiny-voca, Pocket TTS, Phonon,
  Qwen3-TTS, VoxCPM2, ZONOS3, Chatterbox Turbo, Fish S2 Pro, Drama 3, Reverb,
  LFM3-Omni and Soprano speak through the synthesizers of their mmproj files, as
  `llama-tts` has them.
  YuE2 and MiniMax Music 3 sing with theirs. Hibiki, made like Moshi, says in
  English what it hears in French.
- Hearing: Ultravox, Voxtral, Qwen2-Audio, Qwen2.5-Omni, GLM-ASR, Higgs Audio,
  MERaLiON and Music Flamingo, through Whisper's encoder in llama.cpp's `mmproj`
  files, and Qwen3-ASR, Gemma 4, Gemma 3n, LFM2.5-Audio, LFM3, D1-Omni, Granite
  Speech, Nemotron's Parakeet, Nemotron Transcribe, VibeVoice-ASR, dots3-note,
  MiMo-V2.5, Muse Spark, Fish Realtime, Cohere Transcribe 2 and Voxtral Realtime,
  which transcribes as it hears, through their own.
- Seeing: Gemma 3, Gemma 3n, Gemma 4, SmolVLM, Llama 4, Qwen2-VL, Qwen2.5-VL,
  Qwen3-VL, Qwen2.5-Omni, Ling 3 VL, EXAONE 4.5, Youtu-VL,
  Phi-4-reasoning-vision, Inkling 2, Muse Glimmer, DeepSeek-V4 and V4.1,
  GLM-4.1V to GLM-4.6V, GLM-5.3-Flash, MiniCPM-V 2.5 to 4.7, MiniCPM-o 2.6,
  MiniCPM-OCR 1.0, LFM2-VL, LFM3, D1-Omni, InternVL, Pixtral, Mistral Small 3.1,
  Ministral 3, LightOnOCR, LLaVA 1.5 and 1.6, BakLLaVA, Yi-VL, MobileVLM and
  MobileVLM V2, moondream2, Granite Vision 3 and 4.1, GLM-Edge, Nemotron and
  Nemotron Omni, Kimi-VL, Kimi K2.5 and K3.1, PaddleOCR-VL, dots.ocr,
  dots3-note, DeepSeek-OCR and OCR 2, HunyuanOCR, Hy4, Mage-VL, Janus Pro,
  Step3-VL, MiniMax-M3, Reka Edge, SenseNova U1, Command A, MiMo-V2.5, CogVLM
  and CogVLM2, through their encoders in llama.cpp's `mmproj` files, with images
  read from PNG and JPEG files without a library.
- Embeddings and reranking: BERT, nomic-bert, Jina's, ModernBERT, EuroBERT,
  NeoBERT, EmbeddingGemma, Qwen3-Embedding and Qwen3-Reranker. Any other
  decoder makes embeddings with `--pooling`.

The engine is tested against llama.cpp on 60 models. Tokens match exactly,
and greedy output matches up to near ties between two candidates. Every
architecture added since 0.4.0 is also compared with llama.cpp b12870 or b13642
on a small random model ([tools/reference](../tools/reference/README.md)).

**Tokenizers.** SentencePiece, byte-level BPE with the word splitting rules
of all 71 families llama.cpp knows, Gemma 4's, RWKV's World tokenizer, and
the encoder tokenizers WordPiece (BERT) and Unigram (T5, XLM-RoBERTa). The
Carbon models' too, which has a token for every six bases of DNA.
llama.cpp's own tokenizer test texts pass on every vocabulary it ships that
uses one of these, and on RWKV's. Where its rules are not those of the tokenizer
that a model was trained with, SmaLLM follows the model: for Falcon 3 and
Falcon-H1, GigaChat, Laguna, Youtu, Cohere's Tiny Aya and North, the chat models of
Granite 3, the chat marks of Phi-3 and Phi-4, which take the white space next to
them away, and `</s>` in Qwen's vocabulary, which is text there.

**Weights.** F32, F16, BF16, F8_E4M3, Q4_0, Q4_1, Q5_0, Q5_1, Q8_0, Q2_K, Q3_K,
Q4_K, Q5_K, Q6_K, the i-quants IQ1_S, IQ1_M, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS,
IQ3_S, IQ4_NL and IQ4_XS, the ternary TQ1_0, TQ2_0 and PTQ1_0, MXFP4, NVFP4, and
the 1- and 2-bit Q1_0, Q2_0 and PQ2_0.
Dequantization is bit-exact with ggml for every format it has, checked by
`tests/quant.rs`. PQ2_0 is Prism ML's alone, and holds the same weights as their
Q2_0 files, number for number. Weights stay in the file's format and are memory
mapped.
Loading takes milliseconds and allocates no memory for weights.

**Platforms.** Linux, macOS, Windows, FreeBSD, OpenBSD, NetBSD, DragonFly BSD
and illumos, each with programs in the releases, and Solaris and Haiku from
source. [PLATFORMS.md](PLATFORMS.md) says which processors, and how each is
tested. x86-64 with AVX2, ARM64 with NEON and RISC-V with vectors of version 1.0
get hand-written kernels, selected at startup. Everything else, such as 32-bit
ARM, LoongArch and POWER, runs portable code. GPUs run models with plain
attention and feed-forward networks, the Llama, Qwen, Gemma 1 to 3 and Phi kind.
They also run mixtures of experts (gpt-oss, Qwen3-MoE, Granite MoE, LFM2-MoE and
others) and hybrids: LFM2 and LFM3, Granite 4.0 H, Falcon-H1, Nemotron-H, Mamba,
Jamba, PLaMo 2, Qwen3.5, Qwen3-Next and MiniMax-01. Vulkan runs Gemma 3n and 4,
latent attention (DeepSeek V2 and V3) and the encoders of embedding and reranking
models (BERT, nomic's, Jina's) as well. RWKV and a few others run on the CPU.

**Chat formats.** The Jinja template in the model file, run by an interpreter
built in. Sixteen formats are written out by hand for files without one that
runs: ChatML, Llama 3, Llama 2, Mistral, Gemma, Gemma 4, Granite, Phi-3,
Phi-4-mini, Zephyr, DeepSeek, DeepSeek V2, Kimi, OpenAI's Harmony (gpt-oss),
RWKV World and Inkling. System messages may stand anywhere in a chat. Where a
template takes one at the start alone, the others are put another way.

**Tool calls.** The server takes OpenAI's `tools` and answers with
`tool_calls`. How a model writes calls is learned from its template, whether that
is JSON, markers around each argument or elements in elements. Whatever
notation it is, every call is held to the tools there are: their names, the
arguments that are required, and the type of each value. Models whose template has
no tools are told about them in words. A stream sends a call while the model writes
it.

## Running models

`smallm <command> --help` lists the options of a command: threads and the
CPUs to run on, context size, what to do when the context is full,
temperature and the other sampling settings, stop strings, system message.
Sampling settings that the model file recommends are the defaults. In a
chat, `/clear` starts over, `/system` sets a system message, `/save` and
`/load` keep the conversation in a file and `/exit` leaves. `--session`
names such a file on the command line. It holds the model's cache, so a
conversation goes on without being read again. `man smallm` has every
command, option and chat command in one place.

**GPUs.** A graphics card or Apple's GPU is used when there is one and the
model runs on it, and the CPU runs the layers that do not fit. `--device cpu`
stays on the CPU, `--device 1,2` uses the GPUs of those numbers in
`smallm devices`, and `--gpu-layers` limits the layers. It goes through Vulkan
and Metal, without CUDA or another toolkit to install. A card reads a long prompt in
batches of 512 tokens, between which other conversations get their turn, and of up to
2,048 while nobody else waits. `--batch` sets one size for all.

**Reasoning output.** For models that emit reasoning before the answer
(Qwen3, LFM3, Gemma 4, Inkling 2, DeepSeek R1, gpt-oss, K2 Horizon, Muse,
Ministral 3, Granite 3.3, Hunyuan and others), the chat prints it dimmed. The
marks around it are read off the model's chat template. Piped output omits it. The server returns it as
`reasoning_content`, the field llama.cpp uses. The model's template decides whether the model sees
it again in later turns. Where that has a switch, it does, and
`--chat-template-kwargs '{"preserve_reasoning": false}'` turns that off.
`--think off` makes Qwen3, LFM3, RWKV-7 G1 and others answer without reasoning, and
`--think on` turns it on for Gemma 4 and Hy 3. Which choices a model has is found
by trying them on its template, and an effort that it does not know becomes the
nearest one that it does. gpt-oss, K2 Horizon and Muse Glimmer
always reason and take `--think low`, `medium` or `high`, and `max` where a model
knows of more. Inkling 2 sets its effort from the same choices: off is 0, which
shortens its reasoning but does not end it. In the
server, `chat_template_kwargs.enable_thinking` and `reasoning_effort` choose
per request. `--reasoning-budget 200` ends the reasoning after 200 tokens, so
that the answer begins.

**Structured output.** `--json-schema` (`-j`) keeps an answer to JSON that
follows a schema, and `--grammar` to a grammar in llama.cpp's GBNF notation.
That may ask for tokens by name or number, `<think>` or `<[1000,1005-1010]>`.
The server takes OpenAI's `response_format` and llama.cpp's `grammar` and
`json_schema`. A model whose template has a place for the schema is shown it.

```sh
smallm run SmolLM2-135M "Describe a cat." -j '{"type": "object",
  "properties": {"name": {"type": "string"}, "age": {"type": "integer"}},
  "required": ["name", "age"]}'
```

**Adapters.** `--lora adapter.gguf` adds a LoRA adapter to a model, and
`--lora adapter.gguf:0.5` half of it. `--control-vector` adds a control
vector. Both are read in place. An adapter may also be a folder as Hugging
Face's PEFT library makes it. A server may have several adapters, and a
request says how much of which it wants: `"lora": [{"id": 0, "scale": 0.5}]`.
Those that it does not name are left out. `GET /lora-adapters` lists them, and
`POST /lora-adapters` takes such a list for all requests that have none. One
loaded with `:0` waits for a request that names it. An adapter that a sequence
of tokens turns on (aLoRA) starts where the prompt has them last, and what the
model read before that is used again. Adapters run on the CPU and on graphics cards
through Vulkan. One that changes the matrices of experts keeps those layers on the CPU.

**Speech.** `smallm speak OuteTTS-0.2-500M "Hello there."` writes
`speech.wav`. The model writes codes of sound, and a vocoder makes the wave:
WavTokenizer, a file of its own, found beside the model or named with
`--vocoder`. The others speak through the synthesizer in their mmproj file,
found beside the model or named with `--mmproj`: `smallm speak Kokoro-82M
"Hello there."`. `smallm serve` says texts with the same files, see below.

| Model | Languages | Voices |
|---|---|---|
| Kokoro | English, American and British | Those of its file, at any `--speed` |
| tiny-voca | English | The two of its file, at any `--speed` |
| Pocket TTS | Those of the file | Those of its file, or cloned |
| Phonon | The one of the file | Those of its file |
| Qwen3-TTS | 10, with `--lang` | Cloned, or one it makes up |
| VoxCPM2 | Many | Cloned, or described in parentheses before the text |
| ZONOS3 | 43 | Those of its file, or cloned, at any `--speed` and `--loudness` |
| Chatterbox Turbo | English | The one of its file, or cloned |
| Fish S2 Pro | Many | Cloned, or as many as speak in the text |
| Drama 3 | Many | Cloned, or up to 16 it makes up |
| Reverb | 7, with `--lang` | Those of its file, or cloned, at any `--speed` |
| LFM3-Omni | 18, with `--lang` | `female` or `male` |
| Soprano | English | Its own |
| YuE2, MiniMax Music 3 | Songs in many | What they make of the style |
| Hibiki | French that it hears, in English | Its own |

`--voice` takes the name of a voice, and a name the file does not have lists
those it has. It also takes a WAV file of someone speaking, for the models
that clone a voice: ten seconds are plenty. Fish S2 Pro, Drama 3 and Qwen3-TTS
clone it better when `--voice-text` gives the words of the recording, which
Qwen3-TTS takes with a file that has the encoder for them. Reverb cannot do
without them. Clone your own voice, or that of someone who agreed to it. Kokoro,
tiny-voca and ZONOS3 write numbers, money, times and dates out as words. Give the
others words.

Drama 3 and Fish S2 Pro have several people speak in one text, and take
directions in brackets: `"<|speaker:0|> Did you hear? <|speaker:1|> [laughs]
No."` They speak a long text in parts of about 300 bytes, each with earlier
ones in mind, so that it can be as long as it needs to be. Chatterbox Turbo
says a long text in such parts too, each on its own.

Reverb does not speak from beginning to end. It decides the sound of a whole text
in ten passes, the surest parts first, and `--steps 4` leaves six of them. It
speaks German, English, Spanish, French, Italian, Polish and Portuguese, and
takes the one that its voice's name begins with unless `--lang` says otherwise:
`smallm speak Reverb-TTS "Guten Morgen." --voice de_male_standard`. A text of
more than half a minute is spoken in parts of a quarter.

YuE2 and MiniMax Music 3 write songs of up to six minutes, in stereo. Their text
has the style and the words under headings of their own:

```text
[Tags]
English, warm piano pop, expressive female voice, acoustic piano, 88 BPM
[Lyrics]
[Verse]
Neon fades along the lane
Footsteps keep the time of rain
```

`smallm speak YuE2-3B "$(cat song.txt)" -o song.wav --score song.abc` writes the
score first, in ABC notation, and then sings it. `--voice melody` has it write
the melody without chords, and `--voice off` no score. A score of your own goes
at the end of the text, under a line `[ABC]`. A second of song is 25 codes, so
`-n 750` stops after half a minute, and it takes about seven seconds of work on
8 cores of a desktop.

MiniMax Music 3 likes a long and detailed style. A song without a voice has the
line `[instrumental]` for its words. It is a far larger model, made for GPUs: a
second of song is over a minute of work on the same 8 cores. `--steps 10` takes
a third of that and gives a rougher sound, which is enough to hear how a style
works out. `--steps` and `--guidance`, how far the sound is steered toward the
text, are for YuE2 and VoxCPM2 too.

LFM3-Omni also takes part in a conversation: it writes an answer and says it, by
turns of about a second. The question is a text, or a recording of someone who
asks it:

```sh
smallm run LFM3-Omni-2B "Name a famous bridge in San Francisco." --speech answer.wav
smallm run LFM3-Omni-2B --audio question.wav --speech - | mpv -
```

`--session talk` keeps the conversation, so that the next question can go on from
the answer. For another language, ask for it: `-s "Always answer in German."`

Hibiki and Moshi speak while they listen. `--audio` gives them a recording in
place of a text: `smallm speak hibiki-1b --audio talk.wav -o english.wav` prints
the English of someone who speaks French, and says it. Hibiki 1B needs 0.8
seconds for a second of sound on 8 cores of a desktop. A recording may be as
long as it likes, since the model looks back two minutes.

Soprano, which learned from words alone, gets "Dr. Smith paid $2.5 million" as
"doctor smith paid two point five million dollars". Numbers, dates, times,
money, units, web addresses and common abbreviations are written out for it, in
English.

`-o - --stream` writes the sound to standard output while the rest is still
made, so that a player at the other end of a pipe starts early:
`smallm speak ZONOS3-Mini "Hello there." -o - --stream | mpv -`. Fish S2 Pro,
Drama 3, Qwen3-TTS, Pocket TTS, Phonon, VoxCPM2, ZONOS3 and LFM3-Omni come a
third to half a second at a time, Kokoro, Soprano and Chatterbox Turbo a
sentence or so, Reverb a part of a long text, and MiniMax Music 3 a window of the
song. YuE2 needs all of a song for its sound, which comes in pieces close to the
end.

**A server that speaks.** `smallm serve ZONOS3-Mini` says texts at
`/v1/audio/speech` in OpenAI's shape and at `/tts` in llama.cpp's, a WAV file
unless the request asks for bare samples:

```sh
curl http://127.0.0.1:8080/v1/audio/speech -o hello.wav \
  -d '{"input": "Hello there.", "voice": "Cillian_en-Irish_M_1", "speed": 1.2}'
```

A request may give what the options of `smallm speak` give: `voice` a name
(`GET /props` lists those there are), `lang`, `speed`, `loudness`,
`temperature`, `top_k`, `top_p`, `seed`, `n_predict`, `flow_steps` and
`cfg_scale`. A recording to clone comes as base64 in `speaker_ref_b64`, or as
the file `speaker_ref` of a form, with its words in `speaker_ref_text`. The
last one is kept, so that the next request with it does not wait for its
encoder. `"raw_prompt": true` takes the text as the model's template would
write it, such as phonemes for Kokoro. With `"stream_format": "audio"`, or
`"stream": true` at `/tts`, the sound is sent as it is made. ZONOS3's starts
after a quarter of a second on 8 cores of an i7-14700K. `--voice`,
`--voice-text` and `--lang` of `smallm serve` are for requests that do not say.

**Filling gaps in code.** Editors have a model write what is missing at the
cursor. Models of code are trained for that, and have tokens for what is ahead
of a gap and behind it: Qwen2.5-Coder, Granite 4.0 and StarCoder2, for example.
`smallm serve` fills a gap at `/infill`, the endpoint of llama.cpp's server that
llama.vim and other plugins use:

```sh
curl http://127.0.0.1:8080/infill -d '{
  "input_prefix": "def add(a, b):\n", "input_suffix": "\nprint(add(1, 2))\n",
  "n_predict": 32, "samplers": ["top_k", "top_p", "infill"]}'
```

`input_extra` holds other files that may help, and `prompt` how the missing part
begins. The sampling step `infill` ends the answer where the model is no longer
sure of it. `n_indent` ends it where the code is indented less, and
`t_max_predict_ms` after a time. OpenAI's `/v1/completions` and Ollama's
`/api/generate` fill a gap when the request has a `suffix`.

**llama.cpp's own API.** Programs written for llama.cpp's server find its own
endpoints here too, with the same fields and answers: `/completion`, `/infill`,
`/embedding`, `/tokenize`, `/detokenize`, `/apply-template`, `/slots`, `/props`,
`/lora-adapters`, `/health` and `/metrics`. A prompt may be a text, a list of tokens and texts, or
several of either, which are answered at the same time. `n_predict: 0` reads a
prompt ahead of the question. `id_slot` chooses the context, `cache_prompt:
false` reads the prompt anew, `response_fields` picks what comes back,
`return_tokens` adds the tokens, and `post_sampling_probs` gives the odds after
the sampling steps. Those agree with llama.cpp's for every step, which a test
checks.

**Hearing.** A model that hears does it through encoders in a file of their
own, llama.cpp's `mmproj` file. `smallm run Llama-3.2-1B --mmproj
mmproj-ultravox-v0_5-llama-3_2-1b-f16.gguf --audio talk.wav` writes down what
the sound says, and with a prompt answers about it. WAV files of any rate
are read, and raw samples at 24 kHz: 16-bit ones from a `.pcm` file and
floats from a `.f32` one. `smallm serve` with `--mmproj` hears at
`/v1/audio/transcriptions` and in the `input_audio` parts of chats. A model
that learned to write sounds down is asked for it in the words it learned:
LFM2.5-Audio, LFM3-Omni, Qwen3-ASR, VibeVoice-ASR and Cohere Transcribe. A
request may name the `language` and give a `prompt` with names that come up, and
with `stream` the text comes as it is written. On the command line `--language
de` names it.

**Cohere Transcribe 2** knows 14 languages and finds out which one it hears. It
reads up to 35 seconds at once. Longer sounds are cut where they are quietest, as
in Cohere's code, and may be of any length. It writes down all that is said, or
leaves out "um", repetitions and false starts:

```sh
smallm run cohere-transcribe-2.0-nano --audio talk.wav --system "<|clean|><|en|>"
```

**Writing down live.** Voxtral Realtime and LFM3-Audio write while someone
speaks, about a second behind the voice and for as long as it goes on. With
`--audio -` the sound is a WAV file that is still being recorded:

```sh
arecord -q -f S16_LE -r 16000 | smallm run LFM3-Audio-2B --audio -
```

Ctrl+C ends the sound, and the rest of its text is still written. Both models
write down recordings longer than their context in the same way. LFM3-Audio also
answers questions about a sound that fits. Voxtral Realtime only writes down.
Cohere Transcribe takes such a sound too, and writes a piece down after each 30
to 35 seconds.
On 8 cores of an i7-14700K, LFM3-Audio needs a quarter of the time that the
sound lasts ([the numbers](BENCHMARKS.md#speed)).

**Conversations in real time.** `smallm serve` holds them over a WebSocket at
`/v1/realtime`, with the events of OpenAI's Realtime API. The client sends its
sound as it is recorded, as 16-bit samples, says that a turn is over with
`input_audio_buffer.commit`, and asks for an answer with `response.create`:

```json
{"type": "session.update", "session": {"output_modalities": ["audio"],
  "audio": {"input": {"format": {"type": "audio/pcm", "rate": 24000}}}}}
{"type": "input_audio_buffer.append", "audio": "...base64..."}
{"type": "input_audio_buffer.commit"}
{"type": "response.create"}
```

LFM3-Omni answers aloud, with the text of what it says. On 8 cores of an
i7-14700K the first sound comes 0.3 seconds after a question of 3 seconds. Any
other chat model holds a conversation in text, about sounds too if it hears.
Tools, limits and instructions work as in chats, `response.cancel` stops an
answer at once, and a client that says nothing takes no context from others. A
conversation may go on for days: the oldest messages are forgotten once the
context is full.
Hibiki and Moshi speak while they listen: the first sound opens a response, and
every 80 ms heard brings 80 ms of speech until `response.cancel`.

A client can leave the turns to the server, and only send its sound:

```json
{"type": "session.update", "session": {
  "audio": {"input": {"turn_detection": {"type": "server_vad"}}}}}
```

The server tells when someone begins to speak and when they are done
(`input_audio_buffer.speech_started` and `speech_stopped`), and answers after half
a second of silence. Someone who speaks up ends the answer. The client stops
playing it then, and says with `conversation.item.truncate` how much was heard, so
that the conversation goes on from there. `threshold`, `silence_duration_ms`,
`prefix_padding_ms`, `create_response` and `interrupt_response` are those of
OpenAI's API. `semantic_vad` goes by silence here too: 0.5, 0.8 or 1.5 seconds for
a high, medium or low `eagerness`. The server listens for a voice that stands out
from the noise of the room. It does not notice a whisper, and the voices of a
television count as speech. A client that hears its own loudspeaker should set
`interrupt_response` to false.

With `?intent=transcription` every sound is written down instead. Voxtral
Realtime and LFM3-Audio do that while it comes in, with
`conversation.item.input_audio_transcription.delta` events. A commit completes a
part of the transcript, and one with `"final": true` ends the session. Other
models write a sound down after its commit. With `turn_detection` the end of a turn
is a commit. A session with Voxtral Realtime or Cohere Transcribe is of this kind
without being asked.

Sound comes in at 16 kHz unless the client says otherwise. A page of another site
may only connect to a server with an API key, which a browser sends as the
protocol `openai-insecure-api-key.` and the key.

**Seeing.** A model that sees does it through its encoder of images, an
`mmproj` file too, which `smallm pull` fetches with the model and which is
found next to it, or named with `--mmproj`. `smallm run Qwen3-VL-2B --image
photo.jpg "What is in it?"` answers about a PNG or JPEG file, and in a chat
`/image photo.jpg` shows one with the next message. `smallm serve` sees the
images of chats: OpenAI's `image_url` parts as data URLs, and Ollama's
`images`. Images on the web are not fetched. The next question about an image
does not encode it again, as long as its conversation is in one of the server's
contexts. Encoders keep their rows as floats against quantized weights, or as
whole numbers of 16 bits on ARM, where llama.cpp rounds them to 8 bits and loses
some rows of most encoders that way.

An encoder next to a model is found by its name. `mmproj-Qwen3-VL-2B-F16.gguf`
belongs to `Qwen3-VL-2B-Instruct-Q4_K_M.gguf`, whoever made the two files, and
`mmproj-F16.gguf` to any model that reads rows as wide as it makes them. One
that is named after another model is not taken. The program says so where it
needs an encoder, and `--mmproj` names it then.

The blocks of an encoder, most of its work, run on a graphics card through
Vulkan where one has room for them besides the model, and so do large products
around them. `--device` names the card for both, `--mmproj-device` another one
for the encoder, and `--no-mmproj-offload` keeps it on the CPU. That goes for
encoders that are transformers and for the Conformers of LFM2-Audio, D1-Omni,
Nemotron, Granite Speech, Gemma 3n and 4 and Cohere Transcribe. Others have only
their large products there: the encoders of images of Gemma 3n, Mage-VL, LFM3
and, for their first half, DeepSeek-OCR, and those of sounds of LFM3, Muse Spark,
VibeVoice and Voxtral Realtime. Synthesizers run on the CPU.

The model that reads what an encoder makes runs where it would without one.
CogVLM, DeepSeek V4 and models on Apple's GPUs cannot do that yet. With
`--image`, `--audio` or `--mmproj` those run on the CPU, unless `--device` names
a GPU. A server that only finds the encoders next to such a model keeps it on
its GPU and leaves them unused.

**Decisions.** A decision model answers questions about a text with numbers and
writes nothing. `smallm serve` asks one at `/v1/systemone`, as llama.cpp's
server does, and the request is the same for every kind of model. A `noul`
question is one of yes or no, a `choice` has options, and a `score` has levels
from the lowest to the highest:

```sh
curl localhost:8080/v1/systemone -d '{"state": "The parcel has not come.",
  "questions": {
    "angry": {"type": "noul", "instructions": "Is the writer angry?"},
    "team": {"type": "choice", "instructions": "Who should answer?",
             "criteria": {"billing": null, "shipping": "parcels and letters"}}}}'
```

Most of them read images as well, and Clef Omni and D1 Omni sounds too, through
the encoders in their `mmproj` file. They come as data URLs in `images` and
`audio`, or in the messages that the state is made of, eight at most. Granite
Switch also writes text, so its server answers chats and questions.
MiniCPM-OCR-Jev has one question, whether a text says what an image shows. The
text is the state, and the images are the original and a picture of the text.

D1 on LFM3 can be asked more than that:

| Question | Answer |
|---|---|
| A `choice` with `"multiple": true` | Every option that holds |
| `number` with a `range`, and if you like a `step` and a `unit` | The number, and the interval that it is in eight times out of ten |
| `box` | Where a thing is in an image, in shares of its height and width, if it is there |
| `boxes`, with `max` from 1 to 16 | The same for several things |

It reads the state once for up to 16 questions, or as many as `set_size` says.
`score_readout` chooses between the `median`, the `mean` and the likeliest level
(`argmax`). With `abstain_below` at 0.6, an option such as "I don't know" is the
answer unless another one has six tenths of what all others have together. D1
Omni takes questions by voice, with a sound in the place of the `instructions`.

What a request says is read as text. The name of a control token in it, such as
`<|im_end|>`, does not end a message.

**Converting a model.** Most models are published as a folder in the form of Hugging
Face's library, with `.safetensors` files, `config.json` and the vocabulary. `smallm
convert` makes a GGUF file of one:

```sh
smallm convert Qwen3-0.6B                             # writes Qwen3-0.6B/Qwen3-0.6B-BF16.gguf
smallm convert Qwen3-0.6B small.gguf Q4_K_M           # quantized in the same step
smallm convert Qwen3-0.6B --dry-run                   # what the file would have in it
```

It is the file that llama.cpp's `convert_hf_to_gguf.py` writes, to the byte, and it needs
no Python and no PyTorch. Weights go through in pieces, so a small board can do it: on a
Raspberry Pi 5, Qwen3 0.6B takes 2.0 seconds and 94 MB of memory, where the Python script
takes 16.2 seconds and 1.5 GB. As a Q4_K_M it takes 17 seconds.

These families can be converted, and models that were trained further from one of them:

- Llama, SmolLM 1 to 3, Arcee, Apertus, Seed-OSS, StarCoder 2
- Mistral, Mixtral, Ministral 3
- Qwen 1.5, 2, 2.5, 3, 3-Next, 3.5 and 3.6, with and without experts, and Qwen2-VL,
  Qwen2.5-VL and Qwen3-VL
- Gemma 1 to 4 and 3n, Phi 2 to 4, OLMo 1 to 3 and OLMoE, Cohere's Command R and R7B
- gpt-oss, whose 4-bit weights are taken as they are
- GLM-4 to 4.7, Solar Open, Youtu, DeepSeek 1 and 2, and 3 if its weights have 16 bits
- Granite 3 and 4, LFM2 and LFM2.5 with and without experts, LFM3, SmolVLM
- EXAONE 3 to 4, ERNIE 4.5 with and without experts, Hunyuan, MiniCPM 1, 2 and 4
- Nemotron, Nemotron-H and Nemotron 3 with and without experts
- Mamba 1 and 2, Falcon Mamba, Falcon-H1, Bamba
- StableLM, GPT-NeoX such as Pythia, GPT-2

The part of a model that sees or hears is left out. A vocabulary that nobody has a name
for is recognized by the expressions in its `tokenizer.json`, and `--pre` names its kind
where that is not enough.

A LoRA adapter as Hugging Face's PEFT library writes it is a folder with
`adapter_config.json` and `adapter_model.safetensors`. `--lora` takes it as it is, and
`smallm convert` makes a file of it, which is read in place and may have fewer bits:

```sh
smallm run Qwen3-0.6B-Q8_0 --lora my-adapter
smallm convert my-adapter q8_0 --base Qwen3-0.6B-Q8_0.gguf
```

`--base` is the model that it was trained for: a GGUF file of it, or a folder with its
`config.json`. The new file is the one that llama.cpp's `convert_lora_to_gguf.py` writes, with
one difference: strengths that are set by the root of the rank (`use_rslora`) or for single
matrices (`alpha_pattern`) count here. Adapters are made for all of the families above,
but not of matrices that a GGUF file joins into one, as in Qwen3.5's gated delta nets.
Those with DoRA, or with tokens of their own, have to be merged into the model first.

**Making a model smaller.** `smallm quantize` writes a model with fewer bits for
each weight, from one with 16 or 32:

```sh
smallm quantize model-F16.gguf Q4_K_M                 # writes model-Q4_K_M.gguf
smallm quantize model-F16.gguf small.gguf IQ2_M --imatrix model.imatrix
smallm quantize model-F16.gguf Q4_K_M --dry-run       # what every tensor would get
```

It knows the 36 types of llama.cpp's `llama-quantize` and takes the same options in the
same order. The files are the same too, to the byte, as those that `llama-quantize`
writes on an x86 PC. Any computer will do for it: weights are read, packed and written
in pieces, which takes 5 to 24 MB of memory for a model of any size. A model in several
files becomes one, or as many again with `--keep-split`. `smallm quantize --help` has the
rest: types for single tensors by their names, layers to leave out, and metadata to
change.

An importance matrix says how much each column of the weights matters. The bits go
where they count then, and the types below 3 bits need one. `smallm imatrix` makes it. It
runs the model over a text and adds up what each matrix is multiplied with:

```sh
smallm imatrix model-F16.gguf -f text.txt             # writes model-F16.imatrix
smallm quantize model-F16.gguf IQ4_XS --imatrix model-F16.imatrix
```

The text should be like what the model is for. Those of llama.cpp's `llama-imatrix`
work as well, and `llama-quantize` reads these.

**Measuring a model.** `smallm perplexity <model> -f text.txt` says how well a
model predicts a text. What quantizing cost it shows in the KL divergence, for
which the unquantized model leaves its probabilities in a file:

```sh
smallm perplexity model-f16.gguf -f text.txt --chunks 20 --save-logits model.logits
smallm perplexity model-q4_k_m.gguf --kl-divergence model.logits
```

`--hellaswag`, `--winogrande` and `--multiple-choice` take a file of questions
instead and say how many a model gets right. Those files, the questions picked
with `--tasks 100` and the files of probabilities are the same as llama.cpp's.
Questions of one's own are lines of JSON:
`{"question": "Which is blue?", "choices": ["Snow", "The sky"], "answer": 1}`.

**Settings.** Every setting has a line in one file, `smallm.conf`, named like
its command-line option. `smallm config` shows the settings in effect and
where the file is, and writes it with the defaults the first time.
`smallm config --reset` puts the defaults back. An option on the command
line wins over the file.

## Context

The context window has no built-in limit. The key/value cache is allocated
in 256-token chunks as the context fills, so a large window allocates
nothing up front. It keeps 16-bit floats. `--cache-type q8` takes 56 percent of
that memory and `--cache-type q4` 29 percent when the context is long, both at a
small cost in accuracy that [ARCHITECTURE.md](ARCHITECTURE.md) measures. They
write faster too, since attention has less to read. Graphics cards take `f16` and, through
Vulkan, `q8` and `q4`.

```sh
smallm run model.gguf --ctx 262144
```

Tested end to end at 262,144 tokens. The practical limit is memory, 32 KB
per token for Llama 3.2 1B. Output quality degrades past the model's
training length. The default window is the model's training length, capped
at 4,096 tokens.

When the window is full, `--overflow` (or the `overflow` setting) decides:

| Choice | Does |
|---|---|
| `middle` (default) | Keeps the start, the system prompt and the first question, and drops the oldest tokens after it |
| `slide` | Drops the oldest tokens and slides forward |
| `stop` | Ends the answer |

Kept tokens are not evaluated again. Their cached keys are rotated to their
new positions, which takes milliseconds.

A prompt stays whole as long as it leaves room for its answer: as many tokens as the
request allows, and 256 are enough (a quarter of a context of less than 1,024). Only a
longer one loses its oldest tokens before it is read.

## Threads

Prompts are read on every core. Tokens are generated on the fast ones, and on
fewer of those where that is faster: a token waits for memory, which two cores of a
small board keep busy. Steps are timed in other ways now and then, with fewer threads
or with smaller pieces of the weights for each, and the fastest way stays. The
answers are the same to the bit. Where the first guess was right already, the search
costs about 2 percent of the first 64 tokens and nothing to speak of after them. A
Raspberry Pi 5 settles on two or three of its four cores with most models, and
generates 4 to 10 percent faster than on all of them.

`--threads N` keeps the number for generating at N, and `--threads-batch N` the one
for prompts. `smallm bench` shows what was found, as in `2 of 4 threads`.

## Coming from llama.cpp or Ollama

A command that was written for `llama-server` or `llama-cli` works with
`smallm serve` or `smallm run` in its place:

```sh
smallm serve -hf ggml-org/gemma-3-1b-it-GGUF -c 8192 -ngl 99 -fa on --jinja -a gemma
```

Options that both have take llama.cpp's names as well as ours, the short ones
too, and values such as `q8_0` for the cache or `-1` for no limit. `-c 0` is as
much context as the model was trained with. What asks for something that SmaLLM
does anyway is taken, such as `--jinja` or `--metrics`. What only has to do with
how llama.cpp works, such as `--no-mmap` or `--cache-reuse`, is taken too, and a
line says that it does nothing here. Every other option is an error, so none is
left out in silence. A letter that means something here keeps its meaning: `-s`
is the system message of `smallm run`, and the seed for `smallm serve`.
`smallm serve` also reads the variables of `llama-server`, such as
`LLAMA_ARG_CTX_SIZE` and `LLAMA_API_KEY`. The command line goes before them.

`hf.co/user/name:quantization` in the place of a model is one on Hugging Face, as
for `ollama run`, and `-hf user/name:quantization` is the same. It is downloaded the
first time. After that nothing is asked of the network. A token in `HF_TOKEN` opens
your private repositories, and models whose terms you have accepted. `HF_ENDPOINT` names
another place to ask, such as a mirror, which then gets the token too.

Ollama's own command line program works with `smallm serve` too. It lists, downloads,
copies and deletes models there, and chats with them:

```sh
OLLAMA_HOST=localhost:8080 ollama run hf.co/ggml-org/gemma-3-1b-it-GGUF
```

**Modelfiles.** One makes a model of another, with a system message, settings, the
example of a conversation or LoRA adapters of its own. The file `mario.modelfile` in the
folder of the models (`smallm list` names it) is a model `mario`:

```sh
cat > ~/.local/share/smallm/models/mario.modelfile <<'END'
FROM gemma-3-1b-it-Q4_K_M
PARAMETER temperature 1
PARAMETER num_ctx 4096
SYSTEM """You are Mario from Super Mario Bros. Answer as Mario."""
END
smallm run mario "Who are you?"
```

`FROM` names a model that is here, a file, or a place such as `hf.co/user/name`.
`PARAMETER`, `SYSTEM`, `MESSAGE`, `ADAPTER`, `TEMPLATE` and `LICENSE` are as in Ollama.
`smallm run`, `serve` and `batch` do what the file says, unless an option or a request
says something else. It uses the weights of the other model and takes no space of its
own, so that model cannot be deleted before it. A Modelfile with the name of a model that
has weights holds the settings of that one. A `TEMPLATE` has to be in Jinja, the language
of the templates in GGUF files. One in Ollama's own language is left out with a note, and
the chat format of the model is used.

`ollama create` makes such models on a server as well, of a model that is there or of a
GGUF file that it sends:

```sh
OLLAMA_HOST=localhost:8080 ollama create mario -f mario.modelfile
curl localhost:8080/api/create -d '{"model": "luigi", "from": "mario", "system": "You are Luigi."}'
```

A request to `/api/create` may also be about the `.safetensors` files of a model or an
adapter, which the server converts. With a `quantize` such as `q4_K_M` in the request the
weights get fewer bits.

## Serving

Requests that come at the same time run together, four by default
(`--parallel`). Their tokens share one pass over the weights: four answers at
once from Llama 3.2 1B come at 132 tokens per second together, where one
comes at 41 (i7-14700K, 8 threads). What conversations begin with, such as the
same instructions, is read once and is in memory once.
`smallm serve a.gguf b.gguf` serves both models, loaded when a request wants
them. Clients made for Anthropic's and Ollama's APIs work too.

**Keys.** With `--api-key`, or a file of keys (`--api-key-file`), a request needs one of
them, as a bearer token or in the header `x-api-key`. One without is refused before its
body is read. `/health` needs no key, as in llama.cpp, so whoever watches the server does
not have to know one.

**Downloading over the network.** `smallm serve` without a model serves all that are
downloaded, and also those that come while it runs. A client may ask for one, as with
Ollama, and is told how far the download is:

```sh
curl localhost:8080/api/pull -d '{"model": "hf.co/ggml-org/gemma-3-1b-it-GGUF"}'
curl localhost:8080/api/copy -d '{"source": "gemma-3-1b-it-Q4_K_M", "destination": "gemma"}'
curl -X DELETE localhost:8080/api/delete -d '{"model": "gemma-3-1b-it-Q4_K_M"}'
```

Models come from Hugging Face, and their SHA-256 is checked. A download goes on after the
connection was lost, and one that was broken off goes on where it was. The model answers to the name that it was asked for by, and to that
of its file. A copy shares its space on the drive with the original. `/api/create` makes a
model of another one, or of files that the client sends (`/api/blobs`). Only programs on the
same machine may do all this, or those that have the key of `--api-key`. With `--manage`
everyone may, which a server in a container needs, since its clients come from outside.
`--models-dir` names another folder of models. One may have a folder to itself in there,
as llama.cpp's server wants it for a model with encoders or in several files, and has its
name then.

**llama.cpp's requests for models.** A program made for a `llama-server` of several models
works too. It loads and unloads them itself, has one downloaded while it does something
else, and listens to what becomes of them:

```sh
curl localhost:8080/models/load -d '{"model": "gemma-3-1b-it-Q4_K_M"}'
curl localhost:8080/models/unload -d '{"model": "gemma-3-1b-it-Q4_K_M"}'
curl localhost:8080/models -d '{"model": "ggml-org/gemma-3-1b-it-GGUF:Q8_0"}'
curl -X DELETE 'localhost:8080/models?model=ggml-org/gemma-3-1b-it-GGUF:Q8_0'
curl localhost:8080/models/sse
```

`GET /models` says how each model is: loaded, loading, unloaded, downloading or incomplete.
Unloading a model that is still coming stops its download, and asking for it again goes on
with it. With `--no-models-autoload`, or `?autoload=false` in a request, a model is only
loaded by `/models/load`.

**Options for each model.** The file of `--models-preset` has a section for each, with
options as on the command line, without their dashes. It is `llama-server`'s file:

```ini
; for all models
[*]
ctx-size = 8192

; for one that is here
[gemma-3-1b-it-Q4_K_M]
temp = 0.7

; a name for another one
[coder]
model = /models/Qwen3-Coder-30B-A3B-Q4_K_M.gguf
alias = code, big
load-on-startup = true
```

A section may also be called like the place of a model, such as
`ggml-org/gemma-3-1b-it-GGUF:Q8_0`, and name its model with `hf-repo`. The command line
goes before a section, and that before `[*]`. `GET /models?reload=1` has the file read
again.

**Models that nobody uses.** A model stays loaded until another one takes its place. That
happens when there are as many as `--models-max` says (2), and when the memory has no room
for one more. The one that nobody has used for longest goes first, and one that answers a
request stays. `--models-memory-margin` says how many megabytes are to stay free, in memory
or on the graphics card (256). Given alone it takes the place of the number, so that as many
stay loaded as there is room for, and 0 turns it off. Free memory is known on Linux,
Android, Windows, macOS and FreeBSD, and that of a card where its driver tells it.

With `--unload-after 10m` a model also goes when nobody has used it for ten minutes, and the
next request loads it again. That frees its contexts, and all it has on a GPU. A request of
Ollama's API may give its own model another time (`keep_alive`), and one without a prompt
only loads the model, or unloads it with a time of 0.

**Ollama's requests.** `/api/chat`, `/api/generate` and `/api/embed` take the fields that
Ollama has. An answer of `/api/generate` ends with the tokens of the conversation so far,
its `context`. A request that has them goes on from there:

```sh
curl localhost:8080/api/generate -d '{"prompt": "And in winter?", "context": [1, 4093, 198]}'
```

A conversation that is too long for the context loses its oldest messages, and an answer
goes on when the context is full. With `"truncate": false` such a request is refused, and
with `"shift": false` the answer ends there. `logprobs` and `top_logprobs` say how likely
each token was. `/api/embed` cuts a text that is longer than those the model was trained
with, but for what the model wants after a text, and `dimensions` shortens the vectors.
`/api/show` has all that a model's file says of it, and with `"verbose": true` its
vocabulary and the list of its tensors. A `template` in a request is not used. The model's
own is.

**The same answer every time.** A prompt that is read in one go leaves other last digits
in the cache than one of which a few tokens are read, or written, at a time. So a request
whose prompt is partly in the cache may be answered in other words than one that is read
whole, even at temperature 0. With `smallm serve --repeatable`, or `"repeatable": true`
in a request, the same request gets the same answer every time, down to the odds of its
tokens, whatever was asked before it. It still starts from the cache, as far as that was
read in whole batches: a long system prompt was, and the model's own answers were not, so
a conversation reads those again. The seed is 0 unless one is given. This holds for the
same model file, options and kind of processor. `smallm batch` works like that by itself.
A graphics card reads long prompts a little slower then, always in batches of 512 tokens.

**OpenAI's Responses API.** `/v1/responses` takes a conversation as a list of
items: messages, reasoning, calls of tools and what those gave. Coding agents and
other clients that speak only this API run on local models with it. An answer
comes whole or as a stream of events. What the model thought is an item too, which
can go back with the next request, and then the context goes on from there.
`text.format` holds an answer to a JSON schema, `reasoning.effort` says how much to
think, and `/v1/responses/input_tokens` counts the tokens of a request. Nothing is
stored, so a request has to bring the whole conversation, and
`previous_response_id` and stored files are refused with a message. Tools that run
on OpenAI's own servers are left out.

## Long jobs

`smallm batch` answers a file of requests into a file of results. A line of it is
one of OpenAI's batch files, or the body of a request alone:

```sh
cat > requests.jsonl <<'END'
{"custom_id": "a", "method": "POST", "url": "/v1/chat/completions", "body": {"messages": [{"role": "user", "content": "Name a color."}]}}
{"messages": [{"role": "user", "content": "Name a planet."}], "max_tokens": 50}
END
smallm batch SmolLM2-135M requests.jsonl results.jsonl
```

The results come a line each, in the order of the requests. Chats, plain
completions, responses, embeddings, rankings and decisions may be mixed as far as
the model does them. A request that cannot be answered gets an error for its
result, and the job goes on. More requests may be added at the end of the file
later, and then the same command answers those.

**It goes on after a break.** The job may be stopped, killed or lose its power at
any time. The same command goes on where it was, in the middle of an answer too.
The results are those of a job that ran through, to the byte, except for the time
it began, which every result has. `SOURCE_DATE_EPOCH` sets that. Every
`--save-every` seconds (5) the new tokens and results are brought to the drive, a
few kilobytes, so a power cut takes back no more than that. SIGTERM and Ctrl+C
save what there is and end the program within milliseconds, plus what the drive
takes.

**Not even a prompt has to be read in one go.** Where the power lasts for less time
than that takes, tokens alone would not help. So once a request was broken off, the
next run keeps its context on the drive as well, in `results.jsonl.context-N`, and
the one after that goes on from there. That is a file of up to twice the size that
the context has in memory, and only what is new is added to it. It goes away with
the result. A job that is never broken off writes none. The power has to last for as
long as it takes to load the model, to encode the images and sounds of the prompt and
to read one batch of it, which is 512 tokens unless `--batch` says less.
`--context-space 500` keeps the files below 500 MB in all, and with 0 there are none.

**A damaged result does not stay.** Each result has a checksum from the moment
it is made, and `results.jsonl.journal` keeps it until the job is done. All
results are held against theirs when a job goes on, and once more before it ends.
So a bit that flips in memory or on the drive during a job of hours is found, and
only the result that it is in is made again. With `--sum results.sum` the program
says in the end what the results have to be: their CRC-32 and size as they were
made, not as they are read back. While they are still that, `cksum -a crc32b
results.jsonl` prints the same line. If they are not, the same command makes them
again.

An answer depends on its request, the model and the settings, and on nothing
else: a request without a `seed` gets one made from these. So the number of
threads and of requests at once may be another one each time. Another device, or
another kind of processor, may go on with the job as well. Its sums end in other
digits, so a new answer may turn out differently there. With another model or
other settings the program refuses to go on, since the results would be a mix. It
says what is different, for example "--temp was 0.3 and is not set".

Settings come from the settings file as well (`smallm config`), and the program says
which of them it took from there. A service that runs without a home folder has no such
file, so the same command may be another job there. `SMALLM_CONFIG=/etc/smallm.conf`
names one for both, and with `/dev/null` there is none. What is set to its default
counts as not set.

A request that ends the program each time, for want of memory say, would keep a
job from ever being done. After `--tries` runs in a row (3) that ended before it
got anywhere it is given an error, and the job goes on. Where the power goes often,
more tries are better.

The status that the program ends with says what to do next:

| Status | Meaning |
|---|---|
| 0 | Every request has its result |
| 1 | It cannot work like this: a wrong option, a missing file, the results of another job |
| 75 | It failed and may work the next time: a full drive, for example, a bit that has flipped, or nothing that moved for as long as `--stall-limit` says |
| 129, 130, 143 | It was stopped by SIGHUP, Ctrl+C or SIGTERM, with everything saved |
| Any other, or a signal | A crash. The same command goes on |

## Under a watcher

A program that hangs looks like one that takes long: it is there, and no answer
comes. `smallm serve` and `smallm batch` tell whoever watches them which it is:
systemd, the health check of a container, or a program of your own.

**A count moves while anything is computed**, also within one token, while a long
prompt is read, and with each piece of a model that arrives from a slow drive. It
stands still as soon as a request gets nowhere, even if others go on, or when the
drive has died. `/health` shows it, and answers at any time:

```json
{"status": "ok", "phase": "writing", "count": 48213, "step": 17, "still": 0}
```

| Field | Meaning |
|---|---|
| `phase` | `loading`, `prompt`, `writing`, `waiting` for a client that reads slowly, or `idle` |
| `count` | Looked at once a second. In `waiting` and `idle` it may stand still, and all is well |
| `step` | Requests that are done, or the results of a job |
| `still` | For how many seconds a request has not moved although it was its turn |

After 60 seconds without progress the answer is 503 with the status `stuck`. That
comes at once when a thread of the engine or the GPU is lost, since nothing works
after that. `/metrics` has the same numbers. `/slots` shows how far each request
is: the tokens of its prompt that are read, and those it has written.

**With `--stall-limit SECONDS` the program ends by itself** when nothing has moved
for that long, with status 75. Status 1 means that it cannot work like this,
because of a wrong option or a missing file, so there is no use in starting it
again.

**systemd** restarts a server that hangs, or that ended, with a unit like this:

```ini
[Service]
Type=notify
ExecStart=/usr/local/bin/smallm serve /srv/models/model.gguf
WatchdogSec=30
Restart=always
RestartPreventExitStatus=1
```

For a job it is `smallm batch` and `Restart=on-failure`. The server counts as
started once the model is loaded, however long that takes while it goes on.

**Any other program can watch the same way.** It makes a datagram socket and gives
its path in `NOTIFY_SOCKET`, or a name after `@` for one without a file. Once a
second, or four times within `WATCHDOG_USEC` if that is shorter, a message of a
few lines comes:

```
WATCHDOG=1
X_COUNT=48213
X_PHASE=writing
X_STEP=17
```

`WATCHDOG=1` is only there while all is well. `READY=1` comes once the model is
loaded, `STOPPING=1` when a job was asked to stop, and `STATUS=` has a line for
people whenever that changes.

**The load may be lowered while it computes**, for a supply that gets weak or a
board that gets hot. On Linux and Android no more threads take part than there are
cores for them. So it is enough to take cores away, or to switch some off:

```sh
taskset -apc 0-1 PID                                   # two cores for a program
echo 0 | sudo tee /sys/devices/system/cpu/cpu3/online  # one less for all
```

The answers stay the same to the bit, and the threads come back with the cores. In
programs of your own `smallm::threads::limit` does it on every system, and
`smallm_limit_threads` in C.

## Memory that flips a bit

Memory without error correction (ECC) changes a bit now and then. Radiation does
it, and so does a weak supply. The model is most of what is in memory, and with a
wrong weight it still writes fluent text. The damaged page belongs to the file cache
of the system, so the next program gets it as well. This finds it:

```sh
smallm batch model.gguf requests.jsonl results.jsonl --check-weights model.sum
smallm serve model.gguf --check-weights model.sum
```

`model.sum` has the checksums of the model's files, as `cksum -a crc32b` prints
them. If it is not there, the first run makes it, from what is on the drive. A name
in it without a folder is looked for where the program runs, and then next to
`model.sum`.

- **At each start** the files are held against it, before anything is read from
  them. One that does not fit is read from the drive again.
- **A job** checks the model before it saves, but spends no more than 2 percent of
  the time on that. Only what was made before a check counts. The rest is made
  again if a bit has flipped, or if the job is broken off.
- **A server** checks it once a minute.

When a bit has flipped, the program ends with status 75, and the next start puts it
right. A check of 1.1 GB takes 40 milliseconds on four efficiency cores of an
i7-14700K.

This is for models on the CPU. What a graphics card has in its own memory is not
checked, and neither are contexts and LoRA adapters. Only Linux and Android can drop
a damaged page. On other systems the bit is noticed too, but the computer has to be
started again to be rid of it.
