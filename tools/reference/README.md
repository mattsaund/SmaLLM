# Reference results from llama.cpp

SmaLLM is tested against llama.cpp. The files here produce the reference
side of that comparison.

| File | Role |
|---|---|
| `ref.c` | A small program on the llama.cpp library: tokens, greedy generation, raw logits and memory. |
| `speed.py` | Compares the speed of SmaLLM, llama.cpp and Ollama. |
| `golden.sh` | Runs `ref` over a table of models and writes `tests/golden/*.golden`. |
| `own_tokens.py` | Writes the token lines of a golden file with the model's own tokenizer, where llama.cpp departs from it. |
| `quant.c` | Quantizes test rows with ggml and expands them again, for `tests/golden/quant`. |
| `encode.c` | Packs test rows into the blocks of every format with ggml, with and without an importance matrix, for `tests/golden/encode.bin`. |
| `stbi.c` | Decodes images with llama.cpp's `stb_image`, for `tests/golden/images`. |
| `jinja.py` | Renders chat templates with Python's jinja2. |
| `tiny.py` | Writes tiny random models of many architectures, and compares the engines on them. |
| `hf.py` | Compares SmaLLM with Hugging Face's transformers on the architectures llama.cpp cannot run (GPT-J). |
| `tts.cpp` | The OuteTTS side of llama.cpp's former `tts` tool: prompts, greedy codes and waves. |
| `media.c` | Images and sounds through llama.cpp's encoders (libmtmd): their rows, the logits after a prompt with them, and greedy answers about them. |
| `live.c` | What Voxtral Realtime and LFM3-Audio write while they listen (libmtmd's streams of audio), for `tests/golden/live`. |
| `gen.c` | The sound that the synthesizers of `mmproj` files make (libmtmd's generation of audio): one step, or the whole loop of `llama-tts` with the most likely tokens. |
| `prompt.cpp` | The prompts that speech models' "tts" templates write, rendered by llama.cpp's own Jinja engine, for `tests/golden/tts`. |
| `to_f32.py` | Copies a GGUF file with every tensor as 32-bit floats, so that llama.cpp computes an encoder in floats, as SmaLLM does. |
| `sampling.py` | Asks llama.cpp's server how likely each token is after its sampling steps, for `tests/golden/sampling.json`. |
| `decide.py` | Asks llama.cpp's server what decision models answer about texts, images and sounds, for `tests/golden/decide.json`. |
| `embed.py` | Asks llama.cpp's server for the vectors of a few texts and the scores of documents, for `tests/golden/embed.json`. |
| `standard.patch` | llama.cpp's encoders, and a few language models' reading of images, as the models were trained and their own code runs them, where llama.cpp departs (the section below lists them). Also the tanh GELU in single precision, fixes to the converter for CogVLM2, SenseNova and Gemma 3n, and strings counted in characters in the Jinja engine, and the characters of a text composed for the models that compose them. |

The golden files are checked in, so running the tests needs none of this.
Use it to add a model to the tests, to refresh the results after llama.cpp
changes, or to measure llama.cpp on your own machine.

## Build the harness

`ref.c` needs a llama.cpp build with loadable backends. One CPU backend is
then loaded by name, so the comparison is CPU against CPU even on a machine
with a GPU.

```sh
git clone https://github.com/ggml-org/llama.cpp
cmake -S llama.cpp -B llama.cpp/build -DBUILD_SHARED_LIBS=ON -DGGML_BACKEND_DL=ON
cmake --build llama.cpp/build --config Release -j

cc -O2 tools/reference/ref.c -o ref \
    -Illama.cpp/include -Illama.cpp/ggml/include \
    -Lllama.cpp/build/bin -lllama -lggml -lggml-base

export LD_LIBRARY_PATH=llama.cpp/build/bin
export REF_CPU_BACKEND=llama.cpp/build/bin/libggml-cpu.so
```

## Write the golden files

```sh
tools/reference/golden.sh ./ref ~/models
```

The table at the end of `golden.sh` names each model file, its prompt and
the number of tokens to generate. Models that are not in the folder are
skipped, and their golden files stay as they are.

Each golden file records, for one model:

- The tokens of `tests/golden/texts/mixed.txt`, with control tokens read as
  text and again read as control tokens.
- The tokens of a prompt from `tests/golden/prompts`.
- The tokens llama.cpp generates after it with greedy sampling.

`tests/golden.rs` replays the same inputs through SmaLLM.

## Write the weight format vectors

`tests/quant.rs` checks that SmaLLM expands the blocks of every quantized
format to the same floats as ggml, bit for bit. Only the sign of a zero
may differ. Its vectors in `tests/golden/quant` come from `quant.c`, which
needs only ggml's base library:

```sh
cc -O2 tools/reference/quant.c -o quant -Illama.cpp/ggml/include \
    -Lllama.cpp/build/bin -lggml-base -lm
LD_LIBRARY_PATH=llama.cpp/build/bin ./quant tests/golden/quant
```

For each format it quantizes the same pseudo-random rows with
`ggml_quantize_chunk` and expands the blocks with the format's `to_float`.
A file holds the element count, the blocks and ggml's floats. The rows are
the same on every run, so the files only change when ggml does. To check
another format, add it to `TYPES` in `quant.c` and to `FORMATS` in
`tests/quant.rs`.

`smallm quantize` packs weights as ggml does, to the bit. `encode.c` writes the
blocks for that, from rows that lead into every branch of the searches:

```sh
cc -O2 -ffp-contract=off -Illama.cpp/ggml/include -Illama.cpp/ggml/src \
    tools/reference/encode.c llama.cpp/ggml/src/ggml-quants.c llama.cpp/ggml/src/ggml.c \
    stub.c -o encode -lm
./encode tests/golden/encode.bin
```

`-ffp-contract=off` matters on ARM. A compiler multiplies and adds in one step there,
which rounds once in place of twice, and some blocks come out otherwise than on a PC.
`stub.c` has the few functions of ggml's backends that are never called:
`ggml_critical_section_start` and `_end`, `ggml_backend_tensor_memset`,
`ggml_backend_tensor_set` and `ggml_backend_buffer_get_usage`. With a number of rows
and a seed after the name of the file it writes a longer one, which
`SMALLM_TEST_ENCODE=FILE cargo test --lib blocks_are_those_of_ggml` checks.

Whole files are compared with those of `llama-quantize` by checksums in
`tests/golden/quantize.txt`. `src/quantize/tests.rs` says how to write them.

The grids that the IQ formats look weights up in come from ggml's source
as well. `tools/gen_iq_tables.py` writes them to `src/tensor/iq_tables.rs`:

```sh
python3 tools/gen_iq_tables.py llama.cpp > src/tensor/iq_tables.rs
```

## Write the image hashes

`tests/images.rs` checks that SmaLLM decodes PNG and JPEG files to exactly
the pixels that llama.cpp's `stb_image` makes of them. `stbi.c` prints each
file's size and a hash of those pixels. It needs `stb_image.h` from
llama.cpp's `vendor/stb`:

```sh
cc -O2 tools/reference/stbi.c -o stbi -Illama.cpp/vendor/stb -lm
cd tests/golden/images && ../../../stbi *.jpg *.png > stbi.txt
```

The files are small crops of llama.cpp's `tools/mtmd/test-1.jpeg`, written
by ImageMagick and libjpeg-turbo's `cjpeg`, and each progressive JPEG has a
baseline twin from `jpegtran -copy none`, which holds the same frequencies.
`stbi --raw file > pixels.rgb` writes the pixels themselves, for finding
where two decoders differ.

## Compare chat templates

`jinja.py` runs every template in a folder on a few conversations with
Python's jinja2, and a test runs the same with SmaLLM's interpreter. It needs
the `jinja2` package and the folder of templates, such as llama.cpp's:

```sh
python3 tools/reference/jinja.py llama.cpp/models/templates cases.json
SMALLM_JINJA_CASES=cases.json \
    cargo test --release -p smallm-text compare_with_jinja2 -- --ignored --nocapture
```

Of b13642's 1,144 cases, 952 come out the same and 170 are refused by both.
The others are templates that jinja2 refuses and SmaLLM runs, for a loop over
`None` or `list.append`, and one that relies on HTML escaping.

## Compare the templates of speech models

Some speech models carry a "tts" template beside their chat template, which
llama.cpp renders before the model speaks: it spells out numbers and turns
English into phonemes, with functions that chat templates do not have
(`common/chat-tts-norm.cpp`). `prompt.cpp` renders such a template for a list
of texts with llama.cpp's own Jinja engine, the dictionaries in the model's
file and the letter-to-sound model of its mmproj file, if it is given one.
It is built from the engine's sources rather than its library, so that the
engine of a tree with `standard.patch` (see below) is the one that runs:

```sh
c++ -O2 -std=c++17 tools/reference/prompt.cpp llama.cpp/common/jinja/*.cpp \
    llama.cpp/common/chat-tts-norm.cpp llama.cpp/common/json.cpp \
    llama.cpp/common/unicode.cpp -o prompt -Illama.cpp/common -Illama.cpp/include \
    -Illama.cpp/ggml/include -Illama.cpp/tools/mtmd -Illama.cpp/vendor \
    -Lllama.cpp/build/bin -lmtmd -lllama -lggml -lggml-base
./prompt Kokoro-82M-F32.gguf - cases.txt prompts.txt
./prompt MiniMaxAI-MiniMax-Music3-tts.jinja - cases.txt prompts.txt
```

Each line of the cases is a language, a tab, a voice, a tab and a text, and
the program writes a line for each: `=` and the prompt, or `!` and an error.
A newline in a text is `\n`. A template file may take the place of the model.
`tests/golden/tts` holds cases and prompts for Kokoro, tiny-voca, ZONOS3 and
MiniMax Music 3: texts with numbers, money, dates, abbreviations, symbols,
accents, other scripts, emoji and nothing at all, a few hundred for each. YuE2
has a few songs, with and without a score.
SmaLLM writes every one of them as the patched llama.cpp does, and
`tests/compare.rs` compares any other list (`SMALLM_COMPARE_TTS`).

## Compare speed

`speed.py` runs the engines in turns, keeps the best run of each, and prints
a table. llama.cpp is its release for the platform, measured with its own
`llama-bench`. Ollama needs a server that runs on the CPU only.

```sh
python3 tools/reference/speed.py --smallm target/release/smallm \
    --llama llama-b12858 --tuned --ollama 127.0.0.1:11434 -t 8 model.gguf
```

Three things make a comparison fair, and earlier ones here got them wrong:

- **The same depth.** `smallm bench` and Ollama generate after the prompt.
  `llama-bench` generates from an empty context unless `-d` says otherwise,
  which made Qwen3 0.6B look 11 percent faster than it is after 256 tokens.
- **The engine's own program.** A program on llama.cpp's library that did not
  set up threads as `llama-bench` does measured its generation 2 to 8 percent
  too slow, and its prompts up to 38 percent on small models.
- **Its best setting as well.** llama.cpp's release uses OpenMP, whose
  threads go to sleep between steps. With `OMP_WAIT_POLICY=active`,
  `OMP_PROC_BIND=true` and `OMP_PLACES=cores` they spin and stay on their
  cores, and llama.cpp generates 4 to 45 percent faster on the i7-14700K.
  `--tuned` measures that too. The tables say which is which.

A busy machine only ever makes a run slower, so the best run is the honest
one.

## Compare architectures

Many architectures only exist as models too large to test with. `tiny.py`
writes a random model of a few hundred kilobytes for each, runs both engines
on it and prints how far apart their logits are. It needs no packages.

```sh
python3 tools/reference/tiny.py tiny --ref ./ref            # every entry
python3 tools/reference/tiny.py tiny --ref ./ref glm4 falcon
```

The weights are 32-bit floats, so the engines should agree to about four
digits. The last column is llama.cpp against SmaLLM in exact float math with
a 32-bit cache, which shows what llama.cpp's 16-bit cache rounds away.

What llama.cpp gained after b12870 needs a newer one. The entries for `aion`,
`bienenelfe1` and the names with `folded` were compared with b13642, whose
official build works too: `ref.c` compiled against the headers of its source and
linked with the libraries of the release. `quant.c` needs that version as well,
for PTQ1_0.

llama.cpp names GPT-J but cannot run it. `hf.py` writes the same kind of
random model and compares SmaLLM with Hugging Face's transformers on it.
Unlike the rest of this folder it needs packages, in a venv of their own:

```sh
python3 -m venv venv && venv/bin/pip install torch transformers
venv/bin/python tools/reference/hf.py hf
```

## Compare accuracy

`ref ids` and `ref logits` write the raw logits llama.cpp computes. Set
`SMALLM_KERNELS=exact` to make SmaLLM compute without rounding activations
to 8 bits. The distance from each engine to that exact result is the error
its integer arithmetic adds. [docs/ARCHITECTURE.md](../../docs/ARCHITECTURE.md)
has the numbers.

## Compare speech

llama.cpp's `tts` tool spoke with OuteTTS and the WavTokenizer vocoder until
August 2026, when it moved to other models through libmtmd. `tts.cpp` is its
OuteTTS part on today's library: the cleaning of the text, the prompt of the
default speaker and the spectral functions are copied from the tool's last
version (commit 67b2b7f), and the choice of each token is greedy. It is
built like `ref.c`, with a C++ compiler and `-std=c++17 -pthread`.

```sh
./tts gen OuteTTS-0.2-500M-Q8_0.gguf WavTokenizer-Large-75-F16.gguf text.txt out.wav
./tts wave WavTokenizer-Large-75-F16.gguf codes.txt out.wav
```

The first prints the prompt and the greedy tokens as the `context` and
`greedy` lines of a golden file, and writes the wave of their codes. The
second writes the wave of the codes in a file, without the quiet start.
`tests/golden/speech` holds both for one text, and 48 of its codes.

## Where llama.cpp departs from the models

`standard.patch` changes llama.cpp where it differs from how the models
were trained and how their own code runs them, and SmaLLM's encoders of
those models are compared with a build that has it. The changes of 0.8.0
come first below, then those of 0.8.1. In the LLaVA graph, CLIP's class row goes
first, at the first position, as CLIP has it. llama.cpp puts it after the
patches, so each patch takes its neighbor's learned position and the class
row takes the place of the first patch. And all the blocks of such a file
run: llama.cpp's converter already left out CLIP's last layer, and llama.cpp
runs one block fewer still, which reads the layer before the one LLaVA was
trained on (LLaVA, BakLLaVA, Yi-VL and MobileVLM). Llama 4's pixel shuffle
gets the last turn that llama.cpp leaves out, so the squares of patches go
line by line. MiniCPM-V 2.5 to 4.5 slice their images as their processor
does, with the slicer llama.cpp has for 4.6, the slices' image stretched
rather than padded, and the image's number before it from 2.6 on. MiniCPM-V
4.6 and 4.7 and MiniCPM-OCR stretch their slices' image as well.

DeepSeek-OCR follows DeepSeek's own code. Its learned positions are resized
for the tiles with smoothing, as `F.interpolate(antialias=True)` resizes
them, which the patch adds to ggml's bicubic filter. CLIP's table keeps the
class row's position first and is resized along its own square (llama.cpp
resizes the table of 1,024 by 257 as if it were the image). SAM's GELU is
exact, the whole image is padded as Pillow's `ImageOps.pad` pads it, halves
rounded to even, and no newline follows the image. Its comparisons also want
the encoder's file in 32-bit floats (`to_f32.py`), `REF_FLASH=0`, and a PNG
image. With Q8_0 weights llama.cpp rounds the rows to 8 bits before each
product, which moves a few of SAM's rows far (to 0.62). JPEG decoders differ
by a little in the pixels, which moves the rows by as much. So prepared, the
patched build matches DeepSeek's code run in double precision to 1.0000000,
and so does SmaLLM. DeepSeek-OCR 2 shares its SAM and markup, and so the same
changes.

HunyuanOCR follows Tencent's code: its images are resized with Pillow's
bicubic filter, its default, though the processor's settings name Lanczos,
and its two GELUs are exact. Phi-4-reasoning-vision's projector has the
exact GELU of Microsoft's code, where llama.cpp has the tanh form.

0.8.1's changes, one model at a time:

- CogVLM's image is stretched to its square, as THUDM's code stretches it,
  where llama.cpp pads it. Its class row goes first, and its GELUs are
  exact. llama.cpp's mask goes by places, and CogVLM's patches share one,
  so the logits after an image are compared with THUDM's own code
  (`transformers`) instead.
- CogVLM2's files can be made: the converter keeps the visual experts,
  maps the convolution after the blocks to `mm.patch_merger`, and reads the
  key heads from the fused map and the rope base of 500,000. llama.cpp's
  language model still cannot run it, so it too is compared with THUDM's
  code.
- SenseNova U1's image is sized as its chat code sizes it, 512 by 512
  pixels at least, halves rounded to even, and stretched, not padded. Its
  GELU is exact.
- DeepSeek V4's pad rows before an image count the start token, as
  DeepSeek's `prepare_vl_inputs` counts it. llama.cpp still lets those pads
  see the image after them, which DeepSeek's mask does not.
- Hy 4 Flash hashes an image's places as its placeholder token in the
  n-grams after it (`REF_HY4_IMAGE_TOKEN` gives the token), as Tencent's
  code does. llama.cpp still keys its window and its indexer's blocks on
  places, which an image's rows share, where Tencent's code takes their
  order.
- MiMo-V2.5's sinks join the first row's score, its merger has its biases
  and an exact GELU, and its encoder of sounds pads an odd length with a
  row of zeros, fills the last group with copies of the last row and takes
  Qwen2's epsilon in its small model.
- Reka Edge's norms take the model's epsilon, MiniMax-M3, dots3-note and
  GLM-5.3-Flash resize and size their images as their processors do, Step3's
  stretches are torchvision's, and Gemma 3n's front end has its norms in the
  converter.
- Step3-VL's learned positions shrink to a window's 36 patches a side with
  plain bilinear, as StepFun's `sample_abs_posemb` resizes them. llama.cpp
  smooths them as well, which moved the windows' rows to 0.88.
- Soprano's decoder sets the first and the last bin of each spectrum to
  zero before its inverse transform, as Soprano's own code does
  (`spectral_ops.py`). llama.cpp keeps them.

Since 0.8.4, for two more speech models:

- Phonon's language model and codec have the exact GELU, which its settings
  name. llama.cpp gives it the tanh form, as it does Pocket TTS, whose own code
  has that one. The first state after the prompt differs by one part in 80, and
  the speech that comes of it soon by much more.
- Reverb's last two passes add 1 to the attention scores of the voice's frames,
  as its own `sampler.py` does. llama.cpp's loop has a note to add it.
  `llama_set_attn_lean` is the patch's name for it. Without it 6 in 10 of the
  codes of the third and fourth codebook are SmaLLM's, and a quarter of those
  after them. With it all are, but for a near tie now and then.

The patch also makes ggml's CPU backend compute the tanh GELU in single
precision, where it reads it from a table of half floats. That moves no row
by much, but SmaLLM computes it in single precision, so the comparisons of
encoders with that GELU come closer to the same arithmetic.

ggml's convolutions keep 32-bit floats where the kernel has them. llama.cpp
rounds a convolution's input to 16 bits for every kernel but a BF16 one,
even a 32-bit one. From the pixels on, that moved faint rows of
GLM-5.3-Flash to 0.87 and of MiniMax-M3 to 0.98 against the models' own
code. With the patch both match it to 1.000000, as SmaLLM does.

The templates of speech models are ports of Python code: Kokoro's of misaki
and tiny-voca's of dizione. llama.cpp's Jinja engine measures, cuts and
indexes strings by bytes, where Python counts characters. Kokoro's template
weighs the phonemes of the parts of a word like "ALL-CAPS-WORD" by their
length, as misaki does, and with bytes it stressed the wrong part. The
engine's `int` of a text reads 32 bits, so 3000000000 was "zero". With the
patch strings are measured in characters and `int` reads 64 bits, and
SmaLLM writes every prompt of `tests/golden/tts` as the patched build does,
but for four of Kokoro's 272. Those have numbers that do not fit in 64 bits
either. Python's `int` reads them, and so does SmaLLM. Their lines have the
words that jinja2 makes of the template.

The tokenizers of 18 BPE families compose characters before anything else
(NFC), Qwen's and GPT-NeoX's among them, as the `normalizer` of their
`tokenizer.json` says. llama.cpp does so for Raon alone. The patch does it for
all of them, and for files that ask for it. `texts/mixed.txt` has an `é` that is
written as two characters, so the token lines of their golden files are the
patched build's.

Some models split text in other ways than llama.cpp has them. The token lines of
these golden files come from the models' own tokenizers:

- Qwen 2.5 0.5B, Qwen3 0.6B and Carbon 500M, for which `</s>` is a text like any
  other. llama.cpp takes it for a mark that ends an answer.
- Falcon-H1 0.5B, which parts signs from the spaces before them.
- Hunyuan 0.5B, whose vocabulary has no carriage return. Its tokenizer leaves the
  byte out before it joins the others, and llama.cpp after.

After `golden.sh`, `own_tokens.py` writes these lines again, from the
`tokenizer.json` of the model's repository:

```sh
python3 tools/reference/own_tokens.py \
    tests/golden/Qwen3-0.6B-Q4_K_M.golden Qwen3-0.6B/tokenizer.json
```

Carbon's repository has no such file. Its text goes through Qwen's vocabulary, so
its line has what Qwen's has there.

The patch fits b13642. Build it beside the release's libraries and point the
harness at it:

```sh
cd llama.cpp && patch -p1 < ../SmaLLM/tools/reference/standard.patch
cmake -S . -B build-standard -DBUILD_SHARED_LIBS=ON -DGGML_BACKEND_DL=ON \
    -DGGML_NATIVE=ON -DLLAMA_CURL=OFF -DLLAMA_BUILD_TESTS=OFF
cmake --build build-standard --config Release -j --target mtmd ggml-cpu
export LD_LIBRARY_PATH=build-standard/bin
export REF_CPU_BACKEND=build-standard/bin/libggml-cpu.so
```

Llama 4's tiles are not in the patch. SmaLLM cuts them as Meta's processor
does, up to 16 in the grid that enlarges the image least, and writes that
processor's separators between them. llama.cpp cuts them as LLaVA 1.6's and
writes none. An image of 336 by 336 pixels is one tile for both, so its rows
can be compared.

`llama-perplexity --winogrande` takes the wrong logits for the second word
of a gap when little of the sentence is left after it, as a note in its source
says. That is 4 of the 200 questions it picks. SmaLLM takes the right ones, and
the other 196 agree to 0.002 on a model in floats.

LFM3-Audio's live transcripts depart on purpose. llama.cpp clears the
context every 30 seconds, or at a pause after 15. Words are lost there, and
the text goes on in another language at times. SmaLLM lets the oldest chunks
go and keeps the rest. llama.cpp puts nothing before a sound, and of ten
recordings in French and German the model wrote eight in English. SmaLLM
puts 640 milliseconds of silence before it, with which eight kept their
language. The next section says how the two are compared all the same.

An adapter that tokens turn on (aLoRA) begins at the first of them, as in
PEFT, which such adapters are trained with. llama.cpp begins one token
before. To compare the two, give llama.cpp a copy of the adapter whose
`adapter.alora.invocation_tokens` lack the first token. With Granite 4.0
350M in 32-bit floats and an adapter made for it, the odds agree as well as
without the adapter.

## Compare images and sounds

`media.c` gives an image or a sound to a model through the encoders of its
`mmproj` file, as `llama-mtmd-cli` does. It is built like `ref.c`, with
mtmd's headers and library as well: `-Illama.cpp/tools/mtmd -lmtmd`.

```sh
./media rows Llama-3.2-1B-Instruct-Q4_K_M.gguf mmproj-ultravox-v0_5-llama-3_2-1b-f16.gguf jfk.wav rows.bin
./media greedy Llama-3.2-1B-Instruct-Q4_K_M.gguf mmproj-ultravox-v0_5-llama-3_2-1b-f16.gguf jfk.wav prompt.txt 40
./media logits Qwen3-VL-2B-Instruct-Q8_0.gguf mmproj-Qwen3-VL-2B-Instruct-Q8_0.gguf photo.jpg prompt.txt logits.bin
```

`rows` writes the rows the encoders make, as raw 32-bit floats. `greedy`
prints the pieces of a prompt, the ids of each run of text and the rows of
each piece of media, and the greedy tokens after it. `logits` writes the
logits after the prompt. The prompt's text has `<__media__>` where the
image or sound goes. `tests/compare.rs` holds SmaLLM's encoders of images
to the first and the last, by hand. `REF_FLASH=0` runs the encoders
without flash attention, which mtmd turns on by default. Its keys and values
of 16 bits move a few rows of deep encoders, which shows how far llama.cpp
is from itself there. Each file in
`tests/golden/hear` is three lines that name the model, the encoders and
the sound, followed by what `greedy` printed. Give llama.cpp the sound at
16 kHz: it resamples others with miniaudio, and SmaLLM with a filter of
its own, which makes rows that differ a little.

`live.c` is built like `media.c` and gives a sound to a model that writes
while it listens. It prints how many tokens were chosen and the text, which
are the last two lines of the files in `tests/golden/live`:

```sh
./live Voxtral-Mini-4B-Realtime-2602-Q4_K_M.gguf mmproj-Voxtral-Mini-4B-Realtime-2602-Q8_0.gguf jfk.wav
LIVE_SILENCE=640 ./live LFM3-Audio-2B-Q4_K_M.gguf mmproj-LFM3-Audio-2B-Q8_0.gguf jfk.wav \
    tests/golden/live/LFM3-Audio-2B.prompt
```

`LIVE_SILENCE` puts the silence before the sound that SmaLLM puts there for
LFM3-Audio. The recording is shorter than 15 seconds, so llama.cpp does not
clear its context, and the two can be compared.

SmaLLM's encoders keep their rows as floats against quantized weights.
llama.cpp rounds them to 8 bits for a quantized `mmproj` file, which leaves
some rows of most encoders far from what floats give. To compare the same
arithmetic, give llama.cpp a copy of the file in floats, which `to_f32.py`
writes with llama.cpp's `gguf-py`, and SmaLLM the original:

```sh
python3 to_f32.py llama.cpp/gguf-py mmproj-X-Q8_0.gguf mmproj-X-f32.gguf
REF_FLASH=0 ./media rows model.gguf mmproj-X-f32.gguf photo.jpg rows.bin
```

## Compare synthesizers

A text-to-speech model is a language model and the synthesizer of an
`mmproj` file, which makes sound of what the language model writes. `gen.c`
runs those synthesizers through libmtmd's `mtmd_gen_audio_process`, as
`llama-tts` does. It is built like `media.c`:

```sh
cc -O2 tools/reference/gen.c -o gen -Illama.cpp/include -Illama.cpp/ggml/include \
    -Illama.cpp/tools/mtmd -Lllama.cpp/build/bin -lmtmd -lllama -lggml -lggml-base -ldl
./gen speak Soprano-1.1-80M-Q8_0.gguf mmproj-Soprano-1.1-80M-F16.gguf text.txt wave.f32 states.f32
./gen wav Soprano-1.1-80M-Q8_0.gguf mmproj-Soprano-1.1-80M-F16.gguf states.f32 wave.f32
```

`speak` runs the whole loop, as `llama-tts --temp 0` does, with the most
likely token at each step. It prints the ids of the text and the tokens,
and writes the samples and the hidden states that the synthesizer was given.
`wav` makes the wave of such states, or of codes in a text file, in one
`GEN_WAV` step, and `code` runs one `GEN_CODE` step. The samples are raw
32-bit floats, channels alternating. `info` names the kind, the rate and the
channels. `REF_SEED` seeds the noise of synthesizers that draw some (42 by
default), so that SmaLLM can draw the same.

`speak` speaks with the file's first voice where it has some, as `llama-tts`
does. `REF_VOICE` names another, and `REF_SPEAKER` a recording whose voice to
clone. Give it at the model's rate: llama.cpp resamples others its own way,
and the voices would differ. `ref` writes the rows that the encoder of
speakers makes of it. `REF_SPEED` sets the pace, `REF_PENALTY` a penalty on
repeats, which Chatterbox needs, and `REF_TEMP` the temperature of the codes
that the helper draws itself (0, the most likely, by default). Qwen3-TTS's
helper draws at random whatever it says, until `REF_TOP_K=1`. Reverb's loop
takes English until `REF_LANG` names another language, and `REF_STEPS` main
passes. `REF_FLASH=0`
turns off flash attention, as for `media.c`. With it and with both files in
floats (`to_f32.py`), the two engines compute the same arithmetic, and their
codes can be held to each other to the last one.

Reverb's texts get other marks from the two engines. SmaLLM writes quotes and
dashes in one form each, as Reverb's own code does before it reads a text, so
compare texts whose marks are plain already.

LFM3's loop reads a prompt that `llama-tts` renders with the model's "tts"
chat template. A C program cannot run the template, so `speak` writes it as
the template does in its own language and voice, English and female, and
prints its ids. LFM3's synthesizer draws the order of each frame's
codebooks from the seed, even when it takes the most likely codes.

`listen` runs a model that listens as it speaks, Moshi's Hibiki, on raw
32-bit samples at 24 kHz, a frame at a time as llama-server's realtime API
runs it, each text token and code the most likely one. It prints the text
tokens and writes the samples.

`reply` has LFM3-Omni answer a whole prompt from a file, in text, in speech or
in both by turns, as llama-server's realtime API runs it. `ref` writes no such
prompt, so render it with the model's chat template first. It prints a line for
each token and each frame, with the codes of the frames, and writes the samples
and the state that each was picked from. `REF_FRAMES` is the most of both, and
`REF_TEMP=-1` takes the temperature of the codes from the file.

Some loops pick the codes of each frame in the helper, which shows none of
them: ZONOS3's reads ten codes off each hidden state. `gen.c` defines
`mtmd_gen_audio_process` itself, which takes the place of libmtmd's for the
helper's calls too, and so `speak` prints a `row` line for each row of codes
the language model reads and a `wav` line for the frames each `GEN_WAV`
step decodes. For ZONOS3, the file of states then holds the state that
each frame was read off, the last one too. `wav` flushes ZONOS3's
synthesizer, which makes its wave a piece at a time, so that it writes all
of the wave.

`tests/compare.rs` holds SmaLLM to all of them. Given the same states, it
compares the waves of the synthesizers alone, and LFM3's and ZONOS3's codes
drawn from them as well. Given codes, it compares a codec alone, and given
a state, one `GEN_CODE` step. Given the text, it compares the tokens and
then the waves of the whole loop. Some models write no tokens. There it
compares the frames by their sound (LFM3), their number (Pocket TTS,
VoxCPM2), the rows of codes (ZONOS3), the codes of all frames (Reverb), or the
length of the wave (Kokoro). It
also compares the rows of a speaker's clip, what Moshi answers to a
recording, and what LFM3-Omni answers in a conversation.
