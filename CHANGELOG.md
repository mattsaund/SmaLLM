# Changelog

Each version is a `v` tag, with ready-made binaries and libraries on its
[release page](https://github.com/mattsaund/SmaLLM/releases).

## Unreleased

- **A second watcher is told while the first one hangs.** On Linux, a watcher that no
  longer reads its messages filled the socket that SmaLLM sends from. Another one that
  took over its name heard nothing until the first was gone. A full socket is replaced
  now. systemd is not affected.

## 0.8.6 - 2027-01-02

One fix, for servers on graphics cards.

- **A server on an NVIDIA card no longer grows to 300 MB on Linux.** With 0.8.5 it came to
  hold that much memory of its own after many answers, and now it holds 90 MB. NVIDIA's
  driver compiles shaders on several threads, and glibc kept what it freed in a pool for
  each of them. All threads share one pool now where a card is used. Answers and speed are
  the same.

## 0.8.5 - 2027-01-02

Jobs answer files of requests and go on after a power cut. SmaLLM makes GGUF files
itself, with `smallm convert`, `quantize` and `imatrix`. Images, sounds, embeddings and
LoRA adapters run on graphics cards. Commands and requests that were written for
llama.cpp and Ollama work as they are, and a Raspberry Pi 5 generates 4 to 10 percent
faster. The program is a quarter larger for all that, 7.53 MB on Linux for x86-64.

- **`smallm batch` answers a file of requests, and goes on after a break.** It takes
  OpenAI's batch files, or a request on each line. It may be stopped, killed or
  lose its power at any time. The same command goes on in the middle of an answer,
  and the results are those of a job that ran through, to the byte. What it keeps
  for that is a few kilobytes every five seconds. The context of a request that was
  broken off is kept as well, so a job gets to its end even where a prompt takes
  longer to read than the power lasts. A result that was damaged meanwhile, by a
  flipped bit say, is found by its checksum and made again, and `--sum FILE` says
  what the results have to be in the end. A run with other settings does not go on with
  the job, and says which are different.
- **A bit of the model that flips in memory is found** by jobs and servers with
  `--check-weights model.sum`, on computers whose memory does not correct errors. A
  model with a wrong weight still writes fluent text, and it would stay in memory for
  the next program too. Here the program ends with status 75, the next start reads
  the model from the drive again, and a job makes again what was made since the last
  check. A check of 1.1 GB takes 40 milliseconds.
- **A server that hangs is told from one that takes long.** `/health` has a count
  that moves while anything is computed, also while a long prompt is read or a
  model comes from a slow card, and turns to 503 when nothing has moved for a
  minute. systemd hears the same, so `WatchdogSec=` restarts a server that hangs.
  With `--stall-limit SECONDS` it ends by itself. `/slots` shows how far each
  request is, and `/metrics` has the same numbers.
- **The same request gets the same answer every time** with `smallm serve --repeatable`,
  or `"repeatable": true` in a request, although its prompt is partly in the cache.
  Before, only `cache_prompt: false` did that, which reads the whole prompt again.
- **More of Ollama's requests is understood.** A conversation goes on from the tokens that
  an answer of `/api/generate` ended with (`context`). `truncate` and `shift` say whether
  the oldest messages go when the context is full, and `logprobs` asks how likely each
  token was. `/api/embed` cuts texts that are too long for the model, where it refused
  them, and `/api/show` has all that a model's file says.
- **The server finds the turns of a spoken conversation** at `/v1/realtime`, for clients
  that send `turn_detection` (`server_vad`) as in OpenAI's API. They only send their
  sound. The server tells when someone begins and stops to speak, answers after half a
  second of silence, and ends its answer when someone speaks up. With
  `conversation.item.truncate` a client says how much of an answer was heard.
- **Long contexts slow graphics cards down less.** With 16,000 tokens in the context, an
  RTX 4070 generates 175 tokens a second with Qwen3 0.6B in place of 116, and 286 with
  Llama 3.2 1B in place of 211. With `--cache-type q8` it is 225 and 320, and with `q4`
  254 and 302. A prompt of 16,000 tokens is read at 21,700 tokens a second with Qwen3 in
  place of 15,600, and at 20,500 with Llama in place of 18,200. This is for Vulkan.
- **A prompt that fits into the context stays whole.** One that took more than three
  quarters of it lost its oldest tokens, so that a quarter was left for the answer. 256
  tokens are enough for that now, or as many as the request allows.
- **`/health` needs no API key**, as in llama.cpp, so a watcher does not have to know one.
  `HEAD` requests are answered, as `wget --spider` sends them. A request without the key is
  refused before its body is read. Before, it could take 32 MB of memory first.
- **`smallm serve` and `smallm batch` end with status 75** when it may help to
  start them again, as with a port that is taken, and with 1 when it cannot.
- **Generation finds the fastest number of threads by itself.** Two cores keep the
  memory of a small board busy, and more of them get in each other's way. So tokens
  are timed with fewer threads now and then, and with smaller pieces of the weights
  for each, and the fastest way stays. A Raspberry Pi 5 generates 4 to 10 percent
  faster than on four threads with each of nine models, most of them on two or
  three. The answers stay the same to the bit. `--threads N` keeps the number at N.
- **A model on a slow card takes requests at once.** A Raspberry Pi 5 that starts a
  server or a job with Llama 3.2 1B from its SD card is ready after 0.3 seconds, where
  it took up to 9. The weights are read in the order in which they are needed, and in
  portions that suit the drive. The first answer still waits for most of the file, but
  the one to a prompt of 600 tokens comes after 10.8 seconds in place of 13.2. This is
  for Linux and Android.
- **ARM boards encode images and sounds in a third less time.** A Raspberry Pi 5
  reads 11 seconds of speech for Qwen3-ASR 0.6B in 0.47 seconds in place of 0.67, and
  a photo for LFM2-VL 450M in 1.9 in place of 2.8. The weights of a file in Q8_0 stay
  in bytes there, and what they are multiplied with gets 16 bits in place of floats.
  That loses far less than the 8 bits of the weights do.
- **Long sounds take far less memory.** Ten minutes of speech for the encoder of
  LFM2.5-Audio need 490 MB in place of 2,505 on the CPU, its file among them. The first
  convolutions of LFM2-Audio, D1-Omni, Parakeet, Cohere Transcribe and Gemma 4 take a sound
  in pieces now, and the rows that come out are the same to the bit. Spectrograms are
  made on all threads.
- **Encoders with GELU networks take less time on x86**, such as the many that have SigLIP's
  blocks. LFM2-VL 450M, Janus Pro and PaddleOCR-VL need about a third less for a photo.
  What such a network shuts out came to numbers near 1e-38, and those processors take up
  to 500 times as long to multiply them. It comes to zero now.
- **Several requests at once are answered faster**, most of all with small formats. A
  row of weights is unpacked once for four of them now in every format, on ARM and x86,
  where only the common ones had that. Four clients of Qwen3 0.6B on a Raspberry Pi 5
  get 78 tokens/s together as Q4_K_M in place of 70, 67 as Q5_K_M in place of 54, and 60
  as IQ1_M in place of 30. A single one gets 25 percent more from IQ1_M.
- **Models in 16-bit floats generate faster on ARM boards**, by 13 to 17 percent on two
  threads of a Raspberry Pi 5 and 22 to 28 percent on the two fast cores of an A733.
- **`smallm convert` makes a GGUF file of a model as Hugging Face has them**, a folder
  with `.safetensors` files. It is the file that llama.cpp's `convert_hf_to_gguf.py`
  writes, to the byte, without Python: Qwen3 0.6B takes a Raspberry Pi 5 2 seconds in
  place of 16. With a type such as Q4_K_M it is quantized in the same step. It knows 65
  families, among them Llama, Mistral, Qwen 2 to 3.6, Gemma 1 to 4, gpt-oss, GLM-4 to
  4.7, DeepSeek 1 and 2, Phi, Granite, OLMo, LFM2 and 3, Cohere, EXAONE, ERNIE 4.5,
  Hunyuan, MiniCPM, Nemotron, Mamba and Falcon-H1.
- **LoRA adapters of Hugging Face's PEFT library work as they are.** `--lora` takes the
  folder of one, and so does a Modelfile. `smallm convert` makes a GGUF file of it. The
  model may be here as GGUF only, as its file says all that is needed. Strengths for
  single matrices and rank-stabilized LoRA count. Adapters may also change what expands
  DeepSeek 2's latent keys and values, and what leads from one stream of Gemma 3n to
  another. Those were refused before.
- **A server downloads models when a client asks for one**, with Ollama's `/api/pull`,
  and copies and deletes them. Home assistants and web pages made for Ollama do that. It
  takes the API key or a program on the same machine, or `--manage`. `smallm serve` also
  starts without any model, and finds those that are downloaded while it runs.
- **A server unloads a model that nobody uses**, after the time of `--unload-after` or of
  a request's `keep_alive` in Ollama's API. That frees its contexts and its memory on a
  GPU. The next request loads it again. Such models also go when the memory, or that of
  the graphics card, has no room for another one. `--models-memory-margin` says how much is
  to stay free.
- **Ollama's own command line program works with `smallm serve`.** Its lists of models
  needed a digest, which was empty, and a request without a prompt now loads or unloads a
  model, where it was answered with a text that nobody had asked for. Answers say how long
  the model took to load (`load_duration`), which was always 0.
- **A Modelfile makes a model of another one**, with a system message, settings, an
  example of a conversation or LoRA adapters of its own. `mario.modelfile` in the folder
  of the models is the model `mario` for `smallm run`, `serve` and `batch`, and takes no
  space. `ollama create` works with `smallm serve` too, with models that are there and
  with GGUF files that it sends. Requests to `/api/create` may also send safetensors,
  which are converted, and quantized if they ask for it.
- **A program made for a `llama-server` of several models works with `smallm serve`.** It
  loads and unloads models itself (`/models/load`, `/models/unload`), has them downloaded
  in the background and deleted (`POST` and `DELETE /models`), and hears of all that in a
  stream of events (`/models/sse`). The list of models says how each one is.
  `--models-preset FILE` has options for each model, in `llama-server`'s format.
- **A download goes on after a lost connection**, where it ended before. What is there of a
  model in several files, or of one without its encoder of images yet, no longer counts as
  the whole model after a break. `smallm list` names it, and `smallm pull` goes on with it.
  `HF_ENDPOINT` names a mirror of Hugging Face.
- **Requests may come in chunks**, as programs send what they do not know the length
  of. They were refused with status 411.
- **A model is named by its mix**, such as Q4_K_M, where `smallm` tells what it has
  loaded. It was the format that most weights have, which is Q5_0 in some of them.
- **`smallm quantize` writes a model with fewer bits for each weight.** It has all 36
  types of llama.cpp's `llama-quantize`, takes the same options and an importance
  matrix, and writes the same files, to the byte. Weights go through in pieces, so a
  small computer makes large models smaller too. A model in several files becomes one,
  or as many again with `--keep-split`.
- **`smallm imatrix` finds out which weights matter most.** It runs a model over a text
  and writes an importance matrix, with which the smaller types lose less.
  llama.cpp reads it too.
- **Prompts have the tokens that the models were trained with.** All vocabularies that
  llama.cpp's converter knows were compared with Hugging Face's library. Phi-3 no longer
  gets the line ends after its chat marks, which it has never seen, and Granite 3's chat
  models get the usual tokens for an empty line before a number. Falcon 3 and Falcon-H1
  read code with the spaces they know, and GigaChat, Laguna, Youtu and Cohere's Tiny Aya
  and North split words as their own tokenizers do. Phi-4's marks take the white space
  around them away, and `</s>` is text for Qwen, as in HTML.
- **Embedding and reranking models run on graphics cards**, through Vulkan: BERT and its
  relatives, nomic's and Jina's, which only the CPU could run. 1,000 lines take bge-m3 1.3
  seconds on an RTX 4070, loading included, where the CPU beside it needs 32.
  `smallm serve` put every embedding model on the CPU until now, also those that could run
  on a card, such as Qwen3-Embedding. `smallm embed` and `smallm rerank` have `--device`,
  and take a card by themselves when there is much to read.
- **Many texts are read at once for embeddings**, also by decoders such as Qwen3-Embedding
  and EmbeddingGemma. On an RTX 4070 a request with 256 short texts takes 0.12 seconds
  with Qwen3-Embedding 0.6B, where it took 1.36 seconds one text after the other. Such a
  model takes room on a card for texts of 8,192 tokens at first, not for the whole context
  that it was trained with, and more when a longer text comes.
- **What the pairs of a reranking decoder begin with is read once** on the CPU. Those of
  Qwen3-Reranker all begin with the same instruction and question. Twenty short documents
  take 1.8 seconds on eight cores of a desktop, where they took 4.7, and the scores are
  the same. Texts for embeddings that begin with one instruction gain as well.
- **Models with LoRA adapters run on graphics cards**, through Vulkan. Until now a model
  with an adapter ran on the CPU. Llama 3.2 1B with an adapter of rank 16 reads 21,000
  tokens/s on an RTX 4070 and writes 327, where eight cores of the computer beside it
  get 520 and 43. Conversations have scales of their own there as well, and an adapter
  that tokens turn on works. One that changes the matrices of experts keeps those layers
  on the CPU.
- **An adapter of something that it cannot change is refused.** The kernel of a
  convolution or a list of factors was left as it is without a word.
- **Gemma Embedding 2 runs on graphics cards.** The program for a card asked for room that
  this model does not need, and stopped.
- **The embedders of the C API and of Python** run on graphics cards too
  (`smallm_embedder_new_on`) and take many texts in one call (`smallm_embed_many`,
  `smallm_rerank_many`).
- **Texts become tokens 45 times as fast for bge-m3, Jina v3** and others with the tokens
  of XLM-RoBERTa or T5. The search stops where no token goes on. A desktop finds 3.3
  million tokens a second in place of 73,000, and they are the same ones.
- **Threads follow the cores.** When a program gets fewer cores while it runs, by
  `taskset`, a container or a core that is switched off, fewer threads take part.
  Those that shared a core waited for each other in every loop. In the library
  `threads::limit` lowers the load by hand, and `smallm_limit_threads` in C.
- **Saved contexts survive a power cut.** The new file takes the old one's place
  once all of it is on the drive, in the server, the chat and the C API. A
  checksum tells a file that was damaged there. Files from before are read as
  well, but SmaLLM 0.8.4 does not read the new ones.
- **Long numbers in tool calls keep their digits.** An id like 1234567890123456789
  reached a tool as 1234567890123456800, and `20.0` came back into the prompt as
  `20`, so the context of the call was read again.
- **Fifteen more kinds of decision models** answer questions at `/v1/systemone`:
  OpenJev, Lev, Nimble, PPLX Decider, H2O Lightning, Granite Switch, vLLM's D3,
  Nemotron Decision, Kev, Laya, MiniCPM-OCR-Jev, and D1 and D1 Omni on LFM2 and on
  LFM3. Those are all that llama.cpp has. Granite Switch writes text as well, so
  one server chats and decides. D1 on LFM3 also finds numbers, every option that
  holds, and where things are in an image.
- **Models read images and sounds on Vulkan GPUs.** An RTX 4070 reads a photo and
  a question for Qwen3-VL 2B, 323 tokens, at 1,200 tokens/s, and four efficiency
  cores of an i7-14700K at 116. Twelve models were tried there with real images and
  sounds. CogVLM, DeepSeek V4 and models on Apple's GPUs keep to the CPU for that.
- **Encoders of images and sounds run on Vulkan GPUs as well**, on graphics cards with
  matrix units. Their blocks do, with the networks that follow them. That goes for
  transformers and for Conformers, which most models hear with. Of encoders that are
  built in other ways only the large products do. Every number is added up in whole
  floats, so the rows are as exact as the CPU's. They run where the model does if
  there is room. `--mmproj-device` names another card for them, and
  `--no-mmproj-offload` keeps them on the CPU. In the C API that is
  `smallm_model_load_encoders_on`, and `device` in the Python binding.
- **Prompts are read faster on NVIDIA's cards.** Attention over many rows takes half
  the time there, since the numbers that it reads at once come from different banks of
  the card's shared memory. Llama 3.2 1B gets 28,100 tokens/s on an RTX 4070 in place
  of 25,100, and Qwen3-VL 2B 17,500 in place of 17,100.
- **Long prompts are read in larger batches on graphics cards** while no other
  conversation waits, of up to 2,048 tokens in place of 512. An RTX 4070 reads prompts of
  2,000 and 4,000 tokens 6 to 22 percent faster that way: Llama 3.2 1B gets 31,000
  tokens/s, and Granite 3.1 1B with experts 40,000 in place of 33,000. What a prompt
  leaves is the same. The buffers of a model of this size take about 100 MB more on the
  card, and are only made where that is a small part of what is free. With `--batch`,
  `--repeatable` or `smallm batch` all batches have the same size as before.
- **The key/value cache takes 44 percent less memory on graphics cards** with
  `--cache-type q8`, and 70 percent less in a long context with `--cache-type q4`. 4,160
  tokens of Qwen3 0.6B take 281 and 151 MB in place of 499. Those are also what a
  llama-server's `-ctk q8_0 -ctv q8_0` and `-ctk q4_0 -ctv q4_0` ask for. Until now such a
  command was refused with a card named, and ran on the CPU without. Keys and values are
  rounded as on the CPU, and a saved context goes on in either place. This is for Vulkan.
- **Less memory on a graphics card for the same batches.** What a network's activation
  makes takes the place of what it read.
- **Qwen3-VL's encoder begins sooner.** The learned positions of its patches are
  resized to an image on all threads. For a photo that takes 1 ms on eight threads of an
  i7-14700K in place of 9.
- **Large photos are resized on all threads.** One of 4,000 by 3,000 pixels takes 19 ms
  for Qwen3-VL on eight threads of an i7-14700K in place of 158. The bytes are the same.
- **Another question about an image no longer encodes it again** on the server and
  through the C API's requests. A client sends the whole conversation each time, and
  a photo for Qwen3-VL 2B took ten seconds more with every question on four
  efficiency cores of an i7-14700K. Requests that come with the same image at the
  same time encode it once.
- **An encoder next to a model is found by its name.** One that shared its first
  letter with the model, and made rows of the same width, could be taken for its
  own. Now all of one name has to be in the other, up to the number format. The
  error for a model without an encoder names a file that would fit.
- **Qwen3-VL's text models run on GPUs.** Their files were refused there, with or
  without an image.
- **The first answers on a Vulkan GPU come faster.** A driver compiles shaders when
  they are first needed. Several threads have them made now, and those for guesses
  are made beside the answer, which waited up to two seconds for them. 200 tokens of
  Qwen3-VL 2B on an RTX 4070 come at 244, 326 and 347 tokens/s with the first, second
  and third start, where they came at 163, 64 and 101.
- **Images and sounds in the C API and the Python binding**, from files, and from
  pixels or samples in memory, as a camera or a microphone gives them. What the
  encoder made of one may be asked about as often as you like.
- **Commands written for llama.cpp work as they are.** `smallm serve` and
  `smallm run` know the names that `llama-server` and `llama-cli` have for options, and
  say so when one does nothing here. `-hf user/name:quantization` takes a model from
  Hugging Face and downloads it the first time, and so does
  `smallm run hf.co/user/name:quantization`, as with Ollama. A token in `HF_TOKEN`
  opens gated models. The server reads llama.cpp's variables too, such as
  `LLAMA_ARG_CTX_SIZE`.
- `smallm serve` has a name for its model (`--alias`), several keys (`--api-key a,b` and
  `--api-key-file`), a limit for answers to requests without one (`--max-tokens`) and
  `--no-mmproj`. `-c 0` is all of the context that a model was trained with.
- `smallm serve --models-dir` serves the models of another folder, where one may have a
  folder to itself, as llama.cpp's server wants it. All other commands find such models
  too. `--ignore-eos` goes on where a model would end its answer, and `--keep -1` keeps
  the whole prompt when the context is full.
- `smallm run` takes its prompt after `-p` too, as llama.cpp's programs do, and `-e`
  reads `\n` in it as the end of a line.
- One model that loads no longer keeps a server of several from answering for the
  others. A client that stops reading gives its context back after ten minutes.
  A request that is too large is told so, where its connection was reset.
- **Reasoning is told from the answer for models with marks of their own.** The
  marks are read off a model's chat template, as those of tool calls are. So
  what Ministral 3, Granite 3.3, Hunyuan, RWKV-7 G1, Kimi K3, Seed-OSS, Hy 3,
  Solar Open, Olala, Apertus, Apriel and Cohere's models think is no longer
  shown as part of the answer. Marks may be a token each, have words between
  them, or be spelled in letters, and what stands around the answer, such as
  Granite's `<response>`, is left out as well. With a JSON schema or a grammar such
  a model may think first now. The first four were tried with real models, the
  others by their templates.
- **`--think` and `reasoning_effort` work with more models.** What each choice does
  is tried on the template when it loads. Qwen 4 and Hy 3 refused a medium effort,
  which was an error. An effort that a template does not know becomes the nearest
  one that it does. Off works for Seed-OSS, Solar Open, Olala, MiniMax M3 and
  Cohere's mixture of experts too, and is the least effort for NemoChonk, which
  always thinks. `/api/show` lists thinking only for models that do.
- **Reverb speaks** German, English, Spanish, French, Italian, Polish and
  Portuguese, in 16 voices of its file or in that of a recording:
  `smallm speak Reverb-TTS "Hello there." --voice me.wav --voice-text "What I say
  in the recording."` It decides the sound of a whole text in ten passes, and
  `--steps` sets how many. On four efficiency cores of an i7-14700K 4.5 seconds
  of speech take 3.8, and 9.7 in llama.cpp. The last two passes pay more attention
  to the voice, as in Reverb's own code, which llama.cpp leaves out. So all 104
  kinds of llama.cpp's `mmproj` files run.
- **Cohere Transcribe 2 writes down what it hears** in 14 languages:
  `smallm run cohere-transcribe-2.0-nano --audio talk.wav`. Its decoder attends to
  the sound instead of reading it in its prompt. A long sound is cut where it is
  quietest, as in Cohere's code, so it may be of any length, where llama.cpp's
  server takes 35 seconds. The nano model writes down 44 seconds in 3.5, on four
  efficiency cores of an i7-14700K. Of the 28 transcripts that Cohere published
  for each of the two sizes, SmaLLM's are the same but for 6 of about 5,100
  characters, with 8-bit weights.
- **Fish Realtime's encoder of sounds.** The 35B model behind Fish Audio's voice
  agent answers what it hears: `smallm run Realtime1-Mini-Thinker --audio
  question.wav`. The encoder's rows are llama.cpp's. The language model has the
  architecture of Qwen3.5's mixture of experts, and has not been run yet.
- **`--language` names the language of a sound** that `smallm run` writes down, by
  its name or its code. Live sessions pass it on to models that can be told.
- **Mistral's NemoChonk runs,** Nano and Flash. Most of its blocks keep a state
  of their own, which a token corrects three times (gated delta products). The
  others attend to the 2,048 tokens that an indexer chooses. Its block for
  multi-token prediction guesses along, from the model's file or from one of its
  own (`--model-draft mtp-NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf`). It is
  compared with llama.cpp on small random models. The settings and shapes of
  Nano's published files are accepted, but the model itself has not been run yet.
- **Phonon speaks.** Gradium's speech model has 31 million weights and files of
  94 MB: `smallm speak phonon-31m-en "Hello there."`. It is made like Pocket TTS.
  It computes the exact GELU that it was trained with.
- **Pocket TTS reads texts better.** Its texts are tidied up and cut by the
  newest rules of its own code. "Dr. Miller", "3.14" and "e.g." no longer end
  a sentence, a closing quote stays with its sentence, and each piece of a long
  text gets its own capital and full stop. Signs that the weights of a language
  never met are left out.
- **Rare characters reach Pocket TTS as bytes** where its vocabulary has a token
  for each byte, as in llama.cpp. They were one unknown token.
- **Images are sized by three settings of newer files:** OpenCV's bicubic filter
  for Pixtral's encoder, and for LFM3's the filter that the file names and D1's
  limit on the pixels of an image. A very thin image no longer takes more tokens
  than its model allows.
- **Tools with MiniMax M3.** Its calls are elements in elements, with a mark before
  each tag. That is learned from its template now, and calls are held to the
  schemas of the tools and read back like all others. It was told about tools in
  words. Tried on the templates of M3 and M3.1 Flash, not on the models, whose
  smallest files take 129 GB.
- **A tool call of gpt-oss keeps its name.** The model sometimes leaves out the space before
  the format of the arguments. The name came out as `write_filejson` then, which no
  client has a tool for.
- **Guesses no longer change an answer with `--cache-type q4`.** When part of that
  cache was packed into 4 bits, tokens that were computed in the same step saw it
  packed a little too early. The other caches were not affected.
- **Nor do they on graphics cards**, where the last digits of a token's scores depended on
  whether others were computed in the same step, guesses or the tokens of other
  conversations. That was so for models whose feed-forward networks are 2,048 or more wide.
- **Nor does NVIDIA's driver.** Recent versions compile a shader again while it runs and
  go back and forth between the two, whose last digits differ. With Gemma 4 E2B and
  the 4-bit cache, that gave another answer to the same question now and then, in bad
  times to every second one. Calculations are marked now as having to be done as
  written, so both versions compute the same.
- **Nor does what was left in a card's memory.** Products on graphics cards read whole
  groups of 32 numbers. Where the width of a network or of a row ends within one, as the
  4,304 of several encoders of images does, the rest was whatever had been there before,
  which could be no number. So far this has only shown in tests with small random
  models. The tests on a card now fill its memory with such values before every step.
- **Guesses come back after a slow first token.** On a graphics card it waits for shaders,
  for seconds where the driver has not compiled them before. What a guess adds was taken to
  be a part of that time. So none seemed worth it for as long as the program ran.
- A recording at an odd rate, such as 44,099 samples a second, no longer takes
  gigabytes of memory where Fish S2 Pro or Drama 3 clones its voice.
- A call without arguments stays in a conversation with Apertus 1.5, whose
  template refused it.
- A model that is larger than the system can address is refused with an error that says
  so, where the program was aborted. A Raspberry Pi's usual kernel addresses 512 GB.

## 0.8.4 - 2026-12-24

- **Files made with the newest llama.cpp load.** Since December 15, 2026, its
  programs write four dimensions for every tensor, with ones at the end. SmaLLM
  0.8.3 and before refuse such files: "has shape [1024, 151936, 1, 1], expected
  [1024, 151936]".
- **Long prompts are read faster.** The tokens of a prompt go through the context
  together, a block of positions at a time, where each read all of it again. On
  an i7-14700K Qwen3 0.6B reads 2,000 tokens 1.2 times as fast and 8,000 twice
  as fast, and Llama 3.2 1B 8,000 tokens 1.3 times. With the 8-bit cache
  prompts are read as fast as with 16-bit floats, where they took 9 percent
  longer.
- **The key/value cache can keep 4-bit integers**, with `--cache-type q4`. That
  takes 29 percent of the memory of 16-bit floats at long contexts: 276 MB for
  8,000 tokens of Qwen3 0.6B, where it was 940. Answers come faster too, 48.0
  tokens a second there and 27.6 with 16 bits, and prompts are read 5 to 10
  percent slower. Keys are packed without their mean and the first tokens keep 8
  bits. The perplexity of the nine models measured moves by less than half a
  percent. 3 is its number in the C API.
- **Prism ML's ternary models run**, Bonsai 2 and 2.5, in each packing of their
  files: PTQ1_0, PQ2_0 and Q2_0. Their weights are stored folded. Signs and a
  Hadamard matrix spread each one over a block, so that -1, 0 and 1 hold it well,
  and what a layer reads is folded the same way. SmaLLM 0.8.3 writes nonsense
  from the Q2_0 files and refuses the others. The 27B model is a file of 6.3 GB
  and writes 5.3 tokens a second on 8 cores of an i7-14700K.
- **Aion 1.0, Aleph Alpha's Bienenelfe, Amazon's Ergo and Empero's Quark run.**
- **Decision models see and hear.** Questions at `/v1/systemone` may be about
  images and sounds, for models served with their `mmproj` file. Clef 2, which
  is built like Qwen 4 Exp, and Clef Omni, like Qwen3-Omni, run. Qwen 4 Exp
  itself takes images now, which it refused.
- **The Carbon models run**, which read and write DNA. What stands between
  `<dna>` and `</dna>` is cut into pieces of six bases, each a token.
- Spaces go before words where a file says it, as files made since the end of
  November 2026 can: before the prompt alone, or before every word. mmBERT has
  one before every word, and its texts were read without them.
- Tokens that a model's file says are never to be written, as files of Gemma 4
  and MiniMax do, are never picked. Models whose images bring rows for several
  layers, such as Qwen3-Omni, take sounds, which they refused.
- **GroveMoE answers rightly.** Its second set of experts read what the first
  had put out, where it was trained to read what came into the block. That was
  wrong in every version so far.
- EXAONE 4 has its window in every file that names one, Llama 4's files may say
  which layers rotate, and Apertus 1.5 scores the first of its tokens only.
  Falcon, MPT, GPT-NeoX (Pythia) and Spark 2.5 compute the GELU that they were
  trained with, where an approximation of it moved their logits a little.
- **Photos and sounds are read 1.1 to 3.3 times as fast** on the CPU, and faster
  than llama.cpp reads them on all 16 encoders measured, 1.46 times on average.
  Qwen3-ASR takes 138 ms for 11 seconds of speech on 8 cores of an i7-14700K,
  from 293, and Gemma 4 507 ms for a photo, from 898. Attention, convolutions,
  activations and norms run on the vector kernels and on all threads now, and
  what an encoder makes is the same as before.
- **Speech is made up to 1.7 times as fast**: ZONOS3 and Pocket TTS take 30
  percent less time than in 0.8.3, Kokoro 25 and tiny-voca 40. All ten models
  measured are ahead of llama.cpp now, ZONOS3 and VoxCPM2 too.
- **Gaps in code are filled**, for editors that write at the cursor. `/infill`
  takes the requests of llama.vim and other plugins for llama.cpp's server, and
  OpenAI's completions and Ollama's `/api/generate` take a `suffix`. The
  sampling step `infill`, which ends an answer in time, is there too.
- **llama.cpp's own API**, with its fields and answers: `/completion`,
  `/embedding` and the others, next to OpenAI's, Anthropic's and Ollama's.
  `/embeddings` without `/v1` answers in llama.cpp's shape now.
- A request for plain completions may have several prompts, as texts or as
  tokens, which are answered at the same time.
- The chances of tokens can be those after the sampling steps
  (`post_sampling_probs`). For 55 settings, the odds are llama.cpp's within
  0.4 percent, which a new test keeps so.
- `usage` says how many tokens of a prompt were in the context already.
- Llama 4 gets its images in the tiles of Meta's own processor: up to 16, in
  the grid that enlarges the image least.
- **The server speaks with every model that `smallm speak` has**, at
  `/v1/audio/speech` and at llama.cpp's `/tts`. A request chooses the voice,
  the language, the pace and the loudness, or sends a recording to clone. The
  sound is sent as it is made when the request asks for a stream: the first of
  ZONOS3's after a quarter of a second on 8 cores of an i7-14700K, where the
  whole takes 1.1. `smallm speak -o - --stream` does the same into a pipe.
- **Soprano reads numbers, dates, times, money, units and abbreviations.**
  "Dr. Smith paid $2.5 million on 1/15/2026" reaches it in the words that it
  learned from. It used to stumble over anything but plain words.
- **ZONOS3 speaks at another pace or loudness** with `--speed` and
  `--loudness`.
- `GET /props` says what a model can do, as llama.cpp's server does, and
  `/v1/models` what goes into it and comes out. A form may name one of several
  models.
- **Fish S2 Pro says texts of any length**, in parts that each follow the
  earlier ones, with several speakers in a text: `<|speaker:0|>`,
  `<|speaker:1|>` and so on before what each says. It used to stop after 48
  seconds. Between two parts, Drama 3's codec now goes on where it was.
- **Text is composed where a model's own tokenizer does so.** An `e` and an
  accent after it reach Qwen, OLMo, Command R, MiniMax, ModernBERT and a dozen
  other families as `é`, which is how they were trained. File names on a Mac
  are written apart, for one. Unigram files that ask for it load now.
  llama.cpp composes for those and for Raon.
- **LFM3-Omni answers aloud**: `smallm run LFM3-Omni-2B --speech answer.wav`
  has it write an answer and say it, by turns of about a second. The question may
  be a recording (`--audio`), and `--session` keeps the conversation going. On 8
  cores of an i7-14700K a second of the answer takes about 0.55 seconds.
- **Conversations in real time**, at `/v1/realtime` of `smallm serve`, with the
  events of OpenAI's Realtime API over a WebSocket. LFM3-Omni hears a question
  and answers aloud, with the first sound after 0.3 seconds on 8 cores of an
  i7-14700K. Other models talk in text. Hibiki interprets while someone still
  speaks. With `?intent=transcription` every sound is written down.
- **What someone says is written down while they say it**, by Voxtral Realtime and
  LFM3-Audio, for as long as they speak. `smallm run --audio -` hears a WAV that
  is still being recorded, from `arecord` for one, and
  `/v1/realtime?intent=transcription` sends the text as it comes, as llama.cpp's
  server does. LFM3-Audio needs a quarter of the time that the sound lasts, on 8
  cores of an i7-14700K. It keeps its context where llama.cpp starts anew every
  30 seconds, and it keeps the language of French and German speakers more often.
- Both models write down recordings longer than their context, on the command line
  and at `/v1/audio/transcriptions`, which knows Voxtral Realtime now.
- **Models that learned to transcribe do it better**, since they are asked in the
  words they learned. LFM2.5-Audio used to chat about a recording and writes it
  down now. Qwen3-ASR's transcripts have no `language English<asr_text>` before
  them, and it takes the `language` of a request. The most likely words are
  written, unless a request or `--temp` sets a temperature.
- `/v1/audio/transcriptions` streams the text as it is written, with `stream`,
  and says how many tokens it took.
- **LFM3-Omni speaks 18 languages**, in a female or a male voice, with
  `--lang` and `--voice`.
- **Qwen3-TTS clones a voice better when it knows the words** of the recording:
  `--voice-text`, and `speaker_ref_text` in a request. Its `mmproj` file needs
  the encoder for them, which the older ones do not have.
- **Hibiki translates speech as it hears it**: `smallm speak hibiki-1b --audio
  talk.wav` prints in English what someone says in French, and says it. A
  recording may be as long as it likes. Moshi answers a recording in the same
  way.
- **Chatterbox Turbo says texts of any length**, a few sentences at a time. It
  used to stop after 40 seconds. A stream of it has a sentence at a time: the
  first of four after 1.5 s, where all of them take 5.1.
- RISC-V's vectors take NVFP4, Q1_0 and Q2_0 as well now, so every weight
  format has kernels for them.
- **Models that are not in memory yet start sooner** on Linux and Android, since
  their weights are read ahead. From an NVMe drive the first token of Llama 3.2
  1B comes after 0.22 seconds in place of 0.28, and ERNIE 4.5 0.3B's after 0.08
  in place of 0.16.
- **`--mlock` works on Windows.**
- **A request chooses its LoRA adapters.** `lora` in a request says how much of
  each it wants, and `/lora-adapters` shows and sets what holds for the others,
  as in llama.cpp's server. Conversations keep their contexts apart by it. The
  library has `Session::set_adapters`, and the C API
  `smallm_session_set_adapters`.
- **Adapters that tokens turn on** (aLoRA) start where the prompt has their
  tokens last, and the text before stays in the context. Adapters may change the
  embeddings of tokens and the matrices of experts too.
- **Calls of tools are streamed while the model writes them**, in OpenAI's and
  Anthropic's APIs and in realtime sessions: the name at once, and then the
  arguments piece by piece, whatever notation the model has. They came in one
  piece at the end, which on a small board can be minutes after the start.
- **Calls of tools fit the tools, whatever notation the model has.** From its
  first word on, a call is held to the names of the tools, to the arguments that
  are required and to the type of each value. That was so for calls in JSON. Now
  it is for LFM3, Qwen3-Coder, GLM, LFM2, Gemma 4, gpt-oss, Inkling and the
  others as well. LFM3 and Gemma 4 used to give a text where a tool wants a list.
- `tool_choice` makes gpt-oss and Inkling call a tool too. One that names a tool
  allows calls of that tool alone, and OpenAI's `allowed_tools` works in chats as
  well. With `parallel_tool_calls` off, an answer ends after its first call.
- A call that the token limit cuts off comes as far as it was written, as in a
  stream. It came as text, with the model's markers in it.
- With 13 of the 77 chat templates in llama.cpp's repository, some calls were
  misread or missed: every call of Solar Open and GigaChat 3, a second one after
  one without arguments (DeepSeek V3.2 and V4, MiniMax M2, K2 Horizon), and lists
  or booleans (Kimi K3, Seed-OSS, MiniCPM5). All of them are read now.
- **A chat keeps what the model thought**, and the model sees it again where
  its template asks for that. LFM3, GLM-4.7 and others have a switch for it,
  which is on now, as in llama.cpp. Such a chat goes on without reading the last
  answer again. `--chat-template-kwargs '{"preserve_reasoning": false}'` turns
  it off.
- **Grammars can ask for tokens**, by name or number: `<think>`,
  `<[1000,1005-1010]>`, or `!</think>` for any other. One that has the tokens
  around a model's reasoning holds the reasoning as well, and quoted control
  tokens such as `"<|channel|>final<|message|>"` are met by the tokens. With
  `grammar_lazy` and `grammar_triggers`, a grammar holds from a token or a word
  on, and `preserved_tokens` are shown, as in llama.cpp's server.
- Models in 8-bit floats (F8_E4M3) run, as `convert_hf_to_gguf.py` writes them
  from checkpoints in FP8.
- **OpenAI's Responses API**, at `/v1/responses`, for coding agents and other
  clients that speak that one: conversations as items, tools, images, reasoning
  that can go back with the next request, JSON schemas, and streams with an event
  for each step. `/v1/responses/input_tokens` counts a request's tokens.
- `usage` in OpenAI's chats says how many tokens were reasoning, and
  `reasoning_effort` takes `xhigh` and `max`. Whether a tool's schema is `strict`
  is not shown to the model any more, which never learned what that means.
- **System messages may stand anywhere in a chat**, as programs that work with
  tools send them. 18 of the 77 chat templates in llama.cpp's repository refused
  a second one or left one out without a word, among them those of Qwen3.5,
  Mistral, DeepSeek R1 and gpt-oss.
- Chats with K2 Horizon go on after the first answer, which its template refused.
  What it thinks is told from what it answers, and its calls of tools are read.
- **`smallm perplexity` asks questions**: HellaSwag's, WinoGrande's, and those of
  MMLU, ARC and TruthfulQA, or one's own as lines of JSON. It also measures the KL
  divergence, which says what quantizing cost a model (`--save-logits`,
  `--kl-divergence`). The files are llama.cpp's, and so are the results.
- **Muse Glimmer and Muse Spark** say to whom each message goes, and the engine
  reads that now: what they think stays out of the answer, and their calls of
  tools are read, streamed and held to the tools. Muse Glimmer 1.5 sees images,
  through its own encoder.
- Muse Glimmer reads a photo in 6.3 seconds on 8 cores of an i7-14700K, where it
  took 62. Its network puts out many numbers next to zero, which processors are
  slow to multiply. They are zero now, which no result shows.
- Prompts for Muse Glimmer begin with its beginning token. Its files name one,
  and SmaLLM left it out, as Inkling 2, whose text splits the same way, has none.
- Tokenizers of the `qwen4` and `bilge` families.
- **Three more kinds of draft models**, which are made for one big model and guess
  its next tokens: DFlash 2, DSpark and LiLiCorr. `--model-draft` takes them. On 8
  cores of an i7-14700K, Muse Glimmer 1.5 writes code at 4.5 tokens a second with
  its own draft model and at 2.5 alone. Reckoned from the times of single steps,
  six answers of LFM2.5 1.2B come twice as fast, and those of LFM3 1.7B and
  MiniCPM5 2B 1.6 times. The answers are the same byte for byte.
- **A draft model guesses as far as it pays.** What its work and its guesses take
  is measured while it runs, and how sure it may be of itself. It rests where it
  costs more than it wins, and what stood in the context before is guessed where
  that wins more. By the same reckoning, those answers take 12 to 17 percent less
  time than with the fixed threshold of before.
- **Qwen3.5, Granite 4 H, Falcon-H1, Mamba and RWKV guess ahead too.** Their
  recurrent states cannot take a token back, so they used to write one at a
  time. An answer that repeats much of its prompt comes 1.1 to 6 times as fast.
  Qwen3.5 0.8B returned one file with a small change at 328 tokens a second on an
  i7-14700K, where it wrote 71 before. The text is the same.
- **Models that bring a block to guess with use it.** Many files of Qwen3.5,
  3.6 and 3.8 have one after their last block, for multi-token prediction. Over
  eight questions Qwen3.5 0.8B writes 1.6 times as fast with it and 2B 1.7 times,
  on an i7-14700K with other work to do. Code and edits come 2 to 4 times as
  fast, and some chats no faster. The text is the same, and images may be in it.
  It needs no option, and `--draft-max 0` turns it off. Where the block has a
  file of its own (`mtp-*.gguf`), `--model-draft` takes that. In C there is
  `smallm_session_use_predictor`, and `use_predictor` in Python.
- **Draft models help several conversations at once.** Each used to fall out of
  step with the others, which made two of them slower than without. They take
  turns now. They also go on guessing after a conversation is loaded from a file,
  and after a start that it shares with another.
- **Up to 15 tokens are guessed at a time**, up from 6. Reckoned from the
  times of single steps, answers that copy much of their prompt, as edits do,
  come 14 percent faster with LFM2.5 1.2B and its draft model, and other answers
  7 percent. `--draft-max` sets another limit. Inkling 2 guesses from its context
  now too, which it never did.
- **Up to 16 conversations share a batch** on the CPU, up from 7. Sixteen
  at once get 396 tokens a second together from LFM2.5 1.2B on an i7-14700K, from
  246 before, and 471 from Qwen3 0.6B, from 365. Their answers are still the same
  to the last bit whatever else runs. Live transcripts take part in that.
- **`--think max`** asks for the most effort that a model's template knows, as
  `reasoning_effort` with `xhigh` or `max` does in a request. Muse and Inkling 2
  have levels above high. `--think off` is the least for Muse Glimmer, which
  always thinks.
- **Templates that show a model the JSON it is asked for** get the schema: Muse,
  DeepSeek V4, Kimi K3, Command A+ and Solar Open. Muse Glimmer thinks for 62
  tokens before such an answer, where it thought for over 900 without.
- **JSON and grammars hold in a chat with a model that is not to think**, as
  Qwen3.5's small models by default, and LFM3 with `--think off`. No answer came:
  the model could open its reasoning all the same, and wrote empty thoughts until
  the limit.
- **Q4_1, Q5_1, Q1_0, TQ1_0 and TQ2_0 read prompts 1.2 to 1.4 times as fast** on
  an i7-14700K, where their weights are unpacked by vectors now, and TQ1_0 writes
  1.7 times as fast. On ARM the two ternary formats have kernels of their own, and
  all five the faster unpacking.
- A file that a model writes with a call keeps the line break at its end, in the
  16 notations that put values between tags without lines of their own.
- An argument that is not valid UTF-8 is refused with a message. It used to
  crash the program.

## 0.8.3 - 2026-12-22

- **Songs.** YuE2 and MiniMax Music 3 sing with `smallm speak`, in stereo, in
  a style and with words that you give them. YuE2 writes the score first,
  which `--score` keeps in ABC notation, or sings one of yours. With the
  weights in 32-bit floats in both engines, every code of a song is
  llama.cpp's, and the waves agree to 74 dB for YuE2 and 97 dB for MiniMax
  Music 3. A second of song is about 7 seconds of work for YuE2 on 8 cores of
  an i7-14700K, and over a minute for MiniMax Music 3.
- **Drama 3 and tiny-voca speak.** Drama 3 says texts of any length, with up
  to 16 speakers in them. tiny-voca makes speech over a hundred times as fast
  as it is heard. With them SmaLLM runs all 14 of llama.cpp's synthesizers,
  and all 99 kinds of its encoder files.
- **More voices to clone.** `--voice` takes a recording for Fish S2 Pro,
  Drama 3 and Chatterbox Turbo too. `--voice-text` gives the first two the
  words of the recording, which brings them closer to the voice.
- **`--steps` and `--guidance`** set how YuE2, MiniMax Music 3 and VoxCPM2 turn
  noise into sound: how many steps they take, and how far they are steered
  toward the text.
- **Prompts of models in 16-bit and 32-bit floats are read twice as fast.**
  Blocks of their rows stay in the cache while four tokens at once meet them.
  Qwen2.5 0.5B reads 1,100 to 1,200 tokens per second on 8 cores of the
  i7-14700K, from about 530, and llama.cpp reads 660 to 730. On one thread it
  writes 16 to 18 percent faster.
- **RISC-V vectors.** CPUs with version 1.0 of the vector extension get
  kernels of their own: rows of 25 of the 28 weight formats, attention, the
  gates, softmax, and tiles of all formats for prompts, which meet four tokens
  at once. One program serves registers of any size and finds them when it
  starts. QEMU holds every kernel to the portable one at 128, 256, 512 and
  1024 bits. How fast they are waits for a board.
- **Programs for the BSDs and illumos.** Releases have one for FreeBSD,
  OpenBSD and NetBSD, for x86-64 and for ARM64 boards, and for DragonFly BSD
  and illumos on x86-64. `install.sh` takes them, where it built from source
  before. Each runs on its system before it is released.
- **A program for ARMv6.** The first Raspberry Pi and the Zero get a
  ready-made one. They have too little memory to build it.
- **Tested in more places.** CI runs the BSDs on ARM64, FreeBSD on RISC-V,
  OpenIndiana, Solaris, Haiku and Android, and LoongArch, POWER, ARMv6, 32-bit
  x86, and x86-64 as it was in 2006. [PLATFORMS.md](docs/PLATFORMS.md) says
  what is tested where. A big-endian machine is refused when SmaLLM is built,
  since it would read every weight wrong.
- **An installer for more systems.** CI runs `install.sh` on nine Linux
  distributions, which found three faults: it ended in an error where `SHELL`
  is not set, as in a container, and it could not install on an image without
  `tar` and `gzip`, or on Arch Linux before its first `pacman -Sy`. It knows the
  packages of OpenIndiana, Solaris and Haiku, and names the right file for the
  path in the shells of the BSDs. `SMALLM_RELEASES` takes a release from a
  folder or a mirror, for a machine without internet.
- **Cores are counted on the BSDs and illumos.** Half of the hardware threads
  was the guess there, which left half of the cores idle on CPUs that run one
  thread each, and always on OpenBSD.
- **For the library.** `speech::Voice::clone_voice_saying` takes the words of a
  recording, `Spoken::score` has a song's score, and `Voice::context` the
  context that a session needs for a song. `Session::logits_among` scores a
  few ranges of tokens alone, and `Session::eval_hidden_pair` reads the same
  rows in two sessions as one batch.

## 0.8.2 - 2026-12-20

- **Eight more speech models.** Kokoro, Pocket TTS, Qwen3-TTS, VoxCPM2,
  ZONOS3, Chatterbox Turbo and Fish S2 Pro say a text with `smallm speak`,
  through the synthesizer of their mmproj file, and Moshi's Hibiki listens
  and answers through the library (`speech::Listener`). SmaLLM runs 10 of
  llama.cpp's 14 synthesizers now, and 15 of its 21 kinds of speech files.
- **Choose who speaks.** `--voice` takes the name of a voice in the file, or
  a WAV file of someone speaking, whose voice Pocket TTS, Qwen3-TTS, VoxCPM2
  and ZONOS3 clone. `--lang` sets the language for Kokoro, Qwen3-TTS and
  ZONOS3, and `--speed` the pace for Kokoro. Kokoro and ZONOS3 write numbers,
  money, times and dates out as words. In the library, `speech::Voice` has
  the same for every model: `voices`, `set_voice`, `clone_voice`,
  `set_language` and `set_speed`.
- **The same speech as llama.cpp's.** With the weights in 32-bit floats in
  both engines, Qwen3-TTS, ZONOS3 and Chatterbox Turbo write llama.cpp's
  codes to the last one, and their waves agree to 65 dB and better. Hibiki
  answers with the same words, and Kokoro, Pocket TTS and VoxCPM2 speak
  exactly as long. Qwen3-ASR writes a sentence said by each of the seven
  back word for word. On eight cores of an i7-14700K, five of the seven are
  1.2 to 2.2 times as fast as llama.cpp, and ZONOS3 and VoxCPM2 take about
  12 percent longer ([BENCHMARKS.md](docs/BENCHMARKS.md)).
- **As the models do it.** Where llama.cpp departs from a model's own code,
  SmaLLM follows the model: how Fish S2 Pro and Chatterbox Turbo draw their
  codes, the temperature of Qwen3-TTS's code predictor, and the exact GELU
  in Moshi's codec and Qwen3-TTS's decoder.
- **Images are resized in Pillow 13's order.** Pillow 13.0 resizes an image
  down before across where it loses more than twice as many lines as
  columns, and the encoders that follow Pillow now do the same, byte for
  byte. It changes tall images that shrink a lot, by a few levels in some
  pixels. Models released before October 2026 were trained with the old
  order, which llama.cpp keeps.
- **FreeBSD, OpenBSD, NetBSD, DragonFly BSD and illumos.** `install.sh`
  works on them, with the program each has for downloads and its own
  packages, and builds SmaLLM from source there. CI runs every test on
  them, in virtual machines. The width of the terminal is right on illumos,
  Solaris, Haiku and Linux on POWER, which number that request their own
  way.

## 0.8.1 - 2026-12-15

- **Soprano speaks.** A text-to-speech model may keep its synthesizer in
  its mmproj file, as llama.cpp's `llama-tts` runs it, and `smallm speak`
  takes such a file with `--mmproj` or finds it beside the model. Soprano's
  Qwen3 of 80 million parameters writes speech tokens, and the hidden state
  that chose each goes through its Vocos decoder, 2,048 samples a token at
  32 kHz. As Soprano's own code does and llama.cpp does not, a long text is
  spoken a sentence at a time, each token is the most likely one after a
  penalty on those said already, and the first and last bin of each
  spectrum are dropped. Its tokens are llama.cpp's, its waves of the same
  states agree with llama.cpp's to 110 dB, and a paragraph of 29 seconds,
  said in 2.3 seconds on six efficiency cores of an i7-14700K, comes back
  word for word through Qwen3-ASR. Files that make sound open beside their
  encoders, `smallm info` names their synthesizers, and the others that
  llama.cpp has have what they share: its random numbers to the bit, WAV
  files of two channels, the inverse STFT, and `tools/reference/gen.c`.
- **LFM3 speaks.** LFM3-Omni's synthesizer is in its mmproj file. After
  each step of the language model, a depth decoder of three LFM3 layers
  picks the codes of a frame of speech, its twelve codebooks revealed four
  at a time in a random order, and the model reads the frame back as a row.
  A liquid codec makes each frame 80 ms of sound at 24 kHz, a frame at a
  time: short convolutions and attention to the rows before each, then an
  inverse STFT. The prompt is the model's "tts" chat template, and the
  order of the codebooks comes from `std::shuffle`, ported from libstdc++,
  so that a seed draws llama.cpp's orders. From llama.cpp's states, every
  code of a sentence is llama.cpp's and the waves agree to 117 dB. Rows
  stay floats against the Q8_0 weights, through a multiply for a few rows
  about as fast as llama.cpp's 8-bit rows. A paragraph of 14 seconds is said
  in 6.4 seconds on four cores of an i7-14700K, where llama.cpp takes 13.4,
  and comes back through GLM-ASR as written, but for a word that sounds the
  same. Where llama.cpp's draws depart from LFM3-Omni's own code, for a
  code of no weight and a penalty below one, the engine follows the model.
- **Youtu-VL sees.** Its encoder puts SigLIP 2's blocks, with layer norms
  and GELU networks, in Qwen2.5-VL's windows of squares, and the four blocks
  its file lists see the whole image. Its merger starts with an RMS norm. The
  image is sized and resized as Tencent's processor does it, with
  torchvision's smoothing as it shrinks, where llama.cpp resizes without
  smoothing. Its rows agree with llama.cpp's to 0.99999 and better, in 2.0
  and 6.5 seconds where llama.cpp takes 2.7 and 8.9 with its 8-bit rows and
  3.1 and 11.5 in floats, and Youtu-VL 4B reads the text of an image as
  llama.cpp does.
- **Phi-4-reasoning-vision sees.** Its encoder is SigLIP 2 at the image's
  own size, read at its second to last block, with the learned positions
  resized to the image and each patch mapped by a GELU network to the
  model's width. The image is sized as Microsoft's processor sizes it,
  keeping between 256 and 3,600 patches and no more than it had, and resized
  with Pillow's bilinear filter. llama.cpp sizes it as Qwen's processor does,
  without smoothing, and its projector's GELU is the tanh form where
  Microsoft's is exact. Its rows match a computation in double precision to
  1.000000, where llama.cpp's, in floats, leave one row of a photo at 0.98,
  and come in 2.7 and 10.3 seconds where llama.cpp takes 3.4 and 11.6.
- **Inkling 2 sees.** Its encoder is a ViT over the image at its own size,
  padded to whole squares of 2 by 2 patches, with a class row before the
  patches, learned positions resized to the image, layer scales and a 2D
  rope. The patches are merged in squares and mapped through an exact GELU
  network. Its rows agree with llama.cpp's to 0.99999, in 1.0 and 3.8
  seconds where llama.cpp takes 1.5 and 5.2 with its 8-bit rows and 2.0 and
  6.1 in floats.
- **Muse Glimmer sees.** Its encoder is a ViT of fifty blocks with a 2D rope,
  attending within windows of 32 by 32 patches but in every fourth block and
  the last, over the image stretched to the grid of squares nearest its shape.
  Its learned positions are resized with their height and width swapped, as
  Muse's trainer resizes them, and each square's patches are shuffled into one
  row, each channel's values together, before three maps with exact GELUs.
  Its rows match a computation in double precision to 1.000000, where
  llama.cpp's, in floats, leave rows of the test image of tiles at 0.98, and
  come in 12.3 and 35.4 seconds where llama.cpp takes 12.3 and 53.2 with its
  8-bit rows and 19.0 and 62.9 in floats.
- **Muse Spark hears.** Its encoder of sounds reads the waveform itself at 24
  kHz, no spectrogram: four stages fold 16, 6, 5 and 4 steps of time into
  one, each with blocks of a causal depthwise convolution, an RMS norm and an
  exact GELU network, a row for every 80 milliseconds. Sounds are resampled
  to the rate their encoder hears at, 24 kHz for this one. Its rows agree
  with llama.cpp's to 1.000000, as fast as llama.cpp's with its 8-bit rows.
  Muse Spark sees through Muse Glimmer's encoder.
- **DeepSeek-V4.1 sees.** Its encoder is a ViT at the image's own size with
  RMS norms, gated SiLU networks and Qwen's 2D rope, over the image padded
  with gray as Pillow pads it and its pixels rounded to bfloat16, as
  DeepSeek's code does. Its aligner merges squares of 3 by 3 patches through
  an exact GELU network, and the rows come in a block: a start row, each
  line with a newline row after it, an end row, the three from the file. Its
  rows match llama.cpp's to 1.000000, in 3.0 and 12.7 seconds where
  llama.cpp takes 3.8 and 23.4.
- **Step3-VL sees.** Its image is cut into windows of 504 pixels and an
  overview of 728, as StepFun's processor cuts it, and stretched with
  torchvision's antialiased bilinear filter. A ViT with learned positions
  and a 2D rope reads each square, and two convolutions of 3 by 3 shrink
  each side by 4. The positions shrink to a window's 36 patches a side with
  the plain bilinear filter, as StepFun's code resizes them, where llama.cpp
  smooths them as well. Its rows match StepFun's code run in double
  precision to 1.000000, where llama.cpp's leave rows of the windows at
  0.88.
- **GLM-5.3-Flash sees.** Its encoder is GLM-4V's without the norm or the
  learned positions, with norms of the queries and keys and gated networks
  that clamp what they read. The image goes at the top left of a black
  canvas of whole squares, shrunk only to fit with torchvision's bicubic
  filter, as its processor puts it. Its rows match the model's code run in
  double precision to 1.000000. llama.cpp's convolution rounds the pixels
  to 16 bits, which leaves faint rows at 0.87.
- **MiniMax-M3 sees.** The image is stretched with torchvision's bicubic
  filter to whole squares of 2 by 2 patches, as its processor resizes it.
  Two kernels read each patch, as the model's 3D convolution reads the
  image as two frames. A ViT with a rope on part of each head and two exact
  GELU networks, one for each patch and one for each square, make the rows.
  They match the model's code run in double precision to 1.000000, where
  llama.cpp's, rounded to 16 bits at the convolution, leave a faint row of
  the test image of tiles at 0.98.
- **Reka Edge sees.** Its encoder is a ConvNeXt V2 over at most 4 tiles and
  the whole image, cut as MiniCPM-V's processor cuts its slices and
  stretched to 512 pixels with Pillow's bicubic filter, and each piece's 16
  by 16 places are averaged in squares of 2 by 2 into 64 rows. Its layer
  norms take the model's epsilon, where llama.cpp takes the file's, and
  llama.cpp reads every image as one piece. Its rows match Reka's code run
  in double precision to 1.000000, and llama.cpp's on the same pieces to
  1.000000. The pieces are cut as Pillow 12 cuts them, which the model was
  released with. Pillow 13 resizes some shapes in the other order, which
  moves their pixels by a few levels.
- **VibeVoice-ASR hears.** Its two causal ConvNeXt towers read the waveform
  at 24 kHz, an acoustic and a semantic one, and their connectors' rows are
  summed. Sounds are brought to -25 dBFS as its processor does, without the
  floor llama.cpp adds. Its rows agree with llama.cpp's to 0.99999.
- **dots3-note sees and hears.** Its encoder of images is dots.ocr's ViT
  with experts in its later blocks, sized with Python's rounding. Its
  encoder of sounds is three convolutions over a mel spectrogram and a ViT
  with a rope over half of each head. Its rows of images and of sounds agree
  with llama.cpp's to 0.99999 and better.
- **MiniCPM-V 4.7 sees.** Its image and slices are placed on one canvas as
  its model places them, with the markers between them, the line break after
  the image counted as part of it. Its rows agree with llama.cpp's to
  0.99999.
- **Voxtral Realtime transcribes as it hears.** `smallm run --audio` with it
  prints what was said: its encoder reads the sound in stretches, keeping
  the keys and values of the stretches before, and the language model, which
  lags 6 rows behind the sound, reads the sum of each row of sound and the
  last token. It writes the words llama.cpp's realtime stream writes.
- **Nemotron Transcribe hears**, with its encoder of speakers and the cache
  NeMo keeps of them. Its rows match llama.cpp's to 1.000000.
- **SenseNova U1 sees.** Its model reads images in its language model: two
  convolutions make the rows, which turn by their place before the second,
  and the language model turns the second half of each head by their line
  and column while they share one place and see each other both ways. The
  image is sized as the model's chat code sizes it, 512 by 512 pixels at
  least, rounding halves to even, and stretched to that size. The GELU is
  the exact one. llama.cpp pads the image to its sides, allows smaller ones
  and takes the tanh GELU. Its rows match llama.cpp's, patched to follow the
  model, to 1.000000, and so do the logits of two of its blocks after an
  image.
- **DeepSeek-V4 sees**, through V4.1's encoder with V4's planning and its
  block of rows, pairs of lines read a column at a time. Its pixels are
  rounded to bfloat16 as DeepSeek's code rounds them. Its rows match
  llama.cpp's to 1.000000.
- **DeepSeek V4 and V4.1 read images.** Their rows choose experts with a
  bias of their own (`exp_probs_b_vl`), also in V4's layers that route a
  token by its id. V4's block sees itself both ways, its window reaching
  back to the block's start, and pad rows before it bring its start to a
  multiple of four places, as DeepSeek's code places it, counting the start
  token, which llama.cpp leaves out. Engram gives an image nothing and V4.1
  hashes nothing across it. On small random models the logits after an
  image match llama.cpp's to 1.000000, except where llama.cpp lets V4's pad
  rows see the image after them.
- **Command A sees.** SigLIP on tiles of 512 and a thumbnail, as Cohere's
  processor cuts them with torchvision's filter, a pixel shuffle and a gated
  SiLU network. Its rows agree with llama.cpp's to 0.99999.
- **Hy4 sees.** HunyuanOCR's encoder without the last map, resized with
  torchvision's filter. Its blocks' GELU is the tanh form its training
  fused, the merger's the exact one. Its rows match llama.cpp's to 1.000000.
- **Hy4 Flash reads images.** Its latent attention turns them by M-RoPE,
  line and column taking turns pair by pair, and its Engram hashes an
  image's places as its placeholder token in the n-grams after it, as
  Tencent's code does, where llama.cpp pads them. Its windows and its
  indexer's blocks go by the order of the rows, as Tencent's code builds
  them, where llama.cpp goes by places, which an image's rows share. On a
  small random model whose window and indexer see everything, the logits
  after an image match llama.cpp's to 1.000000.
- **MiMo-V2.5 sees and hears.** Its ViT has grouped heads, and most blocks
  attend within a band of 64 rows, some of them with the image's squares
  turned to columns. Its sinks are added to the first row's score as its
  code adds them, where llama.cpp makes them an extra key, and its merger
  has its biases and an exact GELU. Its rows of images agree with
  llama.cpp's to 0.99999. Its encoder of sounds is MiMo's audio tokenizer:
  a causal encoder, a residual quantizer of 20 codebooks, the codes' rows
  summed and a small Qwen2 over groups of four. Its blocks agree with
  llama.cpp's to 1.000000, but their values reach 12,000, and where
  rounding tips a near tie the quantizer picks another code, so the rows
  agree to 0.97.
- **Nemotron 3.5 Omni sees**, through Nemotron's encoder at the image's own
  size. No weights are published: tested against llama.cpp on the Nano
  Omni's weights, to 0.99999.
- **CogVLM sees.** EVA2-CLIP with its norms after attention and the network,
  the class row first, and a gated network. The language model reads the
  rows with its visual experts, with every patch at one place, as the model
  does. llama.cpp pads the image to a square where the model stretches it,
  puts the class row last, takes quick GELUs and gives every row a place of
  its own. Its rows match llama.cpp's to 1.000000, and against THUDM's own
  code the rows agree to 0.99998 and the logits of two of its blocks after
  an image to 1.000000.
- **CogVLM2 sees.** Its encoder joins squares of 2 by 2 patches with a
  convolution, and its language model (Llama 3) shares keys among query
  heads, with a bias on its visual experts' map and a rope base of 500,000.
  llama.cpp's converter drops the convolution and the visual experts, and
  its model reads neither the key heads nor the base: the converter fix is
  in `tools/reference/standard.patch`. Against THUDM's own code its rows
  agree to 0.99998 and the logits of two of its blocks after an image to
  1.000000.
- **Gemma 3n hears.** Its encoder of sounds, which llama.cpp has no graph
  for: a log-mel spectrogram with HTK's scale, two convolutions with
  cumulative group norms, twelve Conformer blocks with a relative position
  term and a softcap, every fourth row kept, and the embedder of Gemma 3n.
  Its rows match transformers' Gemma 3n to 1.000000.
- **Qwen3-VL and Qwen3.5 turn every pair.** In M-RoPE's interleaved form,
  the pairs past the line's and the column's turns go by the time, as
  Qwen's code turns them. llama.cpp holds two of them still. The change is
  in the slowest pairs and below a tenth of a radian at 256K places.

## 0.8.0 - 2026-12-14

- **GPT-J.** llama.cpp names the architecture but has no graph for it, so
  SmaLLM's follows Hugging Face's: attention and the network side by side
  behind one LayerNorm, the first 64 dimensions of each head rotated in
  pairs. Its logits match transformers' own GPT-J on a small random model to
  a ten-thousandth, and the one GPT-J file in GGUF, AI BunCho's Japanese
  novel model of 6B, writes the same text on the CPU and on GPUs (94 tokens a
  second on an RTX 5060 Ti). Files made for a fork of llama.cpp in 2023 name
  some tensors as Hugging Face does, and are read as they are. GPT-J adds no
  token at the start of a text unless its file says to, as it was trained.
  That is 182 of the 183 architectures that llama.cpp b12870 names.
- **Encoders keep their rows as floats.** The maps of every encoder of
  images and sounds meet their rows as floats now, with quantized weights
  turned into floats as they are packed. Rounded to 8 bits first, as
  llama.cpp rounds them for a quantized encoder and as SmaLLM did, 31 of 51
  encoders tried in Q8_0 had a row of a photo or a sound under 0.95 of the
  float row: LLaVA 1.5's at -0.02, Pixtral's at -0.04, Llama 4's at 0.08
  and Qwen2.5-Omni's at 0.21. Ollama keeps the weights of encoders
  unquantized for the same reason, in files twice the size. Floats take
  about twice the time of 8-bit rows, and SmaLLM still encodes 1.3 to 1.7
  times as fast as llama.cpp computing in floats from the same weights.
  Against llama.cpp's 8-bit rows it takes from 28 percent less time (Kimi
  K2.5's tiles) to 36 percent more (Nemotron's photo), on eight cores.
- **LFM2-VL sees.** Its encoder is SigLIP 2 at the image's own size, which
  is found as `Lfm2VlImageProcessor` finds it and resized as torchvision
  resizes, with the learned positions resized to the image. A large image is
  also cut into tiles of 512 pixels, each after the text that names its row
  and column, and a thumbnail of the whole. The prompt is llama.cpp's to the
  token, and the logits after it agree with llama.cpp's to a cosine of
  0.9998. Qwen2.5-Omni sees too: its files misstate the width of the
  encoder's networks, which are now taken from the tensors.
- **Gemma 4 sees.** Its encoder keeps the image's shape, between 70 and
  1,120 squares of 3 by 3 patches, and gives each patch a learned position
  for its column and one for its line. Its blocks have RMS norms around
  attention and the network, norms of queries and keys, values normalized
  without gains, unscaled scores, and every map clamped to the limits the
  file gives, and the queries and keys turn by column in one half of a head
  and by line in the other. The logits after a prompt with an image agree
  with llama.cpp's to a cosine of 0.9995. The vision transformer that the
  encoders share has these parts for any file that has them, as llama.cpp's
  `build_vit` does: norms of queries and keys, norms after attention and the
  network, layer scales, and clamps.
- **InternVL sees.** An image larger than a tile of 448 pixels is fitted into
  the grid of one to twelve tiles that keeps most of it, as llama.cpp picks
  it, and the tiles and the whole image are read by InternViT, whose blocks
  have layer scales. The logits after a prompt with an image agree with
  llama.cpp's to 0.9995, the same top token.
- **Qwen3-ASR hears.** Its spectrogram is Whisper's, centered and without
  the silence after the sound, read 800 frames at a time. Three convolutions
  over chunks of 100 frames, positions that start again in every chunk, and
  the encoder's blocks follow. Its rows agree with llama.cpp's to a cosine of
  1.000000, and it writes down what it hears as llama.cpp does.
- **dots.ocr reads.** Its encoder is read as PaddleOCR-VL's is, with a
  stretched image, RMS norms, no learned positions and an exact GELU. Its
  42 blocks are sensitive to rounding: with 8-bit rows both engines ended
  0.989 from a computation in double precision. In floats its rows agree with
  llama.cpp's to 0.99999. It reads the text of an image as llama.cpp does.
- **PaddleOCR-VL reads.** Its encoder is SigLIP with resized learned
  positions and a 2D rope, and a layer norm and a merge of squares of 2 by 2
  rows before its network. Its rows agree with llama.cpp's to 0.9993 and
  better, in about three quarters of llama.cpp's time, and it reads the text
  of an image as llama.cpp does.
- **Kimi-VL sees.** MoonViT resizes its learned positions to the image as
  LFM2-VL's are resized, turns queries and keys by column and line, and
  merges squares of 2 by 2 rows. Its rows agree with llama.cpp's to 0.99999,
  in 2.1 and 6.8 seconds where llama.cpp takes 2.4 and 7.9 with its 8-bit
  rows and 3.2 and 9.8 in floats.
- **Mage-VL sees.** Its ViT turns queries and keys by a 3D rope in which the
  two numbers of a pair take angles of their own, as Microsoft's
  interleaved rotation meets its table of angles. Its rows match llama.cpp
  computing from the same weights in floats to 1.000000, where 8-bit rows
  leave one row of a small image at 0.71 of exact.
- **MiniCPM-V 4.6 sees.** Its SigLIP merges squares of 2 by 2 patches
  halfway through: each square attends to itself, and its four rows go
  through a network beside their mean, so the later blocks read a quarter
  of the rows. MiniCPM-OCR's merger follows. Its rows agree with llama.cpp's
  to 0.99999, in 2.1 and 3.5 seconds where llama.cpp takes 1.9 and 3.2 with
  its 8-bit rows and 2.7 and 4.6 in floats.
- **HunyuanOCR reads.** Its encoder is a ViT whose learned positions are
  resized as Tencent's code resizes them, and a projector of two
  convolutions with a newline row after each line and a learned row before
  and after the image. Its language model places the rows by column and line
  as well as in order (HunYuan's XD-RoPE), a new layout of media. It follows
  Tencent's code where llama.cpp departs from it: a bicubic resize, though
  the file's settings name Lanczos, and exact GELUs. Its rows match
  Tencent's code in double precision to 1.000000, and come 1.2 times as fast
  as llama.cpp's, which match it to 0.996.
- **DeepSeek-OCR reads.** Its encoder is SAM's ViT-B, whose blocks attend in
  windows of 14 by 14 patches but for four that see the whole image, with
  positions relative to the query added to the scores. Its output stands in
  for the patches of a CLIP ViT-L, and both are mapped side by side. An image
  larger than 640 pixels is read in two to nine tiles as well as whole. It
  follows DeepSeek's own code where llama.cpp departs from it: the tiles'
  learned positions are resized with smoothing and the class row keeps the
  first one (llama.cpp resizes the table along the wrong axes), SAM's GELU is
  exact, and the whole image is padded as Pillow pads it. Its rows match
  DeepSeek's code in double precision to 1.000000, and come 1.3 times as
  fast as llama.cpp's, which match it to 0.989. DeepSeek-OCR 2 reads too:
  the same SAM, read by a Qwen2 whose learned queries see SAM's places and
  the queries before them. Its rows match DeepSeek's code to 1.000000 as
  well, and come 1.06 to 1.09 times as fast as llama.cpp's.
- **MiniCPM-OCR 1.0 reads.** Its encoder is MiniCPM-V's SigLIP and slices,
  in sides of whole squares of 2 by 2 patches, and a merger of each square:
  a layer norm and a GELU network. Its processor stretches the slices'
  image, where llama.cpp pads it. Its rows agree with llama.cpp's with that
  fixed to 0.99998 on the tiles and the text and 0.9995 on the photo, where
  llama.cpp's own rows with and without flash attention agree to 0.9992 (its
  weights are in bfloat16), and it reads `text.png` as that build does.
- **Ling 3 VL sees.** Its encoder is Qwen3-VL's without the deepstack, with a
  layer norm of each patch before the merger. Its rows agree with
  llama.cpp's to 0.99998 on the tiles and 0.999995 on the photo, though the
  encoder is sensitive to rounding: llama.cpp's own rows with and without
  flash attention agree only to 0.990.
- **EXAONE 4.5 sees.** Its encoder is Qwen2.5-VL's with 8 heads of keys and
  values for 32 of queries. Its rows agree with llama.cpp's to 1.000000, and
  SmaLLM makes them in 5.0 and 16.6 seconds where llama.cpp takes 7.7 and
  25.9 on eight cores.
- **Kimi K3.1 sees.** Its encoder is Kimi K2.5's with RMS norms, heads of
  128 on rows of 1,024, its positions resized with ggml's plain bilinear
  filter, and a projector with an RMS norm after it, with the image's size
  in the text before its rows. The encoders' blocks can have heads of a
  width of their own and fewer heads of keys and values now. Its rows agree
  with llama.cpp's to 0.99996, and SmaLLM makes them in 2.3 and 11.3
  seconds where llama.cpp takes 3.4 and 15.3 on eight cores.
- **MiniCPM-V sees,** from 2.5 to 4.5, and MiniCPM-o 2.6. An image is read
  as MiniCPM-V's own processor reads it: whole, and in slices where it
  covers more than one slice of 448 pixels, with the image's number and
  MiniCPM-V's text around each piece. llama.cpp departs from the processor
  there: it slices any image wider or taller than a slice, stretches a
  smaller one to a square, pads the slices' image, rounds halves the other
  way and leaves out the number. Each piece goes through SigLIP with
  positions spread over a table of 70 by 70, and a resampler reads it with
  64 learned queries whose keys carry 2D sine positions. The rows of
  MiniCPM-V 2.6, 4 and 4.5 agree with llama.cpp's to 0.99998 and better,
  the sizes and grids with the processor's own code, and MiniCPM-V 4
  answers about the photo as llama.cpp with the processor's slicing does.
- **Granite Vision 4.1 sees.** Its encoder reads the whole image and the
  tiles of the best grid through SigLIP, and eight Q-Former streams read
  four of its blocks in windows of 8 by 8 patches with 4 by 4 queries each.
  A row is the eight streams side by side: the language model reads the
  first, and adds the other seven before the blocks its file names
  (`deepstack_mapping`), with only text scaled as llama.cpp does it. The
  rows agree with llama.cpp's to 0.999995 and better, and Granite Vision
  4.1 4B answers about the photo as llama.cpp does.
- **Granite Speech hears.** Its encoder is a Conformer whose attention, in
  blocks of 200 rows, adds a learned row for each distance (Shaw's relative
  positions), with a CTC head mapped back into the rows after the middle
  block, and a Q-Former that reads windows of 15 rows with three queries
  each. Its rows agree with llama.cpp's to 1.000000, SmaLLM makes them in
  0.63 seconds where llama.cpp takes 0.88, and Granite Speech 4.1 2B
  transcribes the sound as llama.cpp does.
- **Llama 4 sees.** Its images are cut into up to 3 by 3 tiles of 336
  pixels with the whole image after them, and each tile goes through a ViT
  with the class row last and a 2D rope, then a pixel shuffle and three
  maps. llama.cpp leaves out the last turn of Llama 4's pixel shuffle, so
  its rows read the squares of patches down each column, and the separators
  that Llama 4's processor writes between tiles. SmaLLM keeps both, as the
  model learned them. Its rows agree with those of llama.cpp with the
  shuffle fixed to 0.99998 on one tile and 0.9997 on five, about as close
  as llama.cpp's own rows with and without flash attention agree (0.9999),
  and SmaLLM makes them in 13.0 seconds where llama.cpp takes 19.2 on four
  cores.
- **GLM-4.1V to GLM-4.6V see.** Their encoder is built as Qwen's, with
  RMS norms and gated SiLU networks, a norm of the patches before learned
  positions resized with a bicubic filter, the image padded to keep its
  shape, and a merger that is a convolution of 2 by 2, a map, a layer norm,
  an exact GELU and a gated SiLU network. Its rows agree with llama.cpp's
  to 0.9996 and better, and with exact math in double precision to
  1.000000 where llama.cpp's have a row at 0.73. SmaLLM makes them in 3.3
  and 16.6 seconds where llama.cpp takes 6.2 and 27.5 on four cores.
- **Kimi K2.5 sees.** Its encoder is Kimi-VL's with three changes: the
  image is shrunk only to fit its limits and padded at the right and
  bottom, the table of positions is resized with ggml's bicubic filter, and
  the GELU of the network is exact. Its rows agree with llama.cpp's to
  0.99999, and SmaLLM makes them in 2.1 and 9.9 seconds where llama.cpp
  takes 2.5 and 13.7 with its 8-bit rows and 3.4 and 14.8 in floats.
- **MobileVLM sees,** the first one as well as V2. Its projector after the
  GELU network is two blocks of MobileNet: a depthwise convolution, a norm,
  hardswish, a squeeze and excitation of the channels and a map, the second
  at stride two. Its rows agree with llama.cpp's to 0.99995 and better, and
  MobileVLM 1.7B answers about the photo as llama.cpp does.
- **Janus Pro sees.** SigLIP reads the image padded to a square of gray,
  and a GELU network maps its rows. They agree with llama.cpp's to
  0.999995, and Janus Pro 1B answers about the photo as llama.cpp does.
- **D1-Omni sees and hears.** Its images are read as LFM2-VL's, without
  the text that names the tiles and with an exact GELU, and its sounds by
  the FastConformer with a residual network after the projector, at most 30
  seconds at a time. The rows of ggml-org's test model agree with
  llama.cpp's to 1.000000.
- **GLM-ASR, Higgs Audio, MERaLiON and Music Flamingo hear,** through
  Whisper's encoder and their own projectors. Higgs Audio reads 4 seconds at
  a time, each with its own spectrogram, and downsamples with a depthwise
  convolution. GLM-ASR puts its own first and last rows around a stacked
  GELU network, and MERaLiON has a gated network over stacks of 15 rows.
  Their rows agree with llama.cpp's to 0.9996 and better, and GLM-ASR, Higgs
  Audio and MERaLiON write down what they hear as llama.cpp does.
- **Nemotron sees.** Its encoder of images is a ViT with ten register rows
  before the patches, a merge of squares of 2 by 2 rows and a network of
  squared ReLU. Its rows agree with llama.cpp's to 0.999999, and a photo
  takes 2.5 seconds where llama.cpp takes 1.8 with its 8-bit rows and 3.1 in
  floats.
- **Nemotron's Parakeet hears.** The FastConformer of LFM2-Audio reads
  Parakeet's files too: their own filters and window, deviations kept on
  every frame, a batch norm of running means and variances, no biases in
  the blocks, attention to 128 rows either side past 8,192 rows, and a
  network of squared ReLU. Its rows agree with llama.cpp's to 0.999999.
- **LFM3 hears.** Its encoder of sounds is built like LFM2's layers:
  causal short convolutions and attention to the 31 rows before each, after
  a downsampler of eight frames to a row. Its rows agree with llama.cpp's to
  1.000000, and LFM3-Omni writes down what it hears as llama.cpp does.
- **LFM3 sees.** Its encoder takes turns between gated convolutions, a
  depthwise one of 3 by 3 over the image between two products, and
  attention with grouped keys and values, norms of the heads and a 2D rope.
  Its rows agree with llama.cpp's to 0.9999 and better, it answers about the
  photo as llama.cpp does, and it encodes the larger test image in 2.2
  seconds where llama.cpp takes 2.2 with its 8-bit rows and 3.2 in floats.
- **LFM2.5-Audio hears.** Its encoder is NVIDIA's FastConformer: NeMo's
  spectrogram with pre-emphasis and each band normalized, convolutions that
  make a row of eight frames, and blocks with attention of every row to
  every row with relative positions, and a convolution of 9 rows. Its rows
  agree with llama.cpp's to 1.000000, and it writes down what it hears as
  llama.cpp does.
- **Gemma 3n sees.** Its encoder is MobileNetV5, a convolutional network:
  a stem, edge and inverted residual blocks with depthwise convolutions,
  multi-query attention in the last two stages, and the third and fourth
  stages joined and pooled to 256 rows. Its rows agree with llama.cpp's to
  0.99999, the logits after them to 0.9999, and it encodes a photo in 4.7
  seconds where llama.cpp takes 7.7 on the same four cores.
- **Gemma 4 hears.** Its encoder of sounds is a Conformer: a spectrogram of
  magnitudes on HTK's mel scale, two convolutions that make a row of four
  frames, and blocks of half networks, attention to the 11 rows before each
  with relative positions and capped scores, and a causal depthwise
  convolution. Its rows agree with llama.cpp's to 0.999999, and the logits
  after them to 0.999.
- **Pixtral sees, and so do Mistral Small 3.1, Ministral 3 and
  LightOnOCR.** Pixtral's encoder keeps the image's shape, turns queries and
  keys by each patch's line and column, and puts `[IMG_BREAK]` after every
  line of the image. Mistral's later encoders merge squares of 2 by 2
  patches. LightOnOCR reads the text of an image as llama.cpp does, and its
  logits agree with llama.cpp's to 0.99998. Pixtral's rows agree with
  llama.cpp's to 0.999998, but for one of a photo's 998 rows at 0.98: a few
  rows of these deep encoders are that sensitive to rounding.
- **The LLaVA family sees: LLaVA 1.5 and 1.6, BakLLaVA, Yi-VL, MobileVLM V2,
  moondream2, Granite Vision and GLM-Edge.** One encoder follows llama.cpp's
  LLaVA graph: CLIP or SigLIP, LLaVA 1.6's tiles of the resolution that
  keeps most of an image, Granite Vision's four layers side by side, and the
  projectors of LLaVA, Yi-VL, MobileVLM V2 and GLM-Edge. CLIP is read as it
  was trained where llama.cpp departs from it. Its class row goes first, at
  the first position, where llama.cpp puts it after the patches, so that
  each patch takes its neighbor's position and the class row takes the
  place of the first patch. And all the blocks of CLIP's files run, since
  llama.cpp's converter already left out CLIP's last layer, where llama.cpp
  runs one fewer and so reads the layer before the one LLaVA learned on.
  MobileVLM V2's rows of the photo move to 0.81 from llama.cpp's. Against
  llama.cpp with both fixed (`tools/reference/standard.patch`), the rows
  agree to 0.9999 and better, LLaVA 1.5's and 1.6's agree with exact math in
  double precision to 1.000000, and MobileVLM V2 answers about the photo as
  that build does. LLaVA 1.5's and Yi-VL's older files, which have no
  projector type and which llama.cpp no longer loads, are read as `mlp`.
- `smallm info` describes a file of encoders, an `mmproj` file: each kind by
  its projector and shape, and whether SmaLLM reads it. `smallm run` says
  what such a file is for where a model was expected.
- Golden tests of seeing (`tests/golden/see`), as those of hearing.
- `tools/reference/hf.py` compares SmaLLM with transformers on the
  architectures that llama.cpp cannot run.
- Rows of floats and of the 32-weight block formats (Q4_0, Q4_1, Q5_0, Q5_1,
  Q8_0, IQ4_NL and MXFP4) meet four tokens at once, as Q4_K and Q6_K rows
  did, with the same results to the bit. Four requests at once, and the
  guesses of guessing ahead, take 22 to 56 percent less time per weight in
  them on x86 and 25 to 53 percent less on a Cortex-A76. Rows of floats do
  this in prompts too: RWKV-7 reads prompts 5 to 10 percent faster.
- Latent attention (DeepSeek, Kimi, MiniCPM3) takes rows past 256 in blocks,
  each with a softmax of its own, merged in order, so that threads share a
  generated token's rows instead of each reading all of them: MiniCPM3 4B
  generates 6 percent faster at 4,096 tokens on 4 threads, and on 8 threads
  25 percent faster at 4,096 tokens and 47 percent at 8,192. Results are the
  same in any batch and on any number of threads.
- Mamba 1 (Mamba, Jamba, Falcon Mamba) reads prompts about 20 percent faster
  on x86: its scan's exponentials run on AVX2's eight lanes, where they ran
  on plain x86-64's four.
- The kernel that adds a scaled row to another (latent attention, Metis,
  decision models) takes four vectors a step: 1.7 times as fast on a
  Cortex-A76, where it was slower than the compiler's own loop, and up to 1.5
  times on x86.
- The i-quants on NEON load each grid word straight into its vector lane,
  apply signs by multiplying with a table of ones, and sum a run's two halves
  before scaling them. On a Cortex-A76 a row of IQ3_S takes 3 percent less
  time, IQ3_XXS 3 percent, IQ2_XXS 6 percent and IQ1_S 4.5 percent, and
  Llama 3.2 1B in IQ3_M reads prompts 2 percent faster on its two A76 cores.
  It generates as fast as llama.cpp there (4.9 tokens per second against
  4.96) and reads prompts 6.7 times as fast (48.1 against 7.2).
- Programs are larger, 2.15 to 4.04 MB (1.76 to 3.30 in 0.7.8), for the
  encoders of images and sounds. On Linux, x86-64 is 3.44 MB (2.73), 3.81 MB
  with GPUs (3.09), and ARM64 2.67 MB (2.15). The library is 1.88 to 2.62 MB
  (1.84 to 2.59).

## 0.7.8 - 2026-12-09

- **Speech.** `smallm speak model.gguf "Hello there."` says a text with
  OuteTTS 0.2 or 0.3 and writes a WAV file. The model writes codes of sound,
  and the WavTokenizer vocoder, a file beside it or the one `--vocoder`
  names, makes a wave of them. The server says texts at OpenAI's
  `/v1/audio/speech`, as WAV or as raw 16-bit samples. Prompts, codes and
  waves are those of llama.cpp's former `tts` tool: the prompt is the same
  to the token, greedy codes are the same up to near ties, and the waves of
  the same codes agree to 70 dB. A custom voice is an OuteTTS speaker file
  (`--speaker`).
- **Hearing.** Models that hear take sounds through Whisper's encoder in
  llama.cpp's `mmproj` files: Ultravox, Voxtral, Qwen2-Audio and
  Qwen2.5-Omni. `smallm run model.gguf --mmproj encoders.gguf --audio
  talk.wav` writes down what a sound says, or answers a question about it.
  The server hears at OpenAI's `/v1/audio/transcriptions` and in the
  `input_audio` parts of chats. WAV files of any rate and channels are read,
  and raw samples, 16-bit or floats. The spectrogram, the encoder and the
  prompt are llama.cpp's: Ultravox with Llama 3.2 1B and Voxtral Mini give
  the same prompts as llama.cpp, rows of media that agree to a cosine of
  0.9997 or better, and the same answers up to near ties. On 8 threads of an
  i7-14700K, Voxtral's encoder, in 8-bit weights, takes 2.0 seconds for 4.4
  seconds of speech (llama.cpp 2.9), and Ultravox's, in 16-bit floats, 3.2
  (4.4). `-v` prints how long the encoder took, for sounds as for images.
- **Seeing.** Gemma 3, SmolVLM, Qwen2-VL, Qwen2.5-VL and Qwen3-VL answer about
  images, through their encoders in llama.cpp's `mmproj` files. `smallm run
  Qwen3-VL-2B --image photo.jpg "What is in it?"` and the chat's `/image`
  show a model a PNG or JPEG file, which is decoded without a library to the
  pixels of llama.cpp's `stb_image`. `smallm pull` fetches a repository's
  `mmproj` file with the model, and `run` and `serve` find it next to the
  model. The server sees the images of chats: OpenAI's `image_url` parts as
  data URLs, and Ollama's `images`. Images on the web or the disk are not
  fetched. The sizing and the encoders are llama.cpp's: Gemma 3's rows of an
  image agree with llama.cpp's to a cosine of 0.99999, and the logits after
  a prompt with an image to 0.996 for Gemma 3 4B and 0.999 for Qwen3-VL 2B
  and SmolVLM 256M, with the same top token. SmolVLM's tiles are laid out
  with the same tokens between them as llama.cpp's. Qwen3-VL's rows add to
  what its first blocks put out, as llama.cpp's deepstack does. Encoding a
  photo of 640 by 488 pixels on 8 threads of an i7-14700K takes 0.33 seconds
  for SmolVLM 256M (llama.cpp 0.52), 0.69 for Qwen3-VL 2B (1.19), 1.72 for
  Qwen2.5-VL 3B (2.90) and 8.5 for Gemma 3's encoder in 16-bit floats (9.8),
  through a matrix multiply that keeps its sums in registers.
- Images and sounds are read on the CPU, and the model with them unless
  `--device` names a GPU. One `--mmproj` names the encoders of both.
- **Gemma 4 and Gemma 3n run on Vulkan GPUs.** They ran on the CPU beside a
  GPU. The GPU makes the inputs that each of their layers has of its own,
  and Gemma 3n's four residual streams, its low-rank residual beside
  attention and its sparse gates have shaders of their own. On an RTX 5060
  Ti, Gemma 3n E2B reads prompts at 8,940 tokens per second and generates 144
  (llama.cpp b12870's CUDA build 5,184 and 140), and Gemma 4 E2B at 10,547
  and 152 (10,995 and 161).
- **Embeddings and media run on Vulkan GPUs**: rows of floats in the places
  of tokens, from `eval_embeddings` and from images and sounds, also where
  the GPU makes the embeddings of tokens. The rows of an image that attend
  to each other both ways (Gemma 3) do so on the GPU too, in one batch.
- **Experts chosen in groups or by their scores run on Vulkan GPUs**: the
  routing of DeepSeek V3 and its kind, and Kolibri's.
- **Latent attention runs on Vulkan GPUs**: DeepSeek V2 and V3, Kimi K2,
  MiniCPM3 and their kind, in files of either layout. The cache keeps
  one row of the shared key and the latent for each position, as the CPU's
  does. On an RTX 5060 Ti, MiniCPM3 4B reads prompts at 511 tokens per second
  and generates 89 (llama.cpp b12870's CUDA build 285 and 1.4).
- **Control vectors steer the layers that run on Vulkan GPUs.** They were
  left out of those layers, without a word.
- **Attention by distance (ALiBi) runs on Vulkan GPUs**: BLOOM, Jais and
  Refact.
- Metal keeps all of this on the CPU until its shaders are written and tried
  on a Mac. Each GPU backend now says what it has, and the planner asks it.
- **The Raspberry Pi 5's GPU no longer stops working** after a conversation's
  cache is cut back or freed. Its driver, Mesa's V3DV, went on naming freed
  memory in programs that ran again, and the kernel refused them. Programs are
  recorded again after a free on that GPU now. It computes right, but far
  slower than the board's CPU, so `--device auto` still leaves it alone.
- **Generating on Vulkan GPUs is faster.** For a few rows, the norm before a
  short convolution, a Mamba block or a delta net is taken apart as
  attention's was: the shaders that read the block's projections apply its
  scale, so the norm is no step of its own. A delta net's scan convolves a
  single row's inputs itself and normalizes each head in a subgroup, and
  attention beside a Mamba block (Falcon-H1) runs beside the block's
  convolution and scan. Products with one row take two rows or four to a
  workgroup, as the first steps of an answer find faster on the card: two on
  an RTX 5060 Ti, four on an RTX 3060. With the next item, on an RTX 5060 Ti
  against 0.7.3 and llama.cpp b12870's CUDA build: Qwen3.5 0.8B generates 425
  tokens per second (276, CUDA 308), Granite 4.0 H 350M 631 (469, 489),
  Falcon-H1 0.5B 451 (370, 396), Mamba 2 130M 1,182 (1,023, 925), Mamba 370M
  526 (457, 427), LFM2.5 350M 828 (715, 760), Qwen3 0.6B 422 (349, 385) and
  Llama 3.2 1B 372 (347, 338). On an RTX 3060, Llama 3.2 1B makes 294 (252,
  266) and Phi-4-mini 105 (97, 101).
- **Generating on a GPU behind a slow bus is faster.** Where reading the
  logits of a vocabulary takes longer than 150 microseconds, as on a card
  behind a PCIe x1 link, and the pick depends only on the most likely
  tokens, the GPU sorts out those 128 and only they cross the bus: 1 KB in
  place of 600 KB for Qwen3. That is the greedy pick, and the default
  sampler, whose top-k of 40 comes before the steps that weigh the rest.
  Grammars, biases, penalties and probabilities still read every logit. The
  answers are the same to the byte. On an RTX 5060 Ti behind PCIe 3.0 x1,
  Qwen3 0.6B generates 421 tokens per second instead of 358 (llama.cpp
  b12870's CUDA build 385), Llama 3.2 1B 371 instead of 352 (338), and
  Gemma 2 2B 168 instead of 151 (149).
- **Mixtures of experts are faster on Vulkan GPUs.** A product with many rows
  is one step, which makes prompts of 512 tokens 4 to 8 percent faster:
  Granite 3.1 1B A400M reads 28,930 tokens per second (26,746 in 0.7.3, CUDA
  26,714) and LFM2 8B A1B 9,482 (9,086, 10,273). gpt-oss's experts add their
  biases in the activation and in the sum of what they put out, no longer in
  steps of their own: its prompts are 5 percent faster (3,898, 3,701, 5,799).
  For a few rows, the experts' last projection adds what they put out to the
  rows itself.
- Programs are larger, 1.76 to 3.30 MB (1.54 to 2.90 in 0.7.3), for images,
  sounds, speech and the models that now run on GPUs. On Linux, x86-64 is
  2.73 MB (2.39), 3.09 MB with GPUs (2.69), and ARM64 2.15 MB (1.89).

## 0.7.3 - 2026-12-06

- **Mixtures of experts and hybrids run on Apple's GPUs too.** Metal has the
  shaders that Vulkan got in 0.7.1: experts, short convolutions, Mamba 1 and
  2, delta nets and lightning attention. On an M4 they are ahead of llama.cpp
  b12870's Metal build on all six models measured, up to 2.4 times for
  prompts (Mamba 2 130M, 10,022 tokens per second against 4,091) and twice
  for generation (410 against 202). Granite 3.1 1B A400M reads prompts at
  3,020 and generates 223 (llama.cpp 2,931 and 211).
- **MXFP4 is read as the file has it on Metal**, no longer widened to 8 bits:
  2.5 times as fast for a row of gpt-oss's width, in a third of the memory.
- Two bugs that only Metal had are fixed: MiniMax-01's normalized residuals,
  and Mamba 1's time steps, whose rows are narrower than a block.

## 0.7.2 - 2026-12-06

- **Prompts on Vulkan GPUs are as fast as in 0.7.0 again.** 0.7.1's shader for
  the tiles of prompts kept a table of MXFP4's levels in shared memory, which
  made it slower for every format: Llama 3.2 1B read prompts at 26,500 tokens
  per second on an RTX 5060 Ti instead of 27,400. The levels are computed there
  now. That makes the prompts of mixtures of experts and hybrids 2 to 12
  percent faster than in 0.7.1 as well.

## 0.7.1 - 2026-12-06

- **Mixtures of experts run on GPUs**, through Vulkan: gpt-oss, Mixtral, the
  MoE models of Qwen, Granite, OLMo, LFM2, Llama 4 and the others whose experts
  are chosen the usual ways. Each expert's rows of a prompt are sorted together
  for the matrix units. On an RTX 5060 Ti, Granite 3.1 1B A400M reads prompts
  at 26,263 tokens per second and generates 517 (llama.cpp b12870's CUDA build
  26,052 and 554).
- **Hybrids run on GPUs**, through Vulkan: short convolutions (LFM2, LFM2.5,
  LFM3), Mamba and Mamba 2 (Granite 4.0 H, Falcon-H1, Nemotron-H, Jamba,
  Falcon Mamba, PLaMo 2), gated delta nets (Qwen3.5, Qwen3-Next) and lightning
  attention (MiniMax-01). Their states stay on the card and are saved, cut
  back and shared as the CPU's are, in the same session files. On an RTX 5060
  Ti their prompts are faster than llama.cpp's CUDA build on 7 of 8 such
  models, up to 1.6 times. Generation is ahead on Mamba and 4 to 11 percent
  behind on the others.
- **MXFP4 stays 4-bit on Vulkan GPUs.** It was widened to 8 bits there, so
  gpt-oss-20b needed 25 GB and two cards. It takes 11.7 GB now and runs on an
  RTX 5060 Ti alone: 3,586 tokens per second for prompts and 122 generated,
  where llama.cpp's CUDA build reads 5,704 and generates 120.
- Experts and hybrids still run on the CPU with Apple's GPUs. Metal comes
  later.
- **Low-bit formats on Apple's GPUs are right again.** Metal read the rows of
  weights it keeps widened to 8 bits (IQ1 to IQ4, NVFP4, the ternary formats
  and MXFP4) at the wrong places, since 0.7.0. The test models of that release
  were all in formats Metal reads as they are.
- **A manual page.** `man smallm` lists every command, option and chat
  command. The installer puts it beside the program, and `smallm uninstall`
  removes it.
- **`smallm uninstall` keeps folders that are not its own.** A models folder
  chosen in `smallm.conf` inside another folder named `smallm` had that whole
  folder removed. Only the default folder is SmaLLM's now.

## 0.7.0 - 2026-12-01

- **GPUs.** Models run on graphics cards through Vulkan and on Apple's GPUs
  through Metal, several at once if there are several, and layers that do not
  fit stay on the CPU. `smallm devices` lists the GPUs, and `--device` and
  `--gpu-layers` choose. Nothing else has to be installed. On an RTX 5060 Ti,
  Llama 3.2 1B reads prompts at 27,362 tokens per second and generates 359
  (llama.cpp b12870's CUDA build 19,372 and 345, Ollama 18,462 and 323), and on
  an M4 1,537 and 121 (llama.cpp 1,451 and 112). Its server holds 83 MB of its
  own and 848 MiB of the card's memory, llama.cpp's 305 and 1,120.
- What runs on GPUs are models with plain attention and feed-forward networks,
  such as Llama, Qwen, Gemma 1 to 3 and Phi. Mixtures of experts, hybrids,
  encoders, LoRA adapters and the rest run on the CPU, as before. Vulkan was
  tried on NVIDIA's cards, AMD's and Intel's were not.
- **A second Linux program.** The static one cannot open a GPU driver. The
  installer picks the other where there is a graphics card, Vulkan and glibc
  2.35. `SMALLM_GPU=0` or `1` decides it by hand.
- **181 of the 183 architectures that llama.cpp b12870 names, 95 before.** New
  are DeepSeek V3.2 and V4, Kimi Linear and K3, MiniMax-01 and M3, GLM-5,
  Hunyuan V4, Grok, DBRX, MiMo V2, Step 3.5, SmallThinker, ZAYA1, BLOOM, MPT, T5,
  Jina's encoders, the diffusion models Dream and LLaDA (`smallm run`), the
  decision models (Clef), the EAGLE-3, DFlash and Gemma 4 draft models, the
  WavTokenizer vocoder, the text sides of speech models and more. Each was
  compared with llama.cpp on a small random model. No real file was tried for
  most of them.
- Files that are refused: Gemma 4 with experts, and the DFlash 2, DSpark and
  LiLiCorr kinds of draft models.
- **Mixtures of experts read prompts faster.** The experts' outputs are added on
  every thread: Granite 3.1 1B A400M reads 4 percent faster on an i7-14700K.
- The C API's parameters have GPU devices and `n_gpu_layers`, so programs must
  be compiled again. `smallm_gpu_count` and `smallm_gpu_name` are new.
- Programs are larger, 1.51 to 2.75 MB (1.09 to 1.82 in 0.6.1), mostly for the
  added architectures. On Linux, x86-64 is 2.34 MB (1.66), 2.55 MB with GPUs, and
  ARM64 1.86 MB (1.37). CPU speed is
  0.6.1's on a desktop and a board. Only Qwen3 0.6B's prompts are about 2
  percent slower on the desktop.

## 0.6.1 - 2026-11-30

- **Prompts are fast again on ARM64.** The ready-made 0.5.0 programs and
  libraries for ARM64 read prompts 2.3 times slower than they should have: a
  compiler setting that makes them smaller had turned a helper of the NEON
  tile kernel into a function call. On an Allwinner A733, LFM3 1.7B went from
  17.9 to 41.5 tokens per second. Builds from source were not affected. The
  same setting cost x86 prompts of Q4_0 files up to 10 percent, and Q8_0 rows
  on CPUs without a kernel 29 to 65 percent. Releases now check that no kernel
  calls another function, and a build from source uses the same setting, so
  that what is measured is what ships.
- **Prompts are read faster, on x86 up to 1.46 times as fast.** A tile of
  weights now meets four tokens at once on x86 too, so each weight register
  is loaded once for four, and formats with one scale for 32 weights scale
  them once. On an i7-14700K with 8 threads, Llama 3.2 1B goes from 854 to
  1,228 tokens per second, Phi-4-mini from 254 to 371, Gemma 2 2B from 389 to
  556 and gpt-oss-20b from 192 to 241. On ARM with the dot product extension,
  the offsets of Q4_K, Q5_K, Q4_1 and Q5_1 are added on the way instead of in
  a pass of their own: on the A733's two fast cores, Llama 3.2 1B goes from 39
  to 54 tokens per second, Qwen3 0.6B from 76 to 103, and Nemotron 3.5 Bolt E4B
  from 15 to 19.5. Norms and residual additions run on every thread.
- **Low-bit files run twice as fast.** Q2_K, Q3_K, Q1_0 and the IQ1 to IQ3
  formats have kernels of their own on x86 and ARM64, instead of portable
  decoders. On the i7-14700K with 8 threads, Llama 3.2 1B in Q2_K goes from 604
  and 35 tokens per second (prompt and generation) to 975 and 70, in IQ2_M
  from 590 and 35 to 954 and 77, and in IQ3_M from 603 and 34 to 918 and 60.
  On the A733 it reads prompts at 48 to 52 tokens per second in these formats
  where llama.cpp reads 7 to 13, and generates faster as well.
- **Inkling 2 Mini is twice as fast:** 98.6 tokens per second in prompts (48.6
  before) and 12.9 generated (8.1 before), where llama.cpp b12858 has 64.5 and
  10.9.
- **Gemma 2, 3n and 4 generate 5 to 7 percent faster.** The soft cap on their
  logits took a scalar `tanh` per vocabulary entry. Attention with one
  key/value head splits its query heads between threads that have nothing
  else to do, which makes Gemma 4 E2B 17 percent faster at 3,500 tokens.
- **Several requests at once are faster.** A weight row is unpacked once for
  four tokens of Q4_K and Q6_K weights, which is 40 percent less time per token
  on x86 and 32 on an A76, for several requests and for guesses. Four clients
  of Llama 3.2 1B get 183 tokens per second together on the i7-14700K (169 from
  llama.cpp, 177 from Ollama) and 18.3 on the A733 (17.8 from llama.cpp).
  Answers still do not depend on what else runs.
- **AVX-512's byte multiply** where a CPU has no AVX-VNNI: AMD's Zen 4 and
  Intel's 10th and 11th generation Core. The multiplies of Q8_0, MXFP4 and
  the IQ formats take 28 percent less time with it in prompts (measured on an
  EPYC 9V45), and those of Q4_K as much.
- **Several answers to one request** (`n` in OpenAI's API), at the same time
  and from one reading of the prompt.
- **More models.** ModernBERT, its rerankers included, EuroBERT and NeoBERT
  make embeddings, and MiniCPM 5's mixture of experts runs. Ninety-three
  architectures in all.
- **The comparisons are measured again**, with llama.cpp's own `llama-bench`
  from its release, with Ollama, and on the A733 too. The program that measured
  llama.cpp before made it 2 to 8 percent too slow in generation and up to 38
  percent in the prompts of small models, so comparisons in the notes of
  earlier versions are too good. `tools/reference/speed.py` repeats the new
  ones. Against the current llama.cpp and Ollama, SmaLLM reads prompts faster
  on all 29 models and formats measured. It generates faster than llama.cpp's
  release on 28 of them, and about as fast as Ollama and as llama.cpp with its
  threads tuned.

## 0.5.0 - 2026-11-30

- **Sixty-two more architectures, 89 in all.** Qwen3.5 and Qwen3-Next with
  their gated delta nets, Llama 4, Mistral 3, Gemma, Gemma 3n, OLMo 1 to 3,
  GLM-4 and GLM-4.5, ERNIE 4.5, Hunyuan, EXAONE 3 and 4, InternLM2, MiniCPM,
  Command-R and Cohere 2, Seed-OSS, Apertus, AFM (dense and MoE), Nemotron,
  Nemotron-H and Nemotron 3 Nano, Falcon, Falcon-H1, Jamba, MiniMax M2, Phi-MoE,
  Ling, dots.llm1, StableLM, StarCoder 1 and 2, GPT-NeoX (Pythia), GPT-2,
  BitNet, the language models of Qwen2-VL to Qwen3-VL, and more. The logits of
  each match llama.cpp b12711's on a small random model, and seven are tested
  on real ones. On the i7-14700K with 8 threads, Qwen3.5 0.8B reads prompts
  at 988 tokens per second against llama.cpp's 622 and generates 49 against
  35, Falcon-H1 0.5B 1025 against 673 and 79 against 50, and Gemma 3n E2B 386
  against 181 and 23 against 18.
- **Requests at the same time.** The server answers four at once
  (`--parallel` changes that), each in a context of its own. Their tokens run
  as one batch, so four clients of Llama 3.2 1B get 132 tokens per second
  together where one gets 41 (llama-server b12711: 126 and 36, i7-14700K, 8
  threads). Answers do not depend on what else runs. Contexts beyond the
  first only take memory when requests really come at once. `/slots` shows,
  saves and loads each of them. In the library, `Session::sibling` starts
  another conversation that shares the threads and buffers of the first.
- **Conversations share what they have in common.** A request that begins
  with the same tokens as another, such as the instructions of an app, goes
  on from them instead of reading them, also while the other is answered, and
  they are in memory once. Four chats at once that begin with 1,200 tokens of
  instructions take 1.7 seconds instead of 6.7 on Llama 3.2 1B, and 86 MB
  instead of 180 (i7-14700K, 8 threads). The library has `Session::start` and
  `Session::go_on_from`.
- **An 8-bit key/value cache.** `--cache-type q8` takes 56 percent of the
  16-bit cache's memory and has its perplexity (Qwen3 0.6B 32.55 and 32.56).
  Keys are rotated before they are rounded, as llama.cpp does. At 2,000
  tokens Qwen3 0.6B generates 12 percent faster with it and reads the prompt
  9 percent slower, Llama 3.2 1B 2 and 3 percent (i7-14700K, 6 threads).
- **Models in several files** (`name-00001-of-00004.gguf`), as large ones
  are published. `pull` downloads all of them, any of them names the model,
  and they are mapped as one, so nothing is copied.
- **LoRA adapters and control vectors.** `--lora adapter.gguf` adds one to a
  model, and `--lora adapter.gguf:0.5` half of it. Several add up, and
  `--control-vector` takes control vectors the same way. Their matrices are
  read in place. One of rank 16 for every matrix of Llama 3.2 1B costs 5
  percent of generation speed, 8 of prompt speed and 0.1 MB (i7-14700K, 6
  threads). The library has `Model::load_adapter` and
  `load_control_vector`, the C API `smallm_model_load_adapter` and
  `smallm_model_load_control_vector`, and the Python binding both on `Model`.
- **The C API and the Python binding do what the server does.**
  `smallm_request` and Python's `Session.request` take a request in the form
  of OpenAI's API, with grammars, JSON schemas, tools, every sampler and the
  thinking switch. New too are sibling sessions, saved contexts, embeddings,
  reranking and the 8-bit cache. The library has them as `smallm::request`.
- **A budget for reasoning.** `--reasoning-budget 200` ends a model's
  reasoning after 200 tokens, so that its answer begins, and `--max-tokens`
  then counts the answer alone. The server takes it as an option and as
  `reasoning_budget` in a request. 0 turns thinking off.
- **The sampling steps in any order**, with `--samplers` and the server's
  `samplers`, under llama.cpp's names.
- **Anthropic's and Ollama's APIs** next to OpenAI's. `/v1/messages` takes
  tools, thinking and streams, and `/v1/messages/count_tokens` counts.
  `/api/chat`, `/api/generate`, `/api/embed`, `/api/tags`, `/api/show`,
  `/api/ps` and `/api/version` work as Ollama's do.
- **Metrics.** `/metrics` counts requests, tokens and seconds for
  Prometheus.
- **Requests that nobody waits for end.** The server notices when a client
  goes away, also where the answer is not streamed, and an answer without a
  limit ends after ten context windows.
- **Several models in one server.** `smallm serve a.gguf b.gguf` serves
  both, and `smallm serve` every model that is downloaded. A request's
  `model` says which. They load when they are wanted, in about 20 ms, and two
  stay loaded (`--models-max` changes that). Three models took 22 MB of
  memory of their own after a question each.
- **Embeddings and reranking with decoders.** Qwen3-Embedding,
  Qwen3-Reranker and EmbeddingGemma work in `smallm embed`, `rerank` and
  `serve`, and any other model makes embeddings with `--pooling mean`, `cls`
  or `last`. `/v1/embeddings` takes `dimensions` and `encoding_format`. The
  library's `Embedder` runs both kinds of model, and lays out a query and a
  document with the model's own template (`Embedder::pair`).
- **Faster Mamba 2 blocks**, which share a new kernel with the delta nets.
  Granite 4.0 H 350M reads prompts 28 percent faster than 0.4.0 and Mamba 2
  130M 19 percent (i7-14700K, 8 threads).
- **Answers that follow a grammar or a JSON schema.** `--grammar` and
  `--grammar-file` take llama.cpp's GBNF, and `--json-schema` (`-j`) and
  `--json-schema-file` a JSON schema. The server takes OpenAI's
  `response_format` (`json_object` and `json_schema`) and llama.cpp's
  `grammar` and `json_schema`. The schema keywords are types, properties in
  the schema's order, required and additional ones, items and their number,
  `enum`, `const`, `anyOf`, `oneOf`, `allOf`, `$ref` within the document,
  string lengths, patterns and the formats date, time, date-time and uuid,
  and integer limits. Reasoning is free, only the answer is held to the
  grammar. Generation is as fast as without one. The library has
  `smallm::Grammar`, `generate::Options::grammar` and `smallm::json`.
- **Chats use the model's own template.** SmaLLM runs the Jinja template in
  the model file now, as llama.cpp and Hugging Face do, and prompts come out
  the same as theirs. That gives models their default system messages, dates
  and reasoning modes. Control tokens are still read from the template's
  markup only, never from what people or tools say. `--no-jinja` goes back to
  the format built in, `--template` names one, `--chat-template-file` uses
  another template, and `--chat-template-kwargs` (and the server's
  `chat_template_kwargs`) sets its variables. A template that does not run
  falls back to the built-in format. The server has llama.cpp's
  `/apply-template`.
- **Tool calls.** The server takes `tools`, `tool_choice` and
  `parallel_tool_calls`, tool messages, and answers with `tool_calls`. How a
  model writes calls is learned from its template, so it needs no list of
  models. Calls are held to the tools' schemas, so they always name a tool
  there is with arguments it takes. A model whose template has no tools is
  told about them in plain words. Tried on Qwen3, Llama 3.2, LFM2.5, Granite
  4.0, Gemma 3 and SmolLM2.
- **Guessing ahead (speculative decoding), on by default.** Where the next
  tokens can be guessed, they are evaluated together with the last one,
  which takes hardly longer than one token where memory is the limit. A
  guess is what followed the same tokens earlier in the context, or the only
  way a grammar leaves. `--model-draft` names a small model that guesses.
  Every guess is checked against the sampler's own choice, and batches this
  small compute exactly as single tokens do, so answers do not change. On
  Llama 3.2 1B (i7-14700K, 8 threads) a code edit went from 36 to 90 tokens
  per second and a JSON list from 48 to 86. Prose stayed as fast as it was.
  What a guess costs and how often it is right are measured along the way,
  and it stops where it does not pay. `--draft-max` sets how far to guess, 0
  for not at all. Mamba and RWKV models do not guess.
- **Conversations kept in a file.** `--session` goes on with the one in a
  file and saves it at the end, and `/save` and `/load` do so in a chat. The
  file holds the model's cache, so nothing is read again: 2,311 tokens of
  Llama 3.2 1B are back in 0.3 seconds instead of 3.8 (i7-14700K). In the
  server, `--slot-save-path` turns on llama.cpp's `/slots/0?action=save`,
  `restore` and `erase`, and `GET /slots` shows what the context holds. The
  library has `Session::save` and `Session::restore`.
- **Token probabilities.** The server takes `logprobs` and `top_logprobs` in
  chats, `logprobs` in plain completions, and llama.cpp's `n_probs`. With
  `echo` a plain completion scores its prompt, which evaluation tools use.
  The library has `generate::Options::probabilities`, `generate::Choice` and
  `Session::eval_each`, the logits after every token.
- **`smallm perplexity`** measures how well a model predicts a text, the way
  `llama-perplexity` does.
- **DRY and adaptive-p sampling**, with llama.cpp's option names:
  `--dry-multiplier`, `--dry-base`, `--dry-allowed-length`,
  `--dry-penalty-last-n`, `--dry-sequence-breaker`, `--adaptive-target` and
  `--adaptive-decay`, and the same fields in the server.
- **Layers with a sliding window free their cache.** Models that attend
  over a window (Gemma 2, 3 and 4, Nemotron, gpt-oss, LFM2 and LFM3,
  Inkling) keep what the window and the answer being written need, and give
  back the rest in chunks of 256 positions. With a 3,964-token context,
  Gemma 3 270M holds 38 MB instead of 84 MB of anonymous memory. A new
  answer continues as before. A context cut back to before the answer reads
  its tokens again. `Session::start_prompt` and `Session::start_answer` say
  where those are, and without them nothing is freed.
- **Smaller for what it does.** The program is compiled for size apart from
  the engine, and Linux programs have their relocations packed and identical
  functions merged. Together that is 123 KB off. Binaries are 1.08 to 1.74 MB,
  from 0.89 to 1.40.
- **Changes to the library.** `chat::Format` is no longer `Copy`.
  `generate::chat`, `chat_tokens` and `chat_tokens_fitting` take `&Format` and
  return errors, since a model's template can fail. `chat::Message` has
  reasoning, tool calls and a tool call's id, and there is a `Role::Tool`.
  `generate::Finish` has `Calls`, and `Piece`, `Stats`, `Options` and
  `SamplerConfig` have new fields. `Model::chat_format` is the format of a
  model. What `model` shows of a model's weights changed.

## 0.4.0 - 2026-11-25

- **Faster on ARM chips with the dot product extension** (Cortex-A55, A76
  and later, such as the Raspberry Pi 5 and the RK3588, Apple's M chips and
  AWS Graviton). Prompts: the tile kernel multiplies four vectors at once
  with `sdot` by lane, tiles keep their weights signed so zero points cost
  nothing, formats with a scale per 32 weights sum 32 columns before they
  scale, tile fills store with `st4`, and a few tiles share each group of
  vectors. Attention, the softmax, the SiLU and GELU gates and activation
  quantizing have NEON kernels of their own, and 16-bit keys and values are
  widened four at a time. Generation: the row kernels of the 32-weight
  formats (Q4_0, Q8_0, Q5_0, IQ4_NL, MXFP4 and others) take four blocks at a
  time, and Q6_K's merges its bits with shifts that insert. On an Allwinner
  A733's two Cortex-A76 cores, LFM3 1.7B (Q4_0) reads a 128-token prompt at
  40.6 tokens per second (12.8 before, llama.cpp 44.6) and generates at 8.8
  (7.5 before, llama.cpp 8.7, both at the board's memory limit). On all 8
  cores it reads that prompt at 50.3. Nemotron 3.5 Bolt E4B (Q4_K_M) reads
  prompts at 15.0 (8.9 before, llama.cpp 8.5) and generates at 2.9 (2.8
  before, llama.cpp 2.7).
- **A prompt batch of 64 on ARM**, as on x86. It was 32. With the faster
  kernels, 64 reads prompts 7 percent faster on the A733, for about 5 MB
  more scratch memory.
- **Prompts read ahead of the multiply.** While a tile of rows meets the
  batch, the next tile's rows are already being fetched from memory. On x86
  Llama 3.2 1B (Q4_K_M) reads a 256-token prompt about 6 percent faster (876
  against 828 tokens per second on 8 cores), and Gemma 4 E2B (Q4_0) is
  unchanged.
- **Thread counts on ARM boards.** Physical cores are now told apart by the
  CPUs that share them. Boards whose clusters number their cores from zero
  (the Allwinner A733) were counted 6 cores short of 8, and read prompts
  about 15 percent slower. Thread counts also follow the CPU affinity mask
  now, so `taskset` limits them.
- **`smallm rm` asks first**, as `uninstall` does. `--yes` skips the
  question. `smallm list --help` and `smallm rm --help` work.
- **Sampling defaults from the model file.** The settings a model file
  recommends (`general.sampling.*`: temperature, top-k, top-p, min-p, the
  repetition penalty and its window, XTC and Mirostat) are the defaults,
  as llama.cpp reads them. `smallm.conf` and the command line still win,
  and the file's sampling settings default to `auto`. A settings file
  written by 0.3.0 or earlier spells out the old defaults (`temp = 0.8`,
  `batch = 32` and the rest). Those values now read as `auto`, so they do
  not hide the model's settings. Values that were changed are kept.
- **Six more samplers**, in llama.cpp's order and with its option names:
  typical (`--typical`), top-n-sigma (`--top-nsigma`), XTC
  (`--xtc-probability`, `--xtc-threshold`), dynamic temperature
  (`--dynatemp-range`, `--dynatemp-exp`), Mirostat 1 and 2 (`--mirostat`,
  `--mirostat-ent`, `--mirostat-lr`) and logit bias
  (`--logit-bias TOKEN+BIAS`, repeatable). The server reads them from
  requests: `typical_p`, `top_n_sigma`, `xtc_probability`,
  `xtc_threshold`, `dynatemp_range`, `dynatemp_exponent`, `mirostat`,
  `mirostat_tau`, `mirostat_eta`, and `logit_bias` as OpenAI's object or
  llama.cpp's list of pairs.
- **`smallm serve` takes the sampling options** as defaults for requests
  that do not give their own.
- **A switch for thinking.** `--think off` makes Qwen3, LFM3, SmolLM3 and
  RWKV-7 G1 answer without reasoning, written the way each model's own
  template writes it. `--think on` turns it on for Gemma 4, whose reasoning
  is now kept apart from its answer. gpt-oss always reasons and takes
  `--think low`, `medium` or `high`. The server takes
  `chat_template_kwargs.enable_thinking` and `reasoning_effort` per
  request, and `serve --think` sets its default.
- **Larger prompt batches on x86 and for models with experts.** Prompts
  are read 64 tokens at a time on x86 (32 before), and 128 for models with
  experts on every machine, whose batch is split among the experts. On an
  Intel Core i7-14700K, dense models read prompts up to 11 percent faster
  for 2 to 6 MB more scratch memory. The expert models read them about 44
  percent faster: DeepSeek-Coder-V2-Lite at 189 tokens per second against
  llama.cpp's 162 (0.83 times llama.cpp before), for 44 MB.
- **`--cpus`** runs on chosen CPUs, such as one cluster of a board, and the
  thread counts follow them. Linux and Android. The `cpus` setting does the
  same.
- **`--mlock`** reads the whole model into memory at load and keeps it
  there, for boards whose storage is too slow to read pages back. It needs
  a locked-memory limit (`ulimit -l`) as large as the file.
- `--max-tokens` says in its help that it counts reasoning tokens.
- **Inkling 2 and Inkling 2 Mini** (Thinking Machines), the `inkling2` and
  `inkling2_loop` architectures. Their blocks attend over the outputs of
  earlier blocks instead of reading one residual stream. Attention has a
  learned bias on distances instead of rotation, and short convolutions run
  over the keys, the values and both block outputs. Inkling 2 Mini runs
  layers 6 to 17 three times, each pass with its own cache. Its tokenizer
  rule, its chat format (`inkling`, with the thinking effort set by
  `--think`), and its reasoning markers come with it. Greedy output
  matches llama.cpp b12711, and logits agree at a cosine similarity of
  0.9997 (0.99994 on a K-quant copy). With the 9.1 GB UD-Q2_K_XL file,
  SmaLLM reads prompts 15 percent faster and generates 13 percent faster
  than llama.cpp, and holds 154 MB of anonymous memory after 256 tokens
  where llama.cpp holds 1.45 GB.
- **NVFP4, Q1_0 and Q2_0 weights**, which Inkling 2 Mini's experts use,
  each expanding to exactly ggml's numbers. NVFP4 and Q2_0 have AVX2 and
  NEON kernels and run at Q4_0's speed on x86. Q1_0 runs portable code.
  Expert tensors may also carry one scale per expert (`.scale`), which
  conversions from NVFP4 keep apart from the weights.
- **Saved convolution states stay under 16 MB together**, the oldest
  dropped first. They grew with the context before, by 3.8 MB every 256
  positions for Inkling 2 Mini. A cut before the oldest saved state reads
  the context again from its start.
- **Word splitting** for the four families llama.cpp added since 0.3.0's
  reference: `inkling2`, `tekken-num3`, `soprano` and `zonos3` (71 in all).
- **Sizes.** The program is 0.89 to 1.40 MB depending on the platform
  (0.82 to 1.26 in 0.3.0), and the shared library 0.70 to 0.96 MB, with
  Inkling 2, three weight formats, six samplers and the NEON kernels above.

## 0.3.0 - 2026-11-24

- **Prompt threads.** Prompts are read on every physical core, efficiency
  cores included, while generation stays on the performance cores.
  `--threads-batch` (and the `threads-batch` setting) chooses the count.
  Prompts read about 28 percent faster on an Intel Core i7-14700K.
- **Embeddings and reranking.** BERT and nomic-bert models run with
  `smallm embed` and `smallm rerank`, and the server answers
  `/v1/embeddings` and `/v1/rerank`. Their vectors and scores match
  llama.cpp's (cosine similarity 0.9999996 or better).
- **Encoder tokenizers.** WordPiece (BERT) and Unigram (T5, XLM-RoBERTa),
  both matching llama.cpp token for token on its test texts.
- **Weight formats.** The i-quants IQ1_S, IQ1_M, IQ2_XXS, IQ2_XS, IQ2_S,
  IQ3_XXS, IQ3_S and IQ4_XS, the ternary TQ1_0 and TQ2_0, and MXFP4. Each
  expands to exactly ggml's numbers, which a test checks for every format.
- **Gemma 2 and Phi.** `gemma2` caps attention scores and windows every
  other layer. `phi3` covers Phi-3, Phi-3.5 and Phi-4-mini, with LongRoPE's
  two sets of rotary divisors chosen by the context length. `phi2` covers
  Phi-2 and Phi-1.5: LayerNorm, and attention and the feed-forward network
  side by side.
- **gpt-oss.** Attention sinks, biased experts, OpenAI's clamped SwiGLU and
  the Harmony chat format. MXFP4, IQ4_NL and IQ4_XS got AVX2 and NEON
  kernels, so gpt-oss-20b generates about as fast as llama.cpp and reads
  prompts faster.
- **DeepSeek.** `deepseek2` (DeepSeek V2, V2-Lite, V3, R1, Moonlight, Kimi)
  with latent attention, whose cache holds one compressed row per position:
  4.4 times smaller than llama.cpp's for older files. V3's routing by
  groups of experts. `deepseek` for DeepSeek-MoE-16B. The DeepSeek V2 and
  Kimi chat formats.
- **Mamba.** `mamba` (with Falcon Mamba), `mamba2`, and `granitehybrid`
  (IBM Granite 4.0 H, Mamba 2 blocks with attention and experts). Mamba
  2.8B holds 88 MB of its own memory, where llama.cpp holds 1,436 MB.
- **RWKV.** `rwkv6` and `rwkv7`, with the RWKV World tokenizer and chat
  format. RWKV-7 1.5B holds 38 MB of its own memory against llama.cpp's
  723 MB.
- **Recurrent states** of Mamba and RWKV blocks are saved just before the
  last token of each prompt, so the next turn of a chat, or an answer
  asked for again, does not read the conversation again.
- **Half the cache memory.** The key/value cache keeps 16-bit floats, as
  llama.cpp does. A full 4,096-token context of Llama 3.2 1B now holds
  176 MB of SmaLLM's own memory instead of 310 MB (llama.cpp: 636 MB), and
  generation there is about 14 percent faster. `--cache-type f32` (and the
  `cache-type` setting, and `cache_type` in the C API) keeps 32-bit floats.
- **YaRN** position scaling, which gpt-oss and DeepSeek use and some Qwen
  files ask for.
- **Docs.** The contributor guide moved to `docs/CONTRIBUTING.md`, next to
  a new `docs/DEVELOPMENT.md` on running and measuring SmaLLM on
  single-board computers. `.gitignore` covers key and environment files.
- **Reasoning.** What thinking models write before their answer (between
  `<think>` tags, or on Harmony's analysis channel) is shown faint in a
  chat and kept out of the conversation. The server returns it as
  `reasoning_content`, as llama.cpp does.

## 0.2.0 - 2026-11-24

- **Architectures.** Fourteen in all. New: `gemma4`, `lfm2`, `lfm3`,
  `granite`, `olmoe`, `smollm3`, and the mixture-of-experts `qwen2moe`,
  `qwen3moe`, `granitemoe` and `lfm2moe`, as well as Mixtral, which is a
  `llama` with experts. Layers can differ in how they mix positions, in
  their head count and width, rotation, window and feed-forward width.
  Layers that reuse an earlier layer's keys and values (Gemma 4) cost no
  cache memory, and after the last layer that keeps state, only the token
  whose logits are wanted is computed.
- **Mixtures of experts.** Every expert in use runs in one multiply over
  the tokens routed to it, so a generated token wakes the threads twice
  per layer, however many experts it uses.
- **Hybrid models.** Short convolution blocks, as in LFM2 and LFM3, keep a
  few kilobytes of state. A rollback of up to eight tokens costs nothing,
  and a longer one goes back to a state saved every 256 tokens.
- **A full context.** `--overflow middle` keeps the start (the system prompt
  and first question) and drops the oldest tokens after it, `slide` drops
  the oldest tokens, and `stop` ends the answer. The kept tokens are not
  read again: their cached keys are rotated to their new positions.
- **Settings.** One file, `smallm.conf`, holds every setting. `smallm config`
  shows it, and `smallm config --reset` restores the defaults.
- **Uninstall.** `smallm uninstall` removes the program, its models and its
  settings, and the installers' uninstall options use it.
- **Installers.** They install what SmaLLM needs, after asking: curl for
  downloads, and Rust and a C compiler for a build from source. Without
  git, the source comes as an archive.
- **Tokenizers.** The word splitting rules of all 67 BPE families llama.cpp
  knows, run by a small regular expression engine, and Gemma 4's tokenizer.
  End tokens are found as llama.cpp finds them.
- **Chat formats.** Gemma 4's and Granite's.
- **Readouts.** Speed and context use after each answer in a terminal, and
  in the server's responses as llama.cpp's `timings`.
- **Downloads.** One progress bar under a log of every step, with resumed
  downloads checked against Hugging Face's SHA-256. The installers show the
  same.

## 0.1.0 - 2026-11-23

The first version.

- **The engine.** Loads GGUF models by memory mapping and runs them on the
  CPU. No dependencies outside the Rust standard library.
- **Architectures.** `llama`, `qwen2`, `qwen3` and `gemma3`, which covers
  Llama 2 and 3, TinyLlama, SmolLM2, Mistral, Qwen2.5, Qwen3 and Gemma 3.
- **Weight formats.** F32, F16, BF16, Q4_0, Q4_1, Q5_0, Q5_1, Q8_0, Q2_K,
  Q3_K, Q4_K, Q5_K, Q6_K and IQ4_NL.
- **Kernels.** AVX2 on x86-64, with AVX-VNNI where the CPU has it, and
  NEON on AArch64, with the dot product extension where the CPU has it. A
  portable fallback runs everywhere else.
- **Prompt reading in tiles.** A batch of tokens multiplies several weight
  rows at once, unpacked once per batch and interleaved so that one SIMD
  multiply serves all of them.
- **Memory.** Weights are never copied out of the model file. With a model
  loaded and a 4,096-token context, the engine holds 2 to 8 MB of its own.
- **Tokenizers.** SentencePiece and byte-level BPE, with the Llama 3, Qwen,
  SmolLM and GPT-2 word splitting rules.
- **Context.** The key/value cache grows in chunks as the context fills, so
  the window has no built-in limit. Tested with 262,144 tokens.
- **The program.** `smallm run`, `serve`, `pull`, `list`, `rm`, `info`,
  `bench` and `tokenize`.
- **The server.** An OpenAI-compatible API with streaming, and the
  tokenize and detokenize endpoints of llama.cpp's server.
- **Sampling.** Temperature, top-k, top-p, min-p, and repetition, frequency
  and presence penalties.
- **Libraries.** A C API as a shared and a static library, with a header,
  and a Python binding built on it.
