"""Python binding for SmaLLM, on the C API.

One file, standard library only. Copy it next to your program, or put its
folder on PYTHONPATH.

    import smallm

    model = smallm.Model("model.gguf")
    session = model.session()
    answer = session.chat([{"role": "user", "content": "Hello!"}])
    print(answer)

Pass on_text=callback to chat or generate to receive the answer piece by
piece while it is written. Session.request takes everything else the engine
does, such as JSON schemas and tools, in the form of OpenAI's API:

    reply = session.request(messages=[{"role": "user", "content": "Two colors?"}],
                            response_format={"type": "json_object"}, temperature=0)
    print(reply["text"])

The shared library is looked up in this order: the SMALLM_LIB environment
variable, the folder of this file, then the system's library path.
"""

import ctypes
import ctypes.util
import json
import os
import sys

__all__ = [
    "DEVICE_AUTO",
    "Embedder",
    "Media",
    "Model",
    "Session",
    "SmallmError",
    "limit_threads",
    "version",
]

#: A `device` that stands for the GPUs there are. 0 is the CPU, and 1 the first GPU.
DEVICE_AUTO = 2**32 - 1


class SmallmError(RuntimeError):
    """A failure reported by the engine."""


class _SessionParams(ctypes.Structure):
    _fields_ = [
        ("n_ctx", ctypes.c_uint32),
        ("n_threads", ctypes.c_uint32),
        ("n_batch", ctypes.c_uint32),
        ("device", ctypes.c_uint32),
        ("n_threads_batch", ctypes.c_uint32),
        ("cache_type", ctypes.c_uint32),
        ("n_gpu_layers", ctypes.c_uint32),
    ]


class _SamplerParams(ctypes.Structure):
    _fields_ = [
        ("temperature", ctypes.c_float),
        ("top_k", ctypes.c_int32),
        ("top_p", ctypes.c_float),
        ("min_p", ctypes.c_float),
        ("repeat_penalty", ctypes.c_float),
        ("repeat_last_n", ctypes.c_int32),
        ("seed", ctypes.c_uint64),
        ("frequency_penalty", ctypes.c_float),
        ("presence_penalty", ctypes.c_float),
    ]


class _GenerateParams(ctypes.Structure):
    _fields_ = [
        ("max_tokens", ctypes.c_int32),
        ("sampler", _SamplerParams),
        ("stop", ctypes.POINTER(ctypes.c_char_p)),
        ("n_stop", ctypes.c_size_t),
    ]


class _Stats(ctypes.Structure):
    _fields_ = [
        ("prompt_tokens", ctypes.c_int32),
        ("reused_tokens", ctypes.c_int32),
        ("generated_tokens", ctypes.c_int32),
        ("prompt_seconds", ctypes.c_double),
        ("generate_seconds", ctypes.c_double),
        ("finish", ctypes.c_int32),
    ]


_TextCallback = ctypes.CFUNCTYPE(ctypes.c_bool, ctypes.POINTER(ctypes.c_char), ctypes.c_size_t, ctypes.c_void_p)
_PieceCallback = ctypes.CFUNCTYPE(
    ctypes.c_bool, ctypes.c_int32, ctypes.POINTER(ctypes.c_char), ctypes.c_size_t, ctypes.c_void_p
)

# The names of smallm_piece values, and of cache_type values, by number.
_PIECES = ["text", "reasoning", "tool_calls"]
_CACHE_TYPES = ["f16", "f32", "q8", "q4"]

# The names of smallm_finish values, by number.
_FINISH = ["end", "length", "stop", "context", "canceled"]


def _library_names():
    """File names the shared library may have on this system."""
    if sys.platform == "win32":
        return ["smallm.dll"]
    if sys.platform == "darwin":
        return ["libsmallm.dylib"]
    return ["libsmallm.so"]


def _load_library():
    """Finds and loads the shared library, and declares its functions."""
    candidates = []
    if os.environ.get("SMALLM_LIB"):
        candidates.append(os.environ["SMALLM_LIB"])
    here = os.path.dirname(os.path.abspath(__file__))
    candidates += [os.path.join(here, name) for name in _library_names()]
    found = ctypes.util.find_library("smallm")
    if found:
        candidates.append(found)
    candidates += _library_names()

    lib = None
    errors = []
    for path in candidates:
        try:
            lib = ctypes.CDLL(path)
            break
        except OSError as error:
            errors.append(f"{path}: {error}")
    if lib is None:
        raise SmallmError("the SmaLLM library was not found. Set SMALLM_LIB to its path.\n" + "\n".join(errors))

    c_void, c_char, c_int, c_size = ctypes.c_void_p, ctypes.c_char_p, ctypes.c_int32, ctypes.c_size_t
    signatures = {
        "smallm_version": ([], c_char),
        "smallm_limit_threads": ([ctypes.c_size_t], None),
        "smallm_last_error": ([], c_char),
        "smallm_model_load": ([c_char], c_void),
        "smallm_model_load_adapter": ([c_void, c_char, ctypes.c_float], c_int),
        "smallm_model_load_control_vector": ([c_void, c_char, ctypes.c_float], c_int),
        "smallm_model_free": ([c_void], None),
        "smallm_model_n_vocab": ([c_void], c_int),
        "smallm_model_n_ctx_train": ([c_void], c_int),
        "smallm_model_n_params": ([c_void], ctypes.c_uint64),
        "smallm_model_meta": ([c_void, c_char, ctypes.c_char_p, c_size], c_size),
        "smallm_model_has_chat_format": ([c_void], ctypes.c_bool),
        "smallm_tokenize": (
            [c_void, c_char, c_size, ctypes.POINTER(c_int), c_size, ctypes.c_bool, ctypes.c_bool],
            c_int,
        ),
        "smallm_token_to_piece": ([c_void, c_int, ctypes.c_char_p, c_size, ctypes.c_bool], c_int),
        "smallm_token_is_end": ([c_void, c_int], ctypes.c_bool),
        "smallm_session_new": ([c_void, ctypes.POINTER(_SessionParams)], c_void),
        "smallm_session_sibling": ([c_void], c_void),
        "smallm_session_use_predictor": ([c_void], c_int),
        "smallm_session_free": ([c_void], None),
        "smallm_session_save": ([c_void, c_char], c_int),
        "smallm_session_load": ([c_void, c_char], c_int),
        "smallm_session_n_ctx": ([c_void], c_int),
        "smallm_session_n_tokens": ([c_void], c_int),
        "smallm_session_truncate": ([c_void, c_size], None),
        "smallm_eval": ([c_void, ctypes.POINTER(c_int), c_size], c_int),
        "smallm_logits": ([c_void], ctypes.POINTER(ctypes.c_float)),
        "smallm_sampler_default_params": ([], _SamplerParams),
        "smallm_generate": (
            [c_void, c_char, ctypes.POINTER(_GenerateParams), _TextCallback, c_void, ctypes.POINTER(_Stats)],
            c_int,
        ),
        "smallm_chat": (
            [
                c_void,
                ctypes.POINTER(ctypes.c_char_p),
                ctypes.POINTER(ctypes.c_char_p),
                c_size,
                ctypes.POINTER(_GenerateParams),
                _TextCallback,
                c_void,
                ctypes.POINTER(_Stats),
            ],
            c_int,
        ),
        "smallm_model_load_encoders_on": ([c_void, c_char, ctypes.c_uint32, ctypes.c_uint32], c_int),
        "smallm_model_sees": ([c_void], ctypes.c_bool),
        "smallm_model_hears": ([c_void], ctypes.c_bool),
        "smallm_media_new_image": ([c_void, c_char, ctypes.c_uint32, ctypes.c_uint32], c_void),
        "smallm_media_new_sound": ([c_void, ctypes.POINTER(ctypes.c_float), c_size, ctypes.c_uint32], c_void),
        "smallm_media_load": ([c_void, c_char, c_size], c_void),
        "smallm_media_rows": ([c_void], c_size),
        "smallm_media_free": ([c_void], None),
        "smallm_request_media": (
            [
                c_void,
                c_char,
                ctypes.POINTER(c_void),
                c_size,
                _PieceCallback,
                c_void,
                ctypes.POINTER(_Stats),
            ],
            c_int,
        ),
        "smallm_embedder_new_on": ([c_void, c_char, ctypes.c_uint32, ctypes.c_uint32], c_void),
        "smallm_embedder_free": ([c_void], None),
        "smallm_embed": ([c_void, c_char, ctypes.POINTER(ctypes.c_float), c_size], c_int),
        "smallm_embed_many": (
            [c_void, ctypes.POINTER(c_char), c_size, ctypes.POINTER(ctypes.c_float), c_size],
            c_int,
        ),
        "smallm_rerank": ([c_void, c_char, c_char, ctypes.POINTER(ctypes.c_float)], c_int),
        "smallm_rerank_many": (
            [c_void, c_char, ctypes.POINTER(c_char), c_size, ctypes.POINTER(ctypes.c_float)],
            c_int,
        ),
    }
    for name, (argtypes, restype) in signatures.items():
        function = getattr(lib, name)
        function.argtypes = argtypes
        function.restype = restype
    return lib


_lib = _load_library()


def _last_error():
    return (_lib.smallm_last_error() or b"unknown error").decode("utf-8", "replace")


def limit_threads(threads):
    """Computes on at most this many threads from now on, or on all if it is 0.

    Any thread may call it at any time, also while others generate."""
    _lib.smallm_limit_threads(threads)


def version():
    """The version of the engine, such as "0.1.0"."""
    return _lib.smallm_version().decode()


class Model:
    """A model file, opened and ready to run."""

    def __init__(self, path):
        self._handle = _lib.smallm_model_load(os.fsencode(path))
        if not self._handle:
            raise SmallmError(_last_error())

    def load_adapter(self, path, scale=1.0):
        """Adds a LoRA adapter, scaled. Only before a session is made."""
        if _lib.smallm_model_load_adapter(self._handle, os.fsencode(path), scale) < 0:
            raise SmallmError(_last_error())

    def load_control_vector(self, path, scale=1.0):
        """Adds a control vector, scaled. Only before a session is made."""
        if _lib.smallm_model_load_control_vector(self._handle, os.fsencode(path), scale) < 0:
            raise SmallmError(_last_error())

    def load_encoders(self, path, threads=0, device=0):
        """Opens what the model sees or hears through, its mmproj file.

        Most of its work is done on device, numbered as for a session.
        """
        if _lib.smallm_model_load_encoders_on(self._handle, os.fsencode(path), threads, device) < 0:
            raise SmallmError(_last_error())

    @property
    def sees(self):
        """Whether it sees images, once its encoders are open."""
        return _lib.smallm_model_sees(self._handle)

    @property
    def hears(self):
        """Whether it hears sounds, once its encoders are open."""
        return _lib.smallm_model_hears(self._handle)

    def image(self, pixels, width, height):
        """What it sees of an image: bytes, three for each pixel, row after row.

        A request may ask about it as often as it likes. See Session.request."""
        pixels = bytes(pixels)
        if len(pixels) != 3 * width * height:
            raise ValueError(f"{len(pixels)} bytes are not {width} by {height} pixels")
        return Media(_lib.smallm_media_new_image(self._handle, pixels, width, height))

    def sound(self, samples, rate):
        """What it hears of a sound: samples between -1 and 1 at a rate a second."""
        samples = (ctypes.c_float * len(samples))(*samples)
        return Media(_lib.smallm_media_new_sound(self._handle, samples, len(samples), rate))

    def media(self, file):
        """The same of a PNG, JPEG or WAV file, by its path or as bytes."""
        if not isinstance(file, (bytes, bytearray)):
            with open(file, "rb") as opened:
                file = opened.read()
        return Media(_lib.smallm_media_load(self._handle, bytes(file), len(file)))

    def close(self):
        """Releases the model. Sessions made from it keep working."""
        if self._handle:
            _lib.smallm_model_free(self._handle)
            self._handle = None

    def __del__(self):
        self.close()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()

    @property
    def n_vocab(self):
        """Number of tokens in the vocabulary."""
        return _lib.smallm_model_n_vocab(self._handle)

    @property
    def n_ctx_train(self):
        """The context length the model was trained with."""
        return _lib.smallm_model_n_ctx_train(self._handle)

    @property
    def n_params(self):
        """Total number of weights."""
        return _lib.smallm_model_n_params(self._handle)

    @property
    def has_chat_format(self):
        """True when Session.chat works with this model."""
        return _lib.smallm_model_has_chat_format(self._handle)

    def meta(self, key):
        """A metadata value of the file as text, or None when it is missing."""
        needed = _lib.smallm_model_meta(self._handle, key.encode(), None, 0)
        if needed == 0:
            return None
        buffer = ctypes.create_string_buffer(needed + 1)
        _lib.smallm_model_meta(self._handle, key.encode(), buffer, needed + 1)
        return buffer.value.decode("utf-8", "replace")

    def tokenize(self, text, add_special=True, parse_special=False):
        """Converts text to a list of token ids."""
        data = text.encode("utf-8")
        capacity = len(data) + 16
        while True:
            tokens = (ctypes.c_int32 * capacity)()
            count = _lib.smallm_tokenize(self._handle, data, len(data), tokens, capacity, add_special, parse_special)
            if count < 0:
                raise SmallmError(_last_error())
            if count <= capacity:
                return list(tokens[:count])
            capacity = count

    def piece(self, token, special=False):
        """The bytes a token stands for."""
        buffer = ctypes.create_string_buffer(64)
        needed = _lib.smallm_token_to_piece(self._handle, token, buffer, len(buffer), special)
        if needed > len(buffer):
            buffer = ctypes.create_string_buffer(needed)
            needed = _lib.smallm_token_to_piece(self._handle, token, buffer, len(buffer), special)
        return buffer.raw[: max(needed, 0)]

    def is_end(self, token):
        """True when the token ends a generation."""
        return _lib.smallm_token_is_end(self._handle, token)

    def session(self, n_ctx=0, threads=0, batch=0, cache_type="f16", device=0):
        """Starts an empty conversation. Zero lets the engine choose.

        cache_type is what the key/value cache keeps: "f16", "q8" for about
        half the memory, "q4" for about a third, or "f32" for exactly what
        was computed. device is 0 for the CPU, 1 for the first GPU, and
        DEVICE_AUTO for those that suit the model. GPUs keep "f16".
        """
        return Session(self, n_ctx, threads, batch, cache_type, device)

    def embedder(self, pooling=None, threads=0, device=0):
        """Prepares to make embeddings, or to score documents.

        pooling is "mean", "cls" or "last", or None for what the model's
        file says. The work is done on device, numbered as for a session.
        """
        return Embedder(self, pooling, threads, device)


class Session:
    """One conversation with a model."""

    # What there is to release when the arguments are refused.
    _handle = None

    def __init__(self, model, n_ctx=0, threads=0, batch=0, cache_type="f16", device=0):
        if cache_type not in _CACHE_TYPES:
            raise SmallmError(f"cache_type is one of {', '.join(_CACHE_TYPES)}")
        params = _SessionParams(n_ctx, threads, batch, device, 0, _CACHE_TYPES.index(cache_type), 0)
        self._start(model, _lib.smallm_session_new(model._handle, ctypes.byref(params)))

    def _start(self, model, handle):
        self.model = model
        self._handle = handle
        if not self._handle:
            raise SmallmError(_last_error())
        #: What the last generation did, as a dict.
        self.stats = None

    def sibling(self):
        """Starts another conversation that shares this one's threads and buffers.

        Siblings may be used from different threads, and what they generate
        at the same time is computed together.
        """
        other = Session.__new__(Session)
        other._start(self.model, _lib.smallm_session_sibling(self._handle))
        return other

    def use_predictor(self):
        """Lets the model's own block for multi-token prediction guess ahead.

        Answers come faster and stay the same. Returns whether the model has
        such a block, as some files of Qwen3.5 do.
        """
        found = _lib.smallm_session_use_predictor(self._handle)
        if found < 0:
            raise SmallmError(_last_error())
        return found > 0

    def save(self, path):
        """Writes the context to a file."""
        if _lib.smallm_session_save(self._handle, os.fsencode(path)) != 0:
            raise SmallmError(_last_error())

    def load(self, path):
        """Replaces the context with one saved from the same model and settings."""
        if _lib.smallm_session_load(self._handle, os.fsencode(path)) != 0:
            raise SmallmError(_last_error())

    def close(self):
        """Releases the session."""
        if self._handle:
            _lib.smallm_session_free(self._handle)
            self._handle = None

    def __del__(self):
        self.close()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()

    @property
    def n_ctx(self):
        """The context window in tokens."""
        return _lib.smallm_session_n_ctx(self._handle)

    @property
    def n_tokens(self):
        """Number of tokens in the context."""
        return _lib.smallm_session_n_tokens(self._handle)

    def clear(self):
        """Empties the context."""
        _lib.smallm_session_truncate(self._handle, 0)

    def eval(self, tokens):
        """Appends tokens to the context."""
        array = (ctypes.c_int32 * len(tokens))(*tokens)
        if _lib.smallm_eval(self._handle, array, len(tokens)) != 0:
            raise SmallmError(_last_error())

    def logits(self):
        """The scores for the next token, one per vocabulary entry."""
        pointer = _lib.smallm_logits(self._handle)
        return pointer[: self.model.n_vocab]

    def _params(self, max_tokens, temperature, top_k, top_p, min_p, repeat_penalty, seed, stop):
        """Builds the generation options. Keeps the stop strings alive."""
        sampler = _lib.smallm_sampler_default_params()
        if temperature is not None:
            sampler.temperature = temperature
        if top_k is not None:
            sampler.top_k = top_k
        if top_p is not None:
            sampler.top_p = top_p
        if min_p is not None:
            sampler.min_p = min_p
        if repeat_penalty is not None:
            sampler.repeat_penalty = repeat_penalty
        # A fresh seed per call unless one is given, so answers vary.
        sampler.seed = int.from_bytes(os.urandom(8), "little") if seed is None else seed
        stop = [stop] if isinstance(stop, str) else list(stop or [])
        stop_array = (ctypes.c_char_p * len(stop))(*[text.encode("utf-8") for text in stop])
        return _GenerateParams(max_tokens, sampler, stop_array, len(stop)), stop_array

    def _run(self, call, on_text):
        """Runs a generation, passing each piece of text to on_text."""
        pending = bytearray()

        def receive(text, length, _user):
            # A piece always ends on a whole character, so this decodes.
            pending.extend(ctypes.string_at(text, length))
            piece = pending.decode("utf-8", "replace")
            pending.clear()
            return on_text(piece) is not False

        stats = _Stats()
        self._finish(call(_TextCallback(receive), ctypes.byref(stats)), stats)

    def _finish(self, status, stats):
        """Checks how a generation ended, and keeps what it did."""
        if status != 0:
            raise SmallmError(_last_error())
        self.stats = {
            "prompt_tokens": stats.prompt_tokens,
            "reused_tokens": stats.reused_tokens,
            "generated_tokens": stats.generated_tokens,
            "prompt_seconds": stats.prompt_seconds,
            "generate_seconds": stats.generate_seconds,
            "finish": _FINISH[stats.finish] if 0 <= stats.finish < len(_FINISH) else "unknown",
        }

    def generate(self, prompt, on_text=None, max_tokens=0, temperature=None, top_k=None, top_p=None, min_p=None,
                 repeat_penalty=None, seed=None, stop=None):
        """Completes a plain text prompt and returns the completion.

        on_text, when given, receives each piece as it is produced. Return
        False from it to stop early.
        """
        params, _keep = self._params(max_tokens, temperature, top_k, top_p, min_p, repeat_penalty, seed, stop)
        pieces = []

        def collect(piece):
            pieces.append(piece)
            return on_text(piece) if on_text else True

        self._run(
            lambda callback, stats: _lib.smallm_generate(
                self._handle, prompt.encode("utf-8"), ctypes.byref(params), callback, None, stats
            ),
            collect,
        )
        return "".join(pieces)

    def chat(self, messages, on_text=None, max_tokens=0, temperature=None, top_k=None, top_p=None, min_p=None,
             repeat_penalty=None, seed=None, stop=None):
        """Answers a conversation and returns the answer.

        messages is a list of {"role": ..., "content": ...} dicts, with the
        roles "system", "user" and "assistant". The context is kept between
        calls, so only new messages cost time.
        """
        params, _keep = self._params(max_tokens, temperature, top_k, top_p, min_p, repeat_penalty, seed, stop)
        count = len(messages)
        roles = (ctypes.c_char_p * count)(*[message["role"].encode("utf-8") for message in messages])
        contents = (ctypes.c_char_p * count)(*[message["content"].encode("utf-8") for message in messages])
        pieces = []

        def collect(piece):
            pieces.append(piece)
            return on_text(piece) if on_text else True

        self._run(
            lambda callback, stats: _lib.smallm_chat(
                self._handle, roles, contents, count, ctypes.byref(params), callback, None, stats
            ),
            collect,
        )
        return "".join(pieces)


    def request(self, on_piece=None, media=(), **fields):
        """Answers a request in the form of OpenAI's API.

        The fields are those of a chat completion (messages=...) or of a
        plain completion (prompt=...): sampling settings, response_format,
        grammar, tools, tool_choice, reasoning_effort, chat_template_kwargs
        and the rest. Returns a dict with the "text", the "reasoning" and
        the "tool_calls" of the answer.

        on_piece, when given, receives the kind of each piece ("text",
        "reasoning" or "tool_calls") and the piece, as they are produced.
        Return False from it to stop early.

        media are images and sounds that the model made something of. Each
        <__media__> in the texts says where the next one goes, and those
        without a place go before what the user said last.
        """
        reply = {"text": "", "reasoning": "", "tool_calls": []}

        def receive(kind, text, length, _user):
            piece = ctypes.string_at(text, length).decode("utf-8", "replace")
            name = _PIECES[kind]
            if name == "tool_calls":
                piece = json.loads(piece)
            reply[name] += piece
            return on_piece(name, piece) is not False if on_piece else True

        stats = _Stats()
        body = json.dumps(fields).encode("utf-8")
        handles = (ctypes.c_void_p * len(media))(*(item._handle for item in media))
        status = _lib.smallm_request_media(
            self._handle, body, handles, len(media), _PieceCallback(receive), None, ctypes.byref(stats)
        )
        self._finish(status, stats)
        return reply


class Media:
    """What a model reads of an image or a sound. Model.image, Model.sound and
    Model.media make one."""

    def __init__(self, handle):
        self._handle = handle
        if not handle:
            raise SmallmError(_last_error())

    @property
    def rows(self):
        """How many places of a context it takes."""
        return _lib.smallm_media_rows(self._handle)

    def close(self):
        """Releases it. Sessions that read it keep working."""
        if self._handle:
            _lib.smallm_media_free(self._handle)
            self._handle = None

    def __del__(self):
        self.close()


class Embedder:
    """Makes embeddings with a model, or scores documents with a reranking one."""

    def __init__(self, model, pooling=None, threads=0, device=0):
        name = pooling.encode("utf-8") if pooling else None
        self._handle = _lib.smallm_embedder_new_on(model._handle, name, threads, device)
        if not self._handle:
            raise SmallmError(_last_error())

    def close(self):
        """Releases the embedder."""
        if self._handle:
            _lib.smallm_embedder_free(self._handle)
            self._handle = None

    def __del__(self):
        self.close()

    def embed(self, text):
        """The embedding of a text, a list of floats of length one."""
        capacity = 1024
        while True:
            vector = (ctypes.c_float * capacity)()
            count = _lib.smallm_embed(self._handle, text.encode("utf-8"), vector, capacity)
            if count < 0:
                raise SmallmError(_last_error())
            if count <= capacity:
                return list(vector[:count])
            capacity = count

    def embed_all(self, texts):
        """The embeddings of several texts, a list for each. Short texts are read
        together, which takes less time than one after the other."""
        if not texts:
            return []
        texts = (ctypes.c_char_p * len(texts))(*(text.encode("utf-8") for text in texts))
        width = 1024
        while True:
            room = width * len(texts)
            vectors = (ctypes.c_float * room)()
            count = _lib.smallm_embed_many(self._handle, texts, len(texts), vectors, room)
            if count < 0:
                raise SmallmError(_last_error())
            if count <= width:
                return [list(vectors[at : at + count]) for at in range(0, count * len(texts), count)]
            width = count

    def rerank(self, query, document):
        """How well a document answers a query."""
        score = ctypes.c_float()
        status = _lib.smallm_rerank(
            self._handle, query.encode("utf-8"), document.encode("utf-8"), ctypes.byref(score)
        )
        if status != 0:
            raise SmallmError(_last_error())
        return score.value

    def rerank_all(self, query, documents):
        """How well each of several documents answers a query. Short ones are read
        together."""
        scores = (ctypes.c_float * len(documents))()
        texts = (ctypes.c_char_p * len(documents))(*(text.encode("utf-8") for text in documents))
        if _lib.smallm_rerank_many(self._handle, query.encode("utf-8"), texts, len(texts), scores) != 0:
            raise SmallmError(_last_error())
        return list(scores)


if __name__ == "__main__":
    # A small demonstration: python3 smallm.py model.gguf "your prompt"
    if len(sys.argv) < 3:
        sys.exit("usage: python3 smallm.py model.gguf prompt")
    def show(piece):
        print(piece, end="", flush=True)

    with Model(sys.argv[1]) as demo_model, demo_model.session() as demo_session:
        if demo_model.has_chat_format:
            demo_session.chat([{"role": "user", "content": sys.argv[2]}], on_text=show, max_tokens=256)
        else:
            demo_session.generate(sys.argv[2], on_text=show, max_tokens=256)
        print()
        print(demo_session.stats, file=sys.stderr)
