#!/usr/bin/env python3
"""Writes tiny random models, one per architecture, and compares the engines on them.

Many architectures only exist as models too large to test with. A random
model of a few hundred kilobytes runs the same code in both engines, and any
difference in the math shows in its logits.

    tiny.py OUT                         writes OUT/<name>.gguf for every entry
    tiny.py OUT --ref ./ref             also runs llama.cpp and SmaLLM on them
    tiny.py OUT --ref ./ref glm4 qwen2  only these

Some of the models also run with a random LoRA adapter.

`ref` is built as README.md says. SmaLLM runs through tests/compare.rs.
Nothing here needs a package: the GGUF writer is below.
"""

import array
import os
import random
import re
import struct
import subprocess
import sys
import zlib

D, HEADS, KV, FF, LAYERS, VOCAB = 64, 4, 2, 96, 4, 288
HEAD = D // HEADS
IDS = 48


# The GGUF file format.

def pack_string(text):
    data = text.encode()
    return struct.pack("<Q", len(data)) + data


class U64(list):
    """A list that is written as 64-bit numbers."""


class Signed(int):
    """A number that is written with a sign."""


def pack_value(value):
    """A metadata value with its type in front."""
    if isinstance(value, bool):
        return struct.pack("<I?", 7, value)
    if isinstance(value, Signed):
        return struct.pack("<Ii", 5, value)
    if isinstance(value, int):
        return struct.pack("<II", 4, value)
    if isinstance(value, float):
        return struct.pack("<If", 6, value)
    if isinstance(value, str):
        return struct.pack("<I", 8) + pack_string(value)
    assert isinstance(value, list) and value
    first = value[0]
    if isinstance(value, U64):
        kind, items = 10, b"".join(struct.pack("<Q", v) for v in value)
    elif isinstance(first, bool):
        kind, items = 7, b"".join(struct.pack("<?", v) for v in value)
    elif isinstance(first, int):
        kind, items = 5, b"".join(struct.pack("<i", v) for v in value)
    elif isinstance(first, float):
        kind, items = 6, b"".join(struct.pack("<f", v) for v in value)
    else:
        kind, items = 8, b"".join(pack_string(v) for v in value)
    return struct.pack("<IIQ", 9, kind, len(value)) + items


def compared_ids(count=IDS):
    """The first token ids that the engines evaluate."""
    chooser = random.Random(7)
    return [chooser.randrange(3, VOCAB) for _ in range(count)]


class Model:
    """Metadata and tensors of one file. Shapes are given as rows, columns."""

    def __init__(self, arch, seed, vocab=VOCAB):
        self.arch = arch
        self.vocab = vocab
        self.meta = {"general.architecture": arch, "general.name": "tiny " + arch}
        self.tensors = []
        self.random = random.Random(seed)

    def set(self, **values):
        for key, value in values.items():
            self.meta[self.arch + "." + key.replace("__", ".")] = value

    def add(self, name, *shape, scale=None, around=0.0):
        """A tensor of random floats, about as large as a trained model's."""
        count = 1
        for size in shape:
            count *= size
        if scale is None:
            scale = 1.0 / shape[-1] ** 0.5 if len(shape) > 1 else 0.3
        gauss = self.random.gauss
        data = array.array("f", (gauss(around, scale) for _ in range(count)))
        self.tensors.append((name, list(reversed(shape)), data))

    def add_ints(self, name, *shape, below):
        """A tensor of random integers from zero on."""
        count = 1
        for size in shape:
            count *= size
        data = array.array("i", (self.random.randrange(below) for _ in range(count)))
        self.tensors.append((name, list(reversed(shape)), data))

    def add_tokens(self, name, count):
        """A tensor of 64-bit integers, some of the tokens in order."""
        tokens = sorted(self.random.sample(range(3, self.vocab), count))
        self.tensors.append((name, [count], array.array("q", tokens)))

    def add_bytes(self, name, *shape):
        """A tensor of random 8-bit floats (E4M3), none of them above four."""
        count = 1
        for size in shape:
            count *= size
        draw = self.random.randrange
        data = array.array("B", (draw(0x48) + 0x80 * draw(2) for _ in range(count)))
        self.tensors.append((name, list(reversed(shape)), data))

    def norm(self, name, size, bias=False):
        self.add(name + ".weight", size, around=1.0, scale=0.2)
        if bias:
            self.add(name + ".bias", size, scale=0.1)

    def linear(self, name, rows, cols, bias=False):
        self.add(name + ".weight", rows, cols)
        if bias:
            self.add(name + ".bias", rows, scale=0.1)

    def write(self, path):
        head = [struct.pack("<IIQQ", 0x46554747, 3, len(self.tensors), len(self.meta))]
        for key, value in self.meta.items():
            head.append(pack_string(key) + pack_value(value))
        offset, body = 0, []
        for name, dims, data in self.tensors:
            head.append(pack_string(name) + struct.pack("<I", len(dims)))
            head.append(b"".join(struct.pack("<Q", size) for size in dims))
            kind = {"f": 0, "i": 26, "q": 27, "B": 43}[data.typecode]
            head.append(struct.pack("<IQ", kind, offset))
            raw = data.tobytes()
            raw += bytes(-len(raw) % 32)
            body.append(raw)
            offset += len(raw)
        head = b"".join(head)
        with open(path, "wb") as out:
            out.write(head + bytes(-len(head) % 32) + b"".join(body))


def vocabulary(model):
    """A SentencePiece vocabulary: the control tokens, every byte, and words."""
    tokens = ["<unk>", "<s>", "</s>"] + ["<0x%02X>" % byte for byte in range(256)]
    tokens += ["▁w%d" % i for i in range(model.vocab - len(tokens))]
    model.meta.update({
        "tokenizer.ggml.model": "llama",
        "tokenizer.ggml.tokens": tokens,
        "tokenizer.ggml.scores": [0.0] * 259 + [-float(i) for i in range(model.vocab - 259)],
        "tokenizer.ggml.token_type": [2, 3, 3] + [6] * 256 + [1] * (model.vocab - 259),
        "tokenizer.ggml.bos_token_id": 1,
        "tokenizer.ggml.eos_token_id": 2,
    })


def base(arch, layers=LAYERS, heads=HEADS, kv=KV, ff=FF, head=None, layer_norm=False, seed=1,
         vocab=VOCAB):
    """What every decoder's file has before its blocks."""
    model = Model(arch, seed, vocab)
    model.set(context_length=512, embedding_length=D, block_count=layers,
              feed_forward_length=ff, attention__head_count=heads,
              attention__head_count_kv=kv)
    if head:
        model.set(attention__key_length=head, attention__value_length=head)
    if layer_norm:
        model.set(attention__layer_norm_epsilon=1e-5)
    else:
        model.set(attention__layer_norm_rms_epsilon=1e-6)
    vocabulary(model)
    return model


def ends(model, bias=False, tied=False, gains=True, output_bias=False, scored=None):
    """The embeddings, the last norm and the output matrix, which may score a part of the tokens."""
    model.add("token_embd.weight", model.vocab, D, scale=1.0)
    if gains:
        model.norm("output_norm", D, bias)
    if not tied:
        model.linear("output", scored or model.vocab, D, output_bias)


def attention(model, i, heads=HEADS, kv=KV, head=HEAD, bias=False, out_bias=False, fused=False,
              norm=None, q_rows=None, value=None):
    name = "blk.%d." % i
    q, k, v = heads * head, kv * head, kv * (value or head)
    if fused:
        model.linear(name + "attn_qkv", q + k + v, D, bias)
    else:
        model.linear(name + "attn_q", q_rows or q, D, bias)
        model.linear(name + "attn_k", k, D, bias)
        model.linear(name + "attn_v", v, D, bias)
    model.linear(name + "attn_output", D, heads * (value or head), out_bias)
    if norm:
        model.norm(name + "attn_q_norm", head if norm == "head" else q)
        model.norm(name + "attn_k_norm", head if norm == "head" else k)


def network(model, i, ff=FF, kind="gated", bias=False):
    name = "blk.%d.ffn_" % i
    if kind == "gated":
        model.linear(name + "gate", ff, D, bias)
    model.linear(name + "up", 2 * ff if kind == "fused" else ff, D, bias)
    model.linear(name + "down", D, ff, bias)


def experts(model, i, count, ff=48, shared=0, choice_bias=False, shared_gate=False, latent=0,
            fused=False, gated=True, space="latent"):
    name = "blk.%d." % i
    model.linear(name + "ffn_gate_inp", count, D)
    width = latent or D
    if latent:
        model.linear(name + "ffn_%s_down" % space, latent, D)
        model.linear(name + "ffn_%s_up" % space, D, latent)
    if fused:
        model.add(name + "ffn_gate_up_exps.weight", count, 2 * ff, width)
    else:
        if gated:
            model.add(name + "ffn_gate_exps.weight", count, ff, width)
        model.add(name + "ffn_up_exps.weight", count, ff, width)
    model.add(name + "ffn_down_exps.weight", count, width, ff)
    if choice_bias:
        model.add(name + "exp_probs_b.bias", count, scale=0.2)
    if shared:
        model.linear(name + "ffn_gate_shexp", shared, D)
        model.linear(name + "ffn_up_shexp", shared, D)
        model.linear(name + "ffn_down_shexp", D, shared)
    if shared_gate:
        model.add(name + "ffn_gate_inp_shexp.weight", D, scale=0.2)


def decoder(arch, norms=("attn_norm", "ffn_norm"), post=(), layer_norm=False, norm_bias=False,
            attn=None, ffn=None, tied=False, meta=None, moe=None, dense_lead=0, base_args=None,
            output_bias=False, gains=True, extra=None, every=1, scored=None):
    """A stack of blocks with attention and a feed-forward network. Experts are in every
    `every`th block from `dense_lead` on."""
    sizes = base_args or {}
    model = base(arch, layer_norm=layer_norm, **sizes)
    if moe:
        options = dict(moe)
        used = options.pop("used", 2)
        model.set(expert_count=options["count"], expert_used_count=used,
                  expert_feed_forward_length=options.get("ff", 48))
    model.set(**(meta or {}))
    ends(model, norm_bias, tied, gains, output_bias, scored)
    heads = {"heads": sizes.get("heads", HEADS), "kv": sizes.get("kv", KV)}
    if sizes.get("head"):
        heads["head"] = sizes["head"]
    heads.update(attn or {})
    for i in range(sizes.get("layers", LAYERS)):
        for part in norms:
            model.norm("blk.%d.%s" % (i, part), D, norm_bias)
        for part in post:
            model.norm("blk.%d.%s" % (i, part), D)
        attention(model, i, **heads)
        if moe and i >= dense_lead and (i + 1) % every == 0:
            experts(model, i, **options)
        else:
            network(model, i, **{"ff": sizes.get("ff", FF), **(ffn or {})})
        if extra:
            extra(model, i)
    return model


def loud(model, part=".ffn_up."):
    """Networks whose activations are as large as those of trained models, where the exact GELU and
    its approximation differ."""
    for name, _, data in model.tensors:
        if part in name:
            for i, value in enumerate(data):
                data[i] = 8 * value
    return model


FOLDED = ("attn_q", "attn_k", "attn_v", "attn_qkv", "attn_gate", "attn_qkv_gate", "attn_output",
          "ffn_gate", "ffn_up", "ffn_down", "ffn_gate_exps", "ffn_up_exps", "ffn_down_exps",
          "ffn_gate_up_exps", "ffn_gate_shexp", "ffn_up_shexp", "ffn_down_shexp", "ssm_out",
          "shortconv.in_proj", "shortconv.out_proj")


def folded(model, block=16, signed=True):
    """The same file with weights that are said to be stored times signs and a Hadamard matrix, as
    Prism ML's ternary models are. They are random, so they stand for others then."""
    parts = [(name, name.split(".", 2)[-1].removesuffix(".weight"), dims[0])
             for name, dims, _ in model.tensors if name.endswith(".weight")]
    names = [name for name, part, _ in parts
             if name == "output.weight" or name.startswith("blk.") and part in FOLDED]
    tied = "output.weight" not in names
    model.meta.update({
        "prism.hadamard.version": 2 if tied else 1,
        "prism.hadamard.tied_output": tied,
        "prism.hadamard.block_size": block,
        "prism.hadamard.transform": "normalized-sylvester-walsh-hadamard",
        "prism.hadamard.axis": "input-last-dimension",
        "prism.hadamard.sign_mode": "explicit" if signed else "identity",
        "prism.hadamard.weight_names": names,
        "prism.hadamard.inverse_weight_names": ["token_embd.weight"],
        # The converter leaves the value heads of these in the order of the model.
        "prism.hadamard.gdn_v_grouped": model.arch != "qwen3next",
    })
    if signed:
        widths = sorted({width for name, _, width in parts if name in names} | {D})
        chooser = random.Random(11)
        model.meta["prism.hadamard.sign_widths"] = widths
        model.meta["prism.hadamard.sign_values"] = [
            chooser.choice((1, -1)) for _ in range(sum(widths))]
    return model


def lfm3():
    """Short convolutions between layers of attention, one of which has a window."""
    model = base("lfm3", head=HEAD)
    model.set(attention__head_count_kv=[0, KV, 0, KV], shortconv__l_cache=3,
              attention__sliding_window=8, rope__freq_base=1e6, rope__freq_base_swa=1e4,
              attention__sliding_window_pattern=[False, True, False, False])
    ends(model, tied=True)
    model.add("rope_freqs.weight", HEAD // 2, around=2.0)
    for i in range(LAYERS):
        name = "blk.%d." % i
        for part in ("attn_norm", "ffn_norm", "post_attention_norm", "post_ffw_norm"):
            model.norm(name + part, D)
        if i % 2:
            attention(model, i, norm="head")
            model.linear(name + "attn_gate", HEADS, D)
        else:
            model.add(name + "shortconv.conv.weight", D, 3, scale=0.5)
            model.linear(name + "shortconv.in_proj", 3 * D, D)
            model.linear(name + "shortconv.out_proj", D, D)
        network(model, i)
    return model


def quark(stretched=True):
    """Attention with a window beside a short convolution, and values that take parts of the
    first block's. `stretched` divides the frequencies of the blocks without a window."""
    model = base("quark", layers=6, head=HEAD)
    heads = [HEADS if (i + 1) % 4 else KV for i in range(6)]
    model.set(attention__head_count_kv=heads, shortconv__l_cache=4,
              attention__sliding_window=8, rope__freq_base=4e6, rope__freq_base_swa=1e4)
    if stretched:
        model.set(attention__sliding_window_pattern=[kv == HEADS for kv in heads],
                  rope__scaling__attn_factor=1.2)
        model.add("rope_freqs.weight", HEAD // 2, around=2.0)
    ends(model, tied=stretched)
    model.norm("token_embd_norm", D)
    for i, kv in enumerate(heads):
        name = "blk.%d." % i
        for part in ("attn_norm", "post_attention_norm", "ffn_norm", "post_ffw_norm"):
            model.norm(name + part, D)
        attention(model, i, kv=kv, norm="head")
        if i > 0:
            model.add(name + "attn_value_res_z.weight", kv * (1 + HEADS), D, scale=0.5)
            model.add(name + "attn_value_res_lambda.weight", kv, HEADS, scale=0.3)
        if kv == HEADS:
            model.add(name + "attn_sinks.weight", HEADS, scale=1.0)
            model.add(name + "local_mix.weight", D, around=0.5, scale=0.15)
            model.add(name + "shortconv.conv.weight", D, 4, scale=0.5)
            model.linear(name + "shortconv.in_proj", 3 * D, D)
            model.linear(name + "shortconv.out_proj", D, D)
        network(model, i)
    return model


PLAIN = {"kind": "plain"}
BIASED = {"kind": "plain", "bias": True}
POST = ("post_attention_norm", "post_ffw_norm")
QUARTERS = [True, True, True, False]
MIDDLE = [False, True, True, False]

# How many tokens some models need: those that have rows for long blocks of
# them, and those whose graph in llama.cpp computes the logits of every token of
# a batch and gives out the first one's. The latter get one token more than fits
# in a batch.
LENGTHS = {"deepseek4": 200, "deepseek4-plain": 300, "cogvlm": 513, "cogvlm2": 513}

# Where llama.cpp's table of GELU values, read by 16-bit floats, adds up over
# many layers. And DeepSeek V4.1, whose last layers read only the end of a
# prompt in newer builds.
LOOSE = {"gemma3n": 0.03, "deepseek41": 0.03, "deepseek41-plain": 0.03, "deepseek41-vl": 0.05}

ENTRIES = {
    "llama": lambda: decoder("llama"),
    "llama-folded": lambda: folded(decoder("llama")),
    "llama-folded-tied": lambda: folded(decoder("llama", tied=True), block=32),
    "llama-folded-plain": lambda: folded(decoder("llama"), block=4, signed=False),
    "llama-folded-moe": lambda: folded(decoder("llama", moe={"count": 6, "ff": FF})),
    "qwen3-folded": lambda: folded(decoder("qwen3", attn={"norm": "head"})),
    "qwen3moe-folded": lambda: folded(decoder("qwen3moe", attn={"norm": "head"},
                                              moe={"count": 6})),
    "lfm3": lfm3,
    "quark": quark,
    "quark-32k": lambda: quark(stretched=False),
    "lfm3-folded": lambda: folded(lfm3()),
    "gemma": lambda: decoder("gemma", tied=True, base_args={"head": 24, "kv": 1}),
    "olmo": lambda: decoder("olmo", norms=(), layer_norm=True, gains=False,
                            meta={"attention__clamp_kqv": 0.5}),
    "olmo2": lambda: decoder("olmo2", norms=(), post=POST, attn={"norm": "whole"}),
    "olmo3": lambda: decoder("olmo2", norms=(), post=POST, attn={"norm": "whole"}, meta={
        "attention__sliding_window": 16, "attention__sliding_window_pattern": QUARTERS,
        "rope__scaling__type": "yarn", "rope__scaling__factor": 8.0,
        "rope__scaling__original_context_length": 64, "rope__scaling__attn_factor": 1.2}),
    "olmo3-new": lambda: decoder("olmo2", norms=(), post=POST, attn={"norm": "whole"}, meta={
        "attention__sliding_window": 16, "attention__sliding_window_pattern": QUARTERS,
        "rope__scaling__type": "yarn", "rope__scaling__factor": 8.0,
        "rope__scaling__original_context_length": 64, "rope__scaling__yarn_attn_factor": 1.2079,
        "rope__scaling__yarn_beta_fast": 32.0, "rope__scaling__yarn_beta_slow": 1.0}),
    "mistral3": lambda: decoder("mistral3", base_args={"head": 24}, meta={
        "rope__scaling__type": "yarn", "rope__scaling__factor": 16.0,
        "rope__scaling__original_context_length": 16,
        "rope__scaling__yarn_beta_fast": 32.0, "rope__scaling__yarn_beta_slow": 1.0,
        "rope__scaling__yarn_log_multiplier": 1.0, "attention__temperature_scale": 0.1}),
    "mistral3-moe": lambda: decoder("mistral3", moe={"count": 6, "ff": FF}),
    "yarn-part": lambda: decoder("llama", meta={
        "rope__scaling__type": "yarn", "rope__scaling__factor": 4.0,
        "rope__scaling__original_context_length": 64, "rope__scaling__yarn_ext_factor": 0.6}),
    "yarn-off": lambda: decoder("llama", meta={
        "rope__scaling__type": "yarn", "rope__scaling__factor": 4.0,
        "rope__scaling__original_context_length": 64, "rope__scaling__yarn_ext_factor": 0.0,
        "rope__scaling__yarn_attn_factor": 1.3, "rope__scaling__attn_factor": 0.9}),
    "internlm2": lambda: decoder("internlm2"),
    "minicpm": lambda: decoder("minicpm", meta={"rope__scaling__type": "longrope"},
                               extra=longrope),
    "exaone": lambda: decoder("exaone"),
    "exaone4": lambda: decoder("exaone4", norms=(), post=POST, attn={"norm": "head"}),
    "exaone4-32b": lambda: decoder("exaone4", norms=(), post=POST, attn={"norm": "head"},
                                   base_args={"layers": 64},
                                   meta={"attention__sliding_window": 16}),
    "exaone4-windows": lambda: decoder("exaone4", norms=(), post=POST, attn={"norm": "head"}, meta={
        "attention__sliding_window": 16, "attention__sliding_window_pattern": MIDDLE,
        "rope__freq_base": 50000.0, "rope__freq_base_swa": 5000.0}),
    "exaone4-no-windows": lambda: decoder(
        "exaone4", norms=(), post=POST, attn={"norm": "head"}, meta={
            "attention__sliding_window": 16, "attention__sliding_window_pattern": [False] * 4}),
    "seed_oss": lambda: decoder("seed_oss", norms=("attn_norm", "post_attention_norm"),
                                attn={"bias": True, "head": 24}, base_args={"head": 24}),
    "glm4": lambda: decoder("glm4", post=POST, attn={"bias": True}, ffn={"kind": "fused"},
                            meta={"rope__dimension_count": HEAD // 2}),
    "glm4v": lambda: decoder("glm4", post=POST, attn={"bias": True}, ffn={"kind": "fused"},
                             meta={"rope__dimension_count": HEAD // 2,
                                   "rope__dimension_sections": [2, 1, 1, 0]}),
    "glm4moe": lambda: decoder("glm4moe", norms=("attn_norm", "post_attention_norm"),
                               attn={"bias": True, "norm": "head"}, dense_lead=1,
                               moe={"count": 6, "shared": 48, "choice_bias": True}, meta={
                                   "expert_shared_count": 1, "leading_dense_block_count": 1,
                                   "expert_weights_norm": True, "expert_weights_scale": 1.5,
                                   "rope__dimension_count": HEAD // 2}),
    "chatglm": lambda: decoder("chatglm", attn={"bias": True}, ffn={"kind": "fused"},
                               meta={"rope__dimension_count": HEAD // 2}),
    "ernie4_5": lambda: decoder("ernie4_5", tied=True),
    "ernie4_5-moe": lambda: decoder("ernie4_5-moe", dense_lead=1, moe={"count": 6, "shared": 48},
                                    meta={"interleave_moe_layer_step": 1,
                                          "leading_dense_block_count": 1,
                                          "expert_shared_feed_forward_length": 48}),
    "hunyuan-dense": lambda: decoder("hunyuan-dense", attn={"norm": "head"},
                                     meta={"rope__scaling__alpha": 50.0}),
    "hunyuan-moe": lambda: decoder("hunyuan-moe", attn={"norm": "head"},
                                   moe={"count": 6, "ff": FF, "shared": 96},
                                   meta={"expert_shared_feed_forward_length": 96}),
    "hy_v3": lambda: decoder("hy_v3", attn={"norm": "head"}, dense_lead=1,
                             moe={"count": 6, "shared": 48}, meta={
                                 "expert_shared_feed_forward_length": 48,
                                 "leading_dense_block_count": 1,
                                 "expert_weights_norm": True, "expert_weights_scale": 2.0}),
    "command-r": lambda: decoder("command-r", norms=("attn_norm",), layer_norm=True, tied=True,
                                 meta={"logit_scale": 0.0625}),
    "command-r-plus": lambda: decoder("command-r", norms=("attn_norm",), layer_norm=True, tied=True,
                                      base_args={"layers": 64}, extra=own_norms,
                                      meta={"logit_scale": 0.83}),
    "cohere2": lambda: decoder("cohere2", norms=("attn_norm",), layer_norm=True, tied=True,
                               meta={"logit_scale": 0.25, "attention__sliding_window": 16}),
    # Both have an output matrix of their own in some files.
    "command-r-output": lambda: decoder("command-r", norms=("attn_norm",), layer_norm=True,
                                        meta={"logit_scale": 0.0625}),
    "cohere2-output": lambda: decoder("cohere2", norms=("attn_norm",), layer_norm=True,
                                      meta={"logit_scale": 0.25, "attention__sliding_window": 16}),
    "stablelm": lambda: decoder("stablelm", layer_norm=True, norm_bias=True, attn={"bias": True},
                                meta={"rope__dimension_count": 4}),
    "stablelm-12b": lambda: decoder("stablelm", norms=("attn_norm",), layer_norm=True,
                                    norm_bias=True, meta={"rope__dimension_count": 4}),
    "stablelm-norms": lambda: decoder("stablelm", norms=("attn_norm",), layer_norm=True,
                                      norm_bias=True, extra=own_norms,
                                      meta={"rope__dimension_count": 4}),
    "gptneox": lambda: decoder("gptneox", layer_norm=True, norm_bias=True, base_args={"kv": 4},
                               attn={"fused": True, "bias": True, "out_bias": True}, ffn=BIASED,
                               meta={"use_parallel_residual": True, "rope__dimension_count": 4}),
    "gptneox-serial": lambda: decoder("gptneox", layer_norm=True, norm_bias=True,
                                      base_args={"kv": 4}, ffn=BIASED,
                                      attn={"fused": True, "bias": True, "out_bias": True},
                                      meta={"use_parallel_residual": False,
                                            "rope__dimension_count": 4}),
    "gptneox-loud": lambda: loud(decoder(
        "gptneox", layer_norm=True, norm_bias=True, base_args={"kv": 4}, ffn=BIASED,
        attn={"fused": True, "bias": True, "out_bias": True},
        meta={"rope__dimension_count": 4, "use_parallel_residual": True})),
    "gptneox-fast": lambda: loud(decoder(
        "gptneox", layer_norm=True, norm_bias=True, base_args={"kv": 4}, ffn=BIASED,
        attn={"fused": True, "bias": True, "out_bias": True},
        meta={"rope__dimension_count": 4, "hidden_activation": "gelu_fast",
              "use_parallel_residual": True})),
    "gpt2": lambda: learned(decoder("gpt2", layer_norm=True, norm_bias=True, tied=True,
                                    base_args={"kv": 4}, ffn=BIASED,
                                    attn={"fused": True, "bias": True, "out_bias": True})),
    "starcoder": lambda: learned(decoder("starcoder", layer_norm=True, norm_bias=True, tied=True,
                                         base_args={"kv": 1}, ffn=BIASED,
                                         attn={"fused": True, "bias": True, "out_bias": True})),
    "starcoder2": lambda: decoder("starcoder2", layer_norm=True, norm_bias=True, ffn=BIASED,
                                  attn={"bias": True, "out_bias": True}),
    "falcon": lambda: decoder("falcon", norms=("attn_norm",), layer_norm=True, norm_bias=True,
                              base_args={"kv": 1}, attn={"fused": True}, ffn=PLAIN, tied=True),
    "falcon-40b": lambda: decoder("falcon", norms=("attn_norm", "attn_norm_2"), layer_norm=True,
                                  norm_bias=True, attn={"fused": True}, ffn=PLAIN),
    "nemotron": lambda: decoder("nemotron", layer_norm=True, norm_bias=True, ffn=BIASED,
                                attn={"bias": True, "out_bias": True},
                                meta={"rope__dimension_count": HEAD // 2}),
    "jais2": lambda: decoder("jais2", layer_norm=True, norm_bias=True, ffn=BIASED,
                             attn={"bias": True, "out_bias": True}),
    "arcee": lambda: decoder("arcee", ffn=PLAIN),
    "apertus": lambda: xielu(decoder("apertus", ffn=PLAIN, attn={"norm": "head"})),
    "apertus-scored": lambda: xielu(decoder("apertus", ffn=PLAIN, attn={"norm": "head"},
                                            scored=200, meta={"vocab_size_out": 200})),
    "qwen": lambda: decoder("qwen", base_args={"kv": 4, "ff": 2 * FF}, ffn={"ff": FF},
                            attn={"fused": True, "bias": True}),
    "qwen2vl": lambda: decoder("qwen2vl", attn={"bias": True},
                               meta={"rope__dimension_sections": [2, 3, 3, 0]}),
    "paddleocr": lambda: decoder("paddleocr", tied=True,
                                 meta={"rope__dimension_sections": [2, 3, 3, 0]}),
    "paddleocr-biases": lambda: decoder("paddleocr", attn={"bias": True, "out_bias": True},
                                        meta={"rope__dimension_sections": [2, 3, 3, 0]}),
    "hunyuan_vl": lambda: decoder("hunyuan_vl", attn={"norm": "head"}, tied=True, meta={
        "rope__dimension_sections": [2, 2, 2, 2], "rope__scaling__type": "none",
        "rope__scaling__factor": 1.0, "rope__freq_base": 20.0, "rope__scaling__alpha": 2.0}),
    "hunyuan_vl-plain": lambda: decoder("hunyuan_vl", attn={"norm": "head"},
                                        meta={"expert_count": 1, "expert_used_count": 1}),
    "sensenova_u1": lambda: decoder("sensenova_u1", attn={"norm": "head"}, base_args={"head": 24},
                                    meta={"rope__freq_base": 1e6,
                                          "rope__freq_base_spatial": 10000.0}),
    "cogvlm": lambda: decoder("cogvlm", base_args={"kv": 4}, attn={"fused": True},
                              extra=vision_expert, meta={"rope__freq_base": 1e4}),
    "cogvlm2": lambda: decoder("cogvlm", base_args={"kv": 4}, attn={"fused": True},
                               extra=vision_expert, meta={"rope__freq_base": 5e5}),
    "chameleon": lambda: decoder("chameleon", base_args={"vocab": 8300}, extra=biased_norms),
    "chameleon-swin": lambda: decoder("chameleon", base_args={"vocab": 8300}, extra=own_norms,
                                      meta={"swin_norm": True}),
    "deepseek2-ocr": lambda: decoder("deepseek2-ocr", base_args={"kv": 4}, dense_lead=1,
                                     moe={"count": 6, "shared": 48}, meta={
                                         "expert_shared_count": 1, "rope__dimension_count": 4,
                                         "leading_dense_block_count": 1,
                                         "attention__sliding_window": 16}),
    "deepseek2-ocr-v3": lambda: decoder("deepseek2-ocr", base_args={"kv": 4}, tied=True,
                                        moe={"count": 6, "shared": 96, "choice_bias": True}, meta={
                                            "expert_shared_count": 2, "expert_gating_func": 2,
                                            "expert_weights_norm": True,
                                            "expert_weights_scale": 1.5}),
    "qwen3vl": lambda: decoder("qwen3vl", attn={"norm": "head"},
                               meta={"rope__dimension_sections": [3, 3, 2, 0],
                                     "n_deepstack_layers": 3}),
    "qwen3tts": lambda: decoder("qwen3tts", attn={"norm": "head"}, scored=96,
                                meta={"rope__dimension_sections": [4, 2, 2, 0]}),
    "moshi": lambda: decoder("moshi", base_args={"kv": HEADS}, scored=VOCAB - 1,
                             meta={"attention__sliding_window": 16}),
    "pockettts": lambda: decoder("pockettts", layer_norm=True, norm_bias=True, tied=True, ffn=PLAIN,
                                 base_args={"kv": HEADS}),
    "qwen3vl-aligner": lambda: decoder("qwen3vl", attn={"norm": "head"}, scored=40,
                                       meta={"rope__dimension_sections": [3, 3, 2, 0]}),
    "qwen3vlmoe": lambda: decoder("qwen3vlmoe", attn={"norm": "head"}, moe={"count": 6},
                                  meta={"rope__dimension_sections": [3, 3, 2, 0],
                                        "n_deepstack_layers": 3}),
    "bailingmoe": lambda: decoder("bailingmoe", moe={"count": 6, "shared": 48},
                                  meta={"expert_shared_count": 1, "expert_weights_norm": True}),
    "bailingmoe2": lambda: decoder("bailingmoe2", attn={"fused": True, "norm": "head"},
                                   dense_lead=1, moe={"count": 6, "shared": 48,
                                                      "choice_bias": True},
                                   meta={"expert_shared_count": 1, "expert_gating_func": 2,
                                         "leading_dense_block_count": 1,
                                         "expert_shared_feed_forward_length": 48,
                                         "expert_weights_norm": True,
                                         "expert_weights_scale": 2.5}),
    "dots1": lambda: decoder("dots1", base_args={"kv": 4}, attn={"norm": "head"}, dense_lead=1,
                             moe={"count": 6, "shared": 48, "choice_bias": True},
                             meta={"expert_shared_count": 1, "expert_gating_func": 2,
                                   "leading_dense_block_count": 1, "expert_weights_norm": True}),
    "phimoe": lambda: decoder("phimoe", norm_bias=True, attn={"bias": True, "out_bias": True},
                              moe={"count": 6, "ff": FF}, output_bias=True, extra=longrope,
                              meta={"rope__scaling__original_context_length": 16}),
    "minimax-m2": lambda: decoder("minimax-m2", attn={"norm": "whole"},
                                  moe={"count": 6, "ff": FF, "choice_bias": True},
                                  meta={"expert_gating_func": 2,
                                        "rope__dimension_count": HEAD // 2}),
    "mellum": lambda: decoder("mellum", attn={"norm": "head"}, moe={"count": 6}, meta={
        "expert_gating_func": 1, "expert_weights_norm": True, "attention__sliding_window": 16,
        "rope__scaling__type": "yarn", "rope__scaling__factor": 4.0,
        "rope__scaling__original_context_length": 64}),
    "orion": lambda: decoder("orion", layer_norm=True, norm_bias=True),
    "xverse": lambda: decoder("xverse"),
    "baichuan": lambda: decoder("baichuan", base_args={"layers": 32}),
    "baichuan-13b": lambda: decoder("baichuan", base_args={"layers": 40, "kv": 4}),
    "bloom": lambda: embedding_norm(decoder(
        "bloom", layer_norm=True, norm_bias=True, tied=True, base_args={"kv": 4}, ffn=BIASED,
        attn={"fused": True, "bias": True, "out_bias": True})),
    "jais": lambda: decoder("jais", layer_norm=True, norm_bias=True, base_args={"kv": 4},
                            ffn={"bias": True},
                            attn={"fused": True, "bias": True, "out_bias": True},
                            meta={"attention__max_alibi_bias": 8.0}),
    "mpt": lambda: decoder("mpt", layer_norm=True, tied=True, base_args={"kv": 4}, ffn=PLAIN,
                           attn={"fused": True},
                           meta={"attention__max_alibi_bias": 8.0, "attention__clamp_kqv": 0.5}),
    "mpt-biases": lambda: decoder("mpt", layer_norm=True, norm_bias=True, ffn=BIASED,
                                  extra=awq_scales,
                                  attn={"fused": True, "bias": True, "out_bias": True},
                                  meta={"attention__max_alibi_bias": 16.0}),
    "mpt-positions": lambda: learned(decoder("mpt", layer_norm=True, tied=True, ffn=PLAIN,
                                             base_args={"kv": 4}, attn={"fused": True},
                                             meta={"attention__max_alibi_bias": 0.0})),
    "refact": lambda: decoder("refact", tied=True, base_args={"kv": 1, "heads": 6, "head": HEAD}),
    "codeshell": lambda: decoder("codeshell", layer_norm=True, norm_bias=True, ffn=BIASED,
                                 attn={"bias": True, "out_bias": True}),
    "openelm": lambda: openelm(),
    "plamo": lambda: decoder("plamo", norms=("attn_norm",)),
    "plamo3": lambda: bare_names(decoder(
        "plamo3", post=POST, attn={"fused": True, "norm": "head"}, ffn={"kind": "fused"},
        meta={"attention__sliding_window": 16}), *POST),
    "maincoder": lambda: decoder("maincoder", attn={"norm": "head"}, tied=True),
    "arctic": lambda: arctic(),
    "arctic-tied": lambda: arctic(tied=True),
    "beam": lambda: decoder("beam", post=POST, attn={"norm": "head"}, dense_lead=1,
                            extra=beam_gate, moe={"count": 6, "choice_bias": True}, meta={
                                "leading_dense_block_count": 1, "expert_gating_func": 2,
                                "expert_weights_norm": True, "expert_weights_scale": 2.5,
                                "attention__sliding_window": 16,
                                "attention__temperature_scale": 0.1,
                                "attention__temperature_length": 2048,
                                "attention__sliding_window_pattern": QUARTERS,
                                "rope__freq_base": 50000.0, "rope__dimension_count": HEAD}),
    "beam-tied": lambda: decoder("beam", post=POST, attn={"norm": "head", "fused": True},
                                 tied=True, extra=beam_gate,
                                 moe={"count": 6, "choice_bias": True}, meta={
                                     "leading_dense_block_count": 0,
                                     "expert_weights_norm": False, "expert_weights_scale": 1.5,
                                     "attention__sliding_window": 16,
                                     "attention__temperature_scale": 0.7,
                                     "attention__temperature_length": 8,
                                     "attention__sliding_window_pattern": MIDDLE,
                                     "rope__freq_base_swa": 20000.0,
                                     "final_logit_softcapping": 5.0}),
    "cohere2moe": lambda: prediction(
        decoder("cohere2moe", norms=("attn_norm",), layer_norm=True, dense_lead=1,
                base_args={"layers": 6}, moe={"count": 6, "shared": 48}, meta={
                    "logit_scale": 0.25, "leading_dense_block_count": 1,
                    "expert_shared_count": 1, "expert_shared_feed_forward_length": 48,
                    "expert_weights_norm": False, "attention__sliding_window": 16,
                    "rope__scaling__type": "none", "rope__freq_base": 50000.0,
                    "attention__sliding_window_pattern": MIDDLE[:2] + MIDDLE + [False]}),
        ("attn_norm",), lambda model, i: experts(model, i, 6, shared=48)),
    "cohere2moe-rms": lambda: decoder("cohere2moe", norms=("attn_norm",), tied=True,
                                      base_args={"layers": 6}, moe={"count": 6, "fused": True},
                                      meta={"logit_scale": 2.0, "leading_dense_block_count": 0,
                                            "expert_weights_norm": True, "expert_gating_func": 1,
                                            "expert_weights_scale": 1.5,
                                            "attention__sliding_window": 16}),
    "dbrx": lambda: decoder("dbrx", norms=("attn_norm", "attn_output_norm"), layer_norm=True,
                            attn={"fused": True}, moe={"count": 6, "ff": FF},
                            meta={"attention__clamp_kqv": 0.5, "expert_weights_scale": 2.0}),
    "exaone-moe": lambda: prediction(
        decoder("exaone-moe", attn={"norm": "head"}, dense_lead=1, base_args={"layers": 5},
                moe={"count": 6, "shared": 48, "choice_bias": True}, meta={
                    "expert_shared_count": 1, "expert_shared_feed_forward_length": 48,
                    "expert_gating_func": 2, "expert_weights_norm": True,
                    "expert_weights_scale": 2.5, "leading_dense_block_count": 1,
                    "attention__sliding_window": 16, "rope__scaling__type": "none",
                    "rope__freq_base": 1e6,
                    "attention__sliding_window_pattern": 3 * [True] + [False, True, False]}),
        ("attn_norm", "ffn_norm"), network, norm="head"),
    "exaone-moe-plain": lambda: decoder("exaone-moe", attn={"norm": "head", "fused": True},
                                        extra=divisors, moe={"count": 6, "shared": 48}, meta={
                                            "expert_gating_func": 2, "expert_weights_norm": False,
                                            "attention__sliding_window": 16}),
    "flint": lambda: decoder("flint", attn={"norm": "head"}, dense_lead=1, extra=sinks,
                             moe={"count": 6, "shared": 96, "choice_bias": True}, meta={
                                 "leading_dense_block_count": 1, "expert_shared_count": 2,
                                 "expert_shared_feed_forward_length": 96,
                                 "expert_weights_norm": True, "expert_weights_scale": 1.0,
                                 "expert_gating_func": 2, "attention__sliding_window": 16,
                                 "attention__sliding_window_pattern": [True, False, True, False],
                                 "attention__rope_pattern": [True, True, False, False],
                                 "rope__freq_base": 1e6, "rope__freq_base_swa": 5000.0}),
    "flint-plain": lambda: decoder("flint", attn={"norm": "head", "bias": True}, extra=sinks,
                                   moe={"count": 6, "shared": 48}, meta={
                                       "leading_dense_block_count": 0, "expert_shared_count": 1,
                                       "expert_shared_feed_forward_length": 48,
                                       "expert_weights_norm": False, "expert_weights_scale": 1.5,
                                       "expert_gating_func": 1, "attention__sliding_window": 16,
                                       "attention__sliding_window_pattern": QUARTERS,
                                       "attention__rope_pattern": 4 * [True]}),
    "grok": lambda: decoder("grok", norms=("attn_norm", "attn_output_norm", "ffn_norm",
                                           "layer_output_norm"), moe={"count": 6, "ff": FF}),
    "grok-2": lambda: decoder("grok", norms=("attn_norm", "attn_output_norm", "ffn_norm",
                                             "post_ffw_norm"), moe={"count": 6}, extra=network,
                              tied=True, meta={
                                  "attn_logit_softcapping": 2.0, "router_logit_softcapping": 30.0,
                                  "final_logit_softcapping": 5.0, "attention__output_scale": 0.3,
                                  "embedding_scale": 2.0, "logit_scale": 0.7,
                                  "attention__temperature_length": 64,
                                  "rope__scaling__type": "yarn", "rope__scaling__factor": 16.0,
                                  "rope__scaling__original_context_length": 64,
                                  "rope__scaling__yarn_ext_factor": 1.0,
                                  "rope__scaling__yarn_attn_factor": 1.0,
                                  "rope__scaling__yarn_beta_slow": 1.0}),
    "grovemoe": lambda: decoder("grovemoe", attn={"norm": "head"}, extra=chunk_experts,
                                moe={"count": 6, "used": 3}, meta={
                                    "expert_chunk_feed_forward_length": HEAD,
                                    "experts_per_group": 2, "expert_group_scale": 0.5}),
    "kolibri1": lambda: kolibri("kolibri1"),
    "bienenelfe1": lambda: kolibri("bienenelfe1"),
    "aion": lambda: decoder("aion", attn={"norm": "head"}, meta={
        "attention__sliding_window": 16, "attention__sliding_window_pattern": MIDDLE,
        "rope__freq_base": 50000.0, "rope__freq_base_swa": 5000.0,
        "rope__scaling__type": "yarn", "rope__scaling__factor": 8.0,
        "rope__scaling__original_context_length": 64}),
    "aion-global": lambda: decoder("aion", attn={"norm": "head"}, tied=True, meta={
        "attention__sliding_window": 16, "attention__sliding_window_pattern": [False] * 4,
        "rope__freq_base_swa": 5000.0}),
    "laguna": lambda: laguna(),
    "laguna-m": lambda: laguna(windowed=False),
    "maion-coder": lambda: decoder("maion-coder", post=POST, attn={"norm": "head"},
                                   moe={"count": 6, "latent": 32}, every=2, meta={
                                       "expert_used_count": [0, 3, 0, 2], "moe_latent_size": 32,
                                       "expert_feed_forward_length": 48,
                                       "interleave_moe_layer_step": 2,
                                       "attention__sliding_window": 16,
                                       "attention__sliding_window_pattern": QUARTERS}),
    "maple": lambda: decoder("maple", base_args={"head": 24}, attn={"norm": "head"},
                             moe={"count": 6}, meta={
                                 "swiglu_clamp_exp": [0.5, 0.3, 7.0, 0.0],
                                 "rope__dimension_count": 16, "rope__freq_base": 1e6,
                                 "attention__sliding_window": 16,
                                 "attention__sliding_window_pattern": QUARTERS}),
    "mimo2": lambda: mimo2(),
    "mimo2-split": lambda: mimo2(split=True),
    "muse-spark": lambda: muse_spark(),
    "ergo": lambda: ergo(),
    "ergo-fused": lambda: ergo(fused=True),
    "smallthinker": lambda: decoder("smallthinker", base_args={"layers": 6, "ff": 48},
                                    moe={"count": 6}, meta={
                                        "expert_gating_func": 2, "attention__sliding_window": 16,
                                        "rope__freq_base": 1.5e6}),
    "smallthinker-4b": lambda: decoder("smallthinker", base_args={"ff": 48}, tied=True,
                                       moe={"count": 6}, meta={"expert_gating_func": 1}),
    "step35": lambda: step35(),
    "step35-plain": lambda: step35(plain=True),
    "nemotron3-super": lambda: nemotron_h("nemotron_h_moe", latent=32),
    "nemotron3-puzzle": lambda: nemotron_h("nemotron_h_moe", latent=32, puzzle=True),
    "qwen35": lambda: delta_net("qwen35"),
    "qwen35-folded": lambda: folded(delta_net("qwen35")),
    "qwen35-folded-plain": lambda: folded(delta_net("qwen35", tied=True), block=8, signed=False),
    "qwen35-folded-fused": lambda: folded(delta_net("qwen35", fused=True, tied=True), block=32),
    "qwen35moe-folded": lambda: folded(delta_net("qwen35moe", moe=True)),
    "qwen3next-folded": lambda: folded(delta_net("qwen3next", moe=True, grouped=True)),
    "qwen4exp-folded": lambda: folded(qwen4exp(fused=True)),
    "qwen35-fused": lambda: delta_net("qwen35", fused=True, tied=True),
    "qwen35moe": lambda: delta_net("qwen35moe", moe=True),
    "qwen4exp": lambda: qwen4exp(fused=True, nextn=1),
    "qwen4exp-apart": lambda: qwen4exp(tied=True, ratio=2, streams=2, listed=True, small=True),
    "qwen4exp-plain": lambda: qwen4exp(fused=True, ratio=0, streams=3, table=False),
    "qwen4exp-dense": lambda: qwen4exp(fused=True, moe=False),
    "qwen4exp-vl": lambda: seeing(qwen4exp(fused=True)),
    "qwen4exp-vl-unnamed": lambda: seeing(qwen4exp(fused=True, image=0)),
    "qwen3next": lambda: delta_net("qwen3next", moe=True, grouped=True),
    "clover_moe": lambda: delta_net("clover_moe", moe=True),
    "clover_moe-list": lambda: delta_net("clover_moe", moe=True, tied=True, listed=True),
    "zonos3": lambda: zonos3(),
    "zonos3-list": lambda: zonos3(layers=5, every=3, dense_lead=2, heads=2, listed=True),
    "kimi-linear": lambda: kimi_linear(),
    "kimi-linear-fused": lambda: kimi_linear(fused=True),
    "kimi-k3": lambda: kimi_k3(),
    "kimi-k3-plain": lambda: kimi_k3(bound=None, group=0, narrow=0, compressed=0),
    "kimi-k31": lambda: kimi_k31([False, False, True] * 2),
    "kimi-k31-shared": lambda: kimi_k31([i == 2 for i in range(6)]),
    "raon1": lambda: raon1(),
    "raon1-three": lambda: raon1(streams=3, bound=None),
    "glm5-next": lambda: glm5_next(),
    "nemochonk": lambda: nemochonk(),
    "nemochonk-score": lambda: nemochonk("score", floor=-0.2, normalized=False),
    "nemochonk-all": lambda: nemochonk(top=512),
    "nemochonk-four": lambda: nemochonk(choosers=4, seed=5),
    "glm5-next-shared": lambda: glm5_next(types=[i < 3 for i in range(6)], bound=None, pool=2,
                                          nextn=0, limit=0),
    "bailingmoe3": lambda: bailingmoe3(),
    "bailingmoe3-vl": lambda: bailingmoe3(compressed=True, image=True, tied=True, clamps=False),
    "deepseek32": lambda: sparse("deepseek32", extra=1),
    "deepseek32-all": lambda: sparse("deepseek32", top=64, tied=True, meta=YARN),
    "glm-dsa": lambda: sparse("glm-dsa", tied=True),
    "glm-dsa-shared": lambda: sparse("glm-dsa", owns=[1, 0, 1, 0, 0, 1], extra=1),
    "glm-dsa-long": lambda: sparse("glm-dsa", owns=[1, 1, 1, 0, 0, 0, 1, 0], seed=2,
                                   meta={"context_length": 1 << 20, **YARN}),
    "dots3note": lambda: dots3note(),
    "dots3note-tied": lambda: dots3note(tied=True, extra=1, meta=YARN),
    "mistral-large4": lambda: mistral_large4(seed=2),
    "mistral-large4-all": lambda: mistral_large4(top=64, meta=YARN),
    "minimax-m3": lambda: minimax_m3(),
    "minimax-m3-listed": lambda: minimax_m3(types=[True, False, True, True], block=5, top=4,
                                            local=2, head=24, kv=4),
    "minimax-m3-all": lambda: minimax_m3(top=64),
    "falcon-h1": lambda: bare_names(decoder("falcon-h1", extra=mamba2, meta=MAMBA2),
                                    "ffn_norm"),
    "jamba": lambda: jamba(),
    "nemotron_h": lambda: nemotron_h("nemotron_h"),
    "nemotron_h_moe": lambda: nemotron_h("nemotron_h_moe"),
    "llama4": lambda: decoder("llama4", moe={"count": 16, "shared": 48}, meta={
        "interleave_moe_layer_step": 1, "expert_shared_count": 1}),
    "llama4-pattern": lambda: decoder("llama4", moe={"count": 16, "shared": 48}, meta={
        "interleave_moe_layer_step": 1, "expert_shared_count": 1,
        "attention__rope_pattern": MIDDLE}),
    "llama4-global": lambda: decoder("llama4", moe={"count": 16, "shared": 48}, meta={
        "interleave_moe_layer_step": 1, "expert_shared_count": 1, "attention__sliding_window": 0,
        "attention__rope_pattern": QUARTERS}),
    "llama4-128": lambda: decoder("llama4", moe={"count": 128, "shared": 48}, meta={
        "interleave_moe_layer_step": 1, "expert_shared_count": 1}),
    "afmoe": lambda: decoder("afmoe", post=POST, dense_lead=1, extra=element_gate,
                             attn={"norm": "head"},
                             moe={"count": 6, "shared": 48, "choice_bias": True}, meta={
                                 "attention__sliding_window": 16, "expert_shared_count": 1,
                                 "leading_dense_block_count": 1, "expert_weights_norm": True,
                                 "expert_weights_scale": 2.8}),
    "minicpm5_moe": lambda: decoder("minicpm5_moe", dense_lead=1, extra=element_gate,
                                    moe={"count": 6, "shared": 48, "choice_bias": True}, meta={
                                        "expert_shared_count": 1, "expert_weights_norm": True,
                                        "leading_dense_block_count": 1,
                                        "expert_weights_scale": 2.5}),
    "deci": lambda: deci([4, 4, 0, 4, 0, 4, 4], [2, 0, 0, 2, 0, 4, 1], [96, 64, 128, 0, 0, 96, 64]),
    "deci-7b": lambda: deci([4, 4, 4, 4], [4, 2, 1, 2], [96] * 4, freqs=False, tied=True),
    "domynedge": lambda: domynedge(),
    "minicpm3": lambda: latent_decoder("minicpm3", q_rank=24, longrope=True),
    "minicpm3-long": lambda: latent_decoder("minicpm3", q_rank=24, longrope=True, meta={
        "rope__scaling__original_context_length": 16}),
    "plm": lambda: latent_decoder("plm", kind="plain", value=24),
    "pangu-embedded": lambda: decoder("pangu-embedded", attn={"bias": True, "out_bias": True},
                                      meta={"rope__dimension_count": HEAD}),
    "talkie": lambda: talkie(),
    "muse-glimmer": lambda: decoder("muse-glimmer", post=POST, extra=wide_gate,
                                    attn={"norm": "head"}, base_args={"head": 24}, meta={
                                        "attention__sliding_window": 16,
                                        "attention__sliding_window_pattern": QUARTERS,
                                        "logit_scale": 0.5, "final_logit_softcapping": 8.0}),
    "spark2_5": lambda: decoder("spark2_5", extra=head_gate, meta={
        "attention__sliding_window": 16, "attention__sliding_window_pattern": QUARTERS}),
    "spark2_5-loud": lambda: loud(decoder("spark2_5", extra=head_gate, meta={
        "attention__sliding_window": 16, "attention__sliding_window_pattern": QUARTERS}),
        ".ffn_gate."),
    "bitnet": lambda: decoder("bitnet", tied=True, extra=sub_norms),
    "gemma3n": lambda: gemma3n(),
    "granite_swa": lambda: decoder("granite_swa", extra=sinks, meta={
        "attention__sliding_window": 16, "logit_scale": 2.0, "residual_scale": 0.5,
        "embedding_scale": 3.0, "attention__scale": 0.2,
        "attention__sliding_window_pattern": [True, True, False, False],
        "attention__rope_pattern": [True, False, True, False]}),
    "llama-embed": lambda: decoder("llama-embed", tied=True,
                                   meta={"attention__causal": False, "pooling_type": 1}),
    "llama-embed-last": lambda: decoder("llama-embed", tied=True, meta={"pooling_type": 3}),
    "eurobert": lambda: encoder("eurobert"),
    "neo-bert": lambda: encoder("neo-bert"),
    "modern-bert": lambda: encoder("modern-bert"),
    "modern-bert-rank": lambda: encoder("modern-bert", rank=True),
    "xing4_0": lambda: xing(),
    "xing4_0-tied": lambda: xing(tied=True, nextn=1, meta={
        "expert_gating_func": 2, "expert_weights_norm": True,
        "rope__scaling__type": "yarn", "rope__scaling__factor": 8.0,
        "rope__scaling__original_context_length": 32,
        "rope__scaling__yarn_log_multiplier": 0.07}),
    "hy_v4": lambda: hy4(),
    "hy_v4-three": lambda: hy4(streams=3, limit=0.0),
    "hy_v4-dsa": lambda: hy4(index=[True, True, False, True]),
    "deepseek4": lambda: deepseek4([0, 4, 128, 4, 128], hashed=2, meta={
        "rope__scaling__type": "yarn", "rope__scaling__factor": 8.0,
        "rope__scaling__original_context_length": 64,
        "rope__scaling__yarn_beta_fast": 32.0, "rope__scaling__yarn_beta_slow": 1.0}),
    "deepseek4-plain": lambda: deepseek4([4, 0, 0, 128], meta={
        "swiglu_clamp_shexp": [0.3] * 4, "nextn_predict_layers": 1}),
    "deepseek41": lambda: deepseek41(True, meta={
        "rope__scaling__type": "yarn", "rope__scaling__factor": 8.0,
        "rope__scaling__original_context_length": 64,
        "attention__indexer__candidate_source_layer": Signed(4),
        "attention__indexer__candidate_top_k_blocks": 6,
        "attention__indexer__candidate_block_size": 4}),
    "deepseek41-plain": lambda: deepseek41(False, used=1),
    "deepseek4-vl": lambda: deepseek4([0, 4, 128, 4], hashed=2, vl=True),
    "deepseek41-vl": lambda: deepseek41(True, vl=True),
    "hy_v4_flash": lambda: hy4_flash(),
    "hy_v4_flash-plain": lambda: hy4_flash(table=False, latent_width=0, nextn=1),
    "hy_v4_flash-vl": lambda: hy4_flash(vl=True),
    "dream": lambda: diffusion(decoder("dream", attn={"bias": True})),
    "dream-tied": lambda: diffusion(decoder("dream", attn={"bias": True}, tied=True)),
    "llada": lambda: diffusion(decoder("llada", base_args={"kv": HEADS})),
    "llada-tied": lambda: diffusion(decoder("llada", tied=True), freqs=True),
    "llada-moe": lambda: diffusion(decoder("llada-moe", attn={"norm": "head"}, moe={"count": 6})),
    "rnd1": lambda: diffusion(decoder("rnd1", attn={"norm": "head"}, base_args={"head": 24},
                                      moe={"count": 6})),
    "rnd1-tied": lambda: diffusion(decoder("rnd1", attn={"norm": "head"}, moe={"count": 5},
                                           tied=True)),
    "clef": lambda: clef(delta_net("clef")),
    "clef-tied": lambda: clef(delta_net("clef", tied=True), routing=1, joint=2),
    "clef-omni": lambda: clef(decoder("clef-omni", attn={"norm": "head"}, moe={"count": 6},
                                      meta={"rope__dimension_sections": [3, 3, 2, 0],
                                            "n_deepstack_layers": 3})),
    "clef2": lambda: clef(qwen4exp(arch="clef2", fused=True)),
    "clef2-apart": lambda: clef(qwen4exp(arch="clef2", tied=True, ratio=2, streams=2, listed=True,
                                         small=True), routing=1, joint=2),
    "vllm-decision2": lambda: decision2(decoder("vllm-decision2", attn={"norm": "head"},
                                                tied=True)),
    "gemma-embedding2": lambda: embedding_gemma2(),
    "bert": lambda: bert("bert"),
    "bert-dense": lambda: bert("bert", fused=True, pooling=2, dense=40),
    "bert-rank": lambda: bert("bert", rank=1),
    "bert-gelu-rank": lambda: bert("bert", rank=3, meta={
        "classifier__activation": "gelu", "classifier__pooling_type": 1}),
    "nomic-bert": lambda: bert("nomic-bert", fused=True, bias=False, ffn={"kind": "gated"},
                               meta={"rope__freq_base": 1000.0}),
    "nomic-bert-moe": lambda: bert("nomic-bert-moe", fused=True, moe=5),
    "jina-bert-v2": lambda: bert("jina-bert-v2", ffn={"kind": "gated"}),
    "jina-bert-v2-code": lambda: bert("jina-bert-v2", d=96, heads=6, ffn={"kind": "fused"},
                                      pooling=3, extra=jina_code),
    "jina-bert-v2-rank": lambda: bert("jina-bert-v2", rank=0, ffn={"kind": "plain"}),
    "jina-bert-v3": lambda: bert("jina-bert-v3", fused=True, meta={
        "rope__freq_base": 20000.0}),
    "kokoro": lambda: kokoro(),
    "kokoro-fused": lambda: kokoro(narrow=D, layers=5, fused=True),
    "tiny-voca": lambda: tiny_voca(),
    "tiny-voca-base": lambda: tiny_voca(layers=2, rope__freq_base=500.0),
    "wavtokenizer-dec": lambda: wavtokenizer(),
    "t5": lambda: t5("t5"),
    "t5-relu": lambda: t5("t5", gated=False, head=24, tied=True, decoder_layers=2),
    "umt5": lambda: t5("t5", biases=LAYERS),
    "t5encoder": lambda: t5("t5encoder"),
    "t5encoder-relu": lambda: t5("t5encoder", gated=False, head=24, biases=LAYERS),
    "cohere_asr_v2": lambda: cohere_asr(),
    "cohere_asr_v2-wide": lambda: cohere_asr(kv=HEADS, head=24, rope__freq_base=500.0),
}


def longrope(model, i):
    """The rotary divisors of a LongRoPE model."""
    if i == 0:
        model.add("rope_factors_short.weight", HEAD // 2, around=1.2, scale=0.1)
        model.add("rope_factors_long.weight", HEAD // 2, around=3.0, scale=0.5)


def own_norms(model, i, bias=False):
    """Norms of queries and keys with gains of each head's own."""
    for part, heads in (("attn_q_norm", HEADS), ("attn_k_norm", KV)):
        name = "blk.%d.%s" % (i, part)
        model.add(name + ".weight", heads, HEAD, around=1.0, scale=0.2)
        if bias:
            model.add(name + ".bias", heads, HEAD, scale=0.1)


def biased_norms(model, i):
    own_norms(model, i, True)


def awq_scales(model, i):
    model.add("blk.%d.ffn.act.scales" % i, FF, around=2.0, scale=0.3)


def vision_expert(model, i):
    """CogVLM's matrices for image tokens, which text does not use."""
    name = "blk.%d.vis_" % i
    model.linear(name + "attn_qkv", 3 * D, D)
    model.linear(name + "attn_output", D, D)
    model.linear(name + "gate", FF, D)
    model.linear(name + "up", FF, D)
    model.linear(name + "down", D, FF)


def embedding_norm(model):
    model.norm("token_embd_norm", D, True)
    return model


def divisors(model, i):
    """The rotary divisors of a whole head."""
    if i == 0:
        model.add("rope_freqs.weight", HEAD // 2, around=2.0, scale=0.5)


def prediction(model, norms, network, head=HEAD, kv=KV, heads=HEADS, norm=None, fused=False,
               value=None):
    """Adds a block that predicts another token, which is not run."""
    i = model.meta[model.arch + ".block_count"]
    model.set(block_count=i + 1, nextn_predict_layers=1)
    predictor(model, i, norms)
    attention(model, i, heads, kv, head, norm=norm, fused=fused, value=value)
    network(model, i)
    return model


def predictor(model, i, norms=("attn_norm", "ffn_norm", "nextn.shared_head_norm")):
    """What a block that predicts tokens further ahead has besides its halves."""
    for part in norms + ("nextn.enorm", "nextn.hnorm"):
        model.norm("blk.%d.%s" % (i, part), D)
    model.linear("blk.%d.nextn.eh_proj" % i, D, 2 * D)


def arctic(tied=False):
    """A network as wide as the hidden state, and experts that read the block's input."""
    model = base("arctic")
    model.set(vocab_size=VOCAB, rope__dimension_count=HEAD, expert_count=6, expert_used_count=2)
    ends(model, tied=tied)
    for i in range(LAYERS):
        for part in ("attn_norm", "ffn_norm", "ffn_norm_exps"):
            model.norm("blk.%d.%s" % (i, part), D)
        attention(model, i)
        network(model, i, ff=D)
        experts(model, i, 6, ff=FF)
    return model


def beam_gate(model, i):
    element_gate(model, i)
    model.add("blk.%d.attn_gate.bias" % i, HEADS, scale=1.0)


def chunk_experts(model, i):
    name = "blk.%d.ffn_" % i
    model.add(name + "gate_chexps.weight", 3, HEAD, D)
    model.add(name + "up_chexps.weight", 3, HEAD, D)
    model.add(name + "down_chexps.weight", 3, D, HEAD)


def kolibri(arch):
    """Kolibri, or Bienenelfe, as newer files call it."""
    return decoder(arch, post=POST, attn={"norm": "head"},
                   moe={"count": 6, "shared": 64, "choice_bias": True}, meta={
                       "expert_shared_count": 1, "expert_weights_norm": True,
                       "expert_shared_feed_forward_length": 64, "expert_weights_scale": 2.0,
                       "expert_gating_func": 2, "attention__sliding_window": 16,
                       "rope__freq_base_swa": 5000.0, "rope__freq_base": 1e6,
                       "attention__sliding_window_pattern": QUARTERS})


def laguna(windowed=True):
    """Windowed layers with more heads and other angles, or no windows and a gate per element."""
    heads = [4, 6, 6, 6] if windowed else 4 * [4]
    lead = 1 if windowed else 2
    model = base("laguna", head=HEAD)
    model.set(vocab_size=VOCAB, attention__head_count=heads, expert_count=6, expert_used_count=2,
              expert_feed_forward_length=48, expert_shared_feed_forward_length=64,
              expert_weights_norm=True, expert_weights_scale=1.5, expert_gating_func=2,
              leading_dense_block_count=lead, rope__freq_base=500000.0,
              rope__scaling__type="yarn", rope__scaling__factor=32.0,
              rope__scaling__original_context_length=64, rope__scaling__yarn_attn_factor=1.0,
              rope__scaling__yarn_beta_fast=64.0, rope__scaling__yarn_beta_slow=1.0,
              rope__dimension_count=HEAD // 2)
    if windowed:
        model.set(attention__sliding_window=16, rope__freq_base_swa=10000.0,
                  rope__dimension_count_swa=HEAD)
    else:
        model.set(rope__scaling__yarn_ext_factor=0.7)
    ends(model, tied=not windowed)
    for i in range(LAYERS):
        model.norm("blk.%d.attn_norm" % i, D)
        model.norm("blk.%d.ffn_norm" % i, D)
        attention(model, i, heads=heads[i], norm="head")
        rows = heads[i] if windowed else heads[i] * HEAD
        model.linear("blk.%d.attn_gate" % i, rows, D)
        if i < lead:
            network(model, i)
        else:
            experts(model, i, 6, shared=64, choice_bias=True)
    return model


def mimo2(split=False):
    """Values narrower than keys, sinks, and windowed layers with more key/value heads."""
    kv, value = [1, 2, 2, 1], 8
    model = base("mimo2", head=HEAD)
    model.set(attention__value_length=value, attention__sliding_window=16,
              attention__sliding_window_pattern=[0, 1, 1, 0, 1],
              attention__head_count_kv=kv + [2], rope__dimension_count=HEAD // 2,
              rope__freq_base=640000.0, expert_count=6, expert_used_count=2,
              expert_feed_forward_length=48, expert_weights_scale=3.0, expert_gating_func=1,
              expert_weights_norm=False)
    if split:
        model.set(rope__freq_base_swa=5000.0)
    else:
        model.set(attention__value_scale=0.7)
    ends(model)
    for i in range(LAYERS):
        model.norm("blk.%d.attn_norm" % i, D)
        model.norm("blk.%d.ffn_norm" % i, D)
        attention(model, i, kv=kv[i], value=value, fused=not split)
        if split or i == 2:
            sinks(model, i)
        if i == 0:
            network(model, i)
        else:
            experts(model, i, 6, choice_bias=not split)
    return prediction(model, ("attn_norm", "ffn_norm"), network, kv=2, fused=not split,
                      value=value)


def muse_spark():
    """Experts in a latent space, norms without gains, and factors for each channel."""
    latent = 32
    model = base("muse-spark", head=24)
    model.set(post_norm_epsilon=1e-8, attention__sliding_window=16, rope__freq_base=20000.0,
              rope__freq_base_swa=5000.0, attention__sliding_window_pattern=QUARTERS,
              final_logit_softcapping=20.0, logit_scale=0.4, moe_latent_size=latent,
              expert_count=6, expert_used_count=2, expert_feed_forward_length=48,
              expert_weights_scale=2.0, expert_gating_func=2, expert_weights_norm=True)
    ends(model)
    for i in range(LAYERS):
        name = "blk.%d." % i
        for part in ("attn_norm", "ffn_norm", "post_ffw_norm"):
            model.norm(name + part, D)
        for half in ("attn", "ffn"):
            model.add(name + half + "_resid_alpha.weight", D, around=0.8, scale=0.1)
            model.add(name + half + "_resid_beta.weight", D, around=0.5, scale=0.1)
        attention(model, i, head=24, norm="head")
        model.linear(name + "attn_gate", HEADS * 24, D)
        experts(model, i, 6, choice_bias=True, latent=latent)
        model.norm(name + "ffn_pre_exp_norm", latent)
        model.norm(name + "ffn_post_exp_norm", latent)
    return model


def ergo(fused=False):
    """Experts without gates and with a norm each, and a factor of the hidden state for each
    channel. `fused` has one matrix for queries, keys and values, experts in every layer, and
    neither a pattern of windows nor a kind of router in the file."""
    model = base("ergo", head=24)
    lead = 0 if fused else 1
    model.set(leading_dense_block_count=lead, expert_count=6, expert_used_count=2,
              expert_feed_forward_length=48, expert_shared_feed_forward_length=64,
              expert_shared_count=1, expert_weights_norm=not fused, expert_weights_scale=2.5,
              attention__sliding_window=16, rope__freq_base=20000.0)
    if not fused:
        model.set(expert_gating_func=2, attention__sliding_window_pattern=QUARTERS)
    ends(model)
    for i in range(LAYERS):
        name = "blk.%d." % i
        for part in ("attn_norm", "post_attention_norm", "ffn_norm", "post_ffw_norm"):
            model.norm(name + part, D)
        for half in ("attn", "ffn"):
            model.add(name + half + "_resid_scale.weight", D, around=0.9, scale=0.1)
        attention(model, i, head=24, norm="head", fused=fused)
        if i < lead:
            network(model, i, kind="ungated")
            continue
        experts(model, i, 6, choice_bias=True, gated=False)
        model.add(name + "ffn_post_exp_norm.weight", 6, D, around=1.0, scale=0.3)
        model.linear(name + "ffn_up_shexp", 64, D)
        model.linear(name + "ffn_down_shexp", D, 64)
        model.norm(name + "ffn_post_shexp_norm", D)
    return model


def step35(plain=False):
    """Windowed layers with more heads, and others that rotate half as much of each head."""
    heads, kv = [4, 6, 6, 4, 4], [2, 3, 3, 2, 2]
    model = base("step35", head=HEAD)
    model.set(attention__head_count=heads, attention__head_count_kv=kv,
              attention__sliding_window=16, rope__freq_base=20000.0,
              attention__sliding_window_pattern=[False, True, True, False, False],
              expert_count=6, expert_used_count=2, expert_feed_forward_length=48,
              expert_shared_feed_forward_length=64, leading_dense_block_count=1,
              moe_every_n_layers=1)
    if not plain:
        model.set(rope__freq_base_swa=5000.0, expert_gating_func=2, expert_weights_norm=True,
                  expert_weights_scale=3.0, swiglu_clamp_exp=[0.0, 0.5, 0.2, 7.0, 0.0],
                  swiglu_clamp_shexp=[0.3, 0.0, 0.5, 16.0, 0.0])
    ends(model)
    for i in range(LAYERS):
        model.norm("blk.%d.attn_norm" % i, D)
        model.norm("blk.%d.ffn_norm" % i, D)
        attention(model, i, heads=heads[i], kv=kv[i], norm=None if plain else "head")
        if not plain:
            divisors(model, i)
            model.linear("blk.%d.attn_gate" % i, heads[i], D)
        if i == 0:
            network(model, i)
        else:
            experts(model, i, 6, shared=64, choice_bias=not plain)
    return prediction(model, ("attn_norm", "ffn_norm"), network)


def xielu(model):
    """The parameters of Apertus's activation, under keys of their own."""
    model.meta.update({
        "xielu.alpha_n": [0.3, 0.5, 0.7, 0.9], "xielu.alpha_p": [0.8, 0.6, 0.4, 0.2],
        "xielu.beta": [0.5, 0.4, 0.3, 0.6], "xielu.eps": [-0.1, -0.2, -0.3, -0.1]})
    return model


def bare_names(model, *norms):
    """Names these norms without the suffix, as the files of some models do."""
    pattern = r"(blk\.\d+\.(%s))\.weight" % "|".join(norms)
    model.tensors = [(re.sub(pattern, r"\1", name), dims, data)
                     for name, dims, data in model.tensors]
    return model


def gated_delta(model, name, heads, key_heads, width, apart=True):
    """A gated delta net without its projections. The betas and alphas may be apart."""
    if apart:
        model.linear(name + "ssm_beta", heads, D)
        model.linear(name + "ssm_alpha", heads, D)
    model.add(name + "ssm_conv1d.weight", (2 * key_heads + heads) * width, 4, scale=0.5)
    model.add(name + "ssm_dt.bias", heads, around=-1.0)
    model.add(name + "ssm_a", heads, around=-1.5, scale=0.3)
    model.norm(name + "ssm_norm", width)
    model.linear(name + "ssm_out", D, heads * width)


def delta_net(arch, moe=False, grouped=False, fused=False, tied=False, listed=False):
    """Three gated delta nets to one attention layer whose every output is gated."""
    layers, width, heads, key_heads = 8, 16, 4, 2
    model = base(arch, layers=layers, head=32)
    model.set(ssm__conv_kernel=4, ssm__inner_size=heads * width, ssm__state_size=width,
              ssm__time_step_rank=heads, ssm__group_count=key_heads)
    if arch == "clover_moe":
        model.set(expert_shared_count=1)
        if listed:
            model.set(attention__recurrent_layers=[i % 4 != 3 for i in range(layers)])
        else:
            model.set(full_attention_interval=4)
    elif arch != "qwen3next":
        model.set(rope__dimension_sections=[6, 5, 5, 0])
    if moe:
        model.set(expert_count=6, expert_used_count=2, expert_feed_forward_length=48,
                  expert_shared_feed_forward_length=64)
    ends(model, tied=tied)
    for i in range(layers):
        name = "blk.%d." % i
        model.norm(name + "attn_norm", D)
        model.norm(name + "post_attention_norm", D)
        if i % 4 == 3:
            attention(model, i, head=32, norm="head", q_rows=2 * HEADS * 32)
        else:
            value = heads * width
            channels = 2 * key_heads * width + value
            if fused:
                model.linear(name + "attn_qkv_gate", channels + value, D)
                model.linear(name + "ssm_beta_alpha", 2 * heads, D)
            else:
                model.linear(name + "attn_qkv", channels, D)
                model.linear(name + "attn_gate", value, D)
            if grouped:
                model.linear(name + "ssm_ba", 2 * heads, D)
            gated_delta(model, name, heads, key_heads, width, apart=not grouped and not fused)
        if moe:
            experts(model, i, 6, shared=64, shared_gate=True)
        else:
            network(model, i)
    return model


def zonos3(layers=8, every=4, dense_lead=1, heads=4, listed=False):
    """ZONOS3: every half of a block reads the embeddings and all halves before it. Gated delta nets,
    attention in the last of `every` layers, and experts in a space of their own."""
    width = 16
    model = base("zonos3", layers=layers, head=HEAD)
    model.set(attention__layer_norm_rms_epsilon=1e-3, rope__dimension_count=HEAD,
              rope__freq_base=5000.0, ssm__conv_kernel=4, ssm__inner_size=heads * width,
              ssm__state_size=width, ssm__time_step_rank=heads, ssm__group_count=heads,
              leading_dense_block_count=dense_lead, expert_count=6, expert_used_count=2,
              expert_feed_forward_length=48, moe_latent_size=32)
    recurrent = [(i + 1) % every != 0 for i in range(layers)]
    if listed:
        recurrent[0] = False
        model.set(attention__recurrent_layers=recurrent)
    else:
        model.set(full_attention_interval=every)
    ends(model, tied=True)
    model.add("output_res_score.weight", D, scale=0.2)
    for i in range(layers):
        name = "blk.%d." % i
        for half in ("attn", "ffn"):
            model.norm(name + half + "_norm", D)
            model.add(name + half + "_res_score.weight", D, scale=0.2)
        if recurrent[i]:
            model.linear(name + "attn_qkv", 3 * heads * width, D)
            model.linear(name + "attn_gate", heads * width, D)
            gated_delta(model, name, heads, heads, width)
        else:
            attention(model, i)
            model.linear(name + "attn_gate", HEADS, D)
            model.add(name + "attn_q_norm.weight", HEADS, HEAD, around=2.0, scale=0.5)
        if i < dense_lead:
            network(model, i)
        else:
            experts(model, i, 6, latent=32, choice_bias=True)
    return model


def channel_hyper(model, name, streams, rank, fused=False, writes=True):
    """Hyper-connections that read every channel of every stream with a weight."""
    wide = streams * D
    model.add(name + "norm.weight", streams, D, around=1.0, scale=0.2)
    if fused and writes:
        model.linear(name + "down_inject", rank + streams, wide)
    else:
        model.linear(name + "down", rank, wide)
        if writes:
            model.linear(name + "inject", streams, wide)
    model.linear(name + "up", wide, rank)


def qwen4exp(fused=False, tied=False, ratio=3, streams=4, listed=False, nextn=0, table=True,
             small=False, moe=True, image=7, arch="qwen4exp"):
    """Qwen 4 Exp: the layers of Qwen3.5 between streams, attention to the blocks of `ratio`
    positions that an indexer chooses, and a table of n-grams with a convolution. The table may
    have `small` floats. `image` is the token that images are hashed as, zero for none."""
    layers, rank, index, tokens, heads, width = 8, 12, 64, 3, 2, D // 4
    model = delta_net(arch, moe=moe, fused=fused, tied=tied)
    gone = ("attn_norm.weight", "post_attention_norm.weight", "output_norm.weight")
    model.tensors = [tensor for tensor in model.tensors if not tensor[0].endswith(gone)]
    model.set(hyper_connection__count=streams, hyper_connection__low_rank=rank,
              attention__indexer__head_count=4, attention__indexer__key_length=index,
              attention__indexer__top_k=12, **({"expert_weights_scale": 1.5} if moe else {}))
    full = [i % 4 == 3 for i in range(layers)] + [True] * nextn
    if ratio:
        model.set(attention__compress_ratios=[ratio * own for own in full])
    if listed:
        model.set(attention__recurrent_layers=[not own for own in full])
    if nextn:
        model.set(block_count=layers + nextn, nextn_predict_layers=nextn)
        name = "blk.%d." % layers
        attention(model, layers, head=32, norm="head", q_rows=2 * HEADS * 32)
        experts(model, layers, 6, shared=64, shared_gate=True)
        model.linear(name + "nextn.eh_proj", D, 2 * D)
        model.norm(name + "nextn.enorm", D)
        # One norm over all streams, which older builds of llama.cpp took for one of each.
        model.add(name + "nextn.hnorm.weight", streams * D, around=1.0, scale=0.2)
        channel_hyper(model, name + "nextn.hc_head_", streams, rank, writes=False)
    channel_hyper(model, "output_hc_", streams, rank, writes=False)
    for i, own in enumerate(full):
        name = "blk.%d." % i
        channel_hyper(model, name + "hc_attn_", streams, rank, fused)
        channel_hyper(model, name + "hc_ffn_", streams, rank, fused)
        if own:
            model.linear(name + "indexer.q_proj", 4 * index, D)
            model.linear(name + "indexer.k_proj", index, D)
            model.norm(name + "indexer.q_norm", index)
            model.norm(name + "indexer.k_norm", index)
    if not table:
        return model
    columns, chooser = (tokens - 1) * heads, random.Random(5)
    sizes = [chooser.randrange(17, 40) for _ in range(columns)]
    offsets = [sum(sizes[:i]) for i in range(columns)]
    multipliers = [chooser.randrange(1 << 44) * 2 + 1 for _ in range(tokens)]
    # Some of the compared tokens end a text.
    model.set(ple__layers=[2], ple__ngram_size=tokens, ple__heads_per_ngram=heads,
              ple__conv_kernel=4, ple__eos_token_id=compared_ids()[10],
              ple__image_token_id=image, embedding_length_per_layer_input=width,
              ple__layer_multipliers=U64(multipliers), ple__head_offsets=U64(offsets),
              ple__head_vocab_sizes=U64(sizes))
    if small:
        model.add_bytes("per_layer_token_embd.weight", sum(sizes), width)
    else:
        model.add("per_layer_token_embd.weight", sum(sizes) + 3, width, scale=1.0)
    model.add("per_layer_token_embd.scale", 1, around=0.7, scale=0.0)
    name = "blk.2.ple_"
    model.linear(name + "key", streams * D, D)
    model.linear(name + "value", D, D)
    for part in ("key", "query", "conv"):
        model.add(name + "norm_%s.weight" % part, streams, D, around=1.0, scale=0.3)
    model.add(name + "conv1d.weight", streams * D, 4, scale=0.5)
    return model


def latent(model, i, rank=24, nope=16, shared=8, value=20, compressed=0, gate=None, heads=HEADS):
    """Latent attention, with its up-projection in two halves."""
    name = "blk.%d.attn_" % i
    if compressed:
        model.linear(name + "q_a", compressed, D)
        model.norm(name + "q_a_norm", compressed)
        model.linear(name + "q_b", heads * (nope + shared), compressed)
    else:
        model.linear(name + "q", heads * (nope + shared), D)
    model.linear(name + "kv_a_mqa", rank + shared, D)
    model.norm(name + "kv_a_norm", rank)
    model.add(name + "k_b.weight", heads, rank, nope)
    model.add(name + "v_b.weight", heads, value, rank)
    if gate:
        model.linear(name + "gate", heads if gate == "head" else heads * value, D)
    model.linear(name + "output", D, heads * value)


def latent_shape(model, rank=24, nope=16, shared=8, value=20, compressed=0):
    """The metadata of latent attention."""
    model.set(attention__kv_lora_rank=rank, rope__dimension_count=shared,
              attention__key_length=rank + shared, attention__value_length=rank,
              attention__key_length_mla=nope + shared, attention__value_length_mla=value)
    if compressed:
        model.set(attention__q_lora_rank=compressed)


def kimi_delta(model, i, width=16, low_rank=True, fused=False, rates=-1.5, rank=0, gate="",
               flat=False):
    """Kimi's delta attention: every element of the keys decays at its own rate. A `gate` is the
    name of one full map for the output gates, where the decays have two. The rates of some
    files are a `flat` list."""
    name = "blk.%d." % i
    inner = HEADS * width
    if fused:
        model.linear(name + "attn_qkv", 3 * inner, D)
    for part in "qkv":
        if not fused:
            model.linear(name + "attn_" + part, inner, D)
        model.add(name + "ssm_conv1d_%s.weight" % part, 1, inner, 1, 4, scale=0.5)
    for part in "fg":
        if part == "g" and gate:
            model.linear(name + gate, inner, D)
        elif low_rank:
            model.linear(name + "ssm_%s_a" % part, rank or width, D)
            model.linear(name + "ssm_%s_b" % part, inner, rank or width)
        else:
            model.linear(name + "ssm_%s_a" % part, inner, D)
    model.linear(name + "ssm_beta", HEADS, D)
    model.add(name + "ssm_a", *([HEADS] if flat else [HEADS, 1]), around=rates, scale=0.3)
    model.add(name + "ssm_dt.bias", inner, around=-1.0)
    model.norm(name + "ssm_norm", width)
    model.linear(name + "attn_output", D, inner)


# YaRN as DeepSeek V3's files have it: a tenth of `mscale_all_dim`.
YARN = {"rope__scaling__type": "yarn", "rope__scaling__factor": 8.0,
        "rope__scaling__original_context_length": 16, "rope__scaling__yarn_log_multiplier": 0.1}


def indexer(model, i, heads=8, width=64, source=0, growth=False, scale=0.5):
    """An indexer, with queries from a compressed query or the hidden state."""
    name = "blk.%d.indexer." % i
    model.linear(name + "attn_q_b", heads * width, source or D)
    model.linear(name + "attn_k", width, D)
    model.norm(name + "k_norm", width, True)
    model.add(name + "proj.weight", heads, D, scale=scale)
    if not source:
        model.norm(name + "q_norm", D, True)
    if growth:
        model.add(name + "ssmax.weight", heads, around=0.2, scale=0.1)
        model.add(name + "ssmax.bias", heads, around=1.0, scale=0.1)


def sparse_model(arch, layers, extra=0, tied=False, top=8, meta=None, choice_bias=True, seed=1):
    """What the files of models with sparse attention have besides their blocks' attention.

    Where two positions or two experts score almost the same, rounding decides
    between them. The seeds are such that it does not.
    """
    model = base(arch, layers=layers + extra, kv=1, seed=seed)
    model.set(expert_count=6, expert_used_count=2, expert_feed_forward_length=48,
              expert_shared_count=1, expert_gating_func=2, expert_weights_norm=True,
              expert_weights_scale=2.5, leading_dense_block_count=1,
              attention__indexer__head_count=8, attention__indexer__key_length=64,
              attention__indexer__top_k=top)
    if extra:
        model.set(nextn_predict_layers=extra)
    model.set(**(meta or {}))
    ends(model, tied=tied)
    for i in range(layers):
        model.norm("blk.%d.attn_norm" % i, D)
        model.norm("blk.%d.ffn_norm" % i, D)
        if i == 0:
            network(model, i)
        else:
            experts(model, i, 6, shared=48, choice_bias=choice_bias)
    return model


def sparse(arch, owns=(1, 1, 1, 1), extra=0, **options):
    """DeepSeek V3 with an indexer in some layers, whose choice the others share."""
    model = sparse_model(arch, len(owns), extra, **options)
    latent_shape(model, compressed=32)
    if arch == "glm-dsa" and not (options.get("meta") or {}).get("context_length"):
        model.set(attention__indexer__types=[bool(own) for own in owns])
    for i, own in enumerate(owns):
        latent(model, i, compressed=32)
        if own:
            indexer(model, i, source=32)
    for i in range(len(owns), len(owns) + extra):
        predictor(model, i)
        latent(model, i, compressed=32)
        indexer(model, i, source=32)
        experts(model, i, 6, shared=48, choice_bias=True)
    return model


def dots3note(tied=False, extra=0, meta=None):
    """dots.note: windowed layers have latents and heads of their own sizes."""
    windowed = [False, True, True, False, True, False]
    layers = len(windowed)
    model = sparse_model("dots3note", layers, extra, tied=tied, meta={
        "rope__freq_base": 50000.0, "rope__freq_base_swa": 10000.0, **(meta or {})})
    latent_shape(model, compressed=32)
    model.set(attention__head_count=[2 if local else HEADS for local in windowed + [True] * extra],
              attention__sliding_window=10, attention__sliding_window_pattern=windowed,
              attention__kv_lora_rank_swa=16, attention__key_length_swa=24,
              attention__value_length_swa=16, attention__key_length_mla_swa=20,
              attention__value_length_mla_swa=12,
              attention__indexer__types=[not local for local in windowed])
    for i, local in enumerate(windowed + [True] * extra):
        sizes = {"heads": 2, "rank": 16, "nope": 12, "value": 12} if local else {}
        latent(model, i, compressed=32, gate="head", **sizes)
        model.norm("blk.%d.attn_k_norm" % i, 8)
        if not local:
            indexer(model, i, source=32)
        if i >= layers:
            predictor(model, i)
            model.add("blk.%d.nextn.embed_tokens.weight" % i, VOCAB, D)
            network(model, i)
    return model


def mistral_large4(**options):
    """Mistral Large 4: some layers do not rotate, some share latents and choices."""
    rotates = [True, True, False, False, True, True]
    owns = [True, False, True, True, False, True]
    sources = [0, 1, 2, 2, 4, 1]
    model = sparse_model("mistral-large4", len(owns), choice_bias=False, **options)
    latent_shape(model)
    model.set(expert_gating_func=1, attention__layer_norm_epsilon=1e-6,
              final_logit_softcapping=2.0, attention__indexer__types=owns,
              attention__rope_pattern=rotates, attention__kv_source_map=sources)
    if options.get("meta"):
        model.set(rope__scaling__yarn_log_multiplier=1.0)
    model.add("rope_freqs.weight", 4, around=1.2, scale=0.2)
    for i, own in enumerate(owns):
        name = "blk.%d.attn_" % i
        shared = {} if rotates[i] else {"nope": 24, "shared": 0}
        latent(model, i, **shared)
        model.add(name + "ssmax.weight", HEADS, around=0.2, scale=0.1)
        model.add(name + "ssmax.bias", HEADS, around=1.0, scale=0.1)
        if sources[i] != i:
            model.tensors = [tensor for tensor in model.tensors
                             if not tensor[0].startswith(name + "kv_a")]
        if own:
            indexer(model, i, growth=True)
    return model


def minimax_m3(types=None, block=4, top=3, local=1, head=HEAD, kv=KV):
    """MiniMax M3: the heads attend to the best blocks of positions."""
    def index(model, i):
        if types[i] if types else i > 0:
            name = "blk.%d.indexer." % i
            model.linear(name + "q_proj", kv * 32, D)
            model.linear(name + "k_proj", 32, D)
            model.norm(name + "q_norm", 32)
            model.norm(name + "k_norm", 32)

    meta = {"expert_shared_count": 1, "leading_dense_block_count": 1, "expert_gating_func": 2,
            "expert_weights_scale": 2.0, "expert_weights_norm": True,
            "rope__dimension_count": HEAD // 2,
            "attention__indexer__head_count": kv, "attention__indexer__key_length": 32,
            "attention__indexer__top_k": top, "attention__indexer__block_size": block,
            "attention__indexer__local_blocks": local}
    if types:
        meta["attention__indexer__types"] = types
    return decoder("minimax-m3", attn={"norm": "head"}, base_args={"head": head, "kv": kv},
                   moe={"count": 6, "shared": 48, "choice_bias": True}, dense_lead=1,
                   meta=meta, extra=index)


def delta_and_latent(arch, layers, delta, full, tied=False, dense_lead=1, shared=48, moe=None):
    """Kimi's delta attention, and latent attention in every third layer."""
    model = base(arch, layers=layers)
    model.set(attention__head_count_kv=[int(i % 3 == 2) for i in range(layers)],
              ssm__conv_kernel=4, kda__head_dim=16, expert_count=6, expert_used_count=2,
              expert_feed_forward_length=48, expert_shared_count=1, expert_gating_func=2,
              leading_dense_block_count=dense_lead)
    ends(model, tied=tied)
    for i in range(layers):
        model.norm("blk.%d.attn_norm" % i, D)
        model.norm("blk.%d.ffn_norm" % i, D)
        if i % 3 == 2:
            full(model, i)
        else:
            delta(model, i)
        if i < dense_lead:
            network(model, i)
        else:
            experts(model, i, 6, shared=shared, choice_bias=True, **(moe or {}))
    return model


def kimi_k3(arch="kimi-k3", bound=-5.0, group=2, narrow=32, compressed=32):
    """Kimi K3: blocks in groups that keep residual streams, and experts in a narrower space."""
    layers = 6
    model = delta_and_latent(
        arch, layers, lambda model, i: kimi_delta(model, i, gate="ssm_g", flat=True),
        lambda model, i: latent(model, i, compressed=compressed, gate="element"),
        moe={"latent": narrow, "space": "routed"} if narrow else None)
    latent_shape(model, compressed=compressed)
    model.set(expert_weights_scale=1.7, expert_weights_norm=True, attn_res__block_size=group,
              activation__situ_beta=1.5, activation__situ_linear_beta=2.0)
    if bound:
        model.set(kda__gate_lower_bound=bound)
    if narrow:
        model.set(expert_latent_length=narrow)
        for i in range(1, layers):
            model.norm("blk.%d.ffn_routed_norm" % i, narrow)
    if group:
        for i in range(layers):
            model.add("blk.%d.attn_res_score.weight" % i, D, scale=0.1)
            model.add("blk.%d.ffn_res_score.weight" % i, D, scale=0.1)
        model.add("output_res_score.weight", D, scale=0.1)
    return model


def kimi_k31(types):
    """Kimi K3.1: K3 with indexers in the layers of latent attention that `types` says."""
    model = kimi_k3("kimi-k31")
    model.set(attention__indexer__head_count=8, attention__indexer__key_length=64,
              attention__indexer__top_k=8, attention__indexer__types=types,
              attention__layer_norm_epsilon=1e-4)
    for i, own in enumerate(types):
        if own:
            indexer(model, i, source=32)
    return model


def raon1(streams=4, bound=-5.0):
    """Raon 1: delta attention with two gates, and hyper-connections."""
    layers = 6

    def delta(model, i):
        kimi_delta(model, i, rank=12, gate="ssm_g", flat=True)
        model.linear("blk.%d.ssm_rda" % i, HEADS, D)

    model = delta_and_latent(
        "raon1", layers, delta,
        lambda model, i: latent(model, i, compressed=32, gate="element"))
    latent_shape(model, compressed=32)
    model.set(expert_weights_scale=1.7, expert_weights_norm=True, ssm__time_step_rank=12,
              attention__latent_norm_rms_epsilon=1e-3, activation__situ_beta=1.5,
              activation__situ_linear_beta=2.0, hyper_connection__count=streams,
              hyper_connection__epsilon=1e-2, hyper_connection__magnitude=1.7)
    if bound:
        model.set(kda__gate_lower_bound=bound)
    for i in range(layers):
        hyper(model, i, streams, mixing=(streams - 1) ** 2)
    return model


def glm5_next(types=None, bound=-5.0, pool=3, nextn=1, limit=0.4):
    """GLM 5 Next: delta attention, and latent attention to blocks of positions."""
    layers = 6

    def full(model, i):
        latent(model, i, shared=0, compressed=32)
        if types and not types[i]:
            return
        indexer(model, i, source=32)
        model.linear("blk.%d.indexer_compressor_gate" % i, 64, D)
        model.add("blk.%d.indexer_compressor_ape.weight" % i, pool, 64, scale=0.5)

    model = delta_and_latent("glm5-next", layers, lambda model, i: kimi_delta(model, i, flat=True),
                             full)
    latent_shape(model, shared=0, compressed=32)
    model.set(expert_weights_scale=1.7, expert_weights_norm=True,
              attention__layer_norm_epsilon=1e-4, attention__indexer__head_count=8,
              attention__indexer__key_length=64, attention__indexer__top_k=12,
              attention__indexer__kpool=pool, attention__indexer__kpool_select_tail=True,
              hyper_connection__count=4, hyper_connection__sinkhorn_iterations=3,
              hyper_connection__epsilon=1e-3)
    if types:
        model.set(attention__indexer__types=types)
    if bound:
        model.set(kda__gate_lower_bound=bound)
    if limit:
        model.set(swiglu_clamp_exp=[limit] * (layers + nextn))
    for i in range(layers):
        hyper(model, i)
    if nextn:
        kv = model.meta["glm5-next.attention.head_count_kv"]
        model.set(block_count=layers + 1, nextn_predict_layers=1,
                  attention__head_count_kv=kv + [1])
        full(model, layers)
        experts(model, layers, 6, shared=48, choice_bias=True)
        predictor(model, layers)
    return model


def nemochonk(space="logit", floor=0.0, normalized=True, top=8, nextn=0, early=True, alone=False,
              blocks=("M-", "ME", "*E", "M", "*-", "ME", "*"), choosers=8, seed=1):
    """NemoChonk: delta products (M) and attention to what an indexer chooses (*), each followed by
    a network (-), by experts in a narrower space (E) or by nothing. The weights of the three
    residual streams are constants. A block that predicts another token has a single stream. Its
    experts read what comes into it (`early`) or what the network does. A file may have this block
    `alone`.

    The published models have indexers of four heads (`choosers`). Every sixteenth key then scores
    exactly zero, as none of its products is positive, and often a part of these fills the last
    places. SmaLLM takes the earlier ones, and llama.cpp those that its heap leaves, so the seed for
    four heads is one without such a choice."""
    heads, updates, state, values, streams, latent = 2, 3, 128, 64, 3, 32
    kinds = blocks + ("*E",) * nextn
    model = base("nemochonk", layers=len(kinds), seed=seed)
    model.set(attention__head_count_kv=[int(kind[0] == "*") for kind in kinds],
              feed_forward_length=[FF if "-" in kind else 0 for kind in kinds],
              expert_feed_forward_length=[48 if "E" in kind else 0 for kind in kinds],
              expert_count=6, expert_used_count=2, expert_shared_count=1, expert_gating_func=2,
              expert_weights_norm=normalized, expert_weights_scale=1.7, moe_latent_size=latent,
              router_bias_space=space, attention__layer_norm_epsilon=1e-4,
              attention__indexer__head_count=choosers, attention__indexer__key_length=64,
              attention__indexer__top_k=top, hyper_connection__count=streams, ssm__conv_kernel=4,
              ssm__state_size=state, ssm__inner_size=heads * values, ssm__time_step_rank=heads,
              ssm__group_count=heads)
    if floor:
        model.set(ssm__decay_min=floor)
    if nextn:
        model.set(nextn_predict_layers=nextn)
    ends(model)

    def half(name):
        model.add(name + "read.weight", streams, around=0.4, scale=0.3)
        model.add(name + "write.weight", streams, around=0.8, scale=0.4)
        model.add(name + "mix.weight", streams, streams, scale=0.5)

    def sparse(i):
        attention(model, i, kv=1)
        indexer(model, i, heads=choosers)

    def routed(name, i):
        model.norm(name + "ffn_pre_exp_norm", D)
        experts(model, i, 6, latent=latent, gated=False, choice_bias=True)
        model.norm(name + "ffn_routed_norm", latent)
        model.linear(name + "ffn_up_shexp", 48, D)
        model.linear(name + "ffn_down_shexp", D, 48)

    model.add("hc_head_read.weight", streams, around=0.4, scale=0.3)
    for i, kind in enumerate(blocks):
        name = "blk.%d." % i
        model.norm(name + "attn_norm", D)
        half(name + "hc_attn_")
        if kind[0] == "*":
            sparse(i)
        else:
            queries, wide = heads * state, heads * values
            model.linear(name + "attn_q", queries, D)
            model.linear(name + "attn_k", updates * queries, D)
            model.linear(name + "attn_v", updates * wide, D)
            model.linear(name + "attn_gate", wide, D)
            model.linear(name + "attn_output", D, wide)
            model.add(name + "ssm_conv1d.weight", queries + updates * (queries + wide), 4,
                      scale=0.5)
            model.linear(name + "ssm_alpha", heads, D)
            model.linear(name + "ssm_beta", updates * heads, D)
            model.add(name + "ssm_a.weight", heads, around=-0.5, scale=0.1)
            model.add(name + "ssm_dt.bias", heads, around=-1.0)
            model.norm(name + "ssm_norm", wide)
        if len(kind) == 1:
            continue
        model.norm(name + "ffn_norm", D)
        half(name + "hc_ffn_")
        if kind[1] == "-":
            network(model, i, kind="plain")
        else:
            model.add(name + "hc_moe_read.weight", streams, around=0.4, scale=0.3)
            routed(name, i)
    for i in range(len(blocks), len(kinds)):
        name = "blk.%d." % i
        predictor(model, i)
        sparse(i)
        routed(name, i)
        if not early:
            model.tensors = [t for t in model.tensors if t[0] != name + "ffn_pre_exp_norm.weight"]
    if alone:
        kept = ("blk.%d." % len(blocks), "output.", "token_embd")
        model.tensors = [tensor for tensor in model.tensors if tensor[0].startswith(kept)]
    return model


def kimi_linear(fused=False):
    """Kimi Linear. The latent attention does not rotate."""
    model = delta_and_latent("kimi-linear", 6, lambda model, i: kimi_delta(model, i, fused=fused),
                             latent)
    latent_shape(model)
    model.set(expert_weights_scale=2.5)
    return model


def bailingmoe3(compressed=False, image=False, tied=False, clamps=True):
    """Ling 3, with a block that predicts tokens further ahead."""
    layers, rank = 6, 32 if compressed else 0
    model = delta_and_latent(
        "bailingmoe3", layers, lambda model, i: kimi_delta(model, i, low_rank=False, rates=1.5),
        lambda model, i: latent(model, i, compressed=rank, gate="head"), tied=tied, shared=64)
    latent_shape(model, compressed=rank)
    model.set(kda__safe_gate=True, kda__gate_lower_bound=-5.0, expert_weights_scale=2.5,
              expert_weights_norm=True, expert_shared_feed_forward_length=64,
              block_count=layers + 1, nextn_predict_layers=1,
              attention__head_count_kv=[int(i % 3 == 2) for i in range(layers)] + [1])
    if clamps:
        model.set(swiglu_clamp_exp=[0.0, 0.1, 0.0, 0.2, 0.1, 0.0, 0.0],
                  swiglu_clamp_shexp=[0.1, 0.2, 0.1, 0.0, 0.1, 0.0, 0.0])
    if image:
        model.set(rope__dimension_sections=[1, 2, 1, 0])
    latent(model, layers, compressed=rank, gate="head")
    experts(model, layers, 6, shared=64, choice_bias=True)
    for part in ("attn_norm", "ffn_norm", "nextn.enorm", "nextn.hnorm", "layer_output_norm"):
        model.norm("blk.%d.%s" % (layers, part), D)
    model.linear("blk.%d.nextn.eh_proj" % layers, D, 2 * D)
    return model


def mamba2(model, i):
    """A Mamba 2 block of 4 heads and 2 groups."""
    name = "blk.%d." % i
    inner, state, heads, groups = 64, 16, 4, 2
    channels = inner + 2 * groups * state
    model.linear(name + "ssm_in", inner + channels + heads, D)
    model.add(name + "ssm_conv1d.weight", channels, 4, scale=0.5)
    model.add(name + "ssm_conv1d.bias", channels, scale=0.1)
    model.add(name + "ssm_dt.bias", heads, around=-1.0)
    model.add(name + "ssm_a", heads, 1, around=-1.5, scale=0.3)
    model.add(name + "ssm_d", heads, 1, around=1.0, scale=0.3)
    model.add(name + "ssm_norm.weight", groups, inner // groups, around=1.0, scale=0.2)
    model.linear(name + "ssm_out", D, inner)


MAMBA2 = {"ssm__conv_kernel": 4, "ssm__inner_size": 64, "ssm__state_size": 16,
          "ssm__time_step_rank": 4, "ssm__group_count": 2}


def mamba1(model, i):
    """A Mamba block whose time step, B and C are normalized, as in Jamba."""
    name = "blk.%d." % i
    inner, state, rank = 128, 16, 8
    model.linear(name + "ssm_in", 2 * inner, D)
    model.add(name + "ssm_conv1d.weight", inner, 4, scale=0.5)
    model.add(name + "ssm_conv1d.bias", inner, scale=0.1)
    model.linear(name + "ssm_x", rank + 2 * state, inner)
    model.norm(name + "ssm_dt_norm", rank)
    model.norm(name + "ssm_b_norm", state)
    model.norm(name + "ssm_c_norm", state)
    model.linear(name + "ssm_dt", inner, rank, True)
    model.add(name + "ssm_a", inner, state, around=-1.5, scale=0.3)
    model.add(name + "ssm_d", inner, around=1.0, scale=0.3)
    model.linear(name + "ssm_out", D, inner)


def jamba():
    """Mamba blocks, one attention layer, and experts in some layers."""
    kv = [0, 0, 2, 0]
    model = base("jamba")
    model.set(attention__head_count_kv=kv, ssm__conv_kernel=4, ssm__inner_size=128,
              ssm__state_size=16, ssm__time_step_rank=8, expert_count=6, expert_used_count=2)
    ends(model)
    for i in range(LAYERS):
        model.norm("blk.%d.attn_norm" % i, D)
        model.norm("blk.%d.ffn_norm" % i, D)
        if kv[i]:
            attention(model, i)
        else:
            mamba1(model, i)
        if i % 2:
            experts(model, i, 6, ff=FF)
        else:
            network(model, i)
    return model


def nemotron_h(arch, latent=0, puzzle=False):
    """Layers of one half each: Mamba 2, attention, or a feed-forward network. The experts of
    Nemotron 3 Super work in a latent space, and those of Puzzle differ from layer to layer."""
    kinds = ["mamba", "ffn", "attention", "ffn", "mamba", "ffn"]
    model = base(arch, layers=len(kinds), layer_norm=True)
    moe = arch.endswith("moe")
    model.set(attention__layer_norm_rms_epsilon=1e-6, **MAMBA2)
    # The block that predicts another token attends and has experts.
    extra = latent > 0 and not puzzle
    model.set(attention__head_count_kv=[KV if kind == "attention" else 0 for kind in kinds]
              + extra * [KV], feed_forward_length=[FF if kind == "ffn" else 0 for kind in kinds]
              + extra * [FF])
    if moe:
        model.set(expert_count=6, expert_used_count=2, expert_feed_forward_length=48,
                  expert_shared_feed_forward_length=64, expert_shared_count=1,
                  expert_weights_norm=False, expert_weights_scale=2.0, expert_gating_func=2)
    ends(model)
    for i, kind in enumerate(kinds):
        name = "blk.%d." % i
        model.norm(name + "attn_norm", D)
        if kind == "mamba":
            mamba2(model, i)
        elif kind == "attention":
            attention(model, i)
        elif moe:
            count, ff = (3 + i // 2, 32 + 8 * i) if puzzle else (6, 48)
            experts(model, i, count, ff, choice_bias=True, latent=latent, gated=False)
            model.linear(name + "ffn_up_shexp", 64, D)
            model.linear(name + "ffn_down_shexp", D, 64)
        else:
            network(model, i, kind="plain")
    if puzzle:
        moes = [i if kind == "ffn" else 0 for i, kind in enumerate(kinds)]
        model.set(expert_used_count=[(1 + i // 2) if i else 0 for i in moes],
                  expert_feed_forward_length=[(32 + 8 * i) if i else 0 for i in moes],
                  feed_forward_length=[(32 + 8 * i) if i else 0 for i in moes])
    if latent:
        model.set(moe_latent_size=latent, expert_group_count=1)
    if extra:
        name = "blk.%d." % len(kinds)

        def experts_too(model, i):
            experts(model, i, 6, choice_bias=True, latent=latent, gated=False)
            model.linear(name + "ffn_up_shexp", 64, D)
            model.linear(name + "ffn_down_shexp", D, 64)

        prediction(model, ("attn_norm", "post_attention_norm", "nextn.shared_head_norm"),
                   experts_too)
    return model


def gemma3n():
    """Four residual streams. The layers from the twentieth on share caches."""
    layers, streams, per, rank = 23, 4, 256, 64
    model = base("gemma3n", layers=layers, head=HEAD)
    model.set(attention__sliding_window=16, attention__layer_norm_rms_epsilon=1e-6,
              rope__freq_base=1e6, rope__freq_base_swa=10000.0,
              embedding_length_per_layer_input=per, final_logit_softcapping=30.0)
    ends(model, tied=True)
    model.add("altup_proj.weight", streams - 1, D, D)
    model.add("altup_unembd_proj.weight", streams - 1, D, D)
    model.add("per_layer_token_embd.weight", VOCAB, per * layers, scale=0.1)
    model.linear("per_layer_model_proj", per * layers, D)
    model.norm("per_layer_proj_norm", per)
    for i in range(layers):
        name = "blk.%d." % i
        for part in ("attn_norm", "ffn_norm", "post_attention_norm", "post_ffw_norm", "post_norm",
                     "altup_router_norm", "laurel_post_norm"):
            model.norm(name + part, D)
        attention(model, i, norm="head")
        network(model, i)
        model.linear(name + "inp_gate", per, D)
        model.linear(name + "proj", D, per)
        model.add(name + "altup_correct_coef.weight", streams, streams, scale=0.05)
        model.norm(name + "altup_correct_scale", D)
        model.add(name + "altup_predict_coef.weight", streams * streams, streams, scale=0.03)
        model.add(name + "altup_router.weight", streams, D, scale=2.0)
        model.linear(name + "laurel_l", rank, D)
        model.linear(name + "laurel_r", D, rank)
    return model


# The widths of latent attention between hyper-connections.
LATENT = {"rank": 32, "nope": 16, "shared": 8, "value": 16, "compressed": 24}


def hyper(model, i, streams=4, mixing=None):
    """Hyper-connections around both halves of a block. `mixing` is how many numbers their maps
    make a matrix of that mixes the streams, all that it has unless they say otherwise."""
    mixing = streams * streams if mixing is None else mixing
    kinds = 2 + bool(mixing) + (mixing == (streams - 1) ** 2)
    for half in ("attn", "ffn"):
        name = "blk.%d.hc_%s_" % (i, half)
        model.add(name + "fn.weight", 2 * streams + mixing, streams * D)
        model.add(name + "base.weight", 2 * streams + mixing, scale=0.5)
        model.add(name + "scale.weight", kinds, around=1.0, scale=0.3)


def xing(tied=False, nextn=0, meta=None):
    """Latent attention and experts between hyper-connections."""
    model = base("xing4_0", layers=LAYERS + nextn, kv=1)
    latent_shape(model, **LATENT)
    model.set(expert_count=6, expert_used_count=2, expert_feed_forward_length=48,
              expert_shared_count=1, leading_dense_block_count=1, expert_weights_scale=1.5,
              hyper_connection__count=4, hyper_connection__sinkhorn_iterations=20,
              hyper_connection__epsilon=1e-6)
    if nextn:
        model.set(nextn_predict_layers=nextn)
    model.set(**(meta or {}))
    ends(model, tied=tied)
    for i in range(LAYERS + nextn):
        name = "blk.%d." % i
        model.norm(name + "attn_norm", D)
        model.norm(name + "ffn_norm", D)
        latent(model, i, **LATENT)
        if i < 1:
            network(model, i)
        else:
            experts(model, i, 6, shared=48, choice_bias=True)
        if i < LAYERS:
            hyper(model, i)
            continue
        model.linear(name + "nextn.eh_proj", D, 2 * D)
        for part in ("enorm", "hnorm", "shared_head_norm"):
            model.norm(name + "nextn." + part, D)
    return model


def hyper_head(model, streams=4):
    """Where the output reads the streams."""
    model.add("output_hc_fn.weight", streams, streams * D)
    model.add("output_hc_base.weight", streams, scale=0.5)
    model.add("output_hc_scale.weight", 1, around=1.0, scale=0.3)


# An indexer's queries and their width, of which the end rotates, and how
# many keys it chooses.
INDEX = {"heads": 16, "width": 12, "top": 9}


def index_meta(model, flags):
    model.set(attention__indexer__head_count=INDEX["heads"],
              attention__indexer__key_length=INDEX["width"],
              attention__indexer__top_k=INDEX["top"], attention__indexer__types=flags)


def hy4(streams=4, limit=0.5, index=None):
    """Gated latent attention with sinks, between streams that do not mix.

    `index` says which layers have an indexer of their own."""
    model = base("hy_v4", kv=1)
    latent_shape(model, **LATENT)
    model.set(expert_count=6, expert_used_count=2, expert_feed_forward_length=48,
              expert_shared_count=1, leading_dense_block_count=1, expert_weights_scale=1.5,
              expert_weights_norm=True, expert_gating_func=2,
              hyper_connection__count=streams, hyper_connection__epsilon=0.01,
              hyper_connection__magnitude=1.5)
    if limit:
        model.set(swiglu_clamp_exp=[limit] * LAYERS)
    if index:
        index_meta(model, index)
    ends(model)
    hyper_head(model, streams)
    for i in range(LAYERS):
        name = "blk.%d." % i
        model.norm(name + "attn_norm", D)
        model.norm(name + "ffn_norm", D)
        latent(model, i, **LATENT)
        model.linear(name + "attn_gate", HEADS * LATENT["value"], D)
        model.add(name + "attn_sinks.weight", HEADS, scale=1.0)
        hyper(model, i, streams, mixing=0)
        if index and index[i]:
            indexer(model, i, INDEX["heads"], INDEX["width"], LATENT["compressed"], scale=0.3)
        if i < 1:
            network(model, i)
        else:
            experts(model, i, 6, shared=48, choice_bias=True)
    return model


def engram_meta(model, layers, normalized):
    """A table that n-grams of up to three tokens are hashed to, and its tensor."""
    tokens, heads, width = 3, 2, 8
    columns, chooser = (tokens - 1) * heads, random.Random(3)
    sizes = [chooser.randrange(17, 40) for _ in range(len(layers) * columns)]
    offsets = [sum(sizes[:i]) for i in range(len(sizes))]
    multipliers = [chooser.randrange(1 << 50) * 2 + 1 for _ in range(len(layers) * tokens)]
    model.set(ple__layers=layers, ple__ngram_size=tokens, ple__heads_per_ngram=heads,
              embedding_length_per_layer_input=width, ple__layer_multipliers=U64(multipliers),
              ple__head_offsets=U64(offsets), ple__head_vocab_sizes=U64(sizes),
              engram__pad_token_id=5, engram__token_map=[i * 7 % 200 for i in range(VOCAB)])
    model.add("per_layer_token_embd.weight", sum(sizes), width, scale=1.0)
    return columns, width


def engram(model, i, columns, width, streams=4, normalized=False):
    """What a layer makes of the rows it looks up."""
    name = "blk.%d.engram_" % i
    model.add(name + "kv.weight", D * (streams + 1), columns * width, scale=0.3)
    model.add(name + "gate.weight", streams, D, scale=1.0)
    if normalized:
        model.add(name + "kv_b.weight", streams + 1, D, scale=0.1)
        model.add(name + "lookup_norm.weight", columns, width, around=1.0, scale=0.2)
        model.add(name + "pre_gamma.weight", D, around=0.5, scale=0.2)
        model.add(name + "hc_scale.weight", streams, D, scale=0.2)


def hy4_flash(table=True, latent_width=32, nextn=0, vl=False):
    """Windowed layers, and ones that choose blocks of three positions. With
    `vl`, M-RoPE's sections and the tokens of images: the sections leave a
    pair to the fourth number, which turns by the time in Hy 4 Flash."""
    windows = [False, True, True, False, True, False]
    layers, streams, heads = len(windows), 4, [6 if window else HEADS for window in windows]
    model = base("hy_v4_flash", layers=layers + nextn, kv=1)
    latent_shape(model, **LATENT)
    extra = [False] * nextn
    model.set(expert_count=6, expert_used_count=2, expert_feed_forward_length=48,
              expert_shared_count=1, leading_dense_block_count=1, expert_weights_scale=1.5,
              expert_weights_norm=True, expert_gating_func=2,
              swiglu_clamp_exp=[0.5] * (layers + nextn),
              hyper_connection__count=streams, hyper_connection__epsilon=1e-3,
              hyper_connection__magnitude=1.5, rope__freq_base=50000.0,
              rope__freq_base_swa=5000.0, attention__sliding_window=10,
              attention__sliding_window_pattern=windows + extra,
              attention__head_count=heads + [HEADS] * nextn,
              attention__indexer__kpool=3, attention__indexer__kpool_select_tail=True)
    index_meta(model, [not window for window in windows])
    if latent_width:
        model.set(expert_latent_length=latent_width)
    if nextn:
        model.set(nextn_predict_layers=nextn)
    if vl:
        model.set(rope__dimension_sections=[1, 1, 1, 1])
        image_tokens(model, ["<｜hy_image▁start:opensource｜>", "<｜hy_image▁end:opensource｜>",
                             "<｜hy_image▁pad:opensource｜>"])
    ends(model)
    hyper_head(model, streams)
    sizes = engram_meta(model, [1, 3], True) if table else None
    for i in range(layers):
        name, width = "blk.%d." % i, INDEX["width"]
        for part in ("attn_norm", "ffn_norm", "post_attention_norm", "post_ffw_norm"):
            model.norm(name + part, D)
        latent(model, i, heads=heads[i], **LATENT)
        model.linear(name + "attn_gate", heads[i] * LATENT["value"], D)
        model.add(name + "attn_sinks.weight", heads[i], scale=1.0)
        hyper(model, i, streams, mixing=0)
        if not windows[i]:
            model.linear(name + "indexer.attn_q_b", INDEX["heads"] * width, LATENT["compressed"])
            model.linear(name + "indexer.attn_k", width, D)
            model.norm(name + "indexer.k_norm", width)
            model.add(name + "indexer.proj.weight", INDEX["heads"], D, scale=0.3)
            model.linear(name + "indexer_compressor_value", width, width)
            model.linear(name + "indexer_compressor_gate", width, width)
            model.add(name + "indexer_compressor_ape.weight", 3, width, scale=0.5)
            model.norm(name + "indexer_compressor_norm", width)
        if table and i in (1, 3):
            engram(model, i, *sizes, streams, normalized=True)
        if i < 1:
            network(model, i)
        else:
            experts(model, i, 6, shared=48, choice_bias=True, latent=latent_width, space="routed")
    return model


# The widths of DeepSeek V4's attention: a head and the part of it that
# rotates, the compressed query, the groups of heads and what each of them
# puts out, and the indexer. llama.cpp knows keys of 64 only.
COMPRESS = {"head": 24, "rotary": 8, "q_rank": 20, "groups": 2, "rank": 12}
COMPRESS_INDEX = {"heads": 16, "width": 64, "top": 9}


def compress_meta(model, ratios):
    model.set(attention__head_count_kv=1, attention__q_lora_rank=COMPRESS["q_rank"],
              rope__dimension_count=COMPRESS["rotary"], rope__freq_base=10000.0,
              attention__sliding_window=10, attention__compress_ratios=ratios,
              attention__compress_rope_freq_base=3000.0,
              attention__output_group_count=COMPRESS["groups"],
              attention__output_lora_rank=COMPRESS["rank"],
              attention__indexer__head_count=COMPRESS_INDEX["heads"],
              attention__indexer__key_length=COMPRESS_INDEX["width"],
              attention__indexer__top_k=COMPRESS_INDEX["top"],
              expert_count=6, expert_used_count=2, expert_feed_forward_length=48,
              expert_shared_count=1, expert_weights_scale=1.5, expert_weights_norm=True,
              expert_gating_func=4, swiglu_clamp_exp=[0.5] * len(ratios),
              hyper_connection__count=4, hyper_connection__sinkhorn_iterations=3,
              hyper_connection__epsilon=1e-3, hash_layer_count=0)


def compressed(model, i):
    """Attention whose heads share one row per position."""
    name, (head, _, q_rank, groups, rank) = "blk.%d." % i, COMPRESS.values()
    model.linear(name + "attn_q_a", q_rank, D)
    model.norm(name + "attn_q_a_norm", q_rank)
    model.linear(name + "attn_q_b", HEADS * head, q_rank)
    model.linear(name + "attn_kv", head, D)
    model.norm(name + "attn_kv_a_norm", head)
    model.add(name + "attn_sinks.weight", HEADS, scale=1.0)
    model.linear(name + "attn_output_a", groups * rank, HEADS // groups * head)
    model.linear(name + "attn_output_b", D, groups * rank)


def compressor(model, name, width, ratio):
    """What makes rows of blocks, which overlap where they are short."""
    inputs = 2 * width if ratio == 4 else width
    model.linear(name + "kv", inputs, D)
    model.linear(name + "gate", inputs, D)
    model.add(name + "ape.weight", ratio, inputs, scale=0.5)
    model.norm(name + "norm", width)


def deepseek4(ratios, hashed=0, meta=None, vl=False):
    """Attention over a window and over rows that stand for blocks. With `vl`,
    rows of images choose experts with a bias of their own."""
    heads, width = COMPRESS_INDEX["heads"], COMPRESS_INDEX["width"]
    model = base("deepseek4", layers=len(ratios), head=COMPRESS["head"])
    compress_meta(model, ratios)
    model.set(hash_layer_count=hashed, embedding_length_out=4 * D, **(meta or {}))
    ends(model)
    hyper_head(model)
    for i, ratio in enumerate(ratios):
        name = "blk.%d." % i
        model.norm(name + "attn_norm", D)
        model.norm(name + "ffn_norm", D)
        compressed(model, i)
        hyper(model, i)
        if ratio:
            compressor(model, name + "attn_compressor_", COMPRESS["head"], ratio)
        if ratio == 4:
            model.linear(name + "indexer.attn_q_b", heads * width, COMPRESS["q_rank"])
            model.add(name + "indexer.proj.weight", heads, D, scale=0.3)
            compressor(model, name + "indexer_compressor_", width, ratio)
        experts(model, i, 6, shared=48, choice_bias=i >= hashed)
        if vl:
            model.add(name + "exp_probs_b_vl.bias", 6, scale=0.2)
        if i < hashed:
            model.add_ints(name + "ffn_gate_tid2eid.weight", VOCAB, 2, below=6)
    return model


def deepseek41(table, used=2, meta=None, vl=False):
    """Layers that share rows for blocks of two positions, or of one, and choices of them."""
    ratios, makers, choosers = [0, 2, 2, 2, 1, 1, 1], [1, 4], [1, 3, 4, 6]
    head, heads, width = COMPRESS["head"], COMPRESS_INDEX["heads"], COMPRESS_INDEX["width"]
    model = base("deepseek41", layers=len(ratios), head=head)
    compress_meta(model, ratios)
    model.set(attention__kv_source_layers=makers, attention__indexer__source_layers=choosers,
              expert_used_count=used, **(meta or {}))
    ends(model)
    sizes = engram_meta(model, [1, 4], False) if table else None
    for i, ratio in enumerate(ratios):
        name = "blk.%d." % i
        model.norm(name + "attn_norm", D)
        model.norm(name + "ffn_norm", D)
        compressed(model, i)
        hyper(model, i)
        if i in makers:
            model.linear(name + "attn_compressor_kv", head, D)
            if ratio > 1:
                model.linear(name + "attn_compressor_gate", head, D)
            model.norm(name + "attn_compressor_norm", head)
            model.linear(name + "indexer.attn_k", width, head)
            model.norm(name + "indexer.k_norm", width)
        if i in choosers:
            model.linear(name + "indexer.attn_q_b", heads * width, COMPRESS["q_rank"])
            model.add(name + "indexer.proj.weight", heads, D, scale=0.3)
        if table and i in (1, 4):
            engram(model, i, *sizes)
        experts(model, i, 6, shared=48, choice_bias=True)
        if vl:
            model.add(name + "exp_probs_b_vl.bias", 6, scale=0.2)
    return model


def element_gate(model, i):
    model.linear("blk.%d.attn_gate" % i, HEADS * HEAD, D)


def wide_gate(model, i):
    model.linear("blk.%d.attn_gate" % i, HEADS * 24, D)


def head_gate(model, i):
    model.linear("blk.%d.attn_gate" % i, HEADS, D)


def sub_norms(model, i):
    model.norm("blk.%d.attn_sub_norm" % i, D)
    model.norm("blk.%d.ffn_sub_norm" % i, FF)


def sinks(model, i):
    model.add("blk.%d.attn_sinks.weight" % i, HEADS, scale=1.0)


def learned(model):
    model.add("position_embd.weight", 512, D, scale=0.5)
    return model


def deci(heads, kv, ff, freqs=True, tied=False):
    """Layers that differ: with fewer key/value heads, a linear map in the place
    of attention, no attention, or nothing at all."""
    model = base("deci", layers=len(heads), head=HEAD)
    model.set(attention__head_count=heads, attention__head_count_kv=kv, feed_forward_length=ff,
              rope__dimension_count=HEAD)
    ends(model, tied=tied)
    if freqs:
        model.add("rope_freqs.weight", HEAD // 2, around=4.0, scale=1.0)
    for i in range(len(heads)):
        name = "blk.%d." % i
        if heads[i]:
            model.norm(name + "attn_norm", D)
            if kv[i]:
                attention(model, i, kv=kv[i])
            else:
                model.linear(name + "attn_output", D, D)
        if ff[i]:
            model.norm(name + "ffn_norm", D)
            network(model, i, ff=ff[i])
    return model


def domynedge():
    """Windowed layers with wider heads, and keys whose norm has gains."""
    wide = 24
    model = base("domynedge", head=HEAD)
    model.set(attention__sliding_window=16, attention__sliding_window_pattern=QUARTERS,
              attention__rope_pattern=QUARTERS, attention__key_length_swa=wide,
              attention__value_length_swa=wide, rope__dimension_count_swa=wide)
    ends(model, tied=True)
    for i in range(LAYERS):
        head = wide if QUARTERS[i] else HEAD
        for part in ("attn_norm", "ffn_norm") + POST:
            model.norm("blk.%d.%s" % (i, part), D)
        attention(model, i, head=head)
        model.norm("blk.%d.attn_k_norm" % i, head)
        network(model, i)
    return model


def latent_decoder(arch, q_rank=0, kind="gated", value=None, longrope=False, meta=None):
    """Latent attention as older files have it, with a dense network."""
    rank, nope, rotary = 32, 16, 8
    model = base(arch, kv=HEADS)
    model.set(attention__key_length=nope + rotary, attention__kv_lora_rank=rank,
              rope__dimension_count=rotary, **(meta or {}))
    if q_rank:
        model.set(attention__q_lora_rank=q_rank)
    if value:
        model.set(attention__value_length=value)
    value = value or HEAD
    ends(model, tied=arch == "plm")
    if longrope:
        model.add("rope_factors_short.weight", rotary // 2, around=1.2, scale=0.1)
        model.add("rope_factors_long.weight", rotary // 2, around=3.0, scale=0.5)
    for i in range(LAYERS):
        name = "blk.%d." % i
        model.norm(name + "attn_norm", D)
        model.norm(name + "ffn_norm", D)
        if q_rank:
            model.linear(name + "attn_q_a", q_rank, D)
            model.norm(name + "attn_q_a_norm", q_rank)
            model.linear(name + "attn_q_b", HEADS * (nope + rotary), q_rank)
        else:
            model.linear(name + "attn_q", HEADS * (nope + rotary), D)
        model.linear(name + "attn_kv_a_mqa", rank + rotary, D)
        model.norm(name + "attn_kv_a_norm", rank)
        model.linear(name + "attn_kv_b", HEADS * (nope + value), rank)
        model.linear(name + "attn_output", D, HEADS * value)
        network(model, i, kind=kind)
    return model


def talkie():
    """No gains but one per query head, and factors on what joins the state."""
    model = base("talkie", kv=HEADS)
    model.set(logit_scale=0.7, attention__layer_norm_rms_epsilon=1.1920929e-07)
    ends(model, gains=False)
    for i in range(LAYERS):
        name = "blk.%d." % i
        attention(model, i, kv=HEADS)
        model.add(name + "attn_q_norm.weight", HEADS, 1, around=1.0, scale=0.3)
        network(model, i)
        model.add(name + "attn_output.scale", 1, around=0.7, scale=0.1)
        model.add(name + "ffn_down.scale", 1, around=1.3, scale=0.1)
        model.add(name + "layer_output_scale.weight", 1, around=0.3, scale=0.1)
    return model


def openelm():
    heads, kv, ff = [2, 4, 4, 6], [1, 2, 4, 2], [48, 64, 96, 128]
    model = base("openelm", head=HEAD)
    model.set(attention__head_count=heads, attention__head_count_kv=kv, feed_forward_length=ff)
    ends(model, tied=True)
    for i in range(LAYERS):
        model.norm("blk.%d.attn_norm" % i, D)
        model.norm("blk.%d.ffn_norm" % i, D)
        attention(model, i, heads=heads[i], kv=kv[i], fused=True, norm="head")
        network(model, i, ff=ff[i])
    return model


def encoder(arch, rank=False):
    """A model that attends both ways, whose outputs are averaged or scored."""
    modern, neo = arch == "modern-bert", arch == "neo-bert"
    model = base(arch, kv=2 if arch == "eurobert" else HEADS, layer_norm=modern)
    model.set(attention__causal=False, pooling_type=4 if rank else 1)
    model.add("token_embd.weight", VOCAB, D, scale=1.0)
    if modern:
        model.set(attention__sliding_window=8, rope__freq_base=160000.0,
                  rope__freq_base_swa=10000.0)
        model.norm("token_embd_norm", D)
    model.norm("enc.output_norm" if neo else "output_norm", D)
    if rank:
        model.meta["%s.classifier.output_labels" % arch] = ["score"]
        model.linear("cls", D, D)
        model.norm("cls.norm", D)
        model.linear("cls.output", 1, D, True)
    for i in range(LAYERS):
        if not modern or i > 0:
            model.norm("blk.%d.attn_norm" % i, D)
        model.norm("blk.%d.ffn_norm" % i, D)
        attention(model, i, kv=2 if arch == "eurobert" else HEADS, fused=modern or neo)
        network(model, i, kind="fused" if modern or neo else "gated")
    return model


def hrm_text(tied=False, fused=False):
    """A low stack of two blocks, run twice for every run of a high one, two times over."""
    stack, high, low = 2, 2, 2
    model = base("hrm_text", layers=stack * high * (low + 1), kv=HEADS)
    model.set(hrm__layers_per_stack=stack, hrm__h_cycles=high, hrm__l_cycles=low,
              hrm__prefix_lm=False, embedding_scale=8.0, rope__dimension_count=HEAD)
    ends(model, tied=tied, gains=False)
    model.add("hrm.z_l_init", D, scale=1.0)
    for i in range(2 * stack):
        attention(model, i, kv=HEADS, fused=fused)
        element_gate(model, i)
        network(model, i)
    return model


def ricursive(gated=True, residual=True, **options):
    """Values that read a blend of the embeddings, and gates on the output."""
    def extra(model, i):
        if gated:
            model.linear("blk.%d.attn_gate" % i, HEADS * 24, D)
        if residual:
            model.add("blk.%d.attn_vres_lambda.weight" % i, 1, scale=1.0)
    return decoder("ricursive", post=POST, attn={"norm": "head"}, extra=extra, **options)


def k2_horizon(moe=True, gated=True, values=True, norms=True, dense_lead=1, shared=48, bias=True,
               **meta):
    """Experts in the networks and for the values, and gains per head."""
    model = base("k2-horizon")
    model.set(rope__dimension_count=HEAD, **meta)
    if moe:
        model.set(expert_count=6, expert_used_count=2, expert_feed_forward_length=48,
                  leading_dense_block_count=dense_lead, moe_every_n_layers=1,
                  expert_shared_count=1 if shared else 0)
    if shared:
        model.set(expert_shared_feed_forward_length=shared)
    if values:
        model.set(attention__value_expert_count=5, attention__value_expert_used_count=2)
    ends(model)
    for i in range(LAYERS):
        name = "blk.%d." % i
        routed = moe and i >= dense_lead
        model.norm(name + "attn_norm", D)
        model.norm(name + "ffn_norm", D)
        attention(model, i, norm="whole" if norms else None)
        if routed and values:
            model.tensors = [t for t in model.tensors if t[0] != name + "attn_v.weight"]
            model.linear(name + "attn_v_gate", 5, D, bias)
            model.add(name + "attn_v_exps.weight", 5, KV * HEAD, D)
        if gated:
            element_gate(model, i)
        if routed:
            experts(model, i, 6, shared=shared, choice_bias=bias)
        else:
            network(model, i)
    return model


def limite(taps=4, layers=8, own=True, tied=True):
    """Dense connections, value embeddings, and outputs without the own value."""
    pattern = [i % 4 != 3 for i in range(layers)]
    model = base("limite", layers=layers, head=24)
    model.set(attention__layer_norm_rms_epsilon=1.1920928955078125e-07, attention__scale=0.2,
              attention__sliding_window=17, attention__sliding_window_pattern=pattern,
              rope__dimension_count=16, rope__freq_base=3000.0)
    if own:
        model.set(attention__xsa_epsilon=1e-6, final_logit_sigmoid_capping=[20.0, 1.5, 6.0])
    ends(model, tied=tied, gains=False)
    model.add("value_embd.weight", VOCAB, KV * 24, scale=0.5)
    indices = []
    for i in range(layers):
        name = "blk.%d." % i
        attention(model, i, head=24)
        network(model, i)
        model.add(name + "attn_resid_scale.weight", 1, around=0.9, scale=0.05)
        model.add(name + "ffn_resid_scale.weight", 1, around=0.8, scale=0.05)
        if own:
            head_gate(model, i)
        if own and i % 3 != 1:
            model.linear(name + "attn_ve_gate", KV, D)
        if own and i % 2 == 0:
            model.add(name + "attn_xsa_alpha.weight", HEADS, scale=0.5)
        # Every layer but the first few mixes what came before.
        if taps and i >= 2:
            indices += [0, i // 2, i - 1, i][4 - taps:]
            model.linear(name + "mudd_down", 12, D)
            model.linear(name + "mudd_up", 2 * taps, 12)
            model.add(name + "mudd_up.bias", 2 * taps, around=1.0 / taps, scale=0.1)
        else:
            indices += [-1] * taps
    if taps:
        model.set(mudd__feed_forward_length=12, mudd__tap_count=taps, mudd__tap_indices=indices)
    return model


def granite_switch(gain=None, used=(IDS // 2,), head=HEAD):
    """Three adapters of rank 4, and control tokens at the places `used` in the ids."""
    adapters, rank = 3, 4
    # The tokens at these places of the list that the engines evaluate.
    tokens = compared_ids()
    controls = [tokens[place] for place in used]
    controls += [token for token in range(3, VOCAB) if token not in tokens][:adapters - len(used)]
    model = base("graniteswitch", head=head)
    model.set(logit_scale=2.0, residual_scale=0.5, embedding_scale=3.0, attention__scale=0.2,
              adapters__count=adapters, adapters__lora_rank=rank, expert_used_count=0,
              adapters__token_ids_activate=controls, adapters__token_ids_substitute=[5, 7, 5])
    if gain is not None:
        model.set(adapters__router_gain=gain)
    ends(model, tied=True)
    q, kv = HEADS * head, KV * head
    for i in range(LAYERS):
        name = "blk.%d." % i
        model.norm(name + "attn_norm", D)
        model.norm(name + "ffn_norm", D)
        attention(model, i, head=head, fused=True)
        network(model, i)
        for part, rows, cols in (("attn_q", q, D), ("attn_k", kv, D), ("attn_v", kv, D),
                                 ("attn_output", D, q), ("ffn_gate", FF, D), ("ffn_up", FF, D),
                                 ("ffn_down", D, FF)):
            # The first adapter is none, and all zeros.
            for suffix, size in (("lora_a", (rank, cols)), ("lora_b", (rows, rank))):
                model.add(name + part + "." + suffix, adapters + 1, *size, scale=0.2)
                data = model.tensors[-1][2]
                data[:len(data) // (adapters + 1)] = array.array("f", bytes(4 * size[0] * size[1]))
    return model


def rwkv_qwen(arch, head=HEAD, **meta):
    """What RWKV's distillations of Qwen 2 share: its norms and networks."""
    model = Model(arch, 1)
    model.set(context_length=1 << 20, embedding_length=D, block_count=LAYERS,
              feed_forward_length=FF, attention__head_count=0, wkv__head_size=head,
              attention__layer_norm_rms_epsilon=1e-6, token_shift_count=1, **meta)
    vocabulary(model)
    ends(model)
    for i in range(LAYERS):
        model.norm("blk.%d.attn_norm" % i, D)
        model.norm("blk.%d.ffn_norm" % i, D)
        network(model, i)
        model.linear("blk.%d.time_mix_output" % i, D, D)
    return model


def arwkv7(gate=True, norm=True):
    """RWKV-7 in Qwen 2, with and without a gate and a norm of the heads."""
    ranks = {"w": 8, "a": 6, "v": 4, "g": 16 if gate else 0}
    # ggml's SIMD code reads past heads that are not multiples of 32 wide.
    model = rwkv_qwen("arwkv7", head=32, attention__decay_lora_rank=8, attention__iclr_lora_rank=6,
                      attention__value_residual_mix_lora_rank=4,
                      attention__gate_lora_rank=ranks["g"])
    for i in range(LAYERS):
        name = "blk.%d.time_mix_" % i
        for letter, rank in ranks.items():
            # The first block has a stand-in for the mix of values.
            rank = ranks["a"] if letter == "v" and i == 0 else rank
            if rank:
                model.linear(name + letter + "1", rank, D)
                model.linear(name + letter + "2", D, rank)
            if letter != "g":
                model.add(name + letter + "0.weight", D, scale=0.5)
        model.add(name + "lerp_fused.weight", 6 if gate else 5, 1, 1, D, around=0.5, scale=0.2)
        model.add(name + "k_k.weight", D, around=0.8, scale=0.1)
        model.add(name + "k_a.weight", D, around=0.6, scale=0.1)
        model.add(name + "r_k.weight", D, scale=0.2)
        for part in ("key", "value", "receptance"):
            model.linear(name + part, D, D)
        if norm:
            model.norm(name + "ln", D, True)
    return model


def rwkv6qwen2(kv=2, bias=True):
    """RWKV-6 in Qwen 2, with keys and values that heads share."""
    mix, decay = 4, 8
    model = rwkv_qwen("rwkv6qwen2", time_mix_extra_dim=mix, time_decay_extra_dim=decay,
                      attention__head_count_kv=kv)
    for i in range(LAYERS):
        name = "blk.%d.time_mix_" % i
        model.linear(name + "w1", 5 * mix, D)
        model.add(name + "w2.weight", 5, D, mix)
        model.add(name + "lerp_x.weight", 1, 1, D, around=0.5, scale=0.2)
        model.add(name + "lerp_fused.weight", 5, 1, 1, D, around=0.5, scale=0.2)
        model.add(name + "decay.weight", D, around=-1.0, scale=0.5)
        model.linear(name + "decay_w1", decay, D)
        model.linear(name + "decay_w2", D, decay)
        model.linear(name + "key", kv * HEAD, D, bias)
        model.linear(name + "value", kv * HEAD, D, bias)
        model.linear(name + "receptance", D, D, bias)
        model.linear(name + "gate", D, D)
    return model


def plamo2(heads=4, state=16, tied=True):
    """Mamba blocks with heads, and attention, in turns.

    The released models begin with a Mamba block. llama.cpp cannot run those: it takes the width
    of the rotation from the heads of the first layer, and trips over the positions nobody reads.
    """
    inner, rank = 64, 64
    mamba = [i % 2 == 1 for i in range(LAYERS)]
    model = base("plamo2", head=24)
    model.meta.update({"tokenizer.ggml.model": "plamo2", "tokenizer.ggml.pre": "default"})
    model.set(attention__head_count=[0 if m else HEADS for m in mamba],
              attention__head_count_kv=[0 if m else KV for m in mamba],
              rope__freq_base=10000.0, ssm__state_size=state, ssm__conv_kernel=4,
              ssm__time_step_rank=heads, ssm__inner_size=inner, ssm__group_count=0)
    ends(model, tied=tied)
    for i in range(LAYERS):
        name = "blk.%d." % i
        for part in ("attn_norm", "ffn_norm") + POST:
            model.norm(name + part, D)
        network(model, i, kind="fused")
        if not mamba[i]:
            attention(model, i, head=24, fused=True)
            model.add(name + "attn_q_norm.weight", HEADS, 24, around=1.0, scale=0.2)
            model.add(name + "attn_k_norm.weight", KV, 24, around=1.0, scale=0.2)
            continue
        model.linear(name + "ssm_in", 2 * inner, D)
        model.add(name + "ssm_conv1d.weight", inner, 4, scale=0.5)
        model.linear(name + "ssm_x", rank + 2 * state, inner)
        model.linear(name + "ssm_dt", heads, rank, True)
        model.add(name + "ssm_a", heads, around=-1.5, scale=0.3)
        model.add(name + "ssm_d", heads, around=1.0, scale=0.3)
        model.linear(name + "ssm_out", D, inner)
        model.norm(name + "ssm_dt_norm", rank)
        model.norm(name + "ssm_b_norm", state)
        model.norm(name + "ssm_c_norm", state)
    return bare_names(model, "ssm_dt_norm", "ssm_b_norm", "ssm_c_norm", *POST)


def minimax_01(pattern=None, tied=False, head=24, **meta):
    """Lightning attention, and attention in some layers."""
    layers = len(pattern) if pattern else 9
    model = base("minimax-01", layers=layers, head=head)
    model.set(residual_scale=3.5, expert_count=6, expert_used_count=2,
              rope__dimension_count=head // 2, **meta)
    if pattern:
        model.set(attention__recurrent_layers=pattern)
    ends(model, tied=tied)
    for i in range(layers):
        name = "blk.%d." % i
        model.norm(name + "attn_norm", D)
        model.norm(name + "ffn_norm", D)
        if pattern[i] if pattern else (i + 1) % 8:
            model.norm(name + "attn_norm_2", HEADS * head)
            model.linear(name + "attn_qkv", 3 * HEADS * head, D)
            model.linear(name + "attn_gate", HEADS * head, D)
            model.linear(name + "attn_output", D, HEADS * head)
        else:
            attention(model, i, head=head)
        experts(model, i, 6, ff=FF)
    return model


def zaya1(heads=4, fused=False, tied=True, skips=True):
    """Convolutions over queries and keys, and routers that pass a state on."""
    head, router, count, ff = 16, 24, 5, 48
    channels = (heads + 2) * head
    model = base("zaya1", heads=heads, kv=2, head=head)
    model.set(rope__dimension_count=head // 2, ssm__conv_kernel=2, router_hidden_size=router,
              expert_count=count, expert_used_count=1, expert_feed_forward_length=ff)
    ends(model, tied=tied)
    model.add("res_scale_in.weight", D, around=1.2, scale=0.2)
    model.add("res_scale_in.bias", D, scale=0.1)
    for i in range(LAYERS):
        name = "blk.%d." % i
        model.norm(name + "attn_norm", D)
        model.norm(name + "ffn_norm", D)
        attention(model, i, heads=heads, kv=2, head=head, fused=fused)
        model.add(name + "ssm_conv1d.weight", channels, 2, scale=0.5)
        model.add(name + "ssm_conv1d.bias", channels, scale=0.1)
        model.add(name + "cca_conv_grp.weight", 2, heads + 2, head, head, scale=0.2)
        model.add(name + "cca_conv_grp.bias", channels, scale=0.1)
        model.add(name + "cca_temp.weight", 2, around=1.0, scale=0.3)
        for part in ("attn", "ffn"):
            model.add(name + part + "_res_scale_hs.weight", D, around=0.9, scale=0.1)
            model.add(name + part + "_resid_scale.weight", D, around=1.0, scale=0.1)
            model.add(name + part + "_resid_scale.bias", D, scale=0.1)
        model.linear(name + "ffn_gate_inp", router, D, True)
        if i:
            model.add(name + "ffn_router_eda.weight", router, around=0.5, scale=0.2)
        model.norm(name + "ffn_router_norm", router)
        model.linear(name + "ffn_router_fc1", router, router, True)
        model.linear(name + "ffn_router_fc2", router, router, True)
        model.add(name + "ffn_router_out.weight", count + 1, router, scale=1.0)
        model.add(name + "exp_probs_b.bias", count + 1, scale=0.1)
        # The last one is for no expert.
        model.tensors[-1][2][count] = 0.1 if skips else -10.0
        model.add(name + "ffn_gate_up_exps.weight", count, 2 * ff, D)
        model.add(name + "ffn_down_exps.weight", count, D, ff)
    return model


def metis16(attends=(False, True, False), passes=2, streams=4, head=24, tied=True, limit=4.0):
    """Passes over the same blocks, streams, a memory across depth, and experts in a small space."""
    memory, route, latent, rank, count, ff, shared = 24, 20, 32, 8, 6, 48, 40
    model = base("metis16", layers=passes * len(attends), head=head)
    model.set(attention__head_count_kv=[KV if a else 0 for a in attends] * passes,
              expert_count=count, expert_used_count=2, expert_feed_forward_length=ff,
              expert_shared_feed_forward_length=shared, expert_shared_count=1,
              moe_latent_size=latent, hyper_connection__count=streams,
              metis__pass_count=passes, metis__memory_length=memory,
              metis__route_length=route, metis__continuation_logit_limit=limit,
              attention__pass_lora_rank=rank, ssm__norm_epsilon=0.01, **MAMBA2)
    ends(model, tied=tied)
    model.add("stream_embd.weight", D, streams, scale=0.3)
    name = "depth_mem_"
    model.linear(name + "state_write", memory, D)
    model.linear(name + "meta_write", memory, route + 3)
    model.add(name + "entry_bias.weight", passes * (sum(attends) + 1), memory, scale=0.3)
    for part, rows, cols in (("query", memory, D), ("key", memory, memory),
                             ("value", memory, memory), ("out", D, memory)):
        model.linear(name + part, rows, cols, True)
    for part, cols in (("state", D), ("retr", D), ("diff", D), ("hist", route)):
        model.linear(name + "route_" + part, route, cols)
    model.add(name + "route.bias", route, scale=0.1)
    model.add(name + "stream_gate.weight", streams, D)
    model.add(name + "stream_gate.bias", streams, scale=0.5)
    for part, cols in (("state", D), ("retr", D), ("diff", D), ("route", route)):
        model.linear("cont_hidden_" + part, route, cols)
    model.add("cont_hidden.bias", route, scale=0.1)
    model.linear("cont_output", 1, route, True)
    for i, attend in enumerate(attends):
        name = "blk.%d." % i
        for half in ("attn", "ffn"):
            model.norm(name + half + "_norm", D)
            model.add(name + "hc_%s_mix.weight" % half, passes, streams, streams,
                      around=1.0 / streams, scale=0.2)
            model.add(name + "hc_%s_read.weight" % half, passes, streams,
                      around=1.0 / streams, scale=0.1)
            model.add(name + "hc_%s_write.weight" % half, passes, streams,
                      around=1.0 / streams, scale=0.1)
        if attend:
            width = (HEADS + 2 * KV) * head
            model.linear(name + "attn_qkv", width, D)
            model.linear(name + "attn_output", D, HEADS * head)
            model.linear(name + "attn_pass_lora_down", rank, D)
            model.linear(name + "attn_pass_lora_up", width, rank)
            model.add(name + "attn_pass_gate.weight", passes, scale=0.8)
        else:
            mamba2(model, i)
        model.linear(name + "ffn_latent_down", latent, D)
        model.linear(name + "ffn_latent_up", D, latent)
        model.add(name + "ffn_gate_inp.weight", count, latent + route, scale=0.5)
        model.add(name + "ffn_gate_inp.bias", count, scale=0.1)
        model.add(name + "exp_probs_b.bias", count, scale=0.3)
        model.add(name + "ffn_exp_embd.weight", count, route, scale=0.5)
        model.add(name + "ffn_gate_up_exps.weight", count, 2 * ff, latent)
        model.add(name + "ffn_down_exps.weight", count, latent, ff)
        model.linear(name + "ffn_gate_shexp", shared, latent)
        model.linear(name + "ffn_up_shexp", shared, latent)
        model.linear(name + "ffn_down_shexp", latent, shared)
    return model


# The models with a part of their own, and the recurrent ones.
ENTRIES.update({
    "metis16": lambda: metis16(),
    "metis16-attention": lambda: metis16((True, False, True), passes=3, streams=2, head=16,
                                         tied=False, limit=0.1),
    "zaya1": lambda: zaya1(),
    "zaya1-fused": lambda: zaya1(heads=6, fused=True, tied=False, skips=False),
    "minimax-01": lambda: minimax_01(),
    "minimax-01-turns": lambda: minimax_01([True, False, True, True], tied=True, head=16,
                                           expert_weights_scale=2.0),
    "plamo2": lambda: plamo2(),
    "plamo2-untied": lambda: plamo2(heads=8, state=12, tied=False),
    "arwkv7": lambda: arwkv7(),
    "arwkv7-plain": lambda: arwkv7(gate=False, norm=False),
    "rwkv6qwen2": lambda: rwkv6qwen2(),
    "rwkv6qwen2-plain": lambda: rwkv6qwen2(kv=HEADS, bias=False),
    "graniteswitch": lambda: granite_switch(),
    "graniteswitch-base": lambda: granite_switch(used=()),
    "graniteswitch-two": lambda: granite_switch(used=(8, 40), head=24),
    "graniteswitch-soft": lambda: granite_switch(gain=0.1, used=(0, 1, 2)),
    "ricursive": lambda: ricursive(base_args={"layers": 6, "head": 24}, meta={
        "attention__sliding_window": 16, "embedding_scale": 2.0, "rope__dimension_count": 24,
        "attention__sliding_window_pattern": QUARTERS + [True, False],
        "attention__rope_pattern": QUARTERS + [True, False],
        "swiglu_clamp": [0.5, 0.2, 1.0, 0.0, 0.3, 0.4]}),
    "ricursive-plain": lambda: ricursive(gated=False, residual=False, tied=True, base_args={
        "layers": 6}, meta={"attention__sliding_window": 16, "rope__freq_base_swa": 5000.0}),
    "k2-horizon": lambda: k2_horizon(attention__group_norm_groups=4, expert_weights_scale=2.0),
    "k2-horizon-norm": lambda: k2_horizon(dense_lead=0, shared=0, bias=False, expert_gating_func=1,
                                          expert_weights_norm=True),
    "k2-horizon-dense": lambda: k2_horizon(moe=False, gated=False, values=False, norms=False,
                                           shared=0),
    "limite": lambda: limite(),
    "limite-3": lambda: limite(taps=3, tied=False),
    "limite-plain": lambda: limite(taps=0, own=False),
    "nanbeige": lambda: decoder("nanbeige", meta={"num_loops": 2, "skip_loop_final_norm": False}),
    "nanbeige-plain": lambda: decoder("nanbeige", tied=True, base_args={"head": 24}, meta={
        "num_loops": 3, "skip_loop_final_norm": True}),
    "nanbeige-once": lambda: decoder("nanbeige", meta={"num_loops": 1}),
    "hrm_text": lambda: hrm_text(),
    "hrm_text-tied": lambda: hrm_text(tied=True, fused=True),
})


def diffusion(model, freqs=False):
    """A model that fills in masks. LLaDA's scores come out at the mask itself."""
    model.set(attention__causal=False)
    model.meta["tokenizer.ggml.mask_token_id"] = 3
    if model.arch.startswith("llada"):
        model.meta["diffusion.shift_logits"] = False
    if freqs:
        # llama.cpp loads these and leaves them alone.
        model.add("rope_freqs.weight", HEAD // 2, around=3.0, scale=0.5)
    return model


def both(model, name, rows, cols=None):
    """A norm, or a linear map, with a bias."""
    if cols is None:
        model.norm(name, rows, True)
    else:
        model.linear(name, rows, cols, True)


def decision2(model, width=48):
    """A head that scores each option of one question by itself."""
    model.set(attention__layer_norm_epsilon=1e-5, decision__type="vllm-decision2")
    model.meta["tokenizer.chat_template.systemone"] = "{{ state }}"
    for name in ("option_norm", "query_norm"):
        both(model, "decision." + name, D)
    for name in ("key", "query", "query_mlp"):
        model.linear("decision." + name, width, D)
    both(model, "decision.option_mlp", width, D)
    model.linear("decision.scorer_out", 1, width)
    return model


def clef(model, width=32, ff=80, routing=2, joint=1):
    """A head that decides all questions of a prompt together."""
    kind = "cloudflare-clef-omni" if model.arch == "clef-omni" else "clef"
    model.set(attention__layer_norm_epsilon=1e-5, decision__type=kind,
              decision__routing_block_count=routing, decision__block_count=joint,
              decision__head_count=4)
    model.meta["tokenizer.chat_template.systemone"] = "{{ state }}"
    both(model, "decision.hidden_norm", D)
    for name in ("option_summary_norm", "field_norm", "option_norm"):
        both(model, "decision." + name, width)
    for name in ("memory", "question", "option_question", "global", "option_context",
                 "option_lexical"):
        model.linear("decision.proj_" + name, width, D)
    model.add("decision.scales", 3, around=1.0, scale=0.5)
    model.add("token_types.weight", 3, width)
    both(model, "decision.scorer", width, 4 * width)
    both(model, "decision.scorer_out", 1, width)
    for i in range(routing + joint):
        name = "dec.blk.%d." % i
        parts = ["cross_attn"] if i < routing else ["attn", "cross_attn"]
        for part in parts:
            both(model, name + part + "_norm", width)
            for matrix in "qkvo":
                both(model, name + part + "_" + matrix, width, width)
        if i < routing:
            both(model, name + "cross_attn_norm_kv", width)
        both(model, name + "ffn_norm", width)
        both(model, name + "ffn_up", ff, width)
        both(model, name + "ffn_down", width, ff)
    return model


def embedding_gemma2():
    """Gemma 4's blocks, which look both ways, and inputs of their own from the embeddings alone."""
    per, full, kv = 16, 24, [2, 1, 4, 2, 2]
    windowed = [True, True, False, True, False]
    model = base("gemma-embedding2", layers=len(kv), head=full)
    model.set(attention__key_length_swa=HEAD, attention__value_length_swa=HEAD,
              attention__head_count_kv=kv, attention__sliding_window=20, attention__causal=False,
              attention__sliding_window_pattern=windowed, rope__freq_base=1e6,
              rope__freq_base_swa=10000.0, rope__dimension_count=full,
              rope__dimension_count_swa=HEAD, embedding_length_per_layer_input=per,
              attention__shared_kv_layers=0, embedding_length_out=40, pooling_type=1)
    model.add("token_embd.weight", VOCAB, D, scale=1.0)
    model.norm("output_norm", D)
    model.linear("output", 40, D)
    model.linear("per_layer_model_proj", per * len(kv), D)
    model.norm("per_layer_proj_norm", per)
    for i in range(len(kv)):
        name = "blk.%d." % i
        for part in ("attn_norm", "ffn_norm", "post_attention_norm", "post_ffw_norm", "post_norm"):
            model.norm(name + part, D)
        attention(model, i, kv=kv[i], head=HEAD if windowed[i] else full, norm="head")
        network(model, i)
        model.linear(name + "inp_gate", per, D)
        model.linear(name + "proj", D, per)
        model.add(name + "layer_output_scale.weight", 1, around=0.9, scale=0.1)
    return model


def bert(arch, d=D, heads=HEADS, fused=False, bias=True, ffn=None, pooling=1, rank=None, dense=0,
         moe=0, meta=None, extra=None):
    """An encoder that normalizes what each half of a block adds up to."""
    head = d // heads
    model = base(arch, heads=heads, kv=heads, layer_norm=True)
    model.set(embedding_length=d, attention__layer_norm_epsilon=1e-12, attention__causal=False,
              **(meta or {}))
    if rank is None:
        model.set(pooling_type=pooling)
    model.meta["tokenizer.ggml.token_type_count"] = 2
    model.add("token_embd.weight", VOCAB, d, scale=1.0)
    model.add("token_types.weight", 2, d, scale=0.5)
    model.norm("token_embd_norm", d, True)
    if arch == "bert":
        model.add("position_embd.weight", 512, d, scale=0.5)
    if rank is not None:
        model.linear("cls", d if rank else 1, d, True)
        if rank:
            model.meta["%s.classifier.output_labels" % arch] = ["c%d" % i for i in range(rank)]
            model.linear("cls.output", rank, d, True)
    if dense:
        model.set(embedding_length_out=dense)
        model.linear("dense_2", dense, d)
    if moe:
        model.set(expert_count=moe, expert_used_count=2, moe_every_n_layers=2)
    for i in range(LAYERS):
        name = "blk.%d." % i
        model.norm(name + "attn_output_norm", d, True)
        model.norm(name + "layer_output_norm", d, True)
        if fused:
            model.linear(name + "attn_qkv", 3 * d, d, bias)
        else:
            for part in ("attn_q", "attn_k", "attn_v"):
                model.linear(name + part, heads * head, d, bias)
        model.linear(name + "attn_output", d, d, bias)
        if moe and i % 2 == 1:
            model.linear(name + "ffn_gate_inp", moe, d)
            model.add(name + "ffn_up_exps.weight", moe, FF, d)
            model.add(name + "ffn_down_exps.weight", moe, d, FF)
        else:
            kind = (ffn or PLAIN)["kind"]
            if kind == "gated":
                model.linear(name + "ffn_gate", FF, d)
            model.linear(name + "ffn_up", 2 * FF if kind == "fused" else FF, d,
                         bias and kind == "plain")
            model.linear(name + "ffn_down", d, FF, bias)
        if extra:
            extra(model, i, d)
    return model


def kokoro(narrow=24, layers=3, fused=False):
    """An ALBERT: one block that runs again and again, behind embeddings that are narrower. Their rows
    are padded to the width of the block."""
    model = base("kokoro", layers=layers, kv=HEADS, layer_norm=True)
    model.set(attention__causal=False, pooling_type=0)
    model.add("token_embd.weight", VOCAB, D, scale=1.0)
    model.add("position_embd.weight", 512, narrow, scale=0.5)
    model.norm("token_embd_norm", narrow, True)
    model.linear("token_embd_proj", D, narrow, True)
    attention(model, 0, kv=HEADS, bias=True, out_bias=True, fused=fused)
    network(model, 0, kind="plain", bias=True)
    for part in ("attn_output_norm", "layer_output_norm"):
        model.norm("blk.0." + part, D, True)
    return model


def tiny_voca(layers=3, **meta):
    """An encoder that normalizes before, with a convolution in front of its networks."""
    model = base("tiny-voca", layers=layers, kv=HEADS, layer_norm=True)
    model.set(attention__causal=False, pooling_type=0, **meta)
    model.add("token_embd.weight", VOCAB, D, scale=1.0)
    model.norm("output_norm", D, True)
    for i in range(layers):
        name = "blk.%d." % i
        for part in ("attn_norm", "ffn_norm"):
            model.norm(name + part, D, True)
        attention(model, i, kv=HEADS, bias=True, out_bias=True)
        model.add(name + "ssm_conv1d.weight", D, 7, scale=0.4)
        model.add(name + "ssm_conv1d.bias", D, scale=0.1)
        network(model, i, kind="plain", bias=True)
    return model


def wavtokenizer(features=48, groups=8, frame=66):
    """A vocoder: convolutions, group norms and one attention, then ConvNeXt blocks."""
    model = Model("wavtokenizer-dec", 1)
    model.meta["tokenizer.ggml.model"] = "none"
    model.set(vocab_size=VOCAB, context_length=512, features_length=features,
              embedding_length=frame, block_count=6, feed_forward_length=FF,
              posnet__embedding_length=D, posnet__block_count=6, convnext__embedding_length=D,
              convnext__block_count=3, attention__causal=False, attention__group_norm_groups=groups,
              attention__layer_norm_epsilon=1e-6, attention__group_norm_epsilon=1e-6)

    def conv(name, taps, cols, rows):
        model.add(name + ".weight", rows, cols, taps, scale=1.0 / (taps * cols) ** 0.5)
        model.add(name + ".bias", rows, 1, scale=0.1)

    def wide_norm(name):
        model.add(name + ".weight", D, 1, around=1.0, scale=0.2)
        model.add(name + ".bias", D, 1, scale=0.1)

    model.add("token_embd.weight", VOCAB, features, scale=1.0)
    conv("conv1d", 7, features, D)
    for i in (0, 1, 3, 4):
        for half in "12":
            wide_norm("posnet.%d.norm%s" % (i, half))
            conv("posnet.%d.conv%s" % (i, half), 3, D, D)
    wide_norm("posnet.2.attn_norm")
    for part in ("q", "k", "v", "output"):
        conv("posnet.2.attn_" + part, 1, D, D)
    wide_norm("posnet.5.attn_norm")
    model.norm("token_embd_norm", D, True)
    for i in range(3):
        name = "convnext.%d." % i
        conv(name + "dw", 7, 1, D)
        model.norm(name + "norm", D, True)
        model.linear(name + "pw1", FF, D, True)
        model.linear(name + "pw2", D, FF, True)
        model.add(name + "gamma.weight", D, around=0.5, scale=0.2)
    model.norm("output_norm", D, True)
    model.linear("output", frame, D, True)
    return model


def jina_code(model, i, d):
    """Norms of queries and keys, and a second norm of what attention adds up to."""
    for part in ("attn_q_norm", "attn_k_norm", "attn_norm_2"):
        model.norm("blk.%d.%s" % (i, part), d, True)


def t5(arch, gated=True, head=HEAD, biases=1, tied=False, decoder_layers=None, buckets=32):
    """T5: scores that move by what was learned for the distance, in the first `biases` blocks."""
    model = base(arch, kv=HEADS, head=head)
    model.set(attention__relative_buckets_count=buckets)
    model.add("token_embd.weight", VOCAB, D, scale=1.0)
    model.norm("enc.output_norm", D)
    stacks = [("enc", LAYERS, ("attn",))]
    if arch == "t5":
        model.set(decoder_start_token_id=0)
        model.norm("dec.output_norm", D)
        if not tied:
            model.linear("output", VOCAB, D)
        if decoder_layers:
            model.set(decoder_block_count=decoder_layers)
        stacks.append(("dec", decoder_layers or LAYERS, ("attn", "cross_attn")))
    for stack, layers, parts in stacks:
        for i in range(layers):
            name = "%s.blk.%d." % (stack, i)
            for part in parts:
                model.norm(name + part + "_norm", D)
                for matrix in "qkv":
                    model.linear(name + part + "_" + matrix, HEADS * head, D)
                model.linear(name + part + "_o", D, HEADS * head)
                if i < biases and (part == "attn" or i == 0):
                    model.add(name + part + "_rel_b.weight", buckets, HEADS, scale=1.0)
            model.norm(name + "ffn_norm", D)
            if gated:
                model.linear(name + "ffn_gate", FF, D)
            model.linear(name + "ffn_up", FF, D)
            model.linear(name + "ffn_down", D, FF)
    return model


def cohere_asr(kv=KV, head=HEAD, **settings):
    """Cohere Transcribe's decoder. Each block attends to rows of a sound too, with heads that have
    keys of their own there."""
    model = base("cohere_asr_v2", kv=kv, head=head)
    model.set(decoder_start_token_id=5, **settings)
    ends(model, tied=True)
    for i in range(LAYERS):
        model.norm("blk.%d.attn_norm" % i, D)
        attention(model, i, kv=kv, head=head, norm="head")
        name = "dec.blk.%d.cross_attn_" % i
        model.norm(name + "norm", D)
        for matrix in "qkv":
            model.linear(name + matrix, HEADS * head, D)
        model.linear(name + "o", D, HEADS * head)
        model.norm(name + "q_norm", head)
        model.norm(name + "k_norm", head)
        model.norm("blk.%d.ffn_norm" % i, D)
        network(model, i)
    return model


def gemma4(shared=2, layers=6, window=16, heads=(HEADS, HEADS), kv=(1, 2), head=(16, 24)):
    """Windowed layers and full ones, with heads of other widths. The last ones share caches."""
    model = base("gemma4", layers=layers)
    windowed = [i % 2 == 0 for i in range(layers)]
    full = [int(not local) for local in windowed]
    model.set(attention__head_count_kv=[kv[i] for i in full], attention__key_length=head[1],
              attention__value_length=head[1], attention__key_length_swa=head[0],
              attention__value_length_swa=head[0], attention__sliding_window=window,
              attention__sliding_window_pattern=windowed, attention__shared_kv_layers=shared,
              embedding_length_per_layer_input=0, rope__freq_base=1e6,
              rope__freq_base_swa=10000.0, rope__dimension_count=head[1],
              rope__dimension_count_swa=head[0])
    ends(model, tied=True)
    model.add("rope_freqs.weight", head[1] // 2, scale=0.3, around=1.5)
    for i in range(layers):
        name = "blk.%d." % i
        for part in ("attn_norm", "ffn_norm") + POST:
            model.norm(name + part, D)
        attention(model, i, kv=kv[full[i]], head=head[full[i]], norm="head")
        network(model, i)
        model.add(name + "layer_output_scale.weight", 1, scale=0.1, around=0.9)
    return model


def assistant(d=32, layers=3, window=16, kv=(1, 2), head=(16, 24), ff=48):
    """Gemma 4's assistant, which is nothing but prediction layers."""
    model = base("gemma4-assistant", layers=layers, ff=ff)
    windowed = [True] * (layers - 1) + [False]
    full = [int(not local) for local in windowed]
    model.set(embedding_length=d, embedding_length_out=D, nextn_predict_layers=layers,
              attention__head_count_kv=[kv[i] for i in full], attention__key_length=head[1],
              attention__value_length=head[1], attention__key_length_swa=head[0],
              attention__value_length_swa=head[0], attention__sliding_window=window,
              attention__sliding_window_pattern=windowed, attention__shared_kv_layers=layers,
              embedding_length_per_layer_input=0, rope__freq_base=1e6,
              rope__freq_base_swa=10000.0, rope__dimension_count=head[1],
              rope__dimension_count_swa=head[0])
    model.add("token_embd.weight", VOCAB, d, scale=1.0)
    model.norm("output_norm", d)
    model.linear("nextn.pre_projection", d, 2 * D)
    model.linear("nextn.post_projection", D, d)
    model.add("rope_freqs.weight", head[1] // 2, scale=0.3, around=1.5)
    for i in range(layers):
        name, width = "blk.%d." % i, head[full[i]]
        for part in ("attn_norm", "ffn_norm") + POST:
            model.norm(name + part, d)
        model.linear(name + "attn_q", HEADS * width, d)
        model.linear(name + "attn_output", d, HEADS * width)
        model.norm(name + "attn_q_norm", width)
        for part, rows, cols in (("gate", ff, d), ("up", ff, d), ("down", d, ff)):
            model.linear(name + "ffn_" + part, rows, cols)
        model.add(name + "layer_output_scale.weight", 1, scale=0.1, around=0.9)
    return model


def eagle3(d=48, own=True, listed=200, first=False, residual=False, freqs=False,
           read=(1, 2, 3)):
    """One block, which reads pairs of rows. It may score only some of the tokens."""
    model = base("eagle3", layers=1, head=HEAD)
    model.set(embedding_length=d, target_layers=list(read), target_hidden_size=D,
              norm_before_residual=residual, norm_before_fc=first)
    model.linear("fc", d, 3 * D)
    model.norm("output_norm", d)
    if first:
        model.norm("enc.output_norm", 3 * D)
    if own:
        model.add("token_embd.weight", VOCAB, d, scale=1.0)
        model.linear("output", listed or VOCAB, d)
    if listed:
        model.add_tokens("d2t", listed)
    if freqs:
        model.add("rope_freqs.weight", HEAD // 2, scale=0.3, around=1.5)
    for part in ("attn_norm", "attn_norm_2", "ffn_norm"):
        model.norm("blk.0." + part, d)
    for part, rows, cols in (("attn_q", HEADS * HEAD, 2 * d), ("attn_k", KV * HEAD, 2 * d),
                             ("attn_v", KV * HEAD, 2 * d), ("attn_output", d, HEADS * HEAD),
                             ("ffn_gate", FF, d), ("ffn_up", FF, d), ("ffn_down", d, FF)):
        model.linear("blk.0." + part, rows, cols)
    return model


def dflash(layers=3, read=(1, 3), values=True, own=False, listed=0, post=(), norm=False,
           extra=None, meta=None, attn=None):
    """Blocks that attend to rows of the target, and to a block of masks."""
    model = base("dflash", layers=layers)
    model.meta["tokenizer.ggml.mask_token_id"] = 5
    model.set(block_size=8, target_layers=list(read), **(meta or {}))
    model.linear("fc", D, len(read) * D)
    model.norm("enc.output_norm", D)
    model.norm("output_norm", D)
    if own:
        model.add("token_embd.weight", VOCAB, D, scale=1.0)
        model.linear("output", listed or VOCAB, D)
    if listed:
        model.add_tokens("d2t", listed)
    if norm:
        model.norm("token_embd_norm", D)
    for i in range(layers):
        for part in ("attn_norm", "ffn_norm") + post:
            model.norm("blk.%d.%s" % (i, part), D)
        attention(model, i, **{"norm": "head", **(attn or {})})
        network(model, i)
        if not values:
            model.tensors = [entry for entry in model.tensors if ".attn_v." not in entry[0]]
        if extra:
            extra(model, i)
    return model


def smeared(model, i):
    """DFlash 2's convolutions around attention and around the network: over two tokens, with a
    weight for every eight numbers that depends on the token."""
    model.set(conv_kernel_size=2, conv_group_size=8)
    for half in ("attn", "ffn"):
        model.add("blk.%d.%s_conv_base" % (i, half), 2, 2, D, scale=0.3, around=0.5)
        model.linear("blk.%d.%s_conv_proj" % (i, half), 2 * 2 * D // 8, D)


def dflash2(top_k=4, rank=6, meta=None, **more):
    """DFlash whose best tokens are weighed by the token before."""
    settings = {"selector_top_k": top_k, "selector_rank": rank, "logit_scale": 0.4,
                "final_logit_softcapping": 9.0, **(meta or {})}
    model = dflash(extra=smeared, meta=settings, **more)
    model.linear("selector_hidden", rank, D)
    for name in ("predecessor", "successor"):
        model.add("selector_%s.weight" % name, VOCAB, rank, scale=1.0)
    return model


def dspark(rank=6, sure=True, meta=None, **more):
    """DFlash whose tokens are weighed by the token before, and which tells how sure it is."""
    model = dflash(meta=meta, **more)
    model.add("markov_w1.weight", VOCAB, rank, scale=1.0)
    model.linear("markov_w2", more.get("listed") or VOCAB, rank, bias=not sure)
    if sure:
        model.linear("conf_proj", 1, D + rank, bias=True)
    return model


def lilicorr(top_k=4, d=48, heads=3, layers=2, size=8, **more):
    """DFlash 2's blocks, whose best tokens a small transformer reads together."""
    model = dflash(extra=smeared, **more)
    network, factors, slots = 72, 24, size - 1
    for key, value in (("hidden_size", d), ("candidate_topk", top_k), ("num_heads", heads),
                       ("num_layers", layers), ("vector_eps", 1e-6), ("logit_scale", 7.5),
                       ("factor_dim", factors), ("mlp_hidden_size", network)):
        model.meta["lilicorr." + key] = value
    if d != D:
        model.linear("lilicorr.token_proj", d, D, bias=True)
    for name, rows, cols in (("pass_hidden_proj", d, D), ("context_proj", d, D),
                             ("factor_input_proj", d, 3 * d), ("out_head", factors, d),
                             ("in_head", factors, d), ("anchor_out_head", factors, d)):
        model.linear("lilicorr." + name, rows, cols, bias=True)
    model.add("lilicorr.slot_embedding.weight", slots, d, scale=0.5)
    model.add("lilicorr.rank_embedding.weight", top_k, d, scale=0.5)
    model.add("lilicorr.attention_bias.bias", heads, slots * top_k, slots * top_k, scale=0.5)
    for i in range(layers):
        name = "blk.%d." % (3 + i)
        model.norm(name + "attn_norm", d)
        model.norm(name + "ffn_norm", d)
        model.linear("lilicorr.layers.%d.attn.in_proj" % i, 3 * d, d, bias=True)
        model.linear(name + "attn_output", d, d, bias=True)
        model.linear(name + "ffn_up", network, d, bias=True)
        model.linear(name + "ffn_down", d, network, bias=True)
    name = "blk.%d." % (3 + layers)
    model.norm(name + "ffn_norm", 5, bias=True)
    model.linear(name + "ffn_up", d, 5, bias=True)
    model.linear(name + "ffn_down", d, d, bias=True)
    model.norm("lilicorr.output_norm", d)
    model.norm("lilicorr.anchor_norm", d)
    return model


def scaled_layers(model, i):
    """A scale of what a block puts out, and scores for attending to nothing."""
    model.add("blk.%d.layer_output_scale.weight" % i, 1, scale=0.1, around=0.9)
    sinks(model, i)


ENTRIES.update({
    "gemma4": lambda: gemma4(),
    "gemma4-own": lambda: gemma4(shared=0, layers=4, window=64),
})


def with_predictor(model, own=False, alone=False, listed=0):
    """Qwen3.5 with its block for multi-token prediction, which always has attention. It may have
    embeddings, a norm and scores of its `own`. A file with the block `alone` has none of the
    others, and copies of the model's embeddings and scores, the latter maybe of the tokens
    `listed` only."""
    i = model.meta[model.arch + ".block_count"]
    model.set(block_count=i + 1, nextn_predict_layers=1)
    norms = ("attn_norm", "post_attention_norm")
    predictor(model, i, norms + (("nextn.shared_head_norm",) if own else ()))
    attention(model, i, head=32, norm="head", q_rows=2 * HEADS * 32)
    if model.arch == "qwen35moe":
        experts(model, i, 6, shared=64, shared_gate=True)
    else:
        network(model, i)
    if own:
        for part in ("embed_tokens", "shared_head_head"):
            model.add("blk.%d.nextn.%s.weight" % (i, part), VOCAB, D)
    if alone:
        kept = ("blk.%d." % i, "output", "token_embd")
        model.tensors = [tensor for tensor in model.tensors if tensor[0].startswith(kept)]
    if listed:
        model.tensors = [entry for entry in model.tensors if entry[0] != "output.weight"]
        model.linear("output", listed, D)
        model.add_tokens("d2t", listed)
    return model


# Draft models, and the models that they guess for. Where there is none, a
# block in the model's own file guesses.
DRAFTS = {
    "qwen35-mtp": (lambda: with_predictor(delta_net("qwen35")), None),
    # The block itself is not folded.
    "qwen35-mtp-folded": (lambda: with_predictor(folded(delta_net("qwen35"))), None),
    "qwen35-mtp-folded-tied": (
        lambda: with_predictor(folded(delta_net("qwen35", tied=True))), None),
    "qwen35-mtp-own": (lambda: with_predictor(delta_net("qwen35", tied=True), own=True), None),
    "qwen35-mtp-alone": (lambda: delta_net("qwen35"),
                         lambda: with_predictor(delta_net("qwen35"), alone=True)),
    "qwen35-mtp-listed": (lambda: delta_net("qwen35"),
                          lambda: with_predictor(delta_net("qwen35"), alone=True, listed=150)),
    "qwen35moe-mtp": (lambda: with_predictor(delta_net("qwen35moe", moe=True)), None),
    "qwen35moe-mtp-alone": (
        lambda: delta_net("qwen35moe", moe=True),
        lambda: with_predictor(delta_net("qwen35moe", moe=True), own=True, alone=True)),
    "nemochonk-mtp": (lambda: nemochonk(nextn=1), None),
    "nemochonk-mtp-late": (lambda: nemochonk(nextn=1, early=False, top=512), None),
    "nemochonk-mtp-alone": (lambda: nemochonk("score"),
                            lambda: nemochonk("score", nextn=1, alone=True)),
    "eagle3": (lambda: decoder("llama"), lambda: eagle3()),
    "eagle3-shared": (lambda: mimo2(), lambda: eagle3(
        d=D, own=False, listed=0, first=True, residual=True, freqs=True, read=(4, 0, 2))),
    "eagle3-own": (lambda: decoder("qwen3moe", attn={"norm": "head"}, moe={"count": 6}),
                   lambda: eagle3(listed=0, residual=True)),
    "dflash": (lambda: decoder("llama"), lambda: dflash()),
    "dflash-window": (lambda: decoder("llama", tied=True), lambda: dflash(
        post=POST, extra=scaled_layers, meta={
            "attention__sliding_window": 12, "attention__sliding_window_pattern":
            [True, False, True], "hidden_activation": "gelu_pytorch_tanh",
            "embedding_scale": 0.6, "rope__dimension_count": HEAD // 2})),
    "dflash-own": (lambda: mimo2(), lambda: dflash(
        values=False, own=True, listed=150, norm=True, read=(4, 1, 2), meta={
            "attention__causal": True, "attention__value_scale": 0.8, "attention__scale": 0.3,
            "attention__rope_pattern": [True, False, True],
            "rope__dimension_sections": [HEAD // 2, 0, 0, 0]})),
    "dflash-biased": (lambda: decoder("llama"), lambda: dflash(attn={
        "bias": True, "out_bias": True, "norm": None}, meta={"hidden_activation": "gelu"})),
    "dflash-gated": (lambda: decoder("llama"), lambda: dflash(extra=head_gate)),
    "dflash2": (lambda: decoder("llama"), lambda: dflash2()),
    "dflash2-capped-last": (lambda: decoder("llama", tied=True), lambda: dflash2(
        meta={"selector_softcap_after_correction": True})),
    "dspark": (lambda: decoder("llama"), lambda: dspark()),
    "dspark-masks": (lambda: decoder("llama", tied=True), lambda: dspark(
        sure=False, own=True, listed=150, extra=scaled_layers, meta={
            "sample_from_anchor": False, "has_confidence_head": False,
            "attention__sliding_window": 12, "attention__sliding_window_pattern":
            [True, False, True]})),
    "lilicorr": (lambda: decoder("llama"), lambda: lilicorr()),
    "lilicorr-own": (lambda: decoder("llama", tied=True), lambda: lilicorr(
        d=D, heads=4, layers=1, own=True, listed=150, norm=True, meta={"embedding_scale": 0.6})),
    "gemma4-assistant": (lambda: gemma4(), lambda: assistant()),
    "gemma4-assistant-own": (lambda: gemma4(shared=0, layers=4, window=64),
                             lambda: assistant(window=64, layers=4)),
}

# Tokens that they are made to guess.
GUESSES = 6

# Models whose pooled output is compared, not their logits, and how they pool.
EMBED = {
    "eurobert": "own", "neo-bert": "own", "modern-bert": "own", "modern-bert-rank": "rank",
    "llama-embed": "own", "llama-embed-last": "own", "gemma-embedding2": "own",
    "bert": "own", "bert-dense": "own", "bert-rank": "rank", "bert-gelu-rank": "rank",
    "nomic-bert": "own", "nomic-bert-moe": "own", "jina-bert-v2": "own",
    "jina-bert-v2-code": "own", "jina-bert-v2-rank": "rank", "jina-bert-v3": "own",
    "t5encoder": "mean", "t5encoder-relu": "mean",
}

# Models that score options, and what the tokens are: 1 to 3 the text of a question, 4 that of an
# option, and 0 the rest.
JOINT = ("0000022220440444040011100440440333044404044040", 0)
DECIDE = {"clef": JOINT, "clef-tied": JOINT, "clef-omni": JOINT, "clef2": JOINT,
          "clef2-apart": JOINT,
          "vllm-decision2": ("00000000444044000444440444400000002222222", 2)}

# Models whose hidden states are compared, for which there are no logits.
STATES = {"kokoro", "kokoro-fused", "tiny-voca", "tiny-voca-base", "wavtokenizer-dec"}

# Models that also read rows in the place of embeddings, as the audio side of a speech model makes
# them.
ROWS = {"llama", "qwen3tts", "moshi", "pockettts", "zonos3", "kokoro", "tiny-voca"}

# Models whose graph in llama.cpp only runs without flash attention.
NO_FLASH = ("plm",)

# Where llama.cpp computes something else than the model does.
ELSEWHERE = {
    "chameleon-swin": "its networks read what attention put out, without the hidden state",
    "cogvlm2": "it rotates by a base of 10,000, where CogVLM2 was trained with 500,000",
    # With images, from a llama.cpp that has standard.patch. Others resize a
    # photo in their own way, and then every row differs.
    "deepseek4-vl + image 1": "the padding before an image sees the image",
    "hy_v4_flash-vl + image 0": "its windows and blocks count an image as one place",
    "hy_v4_flash-vl + image 1": "its windows and blocks count an image as one place",
}

# Models that also run with an adapter, and the matrices it changes.
LORA = {
    "llama": "token_embd. attn_q. attn_k. attn_v. attn_output. ffn_gate. ffn_up. ffn_down. output.",
    # llama.cpp has no adapters for folded embeddings.
    "llama-folded": "attn_q. attn_k. attn_v. attn_output. ffn_gate. ffn_up. ffn_down. output.",
    "minicpm": "token_embd. attn_q. ffn_down.",
    "mistral3-moe": "attn_q. ffn_gate_inp. ffn_gate_exps. ffn_up_exps. ffn_down_exps.",
    "bailingmoe": "attn_v. ffn_up_exps. ffn_down_exps. ffn_gate_shexp. ffn_down_shexp.",
    "maion-coder": "attn_v. ffn_gate_inp. ffn_latent_down. ffn_latent_up. ffn_up. ffn_gate_exps. "
                   "ffn_down_exps.",
    "olmo2": "attn_q. attn_v. ffn_down.",
    "gptneox": "attn_qkv. attn_output. ffn_up. ffn_down.",
    "gemma": "attn_q. attn_k. attn_v. attn_output. ffn_gate. ffn_up. ffn_down.",
    "falcon-h1": "attn_q. attn_v. ffn_up. ssm_in. ssm_out.",
    "quark": "attn_q. attn_v. attn_value_res_z. shortconv.in_proj. shortconv.out_proj. ffn_down.",
    "deci": "attn_q. attn_output. ffn_down.",
    "beam": "attn_q. attn_gate. attn_output.",
    "jina-bert-v3": "token_embd. token_types. attn_qkv. attn_output. ffn_up. ffn_down.",
    "t5": "attn_q. attn_v. attn_o. ffn_up. output.weight",
    "cohere_asr_v2": "attn_q. attn_v. attn_k. attn_output. attn_o. ffn_up. ffn_down.",
}


def adapter(model, parts, rank=4):
    """A random LoRA adapter for the matrices whose names have one of `parts`. Experts have one of
    their own each, stacked as their weights are."""
    lora = Model(model.arch, 99)
    lora.meta.update({"general.type": "adapter", "adapter.type": "lora",
                      "adapter.lora.alpha": 6.0})
    for name, (cols, *rows), _ in [tensor for tensor in model.tensors if len(tensor[1]) >= 2]:
        if not any(part in name for part in parts.split()):
            continue
        rows, *experts = rows
        if name.startswith("token_embd."):
            # A row for each token, and the other way around.
            lora.add(name + ".lora_a", rows, rank, scale=0.2)
            lora.add(name + ".lora_b", cols, rank, scale=0.2)
        else:
            lora.add(name + ".lora_a", *experts, rank, cols, scale=0.2)
            lora.add(name + ".lora_b", *experts, rows, rank, scale=0.2)
    return lora


def embeds(ref, root, name, path, text, lora):
    """Whether the engines pool the same output."""
    reference = path + ".bin"
    pooling = EMBED[name.split()[0]]
    theirs = subprocess.run([ref, "embed", path, text, reference, pooling, *lora],
                            capture_output=True, text=True)
    if theirs.returncode:
        lines = [line for line in theirs.stderr.splitlines() if "rror" in line or "failed" in line]
        print("%-16s llama.cpp refuses it: %s" % (name, " | ".join(lines[:3])))
        return False
    ours = subprocess.run(
        ["cargo", "test", "--release", "--test", "compare", "--", "--ignored", "--nocapture",
         "embeddings_match"], cwd=root, capture_output=True, text=True,
        env={**os.environ, "SMALLM_COMPARE_EMBED": " ".join([path, text, reference, *lora])})
    found = re.search(r"max error ([\d.]+), cosine ([\d.]+)", ours.stdout)
    if not found:
        lines = [line for line in (ours.stdout + ours.stderr).splitlines() if "rror" in line]
        print("%-16s SmaLLM refuses it: %s" % (name, " | ".join(lines[:3])))
        return False
    good = float(found[1]) < 0.01
    print("%-16s max error %s%s" % (name, found[1], "" if good else "   <-- DIFFERENT"))
    return good


def states(ref, root, name, path, given):
    """Whether the engines have the same hidden states, and logits after the last, for ids or rows."""
    reference = path + ".bin"
    theirs = subprocess.run([ref, "states", path, given, reference], capture_output=True, text=True)
    if theirs.returncode:
        print("%-16s llama.cpp refuses it: %s" % (name, theirs.stderr.strip()[-200:]))
        return False
    ours = subprocess.run(
        ["cargo", "test", "--release", "--test", "compare", "--", "--ignored", "--nocapture",
         "states_match"], cwd=root, capture_output=True, text=True,
        env={**os.environ, "SMALLM_COMPARE_STATES": " ".join([path, given, reference])})
    found = re.findall(r"max error ([\d.]+|NaN)", ours.stdout)
    if ours.returncode or not found:
        lines = [line for line in (ours.stdout + ours.stderr).splitlines() if "rror" in line]
        print("%-16s SmaLLM refuses it: %s" % (name, " | ".join(lines[:3])))
        return False
    good = all(float(error) < 0.01 for error in found)
    print("%-16s max error %s%s" % (name, max(found, key=float),
                                    "" if good else "   <-- DIFFERENT"))
    return good


def decides(ref, root, name, path, ids):
    """Whether the engines score the same."""
    reference, orders = path + ".bin", path + ".orders"
    with open(orders, "w") as file:
        text, rest = DECIDE[name]
        file.write(" ".join(text.ljust(IDS, str(rest))))
    theirs = subprocess.run([ref, "decide", path, ids, orders, reference], capture_output=True,
                            text=True)
    if theirs.returncode:
        print("%-16s llama.cpp refuses it: %s" % (name, theirs.stderr.strip()[-200:]))
        return False
    ours = subprocess.run(
        ["cargo", "test", "--release", "--test", "compare", "--", "--ignored", "--nocapture",
         "decisions_match"], cwd=root, capture_output=True, text=True,
        env={**os.environ, "SMALLM_COMPARE_DECIDE": " ".join([path, ids, orders, reference])})
    found = re.findall(r"max error ([\d.]+|NaN)", ours.stdout)
    if not found:
        lines = [line for line in (ours.stdout + ours.stderr).splitlines() if "rror" in line]
        print("%-16s SmaLLM refuses it: %s" % (name, " | ".join(lines[:3])))
        return False
    good = all(float(error) < 0.01 for error in found)
    print("%-16s max error %s%s" % (name, max(found, key=float),
                                    "" if good else "   <-- DIFFERENT"))
    return good


def drafts(ref, root, name, out, ids):
    """Whether the engines score the same guesses."""
    paths = [os.path.join(out, name + ending) for ending in (".target.gguf", ".gguf", ".bin")]
    for path, model in zip(paths, DRAFTS[name]):
        if model:
            model().write(path)
    if not DRAFTS[name][1]:
        paths[1] = paths[0]
    if not ref:
        return True
    theirs = subprocess.run([ref, "draft", paths[0], paths[1], ids, paths[2], str(GUESSES)],
                            capture_output=True, text=True)
    if theirs.returncode:
        print("%-16s llama.cpp refuses it: %s" % (name, theirs.stderr.strip()[-300:]))
        return False
    ours = subprocess.run(
        ["cargo", "test", "--release", "--test", "compare", "--", "--ignored", "--nocapture",
         "drafts_match"], cwd=root, capture_output=True, text=True,
        env={**os.environ, "SMALLM_COMPARE_DRAFT": " ".join(paths[:2] + [ids, paths[2]])})
    found = re.findall(r"max error ([\d.]+|NaN)", ours.stdout)
    if not found:
        lines = [line for line in (ours.stdout + ours.stderr).splitlines() if "rror" in line]
        print("%-16s SmaLLM refuses it: %s" % (name, " | ".join(lines[:3])))
        return False
    good = all(float(error) < 0.01 for error in found)
    # DSpark also tells how sure it is of each guess.
    sure = [re.findall(r"^sure (.*)", text, re.M) for text in (theirs.stdout, ours.stdout)]
    apart = [abs(float(a) - float(b)) for lines in zip(*sure) for a, b in zip(*map(str.split, lines))]
    good = good and len(sure[0]) == len(sure[1]) and all(value < 0.001 for value in apart)
    print("%-16s max error %s, against float math %s%s%s" % (
        name, max(found[:-1], key=float), found[-1],
        ", sure within %.5f" % max(apart) if apart else "", "" if good else "   <-- DIFFERENT"))
    return good


# Models that also read an image, through a tiny encoder of this kind, in
# each of the prompts. The image's place differs between them, and DeepSeek
# V4 pads the place before its start row to a multiple of four.
MEDIA = {"deepseek4-vl": "deepseek4v", "deepseek41-vl": "deepseek41v",
         "hy_v4_flash-vl": "hy_v4_flash", "qwen4exp-vl": "qwen3vl_merger",
         "qwen4exp-vl-unnamed": "qwen3vl_merger"}
IMAGE_PROMPTS = ["w5 w6<__media__> w8 w9 w10", "w5 w6 w7 w11<__media__> w8 w9"]


def image_tokens(model, texts):
    """Makes the last tokens of the vocabulary these control tokens."""
    tokens = model.meta["tokenizer.ggml.tokens"]
    types = model.meta["tokenizer.ggml.token_type"]
    for index, text in enumerate(texts):
        tokens[len(tokens) - len(texts) + index] = text
        types[len(types) - len(texts) + index] = 3


def seeing(model):
    """Gives a model the control tokens that Qwen has around images."""
    image_tokens(model, ["<|vision_start|>", "<|vision_end|>"])
    return model


def qwen3vl_projector(kind):
    """Qwen3-VL's encoder of images, which Qwen 4 Exp has too: a ViT with
    learned positions and a rope, on patches of two frames, and a merger."""
    width, heads, ff, layers, merged = 32, 2, 48, 2, 4 * 32
    model = Model("clip", seed=13)
    model.set(has_vision_encoder=True, projector_type=kind, use_gelu=True,
              vision__projection_dim=D, vision__image_size=256, vision__patch_size=16,
              vision__embedding_length=width, vision__feed_forward_length=ff,
              vision__block_count=layers, vision__attention__head_count=heads,
              vision__attention__layer_norm_epsilon=1e-6,
              vision__image_mean=[0.5] * 3, vision__image_std=[0.5] * 3,
              vision__spatial_merge_size=2, vision__image_min_pixels=4096,
              vision__image_max_pixels=65536)
    for name in ("v.patch_embd.weight", "v.patch_embd.weight.1"):
        model.add(name, width, 3, 16, 16, scale=1.0 / (3 * 16 * 16) ** 0.5)
    model.add("v.patch_embd.bias", width, scale=0.1)
    model.add("v.position_embd.weight", (256 // 16) ** 2, width, scale=0.5)
    for i in range(layers):
        name = "v.blk.%d." % i
        model.norm(name + "ln1", width, bias=True)
        model.norm(name + "ln2", width, bias=True)
        model.linear(name + "attn_qkv", 3 * width, width, bias=True)
        model.linear(name + "attn_out", width, width, bias=True)
        model.linear(name + "ffn_up", ff, width, bias=True)
        model.linear(name + "ffn_down", width, ff, bias=True)
    model.norm("v.post_ln", width, bias=True)
    model.linear("mm.0", merged, merged, bias=True)
    model.linear("mm.2", D, merged, bias=True)
    return model


def hy4_projector(kind):
    """Hy 4 Flash's encoder of images: a ViT with learned positions, a norm,
    a convolution of 2 by 2 and one of 1 by 1, and a row after each line."""
    width, heads, ff, layers, hidden = 32, 2, 48, 2, 64
    model = Model("clip", seed=13)
    model.set(has_vision_encoder=True, projector_type=kind, use_gelu=True,
              vision__projection_dim=D, vision__image_size=256, vision__patch_size=16,
              vision__embedding_length=width, vision__feed_forward_length=ff,
              vision__block_count=layers, vision__attention__head_count=heads,
              vision__attention__layer_norm_epsilon=1e-5,
              vision__image_mean=[0.5] * 3, vision__image_std=[0.5] * 3,
              vision__spatial_merge_size=2, vision__image_min_pixels=4096,
              vision__image_max_pixels=65536)
    model.add("v.patch_embd.weight", width, 3, 16, 16, scale=1.0 / (3 * 16 * 16) ** 0.5)
    model.add("v.patch_embd.bias", width, scale=0.1)
    model.add("v.position_embd.weight", (256 // 16) ** 2, width, scale=0.5)
    for i in range(layers):
        name = "v.blk.%d." % i
        model.norm(name + "ln1", width, bias=True)
        model.norm(name + "ln2", width, bias=True)
        for part in ("attn_q", "attn_k", "attn_v", "attn_out"):
            model.linear(name + part, width, width, bias=True)
        model.linear(name + "ffn_up", ff, width, bias=True)
        model.linear(name + "ffn_down", width, ff, bias=True)
    model.norm("mm.pre_norm", width)
    model.add("mm.0.weight", hidden, width, 2, 2, scale=1.0 / (4 * width) ** 0.5)
    model.add("mm.0.bias", hidden, scale=0.1)
    model.add("mm.2.weight", D, hidden, 1, 1, scale=1.0 / hidden ** 0.5)
    model.add("mm.2.bias", D, scale=0.1)
    model.add("v.image_newline", D, scale=0.5)
    return model


def deepseek_projector(kind):
    """DeepSeek V4's encoder of images (`deepseek4v`), or V4.1's: a ViT with
    RMS norms and gated SiLU networks, an aligner over squares of 3 by 3
    patches, and the rows that start and end a block and end its lines. V4
    has a pad row as well."""
    width, heads, ff, layers, hidden = 32, 2, 48, 2, 64
    model = Model("clip", seed=11)
    model.set(has_vision_encoder=True, projector_type=kind, use_silu=True,
              vision__projection_dim=D, vision__image_size=168, vision__patch_size=14,
              vision__embedding_length=width, vision__feed_forward_length=ff,
              vision__block_count=layers, vision__attention__head_count=heads,
              vision__attention__layer_norm_epsilon=1e-6,
              vision__image_mean=[0.5] * 3, vision__image_std=[0.5] * 3,
              vision__projector__scale_factor=3, vision__image_min_pixels=84 * 84)
    model.add("v.patch_embd.weight", width, 3, 14, 14, scale=1.0 / (3 * 14 * 14) ** 0.5)
    model.add("v.patch_embd.bias", width, scale=0.1)
    for i in range(layers):
        name = "v.blk.%d." % i
        model.norm(name + "ln1", width)
        model.norm(name + "ln2", width)
        model.linear(name + "attn_qkv", 3 * width, width, bias=True)
        model.linear(name + "attn_out", width, width, bias=True)
        model.linear(name + "ffn_gate", ff, width)
        model.linear(name + "ffn_up", ff, width)
        model.linear(name + "ffn_down", width, ff)
    model.norm("v.post_ln", width)
    model.linear("mm.1", hidden, 9 * width, bias=True)
    model.linear("mm.2", D, hidden, bias=True)
    rows = ["v.token_embd.img_start", "v.token_embd.img_end", "v.image_newline"]
    rows += ["v.token_embd.img_pad"] if kind == "deepseek4v" else []
    for name in rows:
        model.add(name, D, scale=0.5)
    return model


def png(path, width, height):
    """A PNG of smooth colors with a little noise, which both engines read."""
    noise = random.Random(3).randrange
    lines = []
    for y in range(height):
        line = bytearray([0])
        for x in range(width):
            line += bytes([(255 * x // width + noise(24)) % 256,
                           (255 * y // height + noise(24)) % 256,
                           (128 + 3 * (x - y) + noise(24)) % 256])
        lines.append(bytes(line))

    def chunk(kind, data):
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))

    header = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    with open(path, "wb") as out:
        out.write(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", header)
                  + chunk(b"IDAT", zlib.compress(b"".join(lines))) + chunk(b"IEND", b""))


def judge(name, good):
    """Whether a result is the expected one, and what to say about it. `good`
    is whether the engines agree."""
    if name not in ELSEWHERE:
        return good, "" if good else "   <-- DIFFERENT"
    if good:
        return False, "   <-- llama.cpp now agrees"
    return True, "   (llama.cpp is wrong: %s)" % ELSEWHERE[name]


def images(ref, root, name, path, given):
    """Whether the engines give the same logits after a prompt with an image,
    llama.cpp through `media` beside `ref`."""
    projector, image, prompt = given
    reference = prompt + ".bin"
    media = os.path.join(os.path.dirname(ref), "media")
    # Hy 4 Flash's code hashes an image's places as its placeholder, the last
    # token here, which a patched llama.cpp is told (standard.patch).
    env = {**os.environ}
    if name.startswith("hy_v4_flash"):
        env["REF_HY4_IMAGE_TOKEN"] = str(VOCAB - 1)
    theirs = subprocess.run([media, "logits", path, projector, image, prompt, reference],
                            capture_output=True, text=True, env=env)
    if theirs.returncode:
        lines = [line for line in theirs.stderr.splitlines() if "rror" in line or "failed" in line]
        print("%-16s llama.cpp refuses it: %s" % (name, " | ".join(lines[:3])))
        return False
    ours = subprocess.run(
        ["cargo", "test", "--release", "--test", "compare", "--", "--ignored", "--nocapture",
         "image_prompts"], cwd=root, capture_output=True, text=True,
        env={**os.environ, "SMALLM_COMPARE_IMAGE": " ".join([path, projector, image, prompt,
                                                              reference])})
    found = re.search(r"max error ([\d.]+), cosine ([\d.]+), same top token (\w+)", ours.stdout)
    if not found:
        lines = [line for line in (ours.stdout + ours.stderr).splitlines() if "rror" in line]
        print("%-16s SmaLLM refuses it: %s" % (name, " | ".join(lines[:3])))
        return False
    good = float(found[1]) < LOOSE.get(name.split(" ")[0], 0.01) and found[3] == "true"
    good, verdict = judge(name, good)
    print("%-16s max error %s, cosine %s%s" % (name, found[1], found[2], verdict))
    return good


def main():
    arguments = sys.argv[1:]
    ref = None
    if "--ref" in arguments:
        at = arguments.index("--ref")
        ref = os.path.abspath(arguments[at + 1])
        del arguments[at:at + 2]
    if not arguments:
        sys.exit(__doc__)
    out, names = os.path.abspath(arguments[0]), arguments[1:] or [*ENTRIES, *DRAFTS]
    os.makedirs(out, exist_ok=True)
    for count in {IDS, *LENGTHS.values()}:
        with open(os.path.join(out, "ids-%d.txt" % count), "w") as file:
            file.write(" ".join(str(token) for token in compared_ids(count)))
    root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    failed = []
    runs = []
    for name in names:
        if name in DRAFTS:
            ids = os.path.join(out, "ids-%d.txt" % IDS)
            runs.append((name, None, []))
            if not drafts(ref, root, name, out, ids):
                failed.append(name)
            continue
        path = os.path.join(out, name + ".gguf")
        model = ENTRIES[name]()
        model.write(path)
        runs.append((name, path, []))
        if name in LORA:
            lora = os.path.join(out, name + ".lora.gguf")
            adapter(model, LORA[name]).write(lora)
            runs.append((name + " + LoRA", path, [lora, "0.8"]))
        if name in MEDIA:
            projector = os.path.join(out, name + ".mmproj.gguf")
            kind = MEDIA[name]
            makers = {"hy_v4_flash": hy4_projector, "qwen3vl_merger": qwen3vl_projector}
            makers.get(kind, deepseek_projector)(kind).write(projector)
            image = os.path.join(out, "image.png")
            # An image that shrinks along both sides, and as much across as
            # down. Where it loses more lines than columns, Pillow 13 and
            # SmaLLM go down first, and llama.cpp still goes across first.
            png(image, 170, 110)
            for index, text in enumerate(IMAGE_PROMPTS):
                prompt = os.path.join(out, "%s.prompt-%d.txt" % (name, index))
                with open(prompt, "w") as file:
                    file.write(text)
                runs.append(("%s + image %d" % (name, index), path, (projector, image, prompt)))
        if name in ROWS:
            rows = os.path.join(out, name + ".rows")
            gauss = random.Random(5).gauss
            width = model.meta[model.arch + ".embedding_length"]
            with open(rows, "wb") as file:
                array.array("f", (gauss(0, 1) for _ in range(IDS * width))).tofile(file)
            runs.append((name + " + rows", path, rows))
    text = os.path.join(out, "text.txt")
    with open(text, "w") as file:
        file.write("A text that is long enough for the windows, " * 3)
    for name, path, lora in runs:
        if not ref or path is None:
            continue
        ids = os.path.join(out, "ids-%d.txt" % LENGTHS.get(name.split()[0], IDS))
        if name in DECIDE:
            if not decides(ref, root, name, path, ids):
                failed.append(name)
            continue
        if " + image" in name:
            if not images(ref, root, name, path, lora):
                failed.append(name)
            continue
        if name.endswith(" + rows") or name in STATES:
            if not states(ref, root, name, path, lora or ids):
                failed.append(name)
            continue
        if name.split()[0] in EMBED:
            if not embeds(ref, root, name, path, text, lora):
                failed.append(name)
            continue
        reference = os.path.join(out, name.split()[0] + ".bin")
        theirs = subprocess.run([ref, "ids", path, ids, reference, *lora], capture_output=True,
                                text=True, env={**os.environ, **(
                                    {"REF_NO_FLASH": "1"} if name in NO_FLASH else {})})
        if theirs.returncode:
            lines = [line for line in theirs.stderr.splitlines() if "rror" in line]
            print("%-16s llama.cpp refuses it: %s" % (name, " | ".join(lines[:3])))
            failed.append(name)
            continue
        ours = subprocess.run(
            ["cargo", "test", "--release", "--test", "compare", "--", "--ignored", "--nocapture",
             "logits_match"], cwd=root, capture_output=True, text=True,
            env={**os.environ, "SMALLM_COMPARE": " ".join([path, ids, reference, *lora])})
        errors = re.findall(r"batch \d+ against the reference: max error ([\d.]+), cosine ([\d.]+)",
                            ours.stdout)
        exact = re.findall(r"reference against float math: max error ([\d.]+)", ours.stdout)
        if not errors:
            lines = [line for line in (ours.stdout + ours.stderr).splitlines() if "rror" in line]
            print("%-16s SmaLLM refuses it: %s" % (name, " | ".join(lines[:3])))
            failed.append(name)
            continue
        worst = max(float(error) for error, _ in errors)
        limit = LOOSE.get(name, 0.01)
        good, verdict = judge(name, worst < limit and exact and float(exact[0]) < limit)
        print("%-16s max error %.4f, against float math %s%s" % (
            name, worst, exact[0] if exact else "?", verdict))
        if not good:
            failed.append(name)
    if failed:
        sys.exit("%d of %d differ: %s" % (len(failed), len(runs), ", ".join(failed)))


if __name__ == "__main__":
    main()
