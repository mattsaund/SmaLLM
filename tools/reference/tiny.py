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

D, HEADS, KV, FF, LAYERS, VOCAB = 64, 4, 2, 96, 4, 288
HEAD = D // HEADS
IDS = 48


# The GGUF file format.

def pack_string(text):
    data = text.encode()
    return struct.pack("<Q", len(data)) + data


def pack_value(value):
    """A metadata value with its type in front."""
    if isinstance(value, bool):
        return struct.pack("<I?", 7, value)
    if isinstance(value, int):
        return struct.pack("<II", 4, value)
    if isinstance(value, float):
        return struct.pack("<If", 6, value)
    if isinstance(value, str):
        return struct.pack("<I", 8) + pack_string(value)
    assert isinstance(value, list) and value
    first = value[0]
    if isinstance(first, bool):
        kind, items = 7, b"".join(struct.pack("<?", v) for v in value)
    elif isinstance(first, int):
        kind, items = 5, b"".join(struct.pack("<i", v) for v in value)
    elif isinstance(first, float):
        kind, items = 6, b"".join(struct.pack("<f", v) for v in value)
    else:
        kind, items = 8, b"".join(pack_string(v) for v in value)
    return struct.pack("<IIQ", 9, kind, len(value)) + items


class Model:
    """Metadata and tensors of one file. Shapes are given as rows, columns."""

    def __init__(self, arch, seed):
        self.arch = arch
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
            head.append(struct.pack("<IQ", 0, offset))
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
    tokens += ["▁w%d" % i for i in range(VOCAB - len(tokens))]
    model.meta.update({
        "tokenizer.ggml.model": "llama",
        "tokenizer.ggml.tokens": tokens,
        "tokenizer.ggml.scores": [0.0] * 259 + [-float(i) for i in range(VOCAB - 259)],
        "tokenizer.ggml.token_type": [2, 3, 3] + [6] * 256 + [1] * (VOCAB - 259),
        "tokenizer.ggml.bos_token_id": 1,
        "tokenizer.ggml.eos_token_id": 2,
    })


def base(arch, layers=LAYERS, heads=HEADS, kv=KV, ff=FF, head=None, layer_norm=False, seed=1):
    """What every decoder's file has before its blocks."""
    model = Model(arch, seed)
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


def ends(model, bias=False, tied=False, gains=True, output_bias=False):
    """The embeddings, the last norm and the output matrix."""
    model.add("token_embd.weight", VOCAB, D, scale=1.0)
    if gains:
        model.norm("output_norm", D, bias)
    if not tied:
        model.linear("output", VOCAB, D, output_bias)


def attention(model, i, heads=HEADS, kv=KV, head=HEAD, bias=False, out_bias=False, fused=False,
              norm=None, q_rows=None):
    name = "blk.%d." % i
    q, k = heads * head, kv * head
    if fused:
        model.linear(name + "attn_qkv", q + 2 * k, D, bias)
    else:
        model.linear(name + "attn_q", q_rows or q, D, bias)
        model.linear(name + "attn_k", k, D, bias)
        model.linear(name + "attn_v", k, D, bias)
    model.linear(name + "attn_output", D, q, out_bias)
    if norm:
        model.norm(name + "attn_q_norm", head if norm == "head" else q)
        model.norm(name + "attn_k_norm", head if norm == "head" else k)


def network(model, i, ff=FF, kind="gated", bias=False):
    name = "blk.%d.ffn_" % i
    if kind == "gated":
        model.linear(name + "gate", ff, D, bias)
    model.linear(name + "up", 2 * ff if kind == "fused" else ff, D, bias)
    model.linear(name + "down", D, ff, bias)


def experts(model, i, count, ff=48, shared=0, choice_bias=False, shared_gate=False):
    name = "blk.%d." % i
    model.linear(name + "ffn_gate_inp", count, D)
    model.add(name + "ffn_gate_exps.weight", count, ff, D)
    model.add(name + "ffn_up_exps.weight", count, ff, D)
    model.add(name + "ffn_down_exps.weight", count, D, ff)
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
            output_bias=False, gains=True, extra=None):
    """A stack of blocks with attention and a feed-forward network."""
    sizes = base_args or {}
    model = base(arch, layer_norm=layer_norm, **sizes)
    model.set(**(meta or {}))
    if moe:
        options = dict(moe)
        used = options.pop("used", 2)
        model.set(expert_count=options["count"], expert_used_count=used,
                  expert_feed_forward_length=options.get("ff", 48))
    ends(model, norm_bias, tied, gains, output_bias)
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
        if moe and i >= dense_lead:
            experts(model, i, **options)
        else:
            network(model, i, **{"ff": sizes.get("ff", FF), **(ffn or {})})
        if extra:
            extra(model, i)
    return model


PLAIN = {"kind": "plain"}
BIASED = {"kind": "plain", "bias": True}
POST = ("post_attention_norm", "post_ffw_norm")
QUARTERS = [True, True, True, False]

# Where llama.cpp's table of GELU values, read by 16-bit floats, adds up over
# many layers.
LOOSE = {"gemma3n": 0.03}

ENTRIES = {
    "llama": lambda: decoder("llama"),
    "gemma": lambda: decoder("gemma", tied=True, base_args={"head": 24, "kv": 1}),
    "olmo": lambda: decoder("olmo", norms=(), layer_norm=True, gains=False,
                            meta={"attention__clamp_kqv": 0.5}),
    "olmo2": lambda: decoder("olmo2", norms=(), post=POST, attn={"norm": "whole"}),
    "olmo3": lambda: decoder("olmo2", norms=(), post=POST, attn={"norm": "whole"}, meta={
        "attention__sliding_window": 16, "attention__sliding_window_pattern": QUARTERS,
        "rope__scaling__type": "yarn", "rope__scaling__factor": 8.0,
        "rope__scaling__original_context_length": 64, "rope__scaling__attn_factor": 1.2}),
    "mistral3": lambda: decoder("mistral3", base_args={"head": 24}, meta={
        "rope__scaling__type": "yarn", "rope__scaling__factor": 16.0,
        "rope__scaling__original_context_length": 16,
        "rope__scaling__yarn_beta_fast": 32.0, "rope__scaling__yarn_beta_slow": 1.0,
        "rope__scaling__yarn_log_multiplier": 1.0, "attention__temperature_scale": 0.1}),
    "mistral3-moe": lambda: decoder("mistral3", moe={"count": 6, "ff": FF}),
    "internlm2": lambda: decoder("internlm2"),
    "minicpm": lambda: decoder("minicpm", meta={"rope__scaling__type": "longrope"},
                               extra=longrope),
    "exaone": lambda: decoder("exaone"),
    "exaone4": lambda: decoder("exaone4", norms=(), post=POST, attn={"norm": "head"}),
    "exaone4-32b": lambda: decoder("exaone4", norms=(), post=POST, attn={"norm": "head"},
                                   base_args={"layers": 64},
                                   meta={"attention__sliding_window": 16}),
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
    "cohere2": lambda: decoder("cohere2", norms=("attn_norm",), layer_norm=True, tied=True,
                               meta={"logit_scale": 0.25, "attention__sliding_window": 16}),
    "stablelm": lambda: decoder("stablelm", layer_norm=True, norm_bias=True, attn={"bias": True},
                                meta={"rope__dimension_count": 4}),
    "stablelm-12b": lambda: decoder("stablelm", norms=("attn_norm",), layer_norm=True,
                                    norm_bias=True, meta={"rope__dimension_count": 4}),
    "gptneox": lambda: decoder("gptneox", layer_norm=True, norm_bias=True, base_args={"kv": 4},
                               attn={"fused": True, "bias": True, "out_bias": True}, ffn=BIASED,
                               meta={"use_parallel_residual": True, "rope__dimension_count": 4}),
    "gptneox-serial": lambda: decoder("gptneox", layer_norm=True, norm_bias=True,
                                      base_args={"kv": 4}, ffn=BIASED,
                                      attn={"fused": True, "bias": True, "out_bias": True},
                                      meta={"use_parallel_residual": False,
                                            "rope__dimension_count": 4}),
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
    "qwen": lambda: decoder("qwen", base_args={"kv": 4, "ff": 2 * FF}, ffn={"ff": FF},
                            attn={"fused": True, "bias": True}),
    "qwen2vl": lambda: decoder("qwen2vl", attn={"bias": True},
                               meta={"rope__dimension_sections": [2, 3, 3, 0]}),
    "qwen3vl": lambda: decoder("qwen3vl", attn={"norm": "head"},
                               meta={"rope__dimension_sections": [3, 3, 2, 0],
                                     "n_deepstack_layers": 3}),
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
    "codeshell": lambda: decoder("codeshell", layer_norm=True, norm_bias=True, ffn=BIASED,
                                 attn={"bias": True, "out_bias": True}),
    "openelm": lambda: openelm(),
    "plamo": lambda: decoder("plamo", norms=("attn_norm",)),
    "plamo3": lambda: bare_names(decoder(
        "plamo3", post=POST, attn={"fused": True, "norm": "head"}, ffn={"kind": "fused"},
        meta={"attention__sliding_window": 16}), *POST),
    "maincoder": lambda: decoder("maincoder", attn={"norm": "head"}, tied=True),
    "qwen35": lambda: delta_net("qwen35"),
    "qwen35-fused": lambda: delta_net("qwen35", fused=True, tied=True),
    "qwen35moe": lambda: delta_net("qwen35moe", moe=True),
    "qwen3next": lambda: delta_net("qwen3next", moe=True, grouped=True),
    "falcon-h1": lambda: bare_names(decoder("falcon-h1", extra=mamba2, meta=MAMBA2),
                                    "ffn_norm"),
    "jamba": lambda: jamba(),
    "nemotron_h": lambda: nemotron_h("nemotron_h"),
    "nemotron_h_moe": lambda: nemotron_h("nemotron_h_moe"),
    "llama4": lambda: decoder("llama4", moe={"count": 16, "shared": 48}, meta={
        "interleave_moe_layer_step": 1, "expert_shared_count": 1}),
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
    "spark2_5": lambda: decoder("spark2_5", extra=head_gate, meta={
        "attention__sliding_window": 16, "attention__sliding_window_pattern": QUARTERS}),
    "bitnet": lambda: decoder("bitnet", tied=True, extra=sub_norms),
    "gemma3n": lambda: gemma3n(),
    "granite_swa": lambda: decoder("granite_swa", extra=sinks, meta={
        "attention__sliding_window": 16, "logit_scale": 2.0, "residual_scale": 0.5,
        "embedding_scale": 3.0, "attention__scale": 0.2,
        "attention__sliding_window_pattern": [True, True, False, False],
        "attention__rope_pattern": [True, False, True, False]}),
    "eurobert": lambda: encoder("eurobert"),
    "neo-bert": lambda: encoder("neo-bert"),
    "modern-bert": lambda: encoder("modern-bert"),
    "modern-bert-rank": lambda: encoder("modern-bert", rank=True),
}


def longrope(model, i):
    """The rotary divisors of a LongRoPE model."""
    if i == 0:
        model.add("rope_factors_short.weight", HEAD // 2, around=1.2, scale=0.1)
        model.add("rope_factors_long.weight", HEAD // 2, around=3.0, scale=0.5)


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


def delta_net(arch, moe=False, grouped=False, fused=False, tied=False):
    """Three gated delta nets to one attention layer whose every output is gated."""
    layers, width, heads, key_heads = 8, 16, 4, 2
    model = base(arch, layers=layers, head=32)
    model.set(ssm__conv_kernel=4, ssm__inner_size=heads * width, ssm__state_size=width,
              ssm__time_step_rank=heads, ssm__group_count=key_heads)
    if arch != "qwen3next":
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
            elif not fused:
                model.linear(name + "ssm_beta", heads, D)
                model.linear(name + "ssm_alpha", heads, D)
            model.add(name + "ssm_conv1d.weight", channels, 4, scale=0.5)
            model.add(name + "ssm_dt.bias", heads, around=-1.0)
            model.add(name + "ssm_a", heads, around=-1.5, scale=0.3)
            model.norm(name + "ssm_norm", width)
            model.linear(name + "ssm_out", D, value)
        if moe:
            experts(model, i, 6, shared=64, shared_gate=True)
        else:
            network(model, i)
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


def nemotron_h(arch):
    """Layers of one half each: Mamba 2, attention, or a feed-forward network."""
    kinds = ["mamba", "ffn", "attention", "ffn", "mamba", "ffn"]
    model = base(arch, layers=len(kinds), layer_norm=True)
    moe = arch.endswith("moe")
    model.set(attention__layer_norm_rms_epsilon=1e-6, **MAMBA2)
    model.set(attention__head_count_kv=[KV if kind == "attention" else 0 for kind in kinds],
              feed_forward_length=[FF if kind == "ffn" else 0 for kind in kinds])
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
            model.linear(name + "ffn_gate_inp", 6, D)
            model.add(name + "exp_probs_b.bias", 6, scale=0.2)
            model.add(name + "ffn_up_exps.weight", 6, 48, D)
            model.add(name + "ffn_down_exps.weight", 6, D, 48)
            model.linear(name + "ffn_up_shexp", 64, D)
            model.linear(name + "ffn_down_shexp", D, 64)
        else:
            network(model, i, kind="plain")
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


def element_gate(model, i):
    model.linear("blk.%d.attn_gate" % i, HEADS * HEAD, D)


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


# Models whose pooled output is compared, not their logits.
EMBED = ("eurobert", "neo-bert", "modern-bert", "modern-bert-rank")

# Models that also run with an adapter, and the matrices it changes.
LORA = {
    "llama": "attn_q. attn_k. attn_v. attn_output. ffn_gate. ffn_up. ffn_down. output.",
    "olmo2": "attn_q. attn_v. ffn_down.",
    "gptneox": "attn_qkv. attn_output. ffn_up. ffn_down.",
    "gemma": "attn_q. attn_k. attn_v. attn_output. ffn_gate. ffn_up. ffn_down.",
    "falcon-h1": "attn_q. attn_v. ffn_up. ssm_in. ssm_out.",
}


def adapter(model, parts, rank=4):
    """A random LoRA adapter for the matrices whose names have one of `parts`."""
    lora = Model(model.arch, 99)
    lora.meta.update({"general.type": "adapter", "adapter.type": "lora",
                      "adapter.lora.alpha": 6.0})
    for name, (cols, *rows), _ in [tensor for tensor in model.tensors if len(tensor[1]) == 2]:
        if any(part in name for part in parts.split()):
            lora.add(name + ".lora_a", rank, cols, scale=0.2)
            lora.add(name + ".lora_b", rows[0], rank, scale=0.2)
    return lora


def embeds(ref, root, name, path, text):
    """Whether the engines pool the same output."""
    reference = path + ".bin"
    rank = ["rank"] if name.endswith("-rank") else []
    theirs = subprocess.run([ref, "embed", path, text, reference, *rank], capture_output=True,
                            text=True)
    if theirs.returncode:
        lines = [line for line in theirs.stderr.splitlines() if "rror" in line or "failed" in line]
        print("%-16s llama.cpp refuses it: %s" % (name, " | ".join(lines[:3])))
        return False
    ours = subprocess.run(
        ["cargo", "test", "--release", "--test", "compare", "--", "--ignored", "--nocapture",
         "embeddings_match"], cwd=root, capture_output=True, text=True,
        env={**os.environ, "SMALLM_COMPARE_EMBED": " ".join([path, text, reference])})
    found = re.search(r"max error ([\d.]+), cosine ([\d.]+)", ours.stdout)
    if not found:
        lines = [line for line in (ours.stdout + ours.stderr).splitlines() if "rror" in line]
        print("%-16s SmaLLM refuses it: %s" % (name, " | ".join(lines[:3])))
        return False
    good = float(found[1]) < 0.01
    print("%-16s max error %s%s" % (name, found[1], "" if good else "   <-- DIFFERENT"))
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
    out, names = os.path.abspath(arguments[0]), arguments[1:] or list(ENTRIES)
    os.makedirs(out, exist_ok=True)
    ids = os.path.join(out, "ids.txt")
    chooser = random.Random(7)
    with open(ids, "w") as file:
        file.write(" ".join(str(chooser.randrange(3, VOCAB)) for _ in range(IDS)))
    root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    failed = []
    runs = []
    for name in names:
        path = os.path.join(out, name + ".gguf")
        model = ENTRIES[name]()
        model.write(path)
        runs.append((name, path, []))
        if name in LORA:
            lora = os.path.join(out, name + ".lora.gguf")
            adapter(model, LORA[name]).write(lora)
            runs.append((name + " + LoRA", path, [lora, "0.8"]))
    text = os.path.join(out, "text.txt")
    with open(text, "w") as file:
        file.write("A text that is long enough for the windows, " * 3)
    for name, path, lora in runs:
        if not ref:
            continue
        if name in EMBED:
            if not embeds(ref, root, name, path, text):
                failed.append(name)
            continue
        reference = os.path.join(out, name.split()[0] + ".bin")
        theirs = subprocess.run([ref, "ids", path, ids, reference, *lora], capture_output=True,
                                text=True)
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
        good = worst < limit and exact and float(exact[0]) < limit
        print("%-16s max error %.4f, against float math %s%s" % (
            name, worst, exact[0] if exact else "?", "" if good else "   <-- DIFFERENT"))
        if not good:
            failed.append(name)
    if failed:
        sys.exit("%d of %d differ: %s" % (len(failed), len(runs), ", ".join(failed)))


main()
