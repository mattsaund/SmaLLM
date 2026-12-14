#!/usr/bin/env python3
"""Compares SmaLLM with Hugging Face's transformers on architectures llama.cpp cannot run.

llama.cpp b12870 lists GPT-J's name, but has no graph for it, so tiny.py has
nothing to compare a GPT-J file with. This writes the same kind of tiny
random model, loads its weights into transformers' own GPT-J, and compares
the logits after the last of tiny.py's token ids with SmaLLM's, through
tests/compare.rs.

    hf.py OUT

Unlike the rest of tools/reference, it needs packages, in a venv of its own:

    python3 -m venv venv && venv/bin/pip install torch transformers
    venv/bin/python tools/reference/hf.py OUT
"""

import os
import re
import struct
import subprocess
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import tiny  # noqa: E402  The GGUF writer and the random tensors.

import torch  # noqa: E402
from transformers import GPTJConfig, GPTJForCausalLM  # noqa: E402

# Dimensions of each head that rotate, of tiny.HEAD.
ROTARY = 8


def gptj_file(path):
    """A GPT-J file as the ones made in 2023 are: no key/value heads named, no network width."""
    model = tiny.base("gptj", kv=tiny.HEADS, layer_norm=True)
    del model.meta["gptj.attention.head_count_kv"]
    del model.meta["gptj.feed_forward_length"]
    model.set(rope__dimension_count=ROTARY)
    tiny.ends(model, bias=True, output_bias=True)
    for i in range(tiny.LAYERS):
        model.norm("blk.%d.attn_norm" % i, tiny.D, bias=True)
        tiny.attention(model, i, kv=tiny.HEADS)
        tiny.network(model, i, kind="plain", bias=True)
    model.write(path)
    return model


def gptj_logits(model, ids):
    """The logits after the last of `ids`, from transformers' GPT-J with the file's weights."""
    tensors = {}
    for name, dims, data in model.tensors:
        tensors[name] = torch.tensor(data.tolist(), dtype=torch.float32).reshape(dims[::-1])
    config = GPTJConfig(vocab_size=tiny.VOCAB, n_positions=512, n_embd=tiny.D,
                        n_layer=tiny.LAYERS, n_head=tiny.HEADS, rotary_dim=ROTARY,
                        n_inner=tiny.FF, activation_function="gelu_new",
                        layer_norm_epsilon=1e-5, tie_word_embeddings=False,
                        bos_token_id=1, eos_token_id=2)
    hf = GPTJForCausalLM(config).eval()
    state = {
        "transformer.wte.weight": tensors["token_embd.weight"],
        "transformer.ln_f.weight": tensors["output_norm.weight"],
        "transformer.ln_f.bias": tensors["output_norm.bias"],
        "lm_head.weight": tensors["output.weight"],
        "lm_head.bias": tensors["output.bias"],
    }
    names = {"ln_1": "attn_norm", "attn.q_proj": "attn_q", "attn.k_proj": "attn_k",
             "attn.v_proj": "attn_v", "attn.out_proj": "attn_output", "mlp.fc_in": "ffn_up",
             "mlp.fc_out": "ffn_down"}
    for i in range(tiny.LAYERS):
        for theirs, ours in names.items():
            for part in ("weight", "bias"):
                name = "blk.%d.%s.%s" % (i, ours, part)
                if name in tensors:
                    state["transformer.h.%d.%s.%s" % (i, theirs, part)] = tensors[name]
    missing, unexpected = hf.load_state_dict(state, strict=False)
    parameters = {name for name, _ in hf.named_parameters()}
    left = [name for name in missing if name in parameters]
    if left or unexpected:
        sys.exit("weights not loaded: %s, unknown: %s" % (left, unexpected))
    with torch.no_grad():
        return hf(torch.tensor([ids])).logits[0, -1].tolist()


def main():
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    out = sys.argv[1]
    os.makedirs(out, exist_ok=True)
    root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    path = os.path.join(out, "gptj.gguf")
    ids = tiny.compared_ids()
    logits = gptj_logits(gptj_file(path), ids)
    ids_path = os.path.join(out, "ids.txt")
    reference = os.path.join(out, "gptj.bin")
    with open(ids_path, "w") as file:
        file.write(" ".join(map(str, ids)))
    with open(reference, "wb") as file:
        file.write(struct.pack("<%df" % len(logits), *logits))
    ours = subprocess.run(
        ["cargo", "test", "--release", "--test", "compare", "--", "--ignored", "--nocapture",
         "logits_match"], cwd=root, capture_output=True, text=True,
        env={**os.environ, "SMALLM_COMPARE": " ".join([path, ids_path, reference])})
    print("\n".join(line for line in ours.stdout.splitlines() if "tokens," in line))
    errors = re.findall(r"batch \d+ against the reference: max error ([\d.]+)", ours.stdout)
    if ours.returncode or not errors or max(map(float, errors)) >= 0.01:
        sys.exit("gptj differs from transformers\n" + ours.stderr[-2000:])
    print("gptj matches transformers: max error %.4f" % max(map(float, errors)))


if __name__ == "__main__":
    main()
