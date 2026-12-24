#!/usr/bin/env python3
"""Records how likely each token is after llama.cpp's sampling steps.

llama.cpp's server reports the odds that a token is drawn with when a request
sets `post_sampling_probs`. This asks it for the first token after a few
prompts, with settings that take every step alone and several together, and
writes the most likely tokens to a file that `tests/golden.rs` replays:

    llama-server -m stories260K.gguf -c 2048 --port 18302
    python3 tools/reference/sampling.py 18302 > tests/golden/sampling.json

`stories260K` has 32-bit floats and 512 tokens, so the engines agree on its
logits to a few digits, and what differs comes from the steps.
"""

import json
import sys
import urllib.request

STORY = (
    "Once upon a time, there was a little girl named Lily. She loved to play in the park with "
    "her friends. One day, she saw a big dog. The dog was very big and very sad. Lily said, "
    '"Hello, big dog. Why are you sad?" The dog said, "I am sad because I lost my ball." They '
    "looked and looked. They looked in the park. They looked in the park again."
)
# Where the model is undecided. What is long repeats itself, which the
# penalties and DRY look for.
PROMPTS = [STORY[:length] for length in (37, 110, 183, 235, 328)]

# Every step off, so that those set after it act alone.
OFF = {"top_k": 0, "top_p": 1.0, "min_p": 0.0, "temperature": 1.0}
# How editors ask for what fills a gap.
GAP = {"samplers": ["top_k", "top_p", "infill"], "top_k": 40, "top_p": 0.99}
END = 2

SETTINGS = [
    {},
    {"temperature": 0.3},
    {"temperature": 1.7},
    {"temperature": 0},
    OFF,
    {**OFF, "top_k": 5},
    {**OFF, "top_k": 1},
    {**OFF, "top_p": 0.5},
    {**OFF, "top_p": 0.9},
    {**OFF, "top_p": 0.0},
    {**OFF, "min_p": 0.1},
    {**OFF, "min_p": 0.4},
    {**OFF, "typical_p": 0.3},
    {**OFF, "typical_p": 0.7},
    {**OFF, "typical_p": 0.95},
    {**OFF, "top_n_sigma": 1.0},
    {**OFF, "top_n_sigma": 2.5},
    {**OFF, "xtc_probability": 1.0, "xtc_threshold": 0.05},
    {**OFF, "xtc_probability": 1.0, "xtc_threshold": 0.2},
    {"dynatemp_range": 0.5},
    {**OFF, "dynatemp_range": 0.7, "dynatemp_exponent": 2.0},
    {"temperature": 0.3, "dynatemp_range": 0.6},
    {"repeat_penalty": 1.3},
    {"repeat_penalty": 1.2, "repeat_last_n": 4096},
    {"repeat_penalty": 1.5, "repeat_last_n": 8},
    {"repeat_penalty": 1.5, "repeat_last_n": 0},
    {"frequency_penalty": 0.5},
    {"presence_penalty": 0.7, "repeat_last_n": 20},
    {"repeat_penalty": 1.1, "frequency_penalty": 0.2, "presence_penalty": 0.3},
    {"dry_multiplier": 0.8, "dry_allowed_length": 1, "dry_penalty_last_n": 4096},
    {"dry_multiplier": 0.5, "dry_base": 1.5, "dry_penalty_last_n": 40},
    {
        "dry_multiplier": 0.8,
        "dry_allowed_length": 1,
        "dry_sequence_breakers": ["the"],
        "dry_penalty_last_n": 4096,
    },
    {"mirostat": 1},
    {"mirostat": 2},
    {"mirostat": 1, "mirostat_tau": 2.0},
    {"mirostat": 2, "mirostat_tau": 2.0},
    {"mirostat": 2, "mirostat_tau": 3.0, "temperature": 1.5},
    {"logit_bias": [[411, 5.0], [261, -100.0]]},
    {**OFF, "logit_bias": [[411, False]]},
    {"adaptive_target": 0.3},
    {"samplers": ["top_p", "temperature", "min_p", "top_k"], "top_p": 0.8},
    {"samplers": ["temperature", "top_p"], "temperature": 0.5, "top_p": 0.9},
    {"samplers": ["top_k", "top_n_sigma"], "top_n_sigma": 1.0},
    {"samplers": ["top_k"], "temperature": 0.2},
    GAP,
    {**GAP, "top_p": 0.5},
    *({**GAP, "logit_bias": [[END, bias]]} for bias in (6.0, 9.0, 10.0, 12.0, 20.0)),
    {"samplers": ["top_k", "temperature", "infill"], "temperature": 0.4},
    {"samplers": ["top_k", "temperature", "infill"], "temperature": 1.8},
    {"samplers": ["top_k", "infill", "temperature"], "temperature": 0.4},
    {"samplers": ["top_k", "infill", "temperature"], "temperature": 0},
]


def odds(port, prompt, settings):
    """The tokens with a chance of at least one in 500, the 12 best at most."""
    body = {"prompt": prompt, "n_predict": 1, "n_probs": 512, "post_sampling_probs": True}
    request = urllib.request.Request(
        f"http://127.0.0.1:{port}/completion",
        data=json.dumps({**body, "cache_prompt": False, **settings}).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(request) as response:
        answer = json.load(response)
    tops = answer["completion_probabilities"][0]["top_probs"][:12]
    return [[top["id"], round(top["prob"], 5)] for top in tops if top["prob"] >= 0.002]


def main():
    port = int(sys.argv[1])
    print('{"prompts": ' + json.dumps(PROMPTS) + ',\n"cases": [')
    lines = []
    for settings in SETTINGS:
        found = [odds(port, prompt, settings) for prompt in PROMPTS]
        case = {"settings": settings, "odds": found}
        lines.append(json.dumps(case, separators=(",", ":")))
    print(",\n".join(lines) + "\n]}")


if __name__ == "__main__":
    main()
