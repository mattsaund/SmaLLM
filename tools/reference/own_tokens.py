#!/usr/bin/env python3
"""Writes the token lines of a golden file with the model's own tokenizer.

    own_tokens.py GOLDEN TOKENIZER_JSON

GOLDEN is a file of tests/golden, and TOKENIZER_JSON the `tokenizer.json` of
the repository that the model comes from. This is for the models that
llama.cpp gives other tokens than they were trained with, which README.md
lists. Run it after golden.sh, which writes llama.cpp's. It needs Hugging
Face's `tokenizers`.
"""

import pathlib
import sys

from tokenizers import Tokenizer


def main():
    golden, source = map(pathlib.Path, sys.argv[1:3])
    with open(golden.parent / "texts" / "mixed.txt", encoding="utf-8", newline="") as file:
        text = file.read()
    tokenizer = Tokenizer.from_file(str(source))
    lines = golden.read_text(encoding="utf-8").splitlines()
    for index, line in enumerate(lines):
        for kind in ("plain", "special"):
            start = f"tokens {kind} "
            if not line.startswith(start):
                continue
            # Control tokens stay text in the first, and are read in the second.
            tokenizer.encode_special_tokens = kind == "plain"
            before = line[len(start):].split()
            ids = [str(token) for token in tokenizer.encode(text).ids]
            # A mark for the beginning is a setting of the model's file.
            if before[:2] != ids[:2] and before[1:3] == ids[:2]:
                ids.insert(0, before[0])
            if ids != before:
                print(f"{golden.name}: other {kind} tokens")
            lines[index] = start + " ".join(ids)
    golden.write_text("\n".join(lines) + "\n", encoding="utf-8")


main()
