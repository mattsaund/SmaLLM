#!/usr/bin/env python3
"""Records what a decision model answers in llama.cpp's server.

It asks about texts, an image, a sound and several of them, and writes the
requests and the answers to a file that `tests/golden.rs` replays. The model
is a tiny one with random weights, whose answers mean nothing, from
`ggml-org-dev/tiny-clef-omni-for-testing-GGUF` on Hugging Face. A prompt has
to fit a batch of the server:

    llama-server -m tiny-clef-omni-for-testing-Q4_0.gguf \\
        --mmproj mmproj-tiny-clef-omni-for-testing-Q8_0.gguf \\
        -c 4096 -b 4096 -ub 4096 --port 18303
    python3 tools/reference/decide.py 18303 > tests/golden/decide.json

Files are named in the requests by their path in `tests/golden`, and sent as
data URLs.
"""

import base64
import json
import os
import sys
import urllib.request

GOLDEN = os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../tests/golden")
PHOTO, SHAPES, SOUND = "see/photo.jpeg", "images/pinterlacedpalette.png", "hear/jfk.wav"
KINDS = {".jpeg": "image/jpeg", ".png": "image/png", ".wav": "audio/wav"}

# Every kind of question, with options that are texts, nothing or JSON.
QUESTIONS = {
    "sky": {"type": "noul", "instructions": "Is there a sky in it?"},
    "told": {
        "type": "noul",
        "instructions": "Does it say what to do?",
        "criteria": {"true": "yes, it does", "false": "no"},
    },
    "kind": {
        "type": "choice",
        "instructions": "What is it?",
        "criteria": {"speech": "someone talks", "animal": None, "house": {"b": 1, "a": [1, "x"]}},
    },
    "size": {
        "type": "score",
        "instructions": {"say": "how large", "and": 2},
        "criteria": ["small", "middling", "large", "huge"],
    },
}
# What the questions are about. A request may ask some of them alone.
CASES = [
    {"state": "The parcel has not come, and it is urgent."},
    {"state": {"b": [1, 2.5, None, True], "a": 'x and y\n\u00e9 \\ "q"', "c": {"z": -1e-7}}},
    {"state": "A photo.", "images": [PHOTO]},
    {"state": "A recording.", "audio": [SOUND]},
    {"state": "Look and listen.", "files": [SOUND, PHOTO], "asked": ["kind", "size"]},
    {
        "state": {
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "See these."},
                        {"type": "input_audio", "input_audio": {"data": SOUND, "format": "wav"}},
                        {"type": "image_url", "image_url": {"url": PHOTO}},
                    ],
                },
                {"role": "user", "content": [{"type": "image_url", "image_url": {"url": SHAPES}}]},
            ]
        },
        "asked": ["sky", "kind"],
    },
]


def filled(value, key=""):
    """A request with the files in place of their paths."""
    if isinstance(value, dict):
        return {name: filled(part, name) for name, part in value.items()}
    if isinstance(value, list):
        return [filled(part, key) for part in value]
    path = os.path.join(GOLDEN, str(value))
    kind = KINDS.get(os.path.splitext(path)[1])
    if not kind or not os.path.isfile(path):
        return value
    with open(path, "rb") as file:
        data = base64.b64encode(file.read()).decode()
    # A sound in a message is the data alone.
    return data if key == "data" else "data:%s;base64,%s" % (kind, data)


def ask(port, case):
    asked = case.get("asked", list(QUESTIONS))
    body = {name: filled(value) for name, value in case.items() if name != "asked"}
    body["questions"] = {name: QUESTIONS[name] for name in asked}
    request = urllib.request.Request(
        f"http://127.0.0.1:{port}/v1/systemone",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(request) as response:
        return json.load(response)


def rounded(value):
    if isinstance(value, dict):
        return {name: rounded(part) for name, part in value.items()}
    if isinstance(value, list):
        return [rounded(part) for part in value]
    return round(value, 5) if isinstance(value, float) else value


def main():
    port = int(sys.argv[1])
    print('{"questions": ' + json.dumps(QUESTIONS) + ',\n"cases": [')
    lines = []
    for case in CASES:
        answer = ask(port, case)
        case = {**case, "tokens": answer["usage"]["input_tokens"]}
        lines.append(json.dumps({**case, "answers": rounded(answer["answers"])}))
    print(",\n".join(lines) + "\n]}")


if __name__ == "__main__":
    main()
