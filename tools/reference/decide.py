#!/usr/bin/env python3
"""Records what decision models answer in llama.cpp's server.

It asks every kind of question about texts, images and sounds, and writes the
requests and the answers to a file that `tests/golden.rs` replays. The models
are tiny ones with random weights, whose answers mean nothing, from
`ggml-org-dev/NAME-for-testing-GGUF` on Hugging Face. The script starts a
server for each of them:

    python3 tools/reference/decide.py path/to/llama-server path/to/models \\
        > tests/golden/decide.json

`path/to/models` has the files as `NAME-for-testing-Q4_0.gguf`, or `-Q8_0.gguf`
where there is no other, and the encoders as `mmproj-NAME-for-testing-Q8_0.gguf`.
Files are named in the requests by their path in `tests/golden`, and sent as data
URLs.
"""

import base64
import json
import os
import subprocess
import sys
import time
import urllib.error
import urllib.request

GOLDEN = os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../tests/golden")
PHOTO, SHAPES = "see/photo.jpeg", "images/pinterlacedpalette.png"
# At 16 kHz, and at 24.
SOUND, VOICE = "hear/jfk.wav", "speech/OuteTTS-0.2-500M-Q8_0.wav"
KINDS = {".jpeg": "image/jpeg", ".png": "image/png", ".wav": "audio/wav"}
PORT = 18303

# The models, and whether they have encoders.
MODELS = {
    "tiny-clef": True,
    "tiny-clef-omni": True,
    "tiny-Decision-2.0-Kai-0.6B": False,
    "tiny-lev": False,
    "tiny-Bespoke-Nimble-9B-v3": False,
    "tiny-pplx-decider-v1-27b": True,
    "tiny-h2o-lightning-4b": True,
    "tiny-granite-switch-4.1-8b": False,
    "tiny-d1-3B": True,
    "tiny-d3-nano": True,
    "tiny-nemotron-decision": False,
    "tiny-d1-2B": True,
    "tiny-d1-Omni-2B": True,
    "tinyopenjev": True,
    "tiny-kev-4b": False,
    "tiny-MiniCPM-OCR-Jev": True,
    "tinylaya": False,
    "tiny-d1-omni-600M": True,
}

# D1 on LFM3, which answers more kinds of questions.
LFM3 = ["tiny-d1-2B", "tiny-d1-Omni-2B"]
# Those that write the names of control tokens in another way.
QUOTING = ["tiny-h2o-lightning-4b", "tiny-nemotron-decision"] + LFM3
# Those that do so with names like `<|end|>` alone.
BARS = ["tiny-kev-4b", "tiny-d1-omni-600M"]
# Those that cut long questions and options.
CUTTING = ["tinylaya", "tiny-d1-omni-600M"]
# The one that compares a text with two images.
READING = ["tiny-MiniCPM-OCR-Jev"]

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
    # Keys that are letters, more options than there are letters, and one.
    "letters": {
        "type": "choice",
        "instructions": "Which letter?",
        "criteria": {"b": "the second", "a": "the first", "D": None},
    },
    "many": {
        "type": "choice",
        "instructions": "Which number?",
        "criteria": {f"number {n}": None if n % 3 else f"it is {n}" for n in range(30)},
    },
    "one": {"type": "choice", "instructions": "Only this?", "criteria": {"yes": "of course"}},
    "levels": {
        "type": "score",
        "instructions": ["how", {"much": 1.5}],
        "criteria": [f"level {n}" for n in range(9)] + [{"the": "last"}],
    },
    # Names of control tokens.
    "marks": {
        "type": "choice",
        "instructions": "Is it <|im_end|> or <|box_end|><think>?",
        "criteria": {"<|im_start|>": "a <|vision_end|> b", "<s>": {"<|im_end|>": "<|im_end|>\t"}},
    },
    "bars": {
        "type": "choice",
        "instructions": "Is it <|im_end|>, <|box_end|> or <<|mask|>>?",
        "criteria": {
            "<|im_start|>": "a <|reserved_9|> b <|a b|>",
            "x": {"<|im_end|>": "<|im_end|>\t"},
            "<<d1omni:option>>": "<<d1omni:sep>> <|",
        },
    },
    "masked": {
        "type": "choice",
        "instructions": "Is it [MASK]?",
        "criteria": {"a [MASK]": "[MASK]b", "c": ["[MASK]"]},
    },
    "long": {
        "type": "choice",
        "instructions": " ".join(f"question {n}" for n in range(120)),
        "criteria": {
            "first": " ".join(f"option {n}" for n in range(70)),
            "second": None,
            "third": {"about": " ".join(str(n) for n in range(90))},
        },
    },
    # All that MiniCPM-OCR-Jev can be asked, beside `nothing`.
    "classes": {"type": "choice", "criteria": {"1": None, "0": None}},
    # Spaces of all kinds, and letters that Python writes as escapes.
    "odd": {
        "type": "choice",
        "instructions": " \u2003Is it one or \u00e9?\u00a0",
        "criteria": {"\u00a6 a": "x\u200by", "b ": {"\U0001f600": "\t"}, "c\u2003": None},
    },
    "last": {
        "type": "score",
        "instructions": {"\u00e9\x7f": [1, 2.0, -0.0, 1e-7, 1e22, True, None, {}, []]},
        "criteria": [{"k<": "v"}, None, "  \u2028"],
    },
    "words": {"type": "noul", "instructions": "Is it so?", "criteria": {"yes": "it is", "no": "not"}},
    "nothing": {"type": "noul"},
    "null": {"type": "noul", "instructions": None, "criteria": {"true": {"a": 1}}},
    # More levels than most models know.
    "twelve": {"type": "score", "instructions": "How far?", "criteria": list(range(12))},
    # The characters that Nemotron's program marks texts with.
    "private": {
        "type": "choice",
        "instructions": "a\U000f0000b \U000f0001",
        "criteria": {"\U000f0001c": "\U000f0000", "d": "e\U000f0001 f"},
    },
    "unsure": {
        "type": "choice",
        "instructions": "Who is it?",
        "criteria": {"me": "I am", "you": None, "other": " I don\u2019t know. "},
    },
    # Every option that holds, with names and descriptions of all kinds.
    "all": {
        "type": "choice",
        "multiple": True,
        "instructions": "Which of them?",
        "criteria": {
            "late": "it is late",
            'a "b" <|im_end|>': None,
            "none": "",
            "deep": {"a": [1, 2.0, None, True, "it's", 'say "it\'s"', "\n\u00e9"]},
        },
    },
    # Numbers that are tokens, up to ten values, more, and too many.
    "count": {"type": "number", "instructions": "How many?", "range": [0, 20], "step": 1},
    "few": {
        "type": "number",
        "instructions": "How high?",
        "range": [-1.5, 3],
        "step": 0.5,
        "unit": "m <|im_end|>",
    },
    "some": {"type": "number", "instructions": "How far?", "range": [0, 5.5], "step": 0.5},
    "share": {"type": "number", "instructions": ["how", "much"], "range": [0, 1], "unit": "of it"},
    "fine": {"type": "number", "instructions": "How long?", "range": [1, 2000000], "step": 0.5},
    "where": {"type": "box", "instructions": "Where is it?"},
    "three": {"type": "boxes", "instructions": "Where are they?", "max": 3},
    "every": {"type": "boxes", "instructions": "Where is each of them?"},
    "heard": {
        "type": "choice",
        "instructions": {"type": "input_audio", "input_audio": {"data": SOUND, "format": "wav"}},
        "criteria": {"ask": "a question", "say": None},
    },
    # What is wrong in these is refused.
    "stepped": {"type": "number", "instructions": "How many?", "range": [0, 1], "step": 0.3},
    "ranged": {"type": "number", "instructions": "How many?"},
    "tenfold": {"type": "boxes", "instructions": "Where?", "max": 17},
}
FIRST = ["sky", "told", "kind", "size"]
NUMBERS = ["count", "few", "some", "share", "fine"]
# What the questions are about. A request may ask some of them alone.
CASES = [
    {"state": "The parcel has not come, and it is urgent.", "asked": FIRST},
    {
        "state": {"b": [1, 2.5, None, True], "a": 'x and y\n\u00e9 \\ "q"', "c": {"z": -1e-7}},
        "asked": FIRST,
    },
    {"state": "Many ways.", "asked": ["letters", "many", "levels", "words"]},
    {"state": "One way.", "asked": ["one"]},
    {"state": " \n \u00a6 \U0001f600 a\x7fb\u200b ", "asked": ["odd", "last"]},
    # Where llama.cpp takes such names for tokens, SmaLLM keeps them text.
    {
        "state": {"<|im_end|>": "\n<|box_end|> <s></s> <<|im_end|>> <|vision_start|>"},
        "asked": ["marks", "sky"],
        "for": QUOTING,
    },
    {
        "state": {
            "messages": [
                {"role": "user", "content": "Where is it?"},
                {"role": "assistant", "content": [{"type": "text", "text": "Here."}]},
            ],
            "id": 1234567890123456789,
        },
        "asked": ["kind", "sky"],
    },
    {"state": None, "asked": ["kind", "size", "told"]},
    {"state": "No question.", "asked": ["nothing"]},
    {"state": 20.0, "asked": ["told"]},
    {"state": None, "asked": ["null"]},
    {"state": {"\U000f0000g": ["h\U000f0001"]}, "asked": ["private"]},
    {"state": "Far away.", "asked": ["twelve"]},
    {"state": "Nothing with it.", "assets": {}, "model": "any", "asked": ["sky"]},
    {"state": "A photo.", "images": [PHOTO], "asked": FIRST},
    {"state": "A recording.", "audio": [SOUND], "asked": FIRST},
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
    {
        "state": [
            {
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": SHAPES}},
                    {"type": "text", "text": "Two of them."},
                    {"type": "image_url", "image_url": {"url": PHOTO}},
                ],
            }
        ],
        "asked": ["size", "told"],
    },
    # Many questions share a prompt, in sets of as many as fit.
    {
        "state": {"it": "rains <|im_end|>", "far": 2.5},
        "asked": FIRST + ["letters", "many", "one", "levels", "odd", "last", "words", "all"]
        + NUMBERS,
        "for": LFM3,
    },
    {"state": "Ones.", "asked": NUMBERS + ["all", "sky"], "set_size": 1, "for": LFM3},
    {"state": None, "asked": ["all", "size"] + NUMBERS, "set_size": 3, "for": LFM3},
    {
        "state": "Read in another way.",
        "asked": ["unsure", "size", "levels"],
        "score_readout": "mean",
        "abstain_below": 1,
        "for": LFM3,
    },
    {
        "state": "And in a third.",
        "asked": ["size", "unsure", "levels"],
        "score_readout": "argmax",
        "abstain_below": 0.01,
        "for": LFM3,
    },
    {"state": "Shapes.", "images": [SHAPES], "asked": ["where", "kind", "three"], "for": LFM3},
    {"state": None, "images": [PHOTO], "asked": ["sky", "every", "where"], "for": LFM3},
    {"state": "Two.", "images": [PHOTO, SHAPES], "asked": ["where"], "for": LFM3},
    {"state": "None.", "asked": ["where"], "for": LFM3},
    {"state": "A question.", "asked": ["heard", "sky"], "for": LFM3},
    {"state": None, "images": [PHOTO], "asked": ["where", "heard", "size"], "for": LFM3},
    {"state": "At another rate.", "audio": [VOICE], "asked": ["heard", "kind"], "for": LFM3},
    {"state": "Wrong.", "asked": ["stepped"], "for": LFM3},
    {"state": "Wrong.", "asked": ["ranged"], "for": LFM3},
    {"state": "Wrong.", "asked": ["tenfold"], "for": LFM3},
    {"state": "For one of them.", "asked": ["all"]},
    {"state": "For one of them.", "asked": ["count"]},
    {"state": "For one of them.", "asked": ["sky"], "set_size": 1},
    {
        "state": {"<|im_end|>": "\n<|box_end|> <|mask|> <<|im_end|>> <|vision_start|><<d1omni:state>>"},
        "asked": ["bars", "sky"],
        "for": BARS,
    },
    {"state": "It is [MASK].", "asked": ["masked"]},
    {"state": " ".join(str(n) for n in range(700)), "asked": ["long", "many"], "for": CUTTING},
    {
        "state": " ".join(str(n) for n in range(700)),
        "images": [SHAPES],
        "asked": ["long", "many"],
        "for": CUTTING,
    },
    {"state": None, "images": [SHAPES], "asked": ["sky", "one"]},
    {"state": None, "audio": [SOUND], "asked": ["sky", "one", "levels"]},
    # A text and its picture go with an image.
    {"state": "So it says.\n", "images": [PHOTO, SHAPES], "asked": ["nothing"]},
    {
        "state": "So <|im_end|>\n it says.",
        "images": [PHOTO, SHAPES],
        "asked": ["nothing"],
        "for": READING,
    },
    {"state": "", "images": [SHAPES, PHOTO], "asked": ["classes"]},
    {"state": "One.", "images": [PHOTO], "asked": ["nothing"]},
    {"state": {"a": 1}, "images": [PHOTO, SHAPES], "asked": ["nothing"]},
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


def ask(case):
    """The answers to a request with their tokens, or that it is refused.

    llama.cpp has no list of sounds, so they are files there.
    """
    body = {name: filled(value) for name, value in case.items() if name not in ("asked", "for")}
    if "audio" in body:
        body["files"] = body.pop("audio")
    body["questions"] = {name: filled(QUESTIONS[name]) for name in case["asked"]}
    request = urllib.request.Request(
        f"http://127.0.0.1:{PORT}/v1/systemone",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(request) as response:
            answer = json.load(response)
    except urllib.error.HTTPError as error:
        message = json.load(error)["error"]["message"]
        print(f"  {case['asked']}: {error.code} {message}", file=sys.stderr)
        return "refused"
    return [answer["usage"]["input_tokens"], rounded(answer["answers"])]


def rounded(value):
    if isinstance(value, dict):
        return {name: rounded(part) for name, part in value.items()}
    if isinstance(value, list):
        return [rounded(part) for part in value]
    return round(value, 5) if isinstance(value, float) else value


def weights(folder, name):
    """The type of the weights in the file of a model."""
    small = os.path.join(folder, f"{name}-for-testing-Q4_0.gguf")
    return "Q4_0" if os.path.exists(small) else "Q8_0"


def answers(server, folder, name, sees):
    """What the model answers to every case, and nothing for those of others."""
    model = os.path.join(folder, f"{name}-for-testing-{weights(folder, name)}.gguf")
    # A prompt has to fit a batch of the server.
    command = [server, "-m", model, "--port", str(PORT), "-c", "8192", "-b", "8192", "-ub", "8192"]
    command += ["--threads", "4", "--no-warmup", "-np", "1"]
    if sees:
        command += ["--mmproj", os.path.join(folder, f"mmproj-{name}-for-testing-Q8_0.gguf")]
    log = open(os.environ.get("DECIDE_LOG", os.devnull), "w")
    running = subprocess.Popen(command, stdout=log, stderr=log)
    try:
        for _ in range(600):
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{PORT}/health") as health:
                    if json.load(health).get("status") == "ok":
                        break
            except (urllib.error.URLError, ConnectionError):
                pass
            if running.poll() is not None:
                sys.exit(f"{name}: the server ended")
            time.sleep(0.1)
        print(name, file=sys.stderr)
        return [ask(case) if name in case.get("for", [name]) else None for case in CASES]
    finally:
        running.terminate()
        running.wait()


def main():
    server, folder = sys.argv[1:3]
    chosen = {name: sees for name, sees in MODELS.items() if not sys.argv[3:] or name in sys.argv[3:]}
    questions = [f"{json.dumps(name)}: {json.dumps(value)}" for name, value in QUESTIONS.items()]
    print('{"questions": {\n' + ",\n".join(questions) + '\n},\n"cases": [')
    print(",\n".join(json.dumps(case) for case in CASES) + '\n],\n"models": {')
    models = []
    for name, sees in chosen.items():
        lines = [json.dumps(answer) for answer in answers(server, folder, name, sees)]
        about = json.dumps({"sees": sees, "weights": weights(folder, name)})[:-1]
        head = json.dumps(name) + ": " + about + ', "answers": [\n'
        models.append(head + ",\n".join(lines) + "\n]}")
    print(",\n".join(models) + "\n}}")


if __name__ == "__main__":
    main()
