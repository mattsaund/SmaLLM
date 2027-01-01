#!/usr/bin/env python3
"""Records the embeddings and the scores of models in llama.cpp's server.

It gives each model the same few texts and writes what comes out to a file that
`tests/golden.rs` replays. Of each vector the file has the first numbers. A
mistake anywhere in a model changes them all. The script starts a server for each
model:

    python3 tools/reference/embed.py path/to/llama-server path/to/models \\
        > tests/golden/embed.json

The server should compute on a graphics card. llama.cpp rounds what goes into a
product to 8 bits on a CPU, and the numbers are to be those of the model.
"""

import json
import os
import subprocess
import sys
import time
import urllib.error
import urllib.request

PORT = 18304
# How many numbers of a vector are kept.
KEPT = 24

# Those that make vectors, and those that say how well a document answers.
EMBED = [
    "bge-small-en-v1.5-f16",
    "bge-small-en-v1.5-q8_0",
    "nomic-embed-text-v1.5.Q8_0",
    "jina-embeddings-v2-base-en-Q8_0",
    "jina-embeddings-v3-Q8_0",
    "bge-m3-Q8_0",
    "Qwen3-Embedding-0.6B-Q8_0",
    "embeddinggemma-300M-Q8_0",
    "embeddinggemma-2-Q8_0",
]
RERANK = [
    "jina-reranker-v1-tiny-en-FP16",
    "bge-reranker-v2-m3-Q8_0",
    "qwen3-reranker-0.6b-q8_0",
]

# A word, a few words, other scripts, and a text that is longer than the windows and the
# blocks that models are computed in.
TEXTS = [
    "rain",
    "The engine is hot, and the crew waits for it to cool down.",
    "Wie wird das Wetter in Zürich? 東京では雪が降っています。 42 °C are 107.6 °F.",
    " ".join(
        f"On day {day} the crew walked {7 * day % 31} miles along the coast, past {place}, "
        f"and wrote down what they saw: {seen}."
        for day, (place, seen) in enumerate(
            [
                ("the old lighthouse", "two seals asleep on a flat rock"),
                ("a village of nine houses", "nets that hung between poles to dry"),
                ("the mouth of a river", "brown water that ran far out into the blue"),
                ("a cliff full of nests", "more birds than anyone could count"),
                ("a wreck half under sand", "a mast, a rusty winch and the letters of a name"),
                ("fields of short grass", "sheep that did not look up"),
                ("a harbor behind a wall", "three boats, one of them painted green"),
                ("the last trees", "bent trunks that all leaned away from the sea"),
                ("a salt marsh", "a heron that stood on one leg the whole afternoon"),
                ("the cape", "nothing but water, and a cloud like an anvil"),
            ],
            1,
        )
    ),
]
QUERY = "How long does the engine take to cool down?"
DOCUMENTS = [
    "After a full run the engine needs about forty minutes to cool down.",
    "The crew painted the engine room green.",
    "Bananas are rich in potassium.",
    TEXTS[3],
]


def post(path, body):
    """The answer of the server to a request."""
    request = urllib.request.Request(
        f"http://127.0.0.1:{PORT}{path}", json.dumps(body).encode(), {"Content-Type": "application/json"}
    )
    with urllib.request.urlopen(request, timeout=120) as response:
        return json.load(response)


def serve(server, model, ranks):
    """Starts a server and waits until it has loaded the model."""
    log = open(os.devnull, "w")
    options = ["--reranking"] if ranks else ["--embedding"]
    command = [server, "-m", model, "-c", "2048", "-b", "2048", "-ub", "2048", "-np", "1", "-ngl", "999"]
    process = subprocess.Popen(command + options + ["--port", str(PORT)], stdout=log, stderr=log)
    for _ in range(600):
        if process.poll() is not None:
            sys.exit(f"the server ended with {process.returncode} for {model}")
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{PORT}/health", timeout=5):
                return process
        except (urllib.error.URLError, OSError):
            time.sleep(0.1)
    process.kill()
    sys.exit(f"no answer from the server for {model}")


def main():
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    server, folder = sys.argv[1:]
    vectors, scores = {}, {}
    for name in EMBED + RERANK:
        process = serve(server, os.path.join(folder, f"{name}.gguf"), name in RERANK)
        try:
            if name in RERANK:
                answer = post("/v1/rerank", {"query": QUERY, "documents": DOCUMENTS})
                results = sorted(answer["results"], key=lambda result: result["index"])
                scores[name] = [round(result["relevance_score"], 4) for result in results]
            else:
                answer = post("/v1/embeddings", {"input": TEXTS})
                data = sorted(answer["data"], key=lambda item: item["index"])
                vectors[name] = [[round(value, 5) for value in item["embedding"][:KEPT]] for item in data]
        finally:
            process.terminate()
            process.wait()
        print(name, file=sys.stderr)
    # A line for each text and each vector.
    line = lambda value: json.dumps(value, ensure_ascii=False)
    lines = lambda values: "[\n" + ",\n".join(map(line, values)) + "\n]"
    models = ",\n".join(f"{line(name)}: {lines(own)}" for name, own in vectors.items())
    ranks = ",\n".join(f"{line(name)}: {line(own)}" for name, own in scores.items())
    print(f'{{"texts": {lines(TEXTS)},\n"vectors": {{\n{models}\n}},')
    print(f'"query": {line(QUERY)},\n"documents": {lines(DOCUMENTS)},\n"scores": {{\n{ranks}\n}}}}')


if __name__ == "__main__":
    main()
