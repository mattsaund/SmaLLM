#!/usr/bin/env python3
"""Compares the speed of SmaLLM, llama.cpp and Ollama on the CPU.

    speed.py --smallm target/release/smallm --llama llama-b12858 -t 8 model.gguf ...

The engines take turns, and the best of all runs counts: a busy or warm
machine only ever makes a run slower. Each reads a prompt and then generates
after it, so a token of every engine sees the same number of tokens before
it. `llama-bench` generates from an empty context unless told otherwise, which
would make it look faster than it is in use.

llama.cpp is measured twice with `--tuned`: as its release is, and with the
threads of OpenMP told to spin and to stay on their cores, the fastest setting
found for it. Its release comes as a folder with `llama-bench` and its
libraries. Ollama is asked over its API, with `--ollama` and the address of a
server that runs on the CPU only, and models are added to it for the test and
removed again.

On a board, `--cpus 6,7` keeps every engine on the CPUs named, and `--cool 62`
starts each run once the first thermal zone is below that temperature.
"""
import argparse
import json
import os
import random
import re
import subprocess
import tempfile
import time
import urllib.request

# The start of Moby-Dick, for prompts that a model goes on from.
PASSAGE = """
Call me Ishmael. Some years ago, never mind how long precisely, having little
or no money in my purse, and nothing particular to interest me on shore, I
thought I would sail about a little and see the watery part of the world. It
is a way I have of driving off the spleen and regulating the circulation.
Whenever I find myself growing grim about the mouth; whenever it is a damp,
drizzly November in my soul; whenever I find myself involuntarily pausing
before coffin warehouses, and bringing up the rear of every funeral I meet;
and especially whenever my hypos get such an upper hand of me, that it
requires a strong moral principle to prevent me from deliberately stepping
into the street, and methodically knocking people's hats off, then, I account
it high time to get to sea as soon as I can. This is my substitute for pistol
and ball. With a philosophical flourish Cato throws himself upon his sword; I
quietly take to the ship. There is nothing surprising in this. If they but
knew it, almost all men in their degree, some time or other, cherish very
nearly the same feelings towards the ocean with me.
""".split()


def wait_until_cool(limit):
    """Waits until the first thermal zone is below `limit` degrees."""
    zone = "/sys/class/thermal/thermal_zone0/temp"
    for _ in range(300):
        with open(zone) as file:
            if int(file.read()) < limit * 1000:
                return
        time.sleep(2)


class Engine:
    """One engine to measure. `run` gives a model's prompt and generation
    speed in tokens per second."""

    def __init__(self, options):
        self.options = options

    def command(self, *parts):
        pinned = ["taskset", "-c", self.options.cpus] if self.options.cpus else []
        return pinned + [str(part) for part in parts]

    def prepare(self, model):
        """Makes a model ready. An error message when the engine refuses."""

    def finish(self, model):
        """Undoes `prepare`."""


class SmaLLM(Engine):
    name = "SmaLLM"

    def run(self, model):
        o = self.options
        # On the CPU, also where there are GPUs.
        command = self.command(
            o.smallm, "bench", model, "--device", "cpu", "-p", o.prompt, "-n", o.tokens,
            "-r", 1, "-t", o.threads, "--threads-batch", o.threads_batch or o.threads,
        )
        out = subprocess.run(command, capture_output=True, text=True, check=True).stdout
        speed = lambda what: float(re.search(what + r"\s+([\d.]+) tokens/s", out)[1])
        return speed("prompt"), speed("generate")


class LlamaCpp(Engine):
    name = "llama.cpp"
    extra = {}

    def run(self, model):
        o = self.options
        env = dict(os.environ, LD_LIBRARY_PATH=o.llama, **self.extra)
        base = self.command(
            os.path.join(o.llama, "llama-bench"), "-m", model, "-t", o.threads, "-r", 1,
            "-ngl", 0, "-o", "json",
        )

        def speed(*parts):
            command = base + [str(part) for part in parts]
            out = subprocess.run(command, capture_output=True, text=True, check=True, env=env)
            return max(s for row in json.loads(out.stdout) for s in row["samples_ts"])

        prompt = speed("-p", o.prompt, "-n", 0)
        return prompt, speed("-p", 0, "-n", o.tokens, "-d", o.prompt)


class LlamaCppTuned(LlamaCpp):
    name = "llama.cpp, tuned"
    extra = {"OMP_WAIT_POLICY": "active", "OMP_PROC_BIND": "true", "OMP_PLACES": "cores"}


class Ollama(Engine):
    name = "Ollama"

    def __init__(self, options):
        super().__init__(options)
        self.random = random.Random(4)
        self.words = {}

    def call(self, path, body, method="POST"):
        request = urllib.request.Request(
            "http://%s%s" % (self.options.ollama, path), json.dumps(body).encode(),
            {"content-type": "application/json"}, method=method,
        )
        with urllib.request.urlopen(request, timeout=1200) as answer:
            text = answer.read()
        return json.loads(text) if text else None

    def label(self, model):
        return "speed-" + re.sub(r"[^a-z0-9]+", "-", os.path.basename(model).lower())

    def prepare(self, model):
        with tempfile.NamedTemporaryFile("w", suffix=".Modelfile") as file:
            file.write("FROM %s\n" % os.path.abspath(model))
            file.flush()
            made = subprocess.run(
                [self.options.ollama_program, "create", self.label(model), "-f", file.name],
                capture_output=True, text=True, env=dict(os.environ, OLLAMA_HOST=self.options.ollama),
            )
        if made.returncode:
            return (made.stderr or made.stdout).strip().splitlines()[-1]
        # A model it cannot run is only refused when it is asked something.
        try:
            self.run(model)
        except Exception as error:
            body = error.read().decode()[:200] if hasattr(error, "read") else ""
            self.finish(model)
            return "%s %s" % (error, body)

    def run(self, model):
        o, label = self.options, self.label(model)
        for _ in range(8):
            # Each prompt begins at another place, so none is remembered.
            count, start = self.words.get(model, o.prompt), self.random.randrange(len(PASSAGE))
            prompt = " ".join(PASSAGE[(start + i) % len(PASSAGE)] for i in range(count))
            answer = self.call("/api/generate", {
                "model": label, "prompt": prompt, "raw": True, "stream": False, "options": {
                    "num_thread": o.threads, "num_gpu": 0, "num_ctx": 4096,
                    "num_predict": o.tokens, "temperature": 0.8,
                    "seed": self.random.randrange(1 << 30)}})
            read, made = answer["prompt_eval_count"], answer["eval_count"]
            # The words make about as many tokens. Come closer, and try again
            # when the answer ended early.
            if abs(read - o.prompt) > o.prompt * 0.04:
                self.words[model] = max(1, round(count * o.prompt / read))
            elif made >= o.tokens * 3 // 4:
                break
        else:
            raise ValueError("answers end early")
        self.call("/api/generate", {"model": label, "keep_alive": 0})
        return (read * 1e9 / answer["prompt_eval_duration"],
                made * 1e9 / answer["eval_duration"])

    def finish(self, model):
        self.call("/api/delete", {"model": self.label(model)}, "DELETE")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--smallm", help="the smallm program")
    parser.add_argument("--llama", help="the folder of a llama.cpp release")
    parser.add_argument("--tuned", action="store_true", help="measure llama.cpp tuned as well")
    parser.add_argument("--ollama", help="address of an Ollama server, such as 127.0.0.1:11434")
    parser.add_argument("--ollama-program", default="ollama")
    parser.add_argument("-t", "--threads", type=int, default=4)
    parser.add_argument("--threads-batch", type=int, help="SmaLLM's threads for prompts")
    parser.add_argument("-p", "--prompt", type=int, default=256)
    parser.add_argument("-n", "--tokens", type=int, default=64)
    parser.add_argument("-r", "--rounds", type=int, default=3)
    parser.add_argument("--cpus", help="keep the engines on these CPUs")
    parser.add_argument("--cool", type=int, help="start each run below this temperature")
    parser.add_argument("models", nargs="+")
    options = parser.parse_args()

    engines = []
    if options.smallm:
        engines.append(SmaLLM(options))
    if options.llama:
        engines.append(LlamaCpp(options))
        if options.tuned:
            engines.append(LlamaCppTuned(options))
    if options.ollama:
        engines.append(Ollama(options))

    print("prompt %d, generated %d, threads %d, best of %d. Tokens per second, prompt / generation."
          % (options.prompt, options.tokens, options.threads, options.rounds))
    print("| Model | " + " | ".join(engine.name for engine in engines) + " |")
    print("|---|" + "---|" * len(engines), flush=True)
    for model in options.models:
        best, notes = {}, {}
        for engine in engines:
            notes[engine] = engine.prepare(model)
            best[engine] = (0.0, 0.0)
        for turn in range(options.rounds):
            first = turn % len(engines)
            for engine in engines[first:] + engines[:first]:
                if notes[engine]:
                    continue
                if options.cool:
                    wait_until_cool(options.cool)
                try:
                    best[engine] = tuple(map(max, best[engine], engine.run(model)))
                except Exception as error:
                    notes[engine] = str(error)[:200]
        cells = [notes[e] or "%.4g / %.3g" % best[e] for e in engines]
        print("| %s | %s |" % (os.path.basename(model)[:-5], " | ".join(cells)), flush=True)
        for engine in engines:
            if not notes[engine]:
                engine.finish(model)


if __name__ == "__main__":
    main()
