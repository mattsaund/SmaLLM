#!/usr/bin/env python3
"""Renders chat templates with Python's jinja2, set up as Hugging Face does.

    python3 tools/reference/jinja.py TEMPLATES OUT.json

TEMPLATES is a folder of .jinja files, such as llama.cpp's models/templates.
Each is run on a few conversations. OUT.json holds the variables and what came
out, for the test `compare_with_jinja2` in src/jinja/tests.rs.
"""

import datetime
import glob
import json
import os
import sys

import jinja2
from jinja2 import nodes
from jinja2.ext import Extension
from jinja2.sandbox import ImmutableSandboxedEnvironment


class Generation(Extension):
    """Hugging Face's generation tag, which marks text and changes nothing."""

    tags = {"generation"}

    def parse(self, parser):
        line = next(parser.stream).lineno
        body = parser.parse_statements(["name:endgeneration"], drop_needle=True)
        call = self.call_method("_render")
        return nodes.CallBlock(call, [], [], body).set_lineno(line)

    def _render(self, caller):
        return caller()


def raise_exception(message):
    raise jinja2.exceptions.TemplateError(message)


def tojson(x, ensure_ascii=False, indent=None, separators=None, sort_keys=False):
    return json.dumps(
        x,
        ensure_ascii=ensure_ascii,
        indent=indent,
        separators=separators,
        sort_keys=sort_keys,
    )


env = ImmutableSandboxedEnvironment(
    trim_blocks=True,
    lstrip_blocks=True,
    extensions=[Generation, jinja2.ext.loopcontrols],
)
env.filters["tojson"] = tojson
env.globals["raise_exception"] = raise_exception
env.globals["strftime_now"] = lambda form: datetime.datetime.now().strftime(form)


def function(name, description, properties, required):
    parameters = {"type": "object", "properties": properties, "required": required}
    body = {"name": name, "description": description, "parameters": parameters}
    return {"type": "function", "function": body}


TOOLS = [
    function(
        "get_weather",
        "Get the weather",
        {
            "city": {"type": "string", "description": "The city"},
            "days": {"type": "integer", "default": 3},
            "unit": {"type": "string", "enum": ["c", "f"]},
        },
        ["city"],
    ),
    function(
        "search",
        'Search "things" <here>',
        {
            "q": {"type": "string"},
            "opts": {"type": "object", "properties": {"n": {"type": "number"}}},
            "tags": {"type": "array", "items": {"type": "string"}},
        },
        ["q"],
    ),
]


def user(text):
    return {"role": "user", "content": text}


def answer(text, **more):
    return {"role": "assistant", "content": text, **more}


def call(name, arguments, number=1):
    body = {"name": name, "arguments": arguments}
    return {"id": f"call0000{number}", "type": "function", "function": body}


def result(number=1):
    return {
        "role": "tool",
        "tool_call_id": f"call0000{number}",
        "name": "get_weather",
        "content": '{"temp": 21}',
    }


WEATHER = {"city": "Oslo", "days": 2}
ASKED = user("Weather in Oslo?")
CASES = [
    {"messages": [user("Hello")]},
    {
        "messages": [
            {"role": "system", "content": "Be brief. "},
            user(" Hi there\n"),
            answer("Hello!"),
            user('What\'s "up"?'),
        ]
    },
    {"messages": [user("a"), answer("b\n\n"), user("c")], "add_generation_prompt": False},
    {"messages": [user("a"), answer("<think>\nhmm\n</think>\n\nanswer"), user("again")]},
    {
        "messages": [user("a"), answer("answer", reasoning_content="I thought"), user("b")],
        "enable_thinking": True,
        "thinking": True,
    },
    {"messages": [user("Hello")], "enable_thinking": False, "thinking": False},
    {"messages": [user("Hello")], "tools": TOOLS},
    {
        "messages": [{"role": "system", "content": "You help."}, ASKED],
        "tools": TOOLS,
        "enable_thinking": True,
        "reasoning_effort": "high",
    },
    {
        "messages": [
            ASKED,
            answer("", tool_calls=[call("get_weather", WEATHER)]),
            result(),
        ],
        "tools": TOOLS,
    },
    {
        "messages": [
            ASKED,
            answer("", tool_calls=[call("get_weather", json.dumps(WEATHER))]),
            result(),
        ],
        "tools": TOOLS,
    },
    {
        "messages": [
            ASKED,
            answer("", tool_calls=[call("get_weather", WEATHER)]),
            result(),
            answer("21 degrees."),
            user("And 中文 é 😀 in Bergen?"),
        ],
        "tools": TOOLS,
    },
    {
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "Part one."},
                    {"type": "text", "text": "Part two."},
                ],
            }
        ]
    },
    {
        "messages": [
            {"role": "user", "content": "x", "name": "bob"},
            answer(
                None,
                tool_calls=[
                    call("search", {"q": "a\nb", "opts": {"n": 1.5}, "tags": ["x", "y"]}),
                    call("get_weather", {"city": "Rome"}, 2),
                ],
            ),
            result(1),
            result(2),
        ],
        "tools": TOOLS,
    },
]


def main():
    folder, out = sys.argv[1:]
    base = {"bos_token": "<s>", "eos_token": "</s>", "add_generation_prompt": True}
    cases = []
    for path in sorted(glob.glob(os.path.join(folder, "*.jinja"))):
        with open(path, encoding="utf-8") as file:
            source = file.read()
        for number, case in enumerate(CASES):
            variables = {**base, **json.loads(json.dumps(case))}
            try:
                output, error = env.from_string(source).render(**variables), None
            except Exception as problem:
                output, error = None, f"{type(problem).__name__}: {problem}"
            cases.append(
                {
                    "file": os.path.abspath(path),
                    "case": number,
                    "variables": variables,
                    "output": output,
                    "error": error,
                }
            )
    with open(out, "w", encoding="utf-8") as file:
        json.dump(cases, file, ensure_ascii=False)
    print(len(cases), "cases")


main()
