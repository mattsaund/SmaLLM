#!/usr/bin/env python3
"""Writes the manual page, docs/smallm.1, from the program's own help.

    tools/man.py [program]

The program defaults to target/release/smallm, which it builds first. Every
command's usage, description and options come from `smallm <command>
--help`, and the chat's commands from the program's source, so the page
says what the program does. A test in cli/src/lib.rs fails when an option
is missing from the page: run this again after changing one.
"""

import pathlib
import re
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
PAGE = ROOT / "docs" / "smallm.1"


def program():
    """The program to ask, built from this checkout unless one is given."""
    if len(sys.argv) > 1:
        return sys.argv[1]
    subprocess.run(
        ["cargo", "build", "--release", "--quiet", "--bin", "smallm"],
        cwd=ROOT, check=True,
    )
    return str(ROOT / "target" / "release" / "smallm")


def roff(text):
    """Text as roff reads it: backslashes and hyphens escaped, and no line
    that starts with a period or an apostrophe, which roff takes for a
    request."""
    text = text.replace("\\", "\\e").replace("-", "\\-")
    return re.sub(r"(?m)^([.'])", r"\\&\1", text)


def commands(help_text):
    """The commands that the main help lists: name, arguments, what it does."""
    found = []
    listing = help_text.split("Commands:\n", 1)[1].split("\n\n", 1)[0]
    for line in listing.splitlines():
        match = re.match(r"\s+(\S+)(.*?)\s{2,}(\S.*)$", line)
        if match:
            found.append((match.group(1), match.group(2).strip(), match.group(3)))
    return found


def description(lines):
    """The text above a command's options: paragraphs, and tables of a name
    and what it is, which are indented and have two spaces between."""
    joined = []
    for line in lines:
        # A long name has what it is on the next line.
        if joined and line.startswith(" " * 8):
            joined[-1] += "  " + line.strip()
        else:
            joined.append(line)
    out, paragraph = [], []
    for line in joined + [""]:
        row = re.match(r"  (\S+(?: \S+)*)\s{2,}(\S.*)$", line)
        if line.strip() and not row:
            paragraph.append(line.strip())
            continue
        if paragraph:
            out += [".PP", roff(" ".join(paragraph))]
            paragraph = []
        if row:
            out += [".TP", "\\fB" + roff(row.group(1)) + "\\fR", roff(row.group(2))]
    # The usage above starts the first paragraph.
    return out[1:]


def section(name, text):
    """A command's help as a subsection: usage, description and options."""
    lines = text.rstrip("\n").splitlines()
    out = [".SS " + roff(f"smallm {name}")]
    usage = lines[0].removeprefix("Usage: ")
    out.append(".B " + roff(usage))
    out.append(".PP")
    rest = lines[1:]
    options = []
    if "Options:" in rest:
        at = rest.index("Options:")
        rest, options = rest[:at], rest[at + 1:]
    out += description(rest)
    for line in options:
        match = re.match(r"\s+(?:-(\w), )?--([\w-]+)( <value>)?\s+(.*)$", line)
        if not match:
            continue
        short, long, value, about = match.groups()
        names = f"\\fB\\-{short}\\fR, " if short else ""
        names += "\\fB" + roff(f"--{long}") + "\\fR"
        if value:
            names += " \\fIvalue\\fR"
        out += [".TP", names, roff(about)]
    return out


def chat_controls():
    """The commands of the chat, from the text it shows for /help."""
    source = (ROOT / "cli" / "src" / "commands" / "run.rs").read_text()
    text = source.split('const CHAT_HELP: &str = "\\\n', 1)[1].split('";', 1)[0]
    text = text.replace('\\"', '"')
    out = []
    for line in text.splitlines()[1:]:
        match = re.match(r"\s+(/\S+(?: <\w+>)?)\s{2,}(.*)$", line)
        if match:
            out += [".TP", "\\fB" + roff(match.group(1)) + "\\fR", roff(match.group(2))]
        elif line.strip():
            out += [".PP", roff(line.strip())]
    return out


def main():
    smallm = program()
    ask = lambda *args: subprocess.run(
        [smallm, *args], capture_output=True, text=True, check=True
    ).stdout
    version = ask("version").split()[-1]
    main_help = ask("help")
    listed = commands(main_help)
    lines = [
        '.TH SMALLM 1 "" "smallm ' + version + '" "User Commands"',
        ".SH NAME",
        "smallm \\- a small, fast engine for language models",
        ".SH SYNOPSIS",
        ".B smallm",
        "\\fIcommand\\fR [\\fIarguments\\fR] [\\fIoptions\\fR]",
        ".SH DESCRIPTION",
        roff(
            "SmaLLM runs language models in GGUF files, the format of llama.cpp "
            "and Ollama, on the CPU and on GPUs. A model is a .gguf file, or the "
            "name of a downloaded model, of which a part is enough when it "
            "singles one out. Every option of a command can also be set in the "
            "settings file, by the same name. An option on the command line "
            "wins over the file."
        ),
        ".SH COMMANDS",
    ]
    for name, arguments, about in listed:
        lines += [".TP", "\\fB" + roff(name) + "\\fR " + roff(arguments), roff(about)]
    lines.append(".SH OPTIONS")
    lines.append(roff("Each command's options, as 'smallm <command> --help' lists them."))
    for name, _, _ in listed:
        if name in ("version",):
            continue
        lines += section(name, ask(name, "--help"))
    lines.append(".SH CHAT")
    lines.append(roff("Without a prompt, 'smallm run' opens a chat, which takes these commands:"))
    lines += chat_controls()
    lines += [
        ".SH FILES",
        ".TP",
        "\\fI~/.config/smallm/smallm.conf\\fR",
        roff(
            "The settings, one line per option (on macOS in ~/Library/Application "
            "Support/smallm, on Windows in %APPDATA%\\smallm). 'smallm config' "
            "shows them and where they are."
        ),
        ".TP",
        "\\fI~/.local/share/smallm/models\\fR",
        roff(
            "Downloaded models (on macOS in ~/Library/Application Support/smallm, "
            "on Windows in %LOCALAPPDATA%\\smallm), unless the models setting or "
            "SMALLM_MODELS chooses another folder."
        ),
        ".SH ENVIRONMENT",
        ".TP",
        "\\fBSMALLM_MODELS\\fR",
        roff("The folder that models are downloaded to and found in."),
        ".TP",
        "\\fBSMALLM_CONFIG\\fR",
        roff("The settings file to use instead of the usual one."),
        ".TP",
        "\\fBHF_TOKEN\\fR",
        roff(
            "A token of Hugging Face, for downloads of private models and of those whose "
            "terms its owner has accepted."
        ),
        ".TP",
        "\\fBLLAMA_API_KEY\\fR, \\fBLLAMA_ARG_*\\fR",
        roff(
            "What llama-server reads in place of options, for smallm serve. LLAMA_ARG_PORT "
            "stands for --port, for example. An option on the command line goes before them, "
            "and they go before the settings file."
        ),
        ".SH EXAMPLES",
        ".nf",
        roff("smallm pull bartowski/SmolLM2-135M-Instruct-GGUF"),
        roff("smallm run SmolLM2-135M"),
        roff('smallm run SmolLM2-135M "Why is the sky blue?"'),
        roff("smallm serve SmolLM2-135M --port 8080"),
        roff("smallm bench SmolLM2-135M --device 1"),
        ".fi",
        ".SH SEE ALSO",
        "https://github.com/mattsaund/SmaLLM",
    ]
    PAGE.write_text("\n".join(lines) + "\n")
    print(f"{PAGE.relative_to(ROOT)}: {len(lines)} lines")


if __name__ == "__main__":
    main()
