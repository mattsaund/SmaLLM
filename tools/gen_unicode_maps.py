#!/usr/bin/env python3
"""Writes src/tokenizer/unicode_maps.rs from llama.cpp's Unicode tables.

    python3 tools/gen_unicode_maps.py path/to/llama.cpp > src/tokenizer/unicode_maps.rs

WordPiece tokenizers lowercase text and strip accents, and others compose it
(NFC), all with llama.cpp's own tables. Taking them from its
src/unicode-data.cpp makes both engines normalize the same way.

The tables are stored compactly. Lowercase mappings come in runs, such as A to
Z or the alternating capitals of Latin Extended-A, so each run is one entry:
its first code point, how many, the step between them and the offset to add. A
decomposition is one number of 64 bits: the character, the one or two it
decomposes into, and whether those two compose into it again. Compositions are
the places of such numbers, in the order of their pairs. Combining classes are
runs, each up to the start of the next one.
"""

import pathlib
import re
import sys


def entries(text, name):
    """The numbers of each {0x.., 0x..} entry of the C++ table `name`."""
    start = text.index(name)
    end = text.index("};", start)
    return [
        [int(number, 16) for number in re.findall(r"0x([0-9A-Fa-f]+)", line)]
        for line in text[start:end].splitlines()
        if line.startswith("{0x")
    ]


def lowercase_runs(pairs):
    """Groups (code point, lowercase) pairs into (first, count, step, offset)."""
    runs = []
    for upper, lower in pairs:
        offset = lower - upper
        if runs:
            first, count, step, run_offset = runs[-1]
            last = first + (count - 1) * step
            if run_offset == offset and count == 1 and upper - first in (1, 2):
                runs[-1] = (first, 2, upper - first, offset)
                continue
            if run_offset == offset and count > 1 and upper - last == step:
                runs[-1] = (first, count + 1, step, offset)
                continue
        runs.append((upper, 1, 1, offset))
    return runs


def class_runs(classes):
    """The starts of runs of one combining class, each packed with the class."""
    runs, last = [], 0
    for code in range(max(classes) + 2):
        if classes.get(code, 0) != last:
            last = classes.get(code, 0)
            runs.append(code << 8 | last)
    return runs


def spans(codes, gap):
    """`codes` as sorted (first, last) spans, joined over gaps up to `gap`."""
    out = []
    for code in sorted(codes):
        if out and code - out[-1][1] <= gap:
            out[-1][1] = code
        else:
            out.append([code, code])
    return out


def first_of(code, decompositions):
    """The first code point that `code` decomposes into in full."""
    if 0xAC00 <= code < 0xAC00 + 11172:
        return 0x1100 + (code - 0xAC00) // 588
    while code in decompositions:
        code = decompositions[code][0]
    return code


def rows(out, values, width):
    """Writes `values` as rows of a Rust table of at most `width` columns."""
    line = "   "
    for value in values:
        if len(line) + len(value) + 2 > width:
            out.write(line + "\n")
            line = "   "
        line += f" {value},"
    out.write(line + "\n")


def main():
    root = pathlib.Path(sys.argv[1])
    text = (root / "src" / "unicode-data.cpp").read_text()
    lowercase = sorted(tuple(entry) for entry in entries(text, "unicode_map_lowercase ="))
    runs = lowercase_runs(lowercase)
    decompositions = {
        code: (first, second)
        for code, first, second in entries(text, "unicode_decomposition =")
    }
    classes = {
        int(code, 16): int(number)
        for code, number in re.findall(
            r"^\{0x([0-9A-F]+), (\d+)\}",
            text[text.index("unicode_combining_class =") : text.index("unicode_decomposition =")],
            re.MULTILINE,
        )
    }
    composition = [
        (pair >> 32, pair & 0xFFFFFFFF, whole)
        for pair, whole in entries(text, "unicode_composition =")
    ]

    # Check the runs expand to exactly the table.
    expanded = sorted(
        (first + index * step, first + index * step + offset)
        for first, count, step, offset in runs
        for index in range(count)
    )
    assert expanded == lowercase, "lowercase runs do not round trip"
    # What a character decomposes into first is what the table says that
    # llama.cpp has for that alone, which is of an older version of Unicode.
    nfd = {}
    for first, last, target in entries(text, "unicode_ranges_nfd ="):
        nfd.update({code: target for code in range(first, last + 1)})
    for code in range(0x110000):
        first = first_of(code, decompositions)
        if first != nfd.get(code, first):
            sys.exit(f"U+{code:04X} decomposes into U+{first:04X} and U+{nfd[code]:04X}")
        if first != code and code not in nfd:
            print(f"U+{code:04X} is of a later version", file=sys.stderr)
    composes = {whole for _, _, whole in composition}
    for first, second, whole in composition:
        assert decompositions[whole] == (first, second), hex(whole)

    order = sorted(decompositions)
    place = {code: index for index, code in enumerate(order)}
    # What may change when a text is composed: marks, what joins the character
    # before it, and what is written as others always.
    joins = {second for _, second, _ in composition}
    joins |= set(range(0x1161, 0x1161 + 21)) | set(range(0x11A8, 0x11A8 + 27))
    joins |= {code for code in order if first_of(code, decompositions) in joins}
    changes = spans(joins | set(classes) | (set(order) - composes), 3)

    out = sys.stdout
    out.write("//! Generated by tools/gen_unicode_maps.py from llama.cpp's\n")
    out.write("//! src/unicode-data.cpp. Do not edit by hand.\n\n")
    out.write("/// Runs of simple lowercase mappings, sorted: the first code point, how\n")
    out.write("/// many, the step between them, and the offset that lowercases each.\n")
    out.write(f"pub(super) const LOWERCASE: [(u32, u16, u8, i32); {len(runs)}] = [\n")
    for first, count, step, offset in runs:
        out.write(f"    (0x{first:X}, {count}, {step}, {offset}),\n")
    out.write("];\n\n")
    out.write("/// Characters that decompose, sorted, each packed into 64 bits: the\n")
    out.write("/// character, 1 where the two compose into it again, and the two, of which\n")
    out.write("/// the second is 0 where there is only one. Hangul is left out.\n")
    out.write("#[rustfmt::skip]\n")
    out.write(f"pub(super) static DECOMPOSITIONS: [u64; {len(order)}] = [\n")
    packed = (
        code << 43 | (code in composes) << 42 | decompositions[code][0] << 21 | decompositions[code][1]
        for code in order
    )
    rows(out, (f"0x{number:X}" for number in packed), 99)
    out.write("];\n\n")
    out.write("/// The places in `DECOMPOSITIONS` of the characters that two compose into,\n")
    out.write("/// in the order of the two.\n")
    out.write("#[rustfmt::skip]\n")
    out.write(f"pub(super) static COMPOSITIONS: [u16; {len(composition)}] = [\n")
    rows(out, (str(place[whole]) for _, _, whole in sorted(composition)), 99)
    out.write("];\n\n")
    out.write("/// Runs of characters of one combining class, sorted: the first of each and\n")
    out.write("/// the class, packed as `first << 8 | class`. A run ends where the next one\n")
    out.write("/// starts.\n")
    out.write("#[rustfmt::skip]\n")
    starts = class_runs(classes)
    out.write(f"pub(super) static CLASSES: [u32; {len(starts)}] = [\n")
    rows(out, (f"0x{start:X}" for start in starts), 99)
    out.write("];\n\n")
    out.write("/// Spans of characters that a composed text does not have, or not after\n")
    out.write("/// every other: `(first, last)`, sorted. A few between them are in no need\n")
    out.write("/// of a look.\n")
    out.write("#[rustfmt::skip]\n")
    out.write(f"pub(super) static CHANGES: [(u32, u32); {len(changes)}] = [\n")
    rows(out, (f"(0x{first:X}, 0x{last:X})" for first, last in changes), 99)
    out.write("];\n")


if __name__ == "__main__":
    main()
