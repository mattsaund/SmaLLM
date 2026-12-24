#!/usr/bin/env python3
"""Checks that the kernels of a build call no other functions.

    tools/check_kernels.py <program> [objdump]

Release builds inline less than plain ones, to be smaller. A helper of a
kernel that is called instead of inlined costs the kernel its speed, and
nothing else shows it: the results stay the same. One helper in the NEON tile
kernel made prompts 2.3 times slower on a Cortex-A76 in the 0.5.0 release.

The program must have its symbols (CARGO_PROFILE_RELEASE_STRIP=false), and
objdump must know its CPU. Prints the calls it finds, and fails if there are
any, or if it finds no kernels.
"""
import re
import subprocess
import sys

# The modules with SIMD kernels.
MODULE = re.compile(r"smallm::kernels::(?:x86|arm)::(\w+)")

# Functions of those modules that run over weights and activations. The
# others choose a kernel or fall back to the portable code.
KERNEL = re.compile(
    r"(?:tile_dot|row_|dot|mix_rows|axpy|scan_row|decay_row|sum_squares|quantize|softmax"
    r"|silu_mul|gelu_mul|to_half|fill_)\w*$"
)

# Functions that only choose a kernel.
CHOOSERS = {"row_quant", "row_quant_sdot", "row_quant_widening"}

# What a kernel may call. A failed check never runs. `memset` and `memcpy`
# are for whole buffers. The portable decoders of the formats without a SIMD
# decoder take far longer than the call, `to_q8` runs once per query,
# `f32_to_f16` takes the few values left over at the end of a row, tables are
# written out once, and `store_low_scales` runs once per 256 columns.
ALLOWED = re.compile(
    r"panic|slice_index|slice_start|slice_end|bounds|_failed|abort|^mem(?:cpy|set|move)"
    r"|quant::decode_|scalar::to_q8|f16::f32_to_f16|OnceLock|low::tables|store_low_scales"
)

# What one kernel may call and no other, since it does so once for a whole row
# or more. `softmax` leaves its row to `softmax_part`. `mix_rows_q4` unpacks
# about 4096 values at a time and leaves them to the kernel for 8-bit integers.
# It takes memory only where a row alone has more values than that.
ONCE = {
    "softmax": re.compile(r"::softmax_part$"),
    "mix_rows_q4": re.compile(r"::mix_rows_q8$|Vec<(?:f32|i8)>>::resize$|^free$"),
}

HEADER = re.compile(r"^[0-9a-f]+ <(.+)>:$")
# `call` on x86, `bl` on ARM, to a function with a name. The calls without
# one go through the table of addresses, to `memset` and `memcpy`.
CALL = re.compile(r"\t(?:call|bl)\s+[0-9a-f]+ <(.+?)(?:\+0x[0-9a-f]+)?>\s*$")


def main() -> int:
    program = sys.argv[1]
    objdump = sys.argv[2] if len(sys.argv) > 2 else "objdump"
    command = [objdump, "-d", "-C", "--no-show-raw-insn", program]
    code = subprocess.run(command, capture_output=True, text=True, check=True).stdout
    kernel, kernels, calls = None, set(), []
    for line in code.splitlines():
        if header := HEADER.match(line):
            name = MODULE.search(header[1])
            hot = name and KERNEL.match(name[1]) and name[1] not in CHOOSERS
            kernel = name[1] if hot else None
            if kernel:
                kernels.add(kernel)
        elif kernel and (call := CALL.search(line)):
            once = ONCE.get(kernel)
            if not ALLOWED.search(call[1]) and not (once and once.search(call[1])):
                calls.append((kernel, call[1]))
    for kernel, target in sorted(set(calls)):
        print(f"{kernel} calls {target}")
    print(f"{len(kernels)} kernels, {len(set(calls))} calls that should have been inlined")
    return 1 if calls or not kernels else 0


if __name__ == "__main__":
    sys.exit(main())
