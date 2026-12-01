#!/usr/bin/env python3
"""Compiles the Vulkan shaders, which are checked in compiled.

    tools/shaders.py

It needs glslc (shaderc). Each shader of src/gpu/vulkan/shaders becomes a file
of src/gpu/vulkan/spirv: its SPIR-V words as variable-length numbers, seven
bits to a byte, which takes a third of the space. The file `sources` there has
a hash of the sources, by which a test sees that they were compiled since they
changed.
"""

import pathlib
import subprocess
import tempfile

ROOT = pathlib.Path(__file__).resolve().parent.parent / "src/gpu/vulkan"


def packed(words):
    """Words as numbers of seven bits to a byte, the lowest first."""
    out = bytearray()
    for word in words:
        while word > 127:
            out.append(word & 127 | 128)
            word >>= 7
        out.append(word)
    return bytes(out)


def fnv(data):
    value = 0xCBF29CE484222325
    for byte in data:
        value = (value ^ byte) * 0x100000001B3 % (1 << 64)
    return value


def main():
    shaders = sorted((ROOT / "shaders").iterdir())
    out = ROOT / "spirv"
    out.mkdir(exist_ok=True)
    for old in out.iterdir():
        old.unlink()
    total = 0
    with tempfile.TemporaryDirectory() as folder:
        spirv = pathlib.Path(folder) / "shader.spv"
        for shader in shaders:
            if shader.suffix != ".comp":
                continue
            subprocess.run(
                ["glslc", "-O", "--target-env=vulkan1.2", "-fshader-stage=compute",
                 str(shader), "-o", str(spirv)],
                check=True,
            )
            data = spirv.read_bytes()
            words = [int.from_bytes(data[at:at + 4], "little") for at in range(0, len(data), 4)]
            blob = packed(words)
            total += len(blob)
            (out / (shader.stem + ".bin")).write_bytes(blob)
            print(f"{shader.name}: {len(data)} bytes, {len(blob)} packed")
    # Line ends do not count, since a checkout may change them.
    sources = b"".join(shader.read_bytes().replace(b"\r\n", b"\n") for shader in shaders)
    (out / "sources").write_text(f"{fnv(sources):016x}\n")
    print(f"{total} bytes in all")


if __name__ == "__main__":
    main()
