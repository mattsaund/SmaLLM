"""Writes a copy of a GGUF file with every tensor as 32-bit floats.

SmaLLM's encoders of images and sounds keep their rows as floats against
quantized weights. llama.cpp rounds the rows to 8 bits for a quantized
`mmproj` file, but computes in floats from a file of floats. So a copy of the
file in floats makes llama.cpp compute what SmaLLM computes from the original,
and the two compare fairly.

    python3 to_f32.py llama.cpp/gguf-py mmproj-X-Q8_0.gguf mmproj-X-f32.gguf

The first argument is the `gguf-py` folder of llama.cpp's source.
"""
import sys

sys.path.insert(0, sys.argv[1])
import numpy as np  # noqa: E402
from gguf import GGUFReader, GGUFValueType, GGUFWriter  # noqa: E402
from gguf.quants import dequantize  # noqa: E402

reader = GGUFReader(sys.argv[2])
arch = reader.fields["general.architecture"].contents()
writer = GGUFWriter(sys.argv[3], arch=arch)
# Every setting, but those the writer adds itself.
for field in reader.fields.values():
    if field.name.startswith("GGUF.") or field.name == "general.architecture":
        continue
    kind = field.types[0]
    sub = field.types[1] if kind == GGUFValueType.ARRAY else None
    writer.add_key_value(field.name, field.contents(), kind, sub)
for tensor in reader.tensors:
    values = dequantize(tensor.data, tensor.tensor_type).astype(np.float32)
    # GGUF lists the dimensions innermost first, numpy outermost first.
    shape = [int(n) for n in reversed(tensor.shape)]
    writer.add_tensor(tensor.name, values.reshape(shape))
writer.write_header_to_file()
writer.write_kv_data_to_file()
writer.write_tensors_to_file()
writer.close()
