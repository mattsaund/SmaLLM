// The embeddings of tokens, which are rows of a matrix. A thread makes one
// element of a row.

// The result is written again, times the gains of the first norm.
constant uint GAINED [[function_constant(2)]];

struct Push {
    Bytes weights;
    device const uint* tokens;
    device float* x;
    device float* gained;
    device const float* gains;
    uint width;
    uint groups;
    uint row_bytes;
    // Elements from one row to the next.
    uint stride;
    float scale;
};

kernel void run(constant Push& p [[buffer(0)]],
                uint3 group [[threadgroup_position_in_grid]],
                uint index [[thread_index_in_threadgroup]]) {
    threadgroup float levels[16];
    start_formats(levels, index);
    uint i = group.x * 128 + index;
    if (i >= p.width) {
        return;
    }
    uint row = group.y;
    // An element is the product of its slice with a vector that is one there
    // and zero elsewhere. The slice is one of the four that its inputs may be
    // in.
    uint g = i / 32;
    uint slice = g;
    uint place = i / 4;
    for (uint s = g / 4 * 4; s < g / 4 * 4 + 4; s++) {
        for (uint n = 0; n < 8; n++) {
            slice = slice_at(s, n) == place ? s : slice;
        }
    }
    float4 one[8];
    float4 sums = 0.0f;
    for (uint n = 0; n < 8; n++) {
        bool here = slice_at(slice, n) == place;
        one[n] = here ? float4(uint4(0, 1, 2, 3) == i % 4) : float4(0.0f);
        sums[n >> 1] += here ? 1.0f : 0.0f;
    }
    Bytes weights = p.weights + ulong(p.tokens[row]) * p.row_bytes;
    float value = p.scale * slice_product(weights, slice, one, sums, levels);
    p.x[row * p.stride + i] = value;
    if (GAINED != 0) {
        p.gained[row * p.stride + i] = value * p.gains[i];
    }
}
