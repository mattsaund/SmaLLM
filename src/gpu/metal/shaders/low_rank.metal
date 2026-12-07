// What Mamba 1 and PLaMo 2 project their convolved signal to, made ready for
// what reads it next: the time step in low-rank form, B and C, in place.
// Where the model normalizes them, each gets an RMS norm of its own, without
// gains (Falcon Mamba) or with them (Jamba, PLaMo 2).
//
// The time steps go on to a projection of their own. That reads the padding
// of their rows as well, which is made zeros, and it reads tiles of values
// as they are. Tiles that a product made hold values 16 times smaller, so
// those of the time steps are made 16 times larger. B and C stay in the form
// they were in, for the scan.
//
// A threadgroup takes one of the three parts of a row, a group of four
// elements in each thread. B and C start at multiples of four.

// The rows are tiles.
constant uint TILED [[function_constant(1)]];
// 0: no norms. 1: norms without gains. 2: norms with gains.
constant uint NORMS [[function_constant(2)]];

struct Push {
    // The time steps, rows of `step_stride` floats, and B and C, rows of
    // `bc_stride`, or tiles that wide.
    device float* steps;
    device float* bc;
    // The gains of the three norms.
    device const float* step_gain;
    device const float* b_gain;
    device const float* c_gain;
    uint rank;
    uint state;
    uint step_stride;
    uint bc_stride;
    uint b_column;
    uint c_column;
    float eps;
};

// Group `i` of four elements of a part of a row, which starts at `first` and
// is `width` long. Zeros past its end.
float4 read4(device const float* from, uint row, uint first, uint i, uint width, uint stride) {
    float4 value = 0.0f;
    for (uint e = 0; e < 4; e++) {
        uint column = 4 * i + e;
        if (column < width) {
            value[e] = projected(from, TILED != 0, row, first + column, stride);
        }
    }
    return value;
}

kernel void run(constant Push& p [[buffer(0)]],
                uint3 group [[threadgroup_position_in_grid]],
                uint index [[thread_index_in_threadgroup]],
                uint simd [[simdgroup_index_in_threadgroup]],
                uint simds [[simdgroups_per_threadgroup]],
                uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float3 reduced[8];
    uint row = group.x;
    uint which = group.y;
    // B, C, or the time steps with the padding of their rows.
    device float* to = p.bc;
    device const float* gain = p.b_gain;
    uint first = p.b_column;
    uint width = p.state;
    uint stride = p.bc_stride;
    uint quads = (p.state + 3) / 4;
    float back = TILED != 0 ? 0.0625f : 1.0f;
    if (which == 0) {
        to = p.steps;
        gain = p.step_gain;
        first = 0;
        width = p.rank;
        stride = p.step_stride;
        quads = p.step_stride / 4;
        back = 1.0f;
    } else if (which == 2) {
        gain = p.c_gain;
        first = p.c_column;
    }
    float scale = 1.0f;
    if (NORMS != 0) {
        float sum = 0.0f;
        for (uint i = index; 4 * i < width; i += 128) {
            float4 value = read4(to, row, first, i, width, stride);
            sum += dot(value, value);
        }
        sum = workgroup_add(float3(sum, 0.0f, 0.0f), reduced, simd, simds, lane).x;
        scale = inverse_root(sum / float(width) + p.eps);
    }
    for (uint i = index; i < quads; i += 128) {
        float4 value = read4(to, row, first, i, width, stride) * scale;
        if (NORMS == 2) {
            for (uint e = 0; e < 4; e++) {
                uint column = 4 * i + e;
                value[e] *= column < width ? gain[column] : 0.0f;
            }
        }
        put4(to, TILED != 0, row, first / 4 + i, stride, value * back);
    }
}
