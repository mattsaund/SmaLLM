// What comes between a recurrent block's scan and its output projection: a
// gate on every element, and RMS norms of groups of elements.
//
//     Mamba:      out = norm(y * silu(z))      Mamba 2 normalizes groups of channels
//     delta nets: out = norm(y) * silu(z)      norms of each head, or a sigmoid gate
//
// A threadgroup makes one row, a group of four elements in each thread.

// 1: the gate comes before the norm, as in Mamba. 2: after it.
constant uint ORDER [[function_constant(1)]];
// There is a norm.
constant uint NORMED [[function_constant(2)]];
// The gate is a sigmoid, not a SiLU.
constant uint SIGMOID [[function_constant(3)]];
// 1: the gates are tiles. 2: the result is tiles.
constant uint TILED [[function_constant(4)]];

constant bool TILED_IN = (TILED & 1) != 0;
constant bool TILED_OUT = (TILED & 2) != 0;

struct Push {
    // The scan's output, rows of `width`.
    device const float4* y;
    // The gates, in rows of projections.
    device const float* z;
    // The norm's gains: `group` of them, the same for every group, or one
    // for each element when `own_gains` is set.
    device const float* gain;
    device float* result;
    uint width;
    uint group;
    uint own_gains;
    uint z_stride;
    uint z_column;
    // Channels of a head of PLaMo 2's Mamba blocks, whose projection has a
    // gate and a signal for each head in turn. Zero for others.
    uint takes_turns;
    uint out_stride;
    // The first row of the scan's output that is wanted.
    uint first_row;
    float eps;
};

// The gate of element `c` of row `row`.
float gate(constant Push& p, uint row, uint c) {
    uint column = p.z_column + c;
    if (p.takes_turns > 0) {
        column = p.z_column + (c / p.takes_turns) * 2 * p.takes_turns + c % p.takes_turns;
    }
    float value = projected(p.z, TILED_IN, row, column, p.z_stride);
    return SIGMOID != 0 ? sigmoid(value) : silu(value);
}

float4 gates(constant Push& p, uint row, uint i) {
    float4 values;
    for (uint e = 0; e < 4; e++) {
        values[e] = gate(p, row, 4 * i + e);
    }
    return values;
}

kernel void run(constant Push& p [[buffer(0)]],
                uint3 group [[threadgroup_position_in_grid]],
                uint index [[thread_index_in_threadgroup]],
                uint simd [[simdgroup_index_in_threadgroup]],
                uint simds [[simdgroups_per_threadgroup]],
                uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float3 reduced[8];
    uint row = p.first_row + group.x;
    uint out_row = group.x;
    uint quads = p.group / 4;
    for (uint first = 0; first < p.width; first += p.group) {
        // What the norm scales the group by.
        float scale = 1.0f;
        if (NORMED != 0) {
            float sum = 0.0f;
            for (uint i = index; i < quads; i += 128) {
                uint quad = first / 4 + i;
                float4 value = p.y[row * (p.width / 4) + quad];
                if (ORDER == 1) {
                    value *= gates(p, row, quad);
                }
                sum += dot(value, value);
            }
            sum = workgroup_add(float3(sum, 0.0f, 0.0f), reduced, simd, simds, lane).x;
            scale = inverse_root(sum / float(p.group) + p.eps);
        }
        for (uint i = index; i < quads; i += 128) {
            uint quad = first / 4 + i;
            float4 value = p.y[row * (p.width / 4) + quad];
            if (ORDER == 1) {
                value *= gates(p, row, quad);
            }
            if (NORMED != 0) {
                uint at = p.own_gains != 0 ? quad : i;
                float4 g = float4(p.gain[4 * at], p.gain[4 * at + 1], p.gain[4 * at + 2],
                                  p.gain[4 * at + 3]);
                value *= scale * g;
            }
            if (ORDER == 2) {
                value *= gates(p, row, quad);
            }
            put4(p.result, TILED_OUT, out_row, quad, p.out_stride, value);
        }
    }
    // The padding of the row, which a product reads.
    for (uint quad = p.width / 4 + index; quad < p.out_stride / 4; quad += 128) {
        put4(p.result, TILED_OUT, out_row, quad, p.out_stride, float4(0.0f));
    }
}
