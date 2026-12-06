// Multiplies a matrix by one or a few vectors. A threadgroup is a SIMD group
// and computes `ROWS` rows. Each thread takes every 32nd slice, loads its
// inputs once, and multiplies them by that slice of each row.
//
// As in the Vulkan shader of this name, the activation of a feed-forward
// network can be computed as the inputs are loaded, and the sum with the
// hidden state as the outputs are stored, along with what the next norm's
// gains make of it.

constant uint ROWS [[function_constant(2)]];
constant uint VECTORS [[function_constant(3)]];
// 0: the inputs as they are. 2: the activation of gates and of the up
// projections in `second`. Then 4 is set if there are any, 8 if they have to
// be scaled, and the rest is the kind of activation.
constant uint INPUT [[function_constant(4)]];
// 1: add a bias. 2: add to what is there. 4: cap softly. 8: store it times
// the gains in `next` as well.
constant uint OUTPUT [[function_constant(5)]];

struct Push {
    Bytes weights;
    device const float4* x;
    device const float4* second;
    device const float* scales;
    device float* y;
    device const float* bias;
    device float* gained;
    device const float* next;
    // The expert of each pair, for experts (not on Metal yet).
    device const uint* ids;
    packed_float4 parameters;
    uint rows;
    uint groups;
    uint row_bytes;
    // In groups of four, and in elements.
    uint x_stride;
    uint y_stride;
    float factor;
    float cap;
    uint expert_stride;
    uint expert_offset;
    uint used;
};

kernel void run(constant Push& p [[buffer(0)]],
                uint3 group [[threadgroup_position_in_grid]],
                uint lane [[thread_index_in_simdgroup]]) {
    uint row0 = group.x * ROWS;
    float sums[16];
    for (uint i = 0; i < ROWS * VECTORS; i++) {
        sums[i] = 0.0f;
    }
    // Rows past the last one are the last one again.
    Bytes starts[8];
    for (uint r = 0; r < ROWS; r++) {
        starts[r] = p.weights + ulong(min(row0 + r, p.rows - 1)) * p.row_bytes;
    }
    for (uint s = lane; s < p.groups; s += 32) {
        for (uint v = 0; v < VECTORS; v++) {
            float scale = (INPUT & 8) != 0 ? p.scales[v] : 1.0f;
            float4 values[8];
            float4 totals = 0.0f;
            #pragma unroll
            for (uint i = 0; i < 8; i++) {
                uint at = v * p.x_stride + slice_at(s, i);
                float4 value = p.x[at];
                if ((INPUT & 3) == 2) {
                    float4 up = (INPUT & 4) != 0 ? p.second[at] * scale : float4(1.0f);
                    value = activate(INPUT >> 4, value * scale, up, float4(p.parameters));
                }
                values[i] = value;
                totals[i >> 1] += dot(value, float4(1.0f));
            }
            #pragma unroll
            for (uint r = 0; r < ROWS; r++) {
                sums[r * VECTORS + v] += slice_product(starts[r], s, values, totals);
            }
        }
    }
    for (uint r = 0; r < ROWS; r++) {
        for (uint v = 0; v < VECTORS; v++) {
            float result = simd_sum(sums[r * VECTORS + v]);
            if (lane == 0 && row0 + r < p.rows) {
                if ((OUTPUT & 1) != 0) {
                    result += p.bias[row0 + r];
                }
                uint at = v * p.y_stride + row0 + r;
                if ((OUTPUT & 2) != 0) {
                    result = p.y[at] + p.factor * result;
                }
                if ((OUTPUT & 4) != 0) {
                    result *= p.factor;
                    if (p.cap > 0.0f) {
                        result = p.cap * tanh(clamp(result / p.cap, -20.0f, 20.0f));
                    }
                }
                p.y[at] = result;
                if ((OUTPUT & 8) != 0) {
                    p.gained[at] = result * p.next[row0 + r];
                }
            }
        }
    }
}
