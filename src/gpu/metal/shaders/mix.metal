// Adds what the experts of each row put out to the row's hidden state, as
// `experts` in `forward.rs` does:
//
//     h = shared gate * shared expert + sum of weight * expert
//     h *= shared scale, where there is a shared expert
//     x += factor * [rms norm] h
//
// A threadgroup takes one row. What the experts put out is a row of floats
// for each pair, or tiles in the pairs' slots. Where the next norm's gains
// apply on the way, the hidden state is stored times those as well.

// 1: the experts' outputs are tiles. 2: there is a shared expert. 4: it has a
// gate. 8: its output is tiles. 16: the sum is normalized first. 32: the
// result is stored times the next norm's gains as well. 64: the weights
// multiplied what the experts read, so their outputs are added as they are.
constant uint PARTS [[function_constant(1)]];

struct Push {
    device float4* x;
    device const float4* outputs;
    device const uint* slot_of;
    device const float* weights;
    device const float4* shared_out;
    device const float* shared_gates;
    device const float4* post;
    device float4* gained;
    device const float4* next;
    uint width;
    // Groups of four elements from one row to the next.
    uint stride;
    uint used;
    float factor;
    float shared_scale;
    float eps;
};

// Group `i` of four elements of what pair `pair` put out.
float4 put_out(constant Push& p, uint pair, uint i) {
    if ((PARTS & 1) != 0) {
        uint at = tile_of_four(p.slot_of[pair], i, 4 * p.stride);
        return 16.0f * float4(((device const half4*)p.outputs)[at]);
    }
    return p.outputs[pair * p.stride + i];
}

// Group `i` of the row's sum.
float4 mixed(constant Push& p, uint row, float gate, uint i) {
    float4 sum = 0.0f;
    if ((PARTS & 2) != 0) {
        float4 shared_value;
        if ((PARTS & 8) != 0) {
            uint at = tile_of_four(row, i, 4 * p.stride);
            shared_value = 16.0f * float4(((device const half4*)p.shared_out)[at]);
        } else {
            shared_value = p.shared_out[row * p.stride + i];
        }
        sum = gate * shared_value;
    }
    for (uint j = 0; j < p.used; j++) {
        uint pair = row * p.used + j;
        float weight = (PARTS & 64) != 0 ? 1.0f : p.weights[pair];
        sum += weight * put_out(p, pair, i);
    }
    if ((PARTS & 2) != 0) {
        sum *= p.shared_scale;
    }
    return sum;
}

kernel void run(constant Push& p [[buffer(0)]],
                uint3 group [[threadgroup_position_in_grid]],
                uint index [[thread_index_in_threadgroup]],
                uint simd [[simdgroup_index_in_threadgroup]],
                uint simds [[simdgroups_per_threadgroup]],
                uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float3 reduced[8];
    uint row = group.x;
    uint count = (p.width + 3) / 4;
    float gate = 1.0f;
    if ((PARTS & 4) != 0) {
        gate = 1.0f / (1.0f + exp(-p.shared_gates[row]));
    }
    float scale = 1.0f;
    if ((PARTS & 16) != 0) {
        float sum = 0.0f;
        for (uint i = index; i < count; i += 128) {
            float4 value = mixed(p, row, gate, i);
            sum += dot(value, value);
        }
        sum = workgroup_add(float3(sum, 0.0f, 0.0f), reduced, simd, simds, lane).x;
        scale = inverse_root(sum / float(p.width) + p.eps);
    }
    for (uint i = index; i < count; i += 128) {
        float4 value = mixed(p, row, gate, i);
        if ((PARTS & 16) != 0) {
            value *= scale * p.post[i];
        }
        uint at = row * p.stride + i;
        float4 sum = p.x[at] + p.factor * value;
        p.x[at] = sum;
        if ((PARTS & 32) != 0) {
            p.gained[at] = sum * p.next[i];
        }
    }
}
