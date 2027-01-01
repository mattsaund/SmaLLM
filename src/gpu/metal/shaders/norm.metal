// A block's output joins the hidden state, and the hidden state is
// normalized for what reads it next. Either half can be left out.
//
//     x += factor * [rms norm, gains] update
//     out = norm(x) * gain + bias
//
// Or only the gains are applied: `out = x * gain`. Without an update, `out`
// may be times `factor` instead, and be `x` itself: MiniMax-01's residuals
// join the normalized hidden state.

// 1: an update is added. 2: it is normalized first. 4: `out` is written.
// 8: that norm is LayerNorm. 16: it has a bias. 32: it has gains. 64: there is
// no norm, only gains. 128: `out` is tiles. 256: `out` is times `factor`.
// 1024: the update has gains without a norm (LayerScale).
constant uint PARTS [[function_constant(1)]];
// The update is rows of floats, or it is tiles, the results of this many
// ranges of columns that are still to be added up.
constant uint RANGES [[function_constant(2)]];

struct Push {
    device float4* x;
    device const float4* update;
    device const float4* update_gain;
    device float4* result;
    device const float4* gain;
    device const float4* bias;
    uint width;
    // In groups of four.
    uint x_stride;
    uint update_stride;
    uint result_stride;
    // From one range's update to the next one's.
    uint region;
    float factor;
    float eps;
    // The same for the update's norm.
    float update_eps;
};

// Group `i` of four elements of the update of a row.
float4 updated(constant Push& p, uint row, uint i) {
    if (RANGES == 0) {
        return p.update[row * p.update_stride + i];
    }
    uint at = tile_of_four(row, i, 4 * p.update_stride);
    float4 sum = 0.0f;
    for (uint r = 0; r < RANGES; r++) {
        sum += float4(((device const half4*)p.update)[at + r * p.region]);
    }
    return 16.0f * sum;
}

// Ones for the elements of a group that are inside of the row.
float4 inside(uint i, uint width) {
    return float4(4 * i + uint4(0, 1, 2, 3) < width);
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
    uint at = row * p.x_stride;
    float update_scale = 1.0f;
    if ((PARTS & 2) != 0) {
        float sum = 0.0f;
        for (uint i = index; i < count; i += 128) {
            float4 value = updated(p, row, i);
            sum += dot(value, value);
        }
        sum = workgroup_add(float3(sum, 0.0f, 0.0f), reduced, simd, simds, lane).x;
        update_scale = inverse_root(sum / float(p.width) + p.update_eps);
    }
    float3 sums = 0.0f;
    for (uint i = index; i < count; i += 128) {
        float4 value = p.x[at + i];
        if ((PARTS & 1) != 0) {
            float4 added = updated(p, row, i);
            if ((PARTS & (2 | 1024)) != 0) {
                added *= update_scale * p.update_gain[i];
            }
            value += p.factor * added;
            p.x[at + i] = value;
        }
        sums.x += dot(value, value);
        sums.y += dot(value, inside(i, p.width));
    }
    if ((PARTS & 4) == 0) {
        return;
    }
    // Every thread reads back only what it wrote itself.
    float mean = 0.0f;
    float scale = 1.0f;
    if ((PARTS & 8) != 0) {
        mean = workgroup_add(sums, reduced, simd, simds, lane).y / float(p.width);
        float spread = 0.0f;
        for (uint i = index; i < count; i += 128) {
            float4 value = (p.x[at + i] - mean) * inside(i, p.width);
            spread += dot(value, value);
        }
        spread = workgroup_add(float3(spread, 0.0f, 0.0f), reduced, simd, simds, lane).x;
        scale = inverse_root(spread / float(p.width) + p.eps);
    } else if ((PARTS & 64) == 0) {
        sums = workgroup_add(sums, reduced, simd, simds, lane);
        scale = inverse_root(sums.x / float(p.width) + p.eps);
    }
    for (uint i = index; i < count; i += 128) {
        float4 value = (p.x[at + i] - mean) * scale;
        if ((PARTS & 32) != 0) {
            value *= p.gain[i];
        }
        if ((PARTS & 16) != 0) {
            value += p.bias[i];
        }
        if ((PARTS & 8) != 0) {
            value *= inside(i, p.width);
        }
        if ((PARTS & 256) != 0) {
            value *= p.factor;
        }
        if ((PARTS & 128) != 0) {
            ((device half4*)p.result)[tile_of_four(row, i, 4 * p.result_stride)] = half4(value);
        } else {
            p.result[row * p.result_stride + i] = value;
        }
    }
}
