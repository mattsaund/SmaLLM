// What an RMS norm scales each row by: `1 / sqrt(mean(x * x) + eps)`.

// The rows are tiles.
constant uint TILED [[function_constant(1)]];

struct Push {
    device const float4* x;
    device float* scales;
    uint width;
    // In groups of four.
    uint stride;
    float eps;
};

kernel void run(constant Push& p [[buffer(0)]],
                uint3 group [[threadgroup_position_in_grid]],
                uint index [[thread_index_in_threadgroup]],
                uint simd [[simdgroup_index_in_threadgroup]],
                uint simds [[simdgroups_per_threadgroup]],
                uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float3 reduced[8];
    uint row = group.x;
    float sum = 0.0f;
    for (uint i = index; i < p.width / 4; i += 128) {
        float4 value;
        if (TILED != 0) {
            value = 16.0f * float4(((device const half4*)p.x)[tile_of_four(row, i, 4 * p.stride)]);
        } else {
            value = p.x[row * p.stride + i];
        }
        sum += dot(value, value);
    }
    sum = workgroup_add(float3(sum, 0.0f, 0.0f), reduced, simd, simds, lane).x;
    if (index == 0) {
        p.scales[row] = inverse_root(sum / float(p.width) + p.eps);
    }
}
