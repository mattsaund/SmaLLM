// The activation of a feed-forward network, on rows of gates and up
// projections.

constant uint KIND [[function_constant(1)]];
// Without up projections, they count as ones.
constant uint GATED [[function_constant(2)]];
// Both are still to be scaled by the row's norm.
constant uint SCALED [[function_constant(3)]];
// Everything is tiles.
constant uint TILED [[function_constant(4)]];

// The results may take the place of the gates that they are made of.
struct Push {
    device const float4* gate;
    device const float4* up;
    device float4* result;
    device const float* scales;
    packed_float4 parameters;
    // Groups of four elements in a row, and rows that share a scale: the
    // pairs of a row and its experts.
    uint count;
    uint per_scale;
};

kernel void run(constant Push& p [[buffer(0)]],
                uint3 group [[threadgroup_position_in_grid]],
                uint index [[thread_index_in_threadgroup]]) {
    uint at = group.x * 128 + index;
    if (at >= p.count) {
        return;
    }
    float4 parameters = float4(p.parameters);
    if (TILED != 0) {
        at = tile_of_four(group.y, at, 4 * p.count);
        float4 g = 16.0f * float4(((device const half4*)p.gate)[at]);
        float4 u = 1.0f;
        if (GATED != 0) {
            u = 16.0f * float4(((device const half4*)p.up)[at]);
        }
        ((device half4*)p.result)[at] = half4(activate(KIND, g, u, parameters));
        return;
    }
    float scale = SCALED != 0 ? p.scales[group.y / p.per_scale] : 1.0f;
    at += group.y * p.count;
    float4 u = GATED != 0 ? p.up[at] * scale : float4(1.0f);
    p.result[at] = activate(KIND, p.gate[at] * scale, u, parameters);
}
