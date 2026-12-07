// Puts the inputs of experts where the SIMD-group matrices read them: the
// row of each pair in the pair's slot, as tiles. Slots that hold no pair get
// zeros. Where the router's weights multiply what the experts read (Llama 4),
// they are applied here.

constant uint WEIGH [[function_constant(1)]];

struct Push {
    device const half4* rows;
    device half4* sorted;
    device const uint* order;
    device const float* weights;
    // Groups of four elements in a row, elements in a row with its padding,
    // and experts that each row chose.
    uint count;
    uint width;
    uint used;
};

kernel void run(constant Push& p [[buffer(0)]],
                uint3 group [[threadgroup_position_in_grid]],
                uint index [[thread_index_in_threadgroup]]) {
    uint i = group.x * 128 + index;
    uint slot = group.y;
    if (i >= p.count) {
        return;
    }
    uint pair = p.order[slot];
    uint to = tile_of_four(slot, i, p.width);
    if (pair == NONE) {
        p.sorted[to] = half4(0.0h);
        return;
    }
    half4 value = p.rows[tile_of_four(pair / p.used, i, p.width)];
    if (WEIGH != 0) {
        value = half4(float4(value) * p.weights[pair]);
    }
    p.sorted[to] = value;
}
