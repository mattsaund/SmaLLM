// Adds a bias to the products of a batch, which are tiles.

struct Push {
    device half4* rows;
    device const float4* bias;
    // Groups of four elements: in a row, and in a row with its padding.
    uint count;
    uint stride;
};

kernel void run(constant Push& p [[buffer(0)]],
                uint3 group [[threadgroup_position_in_grid]],
                uint index [[thread_index_in_threadgroup]]) {
    uint i = group.x * 128 + index;
    if (i < p.count) {
        uint at = tile_of_four(group.y, i, 4 * p.stride);
        p.rows[at] = half4(float4(p.rows[at]) + p.bias[i] / 16.0f);
    }
}
