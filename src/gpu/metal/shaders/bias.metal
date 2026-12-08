// Adds a bias to the products of a batch, which are tiles. With experts, the
// vectors are sorted by expert in tiles, and each expert has a row of biases.

constant uint EXPERTS [[function_constant(1)]];

struct Push {
    device half4* rows;
    device const float4* bias;
    // Groups of four elements: in a row, and in a row with its padding.
    uint count;
    uint stride;
    // The expert of each tile of vectors, and vectors in a tile.
    device const uint* tile_expert;
    uint tile;
};

kernel void run(constant Push& p [[buffer(0)]],
                uint3 group [[threadgroup_position_in_grid]],
                uint index [[thread_index_in_threadgroup]]) {
    uint i = group.x * 128 + index;
    uint vector = group.y;
    uint first = 0;
    if (EXPERTS != 0) {
        uint expert = p.tile_expert[vector / p.tile];
        if (expert == NONE) {
            return;
        }
        // Each expert's row of biases is padded to whole groups of 32.
        first = expert * ((p.count + 7) / 8 * 8);
    }
    if (i < p.count) {
        uint at = tile_of_four(vector, i, 4 * p.stride);
        p.rows[at] = half4(float4(p.rows[at]) + p.bias[first + i] / 16.0f);
    }
}
