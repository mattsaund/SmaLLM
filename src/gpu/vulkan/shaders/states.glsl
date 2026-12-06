// What the shaders of the convolutions and recurrent blocks share: where the
// conversation of each row of the batch keeps its states, and how they read
// the projections that come before them.
//
// A conversation's rows follow each other in the batch. The states are in
// the layout of the CPU's (`device/states.rs`), so they are read and written
// one float at a time, which neighbors in a subgroup take together.

#include "tiles.glsl"

// Where a row of the batch stands in its conversation.
struct Part {
    // The conversation's states on this device.
    Output state;
    // The row of the batch where its rows begin, and how many there are.
    uint first;
    uint count;
    // The position of this row.
    uint position;
    uint spare;
};
layout(buffer_reference, scalar, buffer_reference_align = 8) restrict readonly buffer Parts {
    Part at[];
};

layout(buffer_reference, scalar, buffer_reference_align = 8) restrict writeonly buffer PairsOut {
    uvec2 at[];
};

// An element of a projection: rows of floats `stride` apart, or, when
// `tiled`, tiles of half floats `stride` wide that the matrix units made 16
// times smaller.
float projected(Floats from, bool tiled, uint row, uint column, uint stride) {
    if (tiled) {
        uint at = tile_at(row, column, stride);
        return 16.0 * unpackHalf2x16(Words(from).at[at / 2])[at & 1];
    }
    return from.at[row * stride + column];
}

// Four elements of a row of what a projection reads: floats `stride` apart,
// or tiles of half floats `stride` wide when `tiled`. Group `i` of four.
void put4(Output to, bool tiled, uint row, uint i, uint stride, vec4 value) {
    if (tiled) {
        PairsOut(to).at[tile_of_four(row, i, stride)] = packed4(value);
        return;
    }
    [[unroll]] for (uint e = 0; e < 4; e++) {
        to.at[row * stride + 4 * i + e] = value[e];
    }
}

float silu(float x) {
    return x / (1.0 + exp(-x));
}

float sigmoid(float x) {
    return 1.0 / (1.0 + exp(-x));
}

// `ln(1 + e^x)`, which large inputs leave as they are.
float softplus(float x) {
    return max(x, 0.0) + log(1.0 + exp(-abs(x)));
}
