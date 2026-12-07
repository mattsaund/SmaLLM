// What the shaders of the convolutions and recurrent blocks share: where the
// conversation of each row of the batch keeps its states, and how they read
// the projections that come before them.
//
// A conversation's rows follow each other in the batch. The states are in
// the layout of the CPU's (`device/states.rs`), so they are read and written
// one float at a time, which neighbors in a SIMD group take together.

// Where a row of the batch stands in its conversation.
struct Part {
    // The conversation's states on this device.
    device float* state;
    // The row of the batch where its rows begin, and how many there are.
    uint first;
    uint count;
    // The position of this row.
    uint position;
    uint spare;
};

// An element of a projection: rows of floats `stride` apart, or, when
// `tiled`, tiles of half floats `stride` wide that the SIMD-group matrices
// made 16 times smaller.
float projected(device const float* from, bool tiled, uint row, uint column, uint stride) {
    if (tiled) {
        return 16.0f * float(((device const half*)from)[tile_at(row, column, stride)]);
    }
    return from[row * stride + column];
}

// Four elements of a row of what a projection reads: floats `stride` apart,
// or tiles of half floats `stride` wide when `tiled`. Group `i` of four.
void put4(device float* to, bool tiled, uint row, uint i, uint stride, float4 value) {
    if (tiled) {
        ((device half4*)to)[tile_of_four(row, i, stride)] = half4(value);
        return;
    }
    for (uint e = 0; e < 4; e++) {
        to[row * stride + 4 * i + e] = value[e];
    }
}

float silu(float x) {
    return x / (1.0f + exp(-x));
}

float sigmoid(float x) {
    return 1.0f / (1.0f + exp(-x));
}

// `ln(1 + e^x)`, which large inputs leave as they are.
float softplus(float x) {
    return max(x, 0.0f) + log(1.0f + exp(-abs(x)));
}
