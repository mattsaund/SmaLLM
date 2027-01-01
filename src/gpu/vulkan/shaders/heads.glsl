// What attention and the shader that fills the cache share: the arguments,
// and how a head's query, key and value come from their projections.
//
// The cache of a layer is a list of chunks of 256 positions. A chunk has the
// keys of all heads and then their values, one head after another, as tiles
// of 16 positions by 16 elements (`tiles.glsl`). Rows are padded to whole
// tiles, and what was not written is zero.

#include "tiles.glsl"

layout(constant_id = 1) const uint DIM = 64;
// Elements that rotate.
layout(constant_id = 2) const uint ROPE = 64;
layout(constant_id = 3) const uint FLAGS = 0;

// Neighbors rotate together, not halves.
const uint PAIRS = 1;
// The rows' own keys and values come from their projections, not the cache.
const uint FUSED = 2;
// Queries and keys are RMS-normalized per head.
const uint HEAD_NORM = 4;
// The same over all heads: the scales are given.
const uint ROW_NORM = 8;
// The head norm comes after the rotation.
const uint NORM_AFTER = 16;
// Values are RMS-normalized per head, without gains.
const uint VALUE_NORM = 32;
// The projections are still to be scaled by the row's norm.
const uint SCALED = 64;
const uint CLAMP = 128;
const uint SOFTCAP = 256;
const uint SINKS = 512;
// The output of each head, or each of its elements, has a gate.
const uint HEAD_GATES = 1024;
const uint GATES = 2048;
// Tokens attend to all positions, not only to earlier ones. The ends of rows
// say how far, and a window is centered on each.
const uint BOTH_WAYS = 4096;
// A window is the part of the context that the position falls in.
const uint CHUNKED = 8192;
// Queries are scaled by the row's temperature.
const uint TEMPERATURE = 16384;
// The result is tiles.
const uint HALVES = 32768;
// Projections are tiles.
const uint TILED = 65536;
// Each head has gains of its own.
const uint OWN_GAINS = 131072;
// The values are the keys, of which only a part is read (latent attention).
// The cache has no values then, and nothing writes them.
const uint VALUES_ARE_KEYS = 262144;
// Scores fall with the distance between the query's position and the key's,
// by a slope of each head's own (ALiBi).
const uint ALIBI = 524288;

// Some drivers get tanh of large numbers wrong.
float soft_capped(float value, float cap) {
    return cap * tanh(clamp(value / cap, -20.0, 20.0));
}

bool has(uint flag) {
    return (FLAGS & flag) != 0;
}

const uint WIDTH = 128;
// Tiles that a key or a value goes across, and its quads with its padding.
const uint TILES = (DIM + 15) / 16;
const uint ROW_QUADS = 2 * TILES;
// Elements of a head that an invocation makes.
const uint ROUNDS = (DIM + WIDTH - 1) / WIDTH;

layout(buffer_reference, scalar, buffer_reference_align = 16) restrict writeonly buffer ChunkOut {
    uvec4 at[];
};
layout(buffer_reference, scalar, buffer_reference_align = 8) restrict readonly buffer Table {
    Quads at[];
};

// Where a row of the batch stands.
struct Row {
    Table table;
    // Chunks from one layer's entries in the table to the next.
    uint stride;
    uint position;
    // One past the last position that the row sees: the next one, or the end
    // of its part where rows attend both ways.
    uint end;
    float temperature;
    // The first position that it sees: that of its window in an encoder, of its
    // text where a batch has several, and zero elsewhere. `window` says how far
    // back from it the rows of a layer see.
    uint first;
};
layout(buffer_reference, scalar, buffer_reference_align = 8) restrict readonly buffer Rows {
    Row at[];
};

// What few models need.
layout(buffer_reference, scalar, buffer_reference_align = 8) restrict readonly buffer Rare {
    Floats q_scales;
    Floats k_scales;
    Floats sinks;
    Floats gates;
    float limit;
    float softcap;
    // The steepest slope of `ALIBI`'s.
    float alibi;
};

layout(push_constant, scalar) uniform Push {
    Floats q;
    Floats k;
    Floats v;
    Output result;
    Rows rows;
    Floats rope;
    Floats scales;
    Floats q_gain;
    Floats k_gain;
    Rare rare;
    uint q_stride;
    uint k_stride;
    uint result_stride;
    uint heads;
    uint kv_heads;
    uint layer;
    uint window;
    uint first_row;
    float attention_scale;
    float eps;
    // Rows that are attended for.
    uint rows_in_batch;
};

// What a score of `head` loses for each position between the query and the
// key with `ALIBI`: powers of two, as `distance.rs` makes them.
float alibi_slope(uint head) {
    uint n = 1u << findMSB(heads);
    float steepest = rare.alibi;
    if (head < n) {
        return exp2(-steepest / float(n) * float(head + 1));
    }
    return exp2(-steepest / float(2 * n) * float(2 * (head - n) + 1));
}

// An element of a projection.
float projected(Floats from, uint row, uint width, uint column, float scale) {
    float value;
    if (has(TILED)) {
        uint at = tile_at(row, column, width);
        value = 16.0 * unpackHalf2x16(Words(from).at[at / 2])[at & 1];
    } else {
        value = from.at[row * width + column];
    }
    if (has(SCALED)) {
        value *= scale;
    }
    if (has(CLAMP)) {
        value = clamp(value, -rare.limit, rare.limit);
    }
    return value;
}

// The element that rotates together with element `j`.
uint partner(uint j) {
    if (has(PAIRS)) {
        return j ^ 1;
    }
    return j < ROPE / 2 ? j + ROPE / 2 : j - ROPE / 2;
}

// Whether element `j` is the first of the two.
bool leads(uint j) {
    return has(PAIRS) ? (j & 1) == 0 : j < ROPE / 2;
}

// The cosine and sine for element `j`.
vec2 angle(uint start, uint j) {
    uint pair = has(PAIRS) ? j >> 1 : (j < ROPE / 2 ? j : j - ROPE / 2);
    return vec2(rope.at[start + 2 * pair], rope.at[start + 2 * pair + 1]);
}

float rotated(uint j, float value, float other, vec2 turn) {
    if (j >= ROPE) {
        return value;
    }
    return leads(j) ? value * turn.x - other * turn.y : other * turn.y + value * turn.x;
}

// An element of a query or a key on its way: its projection, that of the
// element it rotates with, and their gains.
struct Element {
    float value;
    float other;
    float gain;
    float other_gain;
};

// Applies the norm to an element, given what the norm scales by, and rotates
// it. A norm after the rotation is applied by the caller.
float turned(uint j, Element e, float norm, vec2 turn) {
    bool gained = has(ROW_NORM) || (has(HEAD_NORM) && !has(NORM_AFTER));
    if (gained) {
        e.value *= norm * e.gain;
        e.other *= norm * e.other_gain;
    }
    return rotated(j, e.value, e.other, turn);
}

// The gate of a head's output in a row of the batch, whose gates are padded
// like every row.
float head_gate(uint row, uint head, float scale) {
    uint width = (heads + 31) / 32 * 32;
    Floats gates = rare.gates;
    return 1.0 / (1.0 + exp(-projected(gates, row, width, head, scale)));
}

// The same for an element of the output of all heads.
float element_gate(uint row, uint column, float scale) {
    Floats gates = rare.gates;
    return 1.0 / (1.0 + exp(-projected(gates, row, result_stride, column, scale)));
}

// Where a pair of elements of the result is, as tiles.
uint result_pair(uint row, uint column) {
    return tile_at(row, column, result_stride) / 2;
}

// Where a quad of a head's key for `slot` is in a chunk.
uint key_at(uint kv_head, uint slot, uint quad) {
    return (kv_head * 256 + slot / 16 * 16) * ROW_QUADS + (quad / 2) * 32 + (slot % 16) * 2
        + quad % 2;
}

// The same for its value.
uint value_at(uint kv_head, uint slot, uint quad) {
    return key_at(has(VALUES_ARE_KEYS) ? kv_head : kv_heads + kv_head, slot, quad);
}

// Where the queries of a head for the 16 rows around `row` start, among those
// that `query.comp` makes.
uint query_quads(uint head, uint row) {
    uint padded_rows = (rows_in_batch + 63) / 64 * 64;
    return (head * padded_rows + row / 16 * 16) * ROW_QUADS;
}

// The key and the value of one position.
shared float new_key[DIM];
shared float new_value[DIM];

uvec4 packed_key(uint quad) {
    uvec4 result = uvec4(0);
    [[unroll]] for (uint i = 0; i < 4; i++) {
        uint j = 8 * quad + 2 * i;
        if (j < DIM) {
            result[i] = packHalf2x16(vec2(new_key[j], j + 1 < DIM ? new_key[j + 1] : 0.0));
        }
    }
    return result;
}

uvec4 packed_value(uint quad) {
    uvec4 result = uvec4(0);
    [[unroll]] for (uint i = 0; i < 4; i++) {
        uint j = 8 * quad + 2 * i;
        if (j < DIM) {
            result[i] = packHalf2x16(vec2(new_value[j], j + 1 < DIM ? new_value[j + 1] : 0.0));
        }
    }
    return result;
}

vec4 low_half(uvec4 quad) {
    return vec4(unpackHalf2x16(quad.x), unpackHalf2x16(quad.y));
}

vec4 high_half(uvec4 quad) {
    return vec4(unpackHalf2x16(quad.z), unpackHalf2x16(quad.w));
}
