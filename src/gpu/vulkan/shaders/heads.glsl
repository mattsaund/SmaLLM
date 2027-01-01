// What attention and the shader that fills the cache share: the arguments,
// and how a head's query, key and value come from their projections.
//
// `chunks.glsl` says how the cache keeps keys and values. Keys that are bytes, with
// `SMALL`, were rotated before they were rounded, so queries are rotated too. With
// `PACKS` chunks that are full have 4-bit integers. Values are rotated then as well, also
// in the chunks of bytes, and sums of them are rotated back.

#include "tiles.glsl"
#include "chunks.glsl"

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
// Keys and values are 8-bit integers.
const uint SMALL = 1048576;
// Besides, the chunks that are full may be 4-bit integers.
const uint PACKS = 2097152;

// Some drivers get tanh of large numbers wrong.
float soft_capped(float value, float cap) {
    return cap * tanh(clamp(value / cap, -20.0, 20.0));
}

bool has(uint flag) {
    return (FLAGS & flag) != 0;
}

const uint WIDTH = 128;
// Elements of a head that an invocation makes.
const uint ROUNDS = (DIM + WIDTH - 1) / WIDTH;
// Keys are rotated in blocks of so many elements: the largest power of two that
// divides their length, up to 256. Those that values are read out of are not, unless
// their chunks are packed.
const uint TWOS = DIM & (~DIM + 1);
const bool TURNS = (FLAGS & PACKS) != 0
    || ((FLAGS & SMALL) != 0 && (FLAGS & VALUES_ARE_KEYS) == 0);
const uint TURN = TURNS ? (TWOS > 256 ? 256 : TWOS) : 1;
// By what the queries of `attend_many.comp` are smaller than they would be, so
// that their products with keys fit into half floats: the largest is 65504. Raw
// scores reach 133354 in Pythia 160M and 231072 in Phi-2.
const float HEADROOM = 64.0;
// Products of rotated vectors are `TURN` times too large. The keys of `attend_many.comp`
// are divided by this much of it, and the queries by the rest. It is a power of two near
// the root, which changes nothing about how half floats round the keys. What many
// elements have in common then still cancels out.
const float KEY_SHARE = TURN >= 256 ? 16.0 : TURN >= 64 ? 8.0 : TURN >= 16 ? 4.0 : TURN >= 4 ? 2.0 : 1.0;

layout(buffer_reference, scalar, buffer_reference_align = 16) restrict writeonly buffer ChunkOut {
    uvec4 at[];
};
layout(buffer_reference, scalar, buffer_reference_align = 8) restrict readonly buffer Table {
    Quads at[];
};
// The same as numbers, whose lowest bit says whether a chunk is packed.
layout(buffer_reference, scalar, buffer_reference_align = 8) restrict readonly buffer Addresses {
    uvec2 at[];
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

// What workgroups that share the context of a row's head leave for each other:
// their sums, and how many of them are done.
layout(buffer_reference, scalar, buffer_reference_align = 4) coherent buffer Sums {
    float at[];
};
layout(buffer_reference, scalar, buffer_reference_align = 4) coherent buffer Counts {
    uint at[];
};

// What few models need, and what has no more room in the parameters.
layout(buffer_reference, scalar, buffer_reference_align = 8) restrict readonly buffer Rare {
    Floats q_scales;
    Floats k_scales;
    Floats sinks;
    Floats gates;
    float limit;
    float softcap;
    // The steepest slope of `ALIBI`'s.
    float alibi;
    uint unused;
    Sums kept;
    Counts counts;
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
    // Workgroups that share a context at most.
    uint most_parts;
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

// A chunk of the cache of a layer.
struct Chunk {
    Quads at;
    bool packed;
};

Chunk chunk_of(Row row, uint index) {
    uvec2 address = Addresses(row.table).at[layer * row.stride + index];
    return Chunk(Quads(uvec2(address.x & ~1u, address.y)), has(PACKS) && (address.x & 1) != 0);
}

// Compilers do not see that a chunk in a variable is never packed without the flag, and keep
// code for it that takes registers.
bool is_packed(Chunk chunk) {
    return has(PACKS) && chunk.packed;
}

// The keys and values that a chunk has, one for each head.
uint all_parts() {
    return has(VALUES_ARE_KEYS) ? kv_heads : 2 * kv_heads;
}

// A head's values are in a chunk as if they were the keys of one more.
uint value_part(uint kv_head) {
    return has(VALUES_ARE_KEYS) ? kv_head : kv_heads + kv_head;
}

// The same for its value.
uint value_at(uint kv_head, uint slot, uint quad) {
    return key_at(value_part(kv_head), slot, quad);
}

// Where the scale of a group of elements is with `SMALL`, in floats: of the key
// for `slot` of head `part`, which may be the value of a head.
uint scale_at(uint part, uint slot, uint group) {
    return scale_of(all_parts(), part, slot, group);
}

// Where the queries of a head for the 16 rows around `row` start, among those
// that `query.comp` makes.
uint query_quads(uint head, uint row) {
    uint padded_rows = (rows_in_batch + 63) / 64 * 64;
    return (head * padded_rows + row / 16 * 16) * ROW_QUADS;
}

// The key and the value of one position. With `SMALL` there is room for a query
// behind the key, so that both can be rotated at once, and with `PACKS` for the value
// behind that.
shared float new_key[(FLAGS & PACKS) != 0 ? 3 * DIM : (FLAGS & SMALL) != 0 ? 2 * DIM : DIM];
shared float new_value[DIM];
// With `SMALL`, the scales of the key and then those of the value.
shared float new_scales[2 * GROUPS];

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

// Rotates the elements from `first` to `end` of `new_key`: whole blocks, in which
// element i becomes the sum of all elements j, with a minus where i & j has an odd
// number of bits. Three of these bits are done at a time. All invocations take
// part, and what they read has to be there.
void turn_rows(uint first, uint end) {
    const uint rounds = (((FLAGS & PACKS) != 0 ? 3 : 2) * DIM + WIDTH - 1) / WIDTH;
    [[unroll]] for (uint apart = 1; apart < TURN; apart *= 8) {
        uint count = min(TURN / apart, 8);
        float sums[rounds];
        [[unroll]] for (uint n = 0; n < rounds; n++) {
            uint j = first + gl_LocalInvocationIndex + n * WIDTH;
            sums[n] = 0.0;
            if (j < end) {
                uint own = j / apart % count;
                for (uint i = 0; i < count; i++) {
                    float value = new_key[j - own * apart + i * apart];
                    sums[n] += (bitCount(i & own) & 1) == 0 ? value : -value;
                }
            }
        }
        barrier();
        [[unroll]] for (uint n = 0; n < rounds; n++) {
            uint j = first + gl_LocalInvocationIndex + n * WIDTH;
            if (j < end) {
                new_key[j] = sums[n];
            }
        }
        barrier();
    }
}

// Takes the new value from `new_key`, where it was rotated from element `first` on.
void take_turned_value(uint first) {
    if (has(PACKS)) {
        [[unroll]] for (uint n = 0; n < ROUNDS; n++) {
            uint j = gl_LocalInvocationIndex + n * WIDTH;
            if (j < DIM) {
                new_value[j] = new_key[first + j];
            }
        }
        barrier();
    }
}

// Makes the scales of the new key and value, which have to be there. A group's
// largest number becomes 127.
void scale_rows() {
    uint group = gl_LocalInvocationIndex;
    if (group < 2 * GROUPS) {
        float most = 0.0;
        for (uint i = 0; i < GROUP; i++) {
            uint j = group % GROUPS * GROUP + i;
            if (j < DIM) {
                most = max(most, abs(group < GROUPS ? new_key[j] : new_value[j]));
            }
        }
        new_scales[group] = most / 127.0;
    }
    barrier();
}

// Eight elements of the new key, or of the new value, as bytes.
uvec2 rounded(bool of_key, uint quad) {
    float scale = new_scales[(of_key ? 0 : GROUPS) + quad / 4];
    float inverse = scale > 0.0 ? 1.0 / scale : 0.0;
    uvec2 result = uvec2(0);
    for (uint i = 0; i < 8; i++) {
        uint j = 8 * quad + i;
        if (j < DIM) {
            float value = of_key ? new_key[j] : new_value[j];
            result[i / 4] |= (uint(int(roundEven(value * inverse))) & 255u) << (8 * (i % 4));
        }
    }
    return result;
}

// Writes eight rounded elements of the new key and value to the cache, and the scales
// of every fourth of them.
void keep_rounded(EightsOut chunk, uint kv_head, uint slot, uint quad, uvec2 key, uvec2 value) {
    chunk.at[key_at(kv_head, slot, quad)] = key;
    if (!has(VALUES_ARE_KEYS)) {
        chunk.at[value_at(kv_head, slot, quad)] = value;
    }
    if (quad % 4 == 0) {
        uint group = quad / 4;
        Output(chunk).at[scale_at(kv_head, slot, group)] = new_scales[group];
        if (!has(VALUES_ARE_KEYS)) {
            Output(chunk).at[scale_at(kv_heads + kv_head, slot, group)]
                = new_scales[GROUPS + group];
        }
    }
}

