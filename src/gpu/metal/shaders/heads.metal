// What attention and the shader that fills the cache share: the arguments,
// and how a head's query, key and value come from their projections.
//
// The cache of a layer is a list of chunks of 256 positions. A chunk has the
// keys of all heads and then their values, one head after another, as tiles
// of 16 positions by 16 elements (`tiles.metal`). Rows are padded to whole
// tiles, and what was not written is zero.

constant uint DIM [[function_constant(1)]];
// Elements that rotate.
constant uint ROPE [[function_constant(2)]];
constant uint FLAGS [[function_constant(3)]];

// The flags, as `heads.glsl` describes them.
constant uint PAIRS = 1;
constant uint FUSED = 2;
constant uint HEAD_NORM = 4;
constant uint ROW_NORM = 8;
constant uint NORM_AFTER = 16;
constant uint VALUE_NORM = 32;
constant uint SCALED = 64;
constant uint CLAMP = 128;
constant uint SOFTCAP = 256;
constant uint SINKS = 512;
constant uint HEAD_GATES = 1024;
constant uint GATES = 2048;
constant uint BOTH_WAYS = 4096;
constant uint CHUNKED = 8192;
constant uint TEMPERATURE = 16384;
constant uint HALVES = 32768;
constant uint TILED = 65536;
constant uint OWN_GAINS = 131072;

bool has(uint flag) {
    return (FLAGS & flag) != 0;
}

constant uint WIDTH = 128;
// The widest head there is.
constant uint MOST = 256;
// Tiles that a key or a value goes across, and its groups of eight elements.
constant uint TILES = (DIM + 15) / 16;
constant uint ROW_EIGHTS = 2 * TILES;
// Elements of a head that a thread makes.
constant uint ROUNDS = (DIM + WIDTH - 1) / WIDTH;

// Where a chunk of the cache is.
struct Chunk {
    device half* at;
};

// Where a row of the batch stands.
struct Row {
    device const Chunk* table;
    // Chunks from one layer's entries in the table to the next.
    uint stride;
    uint position;
    // One past the last position there is.
    uint end;
    float temperature;
    // The first position that it sees: that of its window in an encoder, of its
    // text where a batch has several, and zero elsewhere. `window` says how far
    // back from it the rows of a layer see.
    uint first;
};

// What few models need.
struct Rare {
    device const float* q_scales;
    device const float* k_scales;
    device const float* sinks;
    device const float* gates;
    float limit;
    float softcap;
    ulong unused;
};

struct Push {
    device const float* q;
    device const float* k;
    device const float* v;
    device float* result;
    device const Row* rows;
    device const float* rope;
    device const float* scales;
    device const float* q_gain;
    device const float* k_gain;
    device const Rare* rare;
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
    // Workgroups that share a context. It is always one here.
    uint most_parts;
};

// The chunk of a row's cache that a position is in.
device half* chunk_of(constant Push& p, Row row, uint chunk) {
    return row.table[p.layer * row.stride + chunk].at;
}

float soft_capped(float value, float cap) {
    return cap * tanh(clamp(value / cap, -20.0f, 20.0f));
}

// An element of a projection.
float projected(constant Push& p, device const float* from, uint row, uint width, uint column,
                float scale) {
    float value;
    if (has(TILED)) {
        value = 16.0f * float(((device const half*)from)[tile_at(row, column, width)]);
    } else {
        value = from[row * width + column];
    }
    if (has(SCALED)) {
        value *= scale;
    }
    if (has(CLAMP)) {
        value = clamp(value, -p.rare->limit, p.rare->limit);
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
float2 angle(constant Push& p, uint start, uint j) {
    uint pair = has(PAIRS) ? j >> 1 : (j < ROPE / 2 ? j : j - ROPE / 2);
    return float2(p.rope[start + 2 * pair], p.rope[start + 2 * pair + 1]);
}

float rotated(uint j, float value, float other, float2 turn) {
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
float turned(uint j, Element e, float norm, float2 turn) {
    bool gained = has(ROW_NORM) || (has(HEAD_NORM) && !has(NORM_AFTER));
    if (gained) {
        e.value *= norm * e.gain;
        e.other *= norm * e.other_gain;
    }
    return rotated(j, e.value, e.other, turn);
}

// The gate of a head's output in a row of the batch.
float head_gate(constant Push& p, uint row, uint head, float scale) {
    uint width = (p.heads + 31) / 32 * 32;
    return 1.0f / (1.0f + exp(-projected(p, p.rare->gates, row, width, head, scale)));
}

// The same for an element of the output of all heads.
float element_gate(constant Push& p, uint row, uint column, float scale) {
    float gate = projected(p, p.rare->gates, row, p.result_stride, column, scale);
    return 1.0f / (1.0f + exp(-gate));
}

// Where element `j` of a head's key for `slot` is in a chunk.
uint key_at(uint kv_head, uint slot, uint j) {
    return (kv_head * 256 + slot / 16 * 16) * 16 * TILES + (j / 16) * 256 + (slot % 16) * 16
        + j % 16;
}

// The same for its value.
uint value_at(constant Push& p, uint kv_head, uint slot, uint j) {
    return key_at(p.kv_heads + kv_head, slot, j);
}

// Where the queries of a head for the 16 rows around `row` start, among those
// that `query.metal` makes.
uint query_at(constant Push& p, uint head, uint row) {
    uint padded_rows = (p.rows_in_batch + 63) / 64 * 64;
    return (head * padded_rows + row / 16 * 16) * 16 * TILES;
}

// The first position that a row sees, and one past the last. Windows are parts of
// what the row could see without them.
uint2 visible(constant Push& p, Row row) {
    uint first = row.first;
    uint end = has(BOTH_WAYS) ? row.end : row.position + 1;
    if (p.window > 0) {
        if (has(CHUNKED)) {
            first += (row.position - first) / p.window * p.window;
        } else if (has(BOTH_WAYS)) {
            first = max(first, row.position - min(row.position, p.window / 2));
            end = min(end, row.position + p.window / 2 + 1);
        } else {
            first = max(first, row.position + 1 - min(row.position + 1, p.window));
        }
    }
    return uint2(first, end);
}
