// The scan of Mamba blocks, as `scan.metal` computes it, for many rows of a
// conversation.
//
// A thread takes a part of the state of a few channels: the same elements of
// each, so that it reads every element of B and C once for all of them. What
// every row of the batch brings is staged a chunk of rows at a time in
// threadgroup memory: B and C, and what each channel decays and gains by. The
// threads then go through the chunk's rows without waiting for memory, and
// keep their parts of each output's sum in threadgroup memory, which the
// outputs are added up from at the chunk's end. So no step waits for another
// thread inside a chunk.
//
// Reading threadgroup memory is what this costs most, so B and C are read
// four floats at a time: a thread's elements of the state are groups of four,
// and neighbors take neighboring groups.
//
// In Mamba 1 each element decays at its own rate. What is staged for a
// channel is then its time step, and a thread keeps the rates of its elements
// in registers.

// Rows that are staged at once.
constant uint CHUNK [[function_constant(0)]];
constant uint STATE [[function_constant(1)]];
constant uint HEAD_DIM [[function_constant(2)]];
// 1: the time steps are tiles. 2: so are B and C. 4: each element of the
// state decays at its own rate (Mamba 1).
constant uint LAYOUT [[function_constant(3)]];
// The time steps still need their bias.
constant uint BIASED [[function_constant(4)]];
// Threads that share the state of a channel, and channels that a thread
// takes. A threadgroup's channels are of one group of heads, whose B and C
// they read.
constant uint SPLIT [[function_constant(5)]];
constant uint OWN [[function_constant(6)]];

constant bool TILED_STEPS = (LAYOUT & 1) != 0;
constant bool TILED_BC = (LAYOUT & 2) != 0;
constant bool PER_ELEMENT = (LAYOUT & 4) != 0;
// Groups of four elements of the state that a thread takes, and those of a
// staged row of B or C, with the padding past the state.
constant uint QUADS = (STATE + 4 * SPLIT - 1) / (4 * SPLIT);
constant uint ROW_QUADS = QUADS * SPLIT;
constant uint CHANNELS = 128 / SPLIT * OWN;
// The most of those that `device/mixers.rs` asks for, which arrays are
// sized by: function constants cannot size them. A state that is a multiple
// of four and at most 256 floats takes at most 16 groups.
constant uint MOST_QUADS = 16;
constant uint MOST_OWN = 2;
// Floats of threadgroup memory: `Chunked::SHARED` in `device/mixers.rs`.
constant uint SHARED = 6144;

struct Push {
    device const float* signal;
    device const float* steps;
    device const float* step_bias;
    device const float* bc;
    device const float* a;
    device const float* d;
    device float* y;
    device const Part* parts;
    uint signal_stride;
    uint step_stride;
    uint step_column;
    uint bc_stride;
    uint b_column;
    uint c_column;
    uint group_stride;
    uint inner;
    uint heads_per_group;
    uint state;
};

// Four elements of row `row` of B or C, which starts at `column`, or zeros
// past the state.
float4 four(constant Push& p, uint row, uint column, uint n) {
    float4 value = 0.0f;
    for (uint e = 0; e < 4; e++) {
        if (n + e < STATE) {
            value[e] = projected(p.bc, TILED_BC, row, column + n + e, p.bc_stride);
        }
    }
    return value;
}

// Where element `n` of channel `channel`'s state is.
uint element_at(constant Push& p, uint channel, uint n) {
    if (PER_ELEMENT) {
        return p.state + n * p.inner + channel;
    }
    return p.state + channel * STATE + n;
}

kernel void run(constant Push& p [[buffer(0)]],
                uint3 group [[threadgroup_position_in_grid]],
                uint index [[thread_index_in_threadgroup]]) {
    // B and C of each staged row; what each channel decays by, or in Mamba 1
    // its time step, and what it gains; its signal; and the parts of the
    // sums of its outputs.
    threadgroup float4 memory[SHARED / 4];
    threadgroup float4* b_rows = memory;
    threadgroup float4* c_rows = memory + CHUNK * ROW_QUADS;
    threadgroup float2* rates = (threadgroup float2*)(memory + 2 * CHUNK * ROW_QUADS);
    threadgroup float* signals = (threadgroup float*)(rates + CHUNK * CHANNELS);
    threadgroup float* sums = signals + CHUNK * CHANNELS;

    // The first of this thread's channels in the threadgroup, and its part of
    // their state.
    uint local = (index / SPLIT) * OWN;
    uint part_of_row = index % SPLIT;
    uint per_group = p.heads_per_group * HEAD_DIM;
    uint blocks = (per_group + CHANNELS - 1) / CHANNELS;
    uint group_of_heads = group.x / blocks;
    uint first_channel = group_of_heads * per_group + (group.x % blocks) * CHANNELS;
    uint end = min((group_of_heads + 1) * per_group, p.inner);
    Part part = p.parts[group.y];
    // A conversation's rows are scanned by the threadgroups of its first row.
    if (group.y != part.first) {
        return;
    }
    uint b_at = p.b_column + group_of_heads * p.group_stride;
    uint c_at = p.c_column + group_of_heads * p.group_stride;
    // Element `e` of group `v` is element (v * SPLIT + part_of_row) * 4 + e
    // of the state. Mamba 1's rates of those elements are kept beside it.
    float4 s[MOST_OWN][MOST_QUADS];
    float4 own_rates[MOST_OWN][MOST_QUADS];
    for (uint m = 0; m < OWN; m++) {
        uint channel = first_channel + local + m;
        for (uint v = 0; v < QUADS; v++) {
            uint n = (v * SPLIT + part_of_row) * 4;
            for (uint e = 0; e < 4; e++) {
                bool inside = channel < end && n + e < STATE;
                s[m][v][e] = inside ? part.state[element_at(p, channel, n + e)] : 0.0f;
                bool rated = PER_ELEMENT && inside;
                own_rates[m][v][e] = rated ? p.a[(n + e) * p.inner + channel] : 0.0f;
            }
        }
    }
    for (uint first = 0; first < part.count; first += CHUNK) {
        uint count = min(CHUNK, part.count - first);
        uint first_row = part.first + first;
        for (uint i = index; i < count * ROW_QUADS; i += 128) {
            uint row = first_row + i / ROW_QUADS;
            uint n = 4 * (i % ROW_QUADS);
            b_rows[i] = four(p, row, b_at, n);
            c_rows[i] = four(p, row, c_at, n);
        }
        for (uint i = index; i < count * CHANNELS; i += 128) {
            uint row = first_row + i / CHANNELS;
            uint c = first_channel + i % CHANNELS;
            if (c < end) {
                uint head = c / HEAD_DIM;
                float bias = BIASED != 0 ? p.step_bias[head] : 0.0f;
                float step = projected(p.steps, TILED_STEPS, row, p.step_column + head,
                                       p.step_stride);
                float delta = softplus(step + bias);
                float x = p.signal[row * p.signal_stride + c];
                float decay = PER_ELEMENT ? delta : exp(delta * p.a[head]);
                rates[i] = float2(decay, x * delta);
                signals[i] = x;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint t = 0; t < count; t++) {
            float4 b[MOST_QUADS];
            float4 c[MOST_QUADS];
            for (uint v = 0; v < QUADS; v++) {
                uint n = t * ROW_QUADS + v * SPLIT + part_of_row;
                b[v] = b_rows[n];
                c[v] = c_rows[n];
            }
            for (uint m = 0; m < OWN; m++) {
                float2 rate = rates[t * CHANNELS + local + m];
                float4 sum = 0.0f;
                for (uint v = 0; v < QUADS; v++) {
                    float4 factor = PER_ELEMENT ? exp(rate.x * own_rates[m][v]) : float4(rate.x);
                    s[m][v] = s[m][v] * factor + rate.y * b[v];
                    sum += s[m][v] * c[v];
                }
                sums[(t * CHANNELS + local + m) * SPLIT + part_of_row] =
                    (sum.x + sum.y) + (sum.z + sum.w);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint i = index; i < count * CHANNELS; i += 128) {
            uint row = first_row + i / CHANNELS;
            uint c = first_channel + i % CHANNELS;
            if (c < end) {
                float sum = 0.0f;
                for (uint k = 0; k < SPLIT; k++) {
                    sum += sums[i * SPLIT + k];
                }
                p.y[row * p.inner + c] = sum + p.d[c / HEAD_DIM] * signals[i];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for (uint m = 0; m < OWN; m++) {
        uint channel = first_channel + local + m;
        for (uint v = 0; v < QUADS; v++) {
            uint n = (v * SPLIT + part_of_row) * 4;
            for (uint e = 0; e < 4; e++) {
                if (channel < end && n + e < STATE) {
                    part.state[element_at(p, channel, n + e)] = s[m][v][e];
                }
            }
        }
    }
}
