// Delta nets and lightning attention as `delta.metal` computes them, for many
// rows of a conversation.
//
// Four threads, a quad, take a row of a head's matrix, a quarter of its
// columns each, which stays in their registers. What every row of the batch
// brings is staged a chunk of rows at a time in threadgroup memory: queries
// and keys, of unit length in delta nets, the values of the threadgroup's
// rows, and each row's beta and decay. The threads then go through the
// chunk's rows without waiting for memory. A row's products with a key and
// a query are added up within its quad.
//
// Reading threadgroup memory is what this costs most, so it is read four
// floats at a time. A thread's columns are groups of four next to each
// other, and the four threads of a row start at different groups, so that
// what they read at once lies in different banks. Staging loads all of a
// chunk's rows at once, and makes them of unit length from threadgroup
// memory.

// Rows that are staged at once.
constant uint CHUNK [[function_constant(0)]];
constant uint WIDTH [[function_constant(1)]];
// The betas and alphas are tiles, or in lightning attention the queries,
// keys and values.
constant uint TILED [[function_constant(3)]];
// Heads that read the same key lie next to each other (Qwen3-Next), and so
// do their betas and alphas, in one projection.
constant uint GROUPED [[function_constant(4)]];
// Lightning attention.
constant uint LIGHTNING [[function_constant(5)]];

// Threads of a row of the matrix, the groups of four columns that each one
// takes, the groups of a staged row with its padding, and the rows of a
// threadgroup.
constant uint QUARTERS = 4;
constant uint QUADS = (WIDTH + 4 * QUARTERS - 1) / (4 * QUARTERS);
constant uint ROW_QUADS = QUADS * QUARTERS;
constant uint ROWS = 128 / QUARTERS;
// From one head's queries to the next one's.
constant uint HEAD_STRIDE = LIGHTNING != 0 ? 3 * WIDTH : WIDTH;
// The most groups a thread takes, for the widest heads that
// `device/support.rs` lets through, which arrays are sized by.
constant uint MOST_QUADS = 16;
// Floats of threadgroup memory: all that a threadgroup may have, which
// `delta_chunk` in `device/mixers.rs` fills.
constant uint SHARED = 8192;

struct Push {
    device const float* signal;
    device const float* betas;
    device const float* alphas;
    device const float* rates;
    device const float* alpha_bias;
    device float* y;
    device const Part* parts;
    uint signal_stride;
    uint key_column;
    uint value_column;
    uint gate_stride;
    uint heads;
    uint key_heads;
    uint state;
    float unit_eps;
};

uint key_head(constant Push& p, uint head) {
    if (GROUPED != 0) {
        return head / (p.heads / p.key_heads);
    }
    return head % p.key_heads;
}

uint2 gate_columns(constant Push& p, uint head) {
    if (GROUPED != 0) {
        uint per_key = p.heads / p.key_heads;
        uint first = (head / per_key) * 2 * per_key + head % per_key;
        return uint2(first, first + per_key);
    }
    return uint2(head, head);
}

// Element `column` of row `row` of the queries, keys and values.
float signal_at(constant Push& p, uint row, uint column) {
    if (LIGHTNING != 0) {
        return silu(projected(p.signal, TILED != 0, row, column, p.signal_stride));
    }
    return p.signal[row * p.signal_stride + column];
}

// Four floats of a row of the queries or keys, which start at `start`, or
// zeros past their width.
float4 four(constant Push& p, uint row, uint start, uint column) {
    if (column >= WIDTH) {
        return 0.0f;
    }
    return float4(signal_at(p, row, start + column), signal_at(p, row, start + column + 1),
                  signal_at(p, row, start + column + 2), signal_at(p, row, start + column + 3));
}

kernel void run(constant Push& p [[buffer(0)]],
                uint3 group [[threadgroup_position_in_grid]],
                uint index [[thread_index_in_threadgroup]],
                uint simd [[simdgroup_index_in_threadgroup]],
                uint simds [[simdgroups_per_threadgroup]],
                uint lane [[thread_index_in_simdgroup]]) {
    // The staged queries and keys, the values of the threadgroup's rows, and
    // each row's beta, decay, and the product of its key and query.
    threadgroup float4 memory[SHARED / 4];
    threadgroup float4* queries = memory;
    threadgroup float4* keys = memory + CHUNK * ROW_QUADS;
    threadgroup float4* gates = memory + 2 * CHUNK * ROW_QUADS;
    threadgroup float* values = (threadgroup float*)(gates + CHUNK);

    uint blocks = (WIDTH + ROWS - 1) / ROWS;
    uint head = group.x / blocks;
    uint first_row = (group.x % blocks) * ROWS;
    uint local = index / QUARTERS;
    uint quarter = index % QUARTERS;
    uint row_of_matrix = first_row + local;
    Part part = p.parts[group.y];
    if (group.y != part.first || head >= p.heads) {
        return;
    }
    bool works = row_of_matrix < WIDTH;
    // Where this thread's groups of columns start, and the group it reads
    // first. A bank of threadgroup memory holds every eighth group.
    uint own = quarter * QUADS;
    uint turn = (quarter * QUADS) / 8;
    uint matrix = p.state + head * WIDTH * WIDTH + row_of_matrix * WIDTH;
    float4 s[MOST_QUADS];
    for (uint j = 0; j < QUADS; j++) {
        uint column = 4 * (own + (j + turn) % QUADS);
        for (uint e = 0; e < 4; e++) {
            bool inside = works && column + e < WIDTH;
            s[j][e] = inside ? part.state[matrix + column + e] : 0.0f;
        }
    }
    uint query_at = key_head(p, head) * HEAD_STRIDE;
    uint value_at = p.value_column + head * HEAD_STRIDE + first_row;
    uint2 gate_at = gate_columns(p, head);
    float rate = p.rates[head];
    float bias = LIGHTNING != 0 ? 0.0f : p.alpha_bias[head];
    float scale = LIGHTNING != 0 ? 1.0f : rsqrt(float(WIDTH));
    for (uint first = 0; first < part.count; first += CHUNK) {
        uint count = min(CHUNK, part.count - first);
        uint first_batch_row = part.first + first;
        // Every thread loads its share of the chunk's queries, keys and
        // values at once, and a few the betas and decays.
        for (uint i = index; i < count * ROW_QUADS; i += 128) {
            uint row = first_batch_row + i / ROW_QUADS;
            uint column = 4 * (i % ROW_QUADS);
            queries[i] = four(p, row, query_at, column);
            keys[i] = four(p, row, p.key_column + query_at, column);
        }
        for (uint i = index; i < count * ROWS; i += 128) {
            uint row = first_batch_row + i / ROWS;
            uint r = i % ROWS;
            values[i] = first_row + r < WIDTH ? signal_at(p, row, value_at + r) : 0.0f;
        }
        if (index < count) {
            uint row = first_batch_row + index;
            float2 gate = float2(1.0f, rate);
            if (LIGHTNING == 0) {
                float beta = sigmoid(projected(p.betas, TILED != 0, row, gate_at.x,
                                               p.gate_stride));
                float alpha = projected(p.alphas, TILED != 0, row, gate_at.y, p.gate_stride);
                gate = float2(beta, exp(rate * softplus(alpha + bias)));
            }
            gates[index] = float4(gate, 0.0f, 0.0f);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        // Each SIMD group makes the queries and keys of some rows of unit
        // length, in delta nets, and finds the product of each pair.
        for (uint t = simd; t < count; t += simds) {
            float3 sums = 0.0f;
            for (uint j = lane; j < ROW_QUADS; j += 32) {
                float4 q = queries[t * ROW_QUADS + j];
                float4 k = keys[t * ROW_QUADS + j];
                sums += float3(dot(q, q), dot(k, k), dot(q, k));
            }
            sums = simd_sum(sums);
            float2 norms = 1.0f;
            if (LIGHTNING == 0) {
                norms = rsqrt(sums.xy + p.unit_eps);
                for (uint j = lane; j < ROW_QUADS; j += 32) {
                    queries[t * ROW_QUADS + j] *= norms.x;
                    keys[t * ROW_QUADS + j] *= norms.y;
                }
            }
            if (lane == 0) {
                gates[t].z = sums.z * norms.x * norms.y;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint t = 0; t < count; t++) {
            float2 products = 0.0f;
            float4 k[MOST_QUADS];
            for (uint j = 0; j < QUADS; j++) {
                uint at = t * ROW_QUADS + own + (j + turn) % QUADS;
                k[j] = keys[at];
                products += float2(dot(s[j], k[j]), dot(s[j], queries[at]));
            }
            products = quad_sum(products);
            float4 gate = gates[t];
            float value = values[t * ROWS + local];
            float gain = LIGHTNING != 0 ? value : gate.x * (value - gate.y * products.x);
            for (uint j = 0; j < QUADS; j++) {
                s[j] = s[j] * gate.y + gain * k[j];
            }
            if (quarter == 0 && works) {
                uint row = first_batch_row + t;
                float read = gate.y * products.y + gain * gate.z;
                p.y[row * p.heads * WIDTH + head * WIDTH + row_of_matrix] = read * scale;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for (uint j = 0; j < QUADS; j++) {
        uint column = 4 * (own + (j + turn) % QUADS);
        for (uint e = 0; e < 4; e++) {
            if (works && column + e < WIDTH) {
                part.state[matrix + column + e] = s[j][e];
            }
        }
    }
}
