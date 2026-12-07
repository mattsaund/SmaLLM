// Linear attention through a square matrix per head, which every token
// decays and writes to: the gated delta nets of Qwen3-Next and Qwen3.5. A
// token's query and key are scaled to unit length per head first:
//
//     decay = exp(rate * softplus(alpha + bias))
//     S     = S * decay
//     S     = S + beta * (v - S k) k^T           beta = sigmoid(its projection)
//     y     = S q / sqrt(WIDTH)
//
// Lightning attention (MiniMax-01) is the same without the norms, beta and
// the correction, with a fixed decay per head, and with no scale:
//
//     S     = S * decay + v k^T
//     y     = S q
//
// Its queries, keys and values are the SiLU of a projection, each head's
// side by side, which may be tiles.
//
// Row `i` of `S` is what the head answers for element `i` of the value. The
// rows are independent of each other, so SIMD groups take them apart: a few
// rows each, the columns spread over the threads, through every token. Both
// products of a row with the token come from the matrix before the token,
// since `S_new q = decay (S q) + gain (k . q)`.

// Elements of a head's queries, keys and values.
constant uint WIDTH [[function_constant(1)]];
// Rows of a head's matrix that a SIMD group takes.
constant uint ROWS [[function_constant(2)]];
// The betas and alphas are tiles, or in lightning attention the queries,
// keys and values.
constant uint TILED [[function_constant(3)]];
// Heads that read the same key lie next to each other (Qwen3-Next), and so
// do their betas and alphas, in one projection.
constant uint GROUPED [[function_constant(4)]];
// Lightning attention.
constant uint LIGHTNING [[function_constant(5)]];

constant uint PER_LANE = (WIDTH + 31) / 32;
// From one head's queries to the next one's.
constant uint HEAD_STRIDE = LIGHTNING != 0 ? 3 * WIDTH : WIDTH;
// The most of those that arrays are sized by, for the widest heads that
// `device/support.rs` lets through, and `DELTA_ROWS` in `device/mixers.rs`.
constant uint MOST_PER_LANE = 8;
constant uint MOST_ROWS = 4;

struct Push {
    // The convolved queries, keys and values of every row, side by side, or
    // the projection that lightning attention makes them of.
    device const float* signal;
    // What the betas and the alphas are made of.
    device const float* betas;
    device const float* alphas;
    // The rates of the decays, or in lightning attention the decays.
    device const float* rates;
    device const float* alpha_bias;
    device float* y;
    device const Part* parts;
    uint signal_stride;
    // Where the keys and the values start in a row of the signal.
    uint key_column;
    uint value_column;
    uint gate_stride;
    uint heads;
    uint key_heads;
    // Where the scan's part of the block's state starts, in floats.
    uint state;
    float unit_eps;
};

// The query and key head that head `head` reads.
uint key_head(constant Push& p, uint head) {
    if (GROUPED != 0) {
        return head / (p.heads / p.key_heads);
    }
    return head % p.key_heads;
}

// Where head `head`'s beta is in a row of the betas, and its alpha in a row
// of the alphas.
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

kernel void run(constant Push& p [[buffer(0)]],
                uint3 group [[threadgroup_position_in_grid]],
                uint simd [[simdgroup_index_in_threadgroup]],
                uint simds [[simdgroups_per_threadgroup]],
                uint lane [[thread_index_in_simdgroup]]) {
    uint rows_per_group = simds * ROWS;
    uint groups_per_head = (WIDTH + rows_per_group - 1) / rows_per_group;
    uint head = group.x / groups_per_head;
    uint first_row = (group.x % groups_per_head) * rows_per_group + simd * ROWS;
    Part part = p.parts[group.y];
    if (group.y != part.first || head >= p.heads || first_row >= WIDTH) {
        return;
    }
    uint matrix = p.state + head * WIDTH * WIDTH;
    float s[MOST_ROWS][MOST_PER_LANE];
    for (uint r = 0; r < ROWS; r++) {
        for (uint j = 0; j < PER_LANE; j++) {
            uint column = lane + j * 32;
            bool inside = first_row + r < WIDTH && column < WIDTH;
            s[r][j] = inside ? part.state[matrix + (first_row + r) * WIDTH + column] : 0.0f;
        }
    }
    uint query_at = key_head(p, head) * HEAD_STRIDE;
    uint value_at = p.value_column + head * HEAD_STRIDE;
    uint2 gate_at = gate_columns(p, head);
    float rate = p.rates[head];
    float bias = LIGHTNING != 0 ? 0.0f : p.alpha_bias[head];
    float scale = LIGHTNING != 0 ? 1.0f : rsqrt(float(WIDTH));
    for (uint t = 0; t < part.count; t++) {
        uint row = part.first + t;
        float q[MOST_PER_LANE];
        float k[MOST_PER_LANE];
        float2 squares = 0.0f;
        for (uint j = 0; j < PER_LANE; j++) {
            uint column = lane + j * 32;
            bool inside = column < WIDTH;
            q[j] = inside ? signal_at(p, row, query_at + column) : 0.0f;
            k[j] = inside ? signal_at(p, row, p.key_column + query_at + column) : 0.0f;
            squares += float2(q[j] * q[j], k[j] * k[j]);
        }
        // Queries and keys of unit length.
        float2 norms = 1.0f;
        if (LIGHTNING == 0) {
            norms = rsqrt(simd_sum(squares) + p.unit_eps);
        }
        float both = 0.0f;
        for (uint j = 0; j < PER_LANE; j++) {
            q[j] *= norms.x;
            k[j] *= norms.y;
            both += k[j] * q[j];
        }
        both = simd_sum(both);
        float beta = 1.0f;
        float decay = rate;
        if (LIGHTNING == 0) {
            beta = sigmoid(projected(p.betas, TILED != 0, row, gate_at.x, p.gate_stride));
            float alpha = projected(p.alphas, TILED != 0, row, gate_at.y, p.gate_stride);
            decay = exp(rate * softplus(alpha + bias));
        }
        for (uint r = 0; r < ROWS; r++) {
            float2 products = 0.0f;
            for (uint j = 0; j < PER_LANE; j++) {
                products += s[r][j] * float2(k[j], q[j]);
            }
            products = simd_sum(products);
            if (first_row + r >= WIDTH) {
                continue;
            }
            float v = signal_at(p, row, value_at + first_row + r);
            float gain = LIGHTNING != 0 ? v : beta * (v - decay * products.x);
            for (uint j = 0; j < PER_LANE; j++) {
                s[r][j] = s[r][j] * decay + gain * k[j];
            }
            if (lane == 0) {
                float read = decay * products.y + gain * both;
                p.y[row * p.heads * WIDTH + head * WIDTH + first_row + r] = read * scale;
            }
        }
    }
    for (uint r = 0; r < ROWS; r++) {
        for (uint j = 0; j < PER_LANE; j++) {
            uint column = lane + j * 32;
            if (first_row + r < WIDTH && column < WIDTH) {
                part.state[matrix + (first_row + r) * WIDTH + column] = s[r][j];
            }
        }
    }
}
