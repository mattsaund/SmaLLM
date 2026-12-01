// Attention. A threadgroup does one query head of one row.
//
// It takes the visible positions a chunk at a time: scores them, turns the
// scores into weights that are right up to a common factor, and adds the
// weighted values up. When a chunk raises the largest score, what was added
// up so far is scaled down to match. So nothing but the sums is kept from
// one chunk to the next, however long the context is.
//
// The row's own position is left out of the chunks and comes last, since its
// key and value may not have reached the cache yet.

// Groups of four elements, and shares of the positions of a chunk: a thread
// adds up one group of the values of those that leave its share when divided
// by the number of shares.
constant uint FOURS = (DIM + 3) / 4;
constant uint SHARES = WIDTH / FOURS;

kernel void run(constant Push& p [[buffer(0)]],
                uint3 group [[threadgroup_position_in_grid]],
                uint index [[thread_index_in_threadgroup]],
                uint simd [[simdgroup_index_in_threadgroup]],
                uint simds [[simdgroups_per_threadgroup]],
                uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float3 reduced[8];
    threadgroup float query[MOST];
    threadgroup float own_key[MOST];
    threadgroup float own_value[MOST];
    threadgroup float weights[256];
    threadgroup float4 parts[WIDTH];

    uint batch_row = group.y;
    uint at_row = p.first_row + batch_row;
    uint head = group.x;
    uint sharing = p.heads / p.kv_heads;
    uint kv_head = head / sharing;

    // Everything that the row's own query, key and value are made of.
    Row row = p.rows[at_row];
    float scale = has(SCALED) ? p.scales[at_row] : 1.0f;
    uint q_at = head * DIM;
    uint k_at = kv_head * DIM;
    bool apart = has(ROW_NORM) || has(OWN_GAINS);
    uint q_gain_at = apart ? head * DIM : 0;
    uint k_gain_at = apart ? kv_head * DIM : 0;
    bool gained = has(ROW_NORM) || has(HEAD_NORM);
    Element new_query[2];
    Element key[2];
    float value[2];
    float2 turn[2];
    float3 squares = 0.0f;
    for (uint n = 0; n < ROUNDS; n++) {
        uint j = index + n * WIDTH;
        new_query[n] = Element{0.0f, 0.0f, 1.0f, 1.0f};
        key[n] = Element{0.0f, 0.0f, 1.0f, 1.0f};
        value[n] = 0.0f;
        turn[n] = float2(1.0f, 0.0f);
        if (j < DIM) {
            uint other = j < ROPE ? partner(j) : j;
            new_query[n].value = projected(p, p.q, batch_row, p.q_stride, q_at + j, scale);
            new_query[n].other = projected(p, p.q, batch_row, p.q_stride, q_at + other, scale);
            if (gained) {
                new_query[n].gain = p.q_gain[q_gain_at + j];
                new_query[n].other_gain = p.q_gain[q_gain_at + other];
            }
            if (j < ROPE) {
                turn[n] = angle(p, at_row * ROPE, j);
            }
            float counted = new_query[n].value;
            if (has(NORM_AFTER)) {
                counted = rotated(j, new_query[n].value, new_query[n].other, turn[n]);
            }
            squares.x += counted * counted;
            if (has(FUSED)) {
                key[n].value = projected(p, p.k, at_row, p.k_stride, k_at + j, scale);
                key[n].other = projected(p, p.k, at_row, p.k_stride, k_at + other, scale);
                if (gained) {
                    key[n].gain = p.k_gain[k_gain_at + j];
                    key[n].other_gain = p.k_gain[k_gain_at + other];
                }
                value[n] = projected(p, p.v, at_row, p.k_stride, k_at + j, scale);
                counted = key[n].value;
                if (has(NORM_AFTER)) {
                    counted = rotated(j, key[n].value, key[n].other, turn[n]);
                }
                squares.y += counted * counted;
                squares.z += value[n] * value[n];
            }
        }
    }
    float3 norms = 1.0f;
    if (has(HEAD_NORM) || (has(VALUE_NORM) && has(FUSED))) {
        squares = workgroup_add(squares, reduced, simd, simds, lane);
        norms = rsqrt(squares / float(DIM) + p.eps);
    }
    if (has(ROW_NORM)) {
        norms.x = p.rare->q_scales[batch_row];
        norms.y = has(FUSED) ? p.rare->k_scales[at_row] : 1.0f;
    }
    float factor = p.attention_scale;
    if (has(TEMPERATURE)) {
        factor *= row.temperature;
    }
    // Its own key and value join the cache. Every head that reads them makes
    // them, and the first one writes them.
    uint position = row.position;
    uint own_chunk = position / 256;
    uint own_slot = position % 256;
    device half* chunk = chunk_of(p, row, own_chunk);
    for (uint n = 0; n < ROUNDS; n++) {
        uint j = index + n * WIDTH;
        if (j < DIM) {
            float made = turned(j, new_query[n], norms.x, turn[n]);
            if (has(HEAD_NORM) && has(NORM_AFTER)) {
                made *= norms.x * new_query[n].gain;
            }
            query[j] = made * factor;
            half new_key;
            half new_value;
            if (has(FUSED)) {
                made = turned(j, key[n], norms.y, turn[n]);
                if (has(HEAD_NORM) && has(NORM_AFTER)) {
                    made *= norms.y * key[n].gain;
                }
                new_key = half(made);
                new_value = half(has(VALUE_NORM) ? value[n] * norms.z : value[n]);
                if (head % sharing == 0) {
                    chunk[key_at(kv_head, own_slot, j)] = new_key;
                    chunk[value_at(p, kv_head, own_slot, j)] = new_value;
                }
            } else {
                new_key = chunk[key_at(kv_head, own_slot, j)];
                new_value = chunk[value_at(p, kv_head, own_slot, j)];
            }
            own_key[j] = float(new_key);
            own_value[j] = float(new_value);
        } else if (j < MOST) {
            query[j] = 0.0f;
            own_key[j] = 0.0f;
            own_value[j] = 0.0f;
        }
    }
    // Rows of one conversation need each other's keys in the cache. Then this
    // runs twice, and the first time ends here.
    if (has(FUSED) && p.rows_in_batch == 0) {
        return;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint2 range = visible(p, row);
    uint first = range.x;
    uint end = range.y;

    uint column = index % FOURS;
    uint share = index / FOURS;
    float4 sum = 0.0f;
    float weight_sum = 0.0f;
    float own_weight = 0.0f;
    float top = -1e30f;
    if (has(SINKS)) {
        top = p.rare->sinks[head];
        weight_sum = index == 0 ? 1.0f : 0.0f;
    }

    for (uint c = first / 256; c <= (end - 1) / 256; c++) {
        chunk = chunk_of(p, row, c);
        uint start = c * 256;
        uint low = max(first, start) - start;
        uint high = min(end - start, 256u);

        // Scores of two positions each.
        float score[2];
        for (uint n = 0; n < 2; n++) {
            uint slot = index + n * WIDTH;
            float dotted = 0.0f;
            score[n] = -1e30f;
            // What is not seen is not loaded.
            if (slot < low || slot >= high) {
                continue;
            }
            if (c == own_chunk && slot == own_slot) {
                for (uint j = 0; j < DIM; j++) {
                    dotted += own_key[j] * query[j];
                }
            } else {
                for (uint tile = 0; tile < TILES; tile++) {
                    device const half4* keys =
                        (device const half4*)(chunk + key_at(kv_head, slot, 16 * tile));
                    for (uint i = 0; i < 4; i++) {
                        uint j = 16 * tile + 4 * i;
                        float4 wanted = float4(query[j], query[j + 1], query[j + 2], query[j + 3]);
                        dotted += dot(float4(keys[i]), wanted);
                    }
                }
            }
            if (has(SOFTCAP)) {
                dotted = soft_capped(dotted, p.rare->softcap);
            }
            score[n] = dotted;
        }
        float best = max(score[0], score[1]);
        best = max(workgroup_max(best, reduced, simd, simds, lane), top);
        float shrink = exp(top - best);
        top = best;
        sum *= shrink;
        weight_sum *= shrink;
        own_weight *= shrink;

        // Weights.
        for (uint n = 0; n < 2; n++) {
            uint slot = index + n * WIDTH;
            float weight = slot >= low && slot < high ? exp(score[n] - best) : 0.0f;
            weights[slot] = weight;
            weight_sum += weight;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (c == own_chunk) {
            own_weight = weights[own_slot];
        }

        // Values.
        if (share < SHARES) {
            for (uint slot = share; slot < high; slot += SHARES) {
                bool own = c == own_chunk && slot == own_slot;
                float weight = own ? 0.0f : weights[slot];
                device const half4* values =
                    (device const half4*)(chunk + value_at(p, kv_head, slot, 4 * column));
                sum += weight * float4(*values);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    float whole = workgroup_add(float3(weight_sum, 0.0f, 0.0f), reduced, simd, simds, lane).x;
    parts[index] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (share != 0) {
        return;
    }
    uint j0 = 4 * column;
    float4 own = float4(own_value[j0], own_value[j0 + 1], own_value[j0 + 2], own_value[j0 + 3]);
    sum = own_weight * own;
    for (uint i = 0; i < SHARES; i++) {
        sum += parts[column + i * FOURS];
    }
    sum /= whole;
    if (has(HEAD_GATES)) {
        sum *= head_gate(p, batch_row, head, scale);
    }
    uint at = head * DIM + j0;
    for (uint i = 0; i < 4; i++) {
        if (j0 + i < DIM) {
            float made = sum[i];
            if (has(GATES)) {
                made *= element_gate(p, batch_row, at + i, scale);
            }
            if (has(HALVES)) {
                ((device half*)p.result)[tile_at(batch_row, at + i, p.result_stride)] = half(made);
            } else {
                p.result[batch_row * p.result_stride + at + i] = made;
            }
        }
    }
}
