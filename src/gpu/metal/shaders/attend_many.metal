// Attention of the rows of one conversation, with SIMD-group matrices. A
// threadgroup does one query head of 64 rows, or of fewer when heads are wide.
// `query.metal` has made the queries.
//
// It takes the positions 64 at a time: the rows score them, each row turns its
// scores into weights that are right up to a factor, and the weighted values
// are added up. What was added up so far is scaled down when a row's largest
// score rises.
//
// The rows share what is loaded of the cache, which is most of the work.

// 64, 32 or 16.
constant uint ROWS [[function_constant(4)]];

// Threads that work for the same row, and scores that each has.
constant uint TEAM = WIDTH / ROWS;
constant uint BLOCK = 64;
constant uint EACH = BLOCK / TEAM;
constant uint PADDED = 16 * TILES;
// Matrices of eight rows, and of eight elements of a head.
constant uint LANES = ROWS / 8;
constant uint EIGHTS = 2 * TILES;
// The matrices of a head's values that each of four SIMD groups adds up.
constant uint OWN = (EIGHTS + 3) / 4;

// The largest, or the sum, of what the threads of a team have, which are
// neighbors in a SIMD group.
float team_max(float value, uint lane) {
    value = max(value, simd_shuffle(value, ushort(lane ^ 1)));
    if (TEAM >= 4) {
        value = max(value, simd_shuffle(value, ushort(lane ^ 2)));
    }
    if (TEAM >= 8) {
        value = max(value, simd_shuffle(value, ushort(lane ^ 4)));
    }
    return value;
}

float team_add(float value, uint lane) {
    value += simd_shuffle(value, ushort(lane ^ 1));
    if (TEAM >= 4) {
        value += simd_shuffle(value, ushort(lane ^ 2));
    }
    if (TEAM >= 8) {
        value += simd_shuffle(value, ushort(lane ^ 4));
    }
    return value;
}

kernel void run(constant Push& p [[buffer(0)]],
                uint3 group [[threadgroup_position_in_grid]],
                uint simd [[simdgroup_index_in_threadgroup]],
                uint lane [[thread_index_in_simdgroup]]) {
    // Scores, a row after another. Then the weights, as half floats, and in
    // the end the sums.
    threadgroup float scores[4096];
    threadgroup half* weights = (threadgroup half*)scores;
    // For each eight rows, a diagonal of what their sums are scaled by.
    threadgroup float factors[8 * 64];

    uint invocation = simd * 32 + lane;
    uint line = invocation / TEAM;
    uint member = invocation % TEAM;
    uint head = group.x;
    uint group_row = group.y * ROWS;
    uint kv_head = head / (p.heads / p.kv_heads);
    // Rows past the last one see nothing.
    uint rows_here = min(p.rows_in_batch - group_row, ROWS);
    bool there = line < rows_here;
    uint batch_row = group_row + min(line, rows_here - 1);
    Row row = p.rows[p.first_row + batch_row];
    uint2 range = there ? visible(p, row) : uint2(0, 0);
    // The first row of the group looks back the furthest, and the last one
    // ahead the furthest.
    uint first_block = visible(p, p.rows[p.first_row + group_row]).x / BLOCK;
    uint last_block = (visible(p, p.rows[p.first_row + group_row + rows_here - 1]).y - 1) / BLOCK;

    device const half* queries = (device const half*)p.q;
    simdgroup_float8x8 sums[32];
    for (uint i = 0; i < LANES * OWN; i++) {
        sums[i] = simdgroup_float8x8(0.0f);
    }
    float top = has(SINKS) ? p.rare->sinks[head] : -1e30f;
    float weight_sum = has(SINKS) && member == 0 ? 1.0f : 0.0f;

    for (uint b = first_block; b <= last_block; b++) {
        device const half* chunk = chunk_of(p, row, b / 4);
        uint first_slot = b % 4 * BLOCK;
        // A SIMD group scores 16 positions.
        for (uint half_tile = 0; half_tile < 2; half_tile++) {
            uint slot = first_slot + 16 * simd + 8 * half_tile;
            simdgroup_float8x8 scored[8];
            for (uint l = 0; l < LANES; l++) {
                scored[l] = simdgroup_float8x8(0.0f);
            }
            for (uint e = 0; e < EIGHTS; e++) {
                simdgroup_half8x8 keys;
                simdgroup_load(keys, chunk + key_at(kv_head, slot, 8 * e), 16, ulong2(0, 0), true);
                for (uint l = 0; l < LANES; l++) {
                    uint at = query_at(p, head, group_row + 8 * l) + (e / 2) * 256
                            + (l % 2) * 8 * 16 + (e % 2) * 8;
                    simdgroup_half8x8 asked;
                    simdgroup_load(asked, queries + at, 16);
                    simdgroup_multiply_accumulate(scored[l], asked, keys, scored[l]);
                }
            }
            for (uint l = 0; l < LANES; l++) {
                simdgroup_store(scored[l],
                                scores + 8 * l * BLOCK + 16 * simd + 8 * half_tile, BLOCK);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Weights.
        float own_scores[32];
        float best = -1e30f;
        for (uint i = 0; i < EACH; i++) {
            uint slot = member + i * TEAM;
            float value = scores[line * BLOCK + slot];
            if (has(SOFTCAP)) {
                value = soft_capped(value, p.rare->softcap);
            }
            uint position = b * BLOCK + slot;
            own_scores[i] = position >= range.x && position < range.y ? value : -1e30f;
            best = max(best, own_scores[i]);
        }
        best = max(team_max(best, lane), top);
        float shrink = exp(top - best);
        top = best;
        weight_sum *= shrink;
        // Everyone has read the scores before the weights take their place.
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint i = 0; i < EACH; i++) {
            float weight = own_scores[i] > -1e29f ? exp(own_scores[i] - best) : 0.0f;
            weights[line * BLOCK + member + i * TEAM] = half(weight);
            weight_sum += weight;
        }
        for (uint i = member; i < 8; i += TEAM) {
            factors[line * 8 + i] = i == line % 8 ? shrink : 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Values. Each SIMD group adds up some of the columns.
        for (uint l = 0; l < LANES; l++) {
            simdgroup_float8x8 factor;
            simdgroup_load(factor, factors + 64 * l, 8);
            for (uint o = 0; o < OWN; o++) {
                simdgroup_float8x8 scaled;
                simdgroup_multiply(scaled, factor, sums[l * OWN + o]);
                sums[l * OWN + o] = scaled;
            }
        }
        for (uint t = 0; t < 8; t++) {
            for (uint l = 0; l < LANES; l++) {
                simdgroup_half8x8 weight;
                simdgroup_load(weight, weights + 8 * l * BLOCK + 8 * t, BLOCK);
                for (uint o = 0; o < OWN; o++) {
                    uint e = simd + 4 * o;
                    if (e < EIGHTS) {
                        simdgroup_half8x8 values;
                        simdgroup_load(values,
                                       chunk + value_at(p, kv_head, first_slot + 8 * t, 8 * e), 16);
                        simdgroup_multiply_accumulate(sums[l * OWN + o], weight, values,
                                                      sums[l * OWN + o]);
                    }
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    for (uint o = 0; o < OWN; o++) {
        uint e = simd + 4 * o;
        if (e < EIGHTS) {
            for (uint l = 0; l < LANES; l++) {
                simdgroup_store(sums[l * OWN + o], scores + 8 * l * PADDED + 8 * e, PADDED);
            }
        }
    }
    float whole = team_add(weight_sum, lane);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (!there) {
        return;
    }
    float scale = 1.0f / whole;
    if (has(HEAD_GATES)) {
        scale *= head_gate(p, batch_row, head, 1.0f);
    }
    for (uint j = member; j < DIM; j += TEAM) {
        uint at = head * DIM + j;
        float value = scores[line * PADDED + j] * scale;
        if (has(GATES)) {
            value *= element_gate(p, batch_row, at, 1.0f);
        }
        ((device half*)p.result)[tile_at(batch_row, at, p.result_stride)] = half(value);
    }
}
