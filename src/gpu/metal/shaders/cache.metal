// Writes the keys and values of a batch to the cache. A threadgroup does one
// head of one row.

kernel void run(constant Push& p [[buffer(0)]],
                uint3 group [[threadgroup_position_in_grid]],
                uint index [[thread_index_in_threadgroup]],
                uint simd [[simdgroup_index_in_threadgroup]],
                uint simds [[simdgroups_per_threadgroup]],
                uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float3 reduced[8];
    uint batch_row = group.y;
    uint kv_head = group.x;
    Row row = p.rows[batch_row];
    device half* chunk = chunk_of(p, row, row.position / 256);
    uint slot = row.position % 256;
    float scale = has(SCALED) ? p.scales[batch_row] : 1.0f;
    uint at = kv_head * DIM;
    uint gain_at = has(ROW_NORM) || has(OWN_GAINS) ? kv_head * DIM : 0;
    bool gained = has(ROW_NORM) || has(HEAD_NORM);
    Element key[2];
    float value[2];
    float2 turn[2];
    float3 squares = 0.0f;
    for (uint n = 0; n < ROUNDS; n++) {
        uint j = index + n * WIDTH;
        key[n] = Element{0.0f, 0.0f, 1.0f, 1.0f};
        value[n] = 0.0f;
        turn[n] = float2(1.0f, 0.0f);
        if (j < DIM) {
            uint other = j < ROPE ? partner(j) : j;
            key[n].value = projected(p, p.k, batch_row, p.k_stride, at + j, scale);
            key[n].other = projected(p, p.k, batch_row, p.k_stride, at + other, scale);
            if (gained) {
                key[n].gain = p.k_gain[gain_at + j];
                key[n].other_gain = p.k_gain[gain_at + other];
            }
            if (j < ROPE) {
                turn[n] = angle(p, batch_row * ROPE, j);
            }
            value[n] = projected(p, p.v, batch_row, p.k_stride, at + j, scale);
            float counted = key[n].value;
            if (has(NORM_AFTER)) {
                counted = rotated(j, key[n].value, key[n].other, turn[n]);
            }
            squares.x += counted * counted;
            squares.y += value[n] * value[n];
        }
    }
    float2 norms = 1.0f;
    if (has(HEAD_NORM) || has(VALUE_NORM)) {
        squares = workgroup_add(squares, reduced, simd, simds, lane);
        norms = rsqrt(squares.xy / float(DIM) + p.eps);
    }
    if (has(ROW_NORM)) {
        norms.x = p.rare->k_scales[batch_row];
    }
    for (uint n = 0; n < ROUNDS; n++) {
        uint j = index + n * WIDTH;
        if (j < DIM) {
            float made = turned(j, key[n], norms.x, turn[n]);
            if (has(HEAD_NORM) && has(NORM_AFTER)) {
                made *= norms.x * key[n].gain;
            }
            chunk[key_at(kv_head, slot, j)] = half(made);
            float stored = has(VALUE_NORM) ? value[n] * norms.y : value[n];
            chunk[value_at(p, kv_head, slot, j)] = half(stored);
        }
    }
}
