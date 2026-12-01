// Makes the queries of a batch for `attend_many.metal`: normalized, rotated
// and scaled, a head after another, each as tiles. A threadgroup does one head
// of one row.

kernel void run(constant Push& p [[buffer(0)]],
                uint3 group [[threadgroup_position_in_grid]],
                uint index [[thread_index_in_threadgroup]],
                uint simd [[simdgroup_index_in_threadgroup]],
                uint simds [[simdgroups_per_threadgroup]],
                uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float3 reduced[8];
    uint batch_row = group.y;
    uint at_row = p.first_row + batch_row;
    uint head = group.x;
    uint gain_at = has(ROW_NORM) || has(OWN_GAINS) ? head * DIM : 0;
    bool gained = has(ROW_NORM) || has(HEAD_NORM);
    Element query[2];
    float2 turn[2];
    float squares = 0.0f;
    for (uint n = 0; n < ROUNDS; n++) {
        uint j = index + n * WIDTH;
        query[n] = Element{0.0f, 0.0f, 1.0f, 1.0f};
        turn[n] = float2(1.0f, 0.0f);
        if (j < DIM) {
            uint other = j < ROPE ? partner(j) : j;
            query[n].value = projected(p, p.q, batch_row, p.q_stride, head * DIM + j, 1.0f);
            query[n].other = projected(p, p.q, batch_row, p.q_stride, head * DIM + other, 1.0f);
            if (gained) {
                query[n].gain = p.q_gain[gain_at + j];
                query[n].other_gain = p.q_gain[gain_at + other];
            }
            if (j < ROPE) {
                turn[n] = angle(p, at_row * ROPE, j);
            }
            float counted = query[n].value;
            if (has(NORM_AFTER)) {
                counted = rotated(j, query[n].value, query[n].other, turn[n]);
            }
            squares += counted * counted;
        }
    }
    float norm = 1.0f;
    if (has(HEAD_NORM)) {
        squares = workgroup_add(float3(squares, 0.0f, 0.0f), reduced, simd, simds, lane).x;
        norm = inverse_root(squares / float(DIM) + p.eps);
    }
    if (has(ROW_NORM)) {
        norm = p.rare->q_scales[batch_row];
    }
    float factor = p.attention_scale;
    if (has(TEMPERATURE)) {
        factor *= p.rows[at_row].temperature;
    }
    device half* result = (device half*)p.result;
    for (uint n = 0; n < ROUNDS; n++) {
        uint j = index + n * WIDTH;
        if (j < DIM) {
            float made = turned(j, query[n], norm, turn[n]);
            if (has(HEAD_NORM) && has(NORM_AFTER)) {
                made *= norm * query[n].gain;
            }
            uint at = query_at(p, head, batch_row) + (j / 16) * 256 + (batch_row % 16) * 16
                    + j % 16;
            result[at] = half(made * factor);
        }
    }
}
