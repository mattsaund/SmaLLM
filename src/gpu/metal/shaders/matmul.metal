// Multiplies a matrix by a batch of vectors, with SIMD-group matrices. A
// threadgroup computes 64 rows for `ACROSS` of the vectors, and each of its
// SIMD groups 32 of those rows for 16 vectors: the registers hold few sums. It
// goes along the columns 32 at a time. The weights of those are unpacked once
// for all the SIMD groups.
//
// Inputs and results are tiles (`tiles.metal`), and what is computed is the
// product of the transposed matrices, which is how they lie in memory.

constant uint ACROSS [[function_constant(3)]];

struct Push {
    Bytes weights;
    device const half* x;
    device half* y;
    uint rows;
    uint groups;
    uint row_bytes;
    uint vectors;
    uint x_width;
    uint y_width;
    uint range_groups;
    uint region;
};

kernel void run(constant Push& p [[buffer(0)]],
                uint3 group [[threadgroup_position_in_grid]],
                uint index [[thread_index_in_threadgroup]],
                uint simd [[simdgroup_index_in_threadgroup]]) {
    threadgroup half left[64 * 32];
    uint row0 = group.x * 64;
    uint vector0 = group.y * ACROSS + (simd / 2) * 16;
    bool works = vector0 < p.vectors;
    uint first = group.z * p.range_groups;
    uint end = min(first + p.range_groups, p.groups);
    simdgroup_float8x8 total[8];
    #pragma unroll
    for (uint i = 0; i < 8; i++) {
        total[i] = simdgroup_float8x8(0.0f);
    }
    uint lane0 = (vector0 / 16) * 16 * p.x_width;
    for (uint g = first; g < end; g++) {
        if (index < 64) {
            half4 values[8];
            Bytes row = p.weights + ulong(min(row0 + index, p.rows - 1)) * p.row_bytes;
            unpack32(row, g, values);
            // Block of rows, and the row in it.
            threadgroup half* to = left + (index / 8) * 256 + index % 8;
            #pragma unroll
            for (uint k = 0; k < 32; k++) {
                to[8 * k] = values[k / 4][k % 4];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (works) {
            device const half* from = p.x + lane0 + 2 * g * 256;
            threadgroup const half* a = left + (simd % 2) * 4 * 256;
            #pragma unroll
            for (uint k = 0; k < 4; k++) {
                simdgroup_half8x8 b[2];
                #pragma unroll
                for (uint j = 0; j < 2; j++) {
                    // Eight vectors of eight elements.
                    simdgroup_load(b[j], from + (j / 2) * 16 * p.x_width + (k / 2) * 256
                                             + (j % 2) * 128 + (k % 2) * 8, 16);
                }
                #pragma unroll
                for (uint i = 0; i < 4; i++) {
                    simdgroup_half8x8 w;
                    simdgroup_load(w, a + i * 256 + k * 64, 8);
                    #pragma unroll
                    for (uint j = 0; j < 2; j++) {
                        simdgroup_multiply_accumulate(total[2 * i + j], b[j], w,
                                                      total[2 * i + j]);
                    }
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (!works) {
        return;
    }
    // Half floats are what results are stored as, so they go through shared
    // memory that nobody needs any more.
    threadgroup float* out = (threadgroup float*)left + 64 * simd;
    for (uint i = 0; i < 4; i++) {
        uint row = row0 + (simd % 2) * 32 + 8 * i;
        if (row >= p.rows) {
            break;
        }
        for (uint j = 0; j < 2; j++) {
            uint vector = vector0 + 8 * j;
            uint tile = 4 * group.z * p.region + (vector / 16) * 16 * p.y_width + (row / 16) * 256;
            simdgroup_store(total[2 * i + j], out, 8);
            simdgroup_barrier(mem_flags::mem_threadgroup);
            for (uint n = index % 32; n < 64; n += 32) {
                p.y[tile + (vector % 16 + n / 8) * 16 + row % 16 + n % 8] = half(out[n] * 0.0625f);
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}
