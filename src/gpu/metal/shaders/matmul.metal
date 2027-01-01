// Multiplies a matrix by a batch of vectors, with SIMD-group matrices. A
// threadgroup computes 64 rows for `ACROSS` of the vectors, and each of its
// SIMD groups 32 of those rows for 16 vectors: the registers hold few sums. It
// goes along the columns 32 at a time. The weights of those are unpacked once
// for all the SIMD groups.
//
// Inputs and results are tiles (`tiles.metal`), and what is computed is the
// product of the transposed matrices, which is how they lie in memory.
//
// What reads the results takes whole groups of 32. Where the rows end within one, it is
// filled up with what the last row has. The weights there are zeros, but zeros times what
// was left in memory might be no numbers.
//
// For a mixture of experts, the matrix holds the same projection of every
// expert, and the vectors are sorted by expert, each expert's padded to whole
// tiles of `ACROSS`. A table says which expert each tile of vectors is for,
// and a tile of none is skipped.

constant uint ACROSS [[function_constant(3)]];
// Whether the matrix is every expert's.
constant uint EXPERTS [[function_constant(4)]];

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
    // The expert of each tile of vectors, rows from one expert's projection
    // to the next, and where expert zero's start.
    device const uint* tile_expert;
    uint expert_stride;
    uint expert_offset;
};

kernel void run(constant Push& p [[buffer(0)]],
                uint3 group [[threadgroup_position_in_grid]],
                uint index [[thread_index_in_threadgroup]],
                uint simd [[simdgroup_index_in_threadgroup]]) {
    threadgroup half left[64 * 32];
    threadgroup float levels[16];
    // The expert's first row. A whole threadgroup leaves together.
    uint expert_row = 0;
    if (EXPERTS != 0) {
        uint expert = p.tile_expert[group.y];
        if (expert == NONE) {
            return;
        }
        expert_row = expert * p.expert_stride + p.expert_offset;
    }
    start_formats(levels, index);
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
            uint row_index = expert_row + min(row0 + index, p.rows - 1);
            Bytes row = p.weights + ulong(row_index) * p.row_bytes;
            unpack32(row, g, values, levels);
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
        if (row >= (p.rows + 31) / 32 * 32) {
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
