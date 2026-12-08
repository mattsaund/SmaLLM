// Weight formats, in the layouts of the file.
//
// A row is a whole number of blocks. Products go over it in slices of 32
// weights, which are chosen so that no byte is loaded for two of them. So the
// weights of a slice are not always next to each other: `slice_at` says where
// the inputs of a slice are.

constant uint FORMAT [[function_constant(1)]];

constant uint F32 = 0;
constant uint F16 = 1;
constant uint Q4_0 = 2;
constant uint Q8_0 = 3;
constant uint Q4_K = 4;
constant uint Q6_K = 5;
constant uint Q5_K = 6;
constant uint Q3_K = 7;
constant uint Q2_K = 8;
constant uint Q4_1 = 9;
constant uint Q5_0 = 10;
constant uint Q5_1 = 11;
constant uint BF16 = 12;
// Any other format, with its weights as 8-bit integers: two quads of them and
// a quad with the scales and offsets of either half, for each 32.
constant uint WIDE = 13;
// Blocks of 17 bytes: the exponent of the power of two that scales them, then
// 16 bytes whose low halves are weights 0 to 15 and whose high halves are 16
// to 31. A code is not a number but stands for one of sixteen levels.
constant uint MXFP4 = 14;

typedef device const uchar* Bytes;

// The levels of MXFP4, doubled as in `quant.rs`.
constant float MXFP4_LEVELS[16] = {0.0f, 1.0f, 2.0f, 3.0f, 4.0f, 6.0f, 8.0f, 12.0f,
                                   -0.0f, -1.0f, -2.0f, -3.0f, -4.0f, -6.0f, -8.0f, -12.0f};

// Every kernel that reads weights has a table of the levels in threadgroup
// memory, where looking them up is fastest, as llama.cpp and MLX do. Each
// thread of the threadgroup, which has 16 or more, calls this first, before
// any of them leaves.
void start_formats(threadgroup float* levels, uint index) {
    if (FORMAT == MXFP4) {
        if (index < 16) {
            levels[index] = MXFP4_LEVELS[index];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// 2 to the power `e - 128`: half the power of two that an exponent of MXFP4
// stands for, as `e8m0_half` in `quant.rs` reads it.
float e8m0_half(uint e) {
    return as_type<float>(e < 2 ? 0x00200000u << e : (e - 1) << 23);
}

// Four bytes wherever they are. The blocks of MXFP4 are 17 bytes long, so
// its codes may start at any byte.
uint4 bytes_at(Bytes bytes) {
    return uint4(uchar4(*(device const packed_uchar4*)bytes));
}

// The levels of the codes in the low halves of four bytes.
float4 levels_of(uint4 codes, threadgroup const float* levels) {
    return float4(levels[codes.x & 15], levels[codes.y & 15], levels[codes.z & 15],
                  levels[codes.w & 15]);
}

// Group `i` of four inputs of slice `s`, in groups of four.
uint slice_at(uint s, uint i) {
    if (FORMAT == Q4_K || FORMAT == Q5_K) {
        return (s >> 1) * 16 + (i >> 2) * 8 + (s & 1) * 4 + (i & 3);
    }
    if (FORMAT == Q6_K || FORMAT == Q3_K || FORMAT == Q2_K) {
        return (s >> 2) * 32 + (i >> 1) * 8 + (s & 3) * 2 + (i & 1);
    }
    return s * 8 + i;
}

float half_at(Bytes bytes) {
    return float(*(device const half*)bytes);
}

// Four bytes as a word. The blocks of some formats are a multiple of four
// bytes long, and those of the others one of two.
uint word_at(Bytes bytes) {
    if (FORMAT == Q4_K || FORMAT == Q5_K || FORMAT == Q2_K || FORMAT == Q4_1
        || FORMAT == Q5_1) {
        return *(device const uint*)bytes;
    }
    return as_type<uint>(ushort2(*(device const packed_ushort2*)bytes));
}

// The bytes of a word as numbers.
float4 floats(uint word) {
    return float4(as_type<uchar4>(word));
}

half4 halves(uint word) {
    return half4(as_type<uchar4>(word));
}

constant uint LOW = 0x0F0F0F0F;
constant uint TWO = 0x03030303;
constant uint ONE = 0x01010101;

// The low four bits, as the fifth bits of four bytes.
uint spread(uint bits) {
    return ((bits & 1) | ((bits & 2) << 7) | ((bits & 4) << 14) | ((bits & 8) << 21)) << 4;
}

// The 6-bit scales and minimums of Q4_K and Q5_K: those of sub-block `j`, from
// the head of a block, which begins with the two half floats that scale them.
float2 scales_of(uint4 head, uint j) {
    uint shift = 8 * (j & 3);
    uint2 fields = (head.yz >> shift) & 63;
    if (j >= 4) {
        uint2 low = (uint2(head.w, head.w >> 4) >> shift) & 15;
        uint2 high = (head.yz >> (shift + 6)) & 3;
        fields = low | (high << 4);
    }
    return float2(fields) * float2(as_type<half2>(head.x));
}

// The same for Q3_K: the scales of sub-blocks `j` of 16.
int six_bits_of_q3(Bytes scales, uint j) {
    uint low = (uint(scales[j & 7]) >> (j < 8 ? 0 : 4)) & 15;
    uint high = (uint(scales[8 + (j & 3)]) >> (2 * (j >> 2))) & 3;
    return int(low | (high << 4)) - 32;
}

// Slice `s` of the row at `row`, times its inputs. `sums` are those of each
// two groups of four inputs, and `levels` the table of `start_formats`.
float slice_product(Bytes row, uint s, thread const float4* x, float4 sums,
                    threadgroup const float* levels) {
    if (FORMAT == MXFP4) {
        Bytes block = row + 17 * s;
        float total = 0.0f;
        #pragma unroll
        for (uint i = 0; i < 4; i++) {
            uint4 codes = bytes_at(block + 1 + 4 * i);
            total += dot(levels_of(codes, levels), x[i])
                   + dot(levels_of(codes >> 4, levels), x[4 + i]);
        }
        return e8m0_half(block[0]) * total;
    }
    if (FORMAT == Q4_K || FORMAT == Q5_K) {
        uint block_bytes = FORMAT == Q4_K ? 144 : 176;
        uint codes = FORMAT == Q4_K ? 16 : 48;
        Bytes block = row + (s >> 3) * block_bytes;
        uint pair = (s >> 1) & 3;
        Bytes q = block + codes + pair * 32 + (s & 1) * 16;
        uint4 head = *(device const uint4*)block;
        float2 first = scales_of(head, 2 * pair);
        float2 second = scales_of(head, 2 * pair + 1);
        float low = 0.0f;
        float high = 0.0f;
        #pragma unroll
        for (uint i = 0; i < 4; i++) {
            uint codes4 = word_at(q + 4 * i);
            uint a = codes4 & LOW;
            uint b = (codes4 >> 4) & LOW;
            if (FORMAT == Q5_K) {
                uint bits = word_at(block + 16 + (s & 1) * 16 + 4 * i) >> (2 * pair);
                a |= (bits & ONE) << 4;
                b |= ((bits >> 1) & ONE) << 4;
            }
            low += dot(floats(a), x[i]);
            high += dot(floats(b), x[4 + i]);
        }
        return first.x * low + second.x * high
             - first.y * (sums.x + sums.y) - second.y * (sums.z + sums.w);
    }
    if (FORMAT == Q6_K) {
        Bytes block = row + (s >> 3) * 210;
        uint half_block = (s >> 2) & 1;
        uint part = s & 3;
        Bytes ql = block + half_block * 64 + part * 8;
        Bytes qh = block + 128 + half_block * 32 + part * 8;
        device const char* scales = (device const char*)(block + 192 + half_block * 8 + (part >> 1));
        float4 total = 0.0f;
        #pragma unroll
        for (uint i = 0; i < 2; i++) {
            uint a = word_at(ql + 4 * i);
            uint b = word_at(ql + 32 + 4 * i);
            uint h = word_at(qh + 4 * i);
            total.x += dot(floats((a & LOW) | ((h & TWO) << 4)), x[i]);
            total.y += dot(floats((b & LOW) | (((h >> 2) & TWO) << 4)), x[2 + i]);
            total.z += dot(floats(((a >> 4) & LOW) | (((h >> 4) & TWO) << 4)), x[4 + i]);
            total.w += dot(floats(((b >> 4) & LOW) | (((h >> 6) & TWO) << 4)), x[6 + i]);
        }
        float4 factors = float4(scales[0], scales[2], scales[4], scales[6]);
        return half_at(block + 208) * dot(factors, total - 32.0f * sums);
    }
    if (FORMAT == Q4_0 || FORMAT == Q4_1) {
        Bytes block = row + s * (FORMAT == Q4_0 ? 18 : 20);
        Bytes q = block + (FORMAT == Q4_0 ? 2 : 4);
        float total = 0.0f;
        #pragma unroll
        for (uint i = 0; i < 4; i++) {
            uint codes = word_at(q + 4 * i);
            total += dot(floats(codes & LOW), x[i]) + dot(floats((codes >> 4) & LOW), x[4 + i]);
        }
        float sum = sums.x + sums.y + sums.z + sums.w;
        float d = half_at(block);
        return d * total + (FORMAT == Q4_0 ? -8.0f * d : half_at(block + 2)) * sum;
    }
    if (FORMAT == Q8_0) {
        Bytes block = row + s * 34;
        float total = 0.0f;
        #pragma unroll
        for (uint i = 0; i < 8; i++) {
            total += dot(float4(as_type<char4>(word_at(block + 2 + 4 * i))), x[i]);
        }
        return half_at(block) * total;
    }
    if (FORMAT == Q5_0 || FORMAT == Q5_1) {
        Bytes block = row + s * (FORMAT == Q5_0 ? 22 : 24);
        uint head = FORMAT == Q5_0 ? 2 : 4;
        uint bits = word_at(block + head);
        float total = 0.0f;
        #pragma unroll
        for (uint i = 0; i < 4; i++) {
            uint codes = word_at(block + head + 4 + 4 * i);
            uint a = (codes & LOW) | spread(bits >> (4 * i));
            uint b = ((codes >> 4) & LOW) | spread(bits >> (4 * i + 16));
            total += dot(floats(a), x[i]) + dot(floats(b), x[4 + i]);
        }
        float sum = sums.x + sums.y + sums.z + sums.w;
        float d = half_at(block);
        return d * total + (FORMAT == Q5_0 ? -16.0f * d : half_at(block + 2)) * sum;
    }
    if (FORMAT == Q3_K || FORMAT == Q2_K) {
        Bytes block = row + (s >> 3) * (FORMAT == Q3_K ? 110 : 84);
        uint half_block = (s >> 2) & 1;
        uint part = s & 3;
        Bytes q = block + (FORMAT == Q3_K ? 32 : 16) + half_block * 32 + part * 8;
        float4 total = 0.0f;
        #pragma unroll
        for (uint i = 0; i < 2; i++) {
            uint codes = word_at(q + 4 * i);
            uint highs = FORMAT == Q3_K ? word_at(block + part * 8 + 4 * i) >> (4 * half_block) : 0;
            total.x += dot(floats((codes & TWO) | ((highs & ONE) << 2)), x[i]);
            total.y += dot(floats(((codes >> 2) & TWO) | (((highs >> 1) & ONE) << 2)), x[2 + i]);
            total.z += dot(floats(((codes >> 4) & TWO) | (((highs >> 2) & ONE) << 2)), x[4 + i]);
            total.w += dot(floats(((codes >> 6) & TWO) | (((highs >> 3) & ONE) << 2)), x[6 + i]);
        }
        // Sub-blocks of 16, two for each 32 weights.
        uint4 subs = half_block * 8 + 2 * uint4(0, 1, 2, 3) + (part >> 1);
        if (FORMAT == Q3_K) {
            float4 factors;
            #pragma unroll
            for (uint i = 0; i < 4; i++) {
                factors[i] = float(six_bits_of_q3(block + 96, subs[i]));
            }
            return half_at(block + 108) * dot(factors, total - 4.0f * sums);
        }
        uint4 fields = uint4(block[subs.x], block[subs.y], block[subs.z], block[subs.w]);
        return half_at(block + 80) * dot(float4(fields & 15), total)
             - half_at(block + 82) * dot(float4(fields >> 4), sums);
    }
    if (FORMAT == F16) {
        device const half4* w = (device const half4*)(row + 64 * s);
        float total = 0.0f;
        #pragma unroll
        for (uint i = 0; i < 8; i++) {
            total += dot(float4(w[i]), x[i]);
        }
        return total;
    }
    if (FORMAT == BF16) {
        device const ushort4* w = (device const ushort4*)(row + 64 * s);
        float total = 0.0f;
        #pragma unroll
        for (uint i = 0; i < 8; i++) {
            total += dot(as_type<float4>(uint4(w[i]) << 16), x[i]);
        }
        return total;
    }
    if (FORMAT == WIDE) {
        device const char4* w = (device const char4*)(row + 48 * s);
        float4 d = *(device const float4*)(row + 48 * s + 32);
        float low = 0.0f;
        float high = 0.0f;
        #pragma unroll
        for (uint i = 0; i < 4; i++) {
            low += dot(float4(w[i]), x[i]);
            high += dot(float4(w[4 + i]), x[4 + i]);
        }
        return d.x * low + d.y * high + d.z * (sums.x + sums.y) + d.w * (sums.z + sums.w);
    }
    device const float4* w = (device const float4*)(row + 128 * s);
    float total = 0.0f;
    #pragma unroll
    for (uint i = 0; i < 8; i++) {
        total += dot(w[i], x[i]);
    }
    return total;
}

// The 32 weights of group `g`, which are next to each other, as half floats.
void unpack32(Bytes row, uint g, thread half4* weights, threadgroup const float* levels) {
    if (FORMAT == MXFP4) {
        Bytes block = row + 17 * g;
        float scale = e8m0_half(block[0]);
        #pragma unroll
        for (uint i = 0; i < 4; i++) {
            uint4 codes = bytes_at(block + 1 + 4 * i);
            weights[i] = half4(scale * levels_of(codes, levels));
            weights[4 + i] = half4(scale * levels_of(codes >> 4, levels));
        }
        return;
    }
    if (FORMAT == Q4_K || FORMAT == Q5_K) {
        uint block_bytes = FORMAT == Q4_K ? 144 : 176;
        uint codes = FORMAT == Q4_K ? 16 : 48;
        Bytes block = row + (g >> 3) * block_bytes;
        uint j = g & 7;
        Bytes q = block + codes + (j >> 1) * 32;
        uint shift = 4 * (j & 1);
        half2 both = half2(scales_of(*(device const uint4*)block, j));
        half scale = both.x;
        half low = -both.y;
        #pragma unroll
        for (uint i = 0; i < 8; i++) {
            uint code = (word_at(q + 4 * i) >> shift) & LOW;
            if (FORMAT == Q5_K) {
                code |= ((word_at(block + 16 + 4 * i) >> j) & ONE) << 4;
            }
            weights[i] = scale * halves(code) + low;
        }
        return;
    }
    if (FORMAT == Q6_K) {
        Bytes block = row + (g >> 3) * 210;
        uint half_block = (g >> 2) & 1;
        uint m = g & 3;
        Bytes ql = block + half_block * 64 + (m & 1) * 32;
        Bytes qh = block + 128 + half_block * 32;
        device const char* scales = (device const char*)(block + 192 + half_block * 8 + 2 * m);
        float d = half_at(block + 208);
        half2 scale = half2(d * float(scales[0]), d * float(scales[1]));
        #pragma unroll
        for (uint i = 0; i < 8; i++) {
            uint code = (word_at(ql + 4 * i) >> (4 * (m >> 1))) & LOW;
            code |= ((word_at(qh + 4 * i) >> (2 * m)) & TWO) << 4;
            half s = i < 4 ? scale.x : scale.y;
            weights[i] = s * (halves(code) - 32.0h);
        }
        return;
    }
    if (FORMAT == Q4_0 || FORMAT == Q4_1) {
        Bytes block = row + g * (FORMAT == Q4_0 ? 18 : 20);
        Bytes q = block + (FORMAT == Q4_0 ? 2 : 4);
        half d = *(device const half*)block;
        half low = FORMAT == Q4_0 ? -8.0h * d : *(device const half*)(block + 2);
        #pragma unroll
        for (uint i = 0; i < 4; i++) {
            uint codes = word_at(q + 4 * i);
            weights[i] = d * halves(codes & LOW) + low;
            weights[4 + i] = d * halves((codes >> 4) & LOW) + low;
        }
        return;
    }
    if (FORMAT == Q8_0) {
        Bytes block = row + g * 34;
        half d = *(device const half*)block;
        #pragma unroll
        for (uint i = 0; i < 8; i++) {
            weights[i] = d * half4(as_type<char4>(word_at(block + 2 + 4 * i)));
        }
        return;
    }
    if (FORMAT == Q5_0 || FORMAT == Q5_1) {
        Bytes block = row + g * (FORMAT == Q5_0 ? 22 : 24);
        uint head = FORMAT == Q5_0 ? 2 : 4;
        uint bits = word_at(block + head);
        half d = *(device const half*)block;
        half low = FORMAT == Q5_0 ? -16.0h * d : *(device const half*)(block + 2);
        #pragma unroll
        for (uint i = 0; i < 4; i++) {
            uint codes = word_at(block + head + 4 + 4 * i);
            weights[i] = d * halves((codes & LOW) | spread(bits >> (4 * i))) + low;
            uint b = ((codes >> 4) & LOW) | spread(bits >> (4 * i + 16));
            weights[4 + i] = d * halves(b) + low;
        }
        return;
    }
    if (FORMAT == Q3_K || FORMAT == Q2_K) {
        Bytes block = row + (g >> 3) * (FORMAT == Q3_K ? 110 : 84);
        uint half_block = (g >> 2) & 1;
        uint m = g & 3;
        Bytes q = block + (FORMAT == Q3_K ? 32 : 16) + half_block * 32;
        half2 scale;
        half2 low;
        if (FORMAT == Q3_K) {
            float d = half_at(block + 108);
            scale.x = half(d * float(six_bits_of_q3(block + 96, 2 * (g & 7))));
            scale.y = half(d * float(six_bits_of_q3(block + 96, 2 * (g & 7) + 1)));
            low = -4.0h * scale;
        } else {
            uint2 fields = uint2(block[2 * (g & 7)], block[2 * (g & 7) + 1]);
            scale = half2(half_at(block + 80) * float2(fields & 15));
            low = half2(-half_at(block + 82) * float2(fields >> 4));
        }
        #pragma unroll
        for (uint i = 0; i < 8; i++) {
            uint code = (word_at(q + 4 * i) >> (2 * m)) & TWO;
            if (FORMAT == Q3_K) {
                code |= ((word_at(block + 4 * i) >> (g & 7)) & ONE) << 2;
            }
            uint side = i >> 2;
            weights[i] = scale[side] * halves(code) + low[side];
        }
        return;
    }
    if (FORMAT == F16) {
        device const half4* w = (device const half4*)(row + 64 * g);
        #pragma unroll
        for (uint i = 0; i < 8; i++) {
            weights[i] = w[i];
        }
        return;
    }
    if (FORMAT == BF16) {
        device const ushort4* w = (device const ushort4*)(row + 64 * g);
        #pragma unroll
        for (uint i = 0; i < 8; i++) {
            weights[i] = half4(as_type<float4>(uint4(w[i]) << 16));
        }
        return;
    }
    if (FORMAT == WIDE) {
        device const char4* w = (device const char4*)(row + 48 * g);
        float4 d = *(device const float4*)(row + 48 * g + 32);
        #pragma unroll
        for (uint i = 0; i < 4; i++) {
            weights[i] = half4(d.x * float4(w[i]) + d.z);
            weights[4 + i] = half4(d.y * float4(w[4 + i]) + d.w);
        }
        return;
    }
    device const float4* w = (device const float4*)(row + 128 * g);
    #pragma unroll
    for (uint i = 0; i < 8; i++) {
        weights[i] = half4(w[i]);
    }
}
