// Weight formats, as `pack.rs` lays them out.
//
// A row is a whole number of quads (16 bytes). Weights come in groups of 32,
// and `group` below multiplies one group by 32 inputs. Formats whose blocks
// are 256 weights keep one block after another. The scales of formats with
// smaller blocks follow all the codes of the row.
//
// Within a group, 4-bit codes fill one quad: byte `j` has weight `j` in its
// low half and weight `16 + j` in its high half. 2-bit and 1-bit fields are
// placed so that a shift and a mask leave the fields of four weights in four
// bytes.

const uint F32 = 0;
const uint F16 = 1;
const uint Q4_0 = 2;
const uint Q8_0 = 3;
const uint Q4_K = 4;
const uint Q6_K = 5;
const uint Q5_K = 6;
const uint Q3_K = 7;
const uint Q2_K = 8;
const uint Q4_1 = 9;
const uint Q5_0 = 10;
const uint Q5_1 = 11;
const uint BF16 = 12;
// Any other format, with its weights as 8-bit integers.
const uint WIDE = 13;
// 4-bit codes laid out as those of Q4_0, then a byte for each group: the
// exponent of the power of two that scales it. A code is not a number but
// stands for one of sixteen levels.
const uint MXFP4 = 14;

// The levels of MXFP4, doubled as in `quant.rs`. They are looked up in shared
// memory: an array of constants that a variable indexes is slow on some GPUs,
// and reading the codes as half floats would need subnormal numbers.
shared float mxfp4_levels[16];

// Every shader that reads weights calls this first, from every invocation of
// the workgroup.
void start_formats() {
    if (FORMAT == MXFP4) {
        const float LEVELS[16] = float[](0.0, 1.0, 2.0, 3.0, 4.0, 6.0, 8.0, 12.0,
                                         -0.0, -1.0, -2.0, -3.0, -4.0, -6.0, -8.0, -12.0);
        for (uint i = gl_LocalInvocationIndex; i < 16; i += gl_WorkGroupSize.x) {
            mxfp4_levels[i] = LEVELS[i];
        }
        barrier();
    }
}

// 2 to the power `e - 128`: half the power of two that an exponent of MXFP4
// stands for, as `e8m0_half` in `quant.rs` reads it.
float e8m0_half(uint e) {
    return uintBitsToFloat(e < 2 ? 0x00200000u << e : (e - 1) << 23);
}

// The levels of the MXFP4 codes in the low halves of the bytes of `word`.
vec4 levels(uint word) {
    return vec4(mxfp4_levels[bitfieldExtract(word, 0, 4)],
                mxfp4_levels[bitfieldExtract(word, 8, 4)],
                mxfp4_levels[bitfieldExtract(word, 16, 4)],
                mxfp4_levels[bitfieldExtract(word, 24, 4)]);
}

vec4 bytes(uint word) {
    return vec4(bitfieldExtract(word, 0, 8), bitfieldExtract(word, 8, 8),
                bitfieldExtract(word, 16, 8), bitfieldExtract(word, 24, 8));
}

vec4 signed_bytes(uint word) {
    int bits = int(word);
    return vec4(bitfieldExtract(bits, 0, 8), bitfieldExtract(bits, 8, 8),
                bitfieldExtract(bits, 16, 8), bitfieldExtract(bits, 24, 8));
}

// The sum of 32 inputs.
float total(vec4 x[8]) {
    vec4 sum = ((x[0] + x[1]) + (x[2] + x[3])) + ((x[4] + x[5]) + (x[6] + x[7]));
    return (sum.x + sum.y) + (sum.z + sum.w);
}

// The low and the high halves of the bytes of `codes`, times the first and
// the last 16 inputs.
vec2 nibbles(uvec4 codes, vec4 x[8]) {
    uvec4 low = codes & 0x0F0F0F0Fu;
    uvec4 high = (codes >> 4) & 0x0F0F0F0Fu;
    float first = dot(bytes(low.x), x[0]) + dot(bytes(low.y), x[1])
                + dot(bytes(low.z), x[2]) + dot(bytes(low.w), x[3]);
    float last = dot(bytes(high.x), x[4]) + dot(bytes(high.y), x[5])
               + dot(bytes(high.z), x[6]) + dot(bytes(high.w), x[7]);
    return vec2(first, last);
}

// Codes whose low four bits are in `codes` and whose fifth bits are `bits`,
// times the inputs.
float five(uvec4 codes, uint bits, vec4 x[8]) {
    float result = 0.0;
    [[unroll]] for (uint m = 0; m < 4; m++) {
        result += dot(bytes((codes[m] & 0x0F0F0F0Fu)
                          | (((bits >> m) & 0x01010101u) << 4)), x[m]);
        result += dot(bytes(((codes[m] >> 4) & 0x0F0F0F0Fu)
                          | (((bits >> (4 + m)) & 0x01010101u) << 4)), x[4 + m]);
    }
    return result;
}

// A half float from the halves that start at quad `base`.
float half_at(Quads w, uint base, uint index) {
    uint word = w.at[base + index / 8][(index / 2) & 3];
    return unpackHalf2x16(word)[index & 1];
}

// The `index`th of the 6-bit fields that fill three words from the lowest
// bit up.
uint six(uvec3 words, uint index) {
    uint bit = index * 6;
    uint at = bit >> 5;
    uint shift = bit & 31;
    uint value = words[at] >> shift;
    if (shift > 26) {
        value |= words[at + 1] << (32 - shift);
    }
    return value & 63u;
}

// Group `g` of the row that starts at quad `row`, times `x`, whose sum is
// `sum`. A row has `groups` groups.
float group(Quads w, uint row, uint groups, uint g, vec4 x[8], float sum) {
    if (FORMAT == Q4_K) {
        uint at = row + (g >> 3) * 9;
        uvec4 head = w.at[at];
        uvec4 codes = w.at[at + 1 + (g & 7)];
        vec2 d = unpackHalf2x16(head.w);
        float scale = d.x * float(six(head.xyz, g & 7));
        float low = d.y * float(six(head.xyz, 8 + (g & 7)));
        vec2 dots = nibbles(codes, x);
        return fma(scale, dots.x + dots.y, -low * sum);
    }
    if (FORMAT == Q6_K) {
        uint block = g >> 3;
        uint k = g & 7;
        uint at = row + block * 13;
        uvec4 codes = w.at[at + k];
        uvec4 fields = w.at[at + 8 + (k >> 1)];
        uvec2 two = (k & 1) == 0 ? fields.xy : fields.zw;
        uint pair = w.at[at + 12][k >> 1] >> ((k & 1) * 16);
        vec2 scales = vec2(bitfieldExtract(int(pair), 0, 8), bitfieldExtract(int(pair), 8, 8));
        float d = half_at(w, row + (groups >> 3) * 13, block);
        uvec4 low = codes & 0x0F0F0F0Fu;
        uvec4 high = (codes >> 4) & 0x0F0F0F0Fu;
        low |= (uvec4(two.x, two.x >> 2, two.x >> 4, two.x >> 6) & 0x03030303u) << 4;
        high |= (uvec4(two.y, two.y >> 2, two.y >> 4, two.y >> 6) & 0x03030303u) << 4;
        vec4 first = x[0] + x[1] + x[2] + x[3];
        float first_sum = (first.x + first.y) + (first.z + first.w);
        float a = dot(bytes(low.x), x[0]) + dot(bytes(low.y), x[1])
                + dot(bytes(low.z), x[2]) + dot(bytes(low.w), x[3]);
        float b = dot(bytes(high.x), x[4]) + dot(bytes(high.y), x[5])
                + dot(bytes(high.z), x[6]) + dot(bytes(high.w), x[7]);
        a = fma(-32.0, first_sum, a);
        b = fma(-32.0, sum - first_sum, b);
        return d * fma(scales.x, a, scales.y * b);
    }
    if (FORMAT == Q4_0) {
        vec2 dots = nibbles(w.at[row + g], x);
        float scale = half_at(w, row + groups, g);
        return scale * fma(-8.0, sum, dots.x + dots.y);
    }
    if (FORMAT == Q8_0) {
        uvec4 a = w.at[row + 2 * g];
        uvec4 b = w.at[row + 2 * g + 1];
        float scale = half_at(w, row + 2 * groups, g);
        float first = dot(signed_bytes(a.x), x[0]) + dot(signed_bytes(a.y), x[1])
                    + dot(signed_bytes(a.z), x[2]) + dot(signed_bytes(a.w), x[3]);
        float last = dot(signed_bytes(b.x), x[4]) + dot(signed_bytes(b.y), x[5])
                   + dot(signed_bytes(b.z), x[6]) + dot(signed_bytes(b.w), x[7]);
        return scale * (first + last);
    }
    if (FORMAT == F16) {
        float result = 0;
        [[unroll]] for (uint i = 0; i < 4; i++) {
            uvec4 words = w.at[row + 4 * g + i];
            result += dot(vec4(unpackHalf2x16(words.x), unpackHalf2x16(words.y)), x[2 * i]);
            result += dot(vec4(unpackHalf2x16(words.z), unpackHalf2x16(words.w)), x[2 * i + 1]);
        }
        return result;
    }
    if (FORMAT == Q5_K) {
        uint at = row + (g >> 3) * 11;
        uint k = g & 7;
        uvec4 head = w.at[at];
        uvec4 codes = w.at[at + 1 + k];
        uint bits = w.at[at + 9 + (k >> 2)][k & 3];
        vec2 d = unpackHalf2x16(head.w);
        float scale = d.x * float(six(head.xyz, k));
        float low = d.y * float(six(head.xyz, 8 + k));
        return fma(scale, five(codes, bits, x), -low * sum);
    }
    if (FORMAT == Q3_K) {
        uint at = row + (g >> 3) * 7;
        uint k = g & 7;
        uvec4 fields = w.at[at + (k >> 1)];
        uvec2 two = (k & 1) == 0 ? fields.xy : fields.zw;
        uint bits = w.at[at + 4 + (k >> 2)][k & 3];
        uvec4 head = w.at[at + 6];
        vec2 scales = vec2(six(head.xyz, 2 * k), six(head.xyz, 2 * k + 1)) - 32.0;
        vec4 first = x[0] + x[1] + x[2] + x[3];
        float first_sum = (first.x + first.y) + (first.z + first.w);
        vec2 dots = vec2(0.0);
        [[unroll]] for (uint m = 0; m < 4; m++) {
            dots.x += dot(bytes(((two.x >> (2 * m)) & 0x03030303u)
                              | (((bits >> m) & 0x01010101u) << 2)), x[m]);
            dots.y += dot(bytes(((two.y >> (2 * m)) & 0x03030303u)
                              | (((bits >> (4 + m)) & 0x01010101u) << 2)), x[4 + m]);
        }
        dots -= 4.0 * vec2(first_sum, sum - first_sum);
        return unpackHalf2x16(head.w).x * fma(scales.x, dots.x, scales.y * dots.y);
    }
    if (FORMAT == Q2_K) {
        uint block = g >> 3;
        uint k = g & 7;
        uint at = row + block * 5;
        uvec4 fields = w.at[at + (k >> 1)];
        uvec2 two = (k & 1) == 0 ? fields.xy : fields.zw;
        uint pair = w.at[at + 4][k >> 1] >> ((k & 1) * 16);
        uint tail = row + (groups >> 3) * 5;
        vec2 d = unpackHalf2x16(w.at[tail + block / 4][block & 3]);
        vec4 first = x[0] + x[1] + x[2] + x[3];
        float first_sum = (first.x + first.y) + (first.z + first.w);
        vec2 dots = vec2(0.0);
        [[unroll]] for (uint m = 0; m < 4; m++) {
            dots.x += dot(bytes((two.x >> (2 * m)) & 0x03030303u), x[m]);
            dots.y += dot(bytes((two.y >> (2 * m)) & 0x03030303u), x[4 + m]);
        }
        vec2 scales = vec2(pair & 15u, (pair >> 8) & 15u);
        vec2 lows = vec2((pair >> 4) & 15u, (pair >> 12) & 15u);
        return d.x * dot(scales, dots) - d.y * dot(lows, vec2(first_sum, sum - first_sum));
    }
    if (FORMAT == Q4_1) {
        vec2 dots = nibbles(w.at[row + g], x);
        vec2 d = unpackHalf2x16(w.at[row + groups + g / 4][g & 3]);
        return fma(d.x, dots.x + dots.y, d.y * sum);
    }
    if (FORMAT == Q5_0) {
        uint bits = w.at[row + groups + g / 4][g & 3];
        float scale = half_at(w, row + groups + (groups + 3) / 4, g);
        return scale * fma(-16.0, sum, five(w.at[row + g], bits, x));
    }
    if (FORMAT == Q5_1) {
        uint bits = w.at[row + groups + g / 4][g & 3];
        vec2 d = unpackHalf2x16(w.at[row + groups + (groups + 3) / 4 + g / 4][g & 3]);
        return fma(d.x, five(w.at[row + g], bits, x), d.y * sum);
    }
    if (FORMAT == BF16) {
        float result = 0;
        [[unroll]] for (uint i = 0; i < 4; i++) {
            uvec4 words = w.at[row + 4 * g + i];
            vec4 low = uintBitsToFloat(words << 16);
            vec4 high = uintBitsToFloat(words & 0xFFFF0000u);
            result += dot(vec4(low.x, high.x, low.y, high.y), x[2 * i]);
            result += dot(vec4(low.z, high.z, low.w, high.w), x[2 * i + 1]);
        }
        return result;
    }
    if (FORMAT == WIDE) {
        uvec4 a = w.at[row + 3 * g];
        uvec4 b = w.at[row + 3 * g + 1];
        vec4 d = uintBitsToFloat(w.at[row + 3 * g + 2]);
        vec4 first = x[0] + x[1] + x[2] + x[3];
        float first_sum = (first.x + first.y) + (first.z + first.w);
        float low = dot(signed_bytes(a.x), x[0]) + dot(signed_bytes(a.y), x[1])
                  + dot(signed_bytes(a.z), x[2]) + dot(signed_bytes(a.w), x[3]);
        float high = dot(signed_bytes(b.x), x[4]) + dot(signed_bytes(b.y), x[5])
                   + dot(signed_bytes(b.z), x[6]) + dot(signed_bytes(b.w), x[7]);
        return dot(d.xy, vec2(low, high)) + dot(d.zw, vec2(first_sum, sum - first_sum));
    }
    if (FORMAT == MXFP4) {
        uvec4 codes = w.at[row + g];
        uint e = bitfieldExtract(w.at[row + groups + g / 16][(g / 4) & 3], int(8 * (g & 3)), 8);
        float first = dot(levels(codes.x), x[0]) + dot(levels(codes.y), x[1])
                    + dot(levels(codes.z), x[2]) + dot(levels(codes.w), x[3]);
        float last = dot(levels(codes.x >> 4), x[4]) + dot(levels(codes.y >> 4), x[5])
                   + dot(levels(codes.z >> 4), x[6]) + dot(levels(codes.w >> 4), x[7]);
        return e8m0_half(e) * (first + last);
    }
    if (FORMAT == F32) {
        float result = 0;
        [[unroll]] for (uint i = 0; i < 8; i++) {
            result += dot(uintBitsToFloat(w.at[row + 8 * g + i]), x[i]);
        }
        return result;
    }
    return 0.0;
}
