// Weights out of a packed row as half floats, see `formats.glsl`. Include it
// first, and say with `PRECISE` whether each weight is to be rounded only once.
//
// The 32 weights of group `g` of the row that starts at quad `row`. What they
// are made of is fetched first and unpacked later, so that a shader has
// something to do while it waits for memory.

void fetch32(Quads w, uint row, uint groups, uint g, out uvec4 raw[8]) {
    [[unroll]] for (uint i = 0; i < 8; i++) {
        raw[i] = uvec4(0);
    }
    uint block = g >> 3;
    uint j = g & 7;
    if (FORMAT == Q4_K || FORMAT == Q5_K) {
        uint at = row + block * (FORMAT == Q4_K ? 9 : 11);
        raw[0] = w.at[at];
        raw[1] = w.at[at + 1 + j];
        if (FORMAT == Q5_K) {
            raw[2].x = w.at[at + 9 + (j >> 2)][j & 3];
        }
    } else if (FORMAT == Q6_K) {
        uint at = row + block * 13;
        uvec4 fields = w.at[at + 8 + (j >> 1)];
        raw[0] = w.at[at + j];
        raw[1].xy = (j & 1) == 0 ? fields.xy : fields.zw;
        raw[1].z = w.at[at + 12][j >> 1];
        raw[1].w = w.at[row + (groups >> 3) * 13 + block / 8][(block / 2) & 3];
    } else if (FORMAT == Q3_K) {
        uint at = row + block * 7;
        uvec4 fields = w.at[at + (j >> 1)];
        raw[0] = w.at[at + 6];
        raw[1].xy = (j & 1) == 0 ? fields.xy : fields.zw;
        raw[1].z = w.at[at + 4 + (j >> 2)][j & 3];
    } else if (FORMAT == Q2_K) {
        uint at = row + block * 5;
        uvec4 fields = w.at[at + (j >> 1)];
        raw[0].xy = (j & 1) == 0 ? fields.xy : fields.zw;
        raw[0].z = w.at[at + 4][j >> 1];
        raw[0].w = w.at[row + (groups >> 3) * 5 + block / 4][block & 3];
    } else if (FORMAT == Q4_0) {
        raw[0] = w.at[row + g];
        raw[1].x = w.at[row + groups + g / 8][(g / 2) & 3];
    } else if (FORMAT == Q4_1) {
        raw[0] = w.at[row + g];
        raw[1].x = w.at[row + groups + g / 4][g & 3];
    } else if (FORMAT == Q5_0 || FORMAT == Q5_1) {
        uint tail = row + groups + (groups + 3) / 4;
        raw[0] = w.at[row + g];
        raw[1].x = w.at[row + groups + g / 4][g & 3];
        raw[1].y = FORMAT == Q5_0 ? w.at[tail + g / 8][(g / 2) & 3] : w.at[tail + g / 4][g & 3];
    } else if (FORMAT == Q8_0) {
        raw[0] = w.at[row + 2 * g];
        raw[1] = w.at[row + 2 * g + 1];
        raw[2].x = w.at[row + 2 * groups + g / 8][(g / 2) & 3];
    } else if (FORMAT == F16 || FORMAT == BF16) {
        [[unroll]] for (uint i = 0; i < 4; i++) {
            raw[i] = w.at[row + 4 * g + i];
        }
    } else if (FORMAT == WIDE) {
        [[unroll]] for (uint i = 0; i < 3; i++) {
            raw[i] = w.at[row + 3 * g + i];
        }
    } else if (FORMAT == MXFP4) {
        raw[0] = w.at[row + g];
        raw[1].x = w.at[row + groups + g / 16][(g / 4) & 3];
    } else {
        [[unroll]] for (uint i = 0; i < 8; i++) {
            raw[i] = w.at[row + 8 * g + i];
        }
    }
}

// The levels of the MXFP4 codes in the low halves of the bytes of `word`,
// computed rather than looked up: the doubled magnitudes are the nibbles of
// one word, and the fourth bit of a code is its sign. Tiles unpack each weight
// once, so this costs them little, where reading the table in shared memory
// made the shader of every format's tiles slower.
vec4 fp4(uint word) {
    uvec4 codes = (uvec4(word) >> uvec4(0, 8, 16, 24)) & 15u;
    uvec4 magnitudes = (uvec4(0xC8643210u) >> ((codes & 7u) * 4u)) & 15u;
    return (vec4(1.0) - 2.0 * vec4(codes >> 3)) * vec4(magnitudes);
}

// The bytes of a word as half floats.
f16vec4 byte_halves(uint word) {
    return f16vec4(unpack8(word));
}

// Scales and offsets a group's codes: the first 16 and the last 16 may have
// scales of their own.
// Rounding those makes the same error in all of the weights, and such errors add up.
void scaled(uvec4 low, uvec4 high, vec2 scale, vec2 offset, out f16vec4 weights[8]) {
    [[unroll]] for (uint k = 0; k < 4; k++) {
        if (PRECISE) {
            weights[k] = f16vec4(fma(vec4(scale.x), vec4(unpack8(low[k])), vec4(offset.x)));
            weights[4 + k] = f16vec4(fma(vec4(scale.y), vec4(unpack8(high[k])), vec4(offset.y)));
        } else {
            weights[k] = fma(f16vec4(scale.x), byte_halves(low[k]), f16vec4(offset.x));
            weights[4 + k] = fma(f16vec4(scale.y), byte_halves(high[k]), f16vec4(offset.y));
        }
    }
}

void unpack32(uvec4 raw[8], uint g, out f16vec4 weights[8]) {
    uint j = g & 7;
    uint block = g >> 3;
    const uvec4 ks = uvec4(0, 1, 2, 3);
    if (FORMAT == Q4_K || FORMAT == Q5_K) {
        vec2 d = unpackHalf2x16(raw[0].w);
        float scale = d.x * float(six(raw[0].xyz, j));
        float low = d.y * float(six(raw[0].xyz, 8 + j));
        uvec4 first = raw[1] & 0x0F0F0F0Fu;
        uvec4 last = (raw[1] >> 4) & 0x0F0F0F0Fu;
        if (FORMAT == Q5_K) {
            first |= ((uvec4(raw[2].x) >> ks) & 0x01010101u) << 4;
            last |= ((uvec4(raw[2].x) >> (ks + 4)) & 0x01010101u) << 4;
        }
        scaled(first, last, vec2(scale), vec2(-low), weights);
    } else if (FORMAT == Q6_K) {
        uint pair = raw[1].z >> ((j & 1) * 16);
        vec2 scales = vec2(bitfieldExtract(int(pair), 0, 8), bitfieldExtract(int(pair), 8, 8));
        scales *= unpackHalf2x16(raw[1].w)[block & 1];
        uvec4 first = raw[0] & 0x0F0F0F0Fu;
        uvec4 last = (raw[0] >> 4) & 0x0F0F0F0Fu;
        first |= ((uvec4(raw[1].x) >> (2 * ks)) & 0x03030303u) << 4;
        last |= ((uvec4(raw[1].y) >> (2 * ks)) & 0x03030303u) << 4;
        scaled(first, last, scales, -32.0 * scales, weights);
    } else if (FORMAT == Q3_K) {
        vec2 scales = vec2(six(raw[0].xyz, 2 * j), six(raw[0].xyz, 2 * j + 1)) - 32.0;
        scales *= unpackHalf2x16(raw[0].w).x;
        uvec4 first = (uvec4(raw[1].x) >> (2 * ks)) & 0x03030303u;
        uvec4 last = (uvec4(raw[1].y) >> (2 * ks)) & 0x03030303u;
        first |= ((uvec4(raw[1].z) >> ks) & 0x01010101u) << 2;
        last |= ((uvec4(raw[1].z) >> (ks + 4)) & 0x01010101u) << 2;
        scaled(first, last, scales, -4.0 * scales, weights);
    } else if (FORMAT == Q2_K) {
        uint pair = raw[0].z >> ((j & 1) * 16);
        vec2 d = unpackHalf2x16(raw[0].w);
        vec2 scales = d.x * vec2(pair & 15u, (pair >> 8) & 15u);
        vec2 lows = d.y * vec2((pair >> 4) & 15u, (pair >> 12) & 15u);
        uvec4 first = (uvec4(raw[0].x) >> (2 * ks)) & 0x03030303u;
        uvec4 last = (uvec4(raw[0].y) >> (2 * ks)) & 0x03030303u;
        scaled(first, last, scales, -lows, weights);
    } else if (FORMAT == Q4_0) {
        float scale = unpackHalf2x16(raw[1].x)[g & 1];
        scaled(raw[0] & 0x0F0F0F0Fu, (raw[0] >> 4) & 0x0F0F0F0Fu, vec2(scale),
               vec2(-8.0 * scale), weights);
    } else if (FORMAT == Q4_1) {
        vec2 d = unpackHalf2x16(raw[1].x);
        scaled(raw[0] & 0x0F0F0F0Fu, (raw[0] >> 4) & 0x0F0F0F0Fu, vec2(d.x), vec2(d.y), weights);
    } else if (FORMAT == Q5_0 || FORMAT == Q5_1) {
        vec2 d = unpackHalf2x16(raw[1].y);
        float scale = FORMAT == Q5_0 ? d[g & 1] : d.x;
        float low = FORMAT == Q5_0 ? -16.0 * scale : d.y;
        uvec4 first = raw[0] & 0x0F0F0F0Fu;
        uvec4 last = (raw[0] >> 4) & 0x0F0F0F0Fu;
        first |= ((uvec4(raw[1].x) >> ks) & 0x01010101u) << 4;
        last |= ((uvec4(raw[1].x) >> (ks + 4)) & 0x01010101u) << 4;
        scaled(first, last, vec2(scale), vec2(low), weights);
    } else if (FORMAT == Q8_0) {
        f16vec4 scale = f16vec4(unpackHalf2x16(raw[2].x)[g & 1]);
        [[unroll]] for (uint k = 0; k < 4; k++) {
            weights[k] = scale * f16vec4(unpack8(int(raw[0][k])));
            weights[4 + k] = scale * f16vec4(unpack8(int(raw[1][k])));
        }
    } else if (FORMAT == F16) {
        [[unroll]] for (uint k = 0; k < 4; k++) {
            weights[2 * k] = f16vec4(unpackFloat2x16(raw[k].x), unpackFloat2x16(raw[k].y));
            weights[2 * k + 1] = f16vec4(unpackFloat2x16(raw[k].z), unpackFloat2x16(raw[k].w));
        }
    } else if (FORMAT == BF16) {
        [[unroll]] for (uint k = 0; k < 4; k++) {
            uvec4 high = raw[k] & 0xFFFF0000u;
            uvec4 low = raw[k] << 16;
            weights[2 * k] = f16vec4(uintBitsToFloat(uvec4(low.x, high.x, low.y, high.y)));
            weights[2 * k + 1] = f16vec4(uintBitsToFloat(uvec4(low.z, high.z, low.w, high.w)));
        }
    } else if (FORMAT == WIDE) {
        vec4 d = uintBitsToFloat(raw[2]);
        [[unroll]] for (uint k = 0; k < 4; k++) {
            weights[k] = f16vec4(fma(vec4(d.x), signed_bytes(raw[0][k]), vec4(d.z)));
            weights[4 + k] = f16vec4(fma(vec4(d.y), signed_bytes(raw[1][k]), vec4(d.w)));
        }
    } else if (FORMAT == MXFP4) {
        float scale = e8m0_half(bitfieldExtract(raw[1].x, int(8 * (g & 3)), 8));
        [[unroll]] for (uint k = 0; k < 4; k++) {
            weights[k] = f16vec4(scale * fp4(raw[0][k]));
            weights[4 + k] = f16vec4(scale * fp4(raw[0][k] >> 4));
        }
    } else {
        [[unroll]] for (uint k = 0; k < 8; k++) {
            weights[k] = f16vec4(uintBitsToFloat(raw[k]));
        }
    }
}
