// How the cache keeps the keys and values of 256 positions, which are a chunk.
//
// A chunk has the keys of all heads and then their values, as if those were the keys of
// more heads. Here both are called parts. Each is tiles of 16 positions by 16 elements
// (`tiles.glsl`). Rows are padded to whole tiles, and what was not written is zero.
//
// The elements are half floats, or bytes as the CPU's cache has them
// (`Kernels::to_q8`). Every 32 bytes of a row share a scale. The scales of all rows come
// after the tiles, one part after another.
//
// A full chunk can be packed into 4-bit integers, as the CPU's are (`Packed` in
// `kv.rs`). The lowest bit of its address is set then. It has one row after another, and
// one part after another:
//
// - 16 bytes for every 32 elements. The lower halves have the first 16 of them, and the
//   upper halves the others.
// - Their scales, which are the upper halves of floats.
// - What was taken out of the keys of each head, as floats.
// - In the first chunk of a context, the first rows in bytes, and then their scales.
//   They count, and not what the packed rows have in their place.

layout(constant_id = 1) const uint DIM = 64;

// Tiles that a key or a value goes across, and its groups of eight elements with its
// padding.
const uint TILES = (DIM + 15) / 16;
const uint ROW_QUADS = 2 * TILES;
// Elements that share a scale, and how many such groups a row has.
const uint GROUP = 32;
const uint GROUPS = (DIM + GROUP - 1) / GROUP;
// Rows at the start of a context that stay bytes (`KEPT_ROWS` in `kv.rs`).
const uint KEPT = 4;

// Eight elements of a chunk of bytes.
layout(buffer_reference, scalar, buffer_reference_align = 8) restrict readonly buffer Eights {
    uvec2 at[];
};
layout(buffer_reference, scalar, buffer_reference_align = 8) restrict writeonly buffer EightsOut {
    uvec2 at[];
};

// Where eight elements of a part are for `slot`: a quad of words with half floats, or two
// words with bytes.
uint key_at(uint part, uint slot, uint quad) {
    return (part * 256 + slot / 16 * 16) * ROW_QUADS + (quad / 2) * 32 + (slot % 16) * 2
        + quad % 2;
}

// Where the scale of a group of bytes is, in floats, in a chunk of `parts` parts.
uint scale_of(uint parts, uint part, uint slot, uint group) {
    return parts * 256 * 4 * TILES + (part * 256 + slot) * GROUPS + group;
}

// Where a group of 4-bit integers is, in quads of words.
uint packed_at(uint part, uint slot, uint group) {
    return (part * 256 + slot) * GROUPS + group;
}

// Where its scale is, in halves of words.
uint packed_scale_of(uint parts, uint part, uint slot, uint group) {
    return parts * 256 * GROUPS * 8 + packed_at(part, slot, group);
}

// Where what was taken out of the keys of a head starts, in words.
uint center_of(uint parts, uint head) {
    return parts * 256 * GROUPS / 2 * 9 + head * 16 * TILES;
}

// Where sixteen elements of one of the first rows are, in quads of words, in a chunk that
// has the keys of `heads_kept` heads, and where the scale of a group of them is, in words.
uint kept_of(uint parts, uint heads_kept, uint part, uint slot, uint tile) {
    return center_of(parts, heads_kept) / 4 + (part * KEPT + slot) * TILES + tile;
}

uint kept_scale_of(uint parts, uint heads_kept, uint part, uint slot, uint group) {
    return 4 * kept_of(parts, heads_kept, parts, 0, 0) + (part * KEPT + slot) * GROUPS + group;
}

// Four elements of a row of bytes, without their scale.
vec4 four_bytes(uint word) {
    int bits = int(word);
    return vec4(bitfieldExtract(bits, 0, 8), bitfieldExtract(bits, 8, 8),
                bitfieldExtract(bits, 16, 8), bitfieldExtract(bits, 24, 8));
}

// Packed integers are 0 to 15 and stand for -8 to 7. These make bytes of the lower or the
// upper halves of some, which are 16 times as large as they should be.
uvec4 lower_halves(uvec4 words) {
    return ((words ^ 0x88888888u) << 4) & 0xf0f0f0f0u;
}

uvec4 upper_halves(uvec4 words) {
    return (words ^ 0x88888888u) & 0xf0f0f0f0u;
}

// One half of a word as a float whose other bits are zero.
float half_word(uint word, uint which) {
    return uintBitsToFloat(which == 0 ? word << 16 : word & 0xffff0000u);
}
