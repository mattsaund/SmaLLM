// What the matrix units read and write: rows of half floats, in tiles of 16
// rows by 16 elements. A tile is 256 half floats, one row after another. The
// tiles of 16 rows come after each other, and then those of the next 16 rows.
//
// Products of a matrix are stored 16 times smaller than they are, see
// `matmul.comp`.

// Where an element of a row is. Rows are `width` wide, a multiple of 16.
uint tile_at(uint row, uint column, uint width) {
    return (row / 16) * 16 * width + (column / 16) * 256 + (row % 16) * 16 + column % 16;
}

// The same for group `i` of four elements, in groups of four.
uint tile_of_four(uint row, uint i, uint width) {
    return (row / 16) * 4 * width + (i / 4) * 64 + (row % 16) * 4 + i % 4;
}

vec4 halves4(uvec2 words) {
    return vec4(unpackHalf2x16(words.x), unpackHalf2x16(words.y));
}

uvec2 packed4(vec4 value) {
    return uvec2(packHalf2x16(value.xy), packHalf2x16(value.zw));
}
