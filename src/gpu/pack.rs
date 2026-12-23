//! Weights in the layouts that the Vulkan shaders read.
//!
//! A row is a whole number of quads, pieces of 16 bytes, so that a shader
//! loads four words at a time whatever the format. Nothing is rounded: each
//! format keeps its codes and scales, in another order. `formats.glsl` has
//! the other side of this.
//!
//! Weights come in groups of 32. The 4-bit codes of a group are one quad,
//! whose byte `j` has weight `j` in its low half and weight `16 + j` in its
//! high half. Fields of two bits and of one bit are placed so that a shift
//! and a mask leave the fields of four neighbors in the four bytes of a word.
//!
//! MXFP4 is the one format whose codes are not numbers: each stands for one
//! of sixteen levels, which the shaders look up.

use crate::tensor::TensorType;
use crate::tensor::f16::{E4M3, f32_to_f16};
use crate::tensor::quant::{DecodedRow, decode_row};

/// A format as the shaders number them.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Format {
    F32 = 0,
    F16 = 1,
    Q4_0 = 2,
    Q8_0 = 3,
    Q4K = 4,
    Q6K = 5,
    Q5K = 6,
    Q3K = 7,
    Q2K = 8,
    Q4_1 = 9,
    Q5_0 = 10,
    Q5_1 = 11,
    Bf16 = 12,
    /// 8-bit integers with a scale and an offset for every 16, which any
    /// quantized format turns into exactly.
    Wide = 13,
    /// 4-bit codes of levels, with a power of two for every 32.
    Mxfp4 = 14,
}

impl Format {
    /// The format that weights of type `ty` are kept in.
    pub fn of(ty: TensorType) -> Format {
        match ty {
            TensorType::F32 => Format::F32,
            // 8-bit floats become 16-bit ones, times the factor of their row.
            // The rounding is a hundredth of the format's own.
            TensorType::F16 | TensorType::F8E4M3 => Format::F16,
            TensorType::BF16 => Format::Bf16,
            TensorType::Q4_0 => Format::Q4_0,
            TensorType::Q4_1 => Format::Q4_1,
            TensorType::Q5_0 => Format::Q5_0,
            TensorType::Q5_1 => Format::Q5_1,
            TensorType::Q8_0 => Format::Q8_0,
            TensorType::Q2K => Format::Q2K,
            TensorType::Q3K => Format::Q3K,
            TensorType::Q4K => Format::Q4K,
            TensorType::Q5K => Format::Q5K,
            TensorType::Q6K => Format::Q6K,
            TensorType::Mxfp4 => Format::Mxfp4,
            _ => Format::Wide,
        }
    }

    /// Quads of a row of `cols` weights.
    pub fn row_quads(self, cols: usize) -> usize {
        let groups = cols.div_ceil(32);
        let blocks = groups / 8;
        match self {
            Format::F32 => 8 * groups,
            Format::F16 | Format::Bf16 => 4 * groups,
            Format::Q4_0 => groups + groups.div_ceil(8),
            Format::Q8_0 => 2 * groups + groups.div_ceil(8),
            Format::Q4K => 9 * blocks,
            Format::Q5K => 11 * blocks,
            Format::Q6K => 13 * blocks + blocks.div_ceil(8),
            Format::Q3K => 7 * blocks,
            Format::Q2K => 5 * blocks + blocks.div_ceil(4),
            Format::Q4_1 => groups + groups.div_ceil(4),
            Format::Q5_0 => groups + groups.div_ceil(4) + groups.div_ceil(8),
            Format::Q5_1 => groups + 2 * groups.div_ceil(4),
            Format::Wide => 3 * groups,
            // A byte of exponent for each group.
            Format::Mxfp4 => groups + groups.div_ceil(16),
        }
    }
}

/// The 4-bit codes of a group.
fn nibbles(codes: &[i8], out: &mut [u32]) {
    for (word, out) in out.iter_mut().enumerate() {
        let byte = |j: usize| (codes[j] as u32 & 15) | (codes[16 + j] as u32 & 15) << 4;
        *out = (0..4).map(|b| byte(4 * word + b) << (8 * b)).sum();
    }
}

/// One 2-bit field from each of 16 codes, the bits from `shift` on.
fn pairs(codes: &[i8], shift: u32) -> u32 {
    let field = |weight: usize| (codes[weight] as u32 >> shift) & 3;
    (0..16)
        .map(|weight| field(weight) << (8 * (weight % 4) + 2 * (weight / 4)))
        .sum()
}

/// One bit from each of 32 codes.
fn singles(codes: &[i8], shift: u32) -> u32 {
    let field = |weight: usize| (codes[weight] as u32 >> shift) & 1;
    (0..32)
        .map(|weight| field(weight) << (8 * (weight % 4) + weight / 4))
        .sum()
}

/// Sixteen 6-bit fields, from the lowest bit up.
fn sixes(fields: impl Iterator<Item = u8>) -> [u32; 3] {
    let mut bits = 0u128;
    for (index, field) in fields.enumerate() {
        bits |= u128::from(field & 63) << (6 * index);
    }
    [bits as u32, (bits >> 32) as u32, (bits >> 64) as u32]
}

fn u16_at(bytes: &[u8], at: usize) -> u32 {
    u32::from(u16::from_le_bytes([bytes[at], bytes[at + 1]]))
}

/// Puts 16-bit values into words, two to each.
fn put_halves(values: impl Iterator<Item = u32>, out: &mut [u32]) {
    out.fill(0);
    for (index, value) in values.enumerate() {
        out[index / 2] |= value << (16 * (index % 2));
    }
}

/// The scale and the minimum of each group in a Q4_K or Q5_K block, in the
/// order the shaders read them, then the scales of both.
fn k_head(block: &[u8]) -> [u32; 4] {
    let packed = &block[4..16];
    let scale = |j: usize| match j {
        0..4 => packed[j] & 63,
        _ => (packed[j + 4] & 15) | (packed[j - 4] >> 6) << 4,
    };
    let low = |j: usize| match j {
        0..4 => packed[j + 4] & 63,
        _ => (packed[j + 4] >> 4) | (packed[j] >> 6) << 4,
    };
    let [a, b, c] = sixes((0..8).map(scale).chain((0..8).map(low)));
    [a, b, c, u16_at(block, 0) | u16_at(block, 2) << 16]
}

/// Packs one row of `cols` weights of type `ty` into `out`, which holds as
/// many words as `format` takes. That is the type's own format, or the wide
/// one, which every type can be read in. The row comes with the factor that
/// 8-bit floats have, which is 1 for the other types. `decoded` is scratch.
pub fn pack_row(
    format: Format,
    ty: TensorType,
    cols: usize,
    (row, scale): (&[u8], f32),
    decoded: &mut DecodedRow,
    out: &mut [u32],
) {
    debug_assert!(format == Format::of(ty) || format == Format::Wide);
    let groups = cols.div_ceil(32);
    debug_assert_eq!(out.len(), 4 * format.row_quads(cols));
    let blocks = || row.chunks_exact(ty.block_bytes());
    match format {
        Format::F32 => {
            out.fill(0);
            for (out, word) in out.iter_mut().zip(row.chunks_exact(4)) {
                *out = u32::from_le_bytes([word[0], word[1], word[2], word[3]]);
            }
            return;
        }
        Format::F16 if ty == TensorType::F8E4M3 => {
            let half = |&raw: &u8| u32::from(f32_to_f16(scale * E4M3[usize::from(raw)]));
            return put_halves(row.iter().map(half), out);
        }
        Format::F16 | Format::Bf16 => {
            let halves = row.chunks_exact(2).map(|half| u16_at(half, 0));
            return put_halves(halves, out);
        }
        Format::Mxfp4 => {
            // A block's codes are laid out as the shaders read 4-bit codes.
            // Its exponent goes after all the codes, a byte for each group.
            out.fill(0);
            for (g, block) in blocks().enumerate() {
                for (word, codes) in block[1..].chunks_exact(4).enumerate() {
                    out[4 * g + word] =
                        u32::from_le_bytes([codes[0], codes[1], codes[2], codes[3]]);
                }
                out[4 * groups + g / 4] |= u32::from(block[0]) << (8 * (g % 4));
            }
            return;
        }
        _ => decode_row(ty, row, decoded),
    }
    let q = &decoded.q[..];
    let group = |g: usize| &q[32 * g..32 * g + 32];
    match format {
        Format::Q4_0 | Format::Q4_1 | Format::Q5_0 | Format::Q5_1 => {
            let five = matches!(format, Format::Q5_0 | Format::Q5_1);
            // The decoders center the codes of the formats without minimums.
            let center = match format {
                Format::Q4_0 => 8,
                Format::Q5_0 => 16,
                _ => 0,
            };
            let mut tail = 4 * groups;
            let mut bits = vec![0u32; if five { groups } else { 0 }];
            for g in 0..groups {
                let codes: [i8; 32] = std::array::from_fn(|i| group(g)[i] + center);
                nibbles(&codes, &mut out[4 * g..4 * g + 4]);
                if five {
                    bits[g] = singles(&codes, 4);
                }
            }
            out[tail..].fill(0);
            if five {
                out[tail..tail + groups].copy_from_slice(&bits);
                tail += groups.next_multiple_of(4);
            }
            match format {
                Format::Q4_0 | Format::Q5_0 => {
                    put_halves(blocks().map(|block| u16_at(block, 0)), &mut out[tail..]);
                }
                _ => {
                    for (out, block) in out[tail..].iter_mut().zip(blocks()) {
                        *out = u16_at(block, 0) | u16_at(block, 2) << 16;
                    }
                }
            }
        }
        Format::Q8_0 => {
            for g in 0..groups {
                for (word, codes) in group(g).chunks_exact(4).enumerate() {
                    out[8 * g + word] = u32::from_le_bytes([
                        codes[0] as u8,
                        codes[1] as u8,
                        codes[2] as u8,
                        codes[3] as u8,
                    ]);
                }
            }
            let scales = blocks().map(|block| u16_at(block, 0));
            put_halves(scales, &mut out[8 * groups..]);
        }
        Format::Q4K | Format::Q5K => {
            let quads = if format == Format::Q4K { 9 } else { 11 };
            for (index, block) in blocks().enumerate() {
                let out = &mut out[4 * quads * index..4 * quads * (index + 1)];
                out[..4].copy_from_slice(&k_head(block));
                for k in 0..8 {
                    let codes = group(8 * index + k);
                    nibbles(codes, &mut out[4 + 4 * k..8 + 4 * k]);
                    if format == Format::Q5K {
                        out[36 + k] = singles(codes, 4);
                    }
                }
            }
        }
        Format::Q6K => {
            let count = groups / 8;
            for (index, block) in blocks().enumerate() {
                let out = &mut out[52 * index..52 * (index + 1)];
                for k in 0..8 {
                    // The decoder centers the codes.
                    let codes: [i8; 32] = std::array::from_fn(|i| group(8 * index + k)[i] + 32);
                    nibbles(&codes, &mut out[4 * k..4 * k + 4]);
                    out[32 + 2 * k] = pairs(&codes[..16], 4);
                    out[33 + 2 * k] = pairs(&codes[16..], 4);
                }
                for (word, scales) in block[192..208].chunks_exact(4).enumerate() {
                    out[48 + word] =
                        u32::from_le_bytes([scales[0], scales[1], scales[2], scales[3]]);
                }
            }
            let scales = blocks().map(|block| u16_at(block, 208));
            put_halves(scales, &mut out[52 * count..]);
        }
        Format::Q3K => {
            for (index, block) in blocks().enumerate() {
                let out = &mut out[28 * index..28 * (index + 1)];
                for k in 0..8 {
                    let codes: [i8; 32] = std::array::from_fn(|i| group(8 * index + k)[i] + 4);
                    out[2 * k] = pairs(&codes[..16], 0);
                    out[2 * k + 1] = pairs(&codes[16..], 0);
                    out[16 + k] = singles(&codes, 2);
                }
                // Four bits of each of 16 scales, then their upper two.
                let packed = &block[96..108];
                let scale = |j: usize| {
                    let low = match j {
                        0..8 => packed[j] & 15,
                        _ => packed[j - 8] >> 4,
                    };
                    low | ((packed[8 + j % 4] >> (2 * (j / 4))) & 3) << 4
                };
                out[24..27].copy_from_slice(&sixes((0..16).map(scale)));
                out[27] = u16_at(block, 108);
            }
        }
        Format::Q2K => {
            let count = groups / 8;
            for (index, block) in blocks().enumerate() {
                let out = &mut out[20 * index..20 * (index + 1)];
                for k in 0..8 {
                    let codes = group(8 * index + k);
                    out[2 * k] = pairs(&codes[..16], 0);
                    out[2 * k + 1] = pairs(&codes[16..], 0);
                }
                for (word, scales) in block[..16].chunks_exact(4).enumerate() {
                    out[16 + word] =
                        u32::from_le_bytes([scales[0], scales[1], scales[2], scales[3]]);
                }
            }
            let tail = &mut out[20 * count..];
            tail.fill(0);
            for (out, block) in tail.iter_mut().zip(blocks()) {
                *out = u16_at(block, 80) | u16_at(block, 82) << 16;
            }
        }
        Format::Wide => {
            for g in 0..groups {
                let out = &mut out[12 * g..12 * g + 12];
                for (word, codes) in group(g).chunks_exact(4).enumerate() {
                    out[word] = u32::from_le_bytes([
                        codes[0] as u8,
                        codes[1] as u8,
                        codes[2] as u8,
                        codes[3] as u8,
                    ]);
                }
                for half in 0..2 {
                    out[8 + half] = decoded.scale[2 * g + half].to_bits();
                    out[10 + half] = decoded.offset[2 * g + half].to_bits();
                }
            }
        }
        Format::F32 | Format::F16 | Format::Bf16 | Format::Mxfp4 => unreachable!("packed above"),
    }
}
