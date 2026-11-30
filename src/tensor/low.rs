//! What the SIMD kernels share for the low-bit formats with blocks of 256
//! weights: Q2_K, Q3_K, IQ1, IQ2 and IQ3.
//!
//! Their weights are small integers times an integer factor per 16 or 32
//! weights, times one float per block. The factors, and the indices into the
//! grids of the IQ formats, are gathered here with plain integer operations.
//! The kernels expand the grid codes and multiply. `quant.rs` has the
//! decoders that define the formats.

use super::f16::f16_to_f32;
use super::iq_tables::{
    IQ1S_GRID, IQ2_LEVELS, IQ2S_GRID, IQ2XS_GRID, IQ2XXS_GRID, IQ3S_GRID, IQ3XXS_GRID,
};

// The formats, as const arguments of the kernels.
pub const Q2_K: u8 = 0;
pub const Q3_K: u8 = 1;
pub const IQ1_S: u8 = 2;
pub const IQ1_M: u8 = 3;
pub const IQ2_XXS: u8 = 4;
pub const IQ2_XS: u8 = 5;
pub const IQ2_S: u8 = 6;
pub const IQ3_XXS: u8 = 7;
pub const IQ3_S: u8 = 8;

/// Bytes in a block.
pub const fn bytes(format: u8) -> usize {
    [84, 110, 50, 56, 66, 74, 82, 98, 110][format as usize]
}

/// True for the formats that store magnitudes from a grid and signs. The
/// others read as unsigned integers with a zero point. AVX2 multiplies the
/// two kinds in different ways.
#[cfg(target_arch = "x86_64")]
pub const fn signed(format: u8) -> bool {
    format >= IQ2_XXS
}

/// The zero point of the formats that have one.
pub const fn zero(format: u8) -> i32 {
    match format {
        Q3_K => 4,
        IQ1_S | IQ1_M => 9,
        _ => 0,
    }
}

/// What scales a block of a low-bit format: a weight of sub-block `sub` is
/// `scale * factors[sub]` times its integer, less `minimum * minimums[sub]`,
/// which only Q2_K has.
pub(crate) struct Scales {
    pub scale: f32,
    pub factors: [i16; 16],
    pub minimum: f32,
    pub minimums: [i16; 16],
}

/// The scales of a block of format `F`.
///
/// # Safety
///
/// `block` must hold `bytes(F)` bytes.
#[inline(always)]
#[allow(clippy::needless_range_loop)]
pub(crate) unsafe fn scales<const F: u8>(block: *const u8) -> Scales {
    let mut out = Scales {
        scale: 0.0,
        factors: [0; 16],
        minimum: 0.0,
        minimums: [0; 16],
    };
    // SAFETY: guaranteed by the caller. Every format's fields lie inside its
    // block.
    unsafe {
        let byte = |at: usize| *block.add(at);
        let short = |at: usize| u16::from_le_bytes([byte(at), byte(at + 1)]);
        let word = |at: usize| (block.add(at) as *const u32).read_unaligned().to_le();
        // An odd number per run of 32 weights, or per sub-block of 16.
        let odd = |value: u32| 2 * value as i16 + 1;
        match F {
            Q2_K => {
                out.scale = f16_to_f32(short(80));
                out.minimum = f16_to_f32(short(82));
                for sub in 0..16 {
                    out.factors[sub] = (byte(sub) & 15) as i16;
                    out.minimums[sub] = (byte(sub) >> 4) as i16;
                }
            }
            Q3_K => {
                out.scale = f16_to_f32(short(108));
                // Four bits of each scale in bytes 0..8, two in 8..12.
                for sub in 0..16 {
                    let (column, group) = (sub % 4, sub / 4);
                    let nibbles = byte(96 + (group % 2) * 4 + column);
                    let low = (nibbles >> (4 * (group / 2))) & 15;
                    let high = (byte(104 + column) >> (2 * group)) & 3;
                    out.factors[sub] = (low | (high << 4)) as i16 - 32;
                }
            }
            IQ1_S => {
                out.scale = f16_to_f32(short(0)) / 8.0;
                for sub in 0..16 {
                    let bits = short(34 + 2 * (sub / 2)) as u32;
                    out.factors[sub] = odd((bits >> 12) & 7);
                }
            }
            IQ1_M => {
                let words = [48, 50, 52, 54].map(short);
                let bits = (words[0] >> 12)
                    | ((words[1] >> 8) & 0x00f0)
                    | ((words[2] >> 4) & 0x0f00)
                    | (words[3] & 0xf000);
                out.scale = f16_to_f32(bits) / 8.0;
                for sub in 0..16 {
                    out.factors[sub] = odd((words[sub / 4] as u32 >> (3 * (sub % 4))) & 7);
                }
            }
            IQ2_XXS | IQ3_XXS => {
                let (scale, first, stride) = match F {
                    IQ2_XXS => (0.125, 6, 8),
                    _ => (0.25, 66, 4),
                };
                out.scale = f16_to_f32(short(0)) * scale;
                for sub in 0..16 {
                    out.factors[sub] = odd(word(first + stride * (sub / 2)) >> 28);
                }
            }
            IQ2_XS | IQ2_S => {
                let first = if F == IQ2_XS { 66 } else { 74 };
                out.scale = f16_to_f32(short(0)) * 0.125;
                for sub in 0..16 {
                    let nibbles = byte(first + sub / 2) as u32;
                    out.factors[sub] = odd((nibbles >> (4 * (sub % 2))) & 15);
                }
            }
            _ => {
                out.scale = f16_to_f32(short(0));
                for sub in 0..16 {
                    let nibbles = byte(106 + sub / 4) as u32;
                    out.factors[sub] = odd((nibbles >> (4 * (sub / 2 % 2))) & 15);
                }
            }
        }
    }
    out
}

/// The grid codes of the four groups of eight in run `run` of 32 weights, 16
/// bits each, and a byte for each group: its signs (IQ2), or 2 where its
/// weights are one more than the grid has them and 0 where they are one less
/// (IQ1). See the constants for `F`.
///
/// # Safety
///
/// `block` must hold `bytes(F)` bytes, and `run` must be below 8.
#[inline(always)]
pub(crate) unsafe fn codes<const F: u8>(block: *const u8, run: usize) -> (u64, u32) {
    // SAFETY: guaranteed by the caller.
    unsafe {
        let byte = |at: usize| *block.add(at) as usize;
        let short = |at: usize| u16::from_le_bytes([*block.add(at), *block.add(at + 1)]) as usize;
        let word = |at: usize| (block.add(at) as *const u32).read_unaligned().to_le();
        let join = |codes: [u16; 4]| {
            codes[0] as u64
                | (codes[1] as u64) << 16
                | (codes[2] as u64) << 32
                | (codes[3] as u64) << 48
        };
        match F {
            IQ2_XXS => {
                let at = 2 + 8 * run;
                let code = |l: usize| IQ2XXS_GRID[byte(at + l)];
                let codes = join([code(0), code(1), code(2), code(3)]);
                (codes, even_signs4(word(at + 4)))
            }
            IQ2_XS => {
                let at = 2 + 8 * run;
                let (a, b, c, d) = (short(at), short(at + 2), short(at + 4), short(at + 6));
                let code = |bits: usize| IQ2XS_GRID[bits & 511];
                let codes = join([code(a), code(b), code(c), code(d)]);
                // Seven bits of signs above each code.
                let seven = (a >> 9) | (b >> 9) << 7 | (c >> 9) << 14 | (d >> 9) << 21;
                (codes, even_signs4(seven as u32))
            }
            IQ2_S => {
                let at = 2 + 4 * run;
                let high = byte(66 + run);
                let code = |l: usize| IQ2S_GRID[byte(at + l) | ((high << (8 - 2 * l)) & 0x300)];
                let codes = join([code(0), code(1), code(2), code(3)]);
                (codes, word(34 + 4 * run))
            }
            IQ1_S => {
                let at = 2 + 4 * run;
                let bits = short(34 + 2 * run);
                let code = |l: usize| IQ1S_GRID[byte(at + l) | ((bits >> (3 * l)) & 7) << 8];
                let codes = join([code(0), code(1), code(2), code(3)]);
                let up = if bits & 0x8000 != 0 { 0 } else { 0x0202_0202 };
                (codes, up)
            }
            _ => {
                let (low, high) = (byte(32 + 2 * run), byte(33 + 2 * run));
                let code = |l: usize, bits: usize| IQ1S_GRID[byte(4 * run + l) | (bits & 7) << 8];
                let codes = join([
                    code(0, low),
                    code(1, low >> 4),
                    code(2, high),
                    code(3, high >> 4),
                ]);
                // A set bit takes one off the weights of its group.
                let up = |bits: usize, place: u32| ((bits as u32 >> 2) & 2 ^ 2) << place;
                let ups = up(low, 0) | up(low >> 4, 8) | up(high, 16) | up(high >> 4, 24);
                (codes, ups)
            }
        }
    }
}

/// The magnitudes of run `run` of 32 weights of IQ3_XXS or IQ3_S, four to a
/// word, and the four bytes of their signs.
///
/// # Safety
///
/// As for [`codes`].
#[inline(always)]
pub(crate) unsafe fn iq3_words<const F: u8>(block: *const u8, run: usize) -> ([u32; 8], u32) {
    // SAFETY: guaranteed by the caller.
    unsafe {
        let byte = |at: usize| *block.add(at) as usize;
        let word = |at: usize| (block.add(at) as *const u32).read_unaligned().to_le();
        let at = 2 + 8 * run;
        let mut words = [0u32; 8];
        if F == IQ3_XXS {
            for (k, out) in words.iter_mut().enumerate() {
                *out = IQ3XXS_GRID[byte(at + k)];
            }
            return (words, even_signs4(word(66 + 4 * run)));
        }
        let high = byte(66 + run);
        for (k, out) in words.iter_mut().enumerate() {
            *out = IQ3S_GRID[byte(at + k) | ((high >> k) & 1) << 8];
        }
        (words, word(74 + 4 * run))
    }
}

/// [`even_signs`] of the four groups of seven bits in `stored`.
#[inline(always)]
fn even_signs4(stored: u32) -> u32 {
    // Each seven bits to a byte of their own.
    let spread = stored & 0x7f
        | (stored & 0x3f80) << 1
        | (stored & 0x1f_c000) << 2
        | (stored & 0xfe0_0000) << 3;
    // The parity of each byte, gathered in its lowest bit.
    let folded = spread ^ spread >> 4;
    let folded = folded ^ folded >> 2;
    let parity = (folded ^ folded >> 1) & 0x0101_0101;
    spread | parity << 7
}

/// The bytes that stand for the 2-bit indices of a grid code in a shuffle:
/// index `i` at place `i` and at place `4 * i`, since a byte of a code holds
/// indices at both. See [`codes`].
pub(crate) const fn lookup(levels: [i8; 4]) -> [i8; 16] {
    let mut table = [0; 16];
    let mut i = 0;
    while i < 4 {
        table[i] = levels[i];
        table[4 * i] = levels[i];
        i += 1;
    }
    table
}

/// The levels of IQ2 grids, and of IQ1 grids as eighths with the zero point
/// that [`zero`] has for them: 0, 8 and 16 for -1, 0 and 1.
pub(crate) static IQ2_LOOKUP: [i8; 16] = lookup(IQ2_LEVELS);
pub(crate) static IQ1_LOOKUP: [i8; 16] = lookup([0, 8, 16, 0]);
