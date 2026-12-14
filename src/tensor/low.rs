//! What the SIMD kernels share for the low-bit formats with blocks of 256
//! weights: Q2_K, Q3_K, IQ1, IQ2 and IQ3.
//!
//! Their weights are small integers times an integer factor per 16 or 32
//! weights, times one float per block. The factors, and where weights lie in
//! the grids of the IQ formats, are gathered here with plain integer
//! operations. The kernels load the weights and multiply. `quant.rs` has the
//! decoders that define the formats.

use std::sync::OnceLock;

use super::f16::f16_to_f32;
use super::iq_tables::{
    IQ1S_GRID, IQ1S_LEVELS, IQ2_LEVELS, IQ2S_GRID, IQ2XS_GRID, IQ2XXS_GRID, IQ3S_GRID, IQ3XXS_GRID,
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

// ---------------------------------------------------------------------------
// Tables
// ---------------------------------------------------------------------------

/// The tables a format reads, eight bytes per entry. They are written out
/// from the packed grids when a kernel first asks for them, so a program that
/// meets none of these formats does not hold them.
#[derive(Clone, Copy)]
pub(crate) struct Tables {
    /// The eight weights of each grid code: magnitudes for IQ2, and unsigned
    /// weights for IQ1, 0, 8 and 16 for -1, 0 and 1.
    pub grid: *const u64,
    /// The eight signs that seven stored bits stand for, as [`SIGN`] has
    /// them.
    pub signs: *const u64,
}

/// What the table of signs holds for plus and for minus: a factor of one or
/// minus one, which x86 applies with an instruction of its own and ARM with
/// a multiply, one instruction instead of the two a mask takes.
const SIGN: [u8; 2] = [1, 0xff];

/// Whether format `F` has one factor for each run of 32 weights, stored for
/// both of its sub-blocks of 16 ([`Scales::factors`]).
#[cfg(target_arch = "aarch64")]
pub(crate) const fn per_run(format: u8) -> bool {
    matches!(format, IQ1_S | IQ2_XXS | IQ3_XXS | IQ3_S)
}

/// The tables of format `F`.
pub(crate) fn tables<const F: u8>() -> Tables {
    static IQ1: OnceLock<Box<[u64]>> = OnceLock::new();
    static XXS: OnceLock<Box<[u64]>> = OnceLock::new();
    static XS: OnceLock<Box<[u64]>> = OnceLock::new();
    static S: OnceLock<Box<[u64]>> = OnceLock::new();
    static SIGNS: OnceLock<Box<[u64]>> = OnceLock::new();
    let grid = match F {
        IQ1_S | IQ1_M => Some(IQ1.get_or_init(|| {
            let levels = IQ1S_LEVELS.map(|level| 8 * (level + 1) as u8);
            written_out(&IQ1S_GRID, levels)
        })),
        IQ2_XXS => Some(XXS.get_or_init(|| written_out(&IQ2XXS_GRID, IQ2_LEVELS.map(|l| l as u8)))),
        IQ2_XS => Some(XS.get_or_init(|| written_out(&IQ2XS_GRID, IQ2_LEVELS.map(|l| l as u8)))),
        IQ2_S => Some(S.get_or_init(|| written_out(&IQ2S_GRID, IQ2_LEVELS.map(|l| l as u8)))),
        _ => None,
    };
    let signs = match F {
        IQ2_XXS | IQ2_XS | IQ3_XXS => Some(SIGNS.get_or_init(even_signs)),
        _ => None,
    };
    let pointer = |table: Option<&Box<[u64]>>| table.map_or(std::ptr::null(), |t| t.as_ptr());
    Tables {
        grid: pointer(grid),
        signs: pointer(signs),
    }
}

/// Writes a grid of packed codes out: each code holds eight 2-bit indices
/// into `levels`.
#[cold]
fn written_out(codes: &[u16], levels: [u8; 4]) -> Box<[u64]> {
    let entry = |code: &u16| {
        let level = |j: u32| levels[(code >> (2 * j)) as usize & 3];
        u64::from_le_bytes([0, 1, 2, 3, 4, 5, 6, 7].map(level))
    };
    codes.iter().map(entry).collect()
}

/// The signs that seven bits stand for: the eighth makes the number of minus
/// signs even.
#[cold]
fn even_signs() -> Box<[u64]> {
    let entry = |seven: u32| {
        let eight = seven | (seven.count_ones() & 1) << 7;
        let sign = |j: u32| SIGN[(eight >> j) as usize & 1];
        u64::from_le_bytes([0, 1, 2, 3, 4, 5, 6, 7].map(sign))
    };
    (0..128).map(entry).collect()
}

// ---------------------------------------------------------------------------
// The fields of a block
// ---------------------------------------------------------------------------

/// What scales a block: a weight of sub-block `sub` is `scale * factors[sub]`
/// times its integer, less `minimum * minimums[sub]`, which only Q2_K has.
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
// Loops over an index vectorize here, and over an iterator they do not.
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
        let short = |at: usize| (block.add(at) as *const u16).read_unaligned().to_le();
        let word = |at: usize| (block.add(at) as *const u32).read_unaligned().to_le();
        // An odd number per run of 32 weights, or per sub-block of 16.
        let odd = |value: u32| 2 * value as i16 + 1;
        // Both factors of run `run` at once.
        let both = |out: &mut [i16; 16], run: usize, factor: i16| {
            let pair = factor as u32 * 0x0001_0001;
            (out.as_mut_ptr().add(2 * run) as *mut u32).write_unaligned(pair);
        };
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
                for run in 0..8 {
                    let bits = short(34 + 2 * run) as u32;
                    both(&mut out.factors, run, odd((bits >> 12) & 7));
                }
            }
            IQ1_M => {
                let words = [short(48), short(50), short(52), short(54)];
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
                for run in 0..8 {
                    both(&mut out.factors, run, odd(word(first + stride * run) >> 28));
                }
            }
            IQ2_XS | IQ2_S => {
                let first = if F == IQ2_XS { 66 } else { 74 };
                out.scale = f16_to_f32(short(0)) * 0.125;
                for run in 0..8 {
                    let nibbles = byte(first + run) as u32;
                    out.factors[2 * run] = odd(nibbles & 15);
                    out.factors[2 * run + 1] = odd(nibbles >> 4);
                }
            }
            _ => {
                out.scale = f16_to_f32(short(0));
                for run in 0..8 {
                    let nibbles = byte(106 + run / 2) as u32;
                    both(
                        &mut out.factors,
                        run,
                        odd((nibbles >> (4 * (run % 2))) & 15),
                    );
                }
            }
        }
    }
    out
}

/// Where the four groups of eight weights of run `run` lie in the grid of an
/// IQ1 or IQ2 format.
///
/// # Safety
///
/// `block` must hold `bytes(F)` bytes, and `run` must be below 8.
#[inline(always)]
pub(crate) unsafe fn places<const F: u8>(block: *const u8, run: usize) -> [usize; 4] {
    // SAFETY: guaranteed by the caller.
    unsafe {
        let byte = |at: usize| *block.add(at) as usize;
        let short = |at: usize| (block.add(at) as *const u16).read_unaligned().to_le() as usize;
        match F {
            IQ2_XXS => {
                let at = 2 + 8 * run;
                [byte(at), byte(at + 1), byte(at + 2), byte(at + 3)]
            }
            IQ2_XS => {
                let at = 2 + 8 * run;
                [
                    short(at) & 511,
                    short(at + 2) & 511,
                    short(at + 4) & 511,
                    short(at + 6) & 511,
                ]
            }
            IQ2_S => {
                let at = 2 + 4 * run;
                let high = byte(66 + run) << 8;
                [
                    byte(at) | high & 0x300,
                    byte(at + 1) | high >> 2 & 0x300,
                    byte(at + 2) | high >> 4 & 0x300,
                    byte(at + 3) | high >> 6 & 0x300,
                ]
            }
            IQ1_S => {
                let at = 2 + 4 * run;
                let high = short(34 + 2 * run) << 8;
                [
                    byte(at) | high & 0x700,
                    byte(at + 1) | high >> 3 & 0x700,
                    byte(at + 2) | high >> 6 & 0x700,
                    byte(at + 3) | high >> 9 & 0x700,
                ]
            }
            _ => {
                let (at, high) = (4 * run, short(32 + 2 * run) << 8);
                [
                    byte(at) | high & 0x700,
                    byte(at + 1) | high >> 4 & 0x700,
                    byte(at + 2) | high >> 8 & 0x700,
                    byte(at + 3) | high >> 12 & 0x700,
                ]
            }
        }
    }
}

/// Where the signs of those groups lie in the table of signs, for the formats
/// that store seven bits of them.
///
/// # Safety
///
/// As for [`places`].
#[inline(always)]
pub(crate) unsafe fn sign_places<const F: u8>(block: *const u8, run: usize) -> [usize; 4] {
    // SAFETY: guaranteed by the caller.
    unsafe {
        if F == IQ2_XS {
            let short = |at: usize| (block.add(at) as *const u16).read_unaligned().to_le() as usize;
            let at = 2 + 8 * run;
            return [
                short(at) >> 9,
                short(at + 2) >> 9,
                short(at + 4) >> 9,
                short(at + 6) >> 9,
            ];
        }
        let word = match F {
            IQ2_XXS => block.add(6 + 8 * run),
            _ => block.add(66 + 4 * run),
        };
        let word = (word as *const u32).read_unaligned().to_le() as usize;
        [
            word & 127,
            word >> 7 & 127,
            word >> 14 & 127,
            word >> 21 & 127,
        ]
    }
}

/// The 32 signs of a run of IQ2_S or IQ3_S, a set bit for a minus.
///
/// # Safety
///
/// As for [`places`].
#[inline(always)]
pub(crate) unsafe fn sign_bits<const F: u8>(block: *const u8, run: usize) -> u32 {
    let first = if F == IQ2_S { 34 } else { 74 };
    // SAFETY: guaranteed by the caller.
    unsafe {
        (block.add(first + 4 * run) as *const u32)
            .read_unaligned()
            .to_le()
    }
}

/// The magnitudes of a run of IQ3_XXS or IQ3_S, four to a word.
///
/// # Safety
///
/// As for [`places`].
#[cfg(target_arch = "x86_64")]
#[inline(always)]
pub(crate) unsafe fn iq3_words<const F: u8>(block: *const u8, run: usize) -> [u32; 8] {
    // SAFETY: guaranteed by the caller.
    unsafe {
        let mut words = [0; 8];
        for (k, word) in words.iter_mut().enumerate() {
            let byte = *block.add(2 + 8 * run + k) as usize;
            *word = if F == IQ3_XXS {
                IQ3XXS_GRID[byte]
            } else {
                let high = (*block.add(66 + run) as usize) << 8;
                IQ3S_GRID[byte | high >> k & 0x100]
            };
        }
        words
    }
}

/// Where the magnitudes of a run of IQ3_XXS or IQ3_S lie in their grid, a
/// word of four for each place, and the grid.
///
/// # Safety
///
/// As for [`places`].
#[cfg(target_arch = "aarch64")]
#[inline(always)]
pub(crate) unsafe fn iq3_places<const F: u8>(
    block: *const u8,
    run: usize,
) -> ([usize; 8], *const u32) {
    // SAFETY: guaranteed by the caller.
    unsafe {
        // A load for each byte: one load of all eight takes longer to take
        // apart than the loads it saves.
        let mut places = [0; 8];
        for (k, place) in places.iter_mut().enumerate() {
            let byte = *block.add(2 + 8 * run + k) as usize;
            *place = if F == IQ3_XXS {
                byte
            } else {
                let high = (*block.add(66 + run) as usize) << 8;
                byte | high >> k & 0x100
            };
        }
        let grid = match F {
            IQ3_XXS => IQ3XXS_GRID.as_ptr(),
            _ => IQ3S_GRID.as_ptr(),
        };
        (places, grid)
    }
}

/// What joins the weights of the four groups of a run of IQ1, a byte each: 2
/// where the weights of a group are one more than the grid has them, and 0
/// where they are one less.
///
/// # Safety
///
/// As for [`places`].
#[inline(always)]
pub(crate) unsafe fn ups<const F: u8>(block: *const u8, run: usize) -> u32 {
    // SAFETY: guaranteed by the caller.
    unsafe {
        let short = |at: usize| (block.add(at) as *const u16).read_unaligned().to_le() as u32;
        if F == IQ1_S {
            let down = short(34 + 2 * run) >> 15;
            return (1 - down) * 0x0202_0202;
        }
        // A set bit takes one off the weights of its group.
        let bits = !short(32 + 2 * run);
        let up = |bit: u32, place: u32| (bits >> bit & 1) << (place + 1);
        up(3, 0) | up(7, 8) | up(11, 16) | up(15, 24)
    }
}
