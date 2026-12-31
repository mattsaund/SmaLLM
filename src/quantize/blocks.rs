//! Rows of weights packed into the blocks of the formats that need no grid:
//! those with one scale for a few weights, the K formats, the ternary ones, the
//! small floats and IQ4.
//!
//! Each function writes what ggml writes for the same row, to the last bit. The
//! layouts are those that `src/tensor/quant.rs` reads.

use super::search::{
    Groups, LANES, Lane, Levels, Steps, affine, by_turns, nearest, positive, symmetric,
};
use crate::tensor::f16::{f16_to_f32, f32_to_f16};
use crate::tensor::quant::{IQ4_NL_LEVELS, MXFP4_LEVELS, e8m0_half, ue4m3_half};

/// Packs a row of weights into blocks. `importance` has a number for each column
/// that says how much its weights matter.
pub(super) type Encoder = fn(row: &[f32], importance: Option<&[f32]>, out: &mut [u8]);

/// A group whose largest value is below this counts as zero.
const NOTHING: f32 = 1e-15;

/// The groups of `N` values in `x`, side by side. The last ones are zero where
/// `x` has less than [`LANES`].
#[inline(always)]
fn groups<const N: usize>(x: &[f32]) -> Groups<N> {
    let mut groups = [[0.0; LANES]; N];
    for (g, x) in x.chunks_exact(N).take(LANES).enumerate() {
        for (groups, &x) in groups.iter_mut().zip(x) {
            groups[g] = x;
        }
    }
    groups
}

/// The way back: the levels of the groups one group after the other.
#[inline(always)]
fn in_order<const N: usize>(levels: &Levels<N>, out: &mut [u8]) {
    for (g, out) in out.chunks_exact_mut(N).take(LANES).enumerate() {
        for (levels, out) in levels.iter().zip(out) {
            *out = levels[g] as u8;
        }
    }
}

/// The sum of the squares.
pub(super) fn squares(x: &[f32]) -> f32 {
    let mut sum = 0.0;
    for x in x {
        sum += x * x;
    }
    sum
}

/// How much each value matters: what the importance matrix says of its column,
/// times its own size, which `spread` keeps from zero.
#[inline(always)]
fn weighed<const N: usize>(x: &Groups<N>, importance: &[f32], spread: f32) -> Groups<N> {
    let mut weights = groups::<N>(importance);
    for (weights, x) in weights.iter_mut().zip(x) {
        for g in 0..LANES {
            weights[g] *= (spread + x[g] * x[g]).sqrt();
        }
    }
    weights
}

/// The sum of the weights of each group.
#[inline(always)]
fn sums<const N: usize>(weights: &Groups<N>) -> Lane {
    let mut sums = [0.0; LANES];
    for weights in weights {
        for g in 0..LANES {
            sums[g] += weights[g];
        }
    }
    sums
}

/// Writes a number as a half at the start of `out`, and returns what a reader
/// makes of it.
pub(super) fn put_half(out: &mut [u8], value: f32) -> f32 {
    let half = f32_to_f16(value);
    out[..2].copy_from_slice(&half.to_le_bytes());
    f16_to_f32(half)
}

/// Rounds each value again, now that the scales are what the block can hold.
/// A group with a scale of zero keeps its levels, which mean nothing then.
#[inline(always)]
fn round_again<const N: usize>(
    x: &Groups<N>,
    scale: &Lane,
    offset: &Lane,
    levels: &mut Levels<N>,
    (low, high): (i32, i32),
) {
    for (x, levels) in x.iter().zip(levels) {
        for g in 0..LANES {
            let level = nearest((x[g] + offset[g]) / scale[g]).min(high).max(low) - low;
            levels[g] = if scale[g] == 0.0 { levels[g] } else { level };
        }
    }
}

/// The scales that ggml tries where it has no importance matrix, for one, and
/// where it has one.
const WITH_IMPORTANCE: Steps = Steps {
    from: -0.9,
    by: 0.05,
    count: 36,
    by_distance: false,
    careful: true,
};

/// The levels of a block of Q4_K or Q5_K, with its two halves and its twelve
/// bytes of 6-bit scales and offsets, which go to `head`.
#[inline(always)]
fn eight_groups(
    x: &[f32],
    importance: Option<&[f32]>,
    most: i32,
    steps: Steps,
    head: &mut [u8],
) -> [u8; 256] {
    let values = groups::<32>(x);
    let mut levels = [[0; LANES]; 32];
    let (mut scales, mut offsets) = ([0u8; LANES], [0u8; LANES]);
    let (scale, offset);
    if let Some(importance) = importance {
        let spread = 2.0 * squares(x) / 256.0;
        let weights = weighed(&values, importance, spread);
        let (found, least) = affine(&values, &weights, most, WITH_IMPORTANCE, &mut levels);
        let sums = sums(&weights);
        scale = positive(&found, &sums, 63, &mut scales);
        offset = positive(&least, &sums, 63, &mut offsets);
    } else {
        let mut sizes = [0.0; LANES];
        for x in &values {
            for g in 0..LANES {
                sizes[g] += x[g] * x[g];
            }
        }
        let mut weights = values;
        for weights in &mut weights {
            for g in 0..LANES {
                weights[g] = (sizes[g] / 32.0).sqrt() + weights[g].abs();
            }
        }
        let (found, least) = affine(&values, &weights, most, steps, &mut levels);
        scale = shared(&found, 63.0, &mut scales);
        offset = shared(&least, 63.0, &mut offsets);
    }
    let scale = put_half(head, scale);
    let offset = put_half(&mut head[2..], offset);
    let packed = &mut head[4..16];
    for g in 0..4 {
        packed[g] = scales[g] | scales[g + 4] >> 4 << 6;
        packed[g + 4] = offsets[g] | offsets[g + 4] >> 4 << 6;
        packed[g + 8] = scales[g + 4] & 15 | (offsets[g + 4] & 15) << 4;
    }
    let scales = scales.map(|level| scale * f32::from(level));
    let offsets = offsets.map(|level| offset * f32::from(level));
    round_again(&values, &scales, &offsets, &mut levels, (0, most));
    let mut out = [0; 256];
    in_order(&levels, &mut out);
    out
}

/// One scale for all of `x`, which takes the largest to `most`, and the levels
/// of the others.
fn shared(x: &[f32], most: f32, levels: &mut [u8]) -> f32 {
    let high = x
        .iter()
        .fold(0.0, |high, &x| if x > high { x } else { high });
    let inverse = if high > 0.0 { most / high } else { 0.0 };
    for (level, &x) in levels.iter_mut().zip(x) {
        *level = (nearest(inverse * x) as u8).min(most as u8);
    }
    high / most
}

/// Floats, each on its own.
fn each<const BYTES: usize>(row: &[f32], out: &mut [u8], bytes: impl Fn(f32) -> [u8; BYTES]) {
    for (x, out) in row.iter().zip(out.chunks_exact_mut(BYTES)) {
        out.copy_from_slice(&bytes(*x));
    }
}

pub(super) fn f32(row: &[f32], _: Option<&[f32]>, out: &mut [u8]) {
    each(row, out, f32::to_le_bytes);
}

pub(super) fn f16(row: &[f32], _: Option<&[f32]>, out: &mut [u8]) {
    each(row, out, |x| f32_to_f16(x).to_le_bytes());
}

/// The upper half of each float, rounded to the nearest, or to the even one.
pub(super) fn bf16(row: &[f32], _: Option<&[f32]>, out: &mut [u8]) {
    each(row, out, |x| {
        let bits = x.to_bits();
        let up = 0x7fff + (bits >> 16 & 1);
        ((bits.wrapping_add(up) >> 16) as u16).to_le_bytes()
    });
}

/// 8-bit floats with 4 bits of exponent and 3 of mantissa. What is too large for
/// them becomes the largest one.
pub(super) fn f8_e4m3(row: &[f32], _: Option<&[f32]>, out: &mut [u8]) {
    each(row, out, |x| {
        let (sign, size) = (u8::from(x.is_sign_negative()) << 7, x.abs());
        // Below 2^-6 there are only multiples of 2^-9. Eight of them are the
        // first float with an exponent.
        if size < 1.0 / 64.0 {
            return [sign | (size * 512.0).round_ties_even() as u8];
        }
        if size >= 448.0 {
            return [sign | 0x7e];
        }
        // The bias of the exponent is 7 in place of 127. Rounding up may carry
        // over into it.
        let bits = size.to_bits() - (120 << 23);
        let up = 0x7_ffff + (bits >> 20 & 1);
        [sign | ((bits + up) >> 20).min(0x7e) as u8]
    });
}

pub(super) fn q4_k(row: &[f32], importance: Option<&[f32]>, out: &mut [u8]) {
    let steps = Steps {
        from: -1.0,
        by: 0.1,
        count: 20,
        by_distance: false,
        careful: false,
    };
    for (x, importance, out) in blocks::<256, 144>(row, importance, out) {
        let levels = eight_groups(x, importance, 15, steps, out);
        put_nibbles(&levels, 32, &mut out[16..]);
    }
}

pub(super) fn q5_k(row: &[f32], importance: Option<&[f32]>, out: &mut [u8]) {
    let steps = Steps {
        from: -0.5,
        by: 0.1,
        count: 15,
        by_distance: false,
        careful: false,
    };
    for (x, importance, out) in blocks::<256, 176>(row, importance, out) {
        let levels = eight_groups(x, importance, 31, steps, out);
        let (high, low) = out[16..].split_at_mut(32);
        // The fifth bits of each group are one bit of every byte.
        high.fill(0);
        for (g, levels) in levels.chunks_exact(32).enumerate() {
            for (high, level) in high.iter_mut().zip(levels) {
                *high |= level >> 4 << g;
            }
        }
        put_nibbles(&levels.map(|level| level & 15), 32, low);
    }
}

/// The blocks of a row with their part of the importance: `LEN` weights in
/// `BYTES` bytes.
pub(super) fn blocks<'a, const LEN: usize, const BYTES: usize>(
    row: &'a [f32],
    importance: Option<&'a [f32]>,
    out: &'a mut [u8],
) -> impl Iterator<Item = (&'a [f32], Option<&'a [f32]>, &'a mut [u8])> {
    let blocks = row.chunks_exact(LEN).zip(out.chunks_exact_mut(BYTES));
    blocks.enumerate().map(move |(at, (x, out))| {
        let importance = importance.map(|all| &all[at * LEN..][..LEN]);
        (x, importance, out)
    })
}

/// Puts two levels in each byte: one of `apart` levels, and in the high half the
/// one that is as many further on.
fn put_nibbles(levels: &[u8], apart: usize, out: &mut [u8]) {
    for (levels, out) in levels
        .chunks_exact(2 * apart)
        .zip(out.chunks_exact_mut(apart))
    {
        let (low, high) = levels.split_at(apart);
        for ((out, low), high) in out.iter_mut().zip(low).zip(high) {
            *out = low | high << 4;
        }
    }
}

/// Puts the two lowest bits of four levels in each byte, 32 levels apart.
fn put_pairs(levels: &[u8; 256], out: &mut [u8]) {
    for (levels, out) in levels.chunks_exact(128).zip(out.chunks_exact_mut(32)) {
        for (at, out) in out.iter_mut().enumerate() {
            let pair = |part: usize| (levels[at + 32 * part] & 3) << (2 * part);
            *out = pair(0) | pair(1) | pair(2) | pair(3);
        }
    }
}

pub(super) fn q2_k(row: &[f32], importance: Option<&[f32]>, out: &mut [u8]) {
    let steps = Steps {
        from: -0.5,
        by: 0.1,
        count: 15,
        by_distance: true,
        careful: false,
    };
    for (x, importance, out) in blocks::<256, 84>(row, importance, out) {
        // Sixteen groups of 16 are two times eight.
        let halves = [groups::<16>(x), groups::<16>(&x[128..])];
        let mut levels = [[[0; LANES]; 16]; 2];
        let (mut found, mut least, mut sums_of) = ([0.0; 16], [0.0; 16], [0.0; 16]);
        let spread = squares(x) / 256.0;
        for (half, values) in halves.iter().enumerate() {
            let place = 8 * half..8 * half + 8;
            let (scales, offsets) = match importance {
                Some(importance) => {
                    let weights = weighed(values, &importance[128 * half..], spread);
                    sums_of[place.clone()].copy_from_slice(&sums(&weights));
                    affine(values, &weights, 3, WITH_IMPORTANCE, &mut levels[half])
                }
                None => {
                    let weights = values.map(|x| x.map(f32::abs));
                    affine(values, &weights, 3, steps, &mut levels[half])
                }
            };
            found[place.clone()].copy_from_slice(&scales);
            least[place].copy_from_slice(&offsets);
        }
        let (mut scales, mut offsets) = ([0u8; 16], [0u8; 16]);
        let (scale, offset) = match importance {
            Some(_) => (
                positive(&found, &sums_of, 15, &mut scales),
                positive(&least, &sums_of, 15, &mut offsets),
            ),
            None => (
                shared(&found, 15.0, &mut scales),
                shared(&least, 15.0, &mut offsets),
            ),
        };
        let scale = put_half(&mut out[80..], scale);
        let offset = put_half(&mut out[82..], offset);
        for ((out, scale), offset) in out.iter_mut().zip(&scales).zip(&offsets) {
            *out = scale | offset << 4;
        }
        let mut all = [0; 256];
        for (half, values) in halves.iter().enumerate() {
            let of = |levels: &[u8; 16], scale: f32| -> Lane {
                std::array::from_fn(|g| scale * f32::from(levels[8 * half + g]))
            };
            let (scale, offset) = (of(&scales, scale), of(&offsets, offset));
            round_again(values, &scale, &offset, &mut levels[half], (0, 3));
            in_order(&levels[half], &mut all[128 * half..]);
        }
        put_pairs(&all, &mut out[16..80]);
    }
}

/// The scale that is the farthest from zero, the first of several.
fn largest(scales: &[f32]) -> f32 {
    let (mut size, mut largest) = (0.0, 0.0);
    for &scale in scales {
        if scale.abs() > size {
            (size, largest) = (scale.abs(), scale);
        }
    }
    largest
}

pub(super) fn q3_k(row: &[f32], importance: Option<&[f32]>, out: &mut [u8]) {
    for (x, importance, out) in blocks::<256, 110>(row, importance, out) {
        let halves = [groups::<16>(x), groups::<16>(&x[128..])];
        let mut levels = [[[0; LANES]; 16]; 2];
        let (mut found, mut sums_of) = ([0.0; 16], [0.0; 16]);
        let spread = 2.0 * squares(x) / 256.0;
        for (half, values) in halves.iter().enumerate() {
            let place = 8 * half..8 * half + 8;
            let scales = match importance {
                Some(importance) => {
                    let weights = weighed(values, &importance[128 * half..], spread);
                    sums_of[place.clone()].copy_from_slice(&sums(&weights));
                    symmetric(values, &weights, 4, &mut levels[half])
                }
                None => by_turns(values, 4, &mut levels[half]),
            };
            found[place].copy_from_slice(&scales);
        }
        // The scales of the groups have 6 bits and a sign.
        let mut scales = [0; 16];
        let scale = match importance {
            Some(_) => symmetric_one(&found, &sums_of, 32, &mut scales),
            None => match largest(&found) {
                0.0 => 0.0,
                largest => {
                    let inverse = -32.0 / largest;
                    for (level, &scale) in scales.iter_mut().zip(&found) {
                        let level_of = nearest(inverse * scale) as i8;
                        *level = i32::from(level_of).clamp(-32, 31) + 32;
                    }
                    1.0 / inverse
                }
            },
        };
        let packed = &mut out[96..108];
        packed.fill(0);
        // Without a scale nothing is said of the groups, and they are all the
        // lowest.
        for (g, &level) in scales.iter().enumerate() {
            packed[g % 8] |= (level as u8 & 15) << (g / 8 * 4);
            packed[8 + g % 4] |= (level as u8 >> 4) << (g / 4 * 2);
        }
        let scale = put_half(&mut out[108..], scale);
        let mut all = [0; 256];
        for (half, values) in halves.iter().enumerate() {
            let scale: Lane = std::array::from_fn(|g| scale * (scales[8 * half + g] - 32) as f32);
            round_again(values, &scale, &[0.0; LANES], &mut levels[half], (-4, 3));
            in_order(&levels[half], &mut all[128 * half..]);
        }
        // The highest bits of 32 levels are one bit of every byte.
        let high = &mut out[..32];
        high.fill(0);
        for (g, levels) in all.chunks_exact(32).enumerate() {
            for (high, level) in high.iter_mut().zip(levels) {
                *high |= level >> 2 << g;
            }
        }
        put_pairs(&all, &mut out[32..96]);
    }
}

/// [`symmetric`] for one group.
fn symmetric_one<const N: usize>(
    x: &[f32; N],
    weights: &[f32; N],
    most: i32,
    levels: &mut [i32; N],
) -> f32 {
    let mut own = [[0; LANES]; N];
    let scale = symmetric(&groups(x), &groups(weights), most, &mut own)[0];
    *levels = own.map(|levels| levels[0]);
    scale
}

pub(super) fn q6_k(row: &[f32], importance: Option<&[f32]>, out: &mut [u8]) {
    for (x, importance, out) in blocks::<256, 210>(row, importance, out) {
        let halves = [groups::<16>(x), groups::<16>(&x[128..])];
        let mut levels = [[[0; LANES]; 16]; 2];
        let mut found = [0.0; 16];
        for (half, values) in halves.iter().enumerate() {
            let weights = match importance {
                Some(importance) => groups(&importance[128 * half..]),
                None => values.map(|x| x.map(|x| x * x)),
            };
            let scales = symmetric(values, &weights, 32, &mut levels[half]);
            found[8 * half..][..8].copy_from_slice(&scales);
        }
        let largest = largest(&found);
        if largest.abs() < NOTHING {
            out.fill(0);
            continue;
        }
        let inverse = -128.0 / largest;
        let scale = put_half(&mut out[208..], 1.0 / inverse);
        let scales = found.map(|scale| nearest(inverse * scale).min(127) as i8);
        for (out, scale) in out[192..208].iter_mut().zip(scales) {
            *out = scale as u8;
        }
        let mut all = [0; 256];
        for (half, values) in halves.iter().enumerate() {
            let scale: Lane = std::array::from_fn(|g| scale * f32::from(scales[8 * half + g]));
            round_again(values, &scale, &[0.0; LANES], &mut levels[half], (-32, 31));
            in_order(&levels[half], &mut all[128 * half..]);
        }
        let (low, high) = out[..192].split_at_mut(128);
        put_nibbles(&all.map(|level| level & 15), 64, low);
        put_pairs(&all.map(|level| level >> 4), high);
    }
}

/// The weights of a row whose blocks have one scale each, with an importance
/// matrix: eight blocks of 32 at a time. `each` gets the values, the weights and
/// the bytes of up to eight blocks.
#[inline(always)]
fn eight_blocks<const BYTES: usize>(
    row: &[f32],
    importance: &[f32],
    out: &mut [u8],
    each: impl Fn(&Groups<32>, &Groups<32>, &mut [u8]),
) {
    let spread = squares(row) / row.len() as f32;
    let parts = row.chunks(32 * LANES).zip(importance.chunks(32 * LANES));
    for ((x, importance), out) in parts.zip(out.chunks_mut(BYTES * LANES)) {
        let values = groups(x);
        each(&values, &weighed(&values, importance, spread), out);
    }
}

/// The value that is the farthest from zero.
fn farthest(x: &[f32]) -> f32 {
    let (mut size, mut value) = (0.0, 0.0);
    for &x in x {
        if size < x.abs() {
            (size, value) = (x.abs(), x);
        }
    }
    value
}

/// The smallest and the largest value.
fn bounds(x: &[f32]) -> (f32, f32) {
    let (mut low, mut high) = (f32::MAX, -f32::MAX);
    for &x in x {
        low = if x < low { x } else { low };
        high = if x > high { x } else { high };
    }
    (low, high)
}

/// One over `scale`, or zero.
fn inverse(scale: f32) -> f32 {
    if scale == 0.0 { 0.0 } else { 1.0 / scale }
}

/// Writes 32 levels of four bits: the first half in the low halves of the bytes.
fn put_16_bytes(levels: &[u8; 32], out: &mut [u8]) {
    put_nibbles(levels, 16, out);
}

/// Writes 32 levels of five bits: the highest bits in four bytes, then the rest.
fn put_20_bytes(levels: &[u8; 32], out: &mut [u8]) {
    let high = levels.iter().enumerate();
    let high = high.fold(0u32, |high, (at, level)| {
        high | u32::from(level >> 4 & 1) << at
    });
    out[..4].copy_from_slice(&high.to_le_bytes());
    put_nibbles(&levels.map(|level| level & 15), 16, &mut out[4..]);
}

/// The levels of one of eight blocks.
fn block_of(levels: &Levels<32>, g: usize) -> [u8; 32] {
    levels.map(|levels| levels[g] as u8)
}

/// Q4_0 and Q5_0: a scale for 32 weights, and levels from `-MOST`.
fn scaled<const MOST: i32, const BYTES: usize>(
    row: &[f32],
    importance: Option<&[f32]>,
    out: &mut [u8],
    put: fn(&[u8; 32], &mut [u8]),
) {
    if let Some(importance) = importance {
        eight_blocks::<BYTES>(row, importance, out, |values, weights, out| {
            let mut levels = [[0; LANES]; 32];
            let scales = symmetric(values, weights, MOST, &mut levels);
            for (g, out) in out.chunks_exact_mut(BYTES).enumerate() {
                put_half(out, scales[g]);
                put(&block_of(&levels, g), &mut out[2..]);
            }
        });
        return;
    }
    for (x, _, out) in blocks::<32, BYTES>(row, None, out) {
        let scale = farthest(x) / -MOST as f32;
        put_half(out, scale);
        let inverse = inverse(scale);
        let middle = MOST as f32 + 0.5;
        let level = |at: usize| ((x[at] * inverse + middle) as u8).min(2 * MOST as u8 - 1);
        put(&std::array::from_fn(level), &mut out[2..]);
    }
}

pub(super) fn q4_0(row: &[f32], importance: Option<&[f32]>, out: &mut [u8]) {
    scaled::<8, 18>(row, importance, out, put_16_bytes);
}

pub(super) fn q5_0(row: &[f32], importance: Option<&[f32]>, out: &mut [u8]) {
    scaled::<16, 22>(row, importance, out, put_20_bytes);
}

/// Q4_1 and Q5_1: a scale and a least value for 32 weights, and levels up to
/// `MOST`.
fn moved<const MOST: i32, const BYTES: usize>(
    row: &[f32],
    importance: Option<&[f32]>,
    out: &mut [u8],
    put: fn(&[u8; 32], &mut [u8]),
) {
    if let Some(importance) = importance {
        eight_blocks::<BYTES>(row, importance, out, |values, weights, out| {
            let mut levels = [[0; LANES]; 32];
            let (scales, least) = affine(values, weights, MOST, WITH_IMPORTANCE, &mut levels);
            for (g, out) in out.chunks_exact_mut(BYTES).enumerate() {
                put_half(out, scales[g]);
                put_half(&mut out[2..], -least[g]);
                put(&block_of(&levels, g), &mut out[4..]);
            }
        });
        return;
    }
    for (x, _, out) in blocks::<32, BYTES>(row, None, out) {
        let (low, high) = bounds(x);
        let scale = (high - low) / MOST as f32;
        put_half(out, scale);
        put_half(&mut out[2..], low);
        let inverse = inverse(scale);
        let level = |at: usize| (((x[at] - low) * inverse + 0.5) as u8).min(MOST as u8);
        put(&std::array::from_fn(level), &mut out[4..]);
    }
}

pub(super) fn q4_1(row: &[f32], importance: Option<&[f32]>, out: &mut [u8]) {
    moved::<15, 20>(row, importance, out, put_16_bytes);
}

pub(super) fn q5_1(row: &[f32], importance: Option<&[f32]>, out: &mut [u8]) {
    moved::<31, 24>(row, importance, out, put_20_bytes);
}

pub(super) fn q8_0(row: &[f32], _: Option<&[f32]>, out: &mut [u8]) {
    for (x, _, out) in blocks::<32, 34>(row, None, out) {
        let scale = farthest(x).abs() / 127.0;
        put_half(out, scale);
        let inverse = inverse(scale);
        for (out, x) in out[2..].iter_mut().zip(x) {
            *out = (x * inverse).round() as i8 as u8;
        }
    }
}

/// The sign of each weight, times their mean size.
pub(super) fn q1_0(row: &[f32], _: Option<&[f32]>, out: &mut [u8]) {
    for (x, _, out) in blocks::<128, 18>(row, None, out) {
        let mut sum = 0.0;
        for x in x {
            sum += x.abs();
        }
        put_half(out, sum / 128.0);
        for (out, x) in out[2..].iter_mut().zip(x.chunks_exact(8)) {
            let bits = x.iter().enumerate();
            *out = bits.fold(0, |bits, (at, &x)| bits | u8::from(x >= 0.0) << at);
        }
    }
}

/// Two bits for each weight: -1, 0, 1 or 2 times the largest size, which leaves
/// none for 2.
pub(super) fn q2_0(row: &[f32], _: Option<&[f32]>, out: &mut [u8]) {
    for (x, _, out) in blocks::<64, 18>(row, None, out) {
        let scale = farthest(x).abs();
        put_half(out, scale);
        let inverse = inverse(scale);
        for (out, x) in out[2..].iter_mut().zip(x.chunks_exact(4)) {
            let level = |x: f32| ((x * inverse).round() as i32 + 1).clamp(0, 3) as u8;
            *out = level(x[0]) | level(x[1]) << 2 | level(x[2]) << 4 | level(x[3]) << 6;
        }
    }
}

/// Whether a weight is nearer to -1, 0 or 1, as 0, 1 or 2.
fn trit(x: f32) -> u8 {
    ((x.round() as i32) + 1) as u8
}

/// Packs `digits` ternary weights into each byte of `out`: the byte's place in
/// `x`, and then those that are `out.len()` further on.
fn put_trits(x: &[f32], inverse: f32, digits: usize, out: &mut [u8]) {
    let apart = out.len();
    for (at, out) in out.iter_mut().enumerate() {
        let digit = |place: usize| match place < digits {
            true => trit(x[at + place * apart] * inverse),
            // Four weights are the first four of five.
            false => 0,
        };
        let number = (0..5).fold(0, |number: u8, place| {
            number.wrapping_mul(3).wrapping_add(digit(place))
        });
        // As a fraction of 256, rounded up, so that a multiplication by 3 brings
        // out one digit after the other.
        *out = (u16::from(number) * 256).div_ceil(243) as u8;
    }
}

/// The ternary formats with five weights in a byte. `stages` has how many bytes
/// go together, one after the other. The last one has four weights in each.
fn five_to_a_byte<const LEN: usize, const BYTES: usize>(
    row: &[f32],
    out: &mut [u8],
    stages: &[usize],
) {
    for (mut x, _, out) in blocks::<LEN, BYTES>(row, None, out) {
        let scale = farthest(x).abs();
        let inverse = inverse(scale);
        let mut at = 0;
        for (index, &bytes) in stages.iter().enumerate() {
            let digits = if index + 1 < stages.len() { 5 } else { 4 };
            let (now, rest) = x.split_at(digits * bytes);
            put_trits(now, inverse, digits, &mut out[at..at + bytes]);
            (x, at) = (rest, at + bytes);
        }
        put_half(&mut out[at..], scale);
    }
}

pub(super) fn tq1_0(row: &[f32], _: Option<&[f32]>, out: &mut [u8]) {
    five_to_a_byte::<256, 54>(row, out, &[32, 16, 4]);
}

pub(super) fn ptq1_0(row: &[f32], _: Option<&[f32]>, out: &mut [u8]) {
    five_to_a_byte::<128, 28>(row, out, &[16, 8, 2]);
}

pub(super) fn tq2_0(row: &[f32], _: Option<&[f32]>, out: &mut [u8]) {
    for (x, _, out) in blocks::<256, 66>(row, None, out) {
        let scale = farthest(x).abs();
        let inverse = inverse(scale);
        let levels = std::array::from_fn(|at| trit(x[at] * inverse));
        put_pairs(&levels, &mut out[..64]);
        put_half(&mut out[64..], scale);
    }
}

/// The FP4 level that comes closest to `x`, the first of several. `scale` is
/// half of what 1 stands for, since the table has twice the levels.
fn fp4(x: f32, scale: f32) -> u8 {
    let off = |level: i8| (f32::from(level) * scale - x).abs();
    let (mut best, mut least) = (0, off(MXFP4_LEVELS[0]));
    for (level, &value) in MXFP4_LEVELS.iter().enumerate().skip(1) {
        if off(value) < least {
            (best, least) = (level as u8, off(value));
        }
    }
    best
}

pub(super) fn mxfp4(row: &[f32], _: Option<&[f32]>, out: &mut [u8]) {
    for (x, _, out) in blocks::<32, 17>(row, None, out) {
        let size = farthest(x).abs();
        // The power of two that takes the largest weight to 4 or a bit more.
        let power = match size > 0.0 {
            true => (size.log2().floor() - 2.0 + 127.0) as u8,
            false => 0,
        };
        out[0] = power;
        let scale = e8m0_half(power);
        let levels = std::array::from_fn(|at| fp4(x[at], scale));
        put_16_bytes(&levels, &mut out[1..]);
    }
}

/// The 8-bit float without a sign, 4 bits of exponent and 3 of mantissa, that a
/// scale becomes. ggml cuts off what does not fit where the number is small, and
/// rounds up from a half elsewhere.
fn ue4m3(x: f32) -> u8 {
    if x.is_nan() || x <= 0.0 {
        return 0;
    }
    let x = if x > 448.0 { 448.0 } else { x };
    let bits = x.to_bits();
    let exponent = (bits >> 23 & 0xff) as i32 - 127 + 7;
    let mantissa = bits >> 20 & 7;
    if exponent <= 0 {
        let number = (x * 512.0 + 0.5) as i32;
        return number.clamp(0, 7) as u8;
    }
    if exponent >= 15 {
        return 15 << 3 | 6;
    }
    let up = bits >> 19 & 1;
    let (mantissa, exponent) = match mantissa + up {
        8 => (0, exponent + 1),
        mantissa => (mantissa, exponent),
    };
    match exponent >= 15 {
        true => 15 << 3 | 6,
        false => (exponent as u8) << 3 | mantissa as u8,
    }
}

pub(super) fn nvfp4(row: &[f32], _: Option<&[f32]>, out: &mut [u8]) {
    for (x, _, out) in blocks::<64, 36>(row, None, out) {
        let (scales, out) = out.split_at_mut(4);
        for ((x, scale), out) in x.chunks_exact(16).zip(scales).zip(out.chunks_exact_mut(8)) {
            // The largest level is 6.
            *scale = ue4m3(farthest(x).abs() / 6.0);
            let one = ue4m3_half(*scale);
            let levels: [u8; 16] = std::array::from_fn(|at| fp4(x[at], one));
            put_nibbles(&levels, 8, out);
        }
    }
}

/// How many scales IQ4 tries for each group.
const IQ4_TRIES: usize = 16;

/// The levels of IQ4, and the last one again for what is above all of them.
const IQ4_LEVELS: [f32; 17] = {
    let mut levels = [IQ4_NL_LEVELS[15] as f32; 17];
    let mut at = 0;
    while at < 15 {
        levels[at] = IQ4_NL_LEVELS[at] as f32;
        at += 1;
    }
    levels
};

/// Where each level ends and the next one begins. The last one has no end.
const IQ4_ENDS: [f32; 16] = {
    let mut ends = [f32::INFINITY; 16];
    let mut at = 0;
    while at < 15 {
        ends[at] = 0.5 * (IQ4_LEVELS[at] + IQ4_LEVELS[at + 1]);
        at += 1;
    }
    ends
};

/// The index of the IQ4 level that is the nearest to `x`.
#[inline(always)]
fn iq4_level(x: f32) -> usize {
    let mut below = 0;
    for end in &IQ4_ENDS {
        below += u32::from(x < *end);
    }
    // What is not a number is below none of them, and gets the last level.
    (16 - below).min(15) as usize
}

/// The best scale of 32 weights whose levels are those of the IQ4 table.
fn iq4_scale(x: &[f32], importance: Option<&[f32]>, spread: f32) -> f32 {
    let far = farthest(x);
    if far.abs() < NOTHING {
        return 0.0;
    }
    // The first one takes the largest weight to the other end of the table. The
    // others are around the one that takes it to the first level, -127.
    let first = f32::from(IQ4_NL_LEVELS[0]);
    let inverse: [f32; IQ4_TRIES] = std::array::from_fn(|at| match at {
        0 => 1.0 / (-far / first),
        _ => (at as f32 - 8.0 + first) / far,
    });
    let (mut sum_lx, mut sum_l2) = ([0.0; IQ4_TRIES], [0.0; IQ4_TRIES]);
    for (at, &x) in x.iter().enumerate() {
        let w = match importance {
            Some(importance) => importance[at] * (spread + x * x).sqrt(),
            None => x * x,
        };
        // But for the first one, all scales are within 6 percent of the middle one.
        // So the levels that they lead to are two neighbors at most, and one search
        // finds these.
        let (one, other) = (inverse[1] * x, inverse[IQ4_TRIES - 1] * x);
        let lower = iq4_level(if one < other { one } else { other });
        let (end, low, high) = (IQ4_ENDS[lower], IQ4_LEVELS[lower], IQ4_LEVELS[lower + 1]);
        let mut levels = [0.0; IQ4_TRIES];
        for t in 0..IQ4_TRIES {
            levels[t] = if inverse[t] * x < end { low } else { high };
        }
        levels[0] = IQ4_LEVELS[iq4_level(inverse[0] * x)];
        for t in 0..IQ4_TRIES {
            let l = levels[t];
            sum_lx[t] += w * l * x;
            sum_l2[t] += w * l * l;
        }
    }
    let mut scale = match sum_l2[0] > 0.0 {
        true => sum_lx[0] / sum_l2[0],
        false => 0.0,
    };
    let mut best = scale * sum_lx[0];
    for (sum_lx, sum_l2) in sum_lx.iter().zip(&sum_l2).skip(1) {
        if *sum_l2 > 0.0 && sum_lx * sum_lx > best * sum_l2 {
            scale = sum_lx / sum_l2;
            best = scale * sum_lx;
        }
    }
    scale
}

pub(super) fn iq4_nl(row: &[f32], importance: Option<&[f32]>, out: &mut [u8]) {
    for (x, importance, out) in blocks::<32, 18>(row, importance, out) {
        let spread = squares(x) * (2.0 / 32.0);
        let scale = iq4_scale(x, importance, spread);
        put_half(out, scale);
        let inverse = inverse(scale);
        let levels = std::array::from_fn(|at| iq4_level(inverse * x[at]) as u8);
        put_16_bytes(&levels, &mut out[2..]);
    }
}

pub(super) fn iq4_xs(row: &[f32], importance: Option<&[f32]>, out: &mut [u8]) {
    for (x, importance, out) in blocks::<256, 136>(row, importance, out) {
        let spread = squares(x) * (2.0 / 256.0);
        let mut scales = [0.0; 8];
        for (g, scale) in scales.iter_mut().enumerate() {
            let own = importance.map(|importance| &importance[32 * g..][..32]);
            *scale = iq4_scale(&x[32 * g..][..32], own, spread);
        }
        // Each group has its scale as a part of the block's, in 6 bits.
        let scale = -largest(&scales) / 32.0;
        put_half(out, scale);
        let inverse_scale = inverse(scale);
        let (head, out) = out.split_at_mut(8);
        let mut high = 0;
        head[4..].fill(0);
        for (g, found) in scales.iter().enumerate() {
            let part = nearest(inverse_scale * found).clamp(-32, 31);
            let inverse = inverse(scale * part as f32);
            let x = &x[32 * g..][..32];
            let levels = std::array::from_fn(|at| iq4_level(inverse * x[at]) as u8);
            put_16_bytes(&levels, &mut out[16 * g..][..16]);
            let part = (part + 32) as u16;
            head[4 + g / 2] |= (part as u8 & 15) << (g % 2 * 4);
            high |= part >> 4 << (2 * g);
        }
        head[2..4].copy_from_slice(&high.to_le_bytes());
    }
}
