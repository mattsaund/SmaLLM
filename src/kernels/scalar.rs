//! Portable kernels in plain Rust.
//!
//! These run on every target and define the expected result of every other
//! backend. The loops are written so the compiler can vectorize them: fixed
//! lane counts, no early exits, and no order-dependent float reductions.
//!
//! The functions ending in `_impl` are also compiled a second time by the
//! SIMD backends, inside functions that enable wider instructions.

use std::slice;

use super::{
    ActRef, DotQuant, FloatRows, GEMM_COLS, Kernels, Q4_BYTES, Q4Rows, Q8_GROUP, Q8Rows, Vectors,
};
use crate::tensor::TensorType;
use crate::tensor::f16::{E4M3, bf16_to_f32, f16_to_f32, f32_to_f16};
use crate::tensor::quant::{self, Group, Tile};

pub static KERNELS: Kernels = Kernels {
    name: "scalar",
    dot,
    axpy,
    scan_row,
    decay_row,
    selective_step,
    sum_squares,
    dot_rows,
    mix_rows,
    dot_rows_half,
    mix_rows_half,
    dot_rows_q8,
    mix_rows_q8,
    dot_rows_q4,
    mix_rows_q4,
    to_half,
    silu_mul,
    gelu_mul,
    gelu_exact,
    softmax,
    softmax_part,
    to_q8,
    to_q4,
    hadamard: hadamard_blocks,
    widen_rows_q8,
    widen_rows_q4,
    gemm,
    to_panel,
    gemm_q8: None,
    quantize,
    mul_f32,
    mul_f16,
    mul_bf16,
    mul_f8,
    lone_rows: 1,
    widen_f16,
    widen_bf16,
    widen_f8,
    widen_q8,
    row_quant,
    row_quant4: |_| None,
    // The portable tile kernel is the definition, not a fast path.
    tile_rows: 0,
    signed_tiles: false,
    tile_run: 4,
    tile_dot,
    tile_dot4: None,
    tile_fill,
};

/// Kernels that never round activations.
///
/// Quantized weight rows are expanded to floats and multiplied with the
/// activations as they are. This is many times slower than the integer
/// kernels and exists to measure how much their rounding costs.
pub static EXACT: Kernels = Kernels {
    name: "exact",
    dot,
    axpy,
    scan_row,
    decay_row,
    selective_step,
    sum_squares,
    dot_rows,
    mix_rows,
    dot_rows_half,
    mix_rows_half,
    dot_rows_q8,
    mix_rows_q8,
    dot_rows_q4,
    mix_rows_q4,
    to_half,
    silu_mul,
    gelu_mul,
    gelu_exact,
    softmax,
    softmax_part,
    to_q8,
    to_q4,
    hadamard: hadamard_blocks,
    widen_rows_q8,
    widen_rows_q4,
    gemm,
    to_panel,
    gemm_q8: None,
    quantize,
    mul_f32,
    mul_f16,
    mul_bf16,
    mul_f8,
    lone_rows: 1,
    widen_f16,
    widen_bf16,
    widen_f8,
    widen_q8,
    row_quant: exact::row_quant,
    row_quant4: |_| None,
    tile_rows: 0,
    signed_tiles: false,
    tile_run: 4,
    tile_dot,
    tile_dot4: None,
    tile_fill,
};

/// Number of independent accumulators in float reductions.
const LANES: usize = 8;

/// Adds the lanes of an accumulator in a fixed pairwise order.
#[inline(always)]
fn reduce(lanes: [f32; LANES]) -> f32 {
    ((lanes[0] + lanes[4]) + (lanes[2] + lanes[6]))
        + ((lanes[1] + lanes[5]) + (lanes[3] + lanes[7]))
}

/// See [`Kernels::dot`].
#[inline(always)]
pub(super) unsafe fn dot_impl(a: *const f32, b: *const f32, n: usize) -> f32 {
    // SAFETY: the caller guarantees both pointers are valid for `n` reads.
    let (a, b) = unsafe { (slice::from_raw_parts(a, n), slice::from_raw_parts(b, n)) };
    let mut lanes = [0.0f32; LANES];
    let mut a_chunks = a.chunks_exact(LANES);
    let mut b_chunks = b.chunks_exact(LANES);
    for (x, y) in (&mut a_chunks).zip(&mut b_chunks) {
        for l in 0..LANES {
            lanes[l] += x[l] * y[l];
        }
    }
    let mut sum = reduce(lanes);
    for (x, y) in a_chunks.remainder().iter().zip(b_chunks.remainder()) {
        sum += x * y;
    }
    sum
}

/// See [`Kernels::axpy`].
#[inline(always)]
pub(super) unsafe fn axpy_impl(alpha: f32, x: *const f32, y: *mut f32, n: usize) {
    // SAFETY: the caller guarantees `x` is valid for `n` reads and `y` for
    // `n` writes, and that they do not overlap.
    let (x, y) = unsafe { (slice::from_raw_parts(x, n), slice::from_raw_parts_mut(y, n)) };
    for (out, value) in y.iter_mut().zip(x) {
        *out += alpha * value;
    }
}

/// See [`Kernels::selective_step`]. One loop of plain arithmetic, which the
/// compiler turns into vectors as wide as the target has: the x86 backend
/// builds it for AVX2, eight lanes instead of plain x86-64's four.
#[inline(always)]
pub(super) unsafe fn selective_step_impl(
    state: *mut f32,
    rates: *const f32,
    deltas: *const f32,
    inputs: *const f32,
    sums: *mut f32,
    [b, c]: [f32; 2],
    n: usize,
) {
    // SAFETY: the caller guarantees every pointer is valid for `n` values,
    // `state` and `sums` for writes, and that those two overlap nothing.
    let (state, rates, deltas, inputs, sums) = unsafe {
        (
            slice::from_raw_parts_mut(state, n),
            slice::from_raw_parts(rates, n),
            slice::from_raw_parts(deltas, n),
            slice::from_raw_parts(inputs, n),
            slice::from_raw_parts_mut(sums, n),
        )
    };
    let lanes = state.iter_mut().zip(rates).zip(deltas).zip(inputs);
    for ((((state, &rate), &delta), &input), sum) in lanes.zip(sums) {
        *state = *state * exp_approx(delta * rate) + b * input;
        *sum += *state * c;
    }
}

/// See [`Kernels::scan_row`].
///
/// The update and the sum are two loops. As one, the compiler left the
/// update unvectorized. A row is a few hundred bytes, so the second pass
/// reads it from the core's own cache.
#[inline(always)]
pub(super) unsafe fn scan_row_impl(
    row: *mut f32,
    x: *const f32,
    y: *const f32,
    decay: f32,
    gain: f32,
    n: usize,
) -> f32 {
    // SAFETY: the caller guarantees `row` is valid for `n` writes, `x` and
    // `y` for `n` reads, and that they do not overlap it.
    unsafe {
        let values = slice::from_raw_parts_mut(row, n);
        for (value, x) in values.iter_mut().zip(slice::from_raw_parts(x, n)) {
            *value = *value * decay + gain * x;
        }
        dot_impl(row, y, n)
    }
}

/// See [`Kernels::decay_row`]. Two loops, like those of [`scan_row_impl`].
#[inline(always)]
pub(super) unsafe fn decay_row_impl(
    row: *mut f32,
    decays: *const f32,
    x: *const f32,
    n: usize,
) -> f32 {
    // SAFETY: the caller guarantees `row` is valid for `n` writes, `decays`
    // and `x` for `n` reads, and that they do not overlap it.
    unsafe {
        let values = slice::from_raw_parts_mut(row, n);
        for (value, decay) in values.iter_mut().zip(slice::from_raw_parts(decays, n)) {
            *value *= decay;
        }
        dot_impl(row, x, n)
    }
}

/// See [`Kernels::sum_squares`].
#[inline(always)]
pub(super) unsafe fn sum_squares_impl(x: *const f32, n: usize) -> f32 {
    // SAFETY: the caller guarantees the pointer is valid for `n` reads.
    let x = unsafe { slice::from_raw_parts(x, n) };
    let mut lanes = [0.0f32; LANES];
    let mut chunks = x.chunks_exact(LANES);
    for chunk in &mut chunks {
        for l in 0..LANES {
            lanes[l] += chunk[l] * chunk[l];
        }
    }
    let mut sum = reduce(lanes);
    for value in chunks.remainder() {
        sum += value * value;
    }
    sum
}

/// See [`Kernels::dot_rows`].
#[inline(always)]
pub(super) unsafe fn dot_rows_impl(
    queries: *const f32,
    n_queries: usize,
    rows: *const f32,
    n: usize,
    len: usize,
    scores: *mut f32,
    stride: usize,
) {
    for j in 0..n {
        for h in 0..n_queries {
            // SAFETY: the caller guarantees `n_queries` queries and `n` rows
            // of `len` floats, and room for every score.
            unsafe {
                *scores.add(h * stride + j) = dot_impl(queries.add(h * len), rows.add(j * len), len)
            };
        }
    }
}

/// Widens IEEE 16-bit float bits to an f32 without branches, so that the
/// loops that use it vectorize. Exact for every input, like `f16_to_f32`:
/// the magnitude bits are placed in an f32 and the exponent is rebiased by
/// a multiply, which also turns half subnormals into f32 normals. Infinity
/// and NaN come out of the multiply at 2^16 or more, and get the f32 top
/// exponent back. This is Fabian Giesen's method.
#[inline(always)]
pub(super) fn half_to_f32(half: u16) -> f32 {
    // 2^112: the difference of the two exponent biases.
    const REBIAS: f32 = f32::from_bits((254 - 15) << 23);
    // 2^16: halves with the top exponent land here or above.
    const INF_NAN: f32 = f32::from_bits((127 + 16) << 23);
    let magnitude = f32::from_bits(((half & 0x7fff) as u32) << 13) * REBIAS;
    let mut bits = magnitude.to_bits();
    if magnitude >= INF_NAN {
        bits |= 255 << 23;
    }
    f32::from_bits(bits | (((half & 0x8000) as u32) << 16))
}

/// See [`Kernels::dot_rows_any`].
#[inline(always)]
pub(super) unsafe fn dot_rows_half_impl(
    queries: *const f32,
    n_queries: usize,
    rows: *const u16,
    n: usize,
    len: usize,
    scores: *mut f32,
    stride: usize,
) {
    for j in 0..n {
        // SAFETY: the caller guarantees `n` rows of `len` halves.
        let row = unsafe { slice::from_raw_parts(rows.add(j * len), len) };
        for h in 0..n_queries {
            // SAFETY: the caller guarantees `n_queries` queries of `len`
            // floats, and room for every score.
            let query = unsafe { slice::from_raw_parts(queries.add(h * len), len) };
            let mut lanes = [0.0f32; LANES];
            let (mut q_chunks, mut r_chunks) = (query.chunks_exact(LANES), row.chunks_exact(LANES));
            for (q, r) in (&mut q_chunks).zip(&mut r_chunks) {
                for l in 0..LANES {
                    lanes[l] += q[l] * half_to_f32(r[l]);
                }
            }
            let mut sum = reduce(lanes);
            for (q, r) in q_chunks.remainder().iter().zip(r_chunks.remainder()) {
                sum += q * half_to_f32(*r);
            }
            // SAFETY: see above.
            unsafe { *scores.add(h * stride + j) = sum };
        }
    }
}

/// See [`Kernels::mix_rows_any`].
#[inline(always)]
pub(super) unsafe fn mix_rows_half_impl(
    weights: *const f32,
    n_queries: usize,
    rows: *const u16,
    n: usize,
    len: usize,
    outs: *mut f32,
    stride: usize,
) {
    for h in 0..n_queries {
        // SAFETY: the caller guarantees `n_queries` outputs of `len` floats.
        let out = unsafe { slice::from_raw_parts_mut(outs.add(h * len), len) };
        for j in 0..n {
            // SAFETY: as in `dot_rows_half_impl`.
            let (weight, row) = unsafe {
                (
                    *weights.add(h * stride + j),
                    slice::from_raw_parts(rows.add(j * len), len),
                )
            };
            for (out, value) in out.iter_mut().zip(row) {
                *out += weight * half_to_f32(*value);
            }
        }
    }
}

/// Elements of a query that are rounded at a time.
pub(super) const Q8_PIECE: usize = 8 * Q8_GROUP;

/// The Hadamard transform of every block of `values`: each element becomes a
/// sum of the whole block, with a pattern of signs of its own. A second time
/// it gives the values back, times the length of a block. Blocks are a power
/// of two long, and no longer than [`Q8_PIECE`].
#[inline(always)]
fn hadamard(values: &mut [f32], block: usize) {
    let mut other = [0.0f32; Q8_PIECE];
    for values in values.chunks_exact_mut(block) {
        // Every stage pairs the two halves and writes the pairs side by
        // side, so all stages have the same shape, which vectorizes.
        let (mut from, mut to) = (&mut *values, &mut other[..block]);
        for _ in 0..block.ilog2() {
            let (low, high) = from.split_at(block / 2);
            for ((pair, a), b) in to.chunks_exact_mut(2).zip(low).zip(high) {
                pair[0] = a + b;
                pair[1] = a - b;
            }
            std::mem::swap(&mut from, &mut to);
        }
        if block.ilog2() % 2 == 1 {
            to.copy_from_slice(from);
        }
    }
}

/// [`round_group`] for a group that may be cut short.
#[inline(always)]
fn round_part(values: &[f32], out: &mut [i8]) -> f32 {
    // Whole ones have a length that the compiler knows.
    if let (Ok(values), Ok(out)) = (values.try_into(), (&mut *out).try_into()) {
        return round_group(values, out);
    }
    let (mut padded, mut integers) = ([0.0f32; Q8_GROUP], [0i8; Q8_GROUP]);
    padded[..values.len()].copy_from_slice(values);
    let scale = round_group(&padded, &mut integers);
    out.copy_from_slice(&integers[..out.len()]);
    scale
}

/// Rounds `values` to 8-bit integers, and returns the scale that makes them
/// `values` again, near enough.
#[inline(always)]
fn round_group(values: &[f32; Q8_GROUP], out: &mut [i8; Q8_GROUP]) -> f32 {
    // Floats above zero are in the order of their bits. A loop over integers
    // vectorizes on every machine, and one over floats does not.
    let largest = values
        .iter()
        .fold(0, |most: i32, value| most.max(value.abs().to_bits() as i32));
    let scale = f32::from_bits(largest as u32) / 127.0;
    let inverse = if scale > 0.0 { 1.0 / scale } else { 0.0 };
    for (out, value) in out.iter_mut().zip(values) {
        // Adding this rounds to the nearest integer, which is then in the
        // low bits.
        const ROUND: f32 = 12_582_912.0;
        *out = (value * inverse + ROUND).to_bits() as u8 as i8;
    }
    scale
}

/// See [`Kernels::to_q8`]. The row is rotated in blocks of `rotation` when
/// that is more than one.
#[inline(always)]
pub(super) fn to_q8_impl(values: &[f32], scales: &mut [f32], out: &mut [i8], rotation: usize) {
    let mut own = [0.0f32; Q8_PIECE];
    let pieces = values
        .chunks(Q8_PIECE)
        .zip(out.chunks_mut(Q8_PIECE))
        .zip(scales.chunks_mut(Q8_PIECE / Q8_GROUP));
    for ((values, out), scales) in pieces {
        let own = &mut own[..values.len()];
        own.copy_from_slice(values);
        if rotation > 1 {
            hadamard(own, rotation);
        }
        let groups = own.chunks(Q8_GROUP).zip(out.chunks_mut(Q8_GROUP));
        for ((values, out), scale) in groups.zip(scales) {
            *scale = round_part(values, out);
        }
    }
}

pub(super) unsafe fn to_q8(values: &[f32], scales: &mut [f32], out: &mut [i8], rotation: usize) {
    to_q8_impl(values, scales, out, rotation);
}

/// The row that [`to_q8`] rounded.
#[inline(never)]
pub(super) fn from_q8(values: &[i8], scales: &[f32], out: &mut [f32], rotation: usize) {
    let groups = out.chunks_mut(Q8_GROUP).zip(values.chunks(Q8_GROUP));
    for ((out, values), scale) in groups.zip(scales) {
        for (out, &value) in out.iter_mut().zip(values) {
            *out = value as f32 * scale;
        }
    }
    if rotation > 1 {
        hadamard(out, rotation);
        let spread = 1.0 / rotation as f32;
        out.iter_mut().for_each(|value| *value *= spread);
    }
}

/// [`Kernels::dot_rows_any`] for rows of 8-bit integers: rotates and rounds
/// each query as the rows are, and leaves the product of a piece of it with a
/// piece of a row to `product`. That takes the query's integers and scales
/// and the row's, whose length is the query's.
#[inline(always)]
pub(super) unsafe fn dot_rows_q8_with(
    queries: *const f32,
    n_queries: usize,
    rows: &Q8Rows,
    len: usize,
    scores: *mut f32,
    stride: usize,
    product: impl Fn(&[i8], &[f32], *const i8, *const f32) -> f32,
) {
    let &Q8Rows {
        values,
        scales,
        n,
        rotation,
    } = rows;
    let groups = len.div_ceil(Q8_GROUP);
    // What a rotated product is too large by.
    let spread = 1.0 / rotation.max(1) as f32;
    let mut rounded = [0i8; Q8_PIECE];
    let mut factors = [0.0f32; Q8_PIECE / Q8_GROUP];
    for h in 0..n_queries {
        // SAFETY: the caller guarantees `n_queries` queries of `len` floats,
        // and room for every score.
        let (query, scores) = unsafe {
            (
                slice::from_raw_parts(queries.add(h * len), len),
                slice::from_raw_parts_mut(scores.add(h * stride), n),
            )
        };
        scores.fill(0.0);
        for (piece, query) in query.chunks(Q8_PIECE).enumerate() {
            to_q8_impl(query, &mut factors, &mut rounded, rotation);
            factors.iter_mut().for_each(|factor| *factor *= spread);
            let query = &rounded[..query.len()];
            let at = piece * Q8_PIECE;
            for (j, score) in scores.iter_mut().enumerate() {
                // SAFETY: the caller guarantees `n` rows of `len` integers,
                // and a scale for every group of each.
                let (row, scales) = unsafe {
                    (
                        values.add(j * len + at),
                        scales.add(j * groups + at / Q8_GROUP),
                    )
                };
                *score += product(query, &factors, row, scales);
            }
        }
    }
}

/// The product of a piece of a query with a piece of a row, as
/// [`dot_rows_q8_with`] takes it, from group `first` on.
#[inline(always)]
pub(super) unsafe fn product_q8_impl(
    query: &[i8],
    factors: &[f32],
    row: *const i8,
    scales: *const f32,
    first: usize,
) -> f32 {
    let mut sum = 0.0;
    let parts = query.chunks(Q8_GROUP).zip(factors).enumerate();
    for (group, (query, factor)) in parts.skip(first) {
        // SAFETY: the caller guarantees a row as long as the query, and a
        // scale for every group of it.
        let (row, scale) = unsafe {
            (
                slice::from_raw_parts(row.add(group * Q8_GROUP), query.len()),
                *scales.add(group),
            )
        };
        let products = query.iter().zip(row).map(|(q, r)| *q as i32 * *r as i32);
        sum += products.sum::<i32>() as f32 * (factor * scale);
    }
    sum
}

/// See [`Kernels::mix_rows_any`], for rows of 8-bit integers.
#[inline(always)]
pub(super) unsafe fn mix_rows_q8_impl(
    weights: *const f32,
    n_queries: usize,
    rows: &Q8Rows,
    len: usize,
    outs: *mut f32,
    stride: usize,
) {
    let groups = len.div_ceil(Q8_GROUP);
    for h in 0..n_queries {
        // SAFETY: the caller guarantees `n_queries` outputs of `len` floats.
        let out = unsafe { slice::from_raw_parts_mut(outs.add(h * len), len) };
        for j in 0..rows.n {
            // SAFETY: the caller guarantees a weight for every row, `len`
            // integers in each and a scale for every group of them.
            let (weight, row, scales) = unsafe {
                (
                    *weights.add(h * stride + j),
                    slice::from_raw_parts(rows.values.add(j * len), len),
                    slice::from_raw_parts(rows.scales.add(j * groups), groups),
                )
            };
            let parts = out.chunks_mut(Q8_GROUP).zip(row.chunks(Q8_GROUP));
            for ((out, row), scale) in parts.zip(scales) {
                let factor = weight * scale;
                for (out, value) in out.iter_mut().zip(row) {
                    *out += factor * *value as f32;
                }
            }
        }
    }
}

/// See [`Kernels::to_q4`].
#[inline(always)]
pub(super) fn to_q4_impl(values: &[f32], scales: &mut [u16], out: &mut [u8]) {
    let groups = values.chunks(Q8_GROUP).zip(out.chunks_exact_mut(Q4_BYTES));
    for ((values, out), scale) in groups.zip(scales) {
        let out = out.try_into().expect("groups have as many bytes");
        // Whole groups have a length that the compiler knows.
        if let Ok(values) = values.try_into() {
            *scale = pack_group(values, out);
            continue;
        }
        let mut padded = [0.0f32; Q8_GROUP];
        padded[..values.len()].copy_from_slice(values);
        *scale = pack_group(&padded, out);
    }
}

/// How much of the way to the element furthest from zero the 8 steps on its
/// side cover, in each attempt to round a group. Where they cover less, it is
/// cut off, and the others get finer steps.
const REACHES: [f32; LANES] = [1.06, 0.985, 0.91, 0.835, 0.76, 0.685, 0.61, 0.535];

/// Rounds a group to integers from -8 to 7, two in a byte, and returns their
/// scale as the upper half of a float.
///
/// The best of some attempts counts, which leaves a tenth less error than the
/// first scale that comes to mind. In a cache of keys that is worth it: it
/// takes a third off what 4 bits cost Qwen3 0.6B over 8.
#[inline(always)]
fn pack_group(values: &[f32; Q8_GROUP], out: &mut [u8; Q4_BYTES]) -> u16 {
    // The end that reaches further is below zero, where there is one more
    // integer.
    let furthest = furthest(values);
    if furthest == 0.0 {
        out.fill(0x88);
        return 0;
    }
    let inverses = REACHES.map(|reach| -8.0 / (furthest * reach));
    // Each attempt has a lane of its own: the sum of the products of values
    // and integers, and that of the integers' squares.
    let (mut products, mut squares) = ([0.0f32; LANES], [0.0f32; LANES]);
    for &value in values {
        for lane in 0..LANES {
            // Adding this and taking it off again rounds to an integer.
            const ROUND: f32 = 12_582_912.0;
            let code = (value * inverses[lane] + ROUND) - ROUND;
            // Compiled to a minimum and a maximum of vectors, which `clamp`
            // is not.
            let code = if code > -8.0 { code } else { -8.0 };
            let code = if code < 7.0 { code } else { 7.0 };
            products[lane] += value * code;
            squares[lane] += code * code;
        }
    }
    // With the best scale for the integers of a lane, `product / square`, the
    // squared error is that of the values less `taken`.
    let (mut best, mut most) = (0, 0.0);
    for lane in 0..LANES {
        let taken = products[lane] * products[lane] / squares[lane];
        if taken > most {
            (best, most) = (lane, taken);
        }
    }
    let mut codes = [0u8; Q8_GROUP];
    for (code, value) in codes.iter_mut().zip(values) {
        // The same integers and 8 more, in the low bits of this sum.
        const ROUND: f32 = 12_582_912.0;
        let sum = value * inverses[best] + ROUND;
        let sum = if sum > ROUND - 8.0 { sum } else { ROUND - 8.0 };
        let sum = if sum < ROUND + 7.0 { sum } else { ROUND + 7.0 };
        *code = (sum.to_bits() as u8).wrapping_add(8);
    }
    for (index, out) in out.iter_mut().enumerate() {
        *out = codes[index] | (codes[Q4_BYTES + index] << 4);
    }
    let scale = products[best] / squares[best];
    (scale.to_bits().wrapping_add(0x8000) >> 16) as u16
}

/// The element of a group that is furthest from zero.
#[inline(always)]
fn furthest(values: &[f32; Q8_GROUP]) -> f32 {
    // By their bits, as in `round_group`. Floats of the other sign are
    // integers below zero.
    let (mut above, mut below) = (0i32, 0i32);
    for value in values {
        above = above.max(value.to_bits() as i32);
        below = below.max((-value).to_bits() as i32);
    }
    match below > above {
        true => -f32::from_bits(below as u32),
        false => f32::from_bits(above as u32),
    }
}

pub(super) unsafe fn to_q4(values: &[f32], scales: &mut [u16], out: &mut [u8]) {
    to_q4_impl(values, scales, out);
}

/// Unpacks groups of 4-bit integers to 8-bit integers from -8 to 7.
#[inline(always)]
pub(super) unsafe fn unpack_q4(packed: *const u8, groups: usize, out: *mut i8) {
    // SAFETY: the caller guarantees `groups` packed groups, and room for
    // their integers.
    let (packed, out) = unsafe {
        (
            slice::from_raw_parts(packed, groups * Q4_BYTES),
            slice::from_raw_parts_mut(out, groups * Q8_GROUP),
        )
    };
    let groups = packed.chunks_exact(Q4_BYTES);
    for (packed, out) in groups.zip(out.chunks_exact_mut(Q8_GROUP)) {
        let (low, high) = out.split_at_mut(Q4_BYTES);
        for ((byte, low), high) in packed.iter().zip(low).zip(high) {
            *low = (byte & 15) as i8 - 8;
            *high = (byte >> 4) as i8 - 8;
        }
    }
}

/// [`Kernels::dot_rows_any`] for rows of 4-bit integers. A piece of a row is
/// unpacked with `unpack` for a few queries at a time, which are rotated and
/// rounded as in [`dot_rows_q8_with`], and `product` is the one from there.
///
/// What the rows lack gives every score of a query the same, so that takes
/// one more product for each query.
#[allow(clippy::too_many_arguments)]
#[inline(always)]
pub(super) unsafe fn dot_rows_q4_with(
    queries: *const f32,
    n_queries: usize,
    rows: &Q4Rows,
    len: usize,
    scores: *mut f32,
    stride: usize,
    unpack: impl Fn(*const u8, usize, *mut i8),
    product: impl Fn(&[i8], &[f32], *const i8, *const f32) -> f32,
) {
    /// Queries that share an unpacked piece.
    const TOGETHER: usize = 4;
    const GROUPS: usize = Q8_PIECE / Q8_GROUP;
    let groups = len.div_ceil(Q8_GROUP);
    // What a rotated product is too large by.
    let spread = 1.0 / rows.rotation.max(1) as f32;
    let mut turned = [0.0f32; Q8_PIECE];
    let mut rounded = [[0i8; Q8_PIECE]; TOGETHER];
    let mut factors = [[0.0f32; GROUPS]; TOGETHER];
    let mut row = [0i8; Q8_PIECE];
    let mut scales = [0.0f32; GROUPS];
    for first in (0..n_queries).step_by(TOGETHER) {
        let count = TOGETHER.min(n_queries - first);
        let mut shared = [0.0f32; TOGETHER];
        for h in 0..count {
            // SAFETY: the caller guarantees room for `rows.n` scores of each
            // query, `stride` apart.
            unsafe { slice::from_raw_parts_mut(scores.add((first + h) * stride), rows.n) }
                .fill(0.0);
        }
        for at in (0..len).step_by(Q8_PIECE) {
            let width = Q8_PIECE.min(len - at);
            for h in 0..count {
                let turned = &mut turned[..width];
                // SAFETY: the caller guarantees `n_queries` queries of `len`
                // floats, and as many behind `center` unless it is null.
                unsafe {
                    let query = queries.add((first + h) * len + at);
                    turned.copy_from_slice(slice::from_raw_parts(query, width));
                    if rows.rotation > 1 {
                        hadamard(turned, rows.rotation);
                    }
                    if !rows.center.is_null() {
                        let product = dot_impl(turned.as_ptr(), rows.center.add(at), width);
                        shared[h] += product * spread;
                    }
                }
                let parts = turned
                    .chunks(Q8_GROUP)
                    .zip(rounded[h].chunks_mut(Q8_GROUP))
                    .zip(&mut factors[h]);
                for ((values, out), factor) in parts {
                    *factor = round_part(values, out) * spread;
                }
            }
            let (from, own) = (at / Q8_GROUP, width.div_ceil(Q8_GROUP));
            for j in 0..rows.n {
                // SAFETY: the caller guarantees `rows.n` rows of whole
                // groups, each with a scale.
                unsafe {
                    let group = j * groups + from;
                    unpack(rows.values.add(group * Q4_BYTES), own, row.as_mut_ptr());
                    let upper = slice::from_raw_parts(rows.scales.add(group), own);
                    for (scale, &upper) in scales.iter_mut().zip(upper) {
                        *scale = bf16_to_f32(upper);
                    }
                    for h in 0..count {
                        let score = scores.add((first + h) * stride + j);
                        let (query, factors) = (&rounded[h][..width], &factors[h]);
                        *score += product(query, factors, row.as_ptr(), scales.as_ptr());
                    }
                }
            }
        }
        if !rows.center.is_null() {
            for (h, shared) in shared[..count].iter().enumerate() {
                // SAFETY: as above.
                let scores =
                    unsafe { slice::from_raw_parts_mut(scores.add((first + h) * stride), rows.n) };
                scores.iter_mut().for_each(|score| *score += shared);
            }
        }
    }
}

/// [`Kernels::mix_rows_any`] for rows of 4-bit integers: unpacks some rows at
/// a time with `unpack`, and mixes them with `mix`, the backend's kernel for
/// 8-bit integers. That takes the weights of the first of these rows, and
/// the rows.
#[allow(clippy::too_many_arguments)]
#[inline(always)]
pub(super) unsafe fn mix_rows_q4_with(
    weights: *const f32,
    n_queries: usize,
    rows: &Q4Rows,
    len: usize,
    outs: *mut f32,
    stride: usize,
    unpack: impl Fn(*const u8, usize, *mut i8),
    mix: impl Fn(*const f32, &Q8Rows),
) {
    /// Integers and scales that are unpacked at a time, unless a row alone
    /// has more. They stay in the first level of the cache.
    const ROOM: usize = 4096;
    const SCALES: usize = ROOM / Q8_GROUP;
    let groups = len.div_ceil(Q8_GROUP);
    let at_once = (SCALES / groups).max(1);
    // Unpacking writes whole groups, which may end behind a row.
    let mut values = [0i8; ROOM + Q8_GROUP];
    let mut scales = [0.0f32; SCALES];
    let mut long = (Vec::new(), Vec::new());
    let (values, scales) = match groups <= SCALES {
        true => (&mut values[..], &mut scales[..]),
        false => {
            long.0.resize(groups * Q8_GROUP, 0i8);
            long.1.resize(groups, 0.0f32);
            (&mut long.0[..], &mut long.1[..])
        }
    };
    for first in (0..rows.n).step_by(at_once) {
        let n = at_once.min(rows.n - first);
        // SAFETY: the caller guarantees `rows.n` rows of whole groups, each
        // with a scale, and a weight for each. The groups of a row that end
        // behind it are written before the next row is.
        unsafe {
            for j in 0..n {
                let packed = rows.values.add((first + j) * groups * Q4_BYTES);
                unpack(packed, groups, values.as_mut_ptr().add(j * len));
            }
            let upper = slice::from_raw_parts(rows.scales.add(first * groups), n * groups);
            for (scale, &upper) in scales.iter_mut().zip(upper) {
                *scale = bf16_to_f32(upper);
            }
            let some = Q8Rows {
                values: values.as_ptr(),
                scales: scales.as_ptr(),
                n,
                rotation: rows.rotation,
            };
            mix(weights.add(first), &some);
        }
    }
    if rows.center.is_null() {
        return;
    }
    for h in 0..n_queries {
        // SAFETY: the caller guarantees `n_queries` outputs of `len` floats,
        // and as many behind `center`.
        unsafe {
            let weights = slice::from_raw_parts(weights.add(h * stride), rows.n);
            axpy_impl(sum(weights), rows.center, outs.add(h * len), len);
        }
    }
}

/// The sum of `values`, in lanes.
#[inline(always)]
fn sum(values: &[f32]) -> f32 {
    let mut lanes = [0.0f32; LANES];
    let mut chunks = values.chunks_exact(LANES);
    for chunk in &mut chunks {
        for (lane, value) in lanes.iter_mut().zip(chunk) {
            *lane += value;
        }
    }
    reduce(lanes) + chunks.remainder().iter().sum::<f32>()
}

/// See [`Kernels::widen_rows`], for rows of 4-bit integers.
///
/// # Safety
///
/// As [`Kernels::widen_rows`] guarantees it: `rows.n` rows of whole groups,
/// each with a scale, room for `len` floats of each, and as many behind
/// `center` unless it is null.
#[inline(always)]
pub(super) unsafe fn widen_rows_q4_impl(rows: &Q4Rows, len: usize, out: *mut f32) {
    let zeros = [0.0f32; Q8_GROUP];
    let (groups, whole, rest) = (len.div_ceil(Q8_GROUP), len / Q8_GROUP, len % Q8_GROUP);
    // The center of a last group that is cut short.
    let mut last_center = zeros;
    if rest > 0 && !rows.center.is_null() {
        // SAFETY: the center is as long as a row.
        let center = unsafe { slice::from_raw_parts(rows.center.add(len - rest), rest) };
        last_center[..rest].copy_from_slice(center);
    }
    for index in 0..rows.n * groups {
        let (row, group) = (index / groups, index % groups);
        // SAFETY: the caller guarantees all of this, see above.
        unsafe {
            let packed = &*rows.values.add(index * Q4_BYTES).cast();
            let scale = bf16_to_f32(*rows.scales.add(index));
            let out = out.add(row * len + group * Q8_GROUP);
            if group == whole {
                let last = widen_q4(packed, scale, &last_center);
                slice::from_raw_parts_mut(out, rest).copy_from_slice(&last[..rest]);
                continue;
            }
            let center = match rows.center.is_null() {
                true => &zeros,
                false => &*rows.center.add(group * Q8_GROUP).cast(),
            };
            *out.cast() = widen_q4(packed, scale, center);
        }
    }
}

/// A group of 4-bit integers as floats, with its center added.
///
/// The floats are made in an array of their own. Written straight to where
/// they go, the compiler has to assume that they change the input, and takes
/// them one by one.
#[inline(always)]
fn widen_q4(packed: &[u8; Q4_BYTES], scale: f32, center: &[f32; Q8_GROUP]) -> [f32; Q8_GROUP] {
    let mut integers = [0i8; Q8_GROUP];
    let (low, high) = integers.split_at_mut(Q4_BYTES);
    for ((&byte, low), high) in packed.iter().zip(low).zip(high) {
        *low = (byte & 15) as i8 - 8;
        *high = (byte >> 4) as i8 - 8;
    }
    let mut out = [0.0f32; Q8_GROUP];
    for ((out, &integer), center) in out.iter_mut().zip(&integers).zip(center) {
        *out = integer as f32 * scale + center;
    }
    out
}

/// See [`Kernels::mix_rows`].
#[inline(always)]
pub(super) unsafe fn mix_rows_impl(
    weights: *const f32,
    n_queries: usize,
    rows: *const f32,
    n: usize,
    len: usize,
    outs: *mut f32,
    stride: usize,
) {
    for h in 0..n_queries {
        for j in 0..n {
            // SAFETY: as in `dot_rows_impl`.
            unsafe {
                axpy_impl(
                    *weights.add(h * stride + j),
                    rows.add(j * len),
                    outs.add(h * len),
                    len,
                )
            };
        }
    }
}

/// A fast `exp` with a relative error near 1e-7.
///
/// Splits `x = k * ln(2) + r` with `|r| <= ln(2) / 2`, evaluates a
/// polynomial for `exp(r)`, and scales by `2^k` through the float's exponent
/// bits. Inputs are clamped to the range where the result is a normal float.
#[inline(always)]
pub(crate) fn exp_approx(x: f32) -> f32 {
    let (r, two_k) = split_power(x.clamp(-87.0, 88.0));
    // Taylor series of exp(r) to the sixth power, in Horner form.
    let mut p = 1.0 / 720.0;
    p = p * r + 1.0 / 120.0;
    p = p * r + 1.0 / 24.0;
    p = p * r + 1.0 / 6.0;
    p = p * r + 0.5;
    p = p * r + 1.0;
    p = p * r + 1.0;
    p * two_k
}

/// The hyperbolic tangent, within a few units in the last place, in
/// operations that vectorize.
///
/// `t / (t + 2)` with `t = exp(2 x) - 1`. The one is never added to a small
/// power and taken off again, so small results keep their digits.
#[inline(always)]
pub(crate) fn tanh_approx(x: f32) -> f32 {
    // Beyond this the result rounds to one.
    let (r, two_k) = split_power(2.0 * x.clamp(-10.0, 10.0));
    // Taylor series of exp(r) - 1 to the seventh power.
    let mut p = 1.0 / 5040.0;
    p = p * r + 1.0 / 720.0;
    p = p * r + 1.0 / 120.0;
    p = p * r + 1.0 / 24.0;
    p = p * r + 1.0 / 6.0;
    p = p * r + 0.5;
    p = p * r + 1.0;
    let t = p * r * two_k + (two_k - 1.0);
    t / (t + 2.0)
}

/// Splits `x` for a power of e: the rest `r`, at most half of ln(2) either
/// way, and `2^k`, with `exp(x) = exp(r) * 2^k`.
#[inline(always)]
fn split_power(x: f32) -> (f32, f32) {
    const LOG2_E: f32 = std::f32::consts::LOG2_E;
    // ln(2) split in two so that `k * LN2_HIGH` is exact.
    const LN2_HIGH: f32 = 0.693_145_75;
    const LN2_LOW: f32 = 1.428_606_8e-6;
    // Adding and subtracting 1.5 * 2^23 rounds to the nearest integer
    // without a rounding instruction, so the loop vectorizes everywhere.
    const ROUND: f32 = 12_582_912.0;

    let shifted = x * LOG2_E + ROUND;
    let k = shifted - ROUND;
    let r = (x - k * LN2_HIGH) - k * LN2_LOW;
    // `shifted` holds `k` in its low bits, above the bits of `ROUND`, so
    // `2^k` comes from integer arithmetic on them. A float to integer cast
    // gives the same result, but Rust's cast saturates, which costs extra
    // steps and kept loops from vectorizing well on plain x86-64.
    let biased = shifted.to_bits().wrapping_sub(ROUND.to_bits() - 127);
    (r, f32::from_bits(biased << 23))
}

/// Where the power that divides a number in [`Kernels::silu_mul`] and
/// [`Kernels::gelu_mul`] is beyond that of this, the result is zero. It would be
/// below 1e-28, and near 1e-37 from 88 on. That is not denormal yet, but its
/// product with a weight is, and so is a sum that begins with such products. A
/// slow core of an i7-14700K takes 80 to 500 times as long for those, and a fast
/// one 25 to 50 times. The networks of SigLIP's encoders are full of them.
pub(super) const GATE_END: f32 = 70.0;

/// `x / (1 + exp(y))`, which both of them are.
#[inline(always)]
fn over_power(x: f32, y: f32) -> f32 {
    let value = x / (1.0 + exp_approx(y));
    if y > GATE_END { 0.0 } else { value }
}

/// See [`Kernels::silu_mul`]. `silu(x) = x / (1 + exp(-x))`.
#[inline(always)]
pub(super) unsafe fn silu_mul_impl(gate: *mut f32, up: *const f32, n: usize) {
    // SAFETY: the caller guarantees `gate` is valid for `n` writes and `up`
    // for `n` reads, and that they do not overlap.
    let (gate, up) = unsafe {
        (
            slice::from_raw_parts_mut(gate, n),
            slice::from_raw_parts(up, n),
        )
    };
    for (g, u) in gate.iter_mut().zip(up) {
        *g = over_power(*g, -*g) * u;
    }
}

/// See [`Kernels::gelu_mul`]. Uses the tanh form of GELU, which simplifies
/// to `x * sigmoid(2z)` with `z = sqrt(2 / pi) * x * (1 + 0.044715 * x^2)`.
#[inline(always)]
pub(super) unsafe fn gelu_mul_impl(gate: *mut f32, up: *const f32, n: usize) {
    const SQRT_2_OVER_PI: f32 = 0.797_884_6;
    const CUBIC: f32 = 0.044_715;
    // SAFETY: as in `silu_mul_impl`.
    let (gate, up) = unsafe {
        (
            slice::from_raw_parts_mut(gate, n),
            slice::from_raw_parts(up, n),
        )
    };
    for (g, u) in gate.iter_mut().zip(up) {
        let x = *g;
        let z = SQRT_2_OVER_PI * x * (1.0 + CUBIC * x * x);
        *g = over_power(x, -2.0 * z) * u;
    }
}

/// The approximation of the error function by Abramowitz and Stegun (7.1.26),
/// good to 1.5e-7: `1 - p(t) t exp(-z^2)` for a positive `z`, with
/// `t = 1 / (1 + 0.3275911 z)`. The slope here is for `x = sqrt(2) z`, and the
/// factors of `p` begin with that of the highest power.
pub(super) const ERF_SLOPE: f32 = 0.231_641_89;
pub(super) const ERF: [f32; 5] = [
    1.061_405_4,
    -1.453_152_1,
    1.421_413_8,
    -0.284_496_73,
    0.254_829_6,
];

/// Beyond this [`Kernels::gelu_exact`] is the input or zero. What it leaves out
/// is below 3e-32. Results of 1e-38 and less would be denormal, and a
/// processor may take a hundred times as long to multiply by those. Most
/// numbers in the networks of Muse Glimmer's encoder are that far out.
pub(super) const GELU_END: f32 = 12.0;

/// Powers of `e` below this are zero in [`Kernels::softmax`], for the same
/// reason. Their share of the sum is less than a float can tell.
pub(super) const SOFTMAX_END: f32 = -70.0;

/// See [`Kernels::gelu_exact`]: `x / 2 * (1 + erf(x / sqrt(2)))`.
///
/// What the approximation takes off one for a positive `x` is all there is
/// for a negative one. So both are `max(x, 0)` less half of `|x|` times that,
/// and small results keep their digits.
#[inline(always)]
pub(super) unsafe fn gelu_exact_impl(x: *mut f32, n: usize) {
    // SAFETY: the caller guarantees the pointer is valid for `n` reads and
    // writes.
    let x = unsafe { slice::from_raw_parts_mut(x, n) };
    for value in x.iter_mut() {
        let size = value.abs();
        let t = 1.0 / (1.0 + ERF_SLOPE * size);
        let mut p = ERF[0];
        for factor in &ERF[1..] {
            p = p * t + factor;
        }
        let rest = 0.5 * size * (p * t) * exp_approx(-0.5 * size * size);
        let rest = if size > GELU_END { 0.0 } else { rest };
        *value = value.max(0.0) - rest;
    }
}

/// The power of `e` for a score that is `x` from the highest.
#[inline(always)]
pub(crate) fn softmax_power(x: f32) -> f32 {
    let power = exp_approx(x);
    if x < SOFTMAX_END { 0.0 } else { power }
}

/// See [`Kernels::softmax`].
#[inline(always)]
pub(super) unsafe fn softmax_impl(x: *mut f32, n: usize) {
    // SAFETY: the caller guarantees the pointer is valid for `n` reads and
    // writes.
    let (_, sum) = unsafe { softmax_part_impl(x, n, f32::NEG_INFINITY) };
    // SAFETY: as above.
    let x = unsafe { slice::from_raw_parts_mut(x, n) };
    let inverse = 1.0 / sum;
    for value in x.iter_mut() {
        *value *= inverse;
    }
}

/// See [`Kernels::softmax_part`].
#[inline(always)]
pub(super) unsafe fn softmax_part_impl(x: *mut f32, n: usize, top: f32) -> (f32, f32) {
    // SAFETY: the caller guarantees the pointer is valid for `n` reads and
    // writes.
    let x = unsafe { slice::from_raw_parts_mut(x, n) };
    let mut max_lanes = [f32::NEG_INFINITY; LANES];
    let mut chunks = x.chunks_exact(LANES);
    for chunk in &mut chunks {
        for l in 0..LANES {
            if chunk[l] > max_lanes[l] {
                max_lanes[l] = chunk[l];
            }
        }
    }
    let mut max = top;
    for value in max_lanes.iter().chain(chunks.remainder()) {
        if *value > max {
            max = *value;
        }
    }
    // Exponentiate first and sum second: a sum inside the first loop would
    // have to run in order and would stop it from vectorizing.
    for value in x.iter_mut() {
        *value = softmax_power(*value - max);
    }
    let mut lanes = [0.0f32; LANES];
    let mut chunks = x.chunks_exact(LANES);
    for chunk in &mut chunks {
        for l in 0..LANES {
            lanes[l] += chunk[l];
        }
    }
    let mut sum = reduce(lanes);
    for value in chunks.remainder() {
        sum += value;
    }
    (max, sum)
}

/// See [`Kernels::quantize`].
///
/// Each group is scaled so its largest magnitude maps to 127, then rounded
/// to the nearest integer, ties to even.
#[inline(always)]
pub(super) unsafe fn quantize_impl(
    x: *const f32,
    n: usize,
    group: usize,
    q: *mut i8,
    scale: *mut f32,
    sums: *mut i16,
    wsum: *mut f32,
) {
    const ROUND: f32 = 12_582_912.0;
    // SAFETY: the caller guarantees the buffer sizes documented on
    // `Kernels::quantize`.
    let (x, q, scale, sums, wsum) = unsafe {
        (
            slice::from_raw_parts(x, n),
            slice::from_raw_parts_mut(q, n),
            slice::from_raw_parts_mut(scale, n / group),
            slice::from_raw_parts_mut(sums, n / 16),
            slice::from_raw_parts_mut(wsum, n / group),
        )
    };
    let groups = x.chunks_exact(group).zip(q.chunks_exact_mut(group));
    for (g, (values, out)) in groups.enumerate() {
        let mut max_lanes = [0.0f32; LANES];
        for chunk in values.chunks_exact(LANES) {
            for l in 0..LANES {
                let magnitude = chunk[l].abs();
                if magnitude > max_lanes[l] {
                    max_lanes[l] = magnitude;
                }
            }
        }
        let mut max = 0.0f32;
        for lane in max_lanes {
            if lane > max {
                max = lane;
            }
        }
        let group_sums = &mut sums[g * group / 16..(g + 1) * group / 16];
        if max == 0.0 {
            out.fill(0);
            group_sums.fill(0);
            scale[g] = 0.0;
            wsum[g] = 0.0;
            continue;
        }
        let inverse = 127.0 / max;
        for (o, value) in out.iter_mut().zip(values) {
            *o = ((value * inverse + ROUND) - ROUND) as i32 as i8;
        }
        let mut total = 0i32;
        for (sum, chunk) in group_sums.iter_mut().zip(out.chunks_exact(16)) {
            let mut partial = 0i32;
            for value in chunk {
                partial += *value as i32;
            }
            *sum = partial as i16;
            total += partial;
        }
        scale[g] = max / 127.0;
        wsum[g] = scale[g] * total as f32;
    }
}

pub(super) unsafe fn dot(a: *const f32, b: *const f32, n: usize) -> f32 {
    // SAFETY: forwarded contract.
    unsafe { dot_impl(a, b, n) }
}

pub(super) unsafe fn axpy(alpha: f32, x: *const f32, y: *mut f32, n: usize) {
    // SAFETY: forwarded contract.
    unsafe { axpy_impl(alpha, x, y, n) }
}

pub(super) unsafe fn selective_step(
    state: *mut f32,
    rates: *const f32,
    deltas: *const f32,
    inputs: *const f32,
    sums: *mut f32,
    bc: [f32; 2],
    n: usize,
) {
    // SAFETY: forwarded contract.
    unsafe { selective_step_impl(state, rates, deltas, inputs, sums, bc, n) }
}

pub(super) unsafe fn scan_row(
    row: *mut f32,
    x: *const f32,
    y: *const f32,
    decay: f32,
    gain: f32,
    n: usize,
) -> f32 {
    // SAFETY: the caller upholds the contract of `scan_row_impl`.
    unsafe { scan_row_impl(row, x, y, decay, gain, n) }
}

pub(super) unsafe fn decay_row(row: *mut f32, decays: *const f32, x: *const f32, n: usize) -> f32 {
    // SAFETY: the caller upholds the contract of `decay_row_impl`.
    unsafe { decay_row_impl(row, decays, x, n) }
}

pub(super) unsafe fn sum_squares(x: *const f32, n: usize) -> f32 {
    // SAFETY: forwarded contract.
    unsafe { sum_squares_impl(x, n) }
}

pub(super) unsafe fn dot_rows(
    queries: *const f32,
    n_queries: usize,
    rows: *const f32,
    n: usize,
    len: usize,
    scores: *mut f32,
    stride: usize,
) {
    // SAFETY: forwarded contract.
    unsafe { dot_rows_impl(queries, n_queries, rows, n, len, scores, stride) }
}

pub(super) unsafe fn dot_rows_half(
    queries: *const f32,
    n_queries: usize,
    rows: *const u16,
    n: usize,
    len: usize,
    scores: *mut f32,
    stride: usize,
) {
    // SAFETY: forwarded contract.
    unsafe { dot_rows_half_impl(queries, n_queries, rows, n, len, scores, stride) }
}

pub(super) unsafe fn mix_rows_half(
    weights: *const f32,
    n_queries: usize,
    rows: *const u16,
    n: usize,
    len: usize,
    outs: *mut f32,
    stride: usize,
) {
    // SAFETY: forwarded contract.
    unsafe { mix_rows_half_impl(weights, n_queries, rows, n, len, outs, stride) }
}

pub(super) unsafe fn dot_rows_q8(
    queries: *const f32,
    n_queries: usize,
    rows: &Q8Rows,
    len: usize,
    scores: *mut f32,
    stride: usize,
) {
    // SAFETY: forwarded contract, which the rows and scales handed on keep.
    unsafe {
        dot_rows_q8_with(
            queries,
            n_queries,
            rows,
            len,
            scores,
            stride,
            |query, factors, row, scales| product_q8_impl(query, factors, row, scales, 0),
        )
    }
}

pub(super) unsafe fn mix_rows_q8(
    weights: *const f32,
    n_queries: usize,
    rows: &Q8Rows,
    len: usize,
    outs: *mut f32,
    stride: usize,
) {
    // SAFETY: the caller upholds the contract of `mix_rows_q8_impl`.
    unsafe { mix_rows_q8_impl(weights, n_queries, rows, len, outs, stride) }
}

/// See [`Kernels::to_half`].
pub(super) unsafe fn dot_rows_q4(
    queries: *const f32,
    n_queries: usize,
    rows: &Q4Rows,
    len: usize,
    scores: *mut f32,
    stride: usize,
) {
    // SAFETY: forwarded contract, which the rows and scales handed on keep.
    unsafe {
        dot_rows_q4_with(
            queries,
            n_queries,
            rows,
            len,
            scores,
            stride,
            |packed, groups, out| unpack_q4(packed, groups, out),
            |query, factors, row, scales| product_q8_impl(query, factors, row, scales, 0),
        )
    }
}

pub(super) unsafe fn mix_rows_q4(
    weights: *const f32,
    n_queries: usize,
    rows: &Q4Rows,
    len: usize,
    outs: *mut f32,
    stride: usize,
) {
    // SAFETY: forwarded contract, which the rows handed on keep.
    unsafe {
        mix_rows_q4_with(
            weights,
            n_queries,
            rows,
            len,
            outs,
            stride,
            |packed, groups, out| unpack_q4(packed, groups, out),
            |weights, some| mix_rows_q8_impl(weights, n_queries, some, len, outs, stride),
        )
    }
}

pub(super) unsafe fn widen_rows_q4(rows: &Q4Rows, len: usize, out: *mut f32) {
    // SAFETY: forwarded contract.
    unsafe { widen_rows_q4_impl(rows, len, out) }
}

pub(super) unsafe fn to_half(x: *const f32, out: *mut u16, n: usize) {
    for i in 0..n {
        // SAFETY: the caller guarantees `n` reads and `n` writes.
        unsafe { *out.add(i) = f32_to_f16(*x.add(i)) };
    }
}

pub(super) unsafe fn mix_rows(
    weights: *const f32,
    n_queries: usize,
    rows: *const f32,
    n: usize,
    len: usize,
    outs: *mut f32,
    stride: usize,
) {
    // SAFETY: forwarded contract.
    unsafe { mix_rows_impl(weights, n_queries, rows, n, len, outs, stride) }
}

pub(super) unsafe fn silu_mul(gate: *mut f32, up: *const f32, n: usize) {
    // SAFETY: forwarded contract.
    unsafe { silu_mul_impl(gate, up, n) }
}

pub(super) unsafe fn gelu_mul(gate: *mut f32, up: *const f32, n: usize) {
    // SAFETY: forwarded contract.
    unsafe { gelu_mul_impl(gate, up, n) }
}

pub(super) unsafe fn gelu_exact(x: *mut f32, n: usize) {
    // SAFETY: forwarded contract.
    unsafe { gelu_exact_impl(x, n) }
}

pub(super) unsafe fn softmax(x: *mut f32, n: usize) {
    // SAFETY: forwarded contract.
    unsafe { softmax_impl(x, n) }
}

pub(super) unsafe fn softmax_part(x: *mut f32, n: usize, top: f32) -> (f32, f32) {
    // SAFETY: forwarded contract.
    unsafe { softmax_part_impl(x, n, top) }
}

/// See [`Kernels::widen_rows`], for rows of 8-bit integers.
#[inline(always)]
pub(super) unsafe fn widen_rows_q8_impl(rows: &Q8Rows, len: usize, out: *mut f32) {
    let groups = len.div_ceil(Q8_GROUP);
    // SAFETY: the caller guarantees `n` rows of `len` integers with a scale
    // for each group of them, and room for as many floats.
    let (values, scales, out) = unsafe {
        (
            slice::from_raw_parts(rows.values, rows.n * len),
            slice::from_raw_parts(rows.scales, rows.n * groups),
            slice::from_raw_parts_mut(out, rows.n * len),
        )
    };
    let rows = values.chunks_exact(len).zip(scales.chunks_exact(groups));
    for ((values, scales), out) in rows.zip(out.chunks_exact_mut(len)) {
        let groups = values.chunks(Q8_GROUP).zip(out.chunks_mut(Q8_GROUP));
        for ((values, out), scale) in groups.zip(scales) {
            // Whole groups have a length that the compiler knows, see
            // `widen_q4` for the array.
            if let Ok(values) = <&[i8; Q8_GROUP]>::try_from(values) {
                let mut wide = [0.0f32; Q8_GROUP];
                for (out, &value) in wide.iter_mut().zip(values) {
                    *out = value as f32 * scale;
                }
                out.copy_from_slice(&wide);
                continue;
            }
            for (out, &value) in out.iter_mut().zip(values) {
                *out = value as f32 * scale;
            }
        }
    }
}

pub(super) unsafe fn widen_rows_q8(rows: &Q8Rows, len: usize, out: *mut f32) {
    // SAFETY: forwarded contract.
    unsafe { widen_rows_q8_impl(rows, len, out) }
}

/// See [`Kernels::hadamard`]. [`hadamard`] does all of it for short blocks. In
/// longer ones, elements that lie further apart than it reaches are paired
/// first, and the pieces between them are blocks of their own from then on.
#[inline(always)]
pub(super) fn hadamard_any(values: &mut [f32], block: usize, factor: f32) {
    // A short row is one piece, so that `hadamard` is called once for it.
    for piece in values.chunks_mut(block.max(Q8_PIECE)) {
        let mut apart = block / 2;
        while apart >= Q8_PIECE {
            for pairs in piece.chunks_exact_mut(2 * apart) {
                let (low, high) = pairs.split_at_mut(apart);
                for (a, b) in low.iter_mut().zip(high) {
                    (*a, *b) = (*a + *b, *a - *b);
                }
            }
            apart /= 2;
        }
        hadamard(piece, block.min(Q8_PIECE));
        piece.iter_mut().for_each(|value| *value *= factor);
    }
}

pub(super) unsafe fn hadamard_blocks(values: &mut [f32], block: usize, factor: f32) {
    hadamard_any(values, block, factor);
}

/// See [`Kernels::gemm`]. Each output is a sum over the depth in order,
/// from zero, which is then added to `c`, as the SIMD kernels add it.
#[allow(clippy::too_many_arguments)]
pub(super) unsafe fn gemm(
    a: *const f32,
    a_stride: usize,
    rows: usize,
    panel: *const f32,
    step: usize,
    depth: usize,
    c: *mut f32,
    c_stride: usize,
    cols: usize,
) {
    for i in 0..rows {
        let mut sums = [0.0f32; GEMM_COLS];
        for k in 0..depth {
            // SAFETY: the caller guarantees `rows` rows of `depth` floats,
            // `a_stride` apart, and a panel of `depth` steps, `step` apart.
            let (x, step) = unsafe {
                let step = slice::from_raw_parts(panel.add(k * step), GEMM_COLS);
                (*a.add(i * a_stride + k), step)
            };
            for (sum, &weight) in sums.iter_mut().zip(step) {
                *sum += x * weight;
            }
        }
        for (j, sum) in sums.iter().enumerate().take(cols) {
            // SAFETY: the caller guarantees `cols` floats in each of the
            // `rows` rows of `c`.
            unsafe { *c.add(i * c_stride + j) += sum };
        }
    }
}

/// See [`Kernels::to_panel`].
pub(super) unsafe fn to_panel(rows: *const f32, stride: usize, depth: usize, panel: *mut f32) {
    for k in 0..depth {
        for lane in 0..GEMM_COLS {
            // SAFETY: the caller guarantees `GEMM_COLS` rows of `depth`
            // floats, `stride` apart, and a panel of `depth` steps.
            unsafe { *panel.add(k * GEMM_COLS + lane) = *rows.add(lane * stride + k) };
        }
    }
}

pub(super) unsafe fn quantize(
    x: *const f32,
    n: usize,
    group: usize,
    q: *mut i8,
    scale: *mut f32,
    sums: *mut i16,
    wsum: *mut f32,
) {
    // SAFETY: forwarded contract.
    unsafe { quantize_impl(x, n, group, q, scale, sums, wsum) }
}

/// Dot product of a row of float bytes and float activations.
///
/// `WIDTH` is the size of one stored element and `convert` decodes it. The
/// row is read bytewise, so it does not need to be aligned.
#[inline(always)]
unsafe fn row_float<const WIDTH: usize>(
    row: *const u8,
    x: *const f32,
    n: usize,
    convert: impl Fn(&[u8]) -> f32,
) -> f32 {
    // SAFETY: the caller guarantees `row` holds `n` elements of `WIDTH`
    // bytes and `x` is valid for `n` reads.
    let (row, x) = unsafe {
        (
            slice::from_raw_parts(row, n * WIDTH),
            slice::from_raw_parts(x, n),
        )
    };
    let mut lanes = [0.0f32; LANES];
    let mut raw_chunks = row.chunks_exact(WIDTH * LANES);
    let mut x_chunks = x.chunks_exact(LANES);
    for (raw, values) in (&mut raw_chunks).zip(&mut x_chunks) {
        for l in 0..LANES {
            lanes[l] += convert(&raw[l * WIDTH..(l + 1) * WIDTH]) * values[l];
        }
    }
    let mut sum = reduce(lanes);
    for (raw, value) in raw_chunks
        .remainder()
        .chunks_exact(WIDTH)
        .zip(x_chunks.remainder())
    {
        sum += convert(raw) * value;
    }
    sum
}

/// The dot product of a row of floats, as it is stored, with a vector.
pub(super) type DotFloat = unsafe fn(row: *const u8, x: *const f32, n: usize) -> f32;

/// Row of little-endian f32 values.
pub(super) unsafe fn row_f32(row: *const u8, x: *const f32, n: usize) -> f32 {
    // SAFETY: forwarded contract.
    unsafe {
        row_float::<4>(row, x, n, |raw| {
            f32::from_le_bytes([raw[0], raw[1], raw[2], raw[3]])
        })
    }
}

/// Row of little-endian half floats.
unsafe fn row_f16(row: *const u8, x: *const f32, n: usize) -> f32 {
    // SAFETY: forwarded contract.
    unsafe {
        row_float::<2>(row, x, n, |raw| {
            f16_to_f32(u16::from_le_bytes([raw[0], raw[1]]))
        })
    }
}

/// Row of little-endian brain floats.
unsafe fn row_bf16(row: *const u8, x: *const f32, n: usize) -> f32 {
    // SAFETY: forwarded contract.
    unsafe {
        row_float::<2>(row, x, n, |raw| {
            bf16_to_f32(u16::from_le_bytes([raw[0], raw[1]]))
        })
    }
}

/// Row of 8-bit floats.
unsafe fn row_f8(row: *const u8, x: *const f32, n: usize) -> f32 {
    // SAFETY: forwarded contract.
    unsafe { row_float::<1>(row, x, n, |raw| E4M3[usize::from(raw[0])]) }
}

/// See [`MulFloats`](super::MulFloats): each output alone, with `dot`.
#[inline(always)]
pub(super) unsafe fn mul_each(
    dot: DotFloat,
    rows: FloatRows,
    vectors: Vectors,
    n: usize,
    out: *mut f32,
    out_stride: usize,
) {
    for v in 0..vectors.count {
        for r in 0..rows.count {
            // SAFETY: the caller guarantees every row and every vector `n`
            // elements, and an output for each pair.
            unsafe {
                let row = rows.data.add(r * rows.stride);
                *out.add(v * out_stride + r) += dot(row, vectors.data.add(v * vectors.stride), n);
            }
        }
    }
}

/// See [`MulFloats`](super::MulFloats).
unsafe fn mul_f32(a: FloatRows, x: Vectors, n: usize, out: *mut f32, out_stride: usize) {
    // SAFETY: forwarded contract.
    unsafe { mul_each(row_f32, a, x, n, out, out_stride) }
}

/// See [`MulFloats`](super::MulFloats).
unsafe fn mul_f16(a: FloatRows, x: Vectors, n: usize, out: *mut f32, out_stride: usize) {
    // SAFETY: forwarded contract.
    unsafe { mul_each(row_f16, a, x, n, out, out_stride) }
}

/// See [`MulFloats`](super::MulFloats).
unsafe fn mul_bf16(a: FloatRows, x: Vectors, n: usize, out: *mut f32, out_stride: usize) {
    // SAFETY: forwarded contract.
    unsafe { mul_each(row_bf16, a, x, n, out, out_stride) }
}

/// See [`MulFloats`](super::MulFloats).
unsafe fn mul_f8(a: FloatRows, x: Vectors, n: usize, out: *mut f32, out_stride: usize) {
    // SAFETY: forwarded contract.
    unsafe { mul_each(row_f8, a, x, n, out, out_stride) }
}

/// Calls `convert` with the bytes of each of the `n` 16-bit floats of a row,
/// and writes what it makes of them to `out`.
#[inline(always)]
unsafe fn widen(row: *const u8, out: *mut f32, n: usize, convert: impl Fn(u16) -> f32) {
    // SAFETY: the caller guarantees `n` 16-bit floats behind `row` and room
    // for `n` floats at `out`.
    let (row, out) = unsafe {
        (
            slice::from_raw_parts(row, n * 2),
            slice::from_raw_parts_mut(out, n),
        )
    };
    for (value, raw) in out.iter_mut().zip(row.chunks_exact(2)) {
        *value = convert(u16::from_le_bytes([raw[0], raw[1]]));
    }
}

/// See [`Widen`](super::Widen).
pub(super) unsafe fn widen_f16(row: *const u8, out: *mut f32, n: usize) {
    // SAFETY: forwarded contract.
    unsafe { widen(row, out, n, f16_to_f32) }
}

/// See [`Widen`](super::Widen).
pub(super) unsafe fn widen_bf16(row: *const u8, out: *mut f32, n: usize) {
    // SAFETY: forwarded contract.
    unsafe { widen(row, out, n, bf16_to_f32) }
}

/// See [`Widen`](super::Widen).
pub(super) unsafe fn widen_f8(row: *const u8, out: *mut f32, n: usize) {
    // SAFETY: the caller guarantees `n` bytes behind `row` and room for `n`
    // floats at `out`.
    let (row, out) = unsafe {
        (
            slice::from_raw_parts(row, n),
            slice::from_raw_parts_mut(out, n),
        )
    };
    for (value, &raw) in out.iter_mut().zip(row) {
        *value = E4M3[usize::from(raw)];
    }
}

/// See [`Widen`](super::Widen): blocks of a scale, a half float, and 32
/// signed bytes (`Q8_0`).
#[inline(always)]
pub(super) unsafe fn widen_q8_impl(row: *const u8, out: *mut f32, n: usize) {
    const LEN: usize = 32;
    for index in 0..n / LEN {
        // SAFETY: the caller guarantees whole blocks of `n` elements behind
        // `row` and room for `n` floats at `out`.
        let (block, out) = unsafe {
            (
                slice::from_raw_parts(row.add(index * (LEN + 2)), LEN + 2),
                slice::from_raw_parts_mut(out.add(index * LEN), LEN),
            )
        };
        let scale = f16_to_f32(u16::from_le_bytes([block[0], block[1]]));
        for (value, &q) in out.iter_mut().zip(&block[2..]) {
            *value = scale * f32::from(q as i8);
        }
    }
}

/// See [`Widen`](super::Widen).
pub(super) unsafe fn widen_q8(row: *const u8, out: *mut f32, n: usize) {
    // SAFETY: forwarded contract.
    unsafe { widen_q8_impl(row, out, n) }
}

/// Dot product of a quantized row and quantized activations, for any format.
///
/// Each block is decoded to integers, multiplied with the activation
/// integers sub-block by sub-block, and scaled back to floats:
///
/// ```text
/// sum over sub-blocks of (scale * sum(q * a) + offset * sum(a)) * act_scale
/// ```
#[inline(always)]
unsafe fn dot_blocks(
    decode: quant::Decoder,
    block_bytes: usize,
    group: usize,
    row: *const u8,
    n: usize,
    act: ActRef,
) -> f32 {
    let mut decoded = Group::new();
    let mut total = 0.0f32;
    for g in 0..n / group {
        // SAFETY: the caller guarantees `row` holds `n / group` blocks and
        // `act` describes `n` quantized activations.
        let (block, q, sums, act_scale) = unsafe {
            (
                slice::from_raw_parts(row.add(g * block_bytes), block_bytes),
                slice::from_raw_parts(act.q.add(g * group), group),
                slice::from_raw_parts(act.sums.add(g * group / 16), group / 16),
                *act.scale.add(g),
            )
        };
        decode(block, &mut decoded);
        let mut partial = 0.0f32;
        for sub in 0..group / 16 {
            let mut integer = 0i32;
            for l in 0..16 {
                integer += decoded.q[sub * 16 + l] as i32 * q[sub * 16 + l] as i32;
            }
            partial += decoded.scale[sub] * integer as f32 + decoded.offset[sub] * sums[sub] as f32;
        }
        total += partial * act_scale;
    }
    total
}

/// Dot product for the formats whose blocks span several groups of 32
/// activations: Q1_0, Q2_0, PQ2_0, PTQ1_0 and NVFP4. ggml multiplies them with
/// Q8_0 activations, and the float steps here follow its order, so the results
/// differ from ggml's only by how the activations were rounded.
///
/// With `PER_BLOCK`, one scale serves the whole block (all but NVFP4). Each
/// group's integer sum is scaled by its activation scale, those are added,
/// and the block's scale multiplies the total. Otherwise every sub-block of
/// 16 has a scale of its own (NVFP4), and each sub-block's integer sum is
/// scaled by the product of its scale and its activation scale.
#[inline(always)]
unsafe fn dot_long_blocks<const PER_BLOCK: bool>(
    decode: quant::Decoder,
    block_bytes: usize,
    block_len: usize,
    row: *const u8,
    n: usize,
    act: ActRef,
) -> f32 {
    const GROUP: usize = 32;
    let mut decoded = Group::new();
    let mut total = 0.0f32;
    for b in 0..n / block_len {
        // SAFETY: the caller guarantees `row` holds `n / block_len` blocks
        // and `act` describes `n` activations in groups of 32.
        let (block, q, act_scale) = unsafe {
            (
                slice::from_raw_parts(row.add(b * block_bytes), block_bytes),
                slice::from_raw_parts(act.q.add(b * block_len), block_len),
                slice::from_raw_parts(act.scale.add(b * block_len / GROUP), block_len / GROUP),
            )
        };
        decode(block, &mut decoded);
        let mut partial = 0.0f32;
        for (g, act_scale) in act_scale.iter().enumerate() {
            if PER_BLOCK {
                let run = g * GROUP..(g + 1) * GROUP;
                let integer = integer_dot(&decoded.q[run.clone()], &q[run]);
                partial += act_scale * integer as f32;
            } else {
                for sub in 2 * g..2 * g + 2 {
                    let run = sub * 16..(sub + 1) * 16;
                    let integer = integer_dot(&decoded.q[run.clone()], &q[run]);
                    total += act_scale * decoded.scale[sub] * integer as f32;
                }
            }
        }
        if PER_BLOCK {
            total += decoded.scale[0] * partial;
        }
    }
    total
}

/// The exact sum of the products of two runs of signed bytes.
#[inline(always)]
fn integer_dot(weights: &[i8], acts: &[i8]) -> i32 {
    let products = weights.iter().zip(acts);
    products.map(|(w, a)| *w as i32 * *a as i32).sum()
}

/// See [`TileFill`](super::TileFill): the portable fill.
pub(super) unsafe fn tile_fill(
    tile: &mut Tile,
    ty: TensorType,
    height: usize,
    data: &[u8],
    row_bytes: usize,
) {
    tile.fill(ty, height, data, row_bytes);
}

/// See [`TileDot`](super::TileDot). This is the definition the other
/// backends are tested against, for a tile of any height.
pub(super) unsafe fn tile_dot(
    tile: &Tile,
    act: ActRef,
    sums: *const f32,
    group: usize,
    out: *mut f32,
) {
    let (height, cols) = (tile.height, tile.cols);
    // The columns that share a scale and an offset.
    let run = if tile.pairs { 32 } else { 16 };
    // SAFETY: the caller guarantees activations quantized for `cols`
    // elements in groups of `group`, their sums when the tile has offsets,
    // and room for one output per row.
    let (a, act_scale, sums, out) = unsafe {
        (
            slice::from_raw_parts(act.q, cols),
            slice::from_raw_parts(act.scale, cols / group),
            match tile.has_offset {
                true => slice::from_raw_parts(sums, cols / run),
                false => &[],
            },
            slice::from_raw_parts_mut(out, height),
        )
    };
    for (r, out) in out.iter_mut().enumerate() {
        let mut total = 0.0f32;
        for (g, act_scale) in act_scale.iter().enumerate() {
            let mut partial = 0.0f32;
            for index in g * group / run..(g + 1) * group / run {
                let mut integer = 0i32;
                let first = index * run;
                for (offset, &value) in a[first..first + run].iter().enumerate() {
                    let col = first + offset;
                    let weight = tile.q[tile.at(col, r)];
                    integer += weight as i32 * value as i32;
                }
                let at = index * run / 16 * height + r;
                partial += tile.scale[at] * integer as f32;
                if let Some(sum) = sums.get(index) {
                    partial += tile.offset[at] * sum;
                }
            }
            total += partial * act_scale;
        }
        *out = total;
    }
}

/// Defines the row kernel of one quantized format on top of `dot_blocks`.
macro_rules! scalar_row {
    ($name:ident, $decode:path, $block_bytes:expr, $group:expr) => {
        unsafe fn $name(row: *const u8, n: usize, act: ActRef) -> f32 {
            // SAFETY: forwarded contract.
            unsafe { dot_blocks($decode, $block_bytes, $group, row, n, act) }
        }
    };
}

scalar_row!(row_q4_0, quant::decode_q4_0, 18, 32);
scalar_row!(row_q4_1, quant::decode_q4_1, 20, 32);
scalar_row!(row_q5_0, quant::decode_q5_0, 22, 32);
scalar_row!(row_q5_1, quant::decode_q5_1, 24, 32);
scalar_row!(row_q8_0, quant::decode_q8_0, 34, 32);
scalar_row!(row_iq4_nl, quant::decode_iq4_nl, 18, 32);
scalar_row!(row_q2_k, quant::decode_q2_k, 84, 256);
scalar_row!(row_q3_k, quant::decode_q3_k, 110, 256);
scalar_row!(row_q4_k, quant::decode_q4_k, 144, 256);
scalar_row!(row_q5_k, quant::decode_q5_k, 176, 256);
scalar_row!(row_q6_k, quant::decode_q6_k, 210, 256);
scalar_row!(row_iq4_xs, quant::decode_iq4_xs, 136, 256);
scalar_row!(row_iq3_s, quant::decode_iq3_s, 110, 256);
scalar_row!(row_iq3_xxs, quant::decode_iq3_xxs, 98, 256);
scalar_row!(row_iq2_s, quant::decode_iq2_s, 82, 256);
scalar_row!(row_iq2_xs, quant::decode_iq2_xs, 74, 256);
scalar_row!(row_iq2_xxs, quant::decode_iq2_xxs, 66, 256);
scalar_row!(row_iq1_m, quant::decode_iq1_m, 56, 256);
scalar_row!(row_iq1_s, quant::decode_iq1_s, 50, 256);
scalar_row!(row_tq2_0, quant::decode_tq2_0, 66, 256);
scalar_row!(row_tq1_0, quant::decode_tq1_0, 54, 256);
scalar_row!(row_mxfp4, quant::decode_mxfp4, 17, 32);

/// Defines the row kernel of a format with blocks longer than 32 on top of
/// `dot_long_blocks`.
macro_rules! long_row {
    ($name:ident, $decode:path, $block_bytes:expr, $block_len:expr, $per_block:expr) => {
        unsafe fn $name(row: *const u8, n: usize, act: ActRef) -> f32 {
            // SAFETY: forwarded contract.
            unsafe { dot_long_blocks::<$per_block>($decode, $block_bytes, $block_len, row, n, act) }
        }
    };
}

long_row!(row_nvfp4, quant::decode_nvfp4, 36, 64, false);
long_row!(row_q1_0, quant::decode_q1_0, 18, 128, true);
long_row!(row_q2_0, quant::decode_q2_0, 18, 64, true);
long_row!(row_pq2_0, quant::decode_pq2_0, 34, 128, true);
long_row!(row_ptq1_0, quant::decode_ptq1_0, 28, 128, true);

/// The scalar row kernel for a quantized type.
pub(super) fn row_quant(ty: TensorType) -> DotQuant {
    match ty {
        TensorType::Q4_0 => row_q4_0,
        TensorType::Q4_1 => row_q4_1,
        TensorType::Q5_0 => row_q5_0,
        TensorType::Q5_1 => row_q5_1,
        TensorType::Q8_0 => row_q8_0,
        TensorType::Iq4Nl => row_iq4_nl,
        TensorType::Q2K => row_q2_k,
        TensorType::Q3K => row_q3_k,
        TensorType::Q4K => row_q4_k,
        TensorType::Q5K => row_q5_k,
        TensorType::Q6K => row_q6_k,
        TensorType::Iq4Xs => row_iq4_xs,
        TensorType::Iq3S => row_iq3_s,
        TensorType::Iq3Xxs => row_iq3_xxs,
        TensorType::Iq2S => row_iq2_s,
        TensorType::Iq2Xs => row_iq2_xs,
        TensorType::Iq2Xxs => row_iq2_xxs,
        TensorType::Iq1M => row_iq1_m,
        TensorType::Iq1S => row_iq1_s,
        TensorType::Tq2_0 => row_tq2_0,
        TensorType::Tq1_0 => row_tq1_0,
        TensorType::Mxfp4 => row_mxfp4,
        TensorType::Nvfp4 => row_nvfp4,
        TensorType::Q1_0 => row_q1_0,
        TensorType::Q2_0 => row_q2_0,
        TensorType::Pq2_0 => row_pq2_0,
        TensorType::Ptq1_0 => row_ptq1_0,
        TensorType::F32 | TensorType::F16 | TensorType::BF16 | TensorType::F8E4M3 => {
            unreachable!("float types use the float row kernels")
        }
    }
}

/// The row kernels of [`EXACT`].
mod exact {
    use std::cell::RefCell;
    use std::slice;

    use super::dot_impl;
    use crate::kernels::{ActRef, DotQuant};
    use crate::tensor::TensorType;
    use crate::tensor::quant::dequantize_row;

    thread_local! {
        /// The expanded weight row, reused between calls.
        static ROW: RefCell<Vec<f32>> = const { RefCell::new(Vec::new()) };
    }

    /// Expands a row of type `ty` and multiplies it with float activations.
    ///
    /// The activations arrive in `act.wsum`, which the forward pass points
    /// at the unrounded input when it runs with these kernels.
    unsafe fn dot_expanded(ty: TensorType, row: *const u8, n: usize, act: ActRef) -> f32 {
        ROW.with_borrow_mut(|weights| {
            weights.resize(n, 0.0);
            // SAFETY: the caller guarantees `row` holds `n` weights of type
            // `ty` and `act.wsum` holds `n` floats.
            unsafe {
                let bytes = slice::from_raw_parts(row, ty.row_bytes(n).unwrap_or(0));
                dequantize_row(ty, bytes, weights);
                dot_impl(weights.as_ptr(), act.wsum, n)
            }
        })
    }

    /// Defines the exact row kernel of one quantized format.
    macro_rules! exact_row {
        ($name:ident, $ty:expr) => {
            unsafe fn $name(row: *const u8, n: usize, act: ActRef) -> f32 {
                // SAFETY: forwarded contract.
                unsafe { dot_expanded($ty, row, n, act) }
            }
        };
    }

    exact_row!(row_q4_0, TensorType::Q4_0);
    exact_row!(row_q4_1, TensorType::Q4_1);
    exact_row!(row_q5_0, TensorType::Q5_0);
    exact_row!(row_q5_1, TensorType::Q5_1);
    exact_row!(row_q8_0, TensorType::Q8_0);
    exact_row!(row_iq4_nl, TensorType::Iq4Nl);
    exact_row!(row_q2_k, TensorType::Q2K);
    exact_row!(row_q3_k, TensorType::Q3K);
    exact_row!(row_q4_k, TensorType::Q4K);
    exact_row!(row_q5_k, TensorType::Q5K);
    exact_row!(row_q6_k, TensorType::Q6K);
    exact_row!(row_iq4_xs, TensorType::Iq4Xs);
    exact_row!(row_iq3_s, TensorType::Iq3S);
    exact_row!(row_iq3_xxs, TensorType::Iq3Xxs);
    exact_row!(row_iq2_s, TensorType::Iq2S);
    exact_row!(row_iq2_xs, TensorType::Iq2Xs);
    exact_row!(row_iq2_xxs, TensorType::Iq2Xxs);
    exact_row!(row_iq1_m, TensorType::Iq1M);
    exact_row!(row_iq1_s, TensorType::Iq1S);
    exact_row!(row_tq2_0, TensorType::Tq2_0);
    exact_row!(row_tq1_0, TensorType::Tq1_0);
    exact_row!(row_mxfp4, TensorType::Mxfp4);
    exact_row!(row_nvfp4, TensorType::Nvfp4);
    exact_row!(row_q1_0, TensorType::Q1_0);
    exact_row!(row_q2_0, TensorType::Q2_0);
    exact_row!(row_pq2_0, TensorType::Pq2_0);
    exact_row!(row_ptq1_0, TensorType::Ptq1_0);

    pub fn row_quant(ty: TensorType) -> DotQuant {
        match ty {
            TensorType::Q4_0 => row_q4_0,
            TensorType::Q4_1 => row_q4_1,
            TensorType::Q5_0 => row_q5_0,
            TensorType::Q5_1 => row_q5_1,
            TensorType::Q8_0 => row_q8_0,
            TensorType::Iq4Nl => row_iq4_nl,
            TensorType::Q2K => row_q2_k,
            TensorType::Q3K => row_q3_k,
            TensorType::Q4K => row_q4_k,
            TensorType::Q5K => row_q5_k,
            TensorType::Q6K => row_q6_k,
            TensorType::Iq4Xs => row_iq4_xs,
            TensorType::Iq3S => row_iq3_s,
            TensorType::Iq3Xxs => row_iq3_xxs,
            TensorType::Iq2S => row_iq2_s,
            TensorType::Iq2Xs => row_iq2_xs,
            TensorType::Iq2Xxs => row_iq2_xxs,
            TensorType::Iq1M => row_iq1_m,
            TensorType::Iq1S => row_iq1_s,
            TensorType::Tq2_0 => row_tq2_0,
            TensorType::Tq1_0 => row_tq1_0,
            TensorType::Mxfp4 => row_mxfp4,
            TensorType::Nvfp4 => row_nvfp4,
            TensorType::Q1_0 => row_q1_0,
            TensorType::Q2_0 => row_q2_0,
            TensorType::Pq2_0 => row_pq2_0,
            TensorType::Ptq1_0 => row_ptq1_0,
            TensorType::F32 | TensorType::F16 | TensorType::BF16 | TensorType::F8E4M3 => {
                unreachable!("float types use the float row kernels")
            }
        }
    }
}
