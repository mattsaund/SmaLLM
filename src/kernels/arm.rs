//! NEON kernels for AArch64.
//!
//! The plan matches the AVX2 kernels with 128-bit registers: unpack 16
//! weights to one byte each, multiply them with 16 activation bytes, and
//! accumulate 32-bit sums. Only the last step of a block is floating point.
//!
//! The byte multiply comes in two forms, chosen when the process starts:
//!
//! | Form       | Instruction                 | CPUs                         |
//! |------------|-----------------------------|------------------------------|
//! | `Widening` | `smull` and pairwise adds   | Every AArch64 CPU.           |
//! | `Sdot`     | `sdot`, 16 products at once | ARMv8.2 with the dot product |
//! |            |                             | extension, such as the       |
//! |            |                             | Cortex-A76 in a Raspberry Pi |
//! |            |                             | 5.                           |
//!
//! Each kernel is written once, generic over the form, and instantiated
//! twice. NEON itself is part of the AArch64 baseline.

use std::arch::aarch64::*;
use std::arch::asm;

use super::scalar;
use super::{
    ActRef, DotQuant, DotQuant4, FloatRows, GemmQ8, Kernels, Q4Rows, Q8_GROUP, Q8Rows, RowsQ4Fn,
    RowsQ8Fn, TileDot, TileDot4, Vectors, gemm_q8,
};
use crate::tensor::TensorType;
use crate::tensor::f16::{E4M3, bf16_to_f32};
use crate::tensor::low;
use crate::tensor::quant::{self, Tile};

/// Kernels for every AArch64 CPU.
pub static KERNELS: Kernels = kernels(
    "neon",
    row_quant_widening,
    |_| None,
    (dot_rows_q8, dot_rows_q4),
    tile_dot,
    None,
    None,
);

/// Kernels for CPUs with the dot product extension.
pub static KERNELS_DOTPROD: Kernels = kernels(
    "neon+dotprod",
    row_quant_sdot,
    row_quant4,
    (dot_rows_q8_sdot, dot_rows_q4_sdot),
    tile_dot_sdot,
    Some(tile_dot4_sdot),
    Some(gemm_q8::arm::KERNELS),
);

/// Builds a kernel table. Only the kernels that multiply bytes differ
/// between the two tables.
const fn kernels(
    name: &'static str,
    row_quant: fn(TensorType) -> DotQuant,
    row_quant4: fn(TensorType) -> Option<DotQuant4>,
    (dot_rows_q8, dot_rows_q4): (RowsQ8Fn, RowsQ4Fn),
    tile_dot: TileDot,
    tile_dot4: Option<TileDot4>,
    gemm_q8: Option<GemmQ8>,
) -> Kernels {
    Kernels {
        name,
        dot,
        axpy,
        scan_row,
        // NEON is always on, so these portable loops vectorize, and they
        // take little of the time.
        sum_squares: scalar::sum_squares,
        decay_row: scalar::decay_row,
        selective_step: scalar::selective_step,
        to_half: scalar::to_half,
        dot_rows,
        mix_rows,
        dot_rows_half,
        mix_rows_half,
        dot_rows_q8,
        mix_rows_q8,
        dot_rows_q4,
        mix_rows_q4,
        silu_mul,
        gelu_mul,
        gelu_exact,
        softmax,
        softmax_part,
        // NEON is always on, so these vectorize.
        to_q8: scalar::to_q8,
        to_q4: scalar::to_q4,
        hadamard: scalar::hadamard_blocks,
        widen_rows_q8: scalar::widen_rows_q8,
        widen_rows_q4: scalar::widen_rows_q4,
        gemm,
        to_panel,
        gemm_q8,
        quantize,
        mul_f32: mul_floats::<F32>,
        mul_f16: mul_floats::<F16>,
        mul_bf16: mul_floats::<BF16>,
        mul_f8: mul_floats::<F8>,
        // With two or four a token takes up to a third longer on Cortex-A76 cores, and 60
        // percent longer on six Cortex-A55.
        lone_rows: 1,
        widen_f16: widen::<F16>,
        widen_bf16: widen::<BF16>,
        widen_f8: widen::<F8>,
        widen_q8: scalar::widen_q8,
        row_quant,
        row_quant4,
        tile_rows: 4,
        // `sdot` multiplies signed bytes, so zero points come off the
        // weights at fill time instead of costing an offset pass.
        signed_tiles: true,
        tile_run: 4,
        tile_dot,
        tile_dot4,
        tile_fill,
    }
}

/// Row kernels built on widening multiplies. Formats without a NEON kernel
/// fall back to the scalar one.
fn row_quant_widening(ty: TensorType) -> DotQuant {
    match ty {
        TensorType::Q4_0 => row_q4_0,
        TensorType::Q4_1 => row_q4_1,
        TensorType::Q5_0 => row_q5_0,
        TensorType::Q5_1 => row_q5_1,
        TensorType::Q8_0 => row_q8_0,
        TensorType::Iq4Nl => row_iq4_nl,
        TensorType::Mxfp4 => row_mxfp4,
        TensorType::Nvfp4 => row_nvfp4,
        TensorType::Q1_0 => row_q1_0,
        TensorType::Q2_0 => row_q2_0,
        TensorType::Pq2_0 => row_pq2_0,
        TensorType::Tq1_0 => row_tq1_0,
        TensorType::Ptq1_0 => row_ptq1_0,
        TensorType::Tq2_0 => row_tq2_0,
        TensorType::Q4K => row_q4_k,
        TensorType::Q5K => row_q5_k,
        TensorType::Q6K => row_q6_k,
        TensorType::Iq4Xs => row_iq4_xs,
        TensorType::Q2K => row_low::<{ low::Q2_K }, Widening>,
        TensorType::Q3K => row_low::<{ low::Q3_K }, Widening>,
        TensorType::Iq1S => row_low::<{ low::IQ1_S }, Widening>,
        TensorType::Iq1M => row_low::<{ low::IQ1_M }, Widening>,
        TensorType::Iq2Xxs => row_low::<{ low::IQ2_XXS }, Widening>,
        TensorType::Iq2Xs => row_low::<{ low::IQ2_XS }, Widening>,
        TensorType::Iq2S => row_low::<{ low::IQ2_S }, Widening>,
        TensorType::Iq3Xxs => row_low::<{ low::IQ3_XXS }, Widening>,
        TensorType::Iq3S => row_low::<{ low::IQ3_S }, Widening>,
        _ => scalar::row_quant(ty),
    }
}

/// Row kernels built on the `sdot` instruction.
fn row_quant_sdot(ty: TensorType) -> DotQuant {
    match ty {
        TensorType::Q4_0 => row_q4_0_sdot,
        TensorType::Q4_1 => row_q4_1_sdot,
        TensorType::Q5_0 => row_q5_0_sdot,
        TensorType::Q5_1 => row_q5_1_sdot,
        TensorType::Q8_0 => row_q8_0_sdot,
        TensorType::Iq4Nl => row_iq4_nl_sdot,
        TensorType::Mxfp4 => row_mxfp4_sdot,
        TensorType::Nvfp4 => row_nvfp4_sdot,
        TensorType::Q1_0 => row_q1_0_sdot,
        TensorType::Q2_0 => row_q2_0_sdot,
        TensorType::Pq2_0 => row_pq2_0_sdot,
        TensorType::Tq1_0 => row_tq1_0_sdot,
        TensorType::Ptq1_0 => row_ptq1_0_sdot,
        TensorType::Tq2_0 => row_tq2_0_sdot,
        TensorType::Q4K => row_q4_k_sdot,
        TensorType::Q5K => row_q5_k_sdot,
        TensorType::Q6K => row_q6_k_sdot,
        TensorType::Iq4Xs => row_iq4_xs_sdot,
        TensorType::Q2K => row_low_sdot::<{ low::Q2_K }>,
        TensorType::Q3K => row_low_sdot::<{ low::Q3_K }>,
        TensorType::Iq1S => row_low_sdot::<{ low::IQ1_S }>,
        TensorType::Iq1M => row_low_sdot::<{ low::IQ1_M }>,
        TensorType::Iq2Xxs => row_low_sdot::<{ low::IQ2_XXS }>,
        TensorType::Iq2Xs => row_low_sdot::<{ low::IQ2_XS }>,
        TensorType::Iq2S => row_low_sdot::<{ low::IQ2_S }>,
        TensorType::Iq3Xxs => row_low_sdot::<{ low::IQ3_XXS }>,
        TensorType::Iq3S => row_low_sdot::<{ low::IQ3_S }>,
        _ => scalar::row_quant(ty),
    }
}

// ---------------------------------------------------------------------------
// Float vectors
// ---------------------------------------------------------------------------

/// Dot product of two float vectors. Neither pointer needs to be aligned.
unsafe fn dot(a: *const f32, b: *const f32, n: usize) -> f32 {
    // SAFETY: the caller guarantees both pointers are valid for `n` reads,
    // and every access below stays under `n`.
    unsafe {
        let mut acc0 = vdupq_n_f32(0.0);
        let mut acc1 = vdupq_n_f32(0.0);
        let mut acc2 = vdupq_n_f32(0.0);
        let mut acc3 = vdupq_n_f32(0.0);
        let mut i = 0;
        while i + 16 <= n {
            acc0 = vfmaq_f32(acc0, vld1q_f32(a.add(i)), vld1q_f32(b.add(i)));
            acc1 = vfmaq_f32(acc1, vld1q_f32(a.add(i + 4)), vld1q_f32(b.add(i + 4)));
            acc2 = vfmaq_f32(acc2, vld1q_f32(a.add(i + 8)), vld1q_f32(b.add(i + 8)));
            acc3 = vfmaq_f32(acc3, vld1q_f32(a.add(i + 12)), vld1q_f32(b.add(i + 12)));
            i += 16;
        }
        while i + 4 <= n {
            acc0 = vfmaq_f32(acc0, vld1q_f32(a.add(i)), vld1q_f32(b.add(i)));
            i += 4;
        }
        let mut sum = vaddvq_f32(vaddq_f32(vaddq_f32(acc0, acc1), vaddq_f32(acc2, acc3)));
        while i < n {
            sum += a.add(i).read_unaligned() * b.add(i).read_unaligned();
            i += 1;
        }
        sum
    }
}

/// `y += alpha * x`.
///
/// Four vectors a step, all loaded before any is stored. One vector a step
/// was 30 percent slower than the compiler's own loop on a Cortex-A76: each
/// store came before the loads of the next step, which may not pass it.
unsafe fn axpy(alpha: f32, x: *const f32, y: *mut f32, n: usize) {
    // SAFETY: the caller guarantees `x` is valid for `n` reads and `y` for
    // `n` writes.
    unsafe {
        let mut i = 0;
        while i + 16 <= n {
            let xs = vld1q_f32_x4(x.add(i));
            let ys = vld1q_f32_x4(y.add(i));
            let sums = float32x4x4_t(
                vfmaq_n_f32(ys.0, xs.0, alpha),
                vfmaq_n_f32(ys.1, xs.1, alpha),
                vfmaq_n_f32(ys.2, xs.2, alpha),
                vfmaq_n_f32(ys.3, xs.3, alpha),
            );
            vst1q_f32_x4(y.add(i), sums);
            i += 16;
        }
        while i + 4 <= n {
            vst1q_f32(
                y.add(i),
                vfmaq_n_f32(vld1q_f32(y.add(i)), vld1q_f32(x.add(i)), alpha),
            );
            i += 4;
        }
        while i < n {
            *y.add(i) += alpha * *x.add(i);
            i += 1;
        }
    }
}

/// `row = row * decay + gain * x`, returning the new `row . y`.
unsafe fn scan_row(
    row: *mut f32,
    x: *const f32,
    y: *const f32,
    decay: f32,
    gain: f32,
    n: usize,
) -> f32 {
    // SAFETY: the caller guarantees `row` is valid for `n` writes, `x` and
    // `y` for `n` reads, and every access below stays under `n`.
    unsafe {
        let mut acc = [vdupq_n_f32(0.0); 4];
        let step = |at: usize, sum: float32x4_t| {
            let kept = vmulq_n_f32(vld1q_f32(row.add(at)), decay);
            let new = vfmaq_n_f32(kept, vld1q_f32(x.add(at)), gain);
            vst1q_f32(row.add(at), new);
            vfmaq_f32(sum, new, vld1q_f32(y.add(at)))
        };
        let mut i = 0;
        while i + 16 <= n {
            for (lane, sum) in acc.iter_mut().enumerate() {
                *sum = step(i + 4 * lane, *sum);
            }
            i += 16;
        }
        while i + 4 <= n {
            acc[0] = step(i, acc[0]);
            i += 4;
        }
        let [a, b, c, d] = acc;
        let mut sum = vaddvq_f32(vaddq_f32(vaddq_f32(a, b), vaddq_f32(c, d)));
        while i < n {
            *row.add(i) = *row.add(i) * decay + gain * *x.add(i);
            sum += *row.add(i) * *y.add(i);
            i += 1;
        }
        sum
    }
}

// ---------------------------------------------------------------------------
// Half floats
// ---------------------------------------------------------------------------

/// Reads the half float at `p` as an f32.
///
/// Converting between half and single precision is a base ARMv8
/// instruction, but Rust reaches it only through inline assembly on the
/// oldest compiler this crate supports.
#[inline(always)]
unsafe fn half(p: *const u8) -> f32 {
    // SAFETY: the caller guarantees two readable bytes at `p`. The assembly
    // only touches the two registers it is given.
    unsafe {
        let bits = u16::from_le((p as *const u16).read_unaligned()) as u32;
        let value: f32;
        asm!(
            "fmov {v:s}, {bits:w}",
            "fcvt {v:s}, {v:h}",
            bits = in(reg) bits,
            v = out(vreg) value,
            options(pure, nomem, nostack, preserves_flags),
        );
        value
    }
}

/// Reads the four half floats at `p` as four f32 values.
#[inline(always)]
pub(super) unsafe fn halves(p: *const u8) -> float32x4_t {
    // SAFETY: the caller guarantees eight readable bytes at `p`. The
    // assembly only touches the two registers it is given.
    unsafe {
        let bits = u64::from_le((p as *const u64).read_unaligned());
        let value: float32x4_t;
        asm!(
            "fmov {v:d}, {bits}",
            "fcvtl {v:v}.4s, {v:v}.4h",
            bits = in(reg) bits,
            v = out(vreg) value,
            options(pure, nomem, nostack, preserves_flags),
        );
        value
    }
}

/// Reads the eight half floats at `p` as eight f32 values, the first four
/// and the last four.
#[inline(always)]
unsafe fn halves8(p: *const u16) -> [float32x4_t; 2] {
    // SAFETY: the caller guarantees sixteen readable bytes at `p`. The
    // assembly only touches the registers it is given.
    unsafe {
        let bits = vld1q_u16(p);
        let (low, high): (float32x4_t, float32x4_t);
        asm!(
            "fcvtl {low:v}.4s, {bits:v}.4h",
            "fcvtl2 {high:v}.4s, {bits:v}.8h",
            bits = in(vreg) bits,
            low = out(vreg) low,
            high = out(vreg) high,
            options(pure, nomem, nostack, preserves_flags),
        );
        [low, high]
    }
}

// ---------------------------------------------------------------------------
// Attention
// ---------------------------------------------------------------------------

/// A row of keys or values as the cache keeps it: 32-bit floats, or 16-bit
/// floats that are widened as they are read. Widening takes one instruction
/// for four values, where the portable conversion takes several per value.
trait CacheRow: Copy {
    /// Eight values at `p`, as two registers.
    unsafe fn eight(p: *const Self) -> [float32x4_t; 2];
    /// The value at `p`.
    unsafe fn one(p: *const Self) -> f32;
}

impl CacheRow for f32 {
    #[inline(always)]
    unsafe fn eight(p: *const f32) -> [float32x4_t; 2] {
        // SAFETY: the caller guarantees eight readable floats at `p`.
        unsafe { [vld1q_f32(p), vld1q_f32(p.add(4))] }
    }
    #[inline(always)]
    unsafe fn one(p: *const f32) -> f32 {
        // SAFETY: the caller guarantees a readable float at `p`.
        unsafe { *p }
    }
}

impl CacheRow for u16 {
    #[inline(always)]
    unsafe fn eight(p: *const u16) -> [float32x4_t; 2] {
        // SAFETY: forwarded contract.
        unsafe { halves8(p) }
    }
    #[inline(always)]
    unsafe fn one(p: *const u16) -> f32 {
        // SAFETY: the caller guarantees a readable half at `p`.
        scalar::half_to_f32(unsafe { *p })
    }
}

/// Scores `n` rows against `G` queries. Each row is loaded once and serves
/// every query of the group, which is what makes grouped-query attention
/// cheap. Two sums per query keep eight multiply-adds in flight with four
/// queries.
#[inline(always)]
unsafe fn dot_rows_group<T: CacheRow, const G: usize>(
    queries: *const f32,
    rows: *const T,
    n: usize,
    len: usize,
    scores: *mut f32,
    stride: usize,
) {
    // SAFETY: the caller guarantees `G` queries and `n` rows of `len`
    // values, and `G` score runs `stride` apart with room for `n` scores.
    unsafe {
        for j in 0..n {
            let row = rows.add(j * len);
            let mut acc = [[vdupq_n_f32(0.0); 2]; G];
            let mut i = 0;
            while i + 8 <= len {
                let values = T::eight(row.add(i));
                for (g, acc) in acc.iter_mut().enumerate() {
                    let query = queries.add(g * len + i);
                    acc[0] = vfmaq_f32(acc[0], values[0], vld1q_f32(query));
                    acc[1] = vfmaq_f32(acc[1], values[1], vld1q_f32(query.add(4)));
                }
                i += 8;
            }
            for (g, acc) in acc.iter().enumerate() {
                let mut sum = vaddvq_f32(vaddq_f32(acc[0], acc[1]));
                for t in i..len {
                    sum += T::one(row.add(t)) * *queries.add(g * len + t);
                }
                *scores.add(g * stride + j) = sum;
            }
        }
    }
}

/// [`Kernels::dot_rows`] for either kind of row, queries four at a time.
#[inline(always)]
unsafe fn dot_rows_of<T: CacheRow>(
    queries: *const f32,
    n_queries: usize,
    rows: *const T,
    n: usize,
    len: usize,
    scores: *mut f32,
    stride: usize,
) {
    // SAFETY: forwarded contract, one group of queries at a time.
    unsafe {
        let mut h = 0;
        while h < n_queries {
            let (q, s) = (queries.add(h * len), scores.add(h * stride));
            match n_queries - h {
                1 => dot_rows_group::<T, 1>(q, rows, n, len, s, stride),
                2 => dot_rows_group::<T, 2>(q, rows, n, len, s, stride),
                3 => dot_rows_group::<T, 3>(q, rows, n, len, s, stride),
                _ => dot_rows_group::<T, 4>(q, rows, n, len, s, stride),
            }
            h += 4;
        }
    }
}

/// See [`Kernels::dot_rows`].
unsafe fn dot_rows(
    queries: *const f32,
    n_queries: usize,
    rows: *const f32,
    n: usize,
    len: usize,
    scores: *mut f32,
    stride: usize,
) {
    // SAFETY: forwarded contract.
    unsafe { dot_rows_of(queries, n_queries, rows, n, len, scores, stride) }
}

/// See [`Kernels::dot_rows_any`], for rows of 16-bit floats.
unsafe fn dot_rows_half(
    queries: *const f32,
    n_queries: usize,
    rows: *const u16,
    n: usize,
    len: usize,
    scores: *mut f32,
    stride: usize,
) {
    // SAFETY: forwarded contract.
    unsafe { dot_rows_of(queries, n_queries, rows, n, len, scores, stride) }
}

/// Eight 8-bit integers as floats.
#[inline(always)]
unsafe fn eight_i8(p: *const i8) -> [float32x4_t; 2] {
    // SAFETY: the caller guarantees eight readable integers at `p`.
    unsafe {
        let wide = vmovl_s8(vld1_s8(p));
        [
            vcvtq_f32_s32(vmovl_s16(vget_low_s16(wide))),
            vcvtq_f32_s32(vmovl_s16(vget_high_s16(wide))),
        ]
    }
}

/// [`scalar::product_q8_impl`] with 32 integers at a time.
#[inline(always)]
unsafe fn product_q8<D: ByteDot>(
    query: &[i8],
    factors: &[f32],
    row: *const i8,
    scales: *const f32,
) -> f32 {
    let whole = query.len() / Q8_GROUP;
    // SAFETY: the caller guarantees a row as long as the query, and a scale
    // for every group of it.
    unsafe {
        let mut acc = vdupq_n_f32(0.0);
        for (group, &factor) in factors[..whole].iter().enumerate() {
            let at = group * Q8_GROUP;
            let mut sums = vdupq_n_s32(0);
            for half in [0, 16] {
                let q = vld1q_s8(query.as_ptr().add(at + half));
                sums = D::add_products(sums, vld1q_s8(row.add(at + half)), q);
            }
            acc = vfmaq_n_f32(acc, vcvtq_f32_s32(sums), factor * *scales.add(group));
        }
        match whole * Q8_GROUP == query.len() {
            true => vaddvq_f32(acc),
            false => vaddvq_f32(acc) + scalar::product_q8_impl(query, factors, row, scales, whole),
        }
    }
}

/// See [`Kernels::dot_rows_any`], for rows of 8-bit integers.
#[inline(always)]
unsafe fn dot_rows_q8_of<D: ByteDot>(
    queries: *const f32,
    n_queries: usize,
    rows: &Q8Rows,
    len: usize,
    scores: *mut f32,
    stride: usize,
) {
    // SAFETY: forwarded contract, which the rows and scales handed on keep.
    unsafe {
        scalar::dot_rows_q8_with(
            queries,
            n_queries,
            rows,
            len,
            scores,
            stride,
            |query, factors, row, scales| product_q8::<D>(query, factors, row, scales),
        )
    }
}

unsafe fn dot_rows_q8(
    queries: *const f32,
    n_queries: usize,
    rows: &Q8Rows,
    len: usize,
    scores: *mut f32,
    stride: usize,
) {
    // SAFETY: forwarded contract.
    unsafe { dot_rows_q8_of::<Widening>(queries, n_queries, rows, len, scores, stride) }
}

#[target_feature(enable = "dotprod")]
unsafe fn dot_rows_q8_sdot(
    queries: *const f32,
    n_queries: usize,
    rows: &Q8Rows,
    len: usize,
    scores: *mut f32,
    stride: usize,
) {
    // SAFETY: forwarded contract.
    unsafe { dot_rows_q8_of::<Sdot>(queries, n_queries, rows, len, scores, stride) }
}

/// See [`Kernels::mix_rows_any`], for rows of 8-bit integers. Outputs are
/// taken two at a time, and a group of elements at a time, whose sums stay in
/// registers across rows.
unsafe fn mix_rows_q8(
    weights: *const f32,
    n_queries: usize,
    rows: &Q8Rows,
    len: usize,
    outs: *mut f32,
    stride: usize,
) {
    let groups = len.div_ceil(Q8_GROUP);
    // SAFETY: as in `dot_rows_q8`, with `n_queries` outputs of `len` floats.
    unsafe {
        let mut h = 0;
        while h < n_queries {
            let count = (n_queries - h).min(2);
            for group in 0..groups {
                let start = group * Q8_GROUP;
                let end = (start + Q8_GROUP).min(len);
                let eights = (end - start) / 8;
                let mut acc = [[vdupq_n_f32(0.0); 8]; 2];
                for (g, acc) in acc[..count].iter_mut().enumerate() {
                    for (k, acc) in acc[..2 * eights].iter_mut().enumerate() {
                        *acc = vld1q_f32(outs.add((h + g) * len + start + 4 * k));
                    }
                }
                for j in 0..rows.n {
                    let row = rows.values.add(j * len + start);
                    let scale = *rows.scales.add(j * groups + group);
                    let factors = [0, 1].map(|g| match g < count {
                        true => *weights.add((h + g) * stride + j) * scale,
                        false => 0.0,
                    });
                    for eight in 0..eights {
                        let [low, high] = eight_i8(row.add(8 * eight));
                        for (acc, &factor) in acc[..count].iter_mut().zip(&factors) {
                            acc[2 * eight] = vfmaq_n_f32(acc[2 * eight], low, factor);
                            acc[2 * eight + 1] = vfmaq_n_f32(acc[2 * eight + 1], high, factor);
                        }
                    }
                    for t in 8 * eights..end - start {
                        for (g, &factor) in factors[..count].iter().enumerate() {
                            *outs.add((h + g) * len + start + t) += factor * *row.add(t) as f32;
                        }
                    }
                }
                for (g, acc) in acc[..count].iter().enumerate() {
                    for (k, acc) in acc[..2 * eights].iter().enumerate() {
                        vst1q_f32(outs.add((h + g) * len + start + 4 * k), *acc);
                    }
                }
            }
            h += 2;
        }
    }
}

/// See [`Kernels::dot_rows_any`], for rows of 4-bit integers. They are
/// unpacked by the portable loop, which the compiler turns into NEON.
#[inline(always)]
unsafe fn dot_rows_q4_of<D: ByteDot>(
    queries: *const f32,
    n_queries: usize,
    rows: &Q4Rows,
    len: usize,
    scores: *mut f32,
    stride: usize,
) {
    // SAFETY: forwarded contract, which the rows and scales handed on keep.
    unsafe {
        scalar::dot_rows_q4_with(
            queries,
            n_queries,
            rows,
            len,
            scores,
            stride,
            |packed, groups, out| scalar::unpack_q4(packed, groups, out),
            |query, factors, row, scales| product_q8::<D>(query, factors, row, scales),
        )
    }
}

unsafe fn dot_rows_q4(
    queries: *const f32,
    n_queries: usize,
    rows: &Q4Rows,
    len: usize,
    scores: *mut f32,
    stride: usize,
) {
    // SAFETY: forwarded contract.
    unsafe { dot_rows_q4_of::<Widening>(queries, n_queries, rows, len, scores, stride) }
}

#[target_feature(enable = "dotprod")]
unsafe fn dot_rows_q4_sdot(
    queries: *const f32,
    n_queries: usize,
    rows: &Q4Rows,
    len: usize,
    scores: *mut f32,
    stride: usize,
) {
    // SAFETY: forwarded contract.
    unsafe { dot_rows_q4_of::<Sdot>(queries, n_queries, rows, len, scores, stride) }
}

/// See [`Kernels::mix_rows_any`], for rows of 4-bit integers.
unsafe fn mix_rows_q4(
    weights: *const f32,
    n_queries: usize,
    rows: &Q4Rows,
    len: usize,
    outs: *mut f32,
    stride: usize,
) {
    // SAFETY: forwarded contract, which the rows handed on keep.
    unsafe {
        scalar::mix_rows_q4_with(
            weights,
            n_queries,
            rows,
            len,
            outs,
            stride,
            |packed, groups, out| scalar::unpack_q4(packed, groups, out),
            |weights, some| mix_rows_q8(weights, n_queries, some, len, outs, stride),
        )
    }
}

/// Adds the weighted rows to `G` outputs, `4 * K` floats of each at a time.
/// The partial outputs stay in registers across all rows, so no row waits
/// on a store from the row before it. `K` is even, since rows are read
/// eight values at a time.
#[inline(always)]
unsafe fn mix_rows_block<T: CacheRow, const G: usize, const K: usize>(
    weights: *const f32,
    rows: *const T,
    n: usize,
    len: usize,
    outs: *mut f32,
    stride: usize,
) {
    // SAFETY: the caller guarantees `G` outputs with `4 * K` writable floats
    // at `outs + g * len`, `n` rows with `4 * K` readable values at
    // `rows + j * len`, and `G` weight runs `stride` apart.
    unsafe {
        let mut acc = [[vdupq_n_f32(0.0); K]; G];
        for (g, out) in acc.iter_mut().enumerate() {
            for (k, part) in out.iter_mut().enumerate() {
                *part = vld1q_f32(outs.add(g * len + k * 4));
            }
        }
        for j in 0..n {
            let row = rows.add(j * len);
            let mut values = [vdupq_n_f32(0.0); K];
            for pair in 0..K / 2 {
                [values[2 * pair], values[2 * pair + 1]] = T::eight(row.add(pair * 8));
            }
            for (g, out) in acc.iter_mut().enumerate() {
                let weight = *weights.add(g * stride + j);
                for (part, value) in out.iter_mut().zip(&values) {
                    *part = vfmaq_n_f32(*part, *value, weight);
                }
            }
        }
        for (g, out) in acc.iter().enumerate() {
            for (k, part) in out.iter().enumerate() {
                vst1q_f32(outs.add(g * len + k * 4), *part);
            }
        }
    }
}

/// [`Kernels::mix_rows`] for either kind of row. Outputs are taken four at
/// a time and 16 floats at a time, which keeps 16 of the 32 registers for
/// sums.
#[inline(always)]
unsafe fn mix_rows_of<T: CacheRow>(
    weights: *const f32,
    n_queries: usize,
    rows: *const T,
    n: usize,
    len: usize,
    outs: *mut f32,
    stride: usize,
) {
    // SAFETY: forwarded contract. Each call covers a block of columns of a
    // group of outputs, so the pointers are offset by the block's start.
    unsafe {
        let mut h = 0;
        while h < n_queries {
            let group = (n_queries - h).min(4);
            let (w, o) = (weights.add(h * stride), outs.add(h * len));
            let mut i = 0;
            while i + 16 <= len {
                let (r, o) = (rows.add(i), o.add(i));
                match group {
                    1 => mix_rows_block::<T, 1, 4>(w, r, n, len, o, stride),
                    2 => mix_rows_block::<T, 2, 4>(w, r, n, len, o, stride),
                    3 => mix_rows_block::<T, 3, 4>(w, r, n, len, o, stride),
                    _ => mix_rows_block::<T, 4, 4>(w, r, n, len, o, stride),
                }
                i += 16;
            }
            while i + 8 <= len {
                let (r, o) = (rows.add(i), o.add(i));
                match group {
                    1 => mix_rows_block::<T, 1, 2>(w, r, n, len, o, stride),
                    2 => mix_rows_block::<T, 2, 2>(w, r, n, len, o, stride),
                    3 => mix_rows_block::<T, 3, 2>(w, r, n, len, o, stride),
                    _ => mix_rows_block::<T, 4, 2>(w, r, n, len, o, stride),
                }
                i += 8;
            }
            // The last few columns, one value at a time.
            for g in 0..group {
                for j in 0..n {
                    let weight = *w.add(g * stride + j);
                    for t in i..len {
                        *o.add(g * len + t) += weight * T::one(rows.add(j * len + t));
                    }
                }
            }
            h += group;
        }
    }
}

/// See [`Kernels::mix_rows`].
unsafe fn mix_rows(
    weights: *const f32,
    n_queries: usize,
    rows: *const f32,
    n: usize,
    len: usize,
    outs: *mut f32,
    stride: usize,
) {
    // SAFETY: forwarded contract.
    unsafe { mix_rows_of(weights, n_queries, rows, n, len, outs, stride) }
}

/// See [`Kernels::mix_rows_any`], for rows of 16-bit floats.
unsafe fn mix_rows_half(
    weights: *const f32,
    n_queries: usize,
    rows: *const u16,
    n: usize,
    len: usize,
    outs: *mut f32,
    stride: usize,
) {
    // SAFETY: forwarded contract.
    unsafe { mix_rows_of(weights, n_queries, rows, n, len, outs, stride) }
}

// ---------------------------------------------------------------------------
// Activations, the softmax and quantizing
// ---------------------------------------------------------------------------

/// [`scalar::exp_approx`] on four lanes: the same range reduction and
/// polynomial, with fused multiply-adds. A value that is not a number stays
/// one, since the clamp keeps it.
#[inline(always)]
unsafe fn exp4(x: float32x4_t) -> float32x4_t {
    const LOG2_E: f32 = std::f32::consts::LOG2_E;
    const LN2_HIGH: f32 = 0.693_145_75;
    const LN2_LOW: f32 = 1.428_606_8e-6;
    const ROUND: f32 = 12_582_912.0;
    // SAFETY: NEON is part of the AArch64 baseline.
    unsafe {
        let x = vminq_f32(vmaxq_f32(x, vdupq_n_f32(-87.0)), vdupq_n_f32(88.0));
        let shifted = vfmaq_n_f32(vdupq_n_f32(ROUND), x, LOG2_E);
        let k = vsubq_f32(shifted, vdupq_n_f32(ROUND));
        let r = vfmsq_f32(
            vfmsq_f32(x, k, vdupq_n_f32(LN2_HIGH)),
            k,
            vdupq_n_f32(LN2_LOW),
        );
        let mut p = vdupq_n_f32(1.0 / 720.0);
        for c in [1.0 / 120.0, 1.0 / 24.0, 1.0 / 6.0, 0.5, 1.0, 1.0] {
            p = vfmaq_f32(vdupq_n_f32(c), p, r);
        }
        // `2^k` from the integer `shifted` holds above the bits of `ROUND`.
        let bias = vdupq_n_u32(ROUND.to_bits() - 127);
        let biased = vsubq_u32(vreinterpretq_u32_f32(shifted), bias);
        vmulq_f32(p, vreinterpretq_f32_u32(vshlq_n_u32::<23>(biased)))
    }
}

/// The lanes of `x`, with zero in those of `mask`.
#[inline(always)]
unsafe fn none_where(x: float32x4_t, mask: uint32x4_t) -> float32x4_t {
    // SAFETY: NEON is part of the AArch64 baseline.
    unsafe { vreinterpretq_f32_u32(vbicq_u32(vreinterpretq_u32_f32(x), mask)) }
}

/// See [`Kernels::silu_mul`]. `silu(x) = x / (1 + exp(-x))`.
unsafe fn silu_mul(gate: *mut f32, up: *const f32, n: usize) {
    // SAFETY: the caller guarantees `gate` is valid for `n` writes and `up`
    // for `n` reads, and that they do not overlap.
    unsafe {
        let one = vdupq_n_f32(1.0);
        let mut i = 0;
        while i + 4 <= n {
            let x = vld1q_f32(gate.add(i));
            let silu = vdivq_f32(x, vaddq_f32(one, exp4(vnegq_f32(x))));
            let silu = none_where(silu, vcltq_f32(x, vdupq_n_f32(-scalar::GATE_END)));
            vst1q_f32(gate.add(i), vmulq_f32(silu, vld1q_f32(up.add(i))));
            i += 4;
        }
        scalar::silu_mul_impl(gate.add(i), up.add(i), n - i);
    }
}

/// See [`Kernels::gelu_mul`]. The tanh form, as `x * sigmoid(2z)` with
/// `z = sqrt(2 / pi) * x * (1 + 0.044715 * x^2)`.
unsafe fn gelu_mul(gate: *mut f32, up: *const f32, n: usize) {
    const SQRT_2_OVER_PI: f32 = 0.797_884_6;
    const CUBIC: f32 = 0.044_715;
    // SAFETY: as in `silu_mul`.
    unsafe {
        let one = vdupq_n_f32(1.0);
        let mut i = 0;
        while i + 4 <= n {
            let x = vld1q_f32(gate.add(i));
            let inner = vfmaq_f32(one, vmulq_n_f32(x, CUBIC), x);
            let minus_two_z = vmulq_f32(vmulq_n_f32(x, -2.0 * SQRT_2_OVER_PI), inner);
            let gelu = vdivq_f32(x, vaddq_f32(one, exp4(minus_two_z)));
            let far = vcgtq_f32(minus_two_z, vdupq_n_f32(scalar::GATE_END));
            let gelu = none_where(gelu, far);
            vst1q_f32(gate.add(i), vmulq_f32(gelu, vld1q_f32(up.add(i))));
            i += 4;
        }
        scalar::gelu_mul_impl(gate.add(i), up.add(i), n - i);
    }
}

/// See [`Kernels::gelu_exact`] and the portable version, whose steps these
/// are.
unsafe fn gelu_exact(x: *mut f32, n: usize) {
    // SAFETY: the caller guarantees the pointer is valid for `n` reads and
    // writes.
    unsafe {
        let one = vdupq_n_f32(1.0);
        let mut i = 0;
        while i + 4 <= n {
            let value = vld1q_f32(x.add(i));
            let size = vabsq_f32(value);
            let t = vdivq_f32(one, vfmaq_n_f32(one, size, scalar::ERF_SLOPE));
            let mut p = vdupq_n_f32(scalar::ERF[0]);
            for &factor in &scalar::ERF[1..] {
                p = vfmaq_f32(vdupq_n_f32(factor), p, t);
            }
            let half = vmulq_n_f32(size, 0.5);
            let power = exp4(vnegq_f32(vmulq_f32(half, size)));
            let rest = vmulq_f32(vmulq_f32(half, vmulq_f32(p, t)), power);
            let rest = none_where(rest, vcgtq_f32(size, vdupq_n_f32(scalar::GELU_END)));
            let positive = vmaxq_f32(value, vdupq_n_f32(0.0));
            vst1q_f32(x.add(i), vsubq_f32(positive, rest));
            i += 4;
        }
        scalar::gelu_exact_impl(x.add(i), n - i);
    }
}

/// See [`Kernels::softmax`].
unsafe fn softmax(x: *mut f32, n: usize) {
    // SAFETY: forwarded contract, and every access below stays under `n`.
    unsafe {
        let (_, sum) = softmax_part(x, n, f32::NEG_INFINITY);
        let inverse = 1.0 / sum;
        let mut i = 0;
        while i + 4 <= n {
            vst1q_f32(x.add(i), vmulq_n_f32(vld1q_f32(x.add(i)), inverse));
            i += 4;
        }
        for t in i..n {
            *x.add(t) *= inverse;
        }
    }
}

/// See [`Kernels::softmax_part`].
unsafe fn softmax_part(x: *mut f32, n: usize, top: f32) -> (f32, f32) {
    // SAFETY: the caller guarantees the pointer is valid for `n` reads and
    // writes, and every access below stays under `n`.
    unsafe {
        let mut lanes = vdupq_n_f32(top);
        let mut i = 0;
        while i + 4 <= n {
            lanes = vmaxq_f32(lanes, vld1q_f32(x.add(i)));
            i += 4;
        }
        let mut max = vmaxvq_f32(lanes);
        for t in i..n {
            max = max.max(*x.add(t));
        }
        let shift = vdupq_n_f32(max);
        let mut sums = vdupq_n_f32(0.0);
        i = 0;
        while i + 4 <= n {
            let score = vsubq_f32(vld1q_f32(x.add(i)), shift);
            let far = vcltq_f32(score, vdupq_n_f32(scalar::SOFTMAX_END));
            let value = none_where(exp4(score), far);
            vst1q_f32(x.add(i), value);
            sums = vaddq_f32(sums, value);
            i += 4;
        }
        let mut sum = vaddvq_f32(sums);
        for t in i..n {
            let value = scalar::softmax_power(*x.add(t) - max);
            *x.add(t) = value;
            sum += value;
        }
        (max, sum)
    }
}

/// See [`Kernels::gemm`]. Each row's sixteen sums stay in four registers
/// through the whole depth, so six rows take 24 of the 32, and each step
/// loads the panel's four vectors once for all of them.
#[allow(clippy::too_many_arguments)]
unsafe fn gemm(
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
    let at = (a, a_stride, (panel, step), depth, c, c_stride, cols);
    // SAFETY: forwarded contract, for as many rows as the call has.
    unsafe {
        match rows {
            6 => gemm_rows::<6>(at),
            5 => gemm_rows::<5>(at),
            4 => gemm_rows::<4>(at),
            3 => gemm_rows::<3>(at),
            2 => gemm_rows::<2>(at),
            _ => gemm_rows::<1>(at),
        }
    }
}

/// What [`gemm`] hands on: the operands without the number of rows.
type GemmAt = (
    *const f32,
    usize,
    (*const f32, usize),
    usize,
    *mut f32,
    usize,
    usize,
);

/// [`gemm`] for `R` rows.
///
/// Four steps of a row of `a` are loaded together, and each product takes its lane
/// of them. Loading a float into every lane takes a turn of the units that multiply,
/// so that way was a quarter slower. With six rows this needs 31 registers.
#[inline(always)]
unsafe fn gemm_rows<const R: usize>(at: GemmAt) {
    let (a, a_stride, (panel, step), depth, c, c_stride, cols) = at;
    // SAFETY: the caller guarantees `R` rows of `a` and `c` and a panel of
    // `depth` steps of 16 floats, `step` apart.
    unsafe {
        let mut sums = [[vdupq_n_f32(0.0); 4]; R];
        let whole = depth / 4 * 4;
        for k in (0..whole).step_by(4) {
            let rows: [float32x4_t; R] =
                std::array::from_fn(|i| vld1q_f32(a.add(i * a_stride + k)));
            gemm_step::<R, 0>(&mut sums, &rows, panel.add(k * step));
            gemm_step::<R, 1>(&mut sums, &rows, panel.add((k + 1) * step));
            gemm_step::<R, 2>(&mut sums, &rows, panel.add((k + 2) * step));
            gemm_step::<R, 3>(&mut sums, &rows, panel.add((k + 3) * step));
        }
        for k in whole..depth {
            let rows: [float32x4_t; R] =
                std::array::from_fn(|i| vld1q_dup_f32(a.add(i * a_stride + k)));
            gemm_step::<R, 0>(&mut sums, &rows, panel.add(k * step));
        }
        for (i, sums) in sums.iter().enumerate() {
            let out = c.add(i * c_stride);
            let mut lanes = [0.0f32; 16];
            for (q, sum) in sums.iter().enumerate() {
                vst1q_f32(lanes.as_mut_ptr().add(4 * q), *sum);
            }
            for (j, lane) in lanes.iter().enumerate().take(cols) {
                *out.add(j) += lane;
            }
        }
    }
}

/// Adds the products of one step of the panel with lane `LANE` of each of the rows.
#[inline(always)]
unsafe fn gemm_step<const R: usize, const LANE: i32>(
    sums: &mut [[float32x4_t; 4]; R],
    rows: &[float32x4_t; R],
    step: *const f32,
) {
    // SAFETY: the caller guarantees 16 floats at `step`.
    unsafe {
        for q in 0..4 {
            let weights = vld1q_f32(step.add(4 * q));
            for (sums, &row) in sums.iter_mut().zip(rows) {
                sums[q] = vfmaq_laneq_f32::<LANE>(sums[q], weights, row);
            }
        }
    }
}

/// See [`Kernels::to_panel`]. Four rows at a time are turned in squares of
/// four floats.
unsafe fn to_panel(rows: *const f32, stride: usize, depth: usize, panel: *mut f32) {
    let whole = depth / 4 * 4;
    // SAFETY: the caller guarantees 16 rows of `depth` floats, `stride`
    // apart, and a panel of `depth` steps of 16 floats.
    unsafe {
        for four in (0..16).step_by(4) {
            let (rows, panel) = (rows.add(four * stride), panel.add(four));
            for k in (0..whole).step_by(4) {
                let row = |r: usize| vld1q_f32(rows.add(r * stride + k));
                let (a, b, c, d) = (row(0), row(1), row(2), row(3));
                // Pairs of floats of two rows, then pairs of those pairs.
                let pairs = |a, b| {
                    let (even, odd) = (vtrn1q_f32(a, b), vtrn2q_f32(a, b));
                    (vreinterpretq_f64_f32(even), vreinterpretq_f64_f32(odd))
                };
                let ((ab, ab2), (cd, cd2)) = (pairs(a, b), pairs(c, d));
                let steps = [
                    vtrn1q_f64(ab, cd),
                    vtrn1q_f64(ab2, cd2),
                    vtrn2q_f64(ab, cd),
                    vtrn2q_f64(ab2, cd2),
                ];
                for (j, step) in steps.into_iter().enumerate() {
                    vst1q_f32(panel.add((k + j) * 16), vreinterpretq_f32_f64(step));
                }
            }
        }
        for k in whole..depth {
            for lane in 0..16 {
                *panel.add(k * 16 + lane) = *rows.add(lane * stride + k);
            }
        }
    }
}

/// See [`Kernels::quantize`]. Gives exactly what the portable version
/// gives, which a test holds it to.
///
/// The largest magnitude is taken lane by lane, a lane changing only for a
/// larger value, so a value that is not a number never counts, as in the
/// portable loop. `fcvtns` rounds to the nearest integer with ties to even,
/// as the portable rounding trick does, and gives 0 for a value that is not
/// a number, as the portable cast does. The narrowing keeps the low bits,
/// as the portable cast to a byte does, for the scales whose inverse
/// overflows.
unsafe fn quantize(
    x: *const f32,
    n: usize,
    group: usize,
    q: *mut i8,
    scale: *mut f32,
    sums: *mut i16,
    wsum: *mut f32,
) {
    // SAFETY: the caller guarantees the buffer sizes documented on
    // `Kernels::quantize`, and that `group` is a multiple of 16.
    unsafe {
        for g in 0..n / group {
            let values = x.add(g * group);
            let out = q.add(g * group);
            let run_sums = sums.add(g * group / 16);
            let mut largest = [vdupq_n_f32(0.0); 4];
            for run in 0..group / 16 {
                for (k, largest) in largest.iter_mut().enumerate() {
                    let magnitude = vabsq_f32(vld1q_f32(values.add(run * 16 + k * 4)));
                    *largest = vbslq_f32(vcgtq_f32(magnitude, *largest), magnitude, *largest);
                }
            }
            let largest = vmaxq_f32(
                vmaxq_f32(largest[0], largest[1]),
                vmaxq_f32(largest[2], largest[3]),
            );
            let max = vmaxvq_f32(largest);
            if max == 0.0 {
                std::ptr::write_bytes(out, 0, group);
                std::ptr::write_bytes(run_sums, 0, group / 16);
                *scale.add(g) = 0.0;
                *wsum.add(g) = 0.0;
                continue;
            }
            let inverse = 127.0 / max;
            let mut total = 0i32;
            for run in 0..group / 16 {
                let at = values.add(run * 16);
                let ints = [0, 1, 2, 3]
                    .map(|k| vcvtnq_s32_f32(vmulq_n_f32(vld1q_f32(at.add(k * 4)), inverse)));
                let low = vmovn_high_s32(vmovn_s32(ints[0]), ints[1]);
                let high = vmovn_high_s32(vmovn_s32(ints[2]), ints[3]);
                let bytes = vmovn_high_s16(vmovn_s16(low), high);
                vst1q_s8(out.add(run * 16), bytes);
                let partial = vaddlvq_s8(bytes);
                *run_sums.add(run) = partial;
                total += i32::from(partial);
            }
            *scale.add(g) = max / 127.0;
            *wsum.add(g) = *scale.add(g) * total as f32;
        }
    }
}

// ---------------------------------------------------------------------------
// Float weight rows
// ---------------------------------------------------------------------------

/// How the floats of a row are stored, for the kernels below.
const F32: u8 = 0;
const F16: u8 = 1;
const BF16: u8 = 2;
const F8: u8 = 3;

/// Elements `i..i + 4` of a row of floats, as 32-bit ones.
#[inline(always)]
unsafe fn four<const KIND: u8>(row: *const u8, i: usize) -> float32x4_t {
    // SAFETY: the caller guarantees that the row holds the four.
    unsafe {
        match KIND {
            F32 => vld1q_f32(row.add(i * 4) as *const f32),
            F16 => halves(row.add(i * 2)),
            // A brain float is the top 16 bits of an f32.
            BF16 => {
                let shorts = vld1_u16(row.add(i * 2) as *const u16);
                vreinterpretq_f32_u32(vshlq_n_u32::<16>(vmovl_u16(shorts)))
            }
            _ => {
                let bytes = vdup_n_u32((row.add(i) as *const u32).read_unaligned());
                four_small(vreinterpret_u8_u32(bytes))
            }
        }
    }
}

/// The first four of `bytes`, 8-bit floats, as 32-bit ones, for every byte that
/// is a number. The exponent moves up by 120, the difference of the two biases.
/// An exponent of zero stands for the same power of two as one of 1, without
/// the leading one of the mantissa, which is taken off again.
#[inline(always)]
unsafe fn four_small(bytes: uint8x8_t) -> float32x4_t {
    // SAFETY: NEON is part of every ARM CPU that this table is for.
    unsafe {
        let bytes = vmovl_u16(vget_low_u16(vmovl_u8(bytes)));
        let magnitude = vandq_u32(bytes, vdupq_n_u32(0x7f));
        let bits = vshlq_n_u32::<20>(magnitude);
        let normal = vreinterpretq_f32_u32(vaddq_u32(bits, vdupq_n_u32(120 << 23)));
        let next = vreinterpretq_f32_u32(vaddq_u32(bits, vdupq_n_u32(121 << 23)));
        let small = vsubq_f32(next, vdupq_n_f32(1.0 / 64.0));
        let is_small = vcltq_u32(magnitude, vdupq_n_u32(8));
        let value = vreinterpretq_u32_f32(vbslq_f32(is_small, small, normal));
        let sign = vshlq_n_u32::<24>(vbicq_u32(bytes, vdupq_n_u32(0x7f)));
        vreinterpretq_f32_u32(vorrq_u32(value, sign))
    }
}

/// Element `i` of a row of floats.
#[inline(always)]
unsafe fn one<const KIND: u8>(row: *const u8, i: usize) -> f32 {
    // SAFETY: the caller guarantees that the row holds it.
    unsafe {
        match KIND {
            F32 => (row.add(i * 4) as *const f32).read_unaligned(),
            F16 => half(row.add(i * 2)),
            BF16 => {
                let short = (row.add(i * 2) as *const u16).read_unaligned();
                bf16_to_f32(u16::from_le(short))
            }
            _ => E4M3[usize::from(*row.add(i))],
        }
    }
}

/// See [`MulFloats`](super::MulFloats).
///
/// Each output has one sum of four lanes, so what it is does not depend on
/// the others. A sum alone would wait for the one before it: a multiply-add
/// takes four cycles on a Cortex-A76, and two can start in each. So several
/// outputs are made side by side, the vectors in groups of up to four. The
/// group stays in the nearest cache while every row meets it.
unsafe fn mul_floats<const KIND: u8>(
    a: FloatRows,
    x: Vectors,
    n: usize,
    out: *mut f32,
    out_stride: usize,
) {
    let mut v = 0;
    while v < x.count {
        let group = (x.count - v).min(4);
        // SAFETY: the vectors and the outputs from `v` on are the caller's.
        unsafe {
            let x = (x.data.add(v * x.stride), x.stride);
            let out = (out.add(v * out_stride), out_stride);
            match group {
                4 => mul_group::<KIND, 4, 4>(a, x, n, out),
                3 => mul_group::<KIND, 4, 3>(a, x, n, out),
                2 => mul_group::<KIND, 4, 2>(a, x, n, out),
                _ => mul_group::<KIND, 2, 1>(a, x, n, out),
            }
        }
        v += group;
    }
}

/// Every row with a group of `V` vectors, `R` rows at a time. `x` and `out`
/// come with their strides.
#[inline(always)]
unsafe fn mul_group<const KIND: u8, const R: usize, const V: usize>(
    a: FloatRows,
    x: (*const f32, usize),
    n: usize,
    (out, out_stride): (*mut f32, usize),
) {
    let mut r = 0;
    // SAFETY: rows below `a.count` and their outputs are the caller's.
    unsafe {
        while r + R <= a.count {
            let rows = (a.data.add(r * a.stride), a.stride);
            mul_block::<KIND, R, V>(rows, x, n, (out.add(r), out_stride));
            r += R;
        }
        while r < a.count {
            let rows = (a.data.add(r * a.stride), a.stride);
            mul_block::<KIND, 1, V>(rows, x, n, (out.add(r), out_stride));
            r += 1;
        }
    }
}

/// `R` rows with `V` vectors: a sum of four lanes for each pair.
#[inline(always)]
unsafe fn mul_block<const KIND: u8, const R: usize, const V: usize>(
    (a, a_stride): (*const u8, usize),
    (x, x_stride): (*const f32, usize),
    n: usize,
    (out, out_stride): (*mut f32, usize),
) {
    // SAFETY: the caller guarantees `R` rows and `V` vectors of `n` elements
    // and an output for each pair.
    unsafe {
        let mut sums = [[vdupq_n_f32(0.0); R]; V];
        let mut i = 0;
        while i + 4 <= n {
            let mut rows = [vdupq_n_f32(0.0); R];
            for (r, row) in rows.iter_mut().enumerate() {
                *row = four::<KIND>(a.add(r * a_stride), i);
            }
            for (v, sums) in sums.iter_mut().enumerate() {
                let value = vld1q_f32(x.add(v * x_stride + i));
                for (sum, row) in sums.iter_mut().zip(rows) {
                    *sum = vfmaq_f32(*sum, row, value);
                }
            }
            i += 4;
        }
        for (v, sums) in sums.iter().enumerate() {
            for (r, &sum) in sums.iter().enumerate() {
                let mut sum = vaddvq_f32(sum);
                for t in i..n {
                    sum += one::<KIND>(a.add(r * a_stride), t) * *x.add(v * x_stride + t);
                }
                *out.add(v * out_stride + r) += sum;
            }
        }
    }
}

/// See [`Widen`](super::Widen).
unsafe fn widen<const KIND: u8>(row: *const u8, out: *mut f32, n: usize) {
    // SAFETY: the caller guarantees `n` elements in the row and room for as
    // many at `out`.
    unsafe {
        let mut i = 0;
        while i + 4 <= n {
            vst1q_f32(out.add(i), four::<KIND>(row, i));
            i += 4;
        }
        while i < n {
            *out.add(i) = one::<KIND>(row, i);
            i += 1;
        }
    }
}

// ---------------------------------------------------------------------------
// The byte multiply
// ---------------------------------------------------------------------------

/// Adds the 16 products of two byte registers into four 32-bit lanes.
trait ByteDot {
    /// Adds all 16 products to `sum`. Which lane a product lands in is not
    /// defined, only the total over the four lanes.
    unsafe fn add_products(sum: int32x4_t, weights: int8x16_t, acts: int8x16_t) -> int32x4_t;

    /// Adds the products of bytes `4 * l..4 * l + 4` to lane `l` of `sum`.
    unsafe fn add_lanes(sum: int32x4_t, weights: int8x16_t, acts: int8x16_t) -> int32x4_t;
}

/// Widening multiplies to 16 bits, then pairwise adds to 32 bits.
struct Widening;

/// The `sdot` instruction.
struct Sdot;

impl ByteDot for Widening {
    #[inline(always)]
    unsafe fn add_products(sum: int32x4_t, weights: int8x16_t, acts: int8x16_t) -> int32x4_t {
        // SAFETY: NEON is part of the AArch64 baseline.
        unsafe {
            let low = vmull_s8(vget_low_s8(weights), vget_low_s8(acts));
            let high = vmull_high_s8(weights, acts);
            vpadalq_s16(vpadalq_s16(sum, low), high)
        }
    }

    #[inline(always)]
    unsafe fn add_lanes(sum: int32x4_t, weights: int8x16_t, acts: int8x16_t) -> int32x4_t {
        // SAFETY: NEON is part of the AArch64 baseline.
        unsafe {
            let low = vpaddlq_s16(vmull_s8(vget_low_s8(weights), vget_low_s8(acts)));
            let high = vpaddlq_s16(vmull_high_s8(weights, acts));
            // Each half holds two pair sums per lane. Adding neighbors
            // leaves one sum per lane, in order.
            vaddq_s32(sum, vpaddq_s32(low, high))
        }
    }
}

impl ByteDot for Sdot {
    #[inline(always)]
    unsafe fn add_products(sum: int32x4_t, weights: int8x16_t, acts: int8x16_t) -> int32x4_t {
        // SAFETY: only instantiated inside functions that enable `dotprod`,
        // which are only selected when the CPU reports the extension.
        unsafe { sdot(sum, weights, acts) }
    }

    #[inline(always)]
    unsafe fn add_lanes(sum: int32x4_t, weights: int8x16_t, acts: int8x16_t) -> int32x4_t {
        // SAFETY: as above. The instruction already works lane by lane.
        unsafe { sdot(sum, weights, acts) }
    }
}

/// The `sdot` instruction: multiplies 16 pairs of signed bytes and adds each
/// group of four products to one 32-bit lane of `sum`.
///
/// Written in assembly because the intrinsic for it is newer than the
/// oldest compiler this crate supports.
#[inline]
#[target_feature(enable = "dotprod")]
unsafe fn sdot(mut sum: int32x4_t, weights: int8x16_t, acts: int8x16_t) -> int32x4_t {
    // SAFETY: the instruction only touches the three registers it is given,
    // and this function enables the extension it belongs to.
    unsafe {
        asm!(
            "sdot {sum:v}.4s, {weights:v}.16b, {acts:v}.16b",
            sum = inout(vreg) sum,
            weights = in(vreg) weights,
            acts = in(vreg) acts,
            options(pure, nomem, nostack, preserves_flags),
        );
    }
    sum
}

/// A register of zeros, for a sum of products to start from.
///
/// `movi` would take a slot on the vector pipes, which the dot products
/// keep busy: on a Cortex-A76 the four per step of the tile kernel cost 4
/// percent of its time in a test of the bare loop. `fmov` from the integer
/// side's zero register cost nothing measurable there. Not marked pure, so
/// that the compiler gives every sum its own register instead of copying
/// one, which would take a vector slot again. That also keeps the compiler
/// from moving it, and in the row kernels and the tile kernel for 16-column
/// scales it cost more than it saved, so only the paired tile loops use
/// it.
#[inline(always)]
unsafe fn zeros() -> int32x4_t {
    let value: int32x4_t;
    // SAFETY: the instruction writes only the register it is given.
    unsafe {
        asm!(
            "fmov {value:d}, xzr",
            value = out(vreg) value,
            options(nomem, nostack, preserves_flags)
        );
    }
    value
}

/// The `sdot` instruction by element: multiplies the 16 bytes of `weights`
/// with the four bytes in lane `LANE` of `acts`, repeated, and adds each
/// group of four products to one 32-bit lane of `sum`. With a tile step of
/// 4 columns of 4 rows in `weights` and a vector's 16 activations in
/// `acts`, it is that step for the columns the lane holds.
///
/// Written in assembly because the intrinsic for it is newer than the
/// oldest compiler this crate supports.
#[inline]
#[target_feature(enable = "dotprod")]
unsafe fn sdot_lane<const LANE: i32>(
    mut sum: int32x4_t,
    weights: int8x16_t,
    acts: int8x16_t,
) -> int32x4_t {
    // SAFETY: the instruction only touches the three registers it is given,
    // and this function enables the extension it belongs to.
    unsafe {
        asm!(
            "sdot {sum:v}.4s, {weights:v}.16b, {acts:v}.4b[{lane}]",
            sum = inout(vreg) sum,
            weights = in(vreg) weights,
            acts = in(vreg) acts,
            lane = const LANE,
            options(pure, nomem, nostack, preserves_flags),
        );
    }
    sum
}

/// See [`TileDot`], for tiles of 4 rows.
///
/// A step loads 4 columns of all 4 rows, 16 bytes, and multiplies them with
/// the same 4 activation bytes repeated in every lane, which leaves one
/// partial sum per row. Four steps make a sub-block of 16 columns. Its sums
/// are converted to floats once and scaled with one scale per row.
#[inline(always)]
unsafe fn tile_rows<D: ByteDot>(
    tile: &Tile,
    act: ActRef,
    sums: *const f32,
    group: usize,
    out: *mut f32,
) {
    debug_assert_eq!(tile.height, 4);
    debug_assert!(group == 32 || group == 256);
    // SAFETY: forwarded contract.
    unsafe {
        match (tile.pairs, group == 32, tile.has_offset) {
            (true, true, false) => tile_pairs::<D, 1, false>(tile, act, sums, out),
            (true, true, true) => tile_pairs::<D, 1, true>(tile, act, sums, out),
            (true, false, false) => tile_pairs::<D, 8, false>(tile, act, sums, out),
            (true, false, true) => tile_pairs::<D, 8, true>(tile, act, sums, out),
            (false, _, false) => tile_subs::<D, false>(tile, act, sums, group, out),
            (false, _, true) => tile_subs::<D, true>(tile, act, sums, group, out),
        }
    }
}

/// [`tile_rows`] for tiles whose sub-blocks share their scales and offsets
/// in pairs: 32 columns are summed as integers and scaled once. A group of
/// activations holds `PAIRS` pairs. [`tile_pairs4`] does the same, in the
/// same order.
///
/// Where a group is one pair, the two scales are multiplied before the sums
/// are known, so that the next operation is the last. A Cortex-A76 looks
/// ahead 128 instructions, about one pair of four vectors, and waiting for
/// one more operation there cost 7 percent. A longer group gathers its pairs
/// first, which saves the product of the scales.
#[inline(always)]
unsafe fn tile_pairs<D: ByteDot, const PAIRS: usize, const OFFSETS: bool>(
    tile: &Tile,
    act: ActRef,
    sums: *const f32,
    out: *mut f32,
) {
    let (q, scale, offset) = (tile.q.as_ptr(), tile.scale.as_ptr(), tile.offset.as_ptr());
    // SAFETY: the tile holds `cols * 4` weights and `cols / 16 * 4` scales
    // and offsets. The caller guarantees activations for `cols` elements,
    // their sums when the tile has offsets, and room for 4 outputs. Every
    // index below stays inside those sizes.
    unsafe {
        let mut total = vdupq_n_f32(0.0);
        for g in 0..tile.cols / (PAIRS * 32) {
            let mut partial = vdupq_n_f32(0.0);
            for pair in g * PAIRS..(g + 1) * PAIRS {
                let mut integers = zeros();
                for step in pair * 8..pair * 8 + 8 {
                    let weights = vld1q_s8(q.add(step * 16));
                    let four = (act.q.add(step * 4) as *const u32).read_unaligned();
                    let acts = vreinterpretq_s8_u32(vdupq_n_u32(four));
                    integers = D::add_lanes(integers, weights, acts);
                }
                let floats = vcvtq_f32_s32(integers);
                let scales = vld1q_f32(scale.add(pair * 8));
                let act_scale = *act.scale.add(g);
                if PAIRS == 1 {
                    total = vfmaq_f32(total, floats, vmulq_n_f32(scales, act_scale));
                } else {
                    partial = vfmaq_f32(partial, floats, scales);
                }
                if OFFSETS {
                    let offsets = vld1q_f32(offset.add(pair * 8));
                    let sum = *sums.add(pair);
                    if PAIRS == 1 {
                        total = vfmaq_n_f32(total, offsets, sum * act_scale);
                    } else {
                        partial = vfmaq_n_f32(partial, offsets, sum);
                    }
                }
            }
            if PAIRS > 1 {
                total = vfmaq_n_f32(total, partial, *act.scale.add(g));
            }
        }
        vst1q_f32(out, total);
    }
}

/// [`tile_rows`] for tiles with scales of their own for every 16 columns.
#[inline(always)]
unsafe fn tile_subs<D: ByteDot, const OFFSETS: bool>(
    tile: &Tile,
    act: ActRef,
    sums: *const f32,
    group: usize,
    out: *mut f32,
) {
    let (q, scale, offset) = (tile.q.as_ptr(), tile.scale.as_ptr(), tile.offset.as_ptr());
    // SAFETY: as in `tile_pairs`.
    unsafe {
        let mut total = vdupq_n_f32(0.0);
        let mut sub = 0;
        for g in 0..tile.cols / group {
            // Two sub-blocks at a time, each with its own accumulator, so
            // that neither waits for the addition of the other. A group of
            // activations always holds an even number of sub-blocks.
            let mut halves = [vdupq_n_f32(0.0); 2];
            for _ in 0..group / 32 {
                for half in &mut halves {
                    *half = sub_block::<D>(*half, q, scale, act, sub);
                    if OFFSETS {
                        *half = shifted(*half, offset, sums, sub);
                    }
                    sub += 1;
                }
            }
            let partial = vaddq_f32(halves[0], halves[1]);
            total = vfmaq_n_f32(total, partial, *act.scale.add(g));
        }
        vst1q_f32(out, total);
    }
}

/// The offset term of sub-block `sub`, added to `acc`.
#[inline(always)]
unsafe fn shifted(
    acc: float32x4_t,
    offset: *const f32,
    sums: *const f32,
    sub: usize,
) -> float32x4_t {
    // SAFETY: the caller guarantees the offsets and the sums cover it.
    unsafe { vfmaq_n_f32(acc, vld1q_f32(offset.add(sub * 4)), *sums.add(sub)) }
}

/// See [`TileDot4`], for tiles of 4 rows and CPUs with the dot product
/// extension.
///
/// The one-vector kernel repeats 4 activation bytes in every lane of a
/// register for each step, so a weight load serves one vector, and every
/// `sdot` waits on a load and a broadcast. Here a load of 16 activations
/// serves the 4 steps of a sub-block through `sdot` by element, and each
/// step's weights serve all four vectors. The sums are scaled and added in
/// the same order as in [`tile_rows`], so each vector's results are exactly
/// that kernel's.
#[target_feature(enable = "dotprod")]
unsafe fn tile_dot4_sdot(
    tile: &Tile,
    acts: &[ActRef; 4],
    sums: &[*const f32; 4],
    group: usize,
    out: *mut f32,
) {
    debug_assert_eq!(tile.height, 4);
    debug_assert!(group == 32 || group == 256);
    // SAFETY: forwarded contract.
    unsafe {
        match (tile.pairs, group == 32, tile.has_offset) {
            (true, true, false) => tile_pairs4::<1, false>(tile, acts, sums, out),
            (true, true, true) => tile_pairs4::<1, true>(tile, acts, sums, out),
            (true, false, false) => tile_pairs4::<8, false>(tile, acts, sums, out),
            (true, false, true) => tile_pairs4::<8, true>(tile, acts, sums, out),
            (false, _, false) => tile_subs4::<false>(tile, acts, sums, group, out),
            (false, _, true) => tile_subs4::<true>(tile, acts, sums, group, out),
        }
    }
}

/// [`tile_pairs`] for four vectors. A pair takes two operations per vector
/// besides its eight `sdot`s, or three with offsets, where scaling every 16
/// columns would take twice that.
#[inline(always)]
unsafe fn tile_pairs4<const PAIRS: usize, const OFFSETS: bool>(
    tile: &Tile,
    acts: &[ActRef; 4],
    sums: &[*const f32; 4],
    out: *mut f32,
) {
    let (q, scale, offset) = (tile.q.as_ptr(), tile.scale.as_ptr(), tile.offset.as_ptr());
    // SAFETY: as in `tile_pairs`, for each of the four vectors, and `out`
    // has room for 4 outputs per vector.
    unsafe {
        let mut total = [vdupq_n_f32(0.0); 4];
        for g in 0..tile.cols / (PAIRS * 32) {
            let mut partial = [vdupq_n_f32(0.0); 4];
            for pair in g * PAIRS..(g + 1) * PAIRS {
                let integers = pair_sums4(q, acts, pair);
                let scales = vld1q_f32(scale.add(pair * 8));
                for vector in 0..4 {
                    let act_scale = *acts[vector].scale.add(g);
                    let floats = vcvtq_f32_s32(integers[vector]);
                    if PAIRS == 1 {
                        let scales = vmulq_n_f32(scales, act_scale);
                        total[vector] = vfmaq_f32(total[vector], floats, scales);
                    } else {
                        partial[vector] = vfmaq_f32(partial[vector], floats, scales);
                    }
                }
                if OFFSETS {
                    let offsets = vld1q_f32(offset.add(pair * 8));
                    for vector in 0..4 {
                        let sum = *sums[vector].add(pair);
                        if PAIRS == 1 {
                            let sum = sum * *acts[vector].scale.add(g);
                            total[vector] = vfmaq_n_f32(total[vector], offsets, sum);
                        } else {
                            partial[vector] = vfmaq_n_f32(partial[vector], offsets, sum);
                        }
                    }
                }
            }
            if PAIRS > 1 {
                for vector in 0..4 {
                    let act_scale = *acts[vector].scale.add(g);
                    total[vector] = vfmaq_n_f32(total[vector], partial[vector], act_scale);
                }
            }
        }
        for (vector, total) in total.into_iter().enumerate() {
            vst1q_f32(out.add(4 * vector), total);
        }
    }
}

/// [`tile_subs`] for four vectors.
#[inline(always)]
unsafe fn tile_subs4<const OFFSETS: bool>(
    tile: &Tile,
    acts: &[ActRef; 4],
    sums: &[*const f32; 4],
    group: usize,
    out: *mut f32,
) {
    let (q, scale, offset) = (tile.q.as_ptr(), tile.scale.as_ptr(), tile.offset.as_ptr());
    // SAFETY: as in `tile_pairs4`.
    unsafe {
        let mut total = [vdupq_n_f32(0.0); 4];
        let mut sub = 0;
        for g in 0..tile.cols / group {
            let mut even = [vdupq_n_f32(0.0); 4];
            let mut odd = [vdupq_n_f32(0.0); 4];
            for _ in 0..group / 32 {
                sub_block_pair4(&mut even, &mut odd, q, scale, acts, sub);
                if OFFSETS {
                    for vector in 0..4 {
                        even[vector] = shifted(even[vector], offset, sums[vector], sub);
                        odd[vector] = shifted(odd[vector], offset, sums[vector], sub + 1);
                    }
                }
                sub += 2;
            }
            for vector in 0..4 {
                let partial = vaddq_f32(even[vector], odd[vector]);
                total[vector] = vfmaq_n_f32(total[vector], partial, *acts[vector].scale.add(g));
            }
        }
        for (vector, total) in total.into_iter().enumerate() {
            vst1q_f32(out.add(4 * vector), total);
        }
    }
}

/// The 16 activations of sub-block `sub` for each of four vectors.
///
/// Written out on purpose. As a closure given to an array's `map`, called
/// for two sub-blocks, it became a function of its own in release builds,
/// which inline less. The call in the innermost loop, and the registers
/// saved around it, made prompts 2.3 times slower.
#[inline(always)]
unsafe fn four_acts(acts: &[ActRef; 4], sub: usize) -> [int8x16_t; 4] {
    // SAFETY: the caller guarantees every vector covers the sub-block.
    unsafe {
        let at = sub * 16;
        [
            vld1q_s8(acts[0].q.add(at)),
            vld1q_s8(acts[1].q.add(at)),
            vld1q_s8(acts[2].q.add(at)),
            vld1q_s8(acts[3].q.add(at)),
        ]
    }
}

/// The integer sums of 32 columns, sub-blocks `2 * pair` and the next, for
/// each row and each of four vectors.
///
/// Each vector's sum is one chain of eight `sdot`s. On a Cortex-A76 the
/// accumulator is forwarded, so a dependent `sdot` starts the cycle after
/// the one before, and four chains keep both pipes busy. Two chains per
/// vector, added at the end, measured slower.
#[inline(always)]
unsafe fn pair_sums4(q: *const i8, acts: &[ActRef; 4], pair: usize) -> [int32x4_t; 4] {
    // SAFETY: the caller guarantees the tile and every vector's activations
    // cover the pair, and that the CPU has the dot product extension.
    unsafe {
        let sub = pair * 2;
        let (first, second) = (four_acts(acts, sub), four_acts(acts, sub + 1));
        let mut sums = [zeros(), zeros(), zeros(), zeros()];
        // One step of one sub-block for every vector. The lane is a constant
        // of the instruction, so the steps are written out.
        macro_rules! step {
            ($half:literal, $values:ident, $k:literal) => {
                let weights = vld1q_s8(q.add(((sub + $half) * 4 + $k) * 16));
                for vector in 0..4 {
                    sums[vector] = sdot_lane::<$k>(sums[vector], weights, $values[vector]);
                }
            };
        }
        step!(0, first, 0);
        step!(0, first, 1);
        step!(0, first, 2);
        step!(0, first, 3);
        step!(1, second, 0);
        step!(1, second, 1);
        step!(1, second, 2);
        step!(1, second, 3);
        sums
    }
}

/// Two sub-blocks for four vectors: the sums of 32 columns for each row and
/// vector, scaled and added, the even sub-block's to `even` and the odd
/// one's to `odd`, as [`sub_block`] adds them. Each sub-block has its own
/// scales, so each vector keeps one sum per sub-block.
#[inline(always)]
unsafe fn sub_block_pair4(
    even: &mut [float32x4_t; 4],
    odd: &mut [float32x4_t; 4],
    q: *const i8,
    scale: *const f32,
    acts: &[ActRef; 4],
    sub: usize,
) {
    // SAFETY: the caller guarantees the tile and every vector's activations
    // cover sub-blocks `sub` and `sub + 1`, and that the CPU has the dot
    // product extension.
    unsafe {
        let (first, second) = (four_acts(acts, sub), four_acts(acts, sub + 1));
        let mut sums = [[vdupq_n_s32(0); 2]; 4];
        // One step of both sub-blocks for every vector: eight independent
        // chains. The lane is a constant of the instruction, so the four
        // steps are written out.
        macro_rules! step {
            ($k:literal) => {
                let low = vld1q_s8(q.add((sub * 4 + $k) * 16));
                let high = vld1q_s8(q.add(((sub + 1) * 4 + $k) * 16));
                for vector in 0..4 {
                    sums[vector][0] = sdot_lane::<$k>(sums[vector][0], low, first[vector]);
                    sums[vector][1] = sdot_lane::<$k>(sums[vector][1], high, second[vector]);
                }
            };
        }
        step!(0);
        step!(1);
        step!(2);
        step!(3);
        let (low, high) = (
            vld1q_f32(scale.add(sub * 4)),
            vld1q_f32(scale.add((sub + 1) * 4)),
        );
        for vector in 0..4 {
            even[vector] = vfmaq_f32(even[vector], vcvtq_f32_s32(sums[vector][0]), low);
            odd[vector] = vfmaq_f32(odd[vector], vcvtq_f32_s32(sums[vector][1]), high);
        }
    }
}

/// One sub-block of a tile: the sums of 16 columns for each of the 4 rows,
/// scaled and added to `acc`.
#[inline(always)]
unsafe fn sub_block<D: ByteDot>(
    acc: float32x4_t,
    q: *const i8,
    scale: *const f32,
    act: ActRef,
    sub: usize,
) -> float32x4_t {
    // SAFETY: the caller guarantees the tile and the activations cover
    // sub-block `sub`.
    unsafe {
        let mut sums = vdupq_n_s32(0);
        for step in sub * 4..sub * 4 + 4 {
            let weights = vld1q_s8(q.add(step * 16));
            let four = (act.q.add(step * 4) as *const u32).read_unaligned();
            let acts = vreinterpretq_s8_u32(vdupq_n_u32(four));
            sums = D::add_lanes(sums, weights, acts);
        }
        vfmaq_f32(acc, vcvtq_f32_s32(sums), vld1q_f32(scale.add(sub * 4)))
    }
}

/// [`tile_rows`] for every CPU.
unsafe fn tile_dot(tile: &Tile, act: ActRef, sums: *const f32, group: usize, out: *mut f32) {
    // SAFETY: forwarded contract.
    unsafe { tile_rows::<Widening>(tile, act, sums, group, out) }
}

/// [`tile_rows`] for CPUs with the dot product extension.
#[target_feature(enable = "dotprod")]
unsafe fn tile_dot_sdot(tile: &Tile, act: ActRef, sums: *const f32, group: usize, out: *mut f32) {
    // SAFETY: forwarded contract.
    unsafe { tile_rows::<Sdot>(tile, act, sums, group, out) }
}

/// Reads an unaligned little-endian u32 at `p`.
#[inline(always)]
unsafe fn word(p: *const u8) -> u32 {
    // SAFETY: the caller guarantees four readable bytes at `p`.
    unsafe { u32::from_le((p as *const u32).read_unaligned()) }
}

// ---------------------------------------------------------------------------
// Formats with 32-weight blocks
// ---------------------------------------------------------------------------

/// One unpacked block of 32 weights: `weight[i] = scale * w[i] + offset`.
struct Block {
    /// Weights 0..16.
    low: int8x16_t,
    /// Weights 16..32.
    high: int8x16_t,
    scale: f32,
    offset: f32,
}

/// A format with 32-weight blocks.
trait Block32 {
    /// Bytes in one block.
    const BYTES: usize;
    /// True when blocks carry an offset. The others skip that term. Every
    /// such format stores it as a half-precision float after the scale.
    const HAS_OFFSET: bool;
    /// The bias every weight is stored with, which [`Block32::load_raw`]
    /// leaves in. Zero for the formats stored without one.
    const BIAS: i8 = 0;
    /// True when the block starts with its scale as a half-precision float.
    const HALF_SCALE: bool = true;
    /// Unpacks the block at `p`, with the bias left in the weights.
    unsafe fn load_raw(p: *const u8) -> Block;
    /// Unpacks the block at `p`, with the bias removed.
    #[inline(always)]
    unsafe fn load(p: *const u8) -> Block {
        // SAFETY: forwarded contract. NEON is always present on AArch64.
        unsafe {
            let block = Self::load_raw(p);
            if Self::BIAS == 0 {
                return block;
            }
            let bias = vdupq_n_s8(Self::BIAS);
            Block {
                low: vsubq_s8(block.low, bias),
                high: vsubq_s8(block.high, bias),
                ..block
            }
        }
    }
}

/// Splits 16 bytes at `p` into their low and high nibbles.
#[inline(always)]
unsafe fn nibbles(p: *const u8) -> (uint8x16_t, uint8x16_t) {
    // SAFETY: the caller guarantees 16 readable bytes at `p`.
    unsafe {
        let bytes = vld1q_u8(p);
        (vandq_u8(bytes, vdupq_n_u8(0x0f)), vshrq_n_u8::<4>(bytes))
    }
}

/// Selects one bit per byte: bit `i % 8` in byte `i`.
static BIT_IN_BYTE: [u8; 16] = [1, 2, 4, 8, 16, 32, 64, 128, 1, 2, 4, 8, 16, 32, 64, 128];

/// Expands the 16 bits at `p` into 16 bytes: 0x10 where the bit is set.
/// These are the fifth bits of the 5-bit formats.
#[inline(always)]
unsafe fn fifth_bits(p: *const u8) -> uint8x16_t {
    // SAFETY: the caller guarantees two readable bytes at `p`.
    unsafe {
        let spread = vcombine_u8(vdup_n_u8(*p), vdup_n_u8(*p.add(1)));
        let is_set = vtstq_u8(spread, vld1q_u8(BIT_IN_BYTE.as_ptr()));
        vandq_u8(is_set, vdupq_n_u8(0x10))
    }
}

struct Q4_0;
struct Q4_1;
struct Q5_0;
struct Q5_1;
struct Q8_0;
struct Iq4Nl;
struct Mxfp4;

/// Looks 16 four-bit indices up in a table of 16 signed bytes, with one
/// `tbl` instruction.
#[inline(always)]
unsafe fn lookup(table: &[i8; 16], indices: uint8x16_t) -> int8x16_t {
    // SAFETY: the table is 16 readable bytes, and every index is below 16.
    unsafe { vqtbl1q_s8(vld1q_s8(table.as_ptr()), indices) }
}

impl Block32 for Iq4Nl {
    const BYTES: usize = 18;
    const HAS_OFFSET: bool = false;
    #[inline(always)]
    unsafe fn load_raw(p: *const u8) -> Block {
        // SAFETY: the caller guarantees an 18-byte block at `p`.
        unsafe {
            let (low, high) = nibbles(p.add(2));
            Block {
                low: lookup(&quant::IQ4_NL_LEVELS, low),
                high: lookup(&quant::IQ4_NL_LEVELS, high),
                scale: half(p),
                offset: 0.0,
            }
        }
    }
}

impl Block32 for Mxfp4 {
    const BYTES: usize = 17;
    const HAS_OFFSET: bool = false;
    const HALF_SCALE: bool = false;
    #[inline(always)]
    unsafe fn load_raw(p: *const u8) -> Block {
        // SAFETY: the caller guarantees a 17-byte block at `p`.
        unsafe {
            let (low, high) = nibbles(p.add(1));
            Block {
                low: lookup(&quant::MXFP4_LEVELS, low),
                high: lookup(&quant::MXFP4_LEVELS, high),
                scale: quant::e8m0_half(*p),
                offset: 0.0,
            }
        }
    }
}

impl Block32 for Q4_0 {
    const BYTES: usize = 18;
    const HAS_OFFSET: bool = false;
    const BIAS: i8 = 8;
    #[inline(always)]
    unsafe fn load_raw(p: *const u8) -> Block {
        // SAFETY: the caller guarantees an 18-byte block at `p`.
        unsafe {
            let (low, high) = nibbles(p.add(2));
            Block {
                low: vreinterpretq_s8_u8(low),
                high: vreinterpretq_s8_u8(high),
                scale: half(p),
                offset: 0.0,
            }
        }
    }
}

impl Block32 for Q4_1 {
    const BYTES: usize = 20;
    const HAS_OFFSET: bool = true;
    #[inline(always)]
    unsafe fn load_raw(p: *const u8) -> Block {
        // SAFETY: the caller guarantees a 20-byte block at `p`.
        unsafe {
            let (low, high) = nibbles(p.add(4));
            Block {
                low: vreinterpretq_s8_u8(low),
                high: vreinterpretq_s8_u8(high),
                scale: half(p),
                offset: half(p.add(2)),
            }
        }
    }
}

impl Block32 for Q5_0 {
    const BYTES: usize = 22;
    const HAS_OFFSET: bool = false;
    const BIAS: i8 = 16;
    #[inline(always)]
    unsafe fn load_raw(p: *const u8) -> Block {
        // SAFETY: the caller guarantees a 22-byte block at `p`.
        unsafe {
            let (low, high) = nibbles(p.add(6));
            let low = vorrq_u8(low, fifth_bits(p.add(2)));
            let high = vorrq_u8(high, fifth_bits(p.add(4)));
            Block {
                low: vreinterpretq_s8_u8(low),
                high: vreinterpretq_s8_u8(high),
                scale: half(p),
                offset: 0.0,
            }
        }
    }
}

impl Block32 for Q5_1 {
    const BYTES: usize = 24;
    const HAS_OFFSET: bool = true;
    #[inline(always)]
    unsafe fn load_raw(p: *const u8) -> Block {
        // SAFETY: the caller guarantees a 24-byte block at `p`.
        unsafe {
            let (low, high) = nibbles(p.add(8));
            let low = vorrq_u8(low, fifth_bits(p.add(4)));
            let high = vorrq_u8(high, fifth_bits(p.add(6)));
            Block {
                low: vreinterpretq_s8_u8(low),
                high: vreinterpretq_s8_u8(high),
                scale: half(p),
                offset: half(p.add(2)),
            }
        }
    }
}

impl Block32 for Q8_0 {
    const BYTES: usize = 34;
    const HAS_OFFSET: bool = false;
    #[inline(always)]
    unsafe fn load_raw(p: *const u8) -> Block {
        // SAFETY: the caller guarantees a 34-byte block at `p`.
        unsafe {
            Block {
                low: vld1q_s8(p.add(2) as *const i8),
                high: vld1q_s8(p.add(18) as *const i8),
                scale: half(p),
                offset: 0.0,
            }
        }
    }
}

/// Row kernel for any 32-weight block format.
///
/// The dot product of one block is
/// `scale * act_scale * sum(w * a) + offset * act_scale * sum(a)`.
/// The last factor is precomputed per block as `act.wsum`.
///
/// Generating multiplies every row by one vector, so what a block costs
/// besides its products, its scale and its sum, decides the speed. Four
/// blocks are taken at a time. Their integer sums are added pairwise into
/// one register, one block per lane, their four scales are gathered and
/// converted together, and a single convert and multiply-add scales all
/// four. A format's bias stays in the weights and comes out exactly, in
/// integers, through the activations' sums.
///
/// The row is read from start to end. That keeps the memory access a single
/// stream, which the hardware prefetcher follows far better than several
/// rows at once: on a Cortex-A76, four rows read together ran 20 to 50
/// percent slower from memory than one, although faster from the cache.
#[inline(always)]
unsafe fn block_row<F: Block32, D: ByteDot>(row: *const u8, n: usize, act: ActRef) -> f32 {
    let blocks = n / 32;
    // SAFETY: the caller guarantees `row` holds `blocks` blocks and `act`
    // describes `n` quantized activations, with a sum for every 16.
    unsafe {
        // Two groups of four blocks per step, each with its own sums, give
        // the core independent work to overlap: the path from a block's load
        // to its multiply-add is long.
        let mut acc = [vdupq_n_f32(0.0); 2];
        let mut correction = [vdupq_n_f32(0.0); 2];
        let mut index = 0;
        while index + 8 <= blocks {
            four_blocks::<F, D>(row, act, index, &mut acc[0], &mut correction[0]);
            four_blocks::<F, D>(row, act, index + 4, &mut acc[1], &mut correction[1]);
            index += 8;
        }
        if index + 4 <= blocks {
            four_blocks::<F, D>(row, act, index, &mut acc[0], &mut correction[0]);
            index += 4;
        }
        let acc = vaddq_f32(acc[0], acc[1]);
        let correction = vaddq_f32(correction[0], correction[1]);
        // The last blocks one at a time, the bias taken out of the weights.
        let mut tail = vdupq_n_f32(0.0);
        let mut tail_correction = 0.0f32;
        while index < blocks {
            let block = F::load(row.add(index * F::BYTES));
            let values = act.q.add(index * 32);
            let products = D::add_products(vdupq_n_s32(0), block.low, vld1q_s8(values));
            let products = D::add_products(products, block.high, vld1q_s8(values.add(16)));
            let scale = block.scale * *act.scale.add(index);
            tail = vfmaq_n_f32(tail, vcvtq_f32_s32(products), scale);
            if F::HAS_OFFSET {
                tail_correction += block.offset * *act.wsum.add(index);
            }
            index += 1;
        }
        vaddvq_f32(vaddq_f32(vaddq_f32(acc, correction), tail)) + tail_correction
    }
}

/// Blocks `index` to `index + 3` of a row, for [`block_row`]: adds their
/// scaled products to `acc`, one block per lane, and the offset terms of
/// formats with offsets to `correction`.
#[inline(always)]
unsafe fn four_blocks<F: Block32, D: ByteDot>(
    row: *const u8,
    act: ActRef,
    index: usize,
    acc: &mut float32x4_t,
    correction: &mut float32x4_t,
) {
    // SAFETY: the caller guarantees the four blocks, their activations and
    // the activations' sums.
    unsafe {
        let at = [0, 1, 2, 3].map(|k| row.add((index + k) * F::BYTES));
        let mut sums = [vdupq_n_s32(0); 4];
        let mut scales = [0.0f32; 4];
        for k in 0..4 {
            let block = F::load_raw(at[k]);
            let values = act.q.add((index + k) * 32);
            let low = D::add_products(vdupq_n_s32(0), block.low, vld1q_s8(values));
            sums[k] = D::add_products(low, block.high, vld1q_s8(values.add(16)));
            scales[k] = block.scale;
        }
        // Lane `k` is block `k`'s sum.
        let mut total = vpaddq_s32(vpaddq_s32(sums[0], sums[1]), vpaddq_s32(sums[2], sums[3]));
        if F::BIAS != 0 {
            // Each block's activation sum, from the sums of its halves.
            let act_sums = vpaddlq_s16(vld1q_s16(act.sums.add(index * 2)));
            total = vmlsq_n_s32(total, act_sums, i32::from(F::BIAS));
        }
        let weight_scales = if F::HALF_SCALE {
            halves4(at)
        } else {
            vld1q_f32(scales.as_ptr())
        };
        let scales = vmulq_f32(weight_scales, vld1q_f32(act.scale.add(index)));
        *acc = vfmaq_f32(*acc, vcvtq_f32_s32(total), scales);
        if F::HAS_OFFSET {
            let offsets = halves4(at.map(|p| p.add(2)));
            *correction = vfmaq_f32(*correction, offsets, vld1q_f32(act.wsum.add(index)));
        }
    }
}

/// [`block_row`] for `V` vectors, which share each unpacked block. Every
/// vector takes the operations of [`block_row`] in its order, so four give
/// the bits of four single calls.
#[inline(always)]
unsafe fn block_rows<F: Block32, D: ByteDot, const V: usize>(
    row: *const u8,
    n: usize,
    acts: &[ActRef; V],
) -> [f32; V] {
    let blocks = n / 32;
    let mut out = [0.0f32; V];
    // SAFETY: the caller guarantees `row` holds `blocks` blocks and each of
    // `acts` describes `n` quantized activations, with a sum for every 16.
    unsafe {
        let mut acc = [[vdupq_n_f32(0.0); 2]; V];
        let mut correction = [[vdupq_n_f32(0.0); 2]; V];
        let mut index = 0;
        while index + 8 <= blocks {
            four_blocks_rows::<F, D, V>(row, acts, index, 0, &mut acc, &mut correction);
            four_blocks_rows::<F, D, V>(row, acts, index + 4, 1, &mut acc, &mut correction);
            index += 8;
        }
        if index + 4 <= blocks {
            four_blocks_rows::<F, D, V>(row, acts, index, 0, &mut acc, &mut correction);
            index += 4;
        }
        let mut tail = [vdupq_n_f32(0.0); V];
        let mut tail_correction = [0.0f32; V];
        while index < blocks {
            let block = F::load(row.add(index * F::BYTES));
            for v in 0..V {
                let values = acts[v].q.add(index * 32);
                let products = D::add_products(vdupq_n_s32(0), block.low, vld1q_s8(values));
                let products = D::add_products(products, block.high, vld1q_s8(values.add(16)));
                let scale = block.scale * *acts[v].scale.add(index);
                tail[v] = vfmaq_n_f32(tail[v], vcvtq_f32_s32(products), scale);
                if F::HAS_OFFSET {
                    tail_correction[v] += block.offset * *acts[v].wsum.add(index);
                }
            }
            index += 1;
        }
        for v in 0..V {
            let sums = vaddq_f32(acc[v][0], acc[v][1]);
            let offsets = vaddq_f32(correction[v][0], correction[v][1]);
            out[v] = vaddvq_f32(vaddq_f32(vaddq_f32(sums, offsets), tail[v])) + tail_correction[v];
        }
    }
    out
}

/// [`four_blocks`] for `V` vectors: the blocks are unpacked once, and each
/// vector's sums of them go to its accumulators of `group`.
#[inline(always)]
unsafe fn four_blocks_rows<F: Block32, D: ByteDot, const V: usize>(
    row: *const u8,
    acts: &[ActRef; V],
    index: usize,
    group: usize,
    acc: &mut [[float32x4_t; 2]; V],
    correction: &mut [[float32x4_t; 2]; V],
) {
    // SAFETY: the caller guarantees the four blocks, their activations and
    // the activations' sums.
    unsafe {
        let at = [0, 1, 2, 3].map(|k| row.add((index + k) * F::BYTES));
        let blocks = [
            F::load_raw(at[0]),
            F::load_raw(at[1]),
            F::load_raw(at[2]),
            F::load_raw(at[3]),
        ];
        let weight_scales = if F::HALF_SCALE {
            halves4(at)
        } else {
            let scales = [
                blocks[0].scale,
                blocks[1].scale,
                blocks[2].scale,
                blocks[3].scale,
            ];
            vld1q_f32(scales.as_ptr())
        };
        let offsets = if F::HAS_OFFSET {
            halves4(at.map(|p| p.add(2)))
        } else {
            vdupq_n_f32(0.0)
        };
        for v in 0..V {
            let act = &acts[v];
            let mut sums = [vdupq_n_s32(0); 4];
            for (k, block) in blocks.iter().enumerate() {
                let values = act.q.add((index + k) * 32);
                let low = D::add_products(vdupq_n_s32(0), block.low, vld1q_s8(values));
                sums[k] = D::add_products(low, block.high, vld1q_s8(values.add(16)));
            }
            let mut total = vpaddq_s32(vpaddq_s32(sums[0], sums[1]), vpaddq_s32(sums[2], sums[3]));
            if F::BIAS != 0 {
                let act_sums = vpaddlq_s16(vld1q_s16(act.sums.add(index * 2)));
                total = vmlsq_n_s32(total, act_sums, i32::from(F::BIAS));
            }
            let scales = vmulq_f32(weight_scales, vld1q_f32(act.scale.add(index)));
            acc[v][group] = vfmaq_f32(acc[v][group], vcvtq_f32_s32(total), scales);
            if F::HAS_OFFSET {
                let wsums = vld1q_f32(act.wsum.add(index));
                correction[v][group] = vfmaq_f32(correction[v][group], offsets, wsums);
            }
        }
    }
}

/// The half-precision floats at four addresses, converted together.
///
/// The four are loaded into general registers and combined there, then
/// moved across once. Loading them into the lanes of one vector register
/// instead makes each load wait for the one before, and costs the vector
/// pipes three more operations.
#[inline(always)]
unsafe fn halves4(p: [*const u8; 4]) -> float32x4_t {
    let value: float32x4_t;
    // SAFETY: the caller guarantees two readable bytes at each address. The
    // assembly writes only the registers it is given.
    unsafe {
        asm!(
            "ldrh {a:w}, [{p0}]",
            "ldrh {b:w}, [{p1}]",
            "ldrh {c:w}, [{p2}]",
            "ldrh {d:w}, [{p3}]",
            "orr {a}, {a}, {b}, lsl #16",
            "orr {c}, {c}, {d}, lsl #16",
            "orr {a}, {a}, {c}, lsl #32",
            "fmov {v:d}, {a}",
            "fcvtl {v:v}.4s, {v:v}.4h",
            p0 = in(reg) p[0],
            p1 = in(reg) p[1],
            p2 = in(reg) p[2],
            p3 = in(reg) p[3],
            a = out(reg) _,
            b = out(reg) _,
            c = out(reg) _,
            d = out(reg) _,
            v = out(vreg) value,
            options(pure, readonly, nostack, preserves_flags),
        );
    }
    value
}

// ---------------------------------------------------------------------------
// Formats with 64-weight blocks
// ---------------------------------------------------------------------------

/// The four sub-blocks of the NVFP4 block at `p`, 16 weights each, in
/// order, looked up in the doubled FP4 levels.
///
/// A sub-block's 8 bytes hold its first 8 weights in their low nibbles and
/// its last 8 in their high nibbles. Interleaving the 64-bit halves of the
/// low and the high nibbles of 16 bytes gives two sub-blocks in order.
#[inline(always)]
unsafe fn nvfp4_weights(p: *const u8) -> [int8x16_t; 4] {
    // SAFETY: the caller guarantees a 36-byte block at `p`.
    unsafe {
        let mut subs = [vdupq_n_s8(0); 4];
        for half in 0..2 {
            let (low, high) = nibbles(p.add(4 + 16 * half));
            let (low, high) = (vreinterpretq_u64_u8(low), vreinterpretq_u64_u8(high));
            let first = vreinterpretq_u8_u64(vzip1q_u64(low, high));
            let second = vreinterpretq_u8_u64(vzip2q_u64(low, high));
            subs[2 * half] = lookup(&quant::MXFP4_LEVELS, first);
            subs[2 * half + 1] = lookup(&quant::MXFP4_LEVELS, second);
        }
        subs
    }
}

/// The four scales of the NVFP4 block at `p`, from the table of every
/// UE4M3 byte.
#[inline(always)]
unsafe fn nvfp4_scales(p: *const u8) -> float32x4_t {
    // SAFETY: the caller guarantees a 36-byte block at `p`, which starts
    // with its four scales.
    unsafe {
        let scales: [f32; 4] = std::array::from_fn(|s| quant::ue4m3_half(*p.add(s)));
        vld1q_f32(scales.as_ptr())
    }
}

/// The activation scales of the two groups of 32 at `scale`, each twice,
/// for the four sub-blocks of 16 that the two groups hold.
#[inline(always)]
unsafe fn group_scales(scale: *const f32) -> float32x4_t {
    // SAFETY: the caller guarantees two readable floats at `scale`.
    unsafe {
        let pair = vld1_f32(scale);
        let twice = vcombine_f32(pair, pair);
        vzip1q_f32(twice, twice)
    }
}

/// Row kernel for NVFP4: 36-byte blocks of four sub-blocks of 16 weights,
/// each with an 8-bit float scale.
/// `weight = ue4m3(scale) / 2 * level[nibble]`.
///
/// Each sub-block's products are summed to one integer. Pairwise adds put
/// the four sums of a block in the four lanes of one register, so a single
/// multiply applies all four scales, each with its group's activation
/// scale.
///
/// The `V` vectors share the unpacked weights, as in the kernels below. Each of them gets
/// the result that it would get alone.
#[inline(always)]
unsafe fn nvfp4_rows<D: ByteDot, const V: usize>(
    row: *const u8,
    n: usize,
    acts: &[ActRef; V],
) -> [f32; V] {
    // SAFETY: the caller guarantees `row` holds `n / 64` blocks of 36 bytes
    // and each of `acts` describes `n` activations in groups of 32.
    unsafe {
        let mut acc = [vdupq_n_f32(0.0); V];
        for b in 0..n / 64 {
            let p = row.add(b * 36);
            let weights = nvfp4_weights(p);
            let weight_scales = nvfp4_scales(p);
            for v in 0..V {
                let a = acts[v].q.add(b * 64);
                let dot = |sub: usize| {
                    D::add_products(vdupq_n_s32(0), weights[sub], vld1q_s8(a.add(sub * 16)))
                };
                let totals = vpaddq_s32(vpaddq_s32(dot(0), dot(1)), vpaddq_s32(dot(2), dot(3)));
                let scales = vmulq_f32(weight_scales, group_scales(acts[v].scale.add(2 * b)));
                acc[v] = vfmaq_f32(acc[v], vcvtq_f32_s32(totals), scales);
            }
        }
        acc.map(|acc| vaddvq_f32(acc))
    }
}

/// Picks byte `4 * m + i / 4` of 16 bytes for position `i` of register `m`:
/// each byte of 2-bit values four times, for its four values.
static Q2_0_SPREAD: [[u8; 16]; 4] = {
    let mut masks = [[0u8; 16]; 4];
    let mut m = 0;
    while m < 4 {
        let mut i = 0;
        while i < 16 {
            masks[m][i] = (4 * m + i / 4) as u8;
            i += 1;
        }
        m += 1;
    }
    masks
};

/// Shifts each copy of a byte right by twice its position among the four,
/// which brings its own value to the bottom. Negative counts shift right.
static Q2_0_SHIFTS: [i8; 16] = [0, -2, -4, -6, 0, -2, -4, -6, 0, -2, -4, -6, 0, -2, -4, -6];

/// The 64 values of 2 bits in the 16 bytes at `p`, 0 to 3 each, in order, 16 to
/// a register. They are those of a block of Q2_0, or half of one of PQ2_0.
///
/// A byte holds four neighboring values, lowest bits first. A table lookup
/// copies each byte to its four positions, and a shift by register moves
/// each position's own two bits down.
#[inline(always)]
unsafe fn q2_0_values(p: *const u8) -> [uint8x16_t; 4] {
    // SAFETY: the caller guarantees 16 readable bytes at `p`. The tables
    // are 16 bytes each.
    unsafe {
        let bytes = vld1q_u8(p);
        let shifts = vld1q_s8(Q2_0_SHIFTS.as_ptr());
        std::array::from_fn(|m| {
            let spread = vqtbl1q_u8(bytes, vld1q_u8(Q2_0_SPREAD[m].as_ptr()));
            vandq_u8(vshlq_u8(spread, shifts), vdupq_n_u8(3))
        })
    }
}

/// Q1_0: blocks of 128 signs, a set bit for plus, times one scale.
///
/// The masks of the set bits are minus one, so their products sum up to what the plus signs
/// have, negated. Twice that less all activations is the sum with both signs.
#[inline(always)]
unsafe fn q1_0_rows<D: ByteDot, const V: usize>(
    row: *const u8,
    n: usize,
    acts: &[ActRef; V],
) -> [f32; V] {
    // SAFETY: the caller guarantees `row` holds `n / 128` blocks of 18 bytes
    // and each of `acts` describes `n` activations in groups of 32.
    unsafe {
        let mut acc = [vdupq_n_f32(0.0); V];
        for b in 0..n / 128 {
            let p = row.add(b * 18);
            let mut groups = [[vdupq_n_s32(0); V]; 4];
            for (g, sums) in groups.iter_mut().enumerate() {
                let bits = (p.add(2 + 4 * g) as *const u32).read_unaligned();
                let [first, second] = masks_of(bits).map(|mask| vreinterpretq_s8_u8(mask));
                for v in 0..V {
                    let a = acts[v].q.add(b * 128 + g * 32);
                    let sum = D::add_products(vdupq_n_s32(0), first, vld1q_s8(a));
                    sums[v] = D::add_products(sum, second, vld1q_s8(a.add(16)));
                }
            }
            let d = half(p);
            for v in 0..V {
                // One sum per group and lane, with the groups' scales.
                let [g0, g1, g2, g3] = groups.map(|sums| sums[v]);
                let sums = vpaddq_s32(vpaddq_s32(g0, g1), vpaddq_s32(g2, g3));
                let all = vpaddlq_s16(vld1q_s16(acts[v].sums.add(b * 8)));
                let sums = vnegq_s32(vaddq_s32(vaddq_s32(sums, sums), all));
                let scales = vmulq_n_f32(vld1q_f32(acts[v].scale.add(4 * b)), d);
                acc[v] = vfmaq_f32(acc[v], vcvtq_f32_s32(sums), scales);
            }
        }
        acc.map(|acc| vaddvq_f32(acc))
    }
}

/// Row kernel for Q2_0 and PQ2_0: a half scale, then `PARTS` parts of 16 bytes
/// for 64 weights, each a 2-bit value of 0 to 3 that stands for one less.
/// `weight = d * (value - 1)`. Q2_0 has one part and PQ2_0 two.
///
/// The values are multiplied as they are. The sums of the activations per
/// 16, which their quantizer already computed, then take the 1 back off
/// every weight, in integers. Pairwise adds leave each group's sum in two
/// lanes, so one multiply applies both activation scales.
#[inline(always)]
unsafe fn pairs_rows<const PARTS: usize, D: ByteDot, const V: usize>(
    row: *const u8,
    n: usize,
    acts: &[ActRef; V],
) -> [f32; V] {
    // SAFETY: the caller guarantees whole blocks for `n` weights at `row`, and
    // each of `acts` describes `n` activations in groups of 32.
    unsafe {
        let mut acc = [vdupq_n_f32(0.0); V];
        for part in 0..n / 64 {
            let p = row.add(part / PARTS * (2 + 16 * PARTS));
            let values = q2_0_values(p.add(2 + 16 * (part % PARTS)));
            let [v0, v1, v2, v3] = values.map(|values| vreinterpretq_s8_u8(values));
            let d = half(p);
            for v in 0..V {
                let a = acts[v].q.add(part * 64);
                let zero = vdupq_n_s32(0);
                let first = D::add_products(zero, v0, vld1q_s8(a));
                let first = D::add_products(first, v1, vld1q_s8(a.add(16)));
                let second = D::add_products(zero, v2, vld1q_s8(a.add(32)));
                let second = D::add_products(second, v3, vld1q_s8(a.add(48)));
                // Lanes 0 and 1 hold the first group, 2 and 3 the second. Each
                // lane gives back one of the four sums of 16 activations.
                let sums = vpaddq_s32(first, second);
                let sums = vsubq_s32(sums, vmovl_s16(vld1_s16(acts[v].sums.add(part * 4))));
                let scales = vmulq_n_f32(group_scales(acts[v].scale.add(2 * part)), d);
                acc[v] = vfmaq_f32(acc[v], vcvtq_f32_s32(sums), scales);
            }
        }
        acc.map(|acc| vaddvq_f32(acc))
    }
}

// ---------------------------------------------------------------------------
// Ternary formats
// ---------------------------------------------------------------------------

/// A format whose weights are minus one, zero or one times a half scale, which
/// is the end of each block.
trait Ternary {
    /// Bytes in one block.
    const BYTES: usize;
    /// Runs of 16 weights in one block.
    const RUNS: usize;
    /// What makes the weights plus one of [`digits`](Self::digits).
    const SIGN: i32;

    /// What run `run` of 16 weights of the block at `p` is unpacked to with the
    /// least work: the weights plus one, times [`SIGN`](Self::SIGN).
    unsafe fn digits(p: *const u8, run: usize) -> uint8x16_t;

    /// The weights themselves, of what `digits` returned.
    unsafe fn weights(digits: uint8x16_t) -> uint8x16_t;
}

/// TQ2_0, 66 bytes: two halves of 32 bytes of 2-bit values. Byte `m` of a half
/// holds weights `m`, `m + 32`, `m + 64` and `m + 96` of its 128, lowest bits
/// first.
struct Tq2_0;

impl Ternary for Tq2_0 {
    const BYTES: usize = 66;
    const RUNS: usize = 16;
    const SIGN: i32 = 1;

    #[inline(always)]
    unsafe fn digits(p: *const u8, run: usize) -> uint8x16_t {
        // SAFETY: the caller guarantees a whole block at `p`, and `run` is
        // below 16.
        unsafe {
            let bytes = vld1q_u8(p.add(run / 8 * 32 + run % 2 * 16));
            // Negative counts shift right.
            let shift = vdupq_n_s8(-2 * (run / 2 % 4) as i8);
            vandq_u8(vshlq_u8(bytes, shift), vdupq_n_u8(3))
        }
    }

    #[inline(always)]
    unsafe fn weights(digits: uint8x16_t) -> uint8x16_t {
        // SAFETY: NEON is part of the AArch64 baseline.
        unsafe { vsubq_u8(digits, vdupq_n_u8(1)) }
    }
}

/// TQ1_0, 54 bytes: a run of 32 bytes of five weights each, one of 16, and one
/// of 4 bytes of four weights each. Digit `n` of byte `m` in a run is weight
/// `n * length + m` of its weights.
///
/// A byte holds its digits as a fraction of 256, the first one most
/// significant. Times three to the `n`, without what goes over a byte, it is
/// the fraction that begins with digit `n`: below a third for a zero, and above
/// two thirds for a two. So the two comparisons count the digit.
struct Tq1_0;

/// Three to the number of a digit.
const POWERS: [u8; 5] = [1, 3, 9, 27, 81];

/// Those of the last 16 weights, of which each four are one digit.
static LAST_POWERS: [u8; 16] = [1, 1, 1, 1, 3, 3, 3, 3, 9, 9, 9, 9, 27, 27, 27, 27];

/// The digits of 16 fractions: zero, or minus one or two.
#[inline(always)]
unsafe fn trits(fractions: uint8x16_t) -> uint8x16_t {
    // A comparison that holds is minus one.
    // SAFETY: NEON is part of the AArch64 baseline.
    unsafe {
        vaddq_u8(
            vcgtq_u8(fractions, vdupq_n_u8(85)),
            vcgtq_u8(fractions, vdupq_n_u8(170)),
        )
    }
}

impl Ternary for Tq1_0 {
    const BYTES: usize = 54;
    const RUNS: usize = 16;
    const SIGN: i32 = -1;

    #[inline(always)]
    unsafe fn digits(p: *const u8, run: usize) -> uint8x16_t {
        // SAFETY: the caller guarantees a whole block at `p`, and `run` is
        // below 16. The table is 16 bytes.
        unsafe {
            let (bytes, powers) = match run {
                0..=9 => (vld1q_u8(p.add(run % 2 * 16)), vdupq_n_u8(POWERS[run / 2])),
                10..=14 => (vld1q_u8(p.add(32)), vdupq_n_u8(POWERS[run - 10])),
                _ => (
                    vreinterpretq_u8_u32(vdupq_n_u32(word(p.add(48)))),
                    vld1q_u8(LAST_POWERS.as_ptr()),
                ),
            };
            trits(vmulq_u8(bytes, powers))
        }
    }

    #[inline(always)]
    unsafe fn weights(digits: uint8x16_t) -> uint8x16_t {
        // The complement is the negative minus one.
        // SAFETY: NEON is part of the AArch64 baseline.
        unsafe { vmvnq_u8(digits) }
    }
}

/// PTQ1_0, 28 bytes for 128 weights: as TQ1_0, with a run of 16 bytes of five
/// weights each, one of 8, and one of 2 bytes of four weights each.
struct Ptq1_0;

/// Three to the number of the digit of each of the 48 weights after the first
/// 80: eight to a digit five times, and two to a digit four times.
static PTQ1_0_POWERS: [u8; 48] = [
    1, 1, 1, 1, 1, 1, 1, 1, 3, 3, 3, 3, 3, 3, 3, 3, 9, 9, 9, 9, 9, 9, 9, 9, 27, 27, 27, 27, 27, 27,
    27, 27, 81, 81, 81, 81, 81, 81, 81, 81, 1, 1, 3, 3, 9, 9, 27, 27,
];

impl Ternary for Ptq1_0 {
    const BYTES: usize = 28;
    const RUNS: usize = 8;
    const SIGN: i32 = -1;

    #[inline(always)]
    unsafe fn digits(p: *const u8, run: usize) -> uint8x16_t {
        // SAFETY: the caller guarantees a whole block at `p`, and `run` is
        // below 8. The table is 48 bytes.
        unsafe {
            let (bytes, powers) = if run < 5 {
                (vld1q_u8(p), vdupq_n_u8(POWERS[run]))
            } else {
                let eight = vld1_u8(p.add(16));
                let rest = if run < 7 {
                    eight
                } else {
                    let two = (p.add(24) as *const u16).read_unaligned();
                    vreinterpret_u8_u16(vdup_n_u16(two))
                };
                let powers = PTQ1_0_POWERS.as_ptr().add((run - 5) * 16);
                (vcombine_u8(eight, rest), vld1q_u8(powers))
            };
            trits(vmulq_u8(bytes, powers))
        }
    }

    #[inline(always)]
    unsafe fn weights(digits: uint8x16_t) -> uint8x16_t {
        // SAFETY: NEON is part of the AArch64 baseline.
        unsafe { vmvnq_u8(digits) }
    }
}

/// Row kernel for the ternary formats with blocks of 256.
///
/// The digits are multiplied as they are unpacked. The sums of the activations
/// per 16, which their quantizer already computed, then take the one back off
/// every weight, in integers.
#[inline(always)]
unsafe fn ternary_rows<F: Ternary, D: ByteDot, const V: usize>(
    row: *const u8,
    n: usize,
    acts: &[ActRef; V],
) -> [f32; V] {
    let mut total = [0.0f32; V];
    // SAFETY: the caller guarantees `row` holds `n / 256` blocks and each of
    // `acts` describes `n` activations in groups of 256.
    unsafe {
        for block in 0..n / 256 {
            let p = row.add(block * F::BYTES);
            let mut sum = [vdupq_n_s32(0); V];
            for run in 0..16 {
                let digits = vreinterpretq_s8_u8(F::digits(p, run));
                for v in 0..V {
                    let a = acts[v].q.add(block * 256 + 16 * run);
                    sum[v] = D::add_products(sum[v], digits, vld1q_s8(a));
                }
            }
            let d = half(p.add(F::BYTES - 2));
            for v in 0..V {
                let sums = acts[v].sums.add(block * 16);
                let all = vpaddlq_s16(vld1q_s16(sums));
                let all = vaddvq_s32(vpadalq_s16(all, vld1q_s16(sums.add(8))));
                let scale = d * *acts[v].scale.add(block);
                total[v] += (F::SIGN * vaddvq_s32(sum[v]) - all) as f32 * scale;
            }
        }
    }
    total
}

/// Row kernel for PTQ1_0, whose blocks span four groups of activations, each
/// with a scale of its own. Otherwise it is made like [`ternary_rows`].
#[inline(always)]
unsafe fn ptq1_0_rows<D: ByteDot, const V: usize>(
    row: *const u8,
    n: usize,
    acts: &[ActRef; V],
) -> [f32; V] {
    // SAFETY: the caller guarantees `row` holds `n / 128` blocks and each of
    // `acts` describes `n` activations in groups of 32.
    unsafe {
        let mut acc = [vdupq_n_f32(0.0); V];
        for block in 0..n / 128 {
            let p = row.add(block * Ptq1_0::BYTES);
            let mut groups = [[vdupq_n_s32(0); V]; 4];
            for (g, sums) in groups.iter_mut().enumerate() {
                let digits = |run: usize| vreinterpretq_s8_u8(Ptq1_0::digits(p, run));
                let (first, second) = (digits(2 * g), digits(2 * g + 1));
                for v in 0..V {
                    let a = acts[v].q.add(block * 128 + g * 32);
                    let sum = D::add_products(vdupq_n_s32(0), first, vld1q_s8(a));
                    sums[v] = D::add_products(sum, second, vld1q_s8(a.add(16)));
                }
            }
            let d = half(p.add(Ptq1_0::BYTES - 2));
            for v in 0..V {
                // One sum per group and lane. The digits are negative.
                let [g0, g1, g2, g3] = groups.map(|sums| sums[v]);
                let sums = vpaddq_s32(vpaddq_s32(g0, g1), vpaddq_s32(g2, g3));
                let all = vpaddlq_s16(vld1q_s16(acts[v].sums.add(block * 8)));
                let sums = vnegq_s32(vaddq_s32(sums, all));
                let scales = vmulq_n_f32(vld1q_f32(acts[v].scale.add(4 * block)), d);
                acc[v] = vfmaq_f32(acc[v], vcvtq_f32_s32(sums), scales);
            }
        }
        acc.map(|acc| vaddvq_f32(acc))
    }
}

// ---------------------------------------------------------------------------
// Formats with 256-weight super-blocks
// ---------------------------------------------------------------------------

/// Unpacks the eight 6-bit scales and eight 6-bit minimums stored in the 12
/// bytes at `p`. The first four of each are the low 6 bits of bytes 0..8.
/// The last four take 4 bits from bytes 8..12 and 2 bits from the tops of
/// bytes 0..8.
#[inline(always)]
unsafe fn k4_scales(p: *const u8) -> ([i32; 8], [i32; 8]) {
    // SAFETY: the caller guarantees 12 readable bytes at `p`.
    let (w0, w1, w2) = unsafe { (word(p), word(p.add(4)), word(p.add(8))) };
    let scales_low = w0 & 0x3f3f_3f3f;
    let minimums_low = w1 & 0x3f3f_3f3f;
    let scales_high = (w2 & 0x0f0f_0f0f) | (((w0 >> 6) & 0x0303_0303) << 4);
    let minimums_high = ((w2 >> 4) & 0x0f0f_0f0f) | (((w1 >> 6) & 0x0303_0303) << 4);
    let scale_bytes = (scales_low as u64 | (scales_high as u64) << 32).to_le_bytes();
    let minimum_bytes = (minimums_low as u64 | (minimums_high as u64) << 32).to_le_bytes();
    (
        scale_bytes.map(|v| v as i32),
        minimum_bytes.map(|v| v as i32),
    )
}

/// The scales and the minimums of [`k4_scales`] as bytes in one vector register: four scales,
/// four minimums, and the other four of each. [`K4_LANES`] takes them apart.
#[inline(always)]
unsafe fn k4_factors(p: *const u8) -> uint8x16_t {
    // SAFETY: the caller guarantees 12 readable bytes at `p`.
    unsafe {
        let (six, four) = ((p as *const u64).read_unaligned(), word(p.add(8)) as u64);
        let first = six & 0x3f3f_3f3f_3f3f_3f3f;
        let nibbles = (four & 0x0f0f_0f0f) | ((four >> 4 & 0x0f0f_0f0f) << 32);
        let second = nibbles | (six >> 2 & 0x3030_3030_3030_3030);
        vreinterpretq_u8_u64(vsetq_lane_u64::<1>(second, vdupq_n_u64(first)))
    }
}

/// Where `tbl` finds the factors of [`k4_factors`]. An index that is too large gives zero.
static K4_LANES: [[u8; 16]; 4] = {
    const O: u8 = 0xff;
    [
        // The first four scales and the last four, 32 bits each.
        [0, O, O, O, 1, O, O, O, 2, O, O, O, 3, O, O, O],
        [8, O, O, O, 9, O, O, O, 10, O, O, O, 11, O, O, O],
        // All scales and all minimums, 16 bits each.
        [0, O, 1, O, 2, O, 3, O, 8, O, 9, O, 10, O, 11, O],
        [4, O, 5, O, 6, O, 7, O, 12, O, 13, O, 14, O, 15, O],
    ]
};

/// The two half floats at `p` as f32 values.
#[inline(always)]
unsafe fn halves2(p: *const u8) -> float32x2_t {
    // SAFETY: the caller guarantees four readable bytes at `p`. The assembly only touches the
    // register it is given.
    unsafe {
        let value: float32x4_t;
        asm!(
            "ldr {v:s}, [{p}]",
            "fcvtl {v:v}.4s, {v:v}.4h",
            p = in(reg) p,
            v = out(vreg) value,
            options(pure, readonly, nostack, preserves_flags),
        );
        vget_low_f32(value)
    }
}

/// Unpacks 64 weights of Q4_K, or of Q5_K when `FIVE` is set: pair `pair` of the
/// sub-blocks of the super-block at `p`, 32 weights each. Those of Q5_K are 16 too small.
///
/// The nibbles are in 32 bytes, those of the first sub-block in the low halves. Q5_K has a
/// fifth bit for each weight before them. Byte `l` of those holds the bits of weight `l` of
/// all eight sub-blocks, from the lowest up. `unset` has them turned around.
#[inline(always)]
unsafe fn k4_weights<const FIVE: bool>(
    p: *const u8,
    pair: usize,
    unset: &[uint8x16_t; 2],
) -> [int8x16_t; 4] {
    // SAFETY: the caller guarantees a whole super-block at `p`, and `pair` is below 4.
    unsafe {
        let mut weights = [vdupq_n_u8(0); 4];
        for half in 0..2 {
            let first = if FIVE { 48 } else { 16 };
            let bits = vld1q_u8(p.add(first + pair * 32 + half * 16));
            let (low, high) = if FIVE {
                // All ones where a weight's fifth bit is not set. With a nibble in the place
                // of the lower half that is the nibble less 16.
                let mask = |bit: usize| vtstq_u8(unset[half], vdupq_n_u8(1 << bit));
                with_nibbles(bits, mask(2 * pair), mask(2 * pair + 1))
            } else {
                (vandq_u8(bits, vdupq_n_u8(0x0f)), vshrq_n_u8::<4>(bits))
            };
            (weights[half], weights[2 + half]) = (low, high);
        }
        weights.map(|weights| vreinterpretq_s8_u8(weights))
    }
}

/// Puts the low nibbles of `bits` in the lower halves of the bytes of `low`, and the high
/// ones in those of `high`. One instruction each, which the compiler would make several of.
#[inline(always)]
unsafe fn with_nibbles(
    bits: uint8x16_t,
    mut low: uint8x16_t,
    mut high: uint8x16_t,
) -> (uint8x16_t, uint8x16_t) {
    // SAFETY: NEON is part of the AArch64 baseline, and only registers are used.
    unsafe {
        asm!(
            "bit {low:v}.16b, {bits:v}.16b, {nibble:v}.16b",
            "sri {high:v}.16b, {bits:v}.16b, #4",
            low = inout(vreg) low,
            high = inout(vreg) high,
            bits = in(vreg) bits,
            nibble = in(vreg) vdupq_n_u8(0x0f),
            options(pure, nomem, nostack, preserves_flags),
        );
    }
    (low, high)
}

/// The bits of `bytes`, turned around. The compiler does not see through it, so it keeps
/// this one instruction in place of one more for each use.
#[inline(always)]
unsafe fn inverted(bytes: uint8x16_t) -> uint8x16_t {
    let out: uint8x16_t;
    // SAFETY: as above.
    unsafe {
        asm!(
            "mvn {out:v}.16b, {bytes:v}.16b",
            out = out(vreg) out,
            bytes = in(vreg) bytes,
            options(pure, nomem, nostack, preserves_flags),
        );
    }
    out
}

/// The products of pair `pair` of sub-blocks of the super-block at `p` with those of `V`
/// vectors at `acts`, added to the two sums of each vector. Gives those two added across
/// their lanes: two numbers for the first sub-block and two for the second.
#[inline(always)]
unsafe fn k4_pair<const FIVE: bool, D: ByteDot, const V: usize>(
    p: *const u8,
    pair: usize,
    unset: &[uint8x16_t; 2],
    acts: &[*const i8; V],
    sums: &mut [[int32x4_t; 2]; V],
) -> [int32x4_t; V] {
    // SAFETY: the caller guarantees a super-block at `p` and 256 activations of each vector.
    unsafe {
        let mut out = [vdupq_n_s32(0); V];
        let [low0, low1, high0, high1] = k4_weights::<FIVE>(p, pair, unset);
        for v in 0..V {
            let a = acts[v].add(pair * 64);
            let low = D::add_products(sums[v][0], low0, vld1q_s8(a));
            let low = D::add_products(low, low1, vld1q_s8(a.add(16)));
            let high = D::add_products(sums[v][1], high0, vld1q_s8(a.add(32)));
            let high = D::add_products(high, high1, vld1q_s8(a.add(48)));
            sums[v] = [low, high];
            out[v] = vpaddq_s32(low, high);
        }
        out
    }
}

/// What [`k4_rows`] adds up the products in: two sums for each vector and pair.
type K4Sums<const V: usize> = [[[int32x4_t; 2]; V]; 2];

/// The sums of sub-blocks `4 * half` to `4 * half + 3` for `V` vectors, a sub-block for each
/// lane. The sums of a single vector go on in `running`, and `before` has what they were.
#[inline(always)]
unsafe fn k4_four<const FIVE: bool, D: ByteDot, const V: usize>(
    p: *const u8,
    half: usize,
    unset: &[uint8x16_t; 2],
    acts: &[*const i8; V],
    running: &mut K4Sums<V>,
    before: &mut int32x4_t,
) -> [int32x4_t; V] {
    // SAFETY: as for `k4_pair`.
    unsafe {
        let mut fresh = [[vdupq_n_s32(0); 2]; V];
        let sums = if V == 1 { &mut running[0] } else { &mut fresh };
        let mut out = k4_pair::<FIVE, D, V>(p, 2 * half, unset, acts, sums);
        let mut fresh = [[vdupq_n_s32(0); 2]; V];
        let sums = if V == 1 { &mut running[1] } else { &mut fresh };
        let second = k4_pair::<FIVE, D, V>(p, 2 * half + 1, unset, acts, sums);
        for v in 0..V {
            out[v] = vpaddq_s32(out[v], second[v]);
        }
        if V == 1 {
            (out[0], *before) = (vsubq_s32(out[0], *before), out[0]);
        }
        out
    }
}

/// The row kernel of Q4_K, and of Q5_K when `FIVE` is set, for `V` vectors, which share the
/// unpacked weights. The super-blocks have eight sub-blocks of 32 weights.
/// `weight = d * scale * value - dmin * minimum`.
///
/// The sums of four sub-blocks are added across their lanes into one register, a sub-block
/// for each lane, and scaled with one multiplication. A sum that took a multiply-add for each
/// sub-block would be a chain of eight that wait for each other.
///
/// For one vector the sums are not cleared for each sub-block. Four registers add up the
/// whole row, and what they had before is taken away from four sums at once. That is six
/// instructions less for each super-block, which a Cortex-A55 notices. There are not enough
/// registers to do so for four vectors.
#[inline(always)]
unsafe fn k4_rows<const FIVE: bool, D: ByteDot, const V: usize>(
    row: *const u8,
    n: usize,
    acts: &[ActRef; V],
) -> [f32; V] {
    let block_bytes = if FIVE { 176 } else { 144 };
    // SAFETY: the caller guarantees `row` holds `n / 256` super-blocks and
    // each of `acts` describes `n` quantized activations.
    unsafe {
        let zeros = vdupq_n_s32(0);
        // The scaled sums of the weights and those of the minimums.
        let mut total = [vdup_n_f32(0.0); V];
        let (mut running, mut before) = ([[[zeros; 2]; V]; 2], zeros);
        for sb in 0..n / 256 {
            let p = row.add(sb * block_bytes);
            let factors = k4_factors(p.add(4));
            let lanes = |which: usize| vqtbl1q_u8(factors, vld1q_u8(K4_LANES[which].as_ptr()));
            let mut unset = [vdupq_n_u8(0); 2];
            if FIVE {
                unset = [0, 16].map(|at| inverted(vld1q_u8(p.add(16 + at))));
            }
            let a = acts.map(|act| act.q.add(sb * 256));
            let first = k4_four::<FIVE, D, V>(p, 0, &unset, &a, &mut running, &mut before);
            let second = k4_four::<FIVE, D, V>(p, 1, &unset, &a, &mut running, &mut before);
            let scales = [0, 1].map(|half| vreinterpretq_s32_u8(lanes(half)));
            let minimums = vnegq_s16(vreinterpretq_s16_u8(lanes(3)));
            let d = halves2(p);
            for v in 0..V {
                let mut sum = vmlaq_s32(vmulq_s32(first[v], scales[0]), second[v], scales[1]);
                // The sums of the activations of each sub-block, from those of its halves.
                let sums = acts[v].sums.add(sb * 16);
                let sums = vpaddq_s16(vld1q_s16(sums), vld1q_s16(sums.add(8)));
                if FIVE {
                    // What the weights were too small by.
                    let more = vshlq_n_s16::<4>(vreinterpretq_s16_u8(lanes(2)));
                    sum = vmlal_s16(sum, vget_low_s16(sums), vget_low_s16(more));
                    sum = vmlal_high_s16(sum, sums, more);
                }
                let low = vmull_s16(vget_low_s16(sums), vget_low_s16(minimums));
                let both = vpaddq_s32(sum, vmlal_high_s16(low, sums, minimums));
                let both = vcvt_f32_s32(vget_low_s32(vpaddq_s32(both, zeros)));
                let scales = vmul_n_f32(d, *acts[v].scale.add(sb));
                total[v] = vfma_f32(total[v], both, scales);
            }
        }
        total.map(|total| vaddv_f32(total))
    }
}

/// Q6_K: 210-byte super-blocks of sixteen 16-weight sub-blocks.
/// `weight = d * scale * (value - 32)`.
///
/// The values are kept unsigned, 0 to 63. The `- 32` is applied afterwards
/// as `32 * scale * sum(acts)`, which costs less than adjusting every byte.
#[inline(always)]
unsafe fn q6_k_rows<D: ByteDot, const V: usize>(
    row: *const u8,
    n: usize,
    acts: &[ActRef; V],
) -> [f32; V] {
    const BLOCK_BYTES: usize = 210;
    let mut total = [0.0f32; V];
    // SAFETY: as in `k4_rows`.
    unsafe {
        let two_bits = vdupq_n_u8(3);
        for sb in 0..n / 256 {
            let p = row.add(sb * BLOCK_BYTES);

            // The sum over sub-blocks of scale * sum(acts), for the bias.
            let scale_bytes = vld1q_s8(p.add(192) as *const i8);
            let scales_low = vmovl_s8(vget_low_s8(scale_bytes));
            let scales_high = vmovl_high_s8(scale_bytes);
            let mut sum = [vdupq_n_s32(0); V];
            for v in 0..V {
                let sums_low = vld1q_s16(acts[v].sums.add(sb * 16));
                let sums_high = vld1q_s16(acts[v].sums.add(sb * 16 + 8));
                let mut bias = vmull_s16(vget_low_s16(scales_low), vget_low_s16(sums_low));
                bias = vmlal_high_s16(bias, scales_low, sums_low);
                bias = vmlal_s16(bias, vget_low_s16(scales_high), vget_low_s16(sums_high));
                bias = vmlal_high_s16(bias, scales_high, sums_high);
                sum[v] = vnegq_s32(vshlq_n_s32::<5>(bias));
            }

            // The sub-block scales as 32-bit lanes, in the order the loop
            // below sums its sub-blocks: one register for each half and
            // side, holding the even or the odd sub-blocks of that half.
            let even = vmovl_s8(vget_low_s8(vuzp1q_s8(scale_bytes, scale_bytes)));
            let odd = vmovl_s8(vget_low_s8(vuzp2q_s8(scale_bytes, scale_bytes)));
            let scales = [
                [vmovl_s16(vget_low_s16(even)), vmovl_s16(vget_low_s16(odd))],
                [vmovl_high_s16(even), vmovl_high_s16(odd)],
            ];
            let high_bits = vdupq_n_u8(0x30);

            for (half_index, scales) in scales.into_iter().enumerate() {
                for (side, scales) in scales.into_iter().enumerate() {
                    // Each register is one sub-block of 16 weights. A value
                    // takes a nibble from `first` or `second` and two more
                    // bits from `high`, merged by shifts that insert: `sli`
                    // keeps the low nibble of its first operand, `sri` the
                    // high one.
                    let first = vld1q_u8(p.add(half_index * 64 + side * 16));
                    let second = vld1q_u8(p.add(half_index * 64 + 32 + side * 16));
                    let high = vld1q_u8(p.add(128 + half_index * 32 + side * 16));
                    let values = [
                        vsliq_n_u8::<4>(first, vandq_u8(high, two_bits)),
                        vsliq_n_u8::<4>(second, vandq_u8(vshrq_n_u8::<2>(high), two_bits)),
                        vsriq_n_u8::<4>(vandq_u8(high, high_bits), first),
                        vsriq_n_u8::<4>(vandq_u8(vshrq_n_u8::<2>(high), high_bits), second),
                    ];
                    // Run `run` holds sub-block `half_index * 8 + run * 2 +
                    // side`. The four sums are added across their lanes
                    // into one register, one sub-block per lane, and scaled
                    // with one multiply-add, which keeps the chain through
                    // `sum` four long instead of sixteen.
                    let at = sb * 256 + half_index * 128 + side * 16;
                    for v in 0..V {
                        let a = acts[v].q.add(at);
                        macro_rules! run {
                            ($run:literal) => {
                                D::add_products(
                                    vdupq_n_s32(0),
                                    vreinterpretq_s8_u8(values[$run]),
                                    vld1q_s8(a.add($run * 32)),
                                )
                            };
                        }
                        let first = vpaddq_s32(run!(0), run!(1));
                        let second = vpaddq_s32(run!(2), run!(3));
                        sum[v] = vmlaq_s32(sum[v], vpaddq_s32(first, second), scales);
                    }
                }
            }
            let d = half(p.add(208));
            for v in 0..V {
                total[v] += d * *acts[v].scale.add(sb) * vaddvq_s32(sum[v]) as f32;
            }
        }
    }
    total
}

/// The row kernels for four vectors. See [`DotQuant4`].
fn row_quant4(ty: TensorType) -> Option<DotQuant4> {
    Some(match ty {
        TensorType::Q4_0 => row4_q4_0,
        TensorType::Q4_1 => row4_q4_1,
        TensorType::Q5_0 => row4_q5_0,
        TensorType::Q5_1 => row4_q5_1,
        TensorType::Q8_0 => row4_q8_0,
        TensorType::Iq4Nl => row4_iq4_nl,
        TensorType::Mxfp4 => row4_mxfp4,
        TensorType::Nvfp4 => row4_nvfp4,
        TensorType::Q1_0 => row4_q1_0,
        TensorType::Q2_0 => row4_q2_0,
        TensorType::Pq2_0 => row4_pq2_0,
        TensorType::Tq1_0 => row4_tq1_0,
        TensorType::Ptq1_0 => row4_ptq1_0,
        TensorType::Tq2_0 => row4_tq2_0,
        TensorType::Q4K => row4_q4_k,
        TensorType::Q5K => row4_q5_k,
        TensorType::Q6K => row4_q6_k,
        TensorType::Iq4Xs => row4_iq4_xs,
        TensorType::Q2K => row4_low::<{ low::Q2_K }>,
        TensorType::Q3K => row4_low::<{ low::Q3_K }>,
        TensorType::Iq1S => row4_low::<{ low::IQ1_S }>,
        TensorType::Iq1M => row4_low::<{ low::IQ1_M }>,
        TensorType::Iq2Xxs => row4_low::<{ low::IQ2_XXS }>,
        TensorType::Iq2Xs => row4_low::<{ low::IQ2_XS }>,
        TensorType::Iq2S => row4_low::<{ low::IQ2_S }>,
        TensorType::Iq3Xxs => row4_low::<{ low::IQ3_XXS }>,
        TensorType::Iq3S => row4_low::<{ low::IQ3_S }>,
        _ => return None,
    })
}

/// The eight 6-bit scales of the IQ4_XS super-block at `p`, less 32, one
/// per run of 32 weights. A scale has 4 low bits in a nibble of the bytes
/// at `p + 4`, low nibble first, and 2 high bits in the 16-bit word at
/// `p + 2`.
#[inline(always)]
unsafe fn iq4_xs_scales(p: *const u8) -> [i32; 8] {
    // SAFETY: the caller guarantees 8 readable bytes at `p`.
    let (high, low) = unsafe {
        let high = u16::from_le((p.add(2) as *const u16).read_unaligned());
        (high as u32, word(p.add(4)))
    };
    std::array::from_fn(|run| {
        let bits = ((low >> (4 * run)) & 0x0f) | (((high >> (2 * run)) & 3) << 4);
        bits as i32 - 32
    })
}

/// Row kernel for IQ4_XS: super-blocks of eight runs of 32 weights, each
/// laid out like an IQ4_NL block, with a 6-bit scale per run.
/// `weight = d * (scale - 32) * level[nibble]`.
#[inline(always)]
unsafe fn iq4_xs_rows<D: ByteDot, const V: usize>(
    row: *const u8,
    n: usize,
    acts: &[ActRef; V],
) -> [f32; V] {
    const BLOCK_BYTES: usize = 136;
    let mut total = [0.0f32; V];
    // SAFETY: the caller guarantees `row` holds `n / 256` super-blocks and
    // each of `acts` describes `n` quantized activations.
    unsafe {
        for sb in 0..n / 256 {
            let p = row.add(sb * BLOCK_BYTES);
            let mut sum = [vdupq_n_s32(0); V];
            for (run, scale) in iq4_xs_scales(p).into_iter().enumerate() {
                let (low, high) = nibbles(p.add(8 + run * 16));
                let low = lookup(&quant::IQ4_NL_LEVELS, low);
                let high = lookup(&quant::IQ4_NL_LEVELS, high);
                for v in 0..V {
                    let a = acts[v].q.add(sb * 256 + run * 32);
                    let products = D::add_products(vdupq_n_s32(0), low, vld1q_s8(a));
                    let products = D::add_products(products, high, vld1q_s8(a.add(16)));
                    sum[v] = vmlaq_n_s32(sum[v], products, scale);
                }
            }
            let d = half(p);
            for v in 0..V {
                total[v] += d * *acts[v].scale.add(sb) * vaddvq_s32(sum[v]) as f32;
            }
        }
    }
    total
}

// ---------------------------------------------------------------------------
// Filling tiles
// ---------------------------------------------------------------------------

/// See [`TileFill`](super::TileFill).
///
/// Every format is unpacked 16 weights at a time for all four rows, and the
/// four registers are transposed straight into the tile.
unsafe fn tile_fill(tile: &mut Tile, ty: TensorType, height: usize, data: &[u8], row_bytes: usize) {
    let fill: unsafe fn(&mut Tile, [*const u8; 4]) -> bool = match ty {
        TensorType::Q4_0 => fill_block32::<Q4_0>,
        TensorType::Q5_0 => fill_block32::<Q5_0>,
        TensorType::Q8_0 => fill_block32::<Q8_0>,
        TensorType::Iq4Nl => fill_block32::<Iq4Nl>,
        TensorType::Mxfp4 => fill_block32::<Mxfp4>,
        TensorType::Nvfp4 => fill_nvfp4,
        TensorType::Q4_1 => fill_block32::<Q4_1>,
        TensorType::Q5_1 => fill_block32::<Q5_1>,
        TensorType::Q1_0 => fill_q1_0,
        TensorType::Q2_0 => fill_pairs::<1>,
        TensorType::Pq2_0 => fill_pairs::<2>,
        TensorType::Tq1_0 => fill_ternary::<Tq1_0>,
        TensorType::Ptq1_0 => fill_ternary::<Ptq1_0>,
        TensorType::Tq2_0 => fill_ternary::<Tq2_0>,
        TensorType::Q4K => fill_k4::<false>,
        TensorType::Q5K => fill_k4::<true>,
        TensorType::Q6K => fill_q6_k,
        TensorType::Iq4Xs => fill_iq4_xs,
        TensorType::Q2K => fill_low::<{ low::Q2_K }>,
        TensorType::Q3K => fill_low::<{ low::Q3_K }>,
        TensorType::Iq1S => fill_low::<{ low::IQ1_S }>,
        TensorType::Iq1M => fill_low::<{ low::IQ1_M }>,
        TensorType::Iq2Xxs => fill_low::<{ low::IQ2_XXS }>,
        TensorType::Iq2Xs => fill_low::<{ low::IQ2_XS }>,
        TensorType::Iq2S => fill_low::<{ low::IQ2_S }>,
        TensorType::Iq3Xxs => fill_low::<{ low::IQ3_XXS }>,
        TensorType::Iq3S => fill_low::<{ low::IQ3_S }>,
        _ => return tile.fill_signed(ty, height, data, row_bytes),
    };
    if height != 4 {
        return tile.fill_signed(ty, height, data, row_bytes);
    }
    tile.prepare(ty, 4, row_bytes, true);
    // Rows the tile lacks are read from a row of zeros, which decodes to
    // weights of zero in each of these formats, and then cleared: in some
    // formats zeros stand for other integers times a scale of zero.
    let blank = tile.blank_row(row_bytes).as_ptr();
    let mut rows = [blank; 4];
    let mut given = 0;
    for (row, bytes) in rows.iter_mut().zip(data.chunks_exact(row_bytes)) {
        *row = bytes.as_ptr();
        given += 1;
    }
    // SAFETY: every pointer in `rows` is valid for `row_bytes` bytes, which
    // is a whole number of blocks, and `prepare` sized the tile for them.
    tile.has_offset = unsafe { fill(tile, rows) };
    tile.clear_rows(given);
}

/// Turns four registers of four 32-bit lanes into their transpose: lane `r`
/// of result `k` is lane `k` of input `r`.
#[inline(always)]
unsafe fn transpose(rows: [uint32x4_t; 4]) -> [uint32x4_t; 4] {
    // SAFETY: NEON is part of the AArch64 baseline.
    unsafe {
        let even_low = vreinterpretq_u64_u32(vtrn1q_u32(rows[0], rows[1]));
        let odd_low = vreinterpretq_u64_u32(vtrn2q_u32(rows[0], rows[1]));
        let even_high = vreinterpretq_u64_u32(vtrn1q_u32(rows[2], rows[3]));
        let odd_high = vreinterpretq_u64_u32(vtrn2q_u32(rows[2], rows[3]));
        [
            vreinterpretq_u32_u64(vtrn1q_u64(even_low, even_high)),
            vreinterpretq_u32_u64(vtrn1q_u64(odd_low, odd_high)),
            vreinterpretq_u32_u64(vtrn2q_u64(even_low, even_high)),
            vreinterpretq_u32_u64(vtrn2q_u64(odd_low, odd_high)),
        ]
    }
}

/// Writes 16 columns of a tile: `weights[r]` holds those columns of row `r`.
///
/// Step `k` of the tile holds columns `4k` to `4k + 3` of each row, which is
/// lane `k` of each row's register as four 32-bit lanes. `st4` stores four
/// registers interleaved lane by lane, which is that layout, so one
/// instruction does what a transpose and four stores did.
#[inline(always)]
unsafe fn store_columns(q: *mut i8, weights: [uint8x16_t; 4]) {
    // SAFETY: the caller guarantees room for 4 steps of 16 bytes at `q`.
    unsafe {
        let [first, second, third, fourth] = weights.map(|row| vreinterpretq_u32_u8(row));
        vst4q_u32(q as *mut u32, uint32x4x4_t(first, second, third, fourth));
    }
}

/// Writes one value per row for each of 4 sub-blocks: `values[r]` holds the
/// four values of row `r`. Each is written `repeat` times, for formats
/// whose scales span more than one sub-block of 16 columns.
#[inline(always)]
unsafe fn store_affine(out: *mut f32, values: [float32x4_t; 4], repeat: usize) {
    // SAFETY: the caller guarantees room for `4 * repeat` runs of four
    // floats at `out`.
    unsafe {
        let lanes = transpose(values.map(|row| vreinterpretq_u32_f32(row)));
        for (index, lanes) in lanes.into_iter().enumerate() {
            for copy in 0..repeat {
                vst1q_f32(
                    out.add((index * repeat + copy) * 4),
                    vreinterpretq_f32_u32(lanes),
                );
            }
        }
    }
}

/// Lanes that hold something other than zero, as a mask to gather with OR.
#[inline(always)]
unsafe fn nonzero(values: float32x4_t) -> uint32x4_t {
    // SAFETY: NEON is part of the AArch64 baseline.
    unsafe { vmvnq_u32(vceqq_f32(values, vdupq_n_f32(0.0))) }
}

/// A format with 32-weight blocks, decoded for a tile: the stored weights,
/// and the zero point to take off them.
trait TileBlock {
    /// Bytes in one block.
    const BYTES: usize;
    /// What the format adds to its weights to store them. Taken off, the
    /// weights are signed, as the tile keeps them.
    const BIAS: u8;
    /// The first and the last 16 weights of the block at `p`.
    unsafe fn weights(p: *const u8) -> (uint8x16_t, uint8x16_t);
    /// The scales of the blocks at four addresses, one per lane. Most
    /// formats start with a half float.
    #[inline(always)]
    unsafe fn scales(at: [*const u8; 4]) -> float32x4_t {
        // SAFETY: the caller guarantees a whole block at each address.
        unsafe { halves4(at) }
    }
    /// What each block adds to its weights. Most formats add nothing.
    #[inline(always)]
    unsafe fn minimums(_at: [*const u8; 4]) -> float32x4_t {
        // SAFETY: NEON is part of the AArch64 baseline.
        unsafe { vdupq_n_f32(0.0) }
    }
}

impl TileBlock for Iq4Nl {
    const BYTES: usize = 18;
    const BIAS: u8 = 0;
    #[inline(always)]
    unsafe fn weights(p: *const u8) -> (uint8x16_t, uint8x16_t) {
        // SAFETY: the caller guarantees an 18-byte block at `p`.
        unsafe {
            let (low, high) = nibbles(p.add(2));
            (
                vreinterpretq_u8_s8(lookup(&quant::IQ4_NL_LEVELS, low)),
                vreinterpretq_u8_s8(lookup(&quant::IQ4_NL_LEVELS, high)),
            )
        }
    }
}

impl TileBlock for Mxfp4 {
    const BYTES: usize = 17;
    const BIAS: u8 = 0;
    #[inline(always)]
    unsafe fn weights(p: *const u8) -> (uint8x16_t, uint8x16_t) {
        // SAFETY: the caller guarantees a 17-byte block at `p`.
        unsafe {
            let (low, high) = nibbles(p.add(1));
            (
                vreinterpretq_u8_s8(lookup(&quant::MXFP4_LEVELS, low)),
                vreinterpretq_u8_s8(lookup(&quant::MXFP4_LEVELS, high)),
            )
        }
    }
    #[inline(always)]
    unsafe fn scales(at: [*const u8; 4]) -> float32x4_t {
        // SAFETY: the caller guarantees a 17-byte block at each address,
        // which starts with its exponent.
        unsafe { vld1q_f32(at.map(|p| quant::e8m0_half(*p)).as_ptr()) }
    }
}

impl TileBlock for Q4_0 {
    const BYTES: usize = 18;
    const BIAS: u8 = 8;
    #[inline(always)]
    unsafe fn weights(p: *const u8) -> (uint8x16_t, uint8x16_t) {
        // SAFETY: the caller guarantees an 18-byte block at `p`.
        unsafe { nibbles(p.add(2)) }
    }
}

impl TileBlock for Q4_1 {
    const BYTES: usize = 20;
    const BIAS: u8 = 0;
    #[inline(always)]
    unsafe fn weights(p: *const u8) -> (uint8x16_t, uint8x16_t) {
        // SAFETY: the caller guarantees a 20-byte block at `p`.
        unsafe { nibbles(p.add(4)) }
    }
    #[inline(always)]
    unsafe fn minimums(at: [*const u8; 4]) -> float32x4_t {
        // SAFETY: the caller guarantees a 20-byte block at each address.
        unsafe { halves4(at.map(|p| p.add(2))) }
    }
}

impl TileBlock for Q5_1 {
    const BYTES: usize = 24;
    const BIAS: u8 = 0;
    #[inline(always)]
    unsafe fn weights(p: *const u8) -> (uint8x16_t, uint8x16_t) {
        // SAFETY: the caller guarantees a 24-byte block at `p`.
        unsafe {
            let (low, high) = nibbles(p.add(8));
            (
                vorrq_u8(low, fifth_bits(p.add(4))),
                vorrq_u8(high, fifth_bits(p.add(6))),
            )
        }
    }
    #[inline(always)]
    unsafe fn minimums(at: [*const u8; 4]) -> float32x4_t {
        // SAFETY: the caller guarantees a 24-byte block at each address.
        unsafe { halves4(at.map(|p| p.add(2))) }
    }
}

impl TileBlock for Q5_0 {
    const BYTES: usize = 22;
    const BIAS: u8 = 16;
    #[inline(always)]
    unsafe fn weights(p: *const u8) -> (uint8x16_t, uint8x16_t) {
        // SAFETY: the caller guarantees a 22-byte block at `p`.
        unsafe {
            let (low, high) = nibbles(p.add(6));
            (
                vorrq_u8(low, fifth_bits(p.add(2))),
                vorrq_u8(high, fifth_bits(p.add(4))),
            )
        }
    }
}

impl TileBlock for Q8_0 {
    const BYTES: usize = 34;
    const BIAS: u8 = 0;
    #[inline(always)]
    unsafe fn weights(p: *const u8) -> (uint8x16_t, uint8x16_t) {
        // SAFETY: the caller guarantees a 34-byte block at `p`.
        unsafe { (vld1q_u8(p.add(2)), vld1q_u8(p.add(18))) }
    }
}

/// The fill of a format with blocks of 32 weights. Returns whether any
/// offset is not zero.
unsafe fn fill_block32<F: TileBlock>(tile: &mut Tile, rows: [*const u8; 4]) -> bool {
    let (q, scale, offset) = (
        tile.q.as_mut_ptr(),
        tile.scale.as_mut_ptr(),
        tile.offset.as_mut_ptr(),
    );
    // SAFETY: the caller guarantees `tile.cols / 32` blocks behind every
    // row pointer and a tile sized for them.
    unsafe {
        let bias = vdupq_n_u8(F::BIAS);
        let mut any = vdupq_n_u32(0);
        for block in 0..tile.cols / 32 {
            let at = rows.map(|row| row.add(block * F::BYTES));
            let mut low = [vdupq_n_u8(0); 4];
            let mut high = [vdupq_n_u8(0); 4];
            for r in 0..4 {
                let (first, last) = F::weights(at[r]);
                // The zero point comes off the weights, so it needs no
                // offset. Wrapping leaves the signed bytes.
                (low[r], high[r]) = (vsubq_u8(first, bias), vsubq_u8(last, bias));
            }
            store_columns(q.add(block * 128), low);
            store_columns(q.add(block * 128 + 64), high);
            // One scale per row, the four rows in the four lanes, shared by
            // both sub-blocks. The offset is the minimum, computed as the
            // portable fill computes it, which keeps a scale that is not a
            // number.
            let d = F::scales(at);
            let shift = vsubq_f32(F::minimums(at), vmulq_n_f32(d, 0.0));
            for sub in block * 2..block * 2 + 2 {
                vst1q_f32(scale.add(sub * 4), d);
                vst1q_f32(offset.add(sub * 4), shift);
            }
            any = vorrq_u32(any, nonzero(shift));
        }
        vmaxvq_u32(any) != 0
    }
}

/// The fill of NVFP4: blocks of 64 signed FP4 levels, which the tile keeps
/// as they are, and a scale for every sub-block of 16. The format has no
/// offsets, and its scales are finite, so the portable fill's offsets are
/// all zero.
unsafe fn fill_nvfp4(tile: &mut Tile, rows: [*const u8; 4]) -> bool {
    const BYTES: usize = 36;
    let (q, scale, offset) = (
        tile.q.as_mut_ptr(),
        tile.scale.as_mut_ptr(),
        tile.offset.as_mut_ptr(),
    );
    // SAFETY: the caller guarantees `tile.cols / 64` blocks behind every
    // row pointer and a tile sized for them.
    unsafe {
        for block in 0..tile.cols / 64 {
            let mut scales = [vdupq_n_f32(0.0); 4];
            let mut subs = [[vdupq_n_u8(0); 4]; 4];
            for r in 0..4 {
                let p = rows[r].add(block * BYTES);
                scales[r] = nvfp4_scales(p);
                for (s, weights) in nvfp4_weights(p).into_iter().enumerate() {
                    subs[s][r] = vreinterpretq_u8_s8(weights);
                }
            }
            store_affine(scale.add(block * 16), scales, 1);
            for sub in block * 4..block * 4 + 4 {
                vst1q_f32(offset.add(sub * 4), vdupq_n_f32(0.0));
            }
            for (s, weights) in subs.into_iter().enumerate() {
                store_columns(q.add((block * 4 + s) * 64), weights);
            }
        }
    }
    false
}

/// The fill of Q1_0: blocks of 128 signs, a set bit for plus one, and one half
/// scale per block. Returns whether any offset is not zero.
unsafe fn fill_q1_0(tile: &mut Tile, rows: [*const u8; 4]) -> bool {
    const BYTES: usize = 18;
    let (q, scale, offset) = (
        tile.q.as_mut_ptr(),
        tile.scale.as_mut_ptr(),
        tile.offset.as_mut_ptr(),
    );
    let mut any = false;
    // SAFETY: the caller guarantees `tile.cols / 128` blocks behind every
    // row pointer and a tile sized for them.
    unsafe {
        let one = vdupq_n_u8(1);
        for block in 0..tile.cols / 128 {
            let at = rows.map(|row| row.add(block * BYTES));
            for run in 0..4 {
                // All ones is minus one, which a set bit takes the place of.
                let signs = at.map(|p| {
                    let [first, second] = masks_of(!word(p.add(2 + 4 * run)));
                    [vorrq_u8(first, one), vorrq_u8(second, one)]
                });
                let to = q.add((block * 8 + run * 2) * 64);
                store_columns(to, signs.map(|[first, _]| first));
                store_columns(to.add(64), signs.map(|[_, second]| second));
            }
            any |= store_block_scales(scale, offset, at, block * 8..block * 8 + 8);
        }
    }
    any
}

/// Writes the half scale at the start of each of four blocks for the sub-blocks
/// `subs` of 16 columns that they cover, and the offsets, which are zero. They
/// are computed as the portable fill computes them. Returns whether any is not
/// zero, because its scale is not a number.
#[inline(always)]
unsafe fn store_block_scales(
    scale: *mut f32,
    offset: *mut f32,
    at: [*const u8; 4],
    subs: std::ops::Range<usize>,
) -> bool {
    // SAFETY: the caller guarantees two readable bytes at each address, and
    // room for four floats for each sub-block.
    unsafe {
        let scales = halves4(at);
        let shift = vsubq_f32(vdupq_n_f32(0.0), vmulq_n_f32(scales, 0.0));
        for sub in subs {
            vst1q_f32(scale.add(sub * 4), scales);
            vst1q_f32(offset.add(sub * 4), shift);
        }
        vmaxvq_u32(nonzero(shift)) != 0
    }
}

/// The fill of Q2_0 and PQ2_0: a half scale, then `PARTS` parts of 16 bytes for
/// 64 weights, each a value of 0 to 3 that stands for one less. Returns whether
/// any offset is not zero.
unsafe fn fill_pairs<const PARTS: usize>(tile: &mut Tile, rows: [*const u8; 4]) -> bool {
    let (q, scale, offset) = (
        tile.q.as_mut_ptr(),
        tile.scale.as_mut_ptr(),
        tile.offset.as_mut_ptr(),
    );
    let mut any = false;
    // SAFETY: the caller guarantees whole blocks for `tile.cols` weights
    // behind every row pointer and a tile sized for them.
    unsafe {
        for part in 0..tile.cols / 64 {
            let at = rows.map(|row| row.add(part / PARTS * (2 + 16 * PARTS)));
            let mut subs = [[vdupq_n_u8(0); 4]; 4];
            for r in 0..4 {
                // Stored with a bias of one, which comes off the weights.
                let values = q2_0_values(at[r].add(2 + 16 * (part % PARTS)));
                for (s, values) in values.into_iter().enumerate() {
                    subs[s][r] = vsubq_u8(values, vdupq_n_u8(1));
                }
            }
            for (s, values) in subs.into_iter().enumerate() {
                store_columns(q.add((part * 4 + s) * 64), values);
            }
            any |= store_block_scales(scale, offset, at, part * 4..part * 4 + 4);
        }
    }
    any
}

/// The fill of the ternary formats: blocks with one half scale at the end.
/// Returns whether any offset is not zero.
unsafe fn fill_ternary<F: Ternary>(tile: &mut Tile, rows: [*const u8; 4]) -> bool {
    let (q, scale, offset) = (
        tile.q.as_mut_ptr(),
        tile.scale.as_mut_ptr(),
        tile.offset.as_mut_ptr(),
    );
    let mut any = false;
    // SAFETY: the caller guarantees whole blocks for `tile.cols` weights
    // behind every row pointer and a tile sized for them.
    unsafe {
        for block in 0..tile.cols / (16 * F::RUNS) {
            let at = rows.map(|row| row.add(block * F::BYTES));
            let first = block * F::RUNS;
            for run in 0..F::RUNS {
                let weights = at.map(|p| F::weights(F::digits(p, run)));
                store_columns(q.add((first + run) * 64), weights);
            }
            let scales = at.map(|p| p.add(F::BYTES - 2));
            any |= store_block_scales(scale, offset, scales, first..first + F::RUNS);
        }
    }
    any
}

/// The fill of Q4_K, and of Q5_K when `FIVE` is set. The two share their
/// scales. Q5_K adds a fifth bit to every weight.
unsafe fn fill_k4<const FIVE: bool>(tile: &mut Tile, rows: [*const u8; 4]) -> bool {
    let (bytes, nibbles_at) = if FIVE { (176, 48) } else { (144, 16) };
    let (q, scale, offset) = (
        tile.q.as_mut_ptr(),
        tile.scale.as_mut_ptr(),
        tile.offset.as_mut_ptr(),
    );
    // SAFETY: the caller guarantees `tile.cols / 256` super-blocks behind
    // every row pointer and a tile sized for them.
    unsafe {
        let low_nibble = vdupq_n_u8(0x0f);
        let sixteen = vdupq_n_u8(0x10);
        let mut any = vdupq_n_u32(0);
        for block in 0..tile.cols / 256 {
            // Eight scales and minimums per row, each for 32 weights, which
            // is two sub-blocks of 16.
            for part in 0..2 {
                let mut scales = [vdupq_n_f32(0.0); 4];
                let mut offsets = [vdupq_n_f32(0.0); 4];
                for r in 0..4 {
                    let p = rows[r].add(block * bytes);
                    let (integers, minimums) = k4_scales(p.add(4));
                    let integers = vcvtq_f32_s32(vld1q_s32(integers.as_ptr().add(part * 4)));
                    let minimums = vcvtq_f32_s32(vld1q_s32(minimums.as_ptr().add(part * 4)));
                    scales[r] = vmulq_n_f32(integers, half(p));
                    offsets[r] = vnegq_f32(vmulq_n_f32(minimums, half(p.add(2))));
                    any = vorrq_u32(any, nonzero(offsets[r]));
                }
                store_affine(scale.add((block * 16 + part * 8) * 4), scales, 2);
                store_affine(offset.add((block * 16 + part * 8) * 4), offsets, 2);
            }
            // 32 bytes hold 64 weights: the low nibbles, then the high ones.
            for pair in 0..4 {
                let mut runs = [[vdupq_n_u8(0); 4]; 4];
                for r in 0..4 {
                    let p = rows[r].add(block * bytes);
                    let first = vld1q_u8(p.add(nibbles_at + pair * 32));
                    let second = vld1q_u8(p.add(nibbles_at + pair * 32 + 16));
                    let mut weights = [
                        vandq_u8(first, low_nibble),
                        vandq_u8(second, low_nibble),
                        vshrq_n_u8::<4>(first),
                        vshrq_n_u8::<4>(second),
                    ];
                    if FIVE {
                        // Bits `2 * pair` and `2 * pair + 1` of each byte
                        // are the fifth bits of the low and high weights.
                        let fifths = [vld1q_u8(p.add(16)), vld1q_u8(p.add(32))];
                        let low_bit = vdupq_n_u8(1 << (2 * pair));
                        let high_bit = vdupq_n_u8(1 << (2 * pair + 1));
                        for side in 0..2 {
                            let low = vandq_u8(vtstq_u8(fifths[side], low_bit), sixteen);
                            let high = vandq_u8(vtstq_u8(fifths[side], high_bit), sixteen);
                            weights[side] = vorrq_u8(weights[side], low);
                            weights[2 + side] = vorrq_u8(weights[2 + side], high);
                        }
                    }
                    for (run, weights) in weights.into_iter().enumerate() {
                        runs[run][r] = weights;
                    }
                }
                for (run, weights) in runs.into_iter().enumerate() {
                    store_columns(q.add((block * 16 + pair * 4 + run) * 64), weights);
                }
            }
        }
        vmaxvq_u32(any) != 0
    }
}

/// The fill of IQ4_XS: runs of 32 weights laid out like IQ4_NL blocks, with
/// a 6-bit scale each, and signed levels, which the tile keeps as they are.
///
/// The format has no offsets, but the portable fill writes
/// `0 - 0 * scale`, which is not zero when the scale is not a number, so
/// that is what is written here too.
unsafe fn fill_iq4_xs(tile: &mut Tile, rows: [*const u8; 4]) -> bool {
    const BYTES: usize = 136;
    let (q, scale, offset) = (
        tile.q.as_mut_ptr(),
        tile.scale.as_mut_ptr(),
        tile.offset.as_mut_ptr(),
    );
    // SAFETY: the caller guarantees `tile.cols / 256` super-blocks behind
    // every row pointer and a tile sized for them.
    unsafe {
        let zero = vdupq_n_f32(0.0);
        let mut any = vdupq_n_u32(0);
        for block in 0..tile.cols / 256 {
            // Eight scales per row, each for a run of 32 weights, which is
            // two sub-blocks of 16. They are written four runs at a time.
            for part in 0..2 {
                let mut scales = [zero; 4];
                let mut offsets = [zero; 4];
                for r in 0..4 {
                    let p = rows[r].add(block * BYTES);
                    let integers = iq4_xs_scales(p);
                    let integers = vcvtq_f32_s32(vld1q_s32(integers.as_ptr().add(part * 4)));
                    scales[r] = vmulq_n_f32(integers, half(p));
                    offsets[r] = vsubq_f32(zero, vmulq_n_f32(scales[r], 0.0));
                    any = vorrq_u32(any, nonzero(offsets[r]));
                }
                store_affine(scale.add((block * 16 + part * 8) * 4), scales, 2);
                store_affine(offset.add((block * 16 + part * 8) * 4), offsets, 2);
            }
            // Each run is 16 bytes: the low nibbles are its first 16
            // weights, the high nibbles its last 16.
            for run in 0..8 {
                let mut low = [vdupq_n_u8(0); 4];
                let mut high = [vdupq_n_u8(0); 4];
                for r in 0..4 {
                    let p = rows[r].add(block * BYTES);
                    let (first, second) = nibbles(p.add(8 + run * 16));
                    low[r] = vreinterpretq_u8_s8(lookup(&quant::IQ4_NL_LEVELS, first));
                    high[r] = vreinterpretq_u8_s8(lookup(&quant::IQ4_NL_LEVELS, second));
                }
                store_columns(q.add((block * 16 + run * 2) * 64), low);
                store_columns(q.add((block * 16 + run * 2 + 1) * 64), high);
            }
        }
        vmaxvq_u32(any) != 0
    }
}

/// The fill of Q6_K. Weights are 4 low bits and 2 high bits, stored with a
/// bias of 32, which is how the tile wants them.
unsafe fn fill_q6_k(tile: &mut Tile, rows: [*const u8; 4]) -> bool {
    const BYTES: usize = 210;
    let (q, scale, offset) = (
        tile.q.as_mut_ptr(),
        tile.scale.as_mut_ptr(),
        tile.offset.as_mut_ptr(),
    );
    // SAFETY: the caller guarantees `tile.cols / 256` super-blocks behind
    // every row pointer and a tile sized for them.
    unsafe {
        let zero = vdupq_n_f32(0.0);
        let low_nibble = vdupq_n_u8(0x0f);
        let two_bits = vdupq_n_u8(3);
        let bias = vdupq_n_u8(32);
        let mut any = vdupq_n_u32(0);
        for block in 0..tile.cols / 256 {
            // Sixteen signed 8-bit scales per row, times the block's scale.
            for part in 0..4 {
                let mut scales = [zero; 4];
                let mut offsets = [zero; 4];
                for r in 0..4 {
                    let p = rows[r].add(block * BYTES);
                    let wide = vmovl_s8(vld1_s8(p.add(192 + (part / 2) * 8) as *const i8));
                    let four = if part % 2 == 0 {
                        vget_low_s16(wide)
                    } else {
                        vget_high_s16(wide)
                    };
                    scales[r] = vmulq_n_f32(vcvtq_f32_s32(vmovl_s16(four)), half(p.add(208)));
                    // Zero, computed as the portable fill computes it: the
                    // bias of 32 comes off the weights below.
                    offsets[r] = vsubq_f32(zero, vmulq_n_f32(scales[r], 0.0));
                    any = vorrq_u32(any, nonzero(offsets[r]));
                }
                store_affine(scale.add((block * 16 + part * 4) * 4), scales, 1);
                store_affine(offset.add((block * 16 + part * 4) * 4), offsets, 1);
            }
            // Each half of the block is 64 bytes of nibbles and 32 bytes of
            // high bit pairs, and unpacks to four runs of 32 weights. A
            // register holds 16 of them, so every run takes two turns.
            for part in 0..2 {
                for turn in 0..2 {
                    let mut runs = [[vdupq_n_u8(0); 4]; 4];
                    for r in 0..4 {
                        let p = rows[r].add(block * BYTES);
                        let first = vld1q_u8(p.add(part * 64 + turn * 16));
                        let second = vld1q_u8(p.add(part * 64 + 32 + turn * 16));
                        let high = vld1q_u8(p.add(128 + part * 32 + turn * 16));
                        let top = |bits: uint8x16_t| vshlq_n_u8::<4>(vandq_u8(bits, two_bits));
                        runs[0][r] = vorrq_u8(vandq_u8(first, low_nibble), top(high));
                        runs[1][r] =
                            vorrq_u8(vandq_u8(second, low_nibble), top(vshrq_n_u8::<2>(high)));
                        runs[2][r] = vorrq_u8(vshrq_n_u8::<4>(first), top(vshrq_n_u8::<4>(high)));
                        runs[3][r] = vorrq_u8(vshrq_n_u8::<4>(second), top(vshrq_n_u8::<6>(high)));
                    }
                    for (run, weights) in runs.into_iter().enumerate() {
                        store_columns(
                            q.add((block * 16 + part * 8 + run * 2 + turn) * 64),
                            weights.map(|w| vsubq_u8(w, bias)),
                        );
                    }
                }
            }
        }
        vmaxvq_u32(any) != 0
    }
}

// ---------------------------------------------------------------------------
// Instantiations
// ---------------------------------------------------------------------------

// ---------------------------------------------------------------------------
// Low-bit formats
// ---------------------------------------------------------------------------

/// Run `run` of 32 weights of a block of the low-bit format `F` (see
/// [`low`]), as signed bytes.
#[inline(always)]
unsafe fn low_run<const F: u8>(
    tables: low::Tables,
    block: *const u8,
    run: usize,
) -> [int8x16_t; 2] {
    // SAFETY: the caller guarantees a whole block and the format's tables,
    // and `run` is below 8.
    unsafe {
        match F {
            // Four runs of 2-bit weights in each 32 bytes. Q3_K has a third
            // bit for each weight, in the first 32 bytes.
            low::Q2_K | low::Q3_K => {
                let first = if F == low::Q2_K { 16 } else { 32 };
                let at = block.add(first + run / 4 * 32);
                let shift = vdupq_n_s8(-2 * (run % 4) as i8);
                let bit = vdupq_n_u8(1 << run);
                let half = |half: usize| {
                    let bytes = vld1q_u8(at.add(half * 16));
                    let two = vandq_u8(vshlq_u8(bytes, shift), vdupq_n_u8(3));
                    if F == low::Q2_K {
                        return vreinterpretq_s8_u8(two);
                    }
                    let set = vtstq_u8(vld1q_u8(block.add(half * 16)), bit);
                    vreinterpretq_s8_u8(vsubq_u8(two, vbicq_u8(vdupq_n_u8(4), set)))
                };
                [half(0), half(1)]
            }
            low::IQ1_S | low::IQ1_M => {
                let weights = four_entries(tables.grid, low::places::<F>(block, run));
                weights.map(|weights| vreinterpretq_s8_u8(weights))
            }
            low::IQ3_XXS => {
                let signs = four_entries(tables.signs, low::sign_places::<F>(block, run));
                let (places, grid) = low::iq3_places::<F>(block, run);
                signed(eight_lanes(grid, places), signs)
            }
            low::IQ3_S => {
                let signs = masks_of(low::sign_bits::<F>(block, run));
                let (places, grid) = low::iq3_places::<F>(block, run);
                negated(eight_lanes(grid, places), signs)
            }
            low::IQ2_S => {
                let weights = four_entries(tables.grid, low::places::<F>(block, run));
                negated(weights, masks_of(low::sign_bits::<F>(block, run)))
            }
            _ => {
                let weights = four_entries(tables.grid, low::places::<F>(block, run));
                let signs = four_entries(tables.signs, low::sign_places::<F>(block, run));
                signed(weights, signs)
            }
        }
    }
}

/// Four entries of a table, side by side.
#[inline(always)]
unsafe fn four_entries(table: *const u64, places: [usize; 4]) -> [uint8x16_t; 2] {
    // SAFETY: the caller guarantees the places lie inside the table.
    unsafe {
        let first = vld1q_lane_u64::<1>(
            table.add(places[1]),
            vcombine_u64(vld1_u64(table.add(places[0])), vdup_n_u64(0)),
        );
        let second = vld1q_lane_u64::<1>(
            table.add(places[3]),
            vcombine_u64(vld1_u64(table.add(places[2])), vdup_n_u64(0)),
        );
        [vreinterpretq_u8_u64(first), vreinterpretq_u8_u64(second)]
    }
}

/// Eight words of a table side by side, each loaded straight into a lane of
/// its own and joined there, without a trip through the general registers.
#[inline(always)]
unsafe fn eight_lanes(table: *const u32, places: [usize; 8]) -> [uint8x16_t; 2] {
    // SAFETY: the caller guarantees the places lie inside the table.
    unsafe {
        let one = |at: usize| vset_lane_u32::<0>(*table.add(places[at]), vdup_n_u32(0));
        let pair = |first: usize| vzip1_u32(one(first), one(first + 1));
        let four = |first: usize| vreinterpretq_u8_u32(vcombine_u32(pair(first), pair(first + 2)));
        [four(0), four(4)]
    }
}

/// Each of the four bytes of `bytes` eight times.
#[inline(always)]
unsafe fn eight_of_each(bytes: u32) -> [uint8x16_t; 2] {
    static PLACES: [u8; 32] = {
        let mut places = [0; 32];
        let mut i = 0;
        while i < 32 {
            places[i] = i as u8 / 8;
            i += 1;
        }
        places
    };
    // SAFETY: the table holds 32 bytes.
    unsafe {
        let bytes = vreinterpretq_u8_u32(vdupq_n_u32(bytes));
        let place = |half: usize| vld1q_u8(PLACES.as_ptr().add(half * 16));
        [vqtbl1q_u8(bytes, place(0)), vqtbl1q_u8(bytes, place(1))]
    }
}

/// A byte of ones for each of 32 bits that is set, and of zeros for the
/// others.
#[inline(always)]
unsafe fn masks_of(bits: u32) -> [uint8x16_t; 2] {
    // SAFETY: NEON is part of the AArch64 baseline.
    unsafe {
        let places = vreinterpretq_u8_u64(vdupq_n_u64(0x8040_2010_0804_0201));
        let [first, second] = eight_of_each(bits);
        [vtstq_u8(first, places), vtstq_u8(second, places)]
    }
}

/// The magnitudes times the factors of the table of signs, one or minus one.
#[inline(always)]
unsafe fn signed(magnitudes: [uint8x16_t; 2], signs: [uint8x16_t; 2]) -> [int8x16_t; 2] {
    // SAFETY: NEON is part of the AArch64 baseline.
    unsafe {
        let times = |half: usize| {
            vmulq_s8(
                vreinterpretq_s8_u8(magnitudes[half]),
                vreinterpretq_s8_u8(signs[half]),
            )
        };
        [times(0), times(1)]
    }
}

/// The magnitudes, negated where the masks are set.
#[inline(always)]
unsafe fn negated(magnitudes: [uint8x16_t; 2], masks: [uint8x16_t; 2]) -> [int8x16_t; 2] {
    // SAFETY: NEON is part of the AArch64 baseline.
    unsafe {
        // Negating is inverting and adding one.
        let negate = |half: usize| {
            let inverted = veorq_u8(magnitudes[half], masks[half]);
            vreinterpretq_s8_u8(vsubq_u8(inverted, masks[half]))
        };
        [negate(0), negate(1)]
    }
}

/// The row kernel of the low-bit format `F`.
///
/// The sums of four sub-blocks of 16 are added across their lanes into one
/// register and multiplied with their factors. Q2_K's minimums come off
/// through the sums of the activations. Only the block's scales are floats.
#[inline(always)]
unsafe fn low_rows<const F: u8, D: ByteDot, const V: usize>(
    row: *const u8,
    n: usize,
    acts: &[ActRef; V],
) -> [f32; V] {
    let mut total = [0.0f32; V];
    let tables = low::tables::<F>();
    // SAFETY: the caller guarantees `row` holds `n / 256` blocks and each of
    // `acts` describes `n` activations in groups of 256.
    unsafe {
        for g in 0..n / 256 {
            let block = row.add(g * low::bytes(F));
            let scales = low::scales::<F>(block);
            let mut sum = [vdupq_n_s32(0); V];
            for four in 0..4 {
                let [w0, w1] = low_run::<F>(tables, block, 2 * four);
                let [w2, w3] = low_run::<F>(tables, block, 2 * four + 1);
                let factors = vmovl_s16(vld1_s16(scales.factors.as_ptr().add(four * 4)));
                for v in 0..V {
                    let acts = acts[v].q.add(g * 256 + four * 64);
                    let act = |sub: usize| vld1q_s8(acts.add(sub * 16));
                    let sums = match low::per_run(F) {
                        // One factor for each run of 32, twice: both halves of a
                        // run go into one sum, whose two pairs of lanes take it.
                        true => {
                            let run = |first, second, sub: usize| {
                                let half = D::add_products(vdupq_n_s32(0), first, act(sub));
                                D::add_products(half, second, act(sub + 1))
                            };
                            vpaddq_s32(run(w0, w1, 0), run(w2, w3, 2))
                        }
                        false => {
                            let dot = |weights, sub: usize| {
                                D::add_products(vdupq_n_s32(0), weights, act(sub))
                            };
                            let first = vpaddq_s32(dot(w0, 0), dot(w1, 1));
                            let second = vpaddq_s32(dot(w2, 2), dot(w3, 3));
                            vpaddq_s32(first, second)
                        }
                    };
                    sum[v] = vmlaq_s32(sum[v], sums, factors);
                }
            }
            for v in 0..V {
                let mut value = scales.scale * vaddvq_s32(sum[v]) as f32;
                if F == low::Q2_K {
                    let mut weighed = vdupq_n_s32(0);
                    for four in 0..4 {
                        let sums = vld1_s16(acts[v].sums.add(g * 16 + four * 4));
                        let minimums = vld1_s16(scales.minimums.as_ptr().add(four * 4));
                        weighed = vmlal_s16(weighed, sums, minimums);
                    }
                    value -= scales.minimum * vaddvq_s32(weighed) as f32;
                }
                total[v] += value * *acts[v].scale.add(g);
            }
        }
    }
    total
}

/// [`low_rows`] for one vector, for CPUs without the dot product extension, or with a
/// product `D` that the caller vouches for.
unsafe fn row_low<const F: u8, D: ByteDot>(row: *const u8, n: usize, act: ActRef) -> f32 {
    // SAFETY: forwarded contract.
    unsafe { low_rows::<F, D, 1>(row, n, &[act])[0] }
}

/// The same with the dot product extension.
#[target_feature(enable = "dotprod")]
unsafe fn row_low_sdot<const F: u8>(row: *const u8, n: usize, act: ActRef) -> f32 {
    // SAFETY: forwarded contract.
    unsafe { low_rows::<F, Sdot, 1>(row, n, &[act])[0] }
}

/// The same for four vectors.
#[target_feature(enable = "dotprod")]
unsafe fn row4_low<const F: u8>(row: *const u8, n: usize, acts: &[ActRef; 4]) -> [f32; 4] {
    // SAFETY: forwarded contract.
    unsafe { low_rows::<F, Sdot, 4>(row, n, acts) }
}

/// Fills a tile with rows of the low-bit format `F`.
unsafe fn fill_low<const F: u8>(tile: &mut Tile, rows: [*const u8; 4]) -> bool {
    let q = tile.q.as_mut_ptr();
    let tables = low::tables::<F>();
    let mut has_offset = false;
    for block in 0..tile.cols / 256 {
        // SAFETY: the caller guarantees `tile.cols / 256` blocks behind every
        // row pointer and a tile sized for them.
        unsafe {
            let at = rows.map(|row| row.add(block * low::bytes(F)));
            for run in 0..8 {
                let mut halves = [[vdupq_n_u8(0); 4]; 2];
                for r in 0..4 {
                    let weights = low_run::<F>(tables, at[r], run);
                    halves[0][r] = vreinterpretq_u8_s8(weights[0]);
                    halves[1][r] = vreinterpretq_u8_s8(weights[1]);
                }
                for (half, weights) in halves.into_iter().enumerate() {
                    store_columns(q.add((block * 16 + run * 2 + half) * 64), weights);
                }
            }
            let scales = at.map(|row| low::scales::<F>(row));
            has_offset |= store_low_scales(tile, block, &scales, F == low::Q2_K);
        }
    }
    has_offset
}

/// Writes the scales and the offsets of block `block` of a tile of a low-bit
/// format. Only Q2_K has offsets, from its minimums. Returns true if some
/// offset is not zero. One function for all of the formats, to be small.
#[inline(never)]
unsafe fn store_low_scales(
    tile: &mut Tile,
    block: usize,
    rows: &[low::Scales; 4],
    minimums: bool,
) -> bool {
    // SAFETY: the caller guarantees that the tile has the block.
    unsafe {
        let zero = vdupq_n_f32(0.0);
        let mut any = vdupq_n_u32(0);
        for part in 0..4 {
            let mut values = [zero; 4];
            let mut offsets = [zero; 4];
            for (r, row) in rows.iter().enumerate() {
                let floats = |integers: &[i16; 16]| {
                    let four = vld1_s16(integers.as_ptr().add(part * 4));
                    vcvtq_f32_s32(vmovl_s16(four))
                };
                values[r] = vmulq_n_f32(floats(&row.factors), row.scale);
                offsets[r] = if minimums {
                    vnegq_f32(vmulq_n_f32(floats(&row.minimums), row.minimum))
                } else {
                    // Zero times a scale that is not a number is not one
                    // either, as in the portable fill.
                    vsubq_f32(zero, vmulq_n_f32(values[r], 0.0))
                };
                any = vorrq_u32(any, nonzero(offsets[r]));
            }
            let first = (block * 16 + part * 4) * 4;
            store_affine(tile.scale.as_mut_ptr().add(first), values, 1);
            store_affine(tile.offset.as_mut_ptr().add(first), offsets, 1);
        }
        vmaxvq_u32(any) != 0
    }
}

/// Defines the instances of a row kernel for any number of vectors: for one on every CPU, and
/// for one and for four on CPUs with the dot product extension. The formats of 32 weights a
/// block have another loop for one vector, see [`block_row`].
macro_rules! variants {
    ($widening:ident, $sdot:ident, $sdot4:ident, $rows:ident $(, $format:tt)?) => {
        unsafe fn $widening(row: *const u8, n: usize, act: ActRef) -> f32 {
            // SAFETY: forwarded contract.
            unsafe { $rows::<$($format,)? Widening, 1>(row, n, &[act])[0] }
        }

        #[target_feature(enable = "dotprod")]
        unsafe fn $sdot(row: *const u8, n: usize, act: ActRef) -> f32 {
            // SAFETY: forwarded contract.
            unsafe { $rows::<$($format,)? Sdot, 1>(row, n, &[act])[0] }
        }

        variants!(four $sdot4, $rows $(, $format)?);
    };
    (blocks $widening:ident, $sdot:ident, $sdot4:ident, $format:ident) => {
        unsafe fn $widening(row: *const u8, n: usize, act: ActRef) -> f32 {
            // SAFETY: forwarded contract.
            unsafe { block_row::<$format, Widening>(row, n, act) }
        }

        #[target_feature(enable = "dotprod")]
        unsafe fn $sdot(row: *const u8, n: usize, act: ActRef) -> f32 {
            // SAFETY: forwarded contract.
            unsafe { block_row::<$format, Sdot>(row, n, act) }
        }

        variants!(four $sdot4, block_rows, $format);
    };
    (four $sdot4:ident, $rows:ident $(, $format:tt)?) => {
        #[target_feature(enable = "dotprod")]
        unsafe fn $sdot4(row: *const u8, n: usize, acts: &[ActRef; 4]) -> [f32; 4] {
            // SAFETY: forwarded contract.
            unsafe { $rows::<$($format,)? Sdot, 4>(row, n, acts) }
        }
    };
}

variants!(blocks row_q4_0, row_q4_0_sdot, row4_q4_0, Q4_0);
variants!(blocks row_q4_1, row_q4_1_sdot, row4_q4_1, Q4_1);
variants!(blocks row_q5_0, row_q5_0_sdot, row4_q5_0, Q5_0);
variants!(blocks row_q5_1, row_q5_1_sdot, row4_q5_1, Q5_1);
variants!(blocks row_q8_0, row_q8_0_sdot, row4_q8_0, Q8_0);
variants!(blocks row_iq4_nl, row_iq4_nl_sdot, row4_iq4_nl, Iq4Nl);
variants!(blocks row_mxfp4, row_mxfp4_sdot, row4_mxfp4, Mxfp4);
variants!(row_iq4_xs, row_iq4_xs_sdot, row4_iq4_xs, iq4_xs_rows);
variants!(row_nvfp4, row_nvfp4_sdot, row4_nvfp4, nvfp4_rows);
variants!(row_q1_0, row_q1_0_sdot, row4_q1_0, q1_0_rows);
variants!(row_q2_0, row_q2_0_sdot, row4_q2_0, pairs_rows, 1);
variants!(row_pq2_0, row_pq2_0_sdot, row4_pq2_0, pairs_rows, 2);
variants!(row_tq1_0, row_tq1_0_sdot, row4_tq1_0, ternary_rows, Tq1_0);
variants!(row_ptq1_0, row_ptq1_0_sdot, row4_ptq1_0, ptq1_0_rows);
variants!(row_tq2_0, row_tq2_0_sdot, row4_tq2_0, ternary_rows, Tq2_0);
variants!(row_q4_k, row_q4_k_sdot, row4_q4_k, k4_rows, false);
variants!(row_q5_k, row_q5_k_sdot, row4_q5_k, k4_rows, true);
variants!(row_q6_k, row_q6_k_sdot, row4_q6_k, q6_k_rows);

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tensor::f16::f16_to_f32;

    #[test]
    fn the_conversion_instruction_matches_the_software_conversion() {
        for bits in 0..=u16::MAX {
            let bytes = bits.to_le_bytes();
            // SAFETY: two readable bytes.
            let converted = unsafe { half(bytes.as_ptr()) };
            let expected = f16_to_f32(bits);
            if expected.is_nan() {
                assert!(converted.is_nan());
            } else {
                assert_eq!(converted.to_bits(), expected.to_bits(), "half {bits:#06x}");
            }
        }
    }

    #[test]
    fn four_halves_convert_in_order() {
        let values = [0x3c00u16, 0xc000, 0x0001, 0x7bff];
        let bytes: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
        // SAFETY: eight readable bytes.
        let converted = unsafe { halves(bytes.as_ptr()) };
        let mut out = [0.0f32; 4];
        // SAFETY: `out` has room for four floats.
        unsafe { vst1q_f32(out.as_mut_ptr(), converted) };
        for (value, half) in out.iter().zip(values) {
            assert_eq!(*value, f16_to_f32(half));
        }
    }
}
