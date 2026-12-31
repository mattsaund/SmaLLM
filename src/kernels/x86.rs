//! AVX2 kernels for x86-64.
//!
//! Every kernel follows the same plan. Weights are unpacked to one byte each
//! in a 256-bit register, 32 at a time. `maddubs` multiplies them with 32
//! activation bytes and adds neighbors into 16-bit sums, and `madd` widens
//! those to 32 bits while applying the sub-block scales. Only the last step
//! of a block touches floating point.
//!
//! All functions here require AVX2, FMA and F16C. [`supported`] checks for
//! them once, and nothing else may call into this module.

// Intrinsics that only compute on registers are called outside `unsafe`
// blocks here. Compilers before Rust 1.87 declare those intrinsics unsafe
// too and would warn about every such call. Pointer reads and writes still
// sit in `unsafe` blocks with a SAFETY comment.
#![allow(unsafe_op_in_unsafe_fn)]

use std::arch::asm;
use std::arch::x86_64::*;

use super::scalar;
use super::{
    ActRef, DotQuant, DotQuant4, FloatRows, Kernels, Q4_BYTES, Q4Rows, Q8_GROUP, Q8Rows, TileDot,
    TileDot4, Vectors,
};
use crate::tensor::TensorType;
use crate::tensor::f16::{E4M3, bf16_to_f32, f16_to_f32, f32_to_f16};
use crate::tensor::low;
use crate::tensor::quant::{self, Tile};

/// Kernels for every CPU with AVX2.
pub static KERNELS: Kernels = kernels("avx2", tile_dot, tile_dot4);

/// Kernels for CPUs that also have AVX-VNNI.
pub static KERNELS_VNNI: Kernels = kernels("avx2+vnni", tile_dot_vnni, tile_dot4_vnni);

/// Kernels for CPUs that have the same instruction as a part of AVX-512.
pub static KERNELS_AVX512: Kernels = kernels("avx2+avx512vnni", tile_dot_avx512, tile_dot4_avx512);

/// Builds a kernel table. Only the tile kernels differ between them.
const fn kernels(name: &'static str, tile_dot: TileDot, tile_dot4: TileDot4) -> Kernels {
    Kernels {
        name,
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
        hadamard,
        widen_rows_q8,
        widen_rows_q4,
        gemm,
        to_panel,
        gemm_q8: None,
        quantize,
        mul_f32: mul_floats::<F32>,
        mul_f16: mul_floats::<F16>,
        mul_bf16: mul_floats::<BF16>,
        mul_f8: mul_floats::<F8>,
        lone_rows: 4,
        widen_f16: widen::<F16>,
        widen_bf16: widen::<BF16>,
        widen_f8: widen::<F8>,
        widen_q8,
        row_quant,
        row_quant4,
        tile_rows: 8,
        signed_tiles: false,
        tile_run: 4,
        tile_dot,
        tile_dot4: Some(tile_dot4),
        tile_fill,
    }
}

/// Asks the CPU about itself. A function of its own because older
/// compilers declare the instruction unsafe and newer ones do not.
unsafe fn cpuid(leaf: u32, sub_leaf: u32) -> CpuidResult {
    __cpuid_count(leaf, sub_leaf)
}

/// True when the running CPU has AVX-VNNI, which multiplies bytes and adds
/// the products in fours with one instruction. Intel has it since the 12th
/// generation Core and the N100, AMD since Zen 5.
///
/// Read from CPUID directly, because the standard library's check for it is
/// newer than the oldest compiler this crate supports. The operating system
/// already saves the registers involved when [`supported`] is true.
pub fn has_vnni() -> bool {
    // SAFETY: every x86-64 CPU has the CPUID instruction.
    unsafe { cpuid(0, 0).eax >= 7 && cpuid(7, 0).eax >= 1 && cpuid(7, 1).eax & (1 << 4) != 0 }
}

/// True when the running CPU has AVX-512's form of that instruction, for
/// registers of 256 bits. AMD has it since Zen 4, and Intel has it in the 10th
/// and 11th generation Core and in servers.
pub fn has_avx512_vnni() -> bool {
    is_x86_feature_detected!("avx512vl") && is_x86_feature_detected!("avx512vnni")
}

/// True when the running CPU has every feature these kernels use.
pub fn supported() -> bool {
    is_x86_feature_detected!("avx2")
        && is_x86_feature_detected!("fma")
        && is_x86_feature_detected!("f16c")
}

/// The row kernel for a quantized type. Formats without an AVX2 decoder
/// are decoded by the portable decoders and multiplied with AVX2. A new
/// format falls back to the scalar kernel until it is listed here.
fn row_quant(ty: TensorType) -> DotQuant {
    match ty {
        TensorType::Q4_0 => row_q4_0,
        TensorType::Q4_1 => row_q4_1,
        TensorType::Q5_0 => row_q5_0,
        TensorType::Q5_1 => row_q5_1,
        TensorType::Q8_0 => row_q8_0,
        TensorType::Q4K => row_q4_k,
        TensorType::Q5K => row_q5_k,
        TensorType::Q6K => row_q6_k,
        TensorType::Iq4Nl => row_iq4_nl,
        TensorType::Mxfp4 => row_mxfp4,
        TensorType::Q2K => row_low::<{ low::Q2_K }>,
        TensorType::Q3K => row_low::<{ low::Q3_K }>,
        TensorType::Iq4Xs => row_iq4_xs,
        TensorType::Iq3S => row_low::<{ low::IQ3_S }>,
        TensorType::Iq3Xxs => row_low::<{ low::IQ3_XXS }>,
        TensorType::Iq2S => row_low::<{ low::IQ2_S }>,
        TensorType::Iq2Xs => row_low::<{ low::IQ2_XS }>,
        TensorType::Iq2Xxs => row_low::<{ low::IQ2_XXS }>,
        TensorType::Iq1M => row_low::<{ low::IQ1_M }>,
        TensorType::Iq1S => row_low::<{ low::IQ1_S }>,
        TensorType::Tq2_0 => row_tq2_0,
        TensorType::Tq1_0 => row_tq1_0,
        TensorType::Ptq1_0 => row_ptq1_0,
        TensorType::Nvfp4 => row_nvfp4,
        TensorType::Q1_0 => row_q1_0,
        TensorType::Q2_0 => row_q2_0,
        TensorType::Pq2_0 => row_pq2_0,
        _ => scalar::row_quant(ty),
    }
}

// ---------------------------------------------------------------------------
// Float vectors
// ---------------------------------------------------------------------------

/// Adds the eight lanes of a float register.
#[target_feature(enable = "avx2,fma,f16c")]
#[inline]
unsafe fn hsum(v: __m256) -> f32 {
    let quad = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps::<1>(v));
    let pair = _mm_add_ps(quad, _mm_movehl_ps(quad, quad));
    let single = _mm_add_ss(pair, _mm_shuffle_ps::<1>(pair, pair));
    _mm_cvtss_f32(single)
}

/// See [`TileDot`] and [`TileDot4`], for tiles of 8 rows
/// and `V` vectors.
///
/// A step loads 4 columns of all 8 rows, 32 bytes, and multiplies them with
/// the same 4 activation bytes of a vector repeated in every lane. The steps
/// of a run of columns that shares its scales are added as integers, which
/// leaves one sum per row. The sums are converted to floats and scaled once:
/// after 16 columns, or after 32 where the format has one scale for them.
///
/// The weights of a step are loaded once for all vectors. Every vector takes
/// the same operations in the same order for any `V`, so its results do not
/// depend on how many vectors are met together.
#[target_feature(enable = "avx2,fma,f16c")]
#[inline]
unsafe fn tile_kernel<const FORM: u8, const V: usize>(
    tile: &Tile,
    acts: &[ActRef; V],
    sums: &[*const f32; V],
    group: usize,
    out: *mut f32,
) {
    debug_assert_eq!(tile.height, 8);
    debug_assert!(tile.signed || tile.max <= 63);
    debug_assert!(group == 32 || group == 256);
    macro_rules! walk {
        ($signed:literal, $fit:literal, $steps:literal, $runs:literal) => {
            tile_walk::<FORM, $signed, $fit, $steps, $runs, V>(tile, acts, sums, group, out)
        };
    }
    // Four vectors are worth a loop of its own for the groups that hold one
    // run of 32 columns, which is what Q4_0 has. The others share theirs.
    let single = V > 1 && group == 32;
    // SAFETY: forwarded contract.
    unsafe {
        match (tile.pairs, tile.signed) {
            (true, true) => walk!(true, 1, 8, 0),
            (false, true) => walk!(true, 1, 4, 0),
            // How many steps fit 16 bits matters without VNNI only.
            (true, false) if FORM != NONE || tile.max <= 15 => match single {
                true => walk!(false, 8, 8, 1),
                false => walk!(false, 8, 8, 0),
            },
            (true, false) => walk!(false, 4, 8, 0),
            (false, false) if FORM != NONE || tile.max <= 31 => walk!(false, 4, 4, 0),
            (false, false) => walk!(false, 2, 4, 0),
        }
    }
}

/// The loop of [`tile_kernel`] over the columns, in runs of `STEPS` steps
/// that share their scales. A group of activations holds `RUNS` of them, or
/// as many as `group` says where that is zero.
#[target_feature(enable = "avx2,fma,f16c")]
#[inline]
unsafe fn tile_walk<
    const FORM: u8,
    const SIGNED: bool,
    const FIT: usize,
    const STEPS: usize,
    const RUNS: usize,
    const V: usize,
>(
    tile: &Tile,
    acts: &[ActRef; V],
    sums: &[*const f32; V],
    group: usize,
    out: *mut f32,
) {
    let (q, scale, offset) = (tile.q.as_ptr(), tile.scale.as_ptr(), tile.offset.as_ptr());
    let runs = match RUNS {
        0 => group / (STEPS * 4),
        runs => runs,
    };
    let zero = _mm256_setzero_ps();
    let mut total = [zero; V];
    let mut run = 0;
    // SAFETY: the tile holds `cols * 8` weights and `cols / 16 * 8` scales
    // and offsets. The caller guarantees activations for `cols` elements in
    // groups of `group`, their sums when the tile has offsets, and room for
    // 8 outputs per vector. Every index below stays inside those sizes.
    unsafe {
        for g in 0..tile.cols / (runs * STEPS * 4) {
            // Runs of 16 columns take turns with two accumulators, so that
            // no addition waits for the one before.
            let mut halves = [[zero; V]; 2];
            for index in 0..runs {
                let half = if STEPS == 4 { index % 2 } else { 0 };
                let integers = run_sums::<FORM, SIGNED, FIT, STEPS, V>(q, acts, run * STEPS);
                let at = run * (STEPS / 4) * 8;
                let scales = _mm256_loadu_ps(scale.add(at));
                for v in 0..V {
                    let floats = _mm256_cvtepi32_ps(integers[v]);
                    halves[half][v] = _mm256_fmadd_ps(floats, scales, halves[half][v]);
                }
                // Signed weights that were moved up by 128 have that many
                // scales too much per activation, which is an offset too.
                let moved = SIGNED && FORM != NONE;
                if tile.has_offset || moved {
                    let mut offsets = zero;
                    if tile.has_offset {
                        offsets = _mm256_loadu_ps(offset.add(at));
                    }
                    if moved {
                        offsets = _mm256_fnmadd_ps(scales, _mm256_set1_ps(128.0), offsets);
                    }
                    for v in 0..V {
                        let sum = broadcast(sums[v].add(run));
                        halves[half][v] = _mm256_fmadd_ps(offsets, sum, halves[half][v]);
                    }
                }
                run += 1;
            }
            for v in 0..V {
                let mut partial = halves[0][v];
                if STEPS == 4 {
                    partial = _mm256_add_ps(partial, halves[1][v]);
                }
                total[v] = _mm256_fmadd_ps(partial, broadcast(acts[v].scale.add(g)), total[v]);
            }
        }
        for (v, total) in total.iter().enumerate() {
            _mm256_storeu_ps(out.add(8 * v), *total);
        }
    }
}

/// The integer sums of the `STEPS` steps from `first` on, one lane per row,
/// for each vector.
///
/// Without VNNI, `maddubs` adds the products in pairs to 16 bits, and those
/// have to be widened before they overflow. The sums of `FIT` steps fit:
/// eight for weights up to 15, four up to 31 and two up to 63. `maddubs`
/// needs one unsigned operand, so signed weights give it their magnitudes
/// and their signs go to the activations. One step of those fills 16 bits.
///
/// With VNNI, one instruction per step multiplies and adds straight into
/// 32-bit sums. It also wants unsigned weights. Signed ones are moved up by
/// 128, and [`tile_walk`] takes the surplus off.
#[target_feature(enable = "avx2,fma,f16c")]
#[inline]
unsafe fn run_sums<
    const FORM: u8,
    const SIGNED: bool,
    const FIT: usize,
    const STEPS: usize,
    const V: usize,
>(
    q: *const i8,
    acts: &[ActRef; V],
    first: usize,
) -> [__m256i; V] {
    let mut sums = [_mm256_setzero_si256(); V];
    // The weights of step `$step`, and the activations of vector `$v`.
    macro_rules! weights {
        ($step:expr) => {
            _mm256_loadu_si256(q.add((first + $step) * 32) as *const __m256i)
        };
    }
    macro_rules! four {
        ($v:expr, $step:expr) => {{
            let four = acts[$v].q.add((first + $step) * 4) as *const i32;
            _mm256_set1_epi32(four.read_unaligned())
        }};
    }
    // SAFETY: the caller guarantees the tile and every vector's activations
    // cover the steps.
    unsafe {
        if FORM != NONE {
            for step in 0..STEPS {
                let mut weights = weights!(step);
                if SIGNED {
                    weights = _mm256_xor_si256(weights, _mm256_set1_epi8(-128));
                }
                for v in 0..V {
                    sums[v] = dpbusd::<FORM>(sums[v], weights, four!(v, step));
                }
            }
            return sums;
        }
        let ones = _mm256_set1_epi16(1);
        let mut step = 0;
        while step < STEPS {
            let mut narrow = [_mm256_setzero_si256(); V];
            for k in step..step + FIT {
                let weights = weights!(k);
                for v in 0..V {
                    let pairs = match SIGNED {
                        true => {
                            let signed = _mm256_sign_epi8(four!(v, k), weights);
                            _mm256_maddubs_epi16(_mm256_abs_epi8(weights), signed)
                        }
                        false => _mm256_maddubs_epi16(weights, four!(v, k)),
                    };
                    narrow[v] = _mm256_add_epi16(narrow[v], pairs);
                }
            }
            for v in 0..V {
                sums[v] = _mm256_add_epi32(sums[v], _mm256_madd_epi16(narrow[v], ones));
            }
            step += FIT;
        }
    }
    sums
}

/// Defines the tile kernels of one form of `vpdpbusd`: for one vector and
/// for four.
macro_rules! tile_kernels {
    ($form:ident, $one:ident, $four:ident) => {
        /// See [`tile_kernel`].
        #[target_feature(enable = "avx2,fma,f16c")]
        unsafe fn $one(tile: &Tile, act: ActRef, sums: *const f32, group: usize, out: *mut f32) {
            // SAFETY: forwarded contract. A table is only chosen when the
            // CPU has its form of the instruction.
            unsafe { tile_kernel::<$form, 1>(tile, &[act], &[sums], group, out) }
        }

        /// See [`tile_kernel`].
        #[target_feature(enable = "avx2,fma,f16c")]
        unsafe fn $four(
            tile: &Tile,
            acts: &[ActRef; 4],
            sums: &[*const f32; 4],
            group: usize,
            out: *mut f32,
        ) {
            // SAFETY: as above.
            unsafe { tile_kernel::<$form, 4>(tile, acts, sums, group, out) }
        }
    };
}

tile_kernels!(NONE, tile_dot, tile_dot4);
tile_kernels!(VEX, tile_dot_vnni, tile_dot4_vnni);
tile_kernels!(EVEX, tile_dot_avx512, tile_dot4_avx512);

/// Which form of [`dpbusd`] a tile kernel uses: none, the one of AVX-VNNI or
/// the one of AVX-512.
const NONE: u8 = 0;
const VEX: u8 = 1;
const EVEX: u8 = 2;

/// The instruction `vpdpbusd`: multiplies 32 unsigned bytes of `weights` with
/// 32 signed bytes of `acts` and adds each four neighboring products to one
/// 32-bit lane of `sums`.
///
/// Written in assembly because the intrinsics for it are newer than the
/// oldest compiler this crate supports. The prefix selects the encoding of
/// `FORM`.
#[target_feature(enable = "avx2,fma,f16c")]
#[inline]
unsafe fn dpbusd<const FORM: u8>(mut sums: __m256i, weights: __m256i, acts: __m256i) -> __m256i {
    // SAFETY: the instruction only touches the three registers it is
    // given. The caller guarantees the CPU has it.
    unsafe {
        if FORM == EVEX {
            asm!(
                "{{evex}} vpdpbusd {sums}, {weights}, {acts}",
                sums = inout(ymm_reg) sums,
                weights = in(ymm_reg) weights,
                acts = in(ymm_reg) acts,
                options(pure, nomem, nostack, preserves_flags),
            );
        } else {
            asm!(
                "{{vex}} vpdpbusd {sums}, {weights}, {acts}",
                sums = inout(ymm_reg) sums,
                weights = in(ymm_reg) weights,
                acts = in(ymm_reg) acts,
                options(pure, nomem, nostack, preserves_flags),
            );
        }
    }
    sums
}

// ---------------------------------------------------------------------------
// Filling tiles
// ---------------------------------------------------------------------------

/// See [`TileFill`](super::TileFill).
///
/// Every format is unpacked 32 weights at a time for all eight rows, and the
/// eight registers are transposed straight into the tile.
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn tile_fill(tile: &mut Tile, ty: TensorType, height: usize, data: &[u8], row_bytes: usize) {
    let fill: unsafe fn(&mut Tile, [*const u8; 8]) -> bool = match ty {
        TensorType::Q4_0 => fill_q4_0,
        TensorType::Q5_0 => fill_q5_0,
        TensorType::Q8_0 => fill_q8_0,
        TensorType::Iq4Nl => fill_iq4_nl,
        TensorType::Mxfp4 => fill_mxfp4,
        TensorType::Nvfp4 => fill_nvfp4,
        TensorType::Q4_1 => fill_q4_1,
        TensorType::Q5_1 => fill_q5_1,
        TensorType::Q1_0 => fill_q1_0,
        TensorType::Q2_0 => fill_q2_0,
        TensorType::Pq2_0 => fill_pq2_0,
        TensorType::Tq1_0 => fill_tq1_0,
        TensorType::Ptq1_0 => fill_ptq1_0,
        TensorType::Tq2_0 => fill_tq2_0,
        TensorType::Q4K => fill_q4_k,
        TensorType::Q5K => fill_q5_k,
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
        _ => return tile.fill(ty, height, data, row_bytes),
    };
    if height != 8 {
        return tile.fill(ty, height, data, row_bytes);
    }
    tile.prepare(ty, 8, row_bytes, false);
    // Rows the tile lacks are read from a row of zeros, which decodes to
    // weights of zero in each of these formats, and then cleared: in some
    // formats zeros stand for other integers times a scale of zero.
    let blank = tile.blank_row(row_bytes).as_ptr();
    let mut rows = [blank; 8];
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

/// Turns eight registers of eight 32-bit lanes into their transpose: lane
/// `r` of result `k` is lane `k` of input `r`.
#[target_feature(enable = "avx2,fma,f16c")]
#[inline]
unsafe fn transpose(rows: [__m256i; 8]) -> [__m256i; 8] {
    let t0 = _mm256_unpacklo_epi32(rows[0], rows[1]);
    let t1 = _mm256_unpackhi_epi32(rows[0], rows[1]);
    let t2 = _mm256_unpacklo_epi32(rows[2], rows[3]);
    let t3 = _mm256_unpackhi_epi32(rows[2], rows[3]);
    let t4 = _mm256_unpacklo_epi32(rows[4], rows[5]);
    let t5 = _mm256_unpackhi_epi32(rows[4], rows[5]);
    let t6 = _mm256_unpacklo_epi32(rows[6], rows[7]);
    let t7 = _mm256_unpackhi_epi32(rows[6], rows[7]);
    let u0 = _mm256_unpacklo_epi64(t0, t2);
    let u1 = _mm256_unpackhi_epi64(t0, t2);
    let u2 = _mm256_unpacklo_epi64(t1, t3);
    let u3 = _mm256_unpackhi_epi64(t1, t3);
    let u4 = _mm256_unpacklo_epi64(t4, t6);
    let u5 = _mm256_unpackhi_epi64(t4, t6);
    let u6 = _mm256_unpacklo_epi64(t5, t7);
    let u7 = _mm256_unpackhi_epi64(t5, t7);
    [
        _mm256_permute2x128_si256::<0x20>(u0, u4),
        _mm256_permute2x128_si256::<0x20>(u1, u5),
        _mm256_permute2x128_si256::<0x20>(u2, u6),
        _mm256_permute2x128_si256::<0x20>(u3, u7),
        _mm256_permute2x128_si256::<0x31>(u0, u4),
        _mm256_permute2x128_si256::<0x31>(u1, u5),
        _mm256_permute2x128_si256::<0x31>(u2, u6),
        _mm256_permute2x128_si256::<0x31>(u3, u7),
    ]
}

/// Writes 32 columns of a tile: `weights[r]` holds those columns of row `r`.
#[target_feature(enable = "avx2,fma,f16c")]
#[inline]
unsafe fn store_columns(q: *mut i8, weights: [__m256i; 8]) {
    for (step, lanes) in transpose(weights).into_iter().enumerate() {
        // SAFETY: the caller guarantees room for 8 steps of 32 bytes at `q`.
        unsafe { _mm256_storeu_si256(q.add(step * 32) as *mut __m256i, lanes) };
    }
}

/// Writes one value per row for each of 8 sub-blocks: `values[r]` holds the
/// eight values of row `r`. Each is written `repeat` times, for formats
/// whose scales span more than one sub-block of 16 columns.
#[target_feature(enable = "avx2,fma,f16c")]
#[inline]
unsafe fn store_affine(out: *mut f32, values: [__m256; 8], repeat: usize) {
    let lanes = transpose(values.map(|row| _mm256_castps_si256(row)));
    for (index, lanes) in lanes.into_iter().enumerate() {
        for copy in 0..repeat {
            // SAFETY: the caller guarantees room for `8 * repeat` runs of
            // eight floats at `out`.
            unsafe {
                _mm256_storeu_ps(
                    out.add((index * repeat + copy) * 8),
                    _mm256_castsi256_ps(lanes),
                )
            };
        }
    }
}

/// Lanes that hold something other than zero, as a mask to gather with OR.
#[target_feature(enable = "avx2,fma,f16c")]
#[inline]
unsafe fn nonzero(values: __m256) -> __m256 {
    _mm256_cmp_ps::<_CMP_NEQ_UQ>(values, _mm256_setzero_ps())
}

/// The half-float scales at byte `at` of each of eight rows.
#[target_feature(enable = "avx2,fma,f16c")]
#[inline]
unsafe fn half_scales(rows: &[*const u8; 8], at: usize) -> __m256 {
    let mut halves = [0i16; 8];
    for (half, row) in halves.iter_mut().zip(rows) {
        // SAFETY: the caller guarantees two readable bytes at `at` in every
        // row.
        *half = unsafe { (row.add(at) as *const i16).read_unaligned() };
    }
    // SAFETY: eight halves are 16 readable bytes.
    _mm256_cvtph_ps(unsafe { _mm_loadu_si128(halves.as_ptr() as *const __m128i) })
}

/// The MXFP4 scales at byte `at` of each of eight rows: E8M0 exponents,
/// read the way [`quant::e8m0_half`] reads them.
#[target_feature(enable = "avx2,fma,f16c")]
#[inline]
unsafe fn e8m0_scales(rows: &[*const u8; 8], at: usize) -> __m256 {
    let mut scales = [0.0f32; 8];
    for (scale, row) in scales.iter_mut().zip(rows) {
        // SAFETY: the caller guarantees a readable byte at `at` in every
        // row.
        *scale = quant::e8m0_half(unsafe { *row.add(at) });
    }
    // SAFETY: eight floats are 32 readable bytes.
    unsafe { _mm256_loadu_ps(scales.as_ptr()) }
}

/// Defines the fill of a format with blocks of 32 weights. `$weights`
/// unpacks the block at `$p` into 32 bytes, shifted by `$bias` where the
/// format is signed. `$scales` reads the scale of each row's block, one of
/// [`half_scales`] and [`e8m0_scales`]. A format with minimums has a half of
/// them at byte `$minimum`. Returns whether any offset is not zero.
macro_rules! block32_fill {
    ($name:ident, $bytes:expr, $bias:expr, $scales:ident, |$p:ident| $weights:expr) => {
        block32_fill!($name, $bytes, $bias, $scales, None, |$p| $weights);
    };
    ($name:ident, $bytes:expr, $bias:expr, $scales:ident, $minimum:expr, |$p:ident| $weights:expr) => {
        #[target_feature(enable = "avx2,fma,f16c")]
        unsafe fn $name(tile: &mut Tile, rows: [*const u8; 8]) -> bool {
            let (q, scale, offset) = (
                tile.q.as_mut_ptr(),
                tile.scale.as_mut_ptr(),
                tile.offset.as_mut_ptr(),
            );
            let zero = _mm256_setzero_ps();
            let mut any = zero;
            // SAFETY: the caller guarantees `tile.cols / 32` blocks behind
            // every row pointer and a tile sized for them.
            unsafe {
                for block in 0..tile.cols / 32 {
                    let mut weights = [_mm256_setzero_si256(); 8];
                    for r in 0..8 {
                        let $p = rows[r].add(block * $bytes);
                        weights[r] = $weights;
                    }
                    store_columns(q.add(block * 256), weights);
                    // One scale per row, shared by both sub-blocks.
                    let scales = $scales(&rows, block * $bytes);
                    let minimum: Option<usize> = $minimum;
                    let minimums = match minimum {
                        Some(at) => half_scales(&rows, block * $bytes + at),
                        None => zero,
                    };
                    let bias = _mm256_mul_ps(_mm256_set1_ps($bias), scales);
                    let offsets = _mm256_sub_ps(minimums, bias);
                    for sub in block * 2..block * 2 + 2 {
                        _mm256_storeu_ps(scale.add(sub * 8), scales);
                        _mm256_storeu_ps(offset.add(sub * 8), offsets);
                    }
                    any = _mm256_or_ps(any, nonzero(offsets));
                }
            }
            _mm256_movemask_ps(any) != 0
        }
    };
}

block32_fill!(fill_q4_0, 18, 8.0, half_scales, |p| nibbles(p.add(2)));
block32_fill!(fill_q5_0, 22, 16.0, half_scales, |p| _mm256_or_si256(
    nibbles(p.add(6)),
    fifth_bits(p.add(2))
));
block32_fill!(fill_q4_1, 20, 0.0, half_scales, Some(2), |p| nibbles(
    p.add(4)
));
block32_fill!(fill_q5_1, 24, 0.0, half_scales, Some(2), |p| {
    _mm256_or_si256(nibbles(p.add(8)), fifth_bits(p.add(4)))
});
block32_fill!(fill_q8_0, 34, 0.0, half_scales, |p| _mm256_loadu_si256(
    p.add(2) as *const __m256i
));
// The non-linear formats look their nibbles up, and keep their signs.
block32_fill!(fill_iq4_nl, 18, 0.0, half_scales, |p| _mm256_shuffle_epi8(
    levels(&quant::IQ4_NL_LEVELS),
    nibbles(p.add(2))
));
block32_fill!(fill_mxfp4, 17, 0.0, e8m0_scales, |p| _mm256_shuffle_epi8(
    levels(&quant::MXFP4_LEVELS),
    nibbles(p.add(1))
));

/// The fill of NVFP4: blocks of 64 signed FP4 levels, which the tile keeps
/// as they are, and a scale for every sub-block of 16. The format has no
/// offsets, and its scales are finite, so the portable fill's offsets are
/// all zero.
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn fill_nvfp4(tile: &mut Tile, rows: [*const u8; 8]) -> bool {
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
            let mut first = [_mm256_setzero_si256(); 8];
            let mut second = [_mm256_setzero_si256(); 8];
            for r in 0..8 {
                let p = rows[r].add(block * BYTES);
                // Sub-blocks 0 and 2, and 1 and 3, put back in order.
                let (even, odd) = nvfp4_weights(p);
                first[r] = _mm256_permute2x128_si256::<0x20>(even, odd);
                second[r] = _mm256_permute2x128_si256::<0x31>(even, odd);
                for s in 0..4 {
                    *scale.add((block * 4 + s) * 8 + r) = quant::ue4m3_half(*p.add(s));
                }
            }
            store_columns(q.add(block * 512), first);
            store_columns(q.add(block * 512 + 256), second);
            for sub in block * 4..block * 4 + 4 {
                _mm256_storeu_ps(offset.add(sub * 8), _mm256_setzero_ps());
            }
        }
    }
    false
}

/// Defines the fill of a format with one half scale, at byte `$scale`, for
/// blocks of `$runs` times 32 weights, whose weights are minus one or more.
/// `$values` unpacks the block at `$p` to the weights plus one, 32 to a
/// register, which is how the tile wants them. Returns whether any offset is
/// not zero.
macro_rules! small_fill {
    ($name:ident, $bytes:expr, $scale:expr, $runs:expr, |$p:ident| $values:expr) => {
        #[target_feature(enable = "avx2,fma,f16c")]
        unsafe fn $name(tile: &mut Tile, rows: [*const u8; 8]) -> bool {
            let (q, scale, offset) = (
                tile.q.as_mut_ptr(),
                tile.scale.as_mut_ptr(),
                tile.offset.as_mut_ptr(),
            );
            let zero = _mm256_setzero_ps();
            let mut any = zero;
            // SAFETY: the caller guarantees `tile.cols / 32 / $runs` blocks
            // behind every row pointer and a tile sized for them.
            unsafe {
                for block in 0..tile.cols / (32 * $runs) {
                    let mut runs = [[_mm256_setzero_si256(); 8]; $runs];
                    for (r, row) in rows.iter().enumerate() {
                        let $p = row.add(block * $bytes);
                        let values: [__m256i; $runs] = $values;
                        for (run, values) in runs.iter_mut().zip(values) {
                            run[r] = values;
                        }
                    }
                    for (run, values) in runs.into_iter().enumerate() {
                        store_columns(q.add((block * $runs + run) * 256), values);
                    }
                    // One scale per row for all of the block. The offsets take
                    // the one off, as `0 - 1 * scale`, the portable fill's sum.
                    let scales = half_scales(&rows, block * $bytes + $scale);
                    let offsets = _mm256_sub_ps(zero, _mm256_mul_ps(_mm256_set1_ps(1.0), scales));
                    for sub in block * 2 * $runs..(block + 1) * 2 * $runs {
                        _mm256_storeu_ps(scale.add(sub * 8), scales);
                        _mm256_storeu_ps(offset.add(sub * 8), offsets);
                    }
                    any = _mm256_or_ps(any, nonzero(offsets));
                }
            }
            _mm256_movemask_ps(any) != 0
        }
    };
}

small_fill!(fill_q2_0, 18, 0, 2, |p| [0, 1]
    .map(|run| q2_0_values(p.add(2), run)));
small_fill!(fill_pq2_0, 34, 0, 4, |p| [0, 1, 2, 3]
    .map(|run| q2_0_values(p.add(2), run)));
// Two for a set bit, which is plus one, and zero for minus one.
small_fill!(fill_q1_0, 18, 0, 4, |p| [0, 1, 2, 3].map(|run| {
    let set = _mm256_srli_epi16::<3>(fifth_bits(p.add(2 + 4 * run)));
    _mm256_and_si256(set, _mm256_set1_epi8(2))
}));
small_fill!(fill_tq2_0, 66, 64, 8, |p| tq2_0_digits(p));
small_fill!(fill_tq1_0, 54, 52, 8, |p| tq1_0_digits(p));
small_fill!(fill_ptq1_0, 28, 26, 4, |p| ptq1_0_digits(p));

/// The scales and offsets of the Q4_K or Q5_K super-block at `p`, as
/// floats: eight of each, one per sub-block of 32 weights.
#[target_feature(enable = "avx2,fma,f16c")]
#[inline]
unsafe fn k4_affine(p: *const u8) -> (__m256, __m256) {
    // SAFETY: the caller guarantees 16 readable bytes at `p`.
    let (w0, w1, w2) = unsafe { (word(p.add(4)), word(p.add(8)), word(p.add(12))) };
    // The same unpacking as `k4_scales`, one byte per value.
    let scales_low = w0 & 0x3f3f_3f3f;
    let minimums_low = w1 & 0x3f3f_3f3f;
    let scales_high = (w2 & 0x0f0f_0f0f) | (((w0 >> 6) & 0x0303_0303) << 4);
    let minimums_high = ((w2 >> 4) & 0x0f0f_0f0f) | (((w1 >> 6) & 0x0303_0303) << 4);
    let floats = |low: u32, high: u32| {
        let bytes = _mm_set_epi64x(0, (low as u64 | (high as u64) << 32) as i64);
        _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(bytes))
    };
    // SAFETY: as above.
    let (d, dmin) = unsafe { (half(p), half(p.add(2))) };
    let scale = _mm256_mul_ps(d, floats(scales_low, scales_high));
    let minimum = _mm256_mul_ps(dmin, floats(minimums_low, minimums_high));
    (scale, _mm256_xor_ps(minimum, _mm256_set1_ps(-0.0)))
}

/// The scales and offsets of the IQ4_XS super-block at `p`, as floats: one
/// of each per run of 32 weights.
///
/// A run's scale has 4 low bits in a nibble of the bytes at `p + 4` and 2
/// high bits in the 16-bit word at `p + 2`. The format has no offsets, but
/// the portable fill writes `0 - 0 * scale`, which is not zero when the
/// scale is not a number, so that is what is written here too.
#[target_feature(enable = "avx2,fma,f16c")]
#[inline]
unsafe fn iq4_xs_affine(p: *const u8) -> (__m256, __m256) {
    // SAFETY: the caller guarantees 8 readable bytes at `p`.
    let (high, low) = unsafe { ((p.add(2) as *const u16).read_unaligned(), word(p.add(4))) };
    let low_bits = _mm256_srlv_epi32(
        _mm256_set1_epi32(low as i32),
        _mm256_setr_epi32(0, 4, 8, 12, 16, 20, 24, 28),
    );
    let high_bits = _mm256_srlv_epi32(
        _mm256_set1_epi32(high as i32),
        _mm256_setr_epi32(0, 2, 4, 6, 8, 10, 12, 14),
    );
    let bits = _mm256_or_si256(
        _mm256_and_si256(low_bits, _mm256_set1_epi32(0x0f)),
        _mm256_slli_epi32::<4>(_mm256_and_si256(high_bits, _mm256_set1_epi32(3))),
    );
    let integers = _mm256_sub_epi32(bits, _mm256_set1_epi32(32));
    // SAFETY: as above.
    let scale = _mm256_mul_ps(unsafe { half(p) }, _mm256_cvtepi32_ps(integers));
    let zero = _mm256_setzero_ps();
    (scale, _mm256_sub_ps(zero, _mm256_mul_ps(zero, scale)))
}

/// Defines the fill of a format with super-blocks of eight runs of 32
/// weights: Q4_K, Q5_K and IQ4_XS. `$affine` yields the scales and offsets
/// of the super-block at its argument, one per run, and `$weights` the low
/// and the high run of pair `$pair` of the super-block at `$p`.
macro_rules! k4_fill {
    ($name:ident, $bytes:expr, $affine:ident, |$p:ident, $pair:ident| $weights:expr) => {
        #[target_feature(enable = "avx2,fma,f16c")]
        unsafe fn $name(tile: &mut Tile, rows: [*const u8; 8]) -> bool {
            let (q, scale, offset) = (
                tile.q.as_mut_ptr(),
                tile.scale.as_mut_ptr(),
                tile.offset.as_mut_ptr(),
            );
            let mut any = _mm256_setzero_ps();
            // SAFETY: the caller guarantees `tile.cols / 256` super-blocks
            // behind every row pointer and a tile sized for them.
            unsafe {
                for block in 0..tile.cols / 256 {
                    let mut scales = [_mm256_setzero_ps(); 8];
                    let mut offsets = [_mm256_setzero_ps(); 8];
                    for r in 0..8 {
                        (scales[r], offsets[r]) = $affine(rows[r].add(block * $bytes));
                        any = _mm256_or_ps(any, nonzero(offsets[r]));
                    }
                    // Each scale covers 32 weights, two sub-blocks of 16.
                    store_affine(scale.add(block * 128), scales, 2);
                    store_affine(offset.add(block * 128), offsets, 2);
                    for $pair in 0..4 {
                        let mut low = [_mm256_setzero_si256(); 8];
                        let mut high = [_mm256_setzero_si256(); 8];
                        for r in 0..8 {
                            let $p = rows[r].add(block * $bytes);
                            (low[r], high[r]) = $weights;
                        }
                        store_columns(q.add((block * 8 + $pair * 2) * 256), low);
                        store_columns(q.add((block * 8 + $pair * 2 + 1) * 256), high);
                    }
                }
            }
            _mm256_movemask_ps(any) != 0
        }
    };
}

k4_fill!(fill_q4_k, 144, k4_affine, |p, pair| {
    let bytes = _mm256_loadu_si256(p.add(16 + pair * 32) as *const __m256i);
    let mask = _mm256_set1_epi8(0x0f);
    (
        _mm256_and_si256(bytes, mask),
        _mm256_and_si256(_mm256_srli_epi16::<4>(bytes), mask),
    )
});

k4_fill!(fill_q5_k, 176, k4_affine, |p, pair| {
    let bytes = _mm256_loadu_si256(p.add(48 + pair * 32) as *const __m256i);
    let fifth = _mm256_loadu_si256(p.add(16) as *const __m256i);
    let mask = _mm256_set1_epi8(0x0f);
    // Bits `2 * pair` and `2 * pair + 1` of each byte are the fifth bits of
    // the low and the high weight.
    let bit = |shift: usize| {
        let wanted = _mm256_set1_epi8(1 << shift);
        let is_set = _mm256_cmpeq_epi8(_mm256_and_si256(fifth, wanted), wanted);
        _mm256_and_si256(is_set, _mm256_set1_epi8(0x10))
    };
    (
        _mm256_or_si256(_mm256_and_si256(bytes, mask), bit(2 * pair)),
        _mm256_or_si256(
            _mm256_and_si256(_mm256_srli_epi16::<4>(bytes), mask),
            bit(2 * pair + 1),
        ),
    )
});

// Each run of IQ4_XS is laid out like an IQ4_NL block: 16 bytes, low
// nibbles first. A pair of runs is 32 bytes.
k4_fill!(fill_iq4_xs, 136, iq4_xs_affine, |p, pair| {
    let table = levels(&quant::IQ4_NL_LEVELS);
    (
        _mm256_shuffle_epi8(table, nibbles(p.add(8 + pair * 32))),
        _mm256_shuffle_epi8(table, nibbles(p.add(24 + pair * 32))),
    )
});

/// The fill of Q6_K. Weights are 4 low bits and 2 high bits, stored with a
/// bias of 32, which is how the tile wants them.
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn fill_q6_k(tile: &mut Tile, rows: [*const u8; 8]) -> bool {
    const BYTES: usize = 210;
    let (q, scale, offset) = (
        tile.q.as_mut_ptr(),
        tile.scale.as_mut_ptr(),
        tile.offset.as_mut_ptr(),
    );
    let zero = _mm256_setzero_ps();
    let low_mask = _mm256_set1_epi8(0x0f);
    let two_bits = _mm256_set1_epi8(3);
    let mut any = zero;
    // SAFETY: the caller guarantees `tile.cols / 256` super-blocks behind
    // every row pointer and a tile sized for them.
    unsafe {
        for block in 0..tile.cols / 256 {
            // Sixteen signed 8-bit scales per row, times the block's scale.
            for part in 0..2 {
                let mut scales = [zero; 8];
                let mut offsets = [zero; 8];
                for r in 0..8 {
                    let p = rows[r].add(block * BYTES);
                    let raw = _mm_loadl_epi64(p.add(192 + part * 8) as *const __m128i);
                    let integers = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(raw));
                    scales[r] = _mm256_mul_ps(half(p.add(208)), integers);
                    offsets[r] =
                        _mm256_sub_ps(zero, _mm256_mul_ps(_mm256_set1_ps(32.0), scales[r]));
                    any = _mm256_or_ps(any, nonzero(offsets[r]));
                }
                store_affine(scale.add((block * 16 + part * 8) * 8), scales, 1);
                store_affine(offset.add((block * 16 + part * 8) * 8), offsets, 1);
            }
            // Each half of the block is 64 bytes of nibbles and 32 bytes of
            // high bit pairs, and unpacks to four runs of 32 weights.
            for part in 0..2 {
                let mut runs = [[_mm256_setzero_si256(); 8]; 4];
                for r in 0..8 {
                    let p = rows[r].add(block * BYTES);
                    let first = _mm256_loadu_si256(p.add(part * 64) as *const __m256i);
                    let second = _mm256_loadu_si256(p.add(part * 64 + 32) as *const __m256i);
                    let high = _mm256_loadu_si256(p.add(128 + part * 32) as *const __m256i);
                    let top =
                        |shift: __m256i| _mm256_slli_epi16::<4>(_mm256_and_si256(shift, two_bits));
                    runs[0][r] = _mm256_or_si256(_mm256_and_si256(first, low_mask), top(high));
                    runs[1][r] = _mm256_or_si256(
                        _mm256_and_si256(second, low_mask),
                        top(_mm256_srli_epi16::<2>(high)),
                    );
                    runs[2][r] = _mm256_or_si256(
                        _mm256_and_si256(_mm256_srli_epi16::<4>(first), low_mask),
                        top(_mm256_srli_epi16::<4>(high)),
                    );
                    runs[3][r] = _mm256_or_si256(
                        _mm256_and_si256(_mm256_srli_epi16::<4>(second), low_mask),
                        top(_mm256_srli_epi16::<6>(high)),
                    );
                }
                for (run, weights) in runs.into_iter().enumerate() {
                    store_columns(q.add((block * 8 + part * 4 + run) * 256), weights);
                }
            }
        }
    }
    _mm256_movemask_ps(any) != 0
}

/// Dot product of two float vectors. Neither pointer needs to be aligned.
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn dot(a: *const f32, b: *const f32, n: usize) -> f32 {
    let mut acc0 = _mm256_setzero_ps();
    let mut acc1 = _mm256_setzero_ps();
    let mut acc2 = _mm256_setzero_ps();
    let mut acc3 = _mm256_setzero_ps();
    let mut i = 0;
    // SAFETY: the caller guarantees both pointers are valid for `n` reads,
    // and every access below stays under `n`.
    unsafe {
        while i + 32 <= n {
            acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(a.add(i)), _mm256_loadu_ps(b.add(i)), acc0);
            acc1 = _mm256_fmadd_ps(
                _mm256_loadu_ps(a.add(i + 8)),
                _mm256_loadu_ps(b.add(i + 8)),
                acc1,
            );
            acc2 = _mm256_fmadd_ps(
                _mm256_loadu_ps(a.add(i + 16)),
                _mm256_loadu_ps(b.add(i + 16)),
                acc2,
            );
            acc3 = _mm256_fmadd_ps(
                _mm256_loadu_ps(a.add(i + 24)),
                _mm256_loadu_ps(b.add(i + 24)),
                acc3,
            );
            i += 32;
        }
        while i + 8 <= n {
            acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(a.add(i)), _mm256_loadu_ps(b.add(i)), acc0);
            i += 8;
        }
        let mut sum = hsum(_mm256_add_ps(
            _mm256_add_ps(acc0, acc1),
            _mm256_add_ps(acc2, acc3),
        ));
        while i < n {
            sum += a.add(i).read_unaligned() * b.add(i).read_unaligned();
            i += 1;
        }
        sum
    }
}

/// `y += alpha * x`.
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn axpy(alpha: f32, x: *const f32, y: *mut f32, n: usize) {
    let factor = _mm256_set1_ps(alpha);
    let mut i = 0;
    // SAFETY: the caller guarantees `x` is valid for `n` reads and `y` for
    // `n` writes.
    unsafe {
        // Four vectors a step, all loaded before any is stored, as on NEON.
        while i + 32 <= n {
            let load = |at: usize| (_mm256_loadu_ps(x.add(at)), _mm256_loadu_ps(y.add(at)));
            let parts = [load(i), load(i + 8), load(i + 16), load(i + 24)];
            for (k, (xs, ys)) in parts.into_iter().enumerate() {
                _mm256_storeu_ps(y.add(i + 8 * k), _mm256_fmadd_ps(factor, xs, ys));
            }
            i += 32;
        }
        while i + 8 <= n {
            let updated =
                _mm256_fmadd_ps(factor, _mm256_loadu_ps(x.add(i)), _mm256_loadu_ps(y.add(i)));
            _mm256_storeu_ps(y.add(i), updated);
            i += 8;
        }
        while i < n {
            *y.add(i) += alpha * *x.add(i);
            i += 1;
        }
    }
}

/// Eight elements of [`scan_row`], whose products join `sum`.
#[target_feature(enable = "avx2,fma,f16c")]
#[inline]
unsafe fn scan_step(
    row: *mut f32,
    x: *const f32,
    y: *const f32,
    decay: __m256,
    gain: __m256,
    sum: __m256,
) -> __m256 {
    // SAFETY: the caller guarantees eight elements at each pointer.
    unsafe {
        let kept = _mm256_mul_ps(decay, _mm256_loadu_ps(row));
        let new = _mm256_fmadd_ps(gain, _mm256_loadu_ps(x), kept);
        _mm256_storeu_ps(row, new);
        _mm256_fmadd_ps(new, _mm256_loadu_ps(y), sum)
    }
}

/// `row = row * decay + gain * x`, returning the new `row . y`.
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn scan_row(
    row: *mut f32,
    x: *const f32,
    y: *const f32,
    decay: f32,
    gain: f32,
    n: usize,
) -> f32 {
    let (decays, gains) = (_mm256_set1_ps(decay), _mm256_set1_ps(gain));
    let mut acc = [_mm256_setzero_ps(); 4];
    let mut i = 0;
    // SAFETY: the caller guarantees `row` is valid for `n` writes, `x` and
    // `y` for `n` reads, and every access below stays under `n`.
    unsafe {
        while i + 32 <= n {
            for (lane, sum) in acc.iter_mut().enumerate() {
                let at = i + 8 * lane;
                *sum = scan_step(row.add(at), x.add(at), y.add(at), decays, gains, *sum);
            }
            i += 32;
        }
        while i + 8 <= n {
            acc[0] = scan_step(row.add(i), x.add(i), y.add(i), decays, gains, acc[0]);
            i += 8;
        }
        let [a, b, c, d] = acc;
        let mut sum = hsum(_mm256_add_ps(_mm256_add_ps(a, b), _mm256_add_ps(c, d)));
        while i < n {
            *row.add(i) = *row.add(i) * decay + gain * *x.add(i);
            sum += *row.add(i) * *y.add(i);
            i += 1;
        }
        sum
    }
}

// ---------------------------------------------------------------------------
// Attention
// ---------------------------------------------------------------------------

/// Scores `n` rows against `G` queries. Each row is loaded once and shared
/// by the queries, which is what makes grouped-query attention cheap.
#[target_feature(enable = "avx2,fma,f16c")]
#[inline]
unsafe fn dot_rows_group<const G: usize>(
    queries: *const f32,
    rows: *const f32,
    n: usize,
    len: usize,
    scores: *mut f32,
    stride: usize,
) {
    // SAFETY: the caller guarantees `G` queries and `n` rows of `len`
    // floats, and `G` score runs `stride` apart with room for `n` scores.
    unsafe {
        for j in 0..n {
            let row = rows.add(j * len);
            let mut acc = [_mm256_setzero_ps(); G];
            let mut i = 0;
            while i + 8 <= len {
                let values = _mm256_loadu_ps(row.add(i));
                for (g, acc) in acc.iter_mut().enumerate() {
                    *acc = _mm256_fmadd_ps(values, _mm256_loadu_ps(queries.add(g * len + i)), *acc);
                }
                i += 8;
            }
            for (g, acc) in acc.iter().enumerate() {
                let mut sum = hsum(*acc);
                for t in i..len {
                    sum += *row.add(t) * *queries.add(g * len + t);
                }
                *scores.add(g * stride + j) = sum;
            }
        }
    }
}

/// See [`Kernels::dot_rows`]. Queries are taken four at a time.
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn dot_rows(
    queries: *const f32,
    n_queries: usize,
    rows: *const f32,
    n: usize,
    len: usize,
    scores: *mut f32,
    stride: usize,
) {
    let mut h = 0;
    // SAFETY: forwarded contract, one group of queries at a time.
    unsafe {
        while h < n_queries {
            let (q, s) = (queries.add(h * len), scores.add(h * stride));
            match n_queries - h {
                1 => dot_rows_group::<1>(q, rows, n, len, s, stride),
                2 => dot_rows_group::<2>(q, rows, n, len, s, stride),
                3 => dot_rows_group::<3>(q, rows, n, len, s, stride),
                _ => dot_rows_group::<4>(q, rows, n, len, s, stride),
            }
            h += 4;
        }
    }
}

/// Adds the weighted rows to `G` outputs, `8 * K` floats at a time. The
/// partial outputs live in registers across all rows, so no row waits on a
/// store from the row before it.
#[target_feature(enable = "avx2,fma,f16c")]
#[inline]
unsafe fn mix_rows_block<const G: usize, const K: usize>(
    weights: *const f32,
    rows: *const f32,
    n: usize,
    len: usize,
    outs: *mut f32,
    stride: usize,
) {
    // SAFETY: the caller guarantees `G` outputs with `8 * K` writable floats
    // at `outs + g * len`, `n` rows with `8 * K` readable floats at
    // `rows + j * len`, and `G` weight runs `stride` apart.
    unsafe {
        let mut acc = [[_mm256_setzero_ps(); K]; G];
        for (g, out) in acc.iter_mut().enumerate() {
            for (k, part) in out.iter_mut().enumerate() {
                *part = _mm256_loadu_ps(outs.add(g * len + k * 8));
            }
        }
        for j in 0..n {
            let row = rows.add(j * len);
            let mut values = [_mm256_setzero_ps(); K];
            for (k, value) in values.iter_mut().enumerate() {
                *value = _mm256_loadu_ps(row.add(k * 8));
            }
            for (g, out) in acc.iter_mut().enumerate() {
                let weight = broadcast(weights.add(g * stride + j));
                for (part, value) in out.iter_mut().zip(&values) {
                    *part = _mm256_fmadd_ps(weight, *value, *part);
                }
            }
        }
        for (g, out) in acc.iter().enumerate() {
            for (k, part) in out.iter().enumerate() {
                _mm256_storeu_ps(outs.add(g * len + k * 8), *part);
            }
        }
    }
}

/// See [`Kernels::mix_rows`]. Outputs are taken three at a time and 32
/// floats at a time, which fills the sixteen registers.
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn mix_rows(
    weights: *const f32,
    n_queries: usize,
    rows: *const f32,
    n: usize,
    len: usize,
    outs: *mut f32,
    stride: usize,
) {
    let mut h = 0;
    // SAFETY: forwarded contract. Each call covers a block of columns of a
    // group of outputs, so the pointers are offset by the block's start.
    unsafe {
        while h < n_queries {
            let group = (n_queries - h).min(3);
            let (w, o) = (weights.add(h * stride), outs.add(h * len));
            let mut i = 0;
            while i + 32 <= len {
                match group {
                    1 => mix_rows_block::<1, 4>(w, rows.add(i), n, len, o.add(i), stride),
                    2 => mix_rows_block::<2, 4>(w, rows.add(i), n, len, o.add(i), stride),
                    _ => mix_rows_block::<3, 4>(w, rows.add(i), n, len, o.add(i), stride),
                }
                i += 32;
            }
            while i + 8 <= len {
                match group {
                    1 => mix_rows_block::<1, 1>(w, rows.add(i), n, len, o.add(i), stride),
                    2 => mix_rows_block::<2, 1>(w, rows.add(i), n, len, o.add(i), stride),
                    _ => mix_rows_block::<3, 1>(w, rows.add(i), n, len, o.add(i), stride),
                }
                i += 8;
            }
            // The last few columns, one float at a time.
            for g in 0..group {
                for j in 0..n {
                    let weight = *w.add(g * stride + j);
                    for t in i..len {
                        *o.add(g * len + t) += weight * *rows.add(j * len + t);
                    }
                }
            }
            h += group;
        }
    }
}

/// Eight 16-bit floats at `p`, widened to 32 bits by F16C.
#[target_feature(enable = "avx2,fma,f16c")]
#[inline]
unsafe fn load_halves(p: *const u16) -> __m256 {
    // SAFETY: the caller guarantees eight readable halves at `p`.
    unsafe { _mm256_cvtph_ps(_mm_loadu_si128(p.cast())) }
}

/// [`dot_rows_group`] with rows of 16-bit floats.
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn dot_rows_half_group<const G: usize>(
    queries: *const f32,
    rows: *const u16,
    n: usize,
    len: usize,
    scores: *mut f32,
    stride: usize,
) {
    // SAFETY: as in `dot_rows_group`, with `n` rows of `len` halves.
    unsafe {
        for j in 0..n {
            let row = rows.add(j * len);
            let mut acc = [_mm256_setzero_ps(); G];
            let mut i = 0;
            while i + 8 <= len {
                let values = load_halves(row.add(i));
                for (g, acc) in acc.iter_mut().enumerate() {
                    *acc = _mm256_fmadd_ps(values, _mm256_loadu_ps(queries.add(g * len + i)), *acc);
                }
                i += 8;
            }
            for (g, acc) in acc.iter().enumerate() {
                let mut sum = hsum(*acc);
                for t in i..len {
                    sum += f16_to_f32(*row.add(t)) * *queries.add(g * len + t);
                }
                *scores.add(g * stride + j) = sum;
            }
        }
    }
}

/// See [`Kernels::dot_rows_any`]. Queries are taken four at a time.
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn dot_rows_half(
    queries: *const f32,
    n_queries: usize,
    rows: *const u16,
    n: usize,
    len: usize,
    scores: *mut f32,
    stride: usize,
) {
    let mut h = 0;
    // SAFETY: forwarded contract, one group of queries at a time.
    unsafe {
        while h < n_queries {
            let (q, s) = (queries.add(h * len), scores.add(h * stride));
            match n_queries - h {
                1 => dot_rows_half_group::<1>(q, rows, n, len, s, stride),
                2 => dot_rows_half_group::<2>(q, rows, n, len, s, stride),
                3 => dot_rows_half_group::<3>(q, rows, n, len, s, stride),
                _ => dot_rows_half_group::<4>(q, rows, n, len, s, stride),
            }
            h += 4;
        }
    }
}

/// Eight 8-bit integers as floats.
#[target_feature(enable = "avx2,fma,f16c")]
#[inline]
unsafe fn load_i8(p: *const i8) -> __m256 {
    // SAFETY: the caller guarantees eight readable integers at `p`.
    unsafe { _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(p.cast()))) }
}

/// [`scalar::product_q8_impl`] with 32 integers at a time.
#[target_feature(enable = "avx2,fma,f16c")]
#[inline]
unsafe fn product_q8(query: &[i8], factors: &[f32], row: *const i8, scales: *const f32) -> f32 {
    let whole = query.len() / Q8_GROUP;
    let ones = _mm256_set1_epi16(1);
    let mut acc = _mm256_setzero_ps();
    // SAFETY: the caller guarantees a row as long as the query, and a scale
    // for every group of it.
    unsafe {
        for (group, &factor) in factors[..whole].iter().enumerate() {
            let at = group * Q8_GROUP;
            let q = _mm256_loadu_si256(query.as_ptr().add(at).cast());
            let r = _mm256_loadu_si256(row.add(at).cast());
            // `maddubs` takes unsigned bytes on one side, so the query's
            // signs move to the row. Two products of 127 times 127 fit into
            // 16 bits.
            let pairs = _mm256_maddubs_epi16(_mm256_abs_epi8(q), _mm256_sign_epi8(r, q));
            let sums = _mm256_cvtepi32_ps(_mm256_madd_epi16(pairs, ones));
            acc = _mm256_fmadd_ps(sums, _mm256_set1_ps(factor * *scales.add(group)), acc);
        }
        match whole * Q8_GROUP == query.len() {
            true => hsum(acc),
            false => hsum(acc) + scalar::product_q8_impl(query, factors, row, scales, whole),
        }
    }
}

/// See [`Kernels::dot_rows_any`], for rows of 8-bit integers.
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn dot_rows_q8(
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
            |query, factors, row, scales| product_q8(query, factors, row, scales),
        )
    }
}

/// Adds the weighted rows' integers from element `at` on to `G` outputs,
/// `8 * K` of them, which are all of one group.
#[target_feature(enable = "avx2,fma,f16c")]
#[inline]
unsafe fn mix_rows_q8_block<const G: usize, const K: usize>(
    weights: *const f32,
    rows: &Q8Rows,
    [len, at]: [usize; 2],
    outs: *mut f32,
    stride: usize,
) {
    let groups = len.div_ceil(Q8_GROUP);
    // SAFETY: as in `mix_rows_block`, with rows of integers and a scale for
    // every group of each.
    unsafe {
        let mut acc = [[_mm256_setzero_ps(); K]; G];
        for (g, out) in acc.iter_mut().enumerate() {
            for (k, part) in out.iter_mut().enumerate() {
                *part = _mm256_loadu_ps(outs.add(g * len + at + k * 8));
            }
        }
        for j in 0..rows.n {
            let row = rows.values.add(j * len + at);
            let scale = *rows.scales.add(j * groups + at / Q8_GROUP);
            let mut values = [_mm256_setzero_ps(); K];
            for (k, value) in values.iter_mut().enumerate() {
                *value = load_i8(row.add(k * 8));
            }
            for (g, out) in acc.iter_mut().enumerate() {
                let weight = _mm256_set1_ps(*weights.add(g * stride + j) * scale);
                for (part, value) in out.iter_mut().zip(&values) {
                    *part = _mm256_fmadd_ps(weight, *value, *part);
                }
            }
        }
        for (g, out) in acc.iter().enumerate() {
            for (k, part) in out.iter().enumerate() {
                _mm256_storeu_ps(outs.add(g * len + at + k * 8), *part);
            }
        }
    }
}

/// See [`Kernels::mix_rows_any`]. Outputs are taken three at a time, and a
/// group of elements at a time, whose sums stay in registers across rows.
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn mix_rows_q8(
    weights: *const f32,
    n_queries: usize,
    rows: &Q8Rows,
    len: usize,
    outs: *mut f32,
    stride: usize,
) {
    let groups = len.div_ceil(Q8_GROUP);
    // SAFETY: forwarded contract. The blocks cover the whole groups and the
    // eights of the last one, and the tail the rest.
    unsafe {
        let mut h = 0;
        while h < n_queries {
            let (w, o) = (weights.add(h * stride), outs.add(h * len));
            let mut at = 0;
            while at + 8 <= len {
                let whole = at % Q8_GROUP == 0 && at + Q8_GROUP <= len;
                match (n_queries - h, whole) {
                    (1, true) => mix_rows_q8_block::<1, 4>(w, rows, [len, at], o, stride),
                    (2, true) => mix_rows_q8_block::<2, 4>(w, rows, [len, at], o, stride),
                    (_, true) => mix_rows_q8_block::<3, 4>(w, rows, [len, at], o, stride),
                    (1, _) => mix_rows_q8_block::<1, 1>(w, rows, [len, at], o, stride),
                    (2, _) => mix_rows_q8_block::<2, 1>(w, rows, [len, at], o, stride),
                    (_, _) => mix_rows_q8_block::<3, 1>(w, rows, [len, at], o, stride),
                }
                at += if whole { Q8_GROUP } else { 8 };
            }
            for g in 0..(n_queries - h).min(3) {
                for j in 0..rows.n {
                    for t in at..len {
                        let scale = *rows.scales.add(j * groups + t / Q8_GROUP);
                        let weight = *w.add(g * stride + j) * scale;
                        *o.add(g * len + t) += weight * *rows.values.add(j * len + t) as f32;
                    }
                }
            }
            h += 3;
        }
    }
}

/// [`scalar::unpack_q4`] with a group at a time.
#[target_feature(enable = "avx2,fma,f16c")]
#[inline]
unsafe fn unpack_q4(packed: *const u8, groups: usize, out: *mut i8) {
    let (low, eight) = (_mm256_set1_epi8(15), _mm256_set1_epi8(8));
    for group in 0..groups {
        // SAFETY: the caller guarantees `groups` packed groups, and room for
        // their integers.
        unsafe {
            let bytes = _mm_loadu_si128(packed.add(group * Q4_BYTES).cast());
            let both = _mm256_set_m128i(_mm_srli_epi16::<4>(bytes), bytes);
            let integers = _mm256_sub_epi8(_mm256_and_si256(both, low), eight);
            _mm256_storeu_si256(out.add(group * Q8_GROUP).cast(), integers);
        }
    }
}

/// See [`Kernels::dot_rows_any`], for rows of 4-bit integers.
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn dot_rows_q4(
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
            |packed, groups, out| unpack_q4(packed, groups, out),
            |query, factors, row, scales| product_q8(query, factors, row, scales),
        )
    }
}

/// See [`Kernels::mix_rows_any`], for rows of 4-bit integers.
#[target_feature(enable = "avx2,fma,f16c")]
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
            |packed, groups, out| unpack_q4(packed, groups, out),
            |weights, some| mix_rows_q8(weights, n_queries, some, len, outs, stride),
        )
    }
}

/// [`mix_rows_block`] with rows of 16-bit floats.
#[target_feature(enable = "avx2,fma,f16c")]
#[inline]
unsafe fn mix_rows_half_block<const G: usize, const K: usize>(
    weights: *const f32,
    rows: *const u16,
    n: usize,
    len: usize,
    outs: *mut f32,
    stride: usize,
) {
    // SAFETY: as in `mix_rows_block`, with rows of halves.
    unsafe {
        let mut acc = [[_mm256_setzero_ps(); K]; G];
        for (g, out) in acc.iter_mut().enumerate() {
            for (k, part) in out.iter_mut().enumerate() {
                *part = _mm256_loadu_ps(outs.add(g * len + k * 8));
            }
        }
        for j in 0..n {
            let row = rows.add(j * len);
            let mut values = [_mm256_setzero_ps(); K];
            for (k, value) in values.iter_mut().enumerate() {
                *value = load_halves(row.add(k * 8));
            }
            for (g, out) in acc.iter_mut().enumerate() {
                let weight = broadcast(weights.add(g * stride + j));
                for (part, value) in out.iter_mut().zip(&values) {
                    *part = _mm256_fmadd_ps(weight, *value, *part);
                }
            }
        }
        for (g, out) in acc.iter().enumerate() {
            for (k, part) in out.iter().enumerate() {
                _mm256_storeu_ps(outs.add(g * len + k * 8), *part);
            }
        }
    }
}

/// See [`Kernels::mix_rows_any`]. Laid out like [`mix_rows`].
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn mix_rows_half(
    weights: *const f32,
    n_queries: usize,
    rows: *const u16,
    n: usize,
    len: usize,
    outs: *mut f32,
    stride: usize,
) {
    let mut h = 0;
    // SAFETY: forwarded contract, as in `mix_rows`.
    unsafe {
        while h < n_queries {
            let group = (n_queries - h).min(3);
            let (w, o) = (weights.add(h * stride), outs.add(h * len));
            let mut i = 0;
            while i + 32 <= len {
                match group {
                    1 => mix_rows_half_block::<1, 4>(w, rows.add(i), n, len, o.add(i), stride),
                    2 => mix_rows_half_block::<2, 4>(w, rows.add(i), n, len, o.add(i), stride),
                    _ => mix_rows_half_block::<3, 4>(w, rows.add(i), n, len, o.add(i), stride),
                }
                i += 32;
            }
            while i + 8 <= len {
                match group {
                    1 => mix_rows_half_block::<1, 1>(w, rows.add(i), n, len, o.add(i), stride),
                    2 => mix_rows_half_block::<2, 1>(w, rows.add(i), n, len, o.add(i), stride),
                    _ => mix_rows_half_block::<3, 1>(w, rows.add(i), n, len, o.add(i), stride),
                }
                i += 8;
            }
            for g in 0..group {
                for j in 0..n {
                    let weight = *w.add(g * stride + j);
                    for t in i..len {
                        *o.add(g * len + t) += weight * f16_to_f32(*rows.add(j * len + t));
                    }
                }
            }
            h += group;
        }
    }
}

/// See [`Kernels::to_half`]. F16C rounds to nearest, ties to even, as the
/// portable conversion does.
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn to_half(x: *const f32, out: *mut u16, n: usize) {
    let mut i = 0;
    // SAFETY: the caller guarantees `n` reads and `n` writes.
    unsafe {
        while i + 8 <= n {
            let halves = _mm256_cvtps_ph::<_MM_FROUND_TO_NEAREST_INT>(_mm256_loadu_ps(x.add(i)));
            _mm_storeu_si128(out.add(i).cast(), halves);
            i += 8;
        }
        for t in i..n {
            *out.add(t) = f32_to_f16(*x.add(t));
        }
    }
}

// The element-wise kernels reuse the portable loops. Compiled here with AVX2
// enabled, the compiler vectorizes them eight floats at a time.

#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn decay_row(row: *mut f32, decays: *const f32, x: *const f32, n: usize) -> f32 {
    // SAFETY: forwarded contract.
    unsafe { scalar::decay_row_impl(row, decays, x, n) }
}

/// The portable loop of [`Kernels::selective_step`] on eight lanes, with the
/// exponential's polynomial in vectors: about twice as fast as on plain
/// x86-64's four.
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn selective_step(
    state: *mut f32,
    rates: *const f32,
    deltas: *const f32,
    inputs: *const f32,
    sums: *mut f32,
    bc: [f32; 2],
    n: usize,
) {
    // SAFETY: forwarded contract.
    unsafe { scalar::selective_step_impl(state, rates, deltas, inputs, sums, bc, n) }
}

#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn sum_squares(x: *const f32, n: usize) -> f32 {
    // SAFETY: forwarded contract.
    unsafe { scalar::sum_squares_impl(x, n) }
}

#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn silu_mul(gate: *mut f32, up: *const f32, n: usize) {
    // SAFETY: forwarded contract.
    unsafe { scalar::silu_mul_impl(gate, up, n) }
}

#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn gelu_mul(gate: *mut f32, up: *const f32, n: usize) {
    // SAFETY: forwarded contract.
    unsafe { scalar::gelu_mul_impl(gate, up, n) }
}

#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn gelu_exact(x: *mut f32, n: usize) {
    // SAFETY: forwarded contract.
    unsafe { scalar::gelu_exact_impl(x, n) }
}

/// See [`Kernels::softmax`].
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn softmax(x: *mut f32, n: usize) {
    // SAFETY: the caller guarantees `n` floats behind the pointer.
    unsafe {
        let (_, sum) = softmax_part(x, n, f32::NEG_INFINITY);
        let inverse = 1.0 / sum;
        for value in std::slice::from_raw_parts_mut(x, n) {
            *value *= inverse;
        }
    }
}

/// See [`Kernels::softmax_part`]. What is left after the last eight scores
/// is filled up with hidden ones, so scores hidden at the end change nothing
/// about the others.
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn softmax_part(x: *mut f32, n: usize, top: f32) -> (f32, f32) {
    let whole = n / 8 * 8;
    // SAFETY: the caller guarantees `n` floats behind the pointer.
    unsafe {
        let mut rest = [f32::NEG_INFINITY; 8];
        rest[..n - whole].copy_from_slice(std::slice::from_raw_parts(x.add(whole), n - whole));
        // The highest score. An operand that is not a number is passed over
        // when it comes first.
        let mut high = [_mm256_max_ps(_mm256_loadu_ps(rest.as_ptr()), _mm256_set1_ps(top)); 2];
        for i in (0..whole).step_by(8) {
            let place = &mut high[i / 8 % 2];
            *place = _mm256_max_ps(_mm256_loadu_ps(x.add(i)), *place);
        }
        let high = _mm256_max_ps(high[0], high[1]);
        let high = _mm_max_ps(
            _mm256_castps256_ps128(high),
            _mm256_extractf128_ps::<1>(high),
        );
        let high = _mm_max_ps(high, _mm_movehl_ps(high, high));
        let high = _mm_cvtss_f32(_mm_max_ss(high, _mm_shuffle_ps::<1>(high, high)));

        let shift = _mm256_set1_ps(high);
        let mut sums = _mm256_setzero_ps();
        for i in (0..whole).step_by(8) {
            let power = softmax_power8(_mm256_sub_ps(_mm256_loadu_ps(x.add(i)), shift));
            _mm256_storeu_ps(x.add(i), power);
            sums = _mm256_add_ps(sums, power);
        }
        if whole < n {
            let power = softmax_power8(_mm256_sub_ps(_mm256_loadu_ps(rest.as_ptr()), shift));
            sums = _mm256_add_ps(sums, power);
            _mm256_storeu_ps(rest.as_mut_ptr(), power);
            std::slice::from_raw_parts_mut(x.add(whole), n - whole)
                .copy_from_slice(&rest[..n - whole]);
        }
        (high, hsum(sums))
    }
}

/// [`scalar::softmax_power`] on eight lanes, for numbers that are not above
/// zero. With fused multiply-adds, and a polynomial fitted to the range of
/// the rest, whose relative error stays under 1e-7 with a term less than the
/// series of `exp` needs.
#[target_feature(enable = "avx2,fma,f16c")]
#[inline]
unsafe fn softmax_power8(x: __m256) -> __m256 {
    const LOG2_E: f32 = std::f32::consts::LOG2_E;
    const LN2_HIGH: f32 = 0.693_145_75;
    const LN2_LOW: f32 = 1.428_606_8e-6;
    // Rounds to a whole number, which is then in the low bits.
    const ROUND: f32 = 12_582_912.0;
    let round = _mm256_set1_ps(ROUND);
    let shifted = _mm256_fmadd_ps(x, _mm256_set1_ps(LOG2_E), round);
    let k = _mm256_sub_ps(shifted, round);
    let r = _mm256_fnmadd_ps(k, _mm256_set1_ps(LN2_HIGH), x);
    let r = _mm256_fnmadd_ps(k, _mm256_set1_ps(LN2_LOW), r);
    let mut p = _mm256_set1_ps(8.297_584e-3);
    for c in [
        4.191_587_5e-2,
        1.666_757_8e-1,
        4.999_889e-1,
        9.999_997e-1,
        1.000_000_1,
    ] {
        p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(c));
    }
    // Times `2^k`: the exponent grows by `k`, whose bits above the low ones
    // are shifted out.
    let k = _mm256_slli_epi32::<23>(_mm256_castps_si256(shifted));
    let power = _mm256_castsi256_ps(_mm256_add_epi32(_mm256_castps_si256(p), k));
    let far = _mm256_cmp_ps::<_CMP_LT_OQ>(x, _mm256_set1_ps(scalar::SOFTMAX_END));
    _mm256_andnot_ps(far, power)
}

#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn to_q8(values: &[f32], scales: &mut [f32], out: &mut [i8], rotation: usize) {
    scalar::to_q8_impl(values, scales, out, rotation);
}

#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn to_q4(values: &[f32], scales: &mut [u16], out: &mut [u8]) {
    scalar::to_q4_impl(values, scales, out);
}

#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn widen_rows_q4(rows: &Q4Rows, len: usize, out: *mut f32) {
    // SAFETY: forwarded contract.
    unsafe { scalar::widen_rows_q4_impl(rows, len, out) }
}

#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn hadamard(values: &mut [f32], block: usize, factor: f32) {
    scalar::hadamard_any(values, block, factor);
}

#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn widen_rows_q8(rows: &Q8Rows, len: usize, out: *mut f32) {
    // SAFETY: forwarded contract.
    unsafe { scalar::widen_rows_q8_impl(rows, len, out) }
}

/// See [`Kernels::gemm`]. Each row's sixteen sums stay in two registers
/// through the whole depth, so six rows take twelve of the sixteen, and
/// each step loads the panel's two vectors once for all of them.
#[allow(clippy::too_many_arguments)]
#[target_feature(enable = "avx2,fma,f16c")]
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
#[target_feature(enable = "avx2,fma,f16c")]
#[inline]
unsafe fn gemm_rows<const R: usize>(at: GemmAt) {
    let (a, a_stride, (panel, step), depth, c, c_stride, cols) = at;
    // SAFETY: the caller guarantees `R` rows of `a` and `c` and a panel of
    // `depth` steps of 16 floats, `step` apart.
    unsafe {
        let mut sums = [[_mm256_setzero_ps(); 2]; R];
        for k in 0..depth {
            let step = panel.add(k * step);
            let (low, high) = (_mm256_loadu_ps(step), _mm256_loadu_ps(step.add(8)));
            for (i, sums) in sums.iter_mut().enumerate() {
                let x = _mm256_broadcast_ss(&*a.add(i * a_stride + k));
                sums[0] = _mm256_fmadd_ps(x, low, sums[0]);
                sums[1] = _mm256_fmadd_ps(x, high, sums[1]);
            }
        }
        for (i, sums) in sums.iter().enumerate() {
            let out = c.add(i * c_stride);
            if cols == 16 {
                _mm256_storeu_ps(out, _mm256_add_ps(_mm256_loadu_ps(out), sums[0]));
                let high = out.add(8);
                _mm256_storeu_ps(high, _mm256_add_ps(_mm256_loadu_ps(high), sums[1]));
                continue;
            }
            let mut lanes = [0.0f32; 16];
            _mm256_storeu_ps(lanes.as_mut_ptr(), sums[0]);
            _mm256_storeu_ps(lanes.as_mut_ptr().add(8), sums[1]);
            for (j, lane) in lanes.iter().enumerate().take(cols) {
                *out.add(j) += lane;
            }
        }
    }
}

/// See [`Kernels::to_panel`]. Eight rows at a time are turned in squares of
/// eight floats. Each register is loaded from two rows four apart, so that
/// two shuffles a register are left to do.
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn to_panel(rows: *const f32, stride: usize, depth: usize, panel: *mut f32) {
    let whole = depth / 8 * 8;
    // SAFETY: the caller guarantees 16 rows of `depth` floats, `stride`
    // apart, and a panel of `depth` steps of 16 floats.
    unsafe {
        for half in [0, 8] {
            let (rows, panel) = (rows.add(half * stride), panel.add(half));
            for k in (0..whole).step_by(4) {
                // Floats `k..k + 4` of row `r`, and of row `r + 4`.
                let pair = |r: usize| {
                    let low = _mm_loadu_ps(rows.add(r * stride + k));
                    let high = _mm_loadu_ps(rows.add((r + 4) * stride + k));
                    _mm256_insertf128_ps::<1>(_mm256_castps128_ps256(low), high)
                };
                let (a, b, c, d) = (pair(0), pair(1), pair(2), pair(3));
                let (ab, cd) = (_mm256_unpacklo_ps(a, b), _mm256_unpacklo_ps(c, d));
                let (ab2, cd2) = (_mm256_unpackhi_ps(a, b), _mm256_unpackhi_ps(c, d));
                let steps = [
                    _mm256_shuffle_ps::<0x44>(ab, cd),
                    _mm256_shuffle_ps::<0xee>(ab, cd),
                    _mm256_shuffle_ps::<0x44>(ab2, cd2),
                    _mm256_shuffle_ps::<0xee>(ab2, cd2),
                ];
                for (j, step) in steps.into_iter().enumerate() {
                    _mm256_storeu_ps(panel.add((k + j) * 16), step);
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

/// See [`Kernels::quantize`]. The results equal the portable version's to
/// the last bit.
///
/// A group is scanned once for its largest magnitude. Then 32 floats at a
/// time are scaled, rounded and narrowed to bytes. Converting a float to an
/// integer rounds to the nearest, ties to even, which is the rounding the
/// portable version spells out.
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn quantize(
    x: *const f32,
    n: usize,
    group: usize,
    q: *mut i8,
    scale: *mut f32,
    sums: *mut i16,
    wsum: *mut f32,
) {
    let sign = _mm256_set1_ps(-0.0);
    // Narrowing packs each half of a register on its own. This puts the
    // bytes back in order.
    let order = _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7);
    let to_unsigned = _mm256_set1_epi8(-128);

    // The eight floats at `$p`, scaled by `$inverse` and rounded. A value
    // that is not a number becomes zero, as it does in the portable version.
    macro_rules! rounded {
        ($p:expr, $inverse:expr) => {{
            let scaled = _mm256_mul_ps(_mm256_loadu_ps($p), $inverse);
            let is_number = _mm256_cmp_ps::<_CMP_ORD_Q>(scaled, scaled);
            _mm256_cvtps_epi32(_mm256_and_ps(scaled, is_number))
        }};
    }

    // SAFETY: the caller guarantees the buffer sizes documented on
    // `Kernels::quantize`, and `group` is a multiple of 32.
    unsafe {
        for g in 0..n / group {
            let values = x.add(g * group);
            let out = q.add(g * group);
            let group_sums = sums.add(g * group / 16);

            // `max` returns its second operand when the first is not a
            // number, so such values never become the largest.
            let mut largest = _mm256_setzero_ps();
            for i in (0..group).step_by(8) {
                let magnitudes = _mm256_andnot_ps(sign, _mm256_loadu_ps(values.add(i)));
                largest = _mm256_max_ps(magnitudes, largest);
            }
            let quad = _mm_max_ps(
                _mm256_castps256_ps128(largest),
                _mm256_extractf128_ps::<1>(largest),
            );
            let pair = _mm_max_ps(quad, _mm_movehl_ps(quad, quad));
            let max = _mm_cvtss_f32(_mm_max_ss(pair, _mm_shuffle_ps::<1>(pair, pair)));
            if max == 0.0 {
                std::ptr::write_bytes(out, 0, group);
                std::ptr::write_bytes(group_sums, 0, group / 16);
                *scale.add(g) = 0.0;
                *wsum.add(g) = 0.0;
                continue;
            }

            let inverse = _mm256_set1_ps(127.0 / max);
            let mut total = 0i64;
            for block in 0..group / 32 {
                let p = values.add(block * 32);
                let low = _mm256_packs_epi32(rounded!(p, inverse), rounded!(p.add(8), inverse));
                let high =
                    _mm256_packs_epi32(rounded!(p.add(16), inverse), rounded!(p.add(24), inverse));
                let bytes = _mm256_permutevar8x32_epi32(_mm256_packs_epi16(low, high), order);
                _mm256_storeu_si256(out.add(block * 32) as *mut __m256i, bytes);
                // Sums of unsigned bytes come in one instruction, eight
                // bytes at a time. Each byte is shifted up by 128 for it.
                let eights =
                    _mm256_sad_epu8(_mm256_xor_si256(bytes, to_unsigned), _mm256_setzero_si256());
                let first = _mm256_extract_epi64::<0>(eights) + _mm256_extract_epi64::<1>(eights)
                    - 16 * 128;
                let second = _mm256_extract_epi64::<2>(eights) + _mm256_extract_epi64::<3>(eights)
                    - 16 * 128;
                *group_sums.add(block * 2) = first as i16;
                *group_sums.add(block * 2 + 1) = second as i16;
                total += first + second;
            }
            *scale.add(g) = max / 127.0;
            *wsum.add(g) = *scale.add(g) * total as i32 as f32;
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

/// Elements `i..i + 8` of a row of floats, as 32-bit ones.
#[target_feature(enable = "avx2,fma,f16c")]
#[inline]
unsafe fn eight<const KIND: u8>(row: *const u8, i: usize) -> __m256 {
    // SAFETY: the caller guarantees that the row holds the eight.
    unsafe {
        match KIND {
            F32 => _mm256_loadu_ps(row.add(i * 4) as *const f32),
            F16 => _mm256_cvtph_ps(_mm_loadu_si128(row.add(i * 2) as *const __m128i)),
            // A brain float is the top 16 bits of an f32.
            BF16 => {
                let shorts = _mm_loadu_si128(row.add(i * 2) as *const __m128i);
                _mm256_castsi256_ps(_mm256_slli_epi32::<16>(_mm256_cvtepu16_epi32(shorts)))
            }
            _ => eight_small(_mm_loadl_epi64(row.add(i) as *const __m128i)),
        }
    }
}

/// Eight 8-bit floats as 32-bit ones, for every byte that is a number. The
/// exponent moves up by 120, the difference of the two biases. An exponent of
/// zero stands for the same power of two as one of 1, without the leading one
/// of the mantissa, which is taken off again. Rows of weights have many such
/// small numbers, so they do not go through the slow path of a CPU for floats
/// that are too small for a leading one of their own.
#[target_feature(enable = "avx2,fma,f16c")]
#[inline]
unsafe fn eight_small(bytes: __m128i) -> __m256 {
    let bytes = _mm256_cvtepu8_epi32(bytes);
    let magnitude = _mm256_and_si256(bytes, _mm256_set1_epi32(0x7f));
    let bits = _mm256_slli_epi32::<20>(magnitude);
    let normal = _mm256_castsi256_ps(_mm256_add_epi32(bits, _mm256_set1_epi32(120 << 23)));
    let next = _mm256_castsi256_ps(_mm256_add_epi32(bits, _mm256_set1_epi32(121 << 23)));
    let small = _mm256_sub_ps(next, _mm256_set1_ps(1.0 / 64.0));
    let is_small = _mm256_castsi256_ps(_mm256_cmpgt_epi32(_mm256_set1_epi32(8), magnitude));
    let value = _mm256_blendv_ps(normal, small, is_small);
    let sign = _mm256_and_si256(_mm256_slli_epi32::<24>(bytes), _mm256_set1_epi32(i32::MIN));
    _mm256_or_ps(value, _mm256_castsi256_ps(sign))
}

/// Element `i` of a row of floats.
#[inline]
unsafe fn one<const KIND: u8>(row: *const u8, i: usize) -> f32 {
    // SAFETY: the caller guarantees that the row holds it.
    unsafe {
        match KIND {
            F32 => (row.add(i * 4) as *const f32).read_unaligned(),
            F16 => f16_to_f32((row.add(i * 2) as *const u16).read_unaligned()),
            BF16 => bf16_to_f32((row.add(i * 2) as *const u16).read_unaligned()),
            _ => E4M3[usize::from(*row.add(i))],
        }
    }
}

/// See [`MulFloats`](super::MulFloats).
///
/// Each output has one sum of eight lanes, so what it is does not depend on
/// the others. A sum alone would wait for the one before it: a multiply-add
/// takes four cycles, and two can start in each. So several outputs are made
/// side by side, twelve where the registers hold their sums, the vectors in
/// groups of up to four. The group stays in the nearest cache while every
/// row meets it.
#[target_feature(enable = "avx2,fma,f16c")]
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
                4 => mul_group::<KIND, 3, 4>(a, x, n, out),
                3 => mul_group::<KIND, 4, 3>(a, x, n, out),
                2 => mul_group::<KIND, 4, 2>(a, x, n, out),
                _ => mul_group::<KIND, 4, 1>(a, x, n, out),
            }
        }
        v += group;
    }
}

/// Every row with a group of `V` vectors, `R` rows at a time. `x` and `out`
/// come with their strides.
#[target_feature(enable = "avx2,fma,f16c")]
#[inline]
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

/// `R` rows with `V` vectors: a sum of eight lanes for each pair.
#[target_feature(enable = "avx2,fma,f16c")]
#[inline]
unsafe fn mul_block<const KIND: u8, const R: usize, const V: usize>(
    (a, a_stride): (*const u8, usize),
    (x, x_stride): (*const f32, usize),
    n: usize,
    (out, out_stride): (*mut f32, usize),
) {
    let mut sums = [[_mm256_setzero_ps(); R]; V];
    let mut i = 0;
    // SAFETY: the caller guarantees `R` rows and `V` vectors of `n` elements
    // and an output for each pair.
    unsafe {
        while i + 8 <= n {
            let mut rows = [_mm256_setzero_ps(); R];
            for (r, row) in rows.iter_mut().enumerate() {
                *row = eight::<KIND>(a.add(r * a_stride), i);
            }
            for (v, sums) in sums.iter_mut().enumerate() {
                let value = _mm256_loadu_ps(x.add(v * x_stride + i));
                for (sum, row) in sums.iter_mut().zip(rows) {
                    *sum = _mm256_fmadd_ps(row, value, *sum);
                }
            }
            i += 8;
        }
        for (v, sums) in sums.iter().enumerate() {
            for (r, &sum) in sums.iter().enumerate() {
                let mut sum = hsum(sum);
                for t in i..n {
                    sum += one::<KIND>(a.add(r * a_stride), t) * *x.add(v * x_stride + t);
                }
                *out.add(v * out_stride + r) += sum;
            }
        }
    }
}

/// See [`Widen`](super::Widen).
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn widen<const KIND: u8>(row: *const u8, out: *mut f32, n: usize) {
    let mut i = 0;
    // SAFETY: the caller guarantees `n` elements in the row and room for as
    // many at `out`.
    unsafe {
        while i + 8 <= n {
            _mm256_storeu_ps(out.add(i), eight::<KIND>(row, i));
            i += 8;
        }
        while i < n {
            *out.add(i) = one::<KIND>(row, i);
            i += 1;
        }
    }
}

/// See [`Widen`](super::Widen).
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn widen_q8(row: *const u8, out: *mut f32, n: usize) {
    // SAFETY: forwarded contract.
    unsafe { scalar::widen_q8_impl(row, out, n) }
}

// ---------------------------------------------------------------------------
// Shared pieces of the quantized kernels
// ---------------------------------------------------------------------------

/// Reads the half float scale at `p` into all eight lanes.
///
/// The value is broadcast before it is converted. Converting a single lane
/// compiles to an insert into whatever register is at hand, which makes
/// every block wait for an accumulator it has nothing to do with.
#[target_feature(enable = "avx2,fma,f16c")]
#[inline]
unsafe fn half(p: *const u8) -> __m256 {
    // SAFETY: the caller guarantees two readable bytes at `p`.
    let bits = unsafe { (p as *const i16).read_unaligned() };
    _mm256_cvtph_ps(_mm_set1_epi16(bits))
}

/// Reads the float at `p` into all eight lanes.
#[target_feature(enable = "avx2,fma,f16c")]
#[inline]
unsafe fn broadcast(p: *const f32) -> __m256 {
    // SAFETY: the caller guarantees a readable float at `p`.
    unsafe { _mm256_broadcast_ss(&*p) }
}

/// Reads an unaligned little-endian u32 at `p`.
#[inline]
unsafe fn word(p: *const u8) -> u32 {
    // SAFETY: the caller guarantees four readable bytes at `p`.
    unsafe { (p as *const u32).read_unaligned() }
}

/// Unpacks 16 bytes of nibbles into 32 bytes: the 16 low nibbles in the low
/// half, the 16 high nibbles in the high half.
#[target_feature(enable = "avx2,fma,f16c")]
#[inline]
unsafe fn nibbles(p: *const u8) -> __m256i {
    // SAFETY: the caller guarantees 16 readable bytes at `p`.
    let bytes = unsafe { _mm_loadu_si128(p as *const __m128i) };
    let both = _mm256_set_m128i(_mm_srli_epi16::<4>(bytes), bytes);
    _mm256_and_si256(both, _mm256_set1_epi8(0x0f))
}

/// Expands the 32 bits at `p` into 32 bytes: 0x10 where the bit is set.
/// These are the fifth bits of the 5-bit formats.
#[target_feature(enable = "avx2,fma,f16c")]
#[inline]
unsafe fn fifth_bits(p: *const u8) -> __m256i {
    // SAFETY: the caller guarantees four readable bytes at `p`.
    let bits = unsafe { word(p) };
    // Byte `i` of the result first receives the source byte holding bit `i`.
    let byte_of_bit = _mm256_set_epi64x(
        0x0303_0303_0303_0303,
        0x0202_0202_0202_0202,
        0x0101_0101_0101_0101,
        0,
    );
    let spread = _mm256_shuffle_epi8(_mm256_set1_epi32(bits as i32), byte_of_bit);
    // Then each byte keeps only its own bit.
    let bit_in_byte = _mm256_set1_epi64x(0x8040_2010_0804_0201u64 as i64);
    let is_set = _mm256_cmpeq_epi8(_mm256_and_si256(spread, bit_in_byte), bit_in_byte);
    _mm256_and_si256(is_set, _mm256_set1_epi8(0x10))
}

/// Like [`fifth_bits`], for values that are stored with a bias of 16: the
/// result is 0xF0 where the bit is clear. Combined with a nibble by OR, that
/// reads as `nibble - 16` in a signed byte, and a set bit leaves `nibble`,
/// which is `nibble + 16 - 16`.
#[target_feature(enable = "avx2,fma,f16c")]
#[inline]
unsafe fn fifth_bits_biased(p: *const u8) -> __m256i {
    // SAFETY: the caller guarantees four readable bytes at `p`.
    let bits = unsafe { word(p) };
    let byte_of_bit = _mm256_set_epi64x(
        0x0303_0303_0303_0303,
        0x0202_0202_0202_0202,
        0x0101_0101_0101_0101,
        0,
    );
    let spread = _mm256_shuffle_epi8(_mm256_set1_epi32(bits as i32), byte_of_bit);
    let bit_in_byte = _mm256_set1_epi64x(0x8040_2010_0804_0201u64 as i64);
    let is_set = _mm256_cmpeq_epi8(_mm256_and_si256(spread, bit_in_byte), bit_in_byte);
    _mm256_andnot_si256(is_set, _mm256_set1_epi8(0xf0u8 as i8))
}

/// Sum of 32 products of unsigned weights and signed activations, spread
/// over eight float lanes. Weights must be at most 127.
#[target_feature(enable = "avx2,fma,f16c")]
#[inline]
unsafe fn dot_unsigned(weights: __m256i, acts: __m256i) -> __m256 {
    let pairs = _mm256_maddubs_epi16(weights, acts);
    _mm256_cvtepi32_ps(_mm256_madd_epi16(pairs, _mm256_set1_epi16(1)))
}

/// Sum of 32 products of signed weights and signed activations. `maddubs`
/// needs an unsigned first operand, so the weight signs move to the
/// activations.
#[target_feature(enable = "avx2,fma,f16c")]
#[inline]
unsafe fn dot_signed(weights: __m256i, acts: __m256i) -> __m256 {
    let pairs = _mm256_maddubs_epi16(_mm256_abs_epi8(weights), _mm256_sign_epi8(acts, weights));
    _mm256_cvtepi32_ps(_mm256_madd_epi16(pairs, _mm256_set1_epi16(1)))
}

// ---------------------------------------------------------------------------
// Formats with 32-weight blocks
// ---------------------------------------------------------------------------

/// One unpacked block of a format without an offset:
/// `weight[i] = scale * weights[i]`, with signed weights.
struct SignedBlock {
    weights: __m256i,
    /// The scale, in every lane.
    scale: __m256,
}

/// One unpacked block of a format with an offset:
/// `weight[i] = scale * weights[i] + offset`, with unsigned weights.
struct OffsetBlock {
    weights: __m256i,
    /// The scale, in every lane.
    scale: __m256,
    offset: f32,
}

/// Q4_0: `weight = scale * (nibble - 8)`.
#[target_feature(enable = "avx2,fma,f16c")]
#[inline]
unsafe fn load_q4_0(p: *const u8) -> SignedBlock {
    // SAFETY: the caller guarantees an 18-byte block at `p`.
    unsafe {
        SignedBlock {
            weights: _mm256_sub_epi8(nibbles(p.add(2)), _mm256_set1_epi8(8)),
            scale: half(p),
        }
    }
}

/// Q5_0: `weight = scale * (value - 16)`.
#[target_feature(enable = "avx2,fma,f16c")]
#[inline]
unsafe fn load_q5_0(p: *const u8) -> SignedBlock {
    // SAFETY: the caller guarantees a 22-byte block at `p`.
    unsafe {
        let weights = _mm256_or_si256(nibbles(p.add(6)), fifth_bits_biased(p.add(2)));
        SignedBlock {
            weights,
            scale: half(p),
        }
    }
}

/// Q8_0: `weight = scale * byte`.
#[target_feature(enable = "avx2,fma,f16c")]
#[inline]
unsafe fn load_q8_0(p: *const u8) -> SignedBlock {
    // SAFETY: the caller guarantees a 34-byte block at `p`.
    unsafe {
        SignedBlock {
            weights: _mm256_loadu_si256(p.add(2) as *const __m256i),
            scale: half(p),
        }
    }
}

/// Q4_1: `weight = scale * nibble + minimum`.
#[target_feature(enable = "avx2,fma,f16c")]
#[inline]
unsafe fn load_q4_1(p: *const u8) -> OffsetBlock {
    // SAFETY: the caller guarantees a 20-byte block at `p`.
    unsafe {
        OffsetBlock {
            weights: nibbles(p.add(4)),
            scale: half(p),
            offset: _mm256_cvtss_f32(half(p.add(2))),
        }
    }
}

/// Q5_1: `weight = scale * value + minimum`.
#[target_feature(enable = "avx2,fma,f16c")]
#[inline]
unsafe fn load_q5_1(p: *const u8) -> OffsetBlock {
    // SAFETY: the caller guarantees a 24-byte block at `p`.
    unsafe {
        let weights = _mm256_or_si256(nibbles(p.add(8)), fifth_bits(p.add(4)));
        OffsetBlock {
            weights,
            scale: half(p),
            offset: _mm256_cvtss_f32(half(p.add(2))),
        }
    }
}

/// Defines the row kernels `$name` for one vector and `$name4` for four from
/// `$rows`, which is for `V` of them. They share the unpacked weights, and each
/// takes the same operations for any `V`, so four give the bits of four single
/// calls.
macro_rules! variants {
    ($name:ident, $name4:ident, $rows:ident $(, $format:tt)?) => {
        #[target_feature(enable = "avx2,fma,f16c")]
        unsafe fn $name(row: *const u8, n: usize, act: ActRef) -> f32 {
            // SAFETY: forwarded contract.
            unsafe { $rows::<$($format,)? 1>(row, n, &[act])[0] }
        }

        #[target_feature(enable = "avx2,fma,f16c")]
        unsafe fn $name4(row: *const u8, n: usize, acts: &[ActRef; 4]) -> [f32; 4] {
            // SAFETY: forwarded contract.
            unsafe { $rows::<$($format,)? 4>(row, n, acts) }
        }
    };
}

/// Defines the row kernels of a format whose blocks unpack to signed
/// weights and a scale. See [`variants`].
///
/// The dot product of one block is `scale * act_scale * sum(w * a)`. Blocks
/// alternate between two accumulators so consecutive blocks do not wait on
/// each other.
macro_rules! signed_block_row {
    ($name:ident, $name4:ident, $rows:ident, $load:ident, $block_bytes:expr) => {
        #[target_feature(enable = "avx2,fma,f16c")]
        #[inline]
        unsafe fn $rows<const V: usize>(row: *const u8, n: usize, acts: &[ActRef; V]) -> [f32; V] {
            let blocks = n / 32;
            let mut acc = [[_mm256_setzero_ps(); 2]; V];
            let mut out = [0.0; V];
            let mut b = 0;
            // SAFETY: the caller guarantees `row` holds `blocks` blocks and
            // each of `acts` describes `n` quantized activations.
            unsafe {
                while b < blocks {
                    for lane in 0..2 {
                        if b + lane >= blocks {
                            break;
                        }
                        let index = b + lane;
                        let block = $load(row.add(index * $block_bytes));
                        for (acc, act) in acc.iter_mut().zip(acts) {
                            let values =
                                _mm256_loadu_si256(act.q.add(index * 32) as *const __m256i);
                            let scale = _mm256_mul_ps(block.scale, broadcast(act.scale.add(index)));
                            acc[lane] = _mm256_fmadd_ps(
                                scale,
                                dot_signed(block.weights, values),
                                acc[lane],
                            );
                        }
                    }
                    b += 2;
                }
                for (out, acc) in out.iter_mut().zip(acc) {
                    *out = hsum(_mm256_add_ps(acc[0], acc[1]));
                }
            }
            out
        }

        variants!($name, $name4, $rows);
    };
}

/// Defines the row kernels of a format whose blocks unpack to unsigned
/// weights with a scale and an offset, as [`signed_block_row`] does.
///
/// The dot product of one block is
/// `scale * act_scale * sum(w * a) + offset * act_scale * sum(a)`.
/// The last factor is precomputed per block as `act.wsum`.
macro_rules! offset_block_row {
    ($name:ident, $name4:ident, $rows:ident, $load:ident, $block_bytes:expr) => {
        #[target_feature(enable = "avx2,fma,f16c")]
        #[inline]
        unsafe fn $rows<const V: usize>(row: *const u8, n: usize, acts: &[ActRef; V]) -> [f32; V] {
            let blocks = n / 32;
            let mut acc = [[_mm256_setzero_ps(); 2]; V];
            let mut correction = [[0.0f32; 2]; V];
            let mut out = [0.0; V];
            let mut b = 0;
            // SAFETY: the caller guarantees `row` holds `blocks` blocks and
            // each of `acts` describes `n` quantized activations.
            unsafe {
                while b < blocks {
                    for lane in 0..2 {
                        if b + lane >= blocks {
                            break;
                        }
                        let index = b + lane;
                        let block = $load(row.add(index * $block_bytes));
                        let sums = acc.iter_mut().zip(&mut correction);
                        for ((acc, correction), act) in sums.zip(acts) {
                            let values =
                                _mm256_loadu_si256(act.q.add(index * 32) as *const __m256i);
                            let scale = _mm256_mul_ps(block.scale, broadcast(act.scale.add(index)));
                            acc[lane] = _mm256_fmadd_ps(
                                scale,
                                dot_unsigned(block.weights, values),
                                acc[lane],
                            );
                            correction[lane] += block.offset * *act.wsum.add(index);
                        }
                    }
                    b += 2;
                }
                for ((out, acc), correction) in out.iter_mut().zip(acc).zip(correction) {
                    *out = hsum(_mm256_add_ps(acc[0], acc[1])) + (correction[0] + correction[1]);
                }
            }
            out
        }

        variants!($name, $name4, $rows);
    };
}

/// A 16-entry table of signed bytes in both halves of a register, for
/// looking 4-bit indices up with `pshufb`.
#[target_feature(enable = "avx2,fma,f16c")]
#[inline]
unsafe fn levels(table: &[i8; 16]) -> __m256i {
    // SAFETY: the table is 16 readable bytes.
    let half = unsafe { _mm_loadu_si128(table.as_ptr() as *const __m128i) };
    _mm256_broadcastsi128_si256(half)
}

/// IQ4_NL: `weight = scale * level[nibble]`, with the non-linear levels.
#[target_feature(enable = "avx2,fma,f16c")]
#[inline]
unsafe fn load_iq4_nl(p: *const u8) -> SignedBlock {
    // SAFETY: the caller guarantees an 18-byte block at `p`.
    unsafe {
        SignedBlock {
            weights: _mm256_shuffle_epi8(levels(&quant::IQ4_NL_LEVELS), nibbles(p.add(2))),
            scale: half(p),
        }
    }
}

/// MXFP4: `weight = 2^(e - 128) * level[nibble]`, with the doubled FP4
/// levels.
#[target_feature(enable = "avx2,fma,f16c")]
#[inline]
unsafe fn load_mxfp4(p: *const u8) -> SignedBlock {
    // SAFETY: the caller guarantees a 17-byte block at `p`.
    unsafe {
        SignedBlock {
            weights: _mm256_shuffle_epi8(levels(&quant::MXFP4_LEVELS), nibbles(p.add(1))),
            scale: _mm256_set1_ps(quant::e8m0_half(*p)),
        }
    }
}

signed_block_row!(row_q4_0, row4_q4_0, q4_0_rows, load_q4_0, 18);
signed_block_row!(row_q5_0, row4_q5_0, q5_0_rows, load_q5_0, 22);
signed_block_row!(row_q8_0, row4_q8_0, q8_0_rows, load_q8_0, 34);
signed_block_row!(row_iq4_nl, row4_iq4_nl, iq4_nl_rows, load_iq4_nl, 18);
signed_block_row!(row_mxfp4, row4_mxfp4, mxfp4_rows, load_mxfp4, 17);
offset_block_row!(row_q4_1, row4_q4_1, q4_1_rows, load_q4_1, 20);
offset_block_row!(row_q5_1, row4_q5_1, q5_1_rows, load_q5_1, 24);

// ---------------------------------------------------------------------------
// Formats with 64-weight blocks
// ---------------------------------------------------------------------------

/// The weights of the NVFP4 block at `p`, looked up in the doubled FP4
/// levels: sub-blocks 0 and 2 in the first register, 1 and 3 in the
/// second, each sub-block in order in its half.
///
/// A sub-block's 8 bytes hold its first 8 weights in their low nibbles
/// and its last 8 in their high nibbles. Interleaving the 64-bit halves of
/// the low and the high nibbles puts each sub-block in one 128-bit lane,
/// without moving anything across lanes.
#[target_feature(enable = "avx2,fma,f16c")]
#[inline]
unsafe fn nvfp4_weights(p: *const u8) -> (__m256i, __m256i) {
    // SAFETY: the caller guarantees a 36-byte block at `p`.
    let bytes = unsafe { _mm256_loadu_si256(p.add(4) as *const __m256i) };
    let mask = _mm256_set1_epi8(0x0f);
    let low = _mm256_and_si256(bytes, mask);
    let high = _mm256_and_si256(_mm256_srli_epi16::<4>(bytes), mask);
    let table = levels(&quant::MXFP4_LEVELS);
    (
        _mm256_shuffle_epi8(table, _mm256_unpacklo_epi64(low, high)),
        _mm256_shuffle_epi8(table, _mm256_unpackhi_epi64(low, high)),
    )
}

/// The four scales of the NVFP4 block at `p`, from the table of every
/// UE4M3 byte.
#[target_feature(enable = "avx2,fma,f16c")]
#[inline]
unsafe fn nvfp4_scales(p: *const u8) -> __m128 {
    let scale = |s: usize| {
        // SAFETY: the caller guarantees a 36-byte block at `p`, which
        // starts with its four scales.
        quant::ue4m3_half(unsafe { *p.add(s) })
    };
    _mm_setr_ps(scale(0), scale(1), scale(2), scale(3))
}

/// Row kernel for NVFP4: 36-byte blocks of four sub-blocks of 16 weights,
/// each with an 8-bit float scale.
/// `weight = ue4m3(scale) / 2 * level[nibble]`.
///
/// Each register holds two sub-blocks, one in each 128-bit half. A half is
/// scaled by its sub-block's own scale times the scale of its group of
/// activations. The four products of a block are made once and spread to
/// the halves that need them. The two registers of a block have
/// accumulators of their own.
#[target_feature(enable = "avx2,fma,f16c")]
#[inline]
unsafe fn nvfp4_rows<const V: usize>(row: *const u8, n: usize, acts: &[ActRef; V]) -> [f32; V] {
    let first = _mm256_setr_epi32(0, 0, 0, 0, 2, 2, 2, 2);
    let second = _mm256_setr_epi32(1, 1, 1, 1, 3, 3, 3, 3);
    let mut acc = [[_mm256_setzero_ps(); 2]; V];
    let mut out = [0.0; V];
    // SAFETY: the caller guarantees `row` holds `n / 64` blocks of 36 bytes
    // and each of `acts` describes `n` activations in groups of 32.
    unsafe {
        for b in 0..n / 64 {
            let p = row.add(b * 36);
            let (even, odd) = nvfp4_weights(p);
            let block_scales = nvfp4_scales(p);
            for v in 0..V {
                let a = acts[v].q.add(b * 64);
                // Sub-blocks 0 and 2, then 1 and 3, as the weights hold them.
                let acts_even =
                    _mm256_loadu2_m128i(a.add(32) as *const __m128i, a as *const __m128i);
                let acts_odd =
                    _mm256_loadu2_m128i(a.add(48) as *const __m128i, a.add(16) as *const __m128i);
                // The activation scales of the block's two groups, each twice:
                // the first group holds sub-blocks 0 and 1.
                let pair = _mm_loadl_epi64(acts[v].scale.add(2 * b) as *const __m128i);
                let pair = _mm_castsi128_ps(pair);
                let scales = _mm_mul_ps(block_scales, _mm_unpacklo_ps(pair, pair));
                let scales = _mm256_castps128_ps256(scales);
                let scale_even = _mm256_permutevar8x32_ps(scales, first);
                let scale_odd = _mm256_permutevar8x32_ps(scales, second);
                acc[v][0] = _mm256_fmadd_ps(dot_signed(even, acts_even), scale_even, acc[v][0]);
                acc[v][1] = _mm256_fmadd_ps(dot_signed(odd, acts_odd), scale_odd, acc[v][1]);
            }
        }
        for v in 0..V {
            out[v] = hsum(_mm256_add_ps(acc[v][0], acc[v][1]));
        }
    }
    out
}

variants!(row_nvfp4, row4_nvfp4, nvfp4_rows);

/// The values of run `run` of 32 weights of the block of Q2_0 or PQ2_0 whose
/// values start at `p`, 0 to 3 each, in order.
///
/// A byte holds four neighboring values, lowest bits first. A 128-bit half
/// of the result holds 16 values, which come from 4 bytes. Each of its four
/// 32-bit words takes those 4 bytes and shifts them right by twice its
/// place, so word `j` holds value `4k + j` in its byte `k`. One byte
/// shuffle puts them in order.
#[target_feature(enable = "avx2,fma,f16c")]
#[inline]
unsafe fn q2_0_values(p: *const u8, run: usize) -> __m256i {
    // SAFETY: the caller guarantees the 8 bytes of the run.
    let bytes = unsafe { _mm_loadl_epi64(p.add(8 * run) as *const __m128i) };
    let words = _mm256_setr_epi32(0, 0, 0, 0, 1, 1, 1, 1);
    let shifts = _mm256_setr_epi32(0, 2, 4, 6, 0, 2, 4, 6);
    let bytes = _mm256_permutevar8x32_epi32(_mm256_castsi128_si256(bytes), words);
    let spread = _mm256_srlv_epi32(bytes, shifts);
    let values = _mm256_and_si256(spread, _mm256_set1_epi8(3));
    // Byte `4j + k` of each half holds value `4k + j`.
    let order = _mm256_setr_epi8(
        0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10, 14, 3, 7, 11, 15, 0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10,
        14, 3, 7, 11, 15,
    );
    _mm256_shuffle_epi8(values, order)
}

/// Row kernel for Q2_0 and PQ2_0: a half scale, then `PARTS` parts of 16 bytes
/// for 64 weights, each a 2-bit value of 0 to 3 that stands for one less.
/// `weight = d * (value - 1)`. Q2_0 has one part and PQ2_0 two.
///
/// The values are multiplied as they are, unsigned, which needs no sign
/// handling. The sum of the activations, which their quantizer already
/// computed as `act.wsum`, then takes the 1 back off every weight. The two
/// groups of activations in a part have accumulators of their own.
#[target_feature(enable = "avx2,fma,f16c")]
#[inline]
unsafe fn pairs_rows<const PARTS: usize, const V: usize>(
    row: *const u8,
    n: usize,
    acts: &[ActRef; V],
) -> [f32; V] {
    let mut acc = [[_mm256_setzero_ps(); V]; 2];
    let mut correction = [0.0f32; V];
    let mut out = [0.0; V];
    // SAFETY: the caller guarantees whole blocks for `n` weights at `row`, and
    // each of `acts` describes `n` activations in groups of 32.
    unsafe {
        for part in 0..n / 64 {
            let p = row.add(part / PARTS * (2 + 16 * PARTS));
            let d = half(p);
            for (g, acc) in acc.iter_mut().enumerate() {
                let values = q2_0_values(p.add(2), 2 * (part % PARTS) + g);
                for v in 0..V {
                    let at = acts[v].q.add(part * 64 + g * 32) as *const __m256i;
                    let sums = dot_unsigned(values, _mm256_loadu_si256(at));
                    let scale = _mm256_mul_ps(d, broadcast(acts[v].scale.add(2 * part + g)));
                    acc[v] = _mm256_fmadd_ps(sums, scale, acc[v]);
                }
            }
            for v in 0..V {
                let sums = *acts[v].wsum.add(2 * part) + *acts[v].wsum.add(2 * part + 1);
                correction[v] += _mm256_cvtss_f32(d) * sums;
            }
        }
        for v in 0..V {
            out[v] = hsum(_mm256_add_ps(acc[0][v], acc[1][v])) - correction[v];
        }
    }
    out
}

variants!(row_q2_0, row4_q2_0, pairs_rows, 1);
variants!(row_pq2_0, row4_pq2_0, pairs_rows, 2);

// ---------------------------------------------------------------------------
// Formats with 256-weight super-blocks
// ---------------------------------------------------------------------------

/// Shuffle masks that broadcast one 16-bit scale to a whole register.
/// Mask `j` copies scale `j` of eight. The source register must hold the
/// same eight scales in both halves.
static SPREAD_SCALE_32: [[u8; 32]; 8] = {
    let mut masks = [[0u8; 32]; 8];
    let mut j = 0;
    while j < 8 {
        let mut i = 0;
        while i < 32 {
            masks[j][i] = (2 * j + (i & 1)) as u8;
            i += 1;
        }
        j += 1;
    }
    masks
};

/// Shuffle masks for sub-blocks of 16 weights. Mask `k` copies scale `2k`
/// to the low half of the register and scale `2k + 1` to the high half.
static SPREAD_SCALE_16: [[u8; 32]; 4] = {
    let mut masks = [[0u8; 32]; 4];
    let mut k = 0;
    while k < 4 {
        let mut i = 0;
        while i < 32 {
            let scale = 2 * k + (i / 16);
            masks[k][i] = (2 * scale + (i & 1)) as u8;
            i += 1;
        }
        k += 1;
    }
    masks
};

/// Loads one of the shuffle masks above.
#[target_feature(enable = "avx2,fma,f16c")]
#[inline]
unsafe fn mask(table: &[u8; 32]) -> __m256i {
    // SAFETY: the table is 32 readable bytes.
    unsafe { _mm256_loadu_si256(table.as_ptr() as *const __m256i) }
}

/// The scales and minimums of a Q4_K or Q5_K super-block.
struct K4Scales {
    /// Eight 16-bit scales, repeated in both halves of the register.
    scales: __m256i,
    /// Eight 16-bit minimums.
    minimums: __m128i,
}

/// Unpacks the eight 6-bit scales and eight 6-bit minimums stored in the 12
/// bytes at `p`. The first four of each are the low 6 bits of bytes 0..8.
/// The last four take 4 bits from bytes 8..12 and 2 bits from the tops of
/// bytes 0..8.
#[target_feature(enable = "avx2,fma,f16c")]
#[inline]
unsafe fn k4_scales(p: *const u8) -> K4Scales {
    // SAFETY: the caller guarantees 12 readable bytes at `p`.
    let (w0, w1, w2) = unsafe { (word(p), word(p.add(4)), word(p.add(8))) };
    let scales_low = w0 & 0x3f3f_3f3f;
    let minimums_low = w1 & 0x3f3f_3f3f;
    let scales_high = (w2 & 0x0f0f_0f0f) | (((w0 >> 6) & 0x0303_0303) << 4);
    let minimums_high = ((w2 >> 4) & 0x0f0f_0f0f) | (((w1 >> 6) & 0x0303_0303) << 4);
    let packed = _mm_set_epi32(
        minimums_high as i32,
        minimums_low as i32,
        scales_high as i32,
        scales_low as i32,
    );
    let widened = _mm256_cvtepu8_epi16(packed);
    let scales = _mm256_castsi256_si128(widened);
    K4Scales {
        scales: _mm256_broadcastsi128_si256(scales),
        minimums: _mm256_extracti128_si256::<1>(widened),
    }
}

/// The minimum term of a Q4_K or Q5_K super-block: the sum over its eight
/// sub-blocks of `minimum * sum(activations)`, as four integer lanes.
#[target_feature(enable = "avx2,fma,f16c")]
#[inline]
unsafe fn k4_minimum_term(minimums: __m128i, sums: *const i16) -> __m128i {
    // SAFETY: the caller guarantees 16 readable sums.
    let sums16 = unsafe { _mm256_loadu_si256(sums as *const __m256i) };
    // Sub-blocks are 32 wide, so add the sums of 16 in pairs.
    let sums32 = _mm_hadd_epi16(
        _mm256_castsi256_si128(sums16),
        _mm256_extracti128_si256::<1>(sums16),
    );
    _mm_madd_epi16(minimums, sums32)
}

/// Row kernel for Q4_K and Q5_K: super-blocks of eight 32-weight sub-blocks.
/// `weight = d * scale * value - dmin * minimum`.
///
/// A value of Q4_K is a nibble, in 144-byte blocks. Q5_K has a fifth bit for
/// each weight, in 32 bytes after the scales, which makes 176.
#[target_feature(enable = "avx2,fma,f16c")]
#[inline]
unsafe fn k4_rows<const FIVE: bool, const V: usize>(
    row: *const u8,
    n: usize,
    acts: &[ActRef; V],
) -> [f32; V] {
    let (block_bytes, nibbles_at) = if FIVE { (176, 48) } else { (144, 16) };
    let low_nibble = _mm256_set1_epi8(0x0f);
    let mut acc = [_mm256_setzero_ps(); V];
    let mut acc_min = [_mm_setzero_ps(); V];
    let mut out = [0.0; V];
    // SAFETY: the caller guarantees `row` holds `n / 256` super-blocks and
    // each of `acts` describes `n` quantized activations.
    unsafe {
        for sb in 0..n / 256 {
            let p = row.add(sb * block_bytes);
            let k4 = k4_scales(p.add(4));
            // Byte `l` of the fifth bits holds those of weight `l` of all eight
            // sub-blocks, two bits per pair. Shifting right by two moves the
            // next pair's bits into place.
            let mut fifth = match FIVE {
                true => _mm256_loadu_si256(p.add(16) as *const __m256i),
                false => _mm256_setzero_si256(),
            };
            let mut sum = [_mm256_setzero_si256(); V];
            for pair in 0..4 {
                // 32 bytes hold two sub-blocks: low nibbles, then high nibbles.
                let bits = _mm256_loadu_si256(p.add(nibbles_at + pair * 32) as *const __m256i);
                let mut low = _mm256_and_si256(bits, low_nibble);
                let mut high = _mm256_and_si256(_mm256_srli_epi16::<4>(bits), low_nibble);
                if FIVE {
                    let of_low = _mm256_and_si256(fifth, _mm256_set1_epi8(1));
                    let of_high = _mm256_and_si256(fifth, _mm256_set1_epi8(2));
                    low = _mm256_or_si256(low, _mm256_slli_epi16::<4>(of_low));
                    high = _mm256_or_si256(high, _mm256_slli_epi16::<3>(of_high));
                    fifth = _mm256_srli_epi16::<2>(fifth);
                }
                let scale_low = _mm256_shuffle_epi8(k4.scales, mask(&SPREAD_SCALE_32[pair * 2]));
                let scale_high =
                    _mm256_shuffle_epi8(k4.scales, mask(&SPREAD_SCALE_32[pair * 2 + 1]));
                for v in 0..V {
                    let acts = acts[v].q.add(sb * 256 + pair * 64) as *const __m256i;
                    let pairs_low = _mm256_maddubs_epi16(low, _mm256_loadu_si256(acts));
                    let pairs_high = _mm256_maddubs_epi16(high, _mm256_loadu_si256(acts.add(1)));
                    let term_low = _mm256_madd_epi16(pairs_low, scale_low);
                    let term_high = _mm256_madd_epi16(pairs_high, scale_high);
                    sum[v] = _mm256_add_epi32(sum[v], _mm256_add_epi32(term_low, term_high));
                }
            }
            let (d, dmin) = (half(p), half(p.add(2)));
            for v in 0..V {
                let act_scale = broadcast(acts[v].scale.add(sb));
                let dmin = _mm256_castps256_ps128(_mm256_mul_ps(dmin, act_scale));
                let minimum_term = k4_minimum_term(k4.minimums, acts[v].sums.add(sb * 16));
                acc_min[v] = _mm_fnmadd_ps(dmin, _mm_cvtepi32_ps(minimum_term), acc_min[v]);
                let d = _mm256_mul_ps(d, act_scale);
                acc[v] = _mm256_fmadd_ps(d, _mm256_cvtepi32_ps(sum[v]), acc[v]);
            }
        }
        for v in 0..V {
            out[v] = hsum(acc[v]) + hsum(_mm256_zextps128_ps256(acc_min[v]));
        }
    }
    out
}

variants!(row_q4_k, row4_q4_k, k4_rows, false);
variants!(row_q5_k, row4_q5_k, k4_rows, true);

/// Q6_K: 210-byte super-blocks of sixteen 16-weight sub-blocks.
/// `weight = d * scale * (value - 32)`.
///
/// The values are kept unsigned, 0 to 63, so `maddubs` can take them
/// directly. The `- 32` is applied afterwards as `32 * scale * sum(acts)`.
#[target_feature(enable = "avx2,fma,f16c")]
#[inline]
unsafe fn q6_k_rows<const V: usize>(row: *const u8, n: usize, acts: &[ActRef; V]) -> [f32; V] {
    const BLOCK_BYTES: usize = 210;
    let low_nibble = _mm256_set1_epi8(0x0f);
    let two_bits = _mm256_set1_epi8(3);
    let mut acc = [_mm256_setzero_ps(); V];
    // SAFETY: as in `k4_rows`.
    unsafe {
        for sb in 0..n / 256 {
            let p = row.add(sb * BLOCK_BYTES);
            let scales = _mm256_cvtepi8_epi16(_mm_loadu_si128(p.add(192) as *const __m128i));
            let mut sum = [_mm256_setzero_si256(); V];
            for v in 0..V {
                let sums = _mm256_loadu_si256(acts[v].sums.add(sb * 16) as *const __m256i);
                let bias = _mm256_slli_epi32::<5>(_mm256_madd_epi16(scales, sums));
                sum[v] = _mm256_sub_epi32(_mm256_setzero_si256(), bias);
            }
            for half_index in 0..2 {
                // The eight scales of this half, repeated in both halves of
                // the register so the shuffles can reach them.
                let half_scales = if half_index == 0 {
                    _mm256_permute2x128_si256::<0x00>(scales, scales)
                } else {
                    _mm256_permute2x128_si256::<0x11>(scales, scales)
                };
                let first = _mm256_loadu_si256(p.add(half_index * 64) as *const __m256i);
                let second = _mm256_loadu_si256(p.add(half_index * 64 + 32) as *const __m256i);
                let high = _mm256_loadu_si256(p.add(128 + half_index * 32) as *const __m256i);

                // Four runs of 32 weights. Each takes a nibble from `first`
                // or `second` and two more bits from `high`.
                let top0 = _mm256_slli_epi16::<4>(_mm256_and_si256(high, two_bits));
                let top1 = _mm256_slli_epi16::<4>(_mm256_and_si256(
                    _mm256_srli_epi16::<2>(high),
                    two_bits,
                ));
                let top2 = _mm256_slli_epi16::<4>(_mm256_and_si256(
                    _mm256_srli_epi16::<4>(high),
                    two_bits,
                ));
                let top3 = _mm256_slli_epi16::<4>(_mm256_and_si256(
                    _mm256_srli_epi16::<6>(high),
                    two_bits,
                ));
                let values = [
                    _mm256_or_si256(_mm256_and_si256(first, low_nibble), top0),
                    _mm256_or_si256(_mm256_and_si256(second, low_nibble), top1),
                    _mm256_or_si256(
                        _mm256_and_si256(_mm256_srli_epi16::<4>(first), low_nibble),
                        top2,
                    ),
                    _mm256_or_si256(
                        _mm256_and_si256(_mm256_srli_epi16::<4>(second), low_nibble),
                        top3,
                    ),
                ];
                for (run, value) in values.into_iter().enumerate() {
                    let run_scales = _mm256_shuffle_epi8(half_scales, mask(&SPREAD_SCALE_16[run]));
                    let at = sb * 256 + half_index * 128 + run * 32;
                    for v in 0..V {
                        let run_acts = _mm256_loadu_si256(acts[v].q.add(at) as *const __m256i);
                        let pairs = _mm256_maddubs_epi16(value, run_acts);
                        sum[v] = _mm256_add_epi32(sum[v], _mm256_madd_epi16(pairs, run_scales));
                    }
                }
            }
            let d = half(p.add(208));
            for v in 0..V {
                let d = _mm256_mul_ps(d, broadcast(acts[v].scale.add(sb)));
                acc[v] = _mm256_fmadd_ps(d, _mm256_cvtepi32_ps(sum[v]), acc[v]);
            }
        }
        let mut out = [0.0; V];
        for v in 0..V {
            out[v] = hsum(acc[v]);
        }
        out
    }
}

variants!(row_q6_k, row4_q6_k, q6_k_rows);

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

/// Row kernel for IQ4_XS: super-blocks of eight runs of 32, each laid out
/// like an IQ4_NL block, with a 6-bit scale per run.
/// `weight = d * (scale - 32) * level[nibble]`.
///
/// The levels are looked up with `pshufb`. Runs alternate between two
/// accumulators so consecutive runs do not wait on each other.
#[target_feature(enable = "avx2,fma,f16c")]
#[inline]
unsafe fn iq4_xs_rows<const V: usize>(row: *const u8, n: usize, acts: &[ActRef; V]) -> [f32; V] {
    let table = levels(&quant::IQ4_NL_LEVELS);
    let mut acc = [[_mm256_setzero_ps(); 2]; V];
    let mut out = [0.0; V];
    // SAFETY: the caller guarantees `row` holds `n / 256` super-blocks of
    // 136 bytes and each of `acts` describes `n` quantized activations.
    unsafe {
        for sb in 0..n / 256 {
            let p = row.add(sb * 136);
            let mut d = [half(p); V];
            for v in 0..V {
                d[v] = _mm256_mul_ps(d[v], broadcast(acts[v].scale.add(sb)));
            }
            // Two high bits of each scale in a 16-bit word, four low bits
            // in a nibble of the next four bytes.
            let high = (p.add(2) as *const u16).read_unaligned() as u32;
            let low = word(p.add(4));
            for ib in 0..8 {
                let bits = ((low >> (4 * ib)) & 0x0f) | (((high >> (2 * ib)) & 3) << 4);
                let scale = _mm256_set1_ps(bits as f32 - 32.0);
                let weights = _mm256_shuffle_epi8(table, nibbles(p.add(8 + 16 * ib)));
                for v in 0..V {
                    let at = acts[v].q.add(sb * 256 + 32 * ib) as *const __m256i;
                    let sums = dot_signed(weights, _mm256_loadu_si256(at));
                    let scale = _mm256_mul_ps(d[v], scale);
                    acc[v][ib % 2] = _mm256_fmadd_ps(scale, sums, acc[v][ib % 2]);
                }
            }
        }
        for v in 0..V {
            out[v] = hsum(_mm256_add_ps(acc[v][0], acc[v][1]));
        }
    }
    out
}

variants!(row_iq4_xs, row4_iq4_xs, iq4_xs_rows);

// ---------------------------------------------------------------------------
// Ternary formats
// ---------------------------------------------------------------------------

/// The weights plus one of the TQ2_0 block at `p`, in order, 32 to a register.
/// A valid file has none above two.
///
/// The block has two halves of 32 bytes of 2-bit values. Byte `m` of a half
/// holds weights `m`, `m + 32`, `m + 64` and `m + 96` of its 128, lowest bits
/// first.
#[target_feature(enable = "avx2,fma,f16c")]
#[inline]
unsafe fn tq2_0_digits(p: *const u8) -> [__m256i; 8] {
    let mut digits = [_mm256_setzero_si256(); 8];
    for (half, digits) in digits.chunks_exact_mut(4).enumerate() {
        // SAFETY: the caller guarantees a block of 66 bytes at `p`.
        let bytes = unsafe { _mm256_loadu_si256(p.add(32 * half) as *const __m256i) };
        let parts = [
            bytes,
            _mm256_srli_epi16::<2>(bytes),
            _mm256_srli_epi16::<4>(bytes),
            _mm256_srli_epi16::<6>(bytes),
        ];
        for (digits, part) in digits.iter_mut().zip(parts) {
            *digits = _mm256_and_si256(part, _mm256_set1_epi8(3));
        }
    }
    digits
}

/// The first digit of each byte of ternary weights. The bytes have 128 more
/// than a file's.
///
/// A byte holds its digits as a fraction of 256, the first one most
/// significant. A digit is zero below a third and two above two thirds, so two
/// comparisons count it. AVX2 compares signed bytes only, hence the 128.
#[target_feature(enable = "avx2,fma,f16c")]
#[inline]
unsafe fn first_digits(x: __m256i) -> __m256i {
    let limits = [85, 170].map(|limit: i32| _mm256_set1_epi8((limit - 128) as i8));
    let above = limits.map(|limit| _mm256_cmpgt_epi8(x, limit));
    _mm256_abs_epi8(_mm256_add_epi8(above[0], above[1]))
}

/// Times three, without what goes over a byte: the fractions that begin with
/// the digits after the first. They still have 128 more, as three times 128 is
/// 128 above a multiple of 256.
#[target_feature(enable = "avx2,fma,f16c")]
#[inline]
unsafe fn next_digits(x: __m256i) -> __m256i {
    _mm256_add_epi8(x, _mm256_add_epi8(x, x))
}

/// The weights plus one of the TQ1_0 block at `p`, in order, 32 to a register.
///
/// The block has a run of 32 bytes of five weights each, one of 16, and one of
/// 4 bytes of four weights each. Digit `n` of byte `m` in a run is weight
/// `n * length + m` of its weights.
#[target_feature(enable = "avx2,fma,f16c")]
#[inline]
unsafe fn tq1_0_digits(p: *const u8) -> [__m256i; 8] {
    let more = _mm256_set1_epi8(-128);
    let mut digits = [_mm256_setzero_si256(); 8];
    // SAFETY: the caller guarantees a block of 54 bytes at `p`.
    unsafe {
        let mut run = _mm256_xor_si256(_mm256_loadu_si256(p as *const __m256i), more);
        for digits in &mut digits[..5] {
            *digits = first_digits(run);
            run = next_digits(run);
        }
        // Two digits of the 16 bytes fit a register, and the last one of them
        // with all of the 4 bytes.
        let bytes = _mm_loadu_si128(p.add(32) as *const __m128i);
        let twice = _mm256_xor_si256(_mm256_broadcastsi128_si256(bytes), more);
        let pair = _mm256_blend_epi32::<0xf0>(twice, next_digits(twice));
        let after = next_digits(next_digits(pair));
        let last = _mm256_castsi256_si128(next_digits(next_digits(after)));
        digits[5] = first_digits(pair);
        digits[6] = first_digits(after);
        // Each four of these bytes are one digit.
        let four = _mm_set1_epi32((word(p.add(48)) ^ 0x8080_8080) as i32);
        let powers = _mm256_setr_epi16(1, 1, 1, 1, 3, 3, 3, 3, 9, 9, 9, 9, 27, 27, 27, 27);
        let wide = _mm256_mullo_epi16(_mm256_cvtepu8_epi16(four), powers);
        let wide = _mm256_and_si256(wide, _mm256_set1_epi16(0xff));
        let four = _mm_packus_epi16(
            _mm256_castsi256_si128(wide),
            _mm256_extracti128_si256::<1>(wide),
        );
        digits[7] = first_digits(_mm256_set_m128i(four, last));
    }
    digits
}

/// The weights plus one of the PTQ1_0 block at `p`, in order, 32 to a register.
///
/// It is made like TQ1_0's, with runs of 16, 8 and 2 bytes.
#[target_feature(enable = "avx2,fma,f16c")]
#[inline]
unsafe fn ptq1_0_digits(p: *const u8) -> [__m256i; 4] {
    let more = _mm256_set1_epi8(-128);
    // SAFETY: the caller guarantees a block of 28 bytes at `p`.
    unsafe {
        // Two digits of the 16 bytes fit a register, and the last one of them
        // with two of the 8 bytes.
        let bytes = _mm_loadu_si128(p as *const __m128i);
        let twice = _mm256_xor_si256(_mm256_broadcastsi128_si256(bytes), more);
        let first = _mm256_blend_epi32::<0xf0>(twice, next_digits(twice));
        let second = next_digits(next_digits(first));
        let fifth = next_digits(next_digits(second));
        // The 8 bytes, and in the second half of each half their next digits.
        let bytes = (p.add(16) as *const i64).read_unaligned();
        let eight = _mm256_xor_si256(_mm256_set1_epi64x(bytes), more);
        let pair = _mm256_blend_epi32::<0xcc>(eight, next_digits(eight));
        let after = next_digits(next_digits(pair));
        let last = _mm256_castsi256_si128(next_digits(next_digits(after)));
        // Each two of the last 8 weights are one digit.
        let two = (p.add(24) as *const i16).read_unaligned();
        let two = _mm_xor_si128(_mm_set1_epi16(two), _mm256_castsi256_si128(more));
        let powers = _mm_setr_epi16(1, 1, 3, 3, 9, 9, 27, 27);
        let wide = _mm_mullo_epi16(_mm_cvtepu8_epi16(two), powers);
        let two = _mm_and_si128(wide, _mm_set1_epi16(0xff));
        let end = _mm_unpacklo_epi64(last, _mm_packus_epi16(two, two));
        [
            first_digits(first),
            first_digits(second),
            first_digits(_mm256_permute2x128_si256::<0x20>(fifth, pair)),
            first_digits(_mm256_set_m128i(end, _mm256_castsi256_si128(after))),
        ]
    }
}

/// The weights plus one of two PTQ1_0 blocks, at `p` and `r`: run `k` of 16
/// weights of the first block is the low half of register `k`, and that of the
/// second block the high half.
///
/// Each half takes the steps of [`tq1_0_digits`], so two blocks cost what one
/// would.
#[target_feature(enable = "avx2,fma,f16c")]
#[inline]
unsafe fn ptq1_0_pair(p: *const u8, r: *const u8) -> [__m256i; 8] {
    // SAFETY: the caller guarantees blocks of 28 bytes at both.
    unsafe {
        let more = _mm256_set1_epi8(-128);
        let both = |at: usize| {
            let first = _mm_loadu_si128(p.add(at) as *const __m128i);
            let second = _mm_loadu_si128(r.add(at) as *const __m128i);
            _mm256_xor_si256(_mm256_set_m128i(second, first), more)
        };
        let mut digits = [_mm256_setzero_si256(); 8];
        let mut run = both(0);
        for digits in &mut digits[..5] {
            *digits = first_digits(run);
            run = next_digits(run);
        }
        // The last 16 bytes have the run of 8 bytes at 4, and that of 2 at 12.
        let rest = both(12);
        let eight = _mm256_shuffle_epi8(rest, _mm256_set1_epi64x(0x0b0a_0908_0706_0504));
        // The first two digits of the 8 bytes, then the next two, and the last.
        let pair = _mm256_blend_epi32::<0xcc>(eight, next_digits(eight));
        let after = next_digits(next_digits(pair));
        let last = next_digits(next_digits(after));
        // The four digits of the 2 bytes, as the low bytes of eight products.
        let two = _mm256_shuffle_epi8(rest, _mm256_set1_epi32(0x800d_800cu32 as i32));
        let powers = _mm256_setr_epi16(1, 1, 3, 3, 9, 9, 27, 27, 1, 1, 3, 3, 9, 9, 27, 27);
        let low_bytes = _mm256_setr_epi64x(-1, 0x0e0c_0a08_0604_0200, -1, 0x0e0c_0a08_0604_0200);
        let two = _mm256_shuffle_epi8(_mm256_mullo_epi16(two, powers), low_bytes);
        digits[5] = first_digits(pair);
        digits[6] = first_digits(after);
        digits[7] = first_digits(_mm256_blend_epi32::<0xcc>(last, two));
        digits
    }
}

/// Row kernel for PTQ1_0: 28-byte blocks of 128 ternary weights with one half
/// scale at the end, which span four groups of activations.
///
/// It takes two blocks at a time, one in each half of the registers. The sums
/// of the activations per 16, which their quantizer already computed, take the
/// one back off every weight, in integers.
#[target_feature(enable = "avx2,fma,f16c")]
#[inline]
unsafe fn ptq1_0_rows<const V: usize>(row: *const u8, n: usize, acts: &[ActRef; V]) -> [f32; V] {
    const BYTES: usize = 28;
    let blocks = n / 128;
    let mut acc = [_mm256_setzero_ps(); V];
    let mut out = [0.0; V];
    // SAFETY: the caller guarantees `row` holds `n / 128` blocks and each of
    // `acts` describes `n` activations in groups of 32.
    unsafe {
        for block in (0..blocks / 2).map(|pair| 2 * pair) {
            let p = row.add(block * BYTES);
            let digits = ptq1_0_pair(p, p.add(BYTES));
            let ends = [half(p.add(BYTES - 2)), half(p.add(2 * BYTES - 2))];
            let scales = _mm256_blend_ps::<0xf0>(ends[0], ends[1]);
            for v in 0..V {
                let q = acts[v].q.add(block * 128);
                let taken = _mm256_loadu_si256(acts[v].sums.add(block * 8) as *const __m256i);
                let sum = ptq1_0_sums(&digits, [q, q.add(128)], taken);
                let scales = _mm256_mul_ps(scales, _mm256_loadu_ps(acts[v].scale.add(block * 4)));
                acc[v] = _mm256_fmadd_ps(sum, scales, acc[v]);
            }
        }
        for v in 0..V {
            out[v] = hsum(acc[v]);
        }
        if blocks % 2 != 0 {
            // The last block of an odd number, in both halves.
            let block = blocks - 1;
            let p = row.add(block * BYTES);
            let digits = ptq1_0_pair(p, p);
            let scale = _mm256_castps256_ps128(half(p.add(BYTES - 2)));
            for v in 0..V {
                let q = acts[v].q.add(block * 128);
                let taken = _mm_loadu_si128(acts[v].sums.add(block * 8) as *const __m128i);
                let sum = ptq1_0_sums(&digits, [q, q], _mm256_broadcastsi128_si256(taken));
                let scales = _mm_mul_ps(scale, _mm_loadu_ps(acts[v].scale.add(block * 4)));
                let sum = _mm_mul_ps(_mm256_castps256_ps128(sum), scales);
                out[v] += hsum(_mm256_zextps128_ps256(sum));
            }
        }
    }
    out
}

/// The sums of two PTQ1_0 blocks with the weights `digits`, one per group of 32
/// activations: the four of the first block, then the four of the second. Their
/// activations are at `q`, and `taken` has the sums of those per 16.
#[target_feature(enable = "avx2,fma,f16c")]
#[inline]
unsafe fn ptq1_0_sums(digits: &[__m256i; 8], q: [*const i8; 2], taken: __m256i) -> __m256 {
    let ones = _mm256_set1_epi16(1);
    let mut groups = [_mm256_setzero_si256(); 4];
    // SAFETY: the caller guarantees 128 activations at both addresses.
    unsafe {
        for (g, group) in groups.iter_mut().enumerate() {
            let mut products = [_mm256_setzero_si256(); 2];
            for (i, products) in products.iter_mut().enumerate() {
                let run = 2 * g + i;
                let first = q[0].add(16 * run) as *const __m128i;
                let second = q[1].add(16 * run) as *const __m128i;
                *products = _mm256_maddubs_epi16(digits[run], _mm256_loadu2_m128i(second, first));
            }
            // Four products of at most 256 fit 16 bits.
            *group = _mm256_madd_epi16(_mm256_add_epi16(products[0], products[1]), ones);
        }
    }
    // Sums of eight such lanes still do.
    let low = _mm256_madd_epi16(_mm256_packs_epi32(groups[0], groups[1]), ones);
    let high = _mm256_madd_epi16(_mm256_packs_epi32(groups[2], groups[3]), ones);
    let sum = _mm256_madd_epi16(_mm256_packs_epi32(low, high), ones);
    _mm256_cvtepi32_ps(_mm256_sub_epi32(sum, _mm256_madd_epi16(taken, ones)))
}

variants!(row_ptq1_0, row4_ptq1_0, ptq1_0_rows);

/// Row kernel for TQ2_0, whose weights are two bits each, and for TQ1_0, which has
/// five of them in a byte. A block has 256 weights and ends with their half scale.
///
/// They come as one more than they are, so they are multiplied as unsigned numbers. The
/// sums of all products of a block fit in 16 bits. The sums of the activations
/// per 16, which their quantizer already computed, then take the one back off
/// every weight, also in integers.
#[target_feature(enable = "avx2,fma,f16c")]
#[inline]
unsafe fn ternary_rows<const TWO_BITS: bool, const V: usize>(
    row: *const u8,
    n: usize,
    acts: &[ActRef; V],
) -> [f32; V] {
    let block_bytes = if TWO_BITS { 66 } else { 54 };
    let mut acc = [_mm256_setzero_ps(); V];
    let mut out = [0.0; V];
    // SAFETY: the caller guarantees `row` holds `n / 256` blocks and each of
    // `acts` describes `n` activations in groups of 256.
    unsafe {
        for block in 0..n / 256 {
            let p = row.add(block * block_bytes);
            let digits = match TWO_BITS {
                true => tq2_0_digits(p),
                false => tq1_0_digits(p),
            };
            let mut sum = [_mm256_setzero_si256(); V];
            for (run, digits) in digits.into_iter().enumerate() {
                for v in 0..V {
                    let acts = acts[v].q.add(block * 256 + 32 * run) as *const __m256i;
                    let pairs = _mm256_maddubs_epi16(digits, _mm256_loadu_si256(acts));
                    sum[v] = _mm256_add_epi16(sum[v], pairs);
                }
            }
            let d = half(p.add(block_bytes - 2));
            for v in 0..V {
                let sums = acts[v].sums.add(block * 16) as *const __m256i;
                let sum = _mm256_sub_epi16(sum[v], _mm256_loadu_si256(sums));
                let sum = _mm256_madd_epi16(sum, _mm256_set1_epi16(1));
                let scale = _mm256_mul_ps(d, broadcast(acts[v].scale.add(block)));
                acc[v] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(sum), scale, acc[v]);
            }
        }
        for v in 0..V {
            out[v] = hsum(acc[v]);
        }
    }
    out
}

variants!(row_tq2_0, row4_tq2_0, ternary_rows, true);
variants!(row_tq1_0, row4_tq1_0, ternary_rows, false);

// ---------------------------------------------------------------------------
// Low-bit formats
// ---------------------------------------------------------------------------

/// Run `run` of 32 weights of a block of the low-bit format `F` (see
/// [`low`]): their magnitudes, and a byte of one or minus one with the sign
/// of each. The formats without signs have unsigned weights above their zero
/// point.
#[target_feature(enable = "avx2,fma,f16c")]
#[inline]
unsafe fn low_run<const F: u8>(
    tables: low::Tables,
    block: *const u8,
    run: usize,
) -> (__m256i, __m256i) {
    let ones = _mm256_set1_epi8(1);
    // SAFETY: the caller guarantees a whole block and the format's tables,
    // and `run` is below 8.
    unsafe {
        match F {
            // Four runs of 2-bit weights in each 32 bytes. Q3_K has a third
            // bit for each weight, in the first 32 bytes.
            low::Q2_K | low::Q3_K => {
                let first = if F == low::Q2_K { 16 } else { 32 };
                let at = block.add(first + run / 4 * 32);
                let bytes = _mm256_loadu_si256(at as *const __m256i);
                let shift = _mm_cvtsi32_si128(2 * (run % 4) as i32);
                let mut weights =
                    _mm256_and_si256(_mm256_srl_epi16(bytes, shift), _mm256_set1_epi8(3));
                if F == low::Q3_K {
                    let bits = _mm256_loadu_si256(block as *const __m256i);
                    let bit = _mm256_set1_epi8((1u8 << run) as i8);
                    let set = _mm256_cmpeq_epi8(_mm256_and_si256(bits, bit), bit);
                    let four = _mm256_and_si256(set, _mm256_set1_epi8(4));
                    weights = _mm256_or_si256(weights, four);
                }
                (weights, ones)
            }
            low::IQ1_S | low::IQ1_M => (
                four_entries(tables.grid, low::places::<F>(block, run)),
                ones,
            ),
            low::IQ3_XXS => {
                let signs = four_entries(tables.signs, low::sign_places::<F>(block, run));
                (eight_words(low::iq3_words::<F>(block, run)), signs)
            }
            low::IQ3_S => {
                let signs = signs_of(low::sign_bits::<F>(block, run));
                (eight_words(low::iq3_words::<F>(block, run)), signs)
            }
            low::IQ2_S => {
                let weights = four_entries(tables.grid, low::places::<F>(block, run));
                (weights, signs_of(low::sign_bits::<F>(block, run)))
            }
            _ => {
                let weights = four_entries(tables.grid, low::places::<F>(block, run));
                let signs = four_entries(tables.signs, low::sign_places::<F>(block, run));
                (weights, signs)
            }
        }
    }
}

/// Four entries of a table, side by side.
#[target_feature(enable = "avx2,fma,f16c")]
#[inline]
unsafe fn four_entries(table: *const u64, places: [usize; 4]) -> __m256i {
    // Each half of the register is two loads, straight into place.
    macro_rules! two {
        ($first:literal, $second:literal) => {{
            let low = _mm_loadl_epi64(table.add(places[$first]) as *const __m128i);
            let high = table.add(places[$second]) as *const f64;
            _mm_castpd_si128(_mm_loadh_pd(_mm_castsi128_pd(low), high))
        }};
    }
    // SAFETY: the caller guarantees the places lie inside the table.
    unsafe {
        let (low, high) = (two!(0, 1), two!(2, 3));
        _mm256_set_m128i(high, low)
    }
}

/// Eight words side by side, without a trip through memory: a load that
/// covers several fresh stores waits for all of them.
#[target_feature(enable = "avx2,fma,f16c")]
#[inline]
unsafe fn eight_words(words: [u32; 8]) -> __m256i {
    let [a, b, c, d, e, f, g, h] = words;
    _mm256_setr_epi32(
        a as i32, b as i32, c as i32, d as i32, e as i32, f as i32, g as i32, h as i32,
    )
}

/// A shuffle that repeats each of four bytes eight times, where both halves
/// of the register hold all four.
#[target_feature(enable = "avx2,fma,f16c")]
#[inline]
unsafe fn eight_of_each() -> __m256i {
    let low = _mm_set_epi64x(0x0101_0101_0101_0101, 0);
    let high = _mm_set_epi64x(0x0303_0303_0303_0303, 0x0202_0202_0202_0202);
    _mm256_set_m128i(high, low)
}

/// Minus one for each of 32 bytes whose bit of `bits` is set, and one for the
/// others.
#[target_feature(enable = "avx2,fma,f16c")]
#[inline]
unsafe fn signs_of(bits: u32) -> __m256i {
    let bytes = _mm256_shuffle_epi8(_mm256_set1_epi32(bits as i32), eight_of_each());
    let places = _mm256_set1_epi64x(0x8040_2010_0804_0201u64 as i64);
    let set = _mm256_cmpeq_epi8(_mm256_and_si256(bytes, places), places);
    _mm256_or_si256(set, _mm256_set1_epi8(1))
}

/// The row kernel of Q1_0: blocks of 128 signs, a set bit for plus, times one
/// scale. The activations take the signs and are added up.
#[target_feature(enable = "avx2,fma,f16c")]
#[inline]
unsafe fn q1_0_rows<const V: usize>(row: *const u8, n: usize, acts: &[ActRef; V]) -> [f32; V] {
    let mut total = [_mm256_setzero_ps(); V];
    let mut out = [0.0; V];
    // SAFETY: the caller guarantees `row` holds `n / 128` blocks of 18 bytes
    // and each of `acts` describes `n` activations in groups of 32.
    unsafe {
        for b in 0..n / 128 {
            let block = row.add(b * 18);
            let mut sum = [_mm256_setzero_ps(); V];
            for g in 0..4 {
                let bits = (block.add(2 + 4 * g) as *const u32).read_unaligned();
                let signs = signs_of(!bits);
                for v in 0..V {
                    let at = acts[v].q.add(b * 128 + g * 32) as *const __m256i;
                    let signed = _mm256_sign_epi8(_mm256_loadu_si256(at), signs);
                    let pairs = _mm256_maddubs_epi16(_mm256_set1_epi8(1), signed);
                    let integers = _mm256_madd_epi16(pairs, _mm256_set1_epi16(1));
                    let scale = broadcast(acts[v].scale.add(b * 4 + g));
                    sum[v] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(integers), scale, sum[v]);
                }
            }
            let scale = f16_to_f32((block as *const u16).read_unaligned());
            for v in 0..V {
                total[v] = _mm256_fmadd_ps(sum[v], _mm256_set1_ps(scale), total[v]);
            }
        }
        for v in 0..V {
            out[v] = hsum(total[v]);
        }
    }
    out
}

variants!(row_q1_0, row4_q1_0, q1_0_rows);

/// The row kernel of the low-bit format `F`.
///
/// Products are added in pairs to 16 bits, and the factors of the two
/// sub-blocks of a run multiply and widen them in one instruction. Zero
/// points and minimums come off through the sums of the activations. Only
/// the block's scale is a float.
#[target_feature(enable = "avx2,fma,f16c")]
#[inline]
unsafe fn low_rows<const F: u8, const V: usize>(
    row: *const u8,
    n: usize,
    acts: &[ActRef; V],
) -> [f32; V] {
    let mut total = [0.0f32; V];
    let tables = low::tables::<F>();
    // The two factors of a run, for the 8 pairs of products in each half.
    let halves = _mm256_set_m128i(_mm_set1_epi16(0x0302), _mm_set1_epi16(0x0100));
    for g in 0..n / 256 {
        // SAFETY: the caller guarantees `row` holds `n / 256` blocks and
        // each of `acts` describes `n` activations in groups of 256.
        unsafe {
            let block = row.add(g * low::bytes(F));
            let scales = low::scales::<F>(block);
            let mut sum = [_mm256_setzero_si256(); V];
            for run in 0..8 {
                let (weights, signs) = low_run::<F>(tables, block, run);
                let two = scales.factors.as_ptr().add(2 * run) as *const i32;
                let factors = _mm256_set1_epi32(two.read_unaligned());
                let factors = _mm256_shuffle_epi8(factors, halves);
                for v in 0..V {
                    let at = acts[v].q.add(g * 256 + run * 32) as *const __m256i;
                    let mut run_acts = _mm256_loadu_si256(at);
                    if low::signed(F) {
                        // The activations take the signs of the weights.
                        run_acts = _mm256_sign_epi8(run_acts, signs);
                    }
                    let pairs = _mm256_maddubs_epi16(weights, run_acts);
                    sum[v] = _mm256_add_epi32(sum[v], _mm256_madd_epi16(pairs, factors));
                }
            }
            for v in 0..V {
                let mut integer = add_lanes(sum[v]);
                let sums = _mm256_loadu_si256(acts[v].sums.add(g * 16) as *const __m256i);
                if low::zero(F) != 0 {
                    integer -= low::zero(F) * weigh(&scales.factors, sums);
                }
                let mut value = scales.scale * integer as f32;
                if F == low::Q2_K {
                    value -= scales.minimum * weigh(&scales.minimums, sums) as f32;
                }
                total[v] += value * *acts[v].scale.add(g);
            }
        }
    }
    total
}

/// The sums of a block's activations times 16 integers of it.
#[target_feature(enable = "avx2,fma,f16c")]
#[inline]
unsafe fn weigh(by: &[i16; 16], sums: __m256i) -> i32 {
    // SAFETY: the array is 32 readable bytes.
    unsafe {
        let by = _mm256_loadu_si256(by.as_ptr() as *const __m256i);
        add_lanes(_mm256_madd_epi16(by, sums))
    }
}

/// [`low_rows`] for one vector.
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn row_low<const F: u8>(row: *const u8, n: usize, act: ActRef) -> f32 {
    // SAFETY: forwarded contract.
    unsafe { low_rows::<F, 1>(row, n, &[act])[0] }
}

/// [`low_rows`] for four vectors.
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn row4_low<const F: u8>(row: *const u8, n: usize, acts: &[ActRef; 4]) -> [f32; 4] {
    // SAFETY: forwarded contract.
    unsafe { low_rows::<F, 4>(row, n, acts) }
}

/// Adds the eight lanes of an integer register.
#[target_feature(enable = "avx2,fma,f16c")]
#[inline]
unsafe fn add_lanes(v: __m256i) -> i32 {
    let quad = _mm_add_epi32(_mm256_castsi256_si128(v), _mm256_extracti128_si256::<1>(v));
    let pair = _mm_add_epi32(quad, _mm_unpackhi_epi64(quad, quad));
    let single = _mm_add_epi32(pair, _mm_shuffle_epi32::<1>(pair));
    _mm_cvtsi128_si32(single)
}

/// Fills a tile with rows of the low-bit format `F`.
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn fill_low<const F: u8>(tile: &mut Tile, rows: [*const u8; 8]) -> bool {
    let q = tile.q.as_mut_ptr();
    let tables = low::tables::<F>();
    let mut has_offset = false;
    for block in 0..tile.cols / 256 {
        // SAFETY: `tile_fill` guarantees blocks for every column of eight
        // rows, and `prepare` sized the tile for them.
        unsafe {
            let at = rows.map(|row| row.add(block * low::bytes(F)));
            for run in 0..8 {
                let weights = at.map(|row| {
                    let (weights, signs) = low_run::<F>(tables, row, run);
                    match F {
                        low::Q2_K | low::Q3_K => weights,
                        low::IQ1_S | low::IQ1_M => {
                            _mm256_sub_epi8(weights, _mm256_set1_epi8(low::zero(F) as i8))
                        }
                        _ => _mm256_sign_epi8(weights, signs),
                    }
                });
                store_columns(q.add((block * 8 + run) * 256), weights);
            }
            let scales = at.map(|row| low::scales::<F>(row));
            // Tiles keep the zero point of Q3_K in their offsets. The other
            // formats have none there.
            let zero = if F == low::Q3_K { low::zero(F) } else { 0 };
            has_offset |= store_low_scales(tile, block, &scales, zero as f32, F == low::Q2_K);
        }
    }
    has_offset
}

/// Writes the scales and the offsets of block `block` of a tile of a low-bit
/// format, whose unsigned weights lie above `zero`, or have minimums. Returns
/// true if some offset is not zero. One function for all of the formats, to
/// be small.
#[target_feature(enable = "avx2,fma,f16c")]
#[inline(never)]
unsafe fn store_low_scales(
    tile: &mut Tile,
    block: usize,
    rows: &[low::Scales; 8],
    zero: f32,
    minimums: bool,
) -> bool {
    let mut any = _mm256_setzero_ps();
    // SAFETY: the caller guarantees that the tile has the block.
    unsafe {
        for half in 0..2 {
            let mut values = [_mm256_setzero_ps(); 8];
            let mut offsets = values;
            for (r, row) in rows.iter().enumerate() {
                let floats = |integers: &[i16; 16]| {
                    let part = integers.as_ptr().add(half * 8) as *const __m128i;
                    _mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(_mm_loadu_si128(part)))
                };
                values[r] = _mm256_mul_ps(_mm256_set1_ps(row.scale), floats(&row.factors));
                offsets[r] = if minimums {
                    let product = _mm256_mul_ps(_mm256_set1_ps(row.minimum), floats(&row.minimums));
                    _mm256_xor_ps(product, _mm256_set1_ps(-0.0))
                } else {
                    // Zero times a scale that is not a number is not one
                    // either, as in the portable fill.
                    let product = _mm256_mul_ps(_mm256_set1_ps(zero), values[r]);
                    _mm256_sub_ps(_mm256_setzero_ps(), product)
                };
                let some = _mm256_cmp_ps::<_CMP_NEQ_UQ>(offsets[r], _mm256_setzero_ps());
                any = _mm256_or_ps(any, some);
            }
            let first = (block * 16 + half * 8) * 8;
            store_affine(tile.scale.as_mut_ptr().add(first), values, 1);
            store_affine(tile.offset.as_mut_ptr().add(first), offsets, 1);
        }
    }
    _mm256_movemask_ps(any) != 0
}
