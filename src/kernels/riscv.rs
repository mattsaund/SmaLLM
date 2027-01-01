//! RISC-V kernels on the vector extension, version 1.0 (RVV).
//!
//! Vectors have no fixed size here. A CPU's registers hold 128 bits or any
//! power of two above, and a program asks how many. The loops over floats
//! take whatever there is. The kernels for blocks of weights know how many
//! elements they need, 16 or 32, so each is built three times, for registers
//! of 128, 256 and 512 bits and more, with those elements in as few
//! registers as hold them (see `block_kernels`).
//!
//! Rust has no intrinsics for these instructions yet, so every kernel is
//! inline assembly. The assembler learns the extension inside of each block
//! only: the rest of the program runs on any 64-bit RISC-V.
//!
//! There is no instruction that multiplies four pairs of bytes and adds
//! them, which the tiles of x86 and ARM are made for. Tiles here hold one
//! column after another instead ([`Tile::run`]), a weight of each row in
//! each byte of a register, and `vwmacc.vx` multiplies all of them by one
//! activation. The products are added in 16 bits for as long as they fit,
//! which the size of the format's weights decides.
//!
//! Prompts are where the arithmetic counts, so the tile kernel is the one
//! that has to be fast. A row at a time, generation waits for memory.

use std::arch::asm;
use std::slice;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, Ordering};

use super::scalar;
use super::{
    ActRef, DotQuant, FloatRows, GEMM_COLS, Kernels, Q4_BYTES, Q4Rows, Q8_GROUP, Q8Rows, Vectors,
    Widen,
};
use crate::tensor::TensorType;
use crate::tensor::f16::{bf16_to_f32, f16_to_f32};
use crate::tensor::quant::{self, Group, Tile};

/// Assembly with the vector extension: the lines, then the operands. Every
/// vector register is given up, which costs nothing, since the compiler
/// keeps nothing in them.
macro_rules! rvv {
    ([$($line:expr),+ $(,)?], $($operand:tt)*) => {
        asm!(
            ".option push",
            ".option arch, +v, +zvfhmin",
            $($line,)+
            ".option pop",
            $($operand)*
            out("v0") _, out("v1") _, out("v2") _, out("v3") _,
            out("v4") _, out("v5") _, out("v6") _, out("v7") _,
            out("v8") _, out("v9") _, out("v10") _, out("v11") _,
            out("v12") _, out("v13") _, out("v14") _, out("v15") _,
            out("v16") _, out("v17") _, out("v18") _, out("v19") _,
            out("v20") _, out("v21") _, out("v22") _, out("v23") _,
            out("v24") _, out("v25") _, out("v26") _, out("v27") _,
            out("v28") _, out("v29") _, out("v30") _, out("v31") _,
            options(nostack)
        )
    };
}

/// Adds the lanes of the eight registers from `v16` into the float `{out}`.
/// Halves are added first, since a reduction takes a step for each lane. The
/// lanes past the last element hold zeros.
macro_rules! fold {
    () => {
        "vsetvli {t}, zero, e32, m4, ta, ma
         vfadd.vv v16, v16, v20
         vsetvli {t}, zero, e32, m2, ta, ma
         vfadd.vv v16, v16, v18
         vsetvli {t}, zero, e32, m1, ta, ma
         vfadd.vv v16, v16, v17
         vmv.s.x v0, zero
         vfredusum.vs v0, v16, v0
         vfmv.f.s {out}, v0"
    };
}

/// `v8 = exp(v8)`, in four registers each: [`scalar::exp_approx`], step by
/// step. It uses `v12` to `v23`, and `with_exp` gives it its constants.
macro_rules! exp {
    () => {
        "vfmax.vf v8, v8, {lowest}
         vfmin.vf v8, v8, {highest}
         vfmul.vf v12, v8, {log2_e}
         vfadd.vf v12, v12, {round}
         vfsub.vf v16, v12, {round}
         vfnmsac.vf v8, {ln2_high}, v16
         vfnmsac.vf v8, {ln2_low}, v16
         vfmul.vf v20, v8, {c6}
         vfadd.vf v20, v20, {c5}
         vfmul.vv v20, v20, v8
         vfadd.vf v20, v20, {c4}
         vfmul.vv v20, v20, v8
         vfadd.vf v20, v20, {c3}
         vfmul.vv v20, v20, v8
         vfadd.vf v20, v20, {c2}
         vfmul.vv v20, v20, v8
         vfadd.vf v20, v20, {one}
         vfmul.vv v20, v20, v8
         vfadd.vf v20, v20, {one}
         vsub.vx v12, v12, {bias}
         vsll.vi v12, v12, 23
         vfmul.vv v8, v20, v12"
    };
}

/// [`rvv`] with the constants of [`exp`].
macro_rules! with_exp {
    ([$($line:expr),+ $(,)?], $($operand:tt)*) => {
        rvv!(
            [$($line),+],
            $($operand)*
            lowest = in(freg) -87.0f32,
            highest = in(freg) 88.0f32,
            log2_e = in(freg) std::f32::consts::LOG2_E,
            round = in(freg) ROUND,
            ln2_high = in(freg) 0.693_145_75f32,
            ln2_low = in(freg) 1.428_606_8e-6f32,
            c6 = in(freg) 1.0f32 / 720.0,
            c5 = in(freg) 1.0f32 / 120.0,
            c4 = in(freg) 1.0f32 / 24.0,
            c3 = in(freg) 1.0f32 / 6.0,
            c2 = in(freg) 0.5f32,
            one = in(freg) 1.0f32,
            bias = in(reg) ROUND.to_bits() - 127,
        )
    };
}

/// Adding 1.5 * 2^23 rounds a float to an integer, in its low bits.
const ROUND: f32 = 12_582_912.0;

/// The end of a run for one of four vectors in [`tile_dot4`]: its sums in
/// four registers from `$sums`, times the scales in `v4` and its own, and the
/// offsets in `v8` where there are any, go to its outputs.
macro_rules! add_scaled {
    ($sums:literal, $factor:literal, $below:literal) => {
        concat!(
            "vle32.v v0, ({out})
             vfcvt.f.x.v ",
            $sums,
            ", ",
            $sums,
            "
             vfmul.vv ",
            $sums,
            ", ",
            $sums,
            ", v4
             vfmacc.vf v0, ",
            $factor,
            ", ",
            $sums,
            "
             beqz {offset}, 6f
             vfmacc.vf v0, ",
            $below,
            ", v8
             6:
             vse32.v v0, ({out})
             add {out}, {out}, {row}"
        )
    };
}

/// What this CPU's vectors can do.
#[derive(Clone, Copy, Debug)]
struct Unit {
    /// Bits in a register.
    bits: usize,
    /// Whether it turns 16-bit floats into 32-bit ones and back (Zvfhmin).
    half: bool,
}

/// Set where [`Unit::half`] is, for the kernels of 16-bit floats. They fall
/// back to portable code without it.
static HALF: AtomicBool = AtomicBool::new(false);

fn has_half() -> bool {
    HALF.load(Ordering::Relaxed)
}

/// The kernels for this CPU, or `None` where it has no vectors of version
/// 1.0, or where the system does not say so.
pub(super) fn kernels() -> Option<&'static Kernels> {
    static TABLE: OnceLock<Option<Kernels>> = OnceLock::new();
    let table = TABLE.get_or_init(|| {
        let unit = probe()?;
        HALF.store(unit.half, Ordering::Relaxed);
        Some(table(unit))
    });
    table.as_ref()
}

/// Asks Linux. Its answer about the ratified extension is what counts: early
/// chips have an older version, whose instructions mean other things, and
/// some systems of theirs report the same letter for it.
#[cfg(any(target_os = "linux", target_os = "android"))]
fn probe() -> Option<Unit> {
    unsafe extern "C" {
        fn getauxval(kind: usize) -> usize;
        fn syscall(number: i64, ...) -> i64;
    }
    const AT_HWCAP: usize = 16;
    const RISCV_HWPROBE: i64 = 258;
    const EXTENSIONS: u64 = 4;
    // SAFETY: a plain question to the C library.
    if unsafe { getauxval(AT_HWCAP) } >> (b'v' - b'a') & 1 == 0 {
        return None;
    }
    let mut pair = [EXTENSIONS, 0u64];
    // SAFETY: one pair of a key and its value, which the kernel fills in, for
    // every CPU there is.
    let status = unsafe {
        syscall(
            RISCV_HWPROBE,
            pair.as_mut_ptr(),
            1usize,
            0usize,
            0usize,
            0usize,
        )
    };
    let extensions = if status == 0 && pair[0] == EXTENSIONS {
        pair[1]
    } else {
        0
    };
    let cpuinfo = std::fs::read_to_string("/proc/cpuinfo").unwrap_or_default();
    let (vectors, half) = understand(extensions, &cpuinfo);
    if !vectors {
        return None;
    }
    let bytes: usize;
    // SAFETY: the CPU has the extension, whose register of this name says
    // how many bytes a vector register holds.
    unsafe { rvv!(["csrr {bytes}, vlenb"], bytes = out(reg) bytes,) };
    Some(Unit {
        bits: bytes * 8,
        half,
    })
}

/// Whether there are vectors of version 1.0, and whether they convert 16-bit
/// floats. `extensions` is Linux's answer about them, or 0 where it has none,
/// and `cpuinfo` its list of CPUs. Either is enough.
///
/// The answer has no word about vectors before Linux 6.5, and none about
/// those floats before 6.8. Later ones may name the larger extension alone
/// (Zvfh, which includes Zvfhmin), as they do for SpacemiT's K1. The list
/// names parts that only version 1.0 has, or the maker of a chip that is
/// known to have it, SpacemiT.
#[cfg(any(target_os = "linux", target_os = "android"))]
fn understand(extensions: u64, cpuinfo: &str) -> (bool, bool) {
    let value = |name: &str| {
        let line = cpuinfo.lines().find(|line| line.starts_with(name));
        line.and_then(|line| line.split(':').nth(1))
            .unwrap_or("")
            .trim()
    };
    let isa = value("isa");
    let known = value("mvendorid") == "0x710";
    let vectors = extensions >> 2 & 1 == 1;
    let half = extensions >> 30 & 0b11 != 0;
    (
        vectors || known || isa.contains("_zv"),
        half || known || isa.contains("_zvfh"),
    )
}

/// Other systems are not asked yet. They run the portable kernels.
#[cfg(not(any(target_os = "linux", target_os = "android")))]
fn probe() -> Option<Unit> {
    None
}

/// The table for a CPU's vectors.
fn table(unit: Unit) -> Kernels {
    // Those for registers of 512 bits do for wider ones too.
    let (name, row_quant, gemm, decode): (_, fn(TensorType) -> DotQuant, _, _) = match unit.bits {
        ..=255 => (
            "rvv128",
            v128::row_quant as _,
            v128::gemm as super::GemmFn,
            v128::decoder as fn(TensorType) -> Option<quant::Decoder>,
        ),
        256..=511 => (
            "rvv256",
            v256::row_quant as _,
            v256::gemm as _,
            v256::decoder as _,
        ),
        512..=1023 => (
            "rvv512",
            v512::row_quant as _,
            v512::gemm as _,
            v512::decoder as _,
        ),
        _ => (
            "rvv1024",
            v512::row_quant as _,
            v512::gemm as _,
            v512::decoder as _,
        ),
    };
    DECODER.get_or_init(|| decode);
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
        to_q8: scalar::to_q8,
        to_q4: scalar::to_q4,
        hadamard: scalar::hadamard_blocks,
        widen_rows_q8,
        widen_rows_q4,
        gemm,
        to_panel: scalar::to_panel,
        gemm_q8: None,
        quantize,
        mul_f32,
        mul_f16,
        mul_bf16,
        mul_f8,
        lone_rows: 1,
        widen_f16,
        widen_bf16,
        widen_f8: scalar::widen_f8,
        widen_q8,
        row_quant,
        row_quant4: |_| None,
        // A row for each byte of a register, 64 at the most.
        tile_rows: (unit.bits / 8).min(64),
        signed_tiles: true,
        tile_run: 1,
        tile_dot,
        tile_dot4: Some(tile_dot4),
        tile_fill,
    }
}

/// The decoders with vectors of this CPU's size, for [`tile_fill`].
static DECODER: OnceLock<fn(TensorType) -> Option<quant::Decoder>> = OnceLock::new();

/// See [`Kernels::dot`].
unsafe fn dot(a: *const f32, b: *const f32, n: usize) -> f32 {
    let out: f32;
    // SAFETY: the caller guarantees `n` floats behind both pointers, and the
    // loop reads as many as `vsetvli` grants of those left.
    unsafe {
        rvv!([
            "vsetvli {t}, zero, e32, m8, ta, ma",
            "vmv.v.i v16, 0",
            "beqz {n}, 3f",
            "2:",
            "vsetvli {t}, {n}, e32, m8, tu, ma",
            "vle32.v v0, ({a})",
            "vle32.v v8, ({b})",
            "vfmacc.vv v16, v0, v8",
            "slli {s}, {t}, 2",
            "add {a}, {a}, {s}",
            "add {b}, {b}, {s}",
            "sub {n}, {n}, {t}",
            "bnez {n}, 2b",
            "3:",
            fold!(),
        ],
            a = inout(reg) a => _, b = inout(reg) b => _, n = inout(reg) n => _,
            t = out(reg) _, s = out(reg) _, out = out(freg) out,
        );
    }
    out
}

/// See [`Kernels::axpy`].
unsafe fn axpy(alpha: f32, x: *const f32, y: *mut f32, n: usize) {
    if n == 0 {
        return;
    }
    // SAFETY: the caller guarantees `n` floats behind both pointers.
    unsafe {
        rvv!([
            "2:",
            "vsetvli {t}, {n}, e32, m8, ta, ma",
            "vle32.v v0, ({x})",
            "vle32.v v8, ({y})",
            "vfmacc.vf v8, {alpha}, v0",
            "vse32.v v8, ({y})",
            "slli {s}, {t}, 2",
            "add {x}, {x}, {s}",
            "add {y}, {y}, {s}",
            "sub {n}, {n}, {t}",
            "bnez {n}, 2b",
        ],
            x = inout(reg) x => _, y = inout(reg) y => _, n = inout(reg) n => _,
            alpha = in(freg) alpha, t = out(reg) _, s = out(reg) _,
        );
    }
}

/// See [`Kernels::scan_row`].
unsafe fn scan_row(
    row: *mut f32,
    x: *const f32,
    y: *const f32,
    decay: f32,
    gain: f32,
    n: usize,
) -> f32 {
    let out: f32;
    // SAFETY: the caller guarantees `n` floats behind the three pointers.
    unsafe {
        rvv!([
            "vsetvli {t}, zero, e32, m8, ta, ma",
            "vmv.v.i v16, 0",
            "beqz {n}, 3f",
            "2:",
            "vsetvli {t}, {n}, e32, m8, tu, ma",
            "vle32.v v0, ({row})",
            "vle32.v v8, ({x})",
            "vfmul.vf v0, v0, {decay}",
            "vfmacc.vf v0, {gain}, v8",
            "vse32.v v0, ({row})",
            "vle32.v v8, ({y})",
            "vfmacc.vv v16, v0, v8",
            "slli {s}, {t}, 2",
            "add {row}, {row}, {s}",
            "add {x}, {x}, {s}",
            "add {y}, {y}, {s}",
            "sub {n}, {n}, {t}",
            "bnez {n}, 2b",
            "3:",
            fold!(),
        ],
            row = inout(reg) row => _, x = inout(reg) x => _, y = inout(reg) y => _,
            n = inout(reg) n => _, decay = in(freg) decay, gain = in(freg) gain,
            t = out(reg) _, s = out(reg) _, out = out(freg) out,
        );
    }
    out
}

/// See [`Kernels::decay_row`].
unsafe fn decay_row(row: *mut f32, decays: *const f32, x: *const f32, n: usize) -> f32 {
    let out: f32;
    // SAFETY: the caller guarantees `n` floats behind the three pointers.
    unsafe {
        rvv!([
            "vsetvli {t}, zero, e32, m8, ta, ma",
            "vmv.v.i v16, 0",
            "beqz {n}, 3f",
            "2:",
            "vsetvli {t}, {n}, e32, m8, tu, ma",
            "vle32.v v0, ({row})",
            "vle32.v v8, ({decays})",
            "vfmul.vv v0, v0, v8",
            "vse32.v v0, ({row})",
            "vle32.v v8, ({x})",
            "vfmacc.vv v16, v0, v8",
            "slli {s}, {t}, 2",
            "add {row}, {row}, {s}",
            "add {decays}, {decays}, {s}",
            "add {x}, {x}, {s}",
            "sub {n}, {n}, {t}",
            "bnez {n}, 2b",
            "3:",
            fold!(),
        ],
            row = inout(reg) row => _, decays = inout(reg) decays => _, x = inout(reg) x => _,
            n = inout(reg) n => _, t = out(reg) _, s = out(reg) _, out = out(freg) out,
        );
    }
    out
}

/// See [`Kernels::selective_step`].
unsafe fn selective_step(
    state: *mut f32,
    rates: *const f32,
    deltas: *const f32,
    inputs: *const f32,
    sums: *mut f32,
    [b, c]: [f32; 2],
    n: usize,
) {
    if n == 0 {
        return;
    }
    // SAFETY: the caller guarantees `n` floats behind the five pointers.
    unsafe {
        with_exp!([
            "2:",
            "vsetvli {t}, {n}, e32, m4, ta, ma",
            "vle32.v v8, ({deltas})",
            "vle32.v v24, ({rates})",
            "vfmul.vv v8, v8, v24",
            exp!(),
            "vle32.v v24, ({state})",
            "vfmul.vv v24, v24, v8",
            "vle32.v v28, ({inputs})",
            "vfmacc.vf v24, {b}, v28",
            "vse32.v v24, ({state})",
            "vle32.v v28, ({sums})",
            "vfmacc.vf v28, {c}, v24",
            "vse32.v v28, ({sums})",
            "slli {s}, {t}, 2",
            "add {state}, {state}, {s}",
            "add {rates}, {rates}, {s}",
            "add {deltas}, {deltas}, {s}",
            "add {inputs}, {inputs}, {s}",
            "add {sums}, {sums}, {s}",
            "sub {n}, {n}, {t}",
            "bnez {n}, 2b",
        ],
            state = inout(reg) state => _, rates = inout(reg) rates => _,
            deltas = inout(reg) deltas => _, inputs = inout(reg) inputs => _,
            sums = inout(reg) sums => _, n = inout(reg) n => _,
            b = in(freg) b, c = in(freg) c, t = out(reg) _, s = out(reg) _,
        );
    }
}

/// See [`Kernels::sum_squares`].
unsafe fn sum_squares(x: *const f32, n: usize) -> f32 {
    // SAFETY: forwarded contract.
    unsafe { dot(x, x, n) }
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
    for j in 0..n {
        for h in 0..n_queries {
            // SAFETY: the caller guarantees `n_queries` queries and `n` rows
            // of `len` floats, and room for every score.
            unsafe {
                *scores.add(h * stride + j) = dot(queries.add(h * len), rows.add(j * len), len)
            };
        }
    }
}

/// The product of `n` floats and `n` 16-bit floats.
unsafe fn dot_half(a: *const f32, b: *const u16, n: usize) -> f32 {
    let out: f32;
    // SAFETY: the caller guarantees `n` elements behind both pointers.
    unsafe {
        rvv!([
            "vsetvli {t}, zero, e32, m8, ta, ma",
            "vmv.v.i v16, 0",
            "beqz {n}, 3f",
            "2:",
            "vsetvli {t}, {n}, e16, m4, ta, ma",
            "vle16.v v4, ({b})",
            "vfwcvt.f.f.v v8, v4",
            "vsetvli zero, zero, e32, m8, tu, ma",
            "vle32.v v24, ({a})",
            "vfmacc.vv v16, v8, v24",
            "slli {s}, {t}, 1",
            "add {b}, {b}, {s}",
            "add {a}, {a}, {s}",
            "add {a}, {a}, {s}",
            "sub {n}, {n}, {t}",
            "bnez {n}, 2b",
            "3:",
            fold!(),
        ],
            a = inout(reg) a => _, b = inout(reg) b => _, n = inout(reg) n => _,
            t = out(reg) _, s = out(reg) _, out = out(freg) out,
        );
    }
    out
}

/// See [`Kernels::dot_rows_any`].
unsafe fn dot_rows_half(
    queries: *const f32,
    n_queries: usize,
    rows: *const u16,
    n: usize,
    len: usize,
    scores: *mut f32,
    stride: usize,
) {
    if !has_half() {
        // SAFETY: forwarded contract.
        return unsafe { scalar::dot_rows_half(queries, n_queries, rows, n, len, scores, stride) };
    }
    for j in 0..n {
        for h in 0..n_queries {
            // SAFETY: as in `dot_rows`, with rows of 16-bit floats.
            unsafe {
                let row = rows.add(j * len);
                *scores.add(h * stride + j) = dot_half(queries.add(h * len), row, len);
            }
        }
    }
}

/// Rows added to an output at once, which is then read and written once.
const MIXED: usize = 4;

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
    if len == 0 {
        return;
    }
    for h in 0..n_queries {
        // SAFETY: the caller guarantees `n_queries` outputs of `len` floats,
        // each with `n` weights, and `n` rows as long.
        unsafe {
            let (weights, out) = (weights.add(h * stride), outs.add(h * len));
            let mut j = 0;
            while j + MIXED <= n {
                let row = rows.add(j * len);
                rvv!([
                    "2:",
                    "vsetvli {t}, {n}, e32, m8, ta, ma",
                    "vle32.v v8, ({out})",
                    "vle32.v v0, ({r0})",
                    "vfmacc.vf v8, {w0}, v0",
                    "vle32.v v0, ({r1})",
                    "vfmacc.vf v8, {w1}, v0",
                    "vle32.v v0, ({r2})",
                    "vfmacc.vf v8, {w2}, v0",
                    "vle32.v v0, ({r3})",
                    "vfmacc.vf v8, {w3}, v0",
                    "vse32.v v8, ({out})",
                    "slli {s}, {t}, 2",
                    "add {r0}, {r0}, {s}",
                    "add {r1}, {r1}, {s}",
                    "add {r2}, {r2}, {s}",
                    "add {r3}, {r3}, {s}",
                    "add {out}, {out}, {s}",
                    "sub {n}, {n}, {t}",
                    "bnez {n}, 2b",
                ],
                    r0 = inout(reg) row => _, r1 = inout(reg) row.add(len) => _,
                    r2 = inout(reg) row.add(2 * len) => _, r3 = inout(reg) row.add(3 * len) => _,
                    w0 = in(freg) *weights.add(j), w1 = in(freg) *weights.add(j + 1),
                    w2 = in(freg) *weights.add(j + 2), w3 = in(freg) *weights.add(j + 3),
                    out = inout(reg) out => _, n = inout(reg) len => _,
                    t = out(reg) _, s = out(reg) _,
                );
                j += MIXED;
            }
            for j in j..n {
                axpy(*weights.add(j), rows.add(j * len), out, len);
            }
        }
    }
}

/// See [`Kernels::mix_rows_any`].
unsafe fn mix_rows_half(
    weights: *const f32,
    n_queries: usize,
    rows: *const u16,
    n: usize,
    len: usize,
    outs: *mut f32,
    stride: usize,
) {
    if !has_half() {
        // SAFETY: forwarded contract.
        return unsafe { scalar::mix_rows_half(weights, n_queries, rows, n, len, outs, stride) };
    }
    if len == 0 {
        return;
    }
    for h in 0..n_queries {
        // SAFETY: as in `mix_rows`, with rows of 16-bit floats.
        unsafe {
            let (weights, out) = (weights.add(h * stride), outs.add(h * len));
            for j in 0..n {
                rvv!([
                    "2:",
                    "vsetvli {t}, {n}, e16, m4, ta, ma",
                    "vle16.v v4, ({row})",
                    "vfwcvt.f.f.v v16, v4",
                    "vsetvli zero, zero, e32, m8, ta, ma",
                    "vle32.v v8, ({out})",
                    "vfmacc.vf v8, {weight}, v16",
                    "vse32.v v8, ({out})",
                    "slli {s}, {t}, 1",
                    "add {row}, {row}, {s}",
                    "add {out}, {out}, {s}",
                    "add {out}, {out}, {s}",
                    "sub {n}, {n}, {t}",
                    "bnez {n}, 2b",
                ],
                    row = inout(reg) rows.add(j * len) => _, out = inout(reg) out => _,
                    n = inout(reg) len => _, weight = in(freg) *weights.add(j),
                    t = out(reg) _, s = out(reg) _,
                );
            }
        }
    }
}

/// The exact sum of the products of `n` pairs of signed bytes.
unsafe fn dot_bytes(a: *const i8, b: *const i8, n: usize) -> i32 {
    let out: i64;
    // SAFETY: the caller guarantees `n` bytes behind both pointers.
    unsafe {
        rvv!([
            "vsetvli {t}, zero, e32, m1, ta, ma",
            "vmv.v.i v24, 0",
            "beqz {n}, 3f",
            "2:",
            "vsetvli {t}, {n}, e8, m2, ta, ma",
            "vle8.v v0, ({a})",
            "vle8.v v2, ({b})",
            "vwmul.vv v8, v0, v2",
            "vsetvli zero, zero, e16, m4, ta, ma",
            "vwredsum.vs v24, v8, v24",
            "add {a}, {a}, {t}",
            "add {b}, {b}, {t}",
            "sub {n}, {n}, {t}",
            "bnez {n}, 2b",
            "3:",
            "vsetvli {t}, zero, e32, m1, ta, ma",
            "vmv.x.s {out}, v24",
        ],
            a = inout(reg) a => _, b = inout(reg) b => _, n = inout(reg) n => _,
            t = out(reg) _, out = out(reg) out,
        );
    }
    out as i32
}

/// [`scalar::product_q8_impl`] with the integers of a group at a time.
unsafe fn product_q8(query: &[i8], factors: &[f32], row: *const i8, scales: *const f32) -> f32 {
    let mut sum = 0.0;
    for (group, (query, factor)) in query.chunks(Q8_GROUP).zip(factors).enumerate() {
        // SAFETY: the caller guarantees a row as long as the query, and a
        // scale for every group of it.
        unsafe {
            let integers = dot_bytes(query.as_ptr(), row.add(group * Q8_GROUP), query.len());
            sum += integers as f32 * (factor * *scales.add(group));
        }
    }
    sum
}

/// See [`Kernels::dot_rows_any`], for rows of 8-bit integers.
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

/// [`scalar::unpack_q4`]. Half a group fits in a register of any size.
unsafe fn unpack_q4(packed: *const u8, groups: usize, out: *mut i8) {
    for group in 0..groups {
        // SAFETY: the caller guarantees `groups` packed groups, and room for
        // their integers.
        unsafe {
            rvv!([
                "vsetivli zero, 16, e8, m1, ta, ma",
                "vle8.v v0, ({packed})",
                "vand.vi v1, v0, 15",
                "vsrl.vi v2, v0, 4",
                "vadd.vi v1, v1, -8",
                "vadd.vi v2, v2, -8",
                "vse8.v v1, ({low})",
                "vse8.v v2, ({high})",
            ],
                packed = in(reg) packed.add(group * Q4_BYTES),
                low = in(reg) out.add(group * Q8_GROUP),
                high = in(reg) out.add(group * Q8_GROUP + Q4_BYTES),
            );
        }
    }
}

/// See [`Kernels::dot_rows_any`], for rows of 4-bit integers.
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

/// See [`Kernels::mix_rows_any`], for rows of 8-bit integers.
unsafe fn mix_rows_q8(
    weights: *const f32,
    n_queries: usize,
    rows: &Q8Rows,
    len: usize,
    outs: *mut f32,
    stride: usize,
) {
    let groups = len.div_ceil(Q8_GROUP);
    for h in 0..n_queries {
        for j in 0..rows.n {
            for group in 0..groups {
                let at = group * Q8_GROUP;
                // SAFETY: the caller guarantees a weight for every row, `len`
                // integers in each, a scale for every group of them, and
                // outputs of `len` floats.
                unsafe {
                    let factor =
                        *weights.add(h * stride + j) * *rows.scales.add(j * groups + group);
                    rvv!([
                        "2:",
                        "vsetvli {t}, {n}, e32, m8, ta, ma",
                        "vle8.v v0, ({row})",
                        "vsext.vf4 v8, v0",
                        "vfcvt.f.x.v v8, v8",
                        "vle32.v v16, ({out})",
                        "vfmacc.vf v16, {factor}, v8",
                        "vse32.v v16, ({out})",
                        "add {row}, {row}, {t}",
                        "slli {s}, {t}, 2",
                        "add {out}, {out}, {s}",
                        "sub {n}, {n}, {t}",
                        "bnez {n}, 2b",
                    ],
                        row = inout(reg) rows.values.add(j * len + at) => _,
                        out = inout(reg) outs.add(h * len + at) => _,
                        n = inout(reg) Q8_GROUP.min(len - at) => _,
                        factor = in(freg) factor, t = out(reg) _, s = out(reg) _,
                    );
                }
            }
        }
    }
}

/// See [`Kernels::widen_rows`], for rows of 8-bit integers. The floats of a
/// group fill eight registers of any size.
unsafe fn widen_rows_q8(rows: &Q8Rows, len: usize, out: *mut f32) {
    let groups = len.div_ceil(Q8_GROUP);
    for index in 0..rows.n * groups {
        let (row, at) = (index / groups, index % groups * Q8_GROUP);
        // SAFETY: the caller guarantees `n` rows of `len` integers with a
        // scale for each group of them, and room for as many floats.
        unsafe {
            rvv!([
                "vsetvli zero, {len}, e32, m8, ta, ma",
                "vle8.v v4, ({q})",
                "vsext.vf4 v8, v4",
                "vfcvt.f.x.v v8, v8",
                "vfmul.vf v8, v8, {scale}",
                "vse32.v v8, ({out})",
            ],
                q = in(reg) rows.values.add(row * len + at),
                out = in(reg) out.add(row * len + at),
                len = in(reg) Q8_GROUP.min(len - at), scale = in(freg) *rows.scales.add(index),
            );
        }
    }
}

/// See [`Kernels::widen_rows`], for rows of 4-bit integers.
unsafe fn widen_rows_q4(rows: &Q4Rows, len: usize, out: *mut f32) {
    let groups = len.div_ceil(Q8_GROUP);
    let zeros = [0.0f32; Q8_GROUP];
    let mut integers = [0i8; Q8_GROUP];
    for index in 0..rows.n * groups {
        let (row, at) = (index / groups, index % groups * Q8_GROUP);
        // SAFETY: the caller guarantees `rows.n` rows of whole groups, each
        // with a scale, room for `len` floats of each, and as many behind
        // `center` unless it is null. A group fits in eight registers.
        unsafe {
            unpack_q4(rows.values.add(index * Q4_BYTES), 1, integers.as_mut_ptr());
            rvv!([
                "vsetvli zero, {len}, e32, m8, ta, ma",
                "vle8.v v4, ({q})",
                "vsext.vf4 v8, v4",
                "vfcvt.f.x.v v8, v8",
                "vle32.v v16, ({center})",
                "vfmul.vf v8, v8, {scale}",
                "vfadd.vv v8, v8, v16",
                "vse32.v v8, ({out})",
            ],
                q = in(reg) integers.as_ptr(),
                center = in(reg) match rows.center.is_null() {
                    true => zeros.as_ptr(),
                    false => rows.center.add(at),
                },
                out = in(reg) out.add(row * len + at),
                len = in(reg) Q8_GROUP.min(len - at),
                scale = in(freg) bf16_to_f32(*rows.scales.add(index)),
            );
        }
    }
}

/// See [`Kernels::to_half`].
unsafe fn to_half(x: *const f32, out: *mut u16, n: usize) {
    if !has_half() {
        // SAFETY: forwarded contract.
        return unsafe { scalar::to_half(x, out, n) };
    }
    if n == 0 {
        return;
    }
    // SAFETY: the caller guarantees `n` elements behind both pointers.
    unsafe {
        rvv!([
            "2:",
            "vsetvli {t}, {n}, e16, m4, ta, ma",
            "vle32.v v8, ({x})",
            "vfncvt.f.f.w v4, v8",
            "vse16.v v4, ({out})",
            "slli {s}, {t}, 1",
            "add {out}, {out}, {s}",
            "add {x}, {x}, {s}",
            "add {x}, {x}, {s}",
            "sub {n}, {n}, {t}",
            "bnez {n}, 2b",
        ],
            x = inout(reg) x => _, out = inout(reg) out => _, n = inout(reg) n => _,
            t = out(reg) _, s = out(reg) _,
        );
    }
}

/// See [`Kernels::silu_mul`].
unsafe fn silu_mul(gate: *mut f32, up: *const f32, n: usize) {
    if n == 0 {
        return;
    }
    // SAFETY: the caller guarantees `n` floats behind both pointers.
    unsafe {
        with_exp!([
            "2:",
            "vsetvli {t}, {n}, e32, m4, ta, ma",
            "vle32.v v24, ({gate})",
            "vfneg.v v8, v24",
            "vmfgt.vf v0, v8, {end}",
            exp!(),
            "vfadd.vf v8, v8, {one}",
            "vfdiv.vv v24, v24, v8",
            "vfmerge.vfm v24, v24, {zero}, v0",
            "vle32.v v28, ({up})",
            "vfmul.vv v24, v24, v28",
            "vse32.v v24, ({gate})",
            "slli {s}, {t}, 2",
            "add {gate}, {gate}, {s}",
            "add {up}, {up}, {s}",
            "sub {n}, {n}, {t}",
            "bnez {n}, 2b",
        ],
            gate = inout(reg) gate => _, up = inout(reg) up => _, n = inout(reg) n => _,
            end = in(freg) scalar::GATE_END, zero = in(freg) 0.0f32,
            t = out(reg) _, s = out(reg) _,
        );
    }
}

/// See [`Kernels::gelu_mul`].
unsafe fn gelu_mul(gate: *mut f32, up: *const f32, n: usize) {
    if n == 0 {
        return;
    }
    // SAFETY: the caller guarantees `n` floats behind both pointers.
    unsafe {
        with_exp!([
            "2:",
            "vsetvli {t}, {n}, e32, m4, ta, ma",
            "vle32.v v24, ({gate})",
            "vfmul.vv v8, v24, v24",
            "vfmul.vf v8, v8, {cubic}",
            "vfadd.vf v8, v8, {one}",
            "vfmul.vv v8, v8, v24",
            "vfmul.vf v8, v8, {slope}",
            "vmfgt.vf v0, v8, {end}",
            exp!(),
            "vfadd.vf v8, v8, {one}",
            "vfdiv.vv v24, v24, v8",
            "vfmerge.vfm v24, v24, {zero}, v0",
            "vle32.v v28, ({up})",
            "vfmul.vv v24, v24, v28",
            "vse32.v v24, ({gate})",
            "slli {s}, {t}, 2",
            "add {gate}, {gate}, {s}",
            "add {up}, {up}, {s}",
            "sub {n}, {n}, {t}",
            "bnez {n}, 2b",
        ],
            gate = inout(reg) gate => _, up = inout(reg) up => _, n = inout(reg) n => _,
            // -2 sqrt(2 / pi).
            cubic = in(freg) 0.044_715f32, slope = in(freg) -2.0f32 * 0.797_884_6,
            end = in(freg) scalar::GATE_END, zero = in(freg) 0.0f32,
            t = out(reg) _, s = out(reg) _,
        );
    }
}

/// See [`Kernels::gelu_exact`] and the portable version, whose steps these
/// are.
unsafe fn gelu_exact(x: *mut f32, n: usize) {
    if n == 0 {
        return;
    }
    // SAFETY: the caller guarantees `n` floats behind the pointer.
    unsafe {
        with_exp!([
            "2:",
            "vsetvli {t}, {n}, e32, m4, ta, ma",
            "vle32.v v24, ({x})",
            "vfsgnjx.vv v28, v24, v24",
            // `t` in v0, and `p(t) t` in v4.
            "vfmul.vf v0, v28, {slope}",
            "vfadd.vf v0, v0, {one}",
            "vfrdiv.vf v0, v0, {one}",
            "vfmul.vf v4, v0, {p5}",
            "vfadd.vf v4, v4, {p4}",
            "vfmul.vv v4, v4, v0",
            "vfadd.vf v4, v4, {p3}",
            "vfmul.vv v4, v4, v0",
            "vfadd.vf v4, v4, {p2}",
            "vfmul.vv v4, v4, v0",
            "vfadd.vf v4, v4, {p1}",
            "vfmul.vv v4, v4, v0",
            "vfmul.vf v0, v28, {minus_half}",
            "vfmul.vv v8, v0, v28",
            exp!(),
            // What comes off is half of `|x|` times that, whose sign is
            // turned already.
            "vfmul.vv v4, v4, v0",
            "vfmul.vv v4, v4, v8",
            "vmfgt.vf v0, v28, {end}",
            "vfmerge.vfm v4, v4, {zero}, v0",
            "vfmax.vf v24, v24, {zero}",
            "vfadd.vv v24, v24, v4",
            "vse32.v v24, ({x})",
            "slli {s}, {t}, 2",
            "add {x}, {x}, {s}",
            "sub {n}, {n}, {t}",
            "bnez {n}, 2b",
        ],
            x = inout(reg) x => _, n = inout(reg) n => _,
            slope = in(freg) scalar::ERF_SLOPE, p5 = in(freg) scalar::ERF[0],
            p4 = in(freg) scalar::ERF[1], p3 = in(freg) scalar::ERF[2],
            p2 = in(freg) scalar::ERF[3], p1 = in(freg) scalar::ERF[4],
            minus_half = in(freg) -0.5f32, zero = in(freg) 0.0f32,
            end = in(freg) scalar::GELU_END,
            t = out(reg) _, s = out(reg) _,
        );
    }
}

/// See [`Kernels::softmax`].
unsafe fn softmax(x: *mut f32, n: usize) {
    if n == 0 {
        return;
    }
    // SAFETY: the caller guarantees `n` floats behind the pointer.
    unsafe {
        let (_, sum) = softmax_part(x, n, f32::NEG_INFINITY);
        rvv!([
            "2:",
            "vsetvli {t}, {n}, e32, m8, ta, ma",
            "vle32.v v0, ({x})",
            "vfmul.vf v0, v0, {inverse}",
            "vse32.v v0, ({x})",
            "slli {s}, {t}, 2",
            "add {x}, {x}, {s}",
            "sub {n}, {n}, {t}",
            "bnez {n}, 2b",
        ],
            x = inout(reg) x => _, n = inout(reg) n => _, inverse = in(freg) 1.0f32 / sum,
            t = out(reg) _, s = out(reg) _,
        );
    }
}

/// See [`Kernels::softmax_part`]. The sum has as many parts as a group of
/// registers has lanes, and the place of a number alone says which part it
/// goes to. `vsetvli` may share out what is left in two halves when it is
/// more than a group and less than two. Numbers would then change parts with
/// the length, and hidden scores at the end the last digits of the others.
unsafe fn softmax_part(x: *mut f32, n: usize, top: f32) -> (f32, f32) {
    if n == 0 {
        return (top, 0.0);
    }
    // SAFETY: the caller guarantees `n` floats behind the pointer.
    unsafe {
        let max: f32;
        rvv!([
            "vsetvli {t}, zero, e32, m1, ta, ma",
            "vfmv.s.f v16, {top}",
            "2:",
            "vsetvli {t}, {n}, e32, m8, ta, ma",
            "vle32.v v0, ({x})",
            "vfredmax.vs v16, v0, v16",
            "slli {s}, {t}, 2",
            "add {x}, {x}, {s}",
            "sub {n}, {n}, {t}",
            "bnez {n}, 2b",
            "vfmv.f.s {max}, v16",
        ],
            x = inout(reg) x => _, n = inout(reg) n => _, top = in(freg) top,
            max = out(freg) max, t = out(reg) _, s = out(reg) _,
        );
        let sum: f32;
        with_exp!([
            "vsetvli {all}, zero, e32, m4, ta, ma",
            "vmv.v.i v24, 0",
            "2:",
            "mv {t}, {n}",
            "bltu {n}, {all}, 3f",
            "mv {t}, {all}",
            "3:",
            "vsetvli zero, {t}, e32, m4, tu, ma",
            "vle32.v v8, ({x})",
            "vfsub.vf v8, v8, {max}",
            "vmflt.vf v0, v8, {end}",
            exp!(),
            "vfmerge.vfm v8, v8, {zero}, v0",
            "vse32.v v8, ({x})",
            "vfadd.vv v24, v24, v8",
            "slli {s}, {t}, 2",
            "add {x}, {x}, {s}",
            "sub {n}, {n}, {t}",
            "bnez {n}, 2b",
            "vsetvli {t}, zero, e32, m2, ta, ma",
            "vfadd.vv v24, v24, v26",
            "vsetvli {t}, zero, e32, m1, ta, ma",
            "vfadd.vv v24, v24, v25",
            "vmv.s.x v0, zero",
            "vfredusum.vs v0, v24, v0",
            "vfmv.f.s {sum}, v0",
        ],
            x = inout(reg) x => _, n = inout(reg) n => _, max = in(freg) max,
            end = in(freg) scalar::SOFTMAX_END, zero = in(freg) 0.0f32,
            sum = out(freg) sum, all = out(reg) _, t = out(reg) _, s = out(reg) _,
        );
        (max, sum)
    }
}

/// See [`Kernels::quantize`].
unsafe fn quantize(
    x: *const f32,
    n: usize,
    group: usize,
    q: *mut i8,
    scale: *mut f32,
    sums: *mut i16,
    wsum: *mut f32,
) {
    for g in 0..n / group {
        // SAFETY: the caller guarantees the buffer sizes documented on
        // `Kernels::quantize`.
        unsafe {
            let (x, q) = (x.add(g * group), q.add(g * group));
            let sums = sums.add(g * group / 16);
            let max: f32;
            rvv!([
                "vsetvli {t}, zero, e32, m1, ta, ma",
                "vmv.s.x v16, zero",
                "2:",
                "vsetvli {t}, {n}, e32, m8, ta, ma",
                "vle32.v v0, ({x})",
                "vfabs.v v0, v0",
                "vfredmax.vs v16, v0, v16",
                "slli {s}, {t}, 2",
                "add {x}, {x}, {s}",
                "sub {n}, {n}, {t}",
                "bnez {n}, 2b",
                "vfmv.f.s {max}, v16",
            ],
                x = inout(reg) x => _, n = inout(reg) group => _, max = out(freg) max,
                t = out(reg) _, s = out(reg) _,
            );
            if max == 0.0 {
                slice::from_raw_parts_mut(q, group).fill(0);
                slice::from_raw_parts_mut(sums, group / 16).fill(0);
                *scale.add(g) = 0.0;
                *wsum.add(g) = 0.0;
                continue;
            }
            // The conversion rounds to the nearest, ties to even, which is
            // how the CPU rounds unless told otherwise. What is no number,
            // where a value is infinite or none itself, becomes zero.
            rvv!([
                "2:",
                "vsetvli {t}, {n}, e32, m8, ta, ma",
                "vle32.v v16, ({x})",
                "vfmul.vf v16, v16, {inverse}",
                "vmfne.vv v0, v16, v16",
                "vsetvli zero, zero, e16, m4, ta, ma",
                "vfncvt.x.f.w v8, v16",
                "vmerge.vim v8, v8, 0, v0",
                "vsetvli zero, zero, e8, m2, ta, ma",
                "vnsrl.wi v12, v8, 0",
                "vse8.v v12, ({q})",
                "add {q}, {q}, {t}",
                "slli {s}, {t}, 2",
                "add {x}, {x}, {s}",
                "sub {n}, {n}, {t}",
                "bnez {n}, 2b",
            ],
                x = inout(reg) x => _, q = inout(reg) q => _, n = inout(reg) group => _,
                inverse = in(freg) 127.0f32 / max, t = out(reg) _, s = out(reg) _,
            );
            rvv!([
                "vsetvli {t}, zero, e16, m1, ta, ma",
                "vmv.v.i v2, 0",
                "2:",
                "vsetivli zero, 16, e8, m1, ta, ma",
                "vle8.v v0, ({q})",
                "vwredsum.vs v1, v0, v2",
                "vsetivli zero, 1, e16, m1, ta, ma",
                "vse16.v v1, ({sums})",
                "addi {q}, {q}, 16",
                "addi {sums}, {sums}, 2",
                "addi {n}, {n}, -16",
                "bnez {n}, 2b",
            ],
                q = inout(reg) q => _, sums = inout(reg) sums => _, n = inout(reg) group => _,
                t = out(reg) _,
            );
            let partial = slice::from_raw_parts(sums, group / 16);
            let total: i32 = partial.iter().map(|sum| *sum as i32).sum();
            *scale.add(g) = max / 127.0;
            *wsum.add(g) = max / 127.0 * total as f32;
        }
    }
}

/// Row of little-endian f32 values. A row that does not start at a multiple
/// of four bytes, which no file has, is left to portable code.
unsafe fn row_f32(row: *const u8, x: *const f32, n: usize) -> f32 {
    // SAFETY: forwarded contract.
    unsafe {
        match row as usize % 4 {
            0 => dot(row.cast(), x, n),
            _ => scalar::row_f32(row, x, n),
        }
    }
}

/// The most elements of a row of floats that are widened at once, where the
/// row cannot be read as it is.
const WIDE: usize = 1024;

/// The dot product of a row of floats of `SIZE` bytes with a vector, by way of
/// 32-bit ones: [`WIDE`] of them at a time.
unsafe fn dot_widened<const SIZE: usize>(
    widen: Widen,
    row: *const u8,
    x: *const f32,
    n: usize,
) -> f32 {
    let mut wide = [0.0f32; WIDE];
    let mut sum = 0.0;
    for from in (0..n).step_by(WIDE) {
        let count = WIDE.min(n - from);
        // SAFETY: the caller guarantees `n` elements behind both pointers,
        // and `wide` has room for `count`.
        unsafe {
            widen(row.add(from * SIZE), wide.as_mut_ptr(), count);
            sum += dot(wide.as_ptr(), x.add(from), count);
        }
    }
    sum
}

/// Row of little-endian half floats. A CPU without them in its vectors turns
/// them into 32-bit ones first.
unsafe fn row_f16(row: *const u8, x: *const f32, n: usize) -> f32 {
    // SAFETY: forwarded contract.
    unsafe {
        match has_half() && row as usize % 2 == 0 {
            true => dot_half(x, row.cast(), n),
            false => dot_widened::<2>(scalar::widen_f16, row, x, n),
        }
    }
}

/// See [`MulFloats`](super::MulFloats). Each output is made alone.
unsafe fn mul_f32(a: FloatRows, x: Vectors, n: usize, out: *mut f32, out_stride: usize) {
    // SAFETY: forwarded contract.
    unsafe { scalar::mul_each(row_f32, a, x, n, out, out_stride) }
}

/// See [`MulFloats`](super::MulFloats).
unsafe fn mul_f16(a: FloatRows, x: Vectors, n: usize, out: *mut f32, out_stride: usize) {
    // SAFETY: forwarded contract.
    unsafe { scalar::mul_each(row_f16, a, x, n, out, out_stride) }
}

/// See [`MulFloats`](super::MulFloats).
unsafe fn mul_bf16(a: FloatRows, x: Vectors, n: usize, out: *mut f32, out_stride: usize) {
    // SAFETY: forwarded contract.
    unsafe { scalar::mul_each(row_bf16, a, x, n, out, out_stride) }
}

/// Row of 8-bit floats, which are looked up.
unsafe fn row_f8(row: *const u8, x: *const f32, n: usize) -> f32 {
    // SAFETY: forwarded contract.
    unsafe { dot_widened::<1>(scalar::widen_f8, row, x, n) }
}

/// See [`MulFloats`](super::MulFloats).
unsafe fn mul_f8(a: FloatRows, x: Vectors, n: usize, out: *mut f32, out_stride: usize) {
    // SAFETY: forwarded contract.
    unsafe { scalar::mul_each(row_f8, a, x, n, out, out_stride) }
}

/// See [`Widen`]: half floats.
unsafe fn widen_f16(row: *const u8, out: *mut f32, n: usize) {
    if !has_half() || row as usize % 2 != 0 || n == 0 {
        // SAFETY: forwarded contract.
        return unsafe { scalar::widen_f16(row, out, n) };
    }
    // SAFETY: the caller guarantees `n` halves behind `row` and room for `n`
    // floats at `out`.
    unsafe {
        rvv!([
            "2:",
            "vsetvli {t}, {n}, e16, m4, ta, ma",
            "vle16.v v4, ({row})",
            "vfwcvt.f.f.v v8, v4",
            "vsetvli zero, zero, e32, m8, ta, ma",
            "vse32.v v8, ({out})",
            "slli {s}, {t}, 1",
            "add {row}, {row}, {s}",
            "add {out}, {out}, {s}",
            "add {out}, {out}, {s}",
            "sub {n}, {n}, {t}",
            "bnez {n}, 2b",
        ],
            row = inout(reg) row => _, out = inout(reg) out => _, n = inout(reg) n => _,
            t = out(reg) _, s = out(reg) _,
        );
    }
}

/// See [`Widen`]: blocks of a scale and 32 signed bytes, whose
/// floats fill eight registers of any size.
unsafe fn widen_q8(row: *const u8, out: *mut f32, n: usize) {
    for block in 0..n / 32 {
        // SAFETY: the caller guarantees whole blocks of `n` elements behind
        // `row` and room for `n` floats at `out`.
        unsafe {
            let block_at = row.add(block * 34);
            let scale = f16_to_f32((block_at as *const u16).read_unaligned());
            rvv!([
                "vsetvli zero, {len}, e32, m8, ta, ma",
                "vle8.v v4, ({q})",
                "vsext.vf4 v8, v4",
                "vfcvt.f.x.v v8, v8",
                "vfmul.vf v8, v8, {scale}",
                "vse32.v v8, ({out})",
            ],
                q = in(reg) block_at.add(2), out = in(reg) out.add(block * 32),
                len = in(reg) 32usize, scale = in(freg) scale,
            );
        }
    }
}

/// See [`Widen`]: brain floats.
unsafe fn widen_bf16(row: *const u8, out: *mut f32, n: usize) {
    if row as usize % 2 != 0 || n == 0 {
        // SAFETY: forwarded contract.
        return unsafe { scalar::widen_bf16(row, out, n) };
    }
    // SAFETY: as in `widen_f16`.
    unsafe {
        rvv!([
            "2:",
            "vsetvli {t}, {n}, e32, m8, ta, ma",
            "vle16.v v4, ({row})",
            "vzext.vf2 v8, v4",
            "vsll.vi v8, v8, 16",
            "vse32.v v8, ({out})",
            "slli {s}, {t}, 1",
            "add {row}, {row}, {s}",
            "add {out}, {out}, {s}",
            "add {out}, {out}, {s}",
            "sub {n}, {n}, {t}",
            "bnez {n}, 2b",
        ],
            row = inout(reg) row => _, out = inout(reg) out => _, n = inout(reg) n => _,
            t = out(reg) _, s = out(reg) _,
        );
    }
}

/// Row of little-endian brain floats, the top halves of 32-bit ones.
unsafe fn row_bf16(row: *const u8, x: *const f32, n: usize) -> f32 {
    if row as usize % 2 != 0 {
        // SAFETY: forwarded contract.
        return unsafe { dot_widened::<2>(scalar::widen_bf16, row, x, n) };
    }
    let out: f32;
    // SAFETY: the caller guarantees `n` elements behind both pointers.
    unsafe {
        rvv!([
            "vsetvli {t}, zero, e32, m8, ta, ma",
            "vmv.v.i v16, 0",
            "beqz {n}, 3f",
            "2:",
            "vsetvli {t}, {n}, e32, m8, tu, ma",
            "vle16.v v4, ({row})",
            "vzext.vf2 v8, v4",
            "vsll.vi v8, v8, 16",
            "vle32.v v24, ({x})",
            "vfmacc.vv v16, v8, v24",
            "slli {s}, {t}, 1",
            "add {row}, {row}, {s}",
            "add {x}, {x}, {s}",
            "add {x}, {x}, {s}",
            "sub {n}, {n}, {t}",
            "bnez {n}, 2b",
            "3:",
            fold!(),
        ],
            row = inout(reg) row => _, x = inout(reg) x => _, n = inout(reg) n => _,
            t = out(reg) _, s = out(reg) _, out = out(freg) out,
        );
    }
    out
}

/// Adds a block of 32 weights with a scale of their own to a row's total, in
/// the steps of [`tile_dot`]. So a prompt that is read a token at a time
/// gives what one read in batches gives, to the bit. A difference in the last
/// place is enough to round an activation of the next layer the other way.
#[inline(always)]
fn add_block(total: f32, scale: f32, act_scale: f32, sum: i32) -> f32 {
    act_scale.mul_add(scale * sum as f32, total)
}

/// Reads a half float.
#[inline(always)]
unsafe fn half(at: *const u8) -> f32 {
    // SAFETY: the caller guarantees two bytes.
    scalar::half_to_f32(unsafe { at.cast::<u16>().read_unaligned() })
}

/// How a tile's columns are taken: how many share a scale, how many of them
/// are added in 16 bits, and how often that happens in a run of the former.
fn steps(tile: &Tile) -> (usize, usize, usize) {
    let run = if tile.pairs { 32 } else { 16 };
    // 16 bits hold this many products with an activation of 127.
    let products = match tile.reach {
        1..=8 => 32,
        9..=16 => 16,
        17..=32 => 8,
        33..=64 => 4,
        _ => 2,
    };
    let each = run.min(products);
    (run, each, run / each)
}

/// See [`TileDot`](super::TileDot), for tiles of one column at a time.
///
/// The columns that share a scale are added in 32 bits, by way of 16: two
/// sums of 16 bits take turns, so that no multiply waits for the one before
/// it. Then the sums become floats, and are scaled and added to the outputs:
///
/// ```text
/// out[r] += act_scale * (scale[r] * sum(q[r] * a))
/// out[r] += (act_scale * sum(a)) * offset[r]
/// ```
///
/// [`tile_dot4`] takes the same steps in the same order, so that it gives
/// the same to the bit.
unsafe fn tile_dot(tile: &Tile, act: ActRef, sums: *const f32, group: usize, out: *mut f32) {
    let height = tile.height;
    let (run, each, flushes) = steps(tile);
    let sums = if tile.has_offset {
        sums
    } else {
        std::ptr::null()
    };
    // SAFETY: the caller guarantees activations quantized for the tile's
    // columns in groups of `group`, their sums when it has offsets, and room
    // for one output per row. `height` is at most a register's bytes.
    unsafe {
        rvv!([
            "vsetvli zero, {height}, e32, m4, ta, ma",
            "vmv.v.i v8, 0",
            // A group of activations, which share a scale.
            "2:",
            "flw {factor}, 0({act_scale})",
            "addi {act_scale}, {act_scale}, 4",
            "mv {r}, {runs}",
            // Columns whose weights share a scale.
            "3:",
            "vmv.v.i v16, 0",
            "mv {f}, {flushes}",
            // As many as 16 bits hold, two at a time.
            "4:",
            "vsetvli zero, zero, e16, m2, ta, ma",
            "vmv.v.i v20, 0",
            "vmv.v.i v22, 0",
            "vsetvli zero, zero, e8, m1, ta, ma",
            "mv {p}, {pairs}",
            "5:",
            "lb {x}, 0({a})",
            "vle8.v v24, ({q})",
            "add {q}, {q}, {height}",
            "lb {y}, 1({a})",
            "addi {a}, {a}, 2",
            "vle8.v v25, ({q})",
            "add {q}, {q}, {height}",
            "vwmacc.vx v20, {x}, v24",
            "addi {p}, {p}, -1",
            "vwmacc.vx v22, {y}, v25",
            "bnez {p}, 5b",
            "vsetvli zero, zero, e16, m2, ta, ma",
            "vadd.vv v20, v20, v22",
            "addi {f}, {f}, -1",
            "vwadd.wv v16, v16, v20",
            "bnez {f}, 4b",
            "vsetvli zero, zero, e32, m4, ta, ma",
            "vle32.v v28, ({scale})",
            "add {scale}, {scale}, {step}",
            "vfcvt.f.x.v v16, v16",
            "vfmul.vv v16, v16, v28",
            "vfmacc.vf v8, {factor}, v16",
            "beqz {sums}, 6f",
            "vle32.v v28, ({offset})",
            "add {offset}, {offset}, {step}",
            "flw {below}, 0({sums})",
            "addi {sums}, {sums}, 4",
            "fmul.s {below}, {below}, {factor}",
            "vfmacc.vf v8, {below}, v28",
            "6:",
            "addi {r}, {r}, -1",
            "bnez {r}, 3b",
            "addi {groups}, {groups}, -1",
            "bnez {groups}, 2b",
            "vse32.v v8, ({out})",
        ],
            height = in(reg) height,
            runs = in(reg) group / run,
            flushes = in(reg) flushes,
            pairs = in(reg) each / 2,
            step = in(reg) run / 16 * height * 4,
            groups = inout(reg) tile.cols / group => _,
            q = inout(reg) tile.q.as_ptr() => _,
            a = inout(reg) act.q => _,
            scale = inout(reg) tile.scale.as_ptr() => _,
            offset = inout(reg) tile.offset.as_ptr() => _,
            sums = inout(reg) sums => _,
            act_scale = inout(reg) act.scale => _,
            out = in(reg) out,
            r = out(reg) _, f = out(reg) _, p = out(reg) _, x = out(reg) _, y = out(reg) _,
            factor = out(freg) _, below = out(freg) _,
        );
    }
}

/// See [`TileDot4`](super::TileDot4). One load of a column serves four
/// vectors, and the next column loads while this one is multiplied: on the
/// cores of SpacemiT's K1, a load takes longer than a multiply. That is
/// twice the products a cycle of [`tile_dot`], by LLVM's model of them.
///
/// The outputs stay in memory. The sums of four vectors take the registers.
unsafe fn tile_dot4(
    tile: &Tile,
    acts: &[ActRef; 4],
    sums: &[*const f32; 4],
    group: usize,
    out: *mut f32,
) {
    let height = tile.height;
    let (run, each, flushes) = steps(tile);
    // SAFETY: the caller guarantees what it does for `tile_dot`, for each of
    // the four vectors, and room for four times the outputs.
    unsafe {
        slice::from_raw_parts_mut(out, 4 * height).fill(0.0);
        for index in 0..tile.cols / run {
            let factors = acts.map(|act| *act.scale.add(index * run / group));
            let below = match tile.has_offset {
                true => [0, 1, 2, 3].map(|k| *sums[k].add(index) * factors[k]),
                false => [0.0; 4],
            };
            let [a0, a1, a2, a3] = acts.map(|act| act.q.add(index * run));
            let at = index * run / 16 * height;
            let offset = match tile.has_offset {
                true => tile.offset.as_ptr().add(at),
                false => std::ptr::null(),
            };
            rvv!([
                "vsetvli zero, {height}, e32, m4, ta, ma",
                "vmv.v.i v16, 0",
                "vmv.v.i v20, 0",
                "vmv.v.i v24, 0",
                "vmv.v.i v28, 0",
                "2:",
                "vsetvli zero, zero, e16, m2, ta, ma",
                "vmv.v.i v8, 0",
                "vmv.v.i v10, 0",
                "vmv.v.i v12, 0",
                "vmv.v.i v14, 0",
                "vsetvli zero, zero, e8, m1, ta, ma",
                "vle8.v v0, ({q})",
                "add {q}, {q}, {height}",
                "lb {x0}, 0({a0})",
                "lb {x1}, 0({a1})",
                "lb {x2}, 0({a2})",
                "lb {x3}, 0({a3})",
                "mv {p}, {pairs}",
                "beqz {p}, 4f",
                // The column in v0 is multiplied while v1 loads, then the
                // other way around.
                "3:",
                "vle8.v v1, ({q})",
                "vwmacc.vx v8, {x0}, v0",
                "lb {y0}, 1({a0})",
                "lb {y1}, 1({a1})",
                "vwmacc.vx v10, {x1}, v0",
                "lb {y2}, 1({a2})",
                "lb {y3}, 1({a3})",
                "vwmacc.vx v12, {x2}, v0",
                "add {q}, {q}, {height}",
                "addi {p}, {p}, -1",
                "vwmacc.vx v14, {x3}, v0",
                "vle8.v v0, ({q})",
                "vwmacc.vx v8, {y0}, v1",
                "lb {x0}, 2({a0})",
                "addi {a0}, {a0}, 2",
                "lb {x1}, 2({a1})",
                "vwmacc.vx v10, {y1}, v1",
                "addi {a1}, {a1}, 2",
                "lb {x2}, 2({a2})",
                "addi {a2}, {a2}, 2",
                "vwmacc.vx v12, {y2}, v1",
                "lb {x3}, 2({a3})",
                "addi {a3}, {a3}, 2",
                "add {q}, {q}, {height}",
                "vwmacc.vx v14, {y3}, v1",
                "bnez {p}, 3b",
                // The last two, after which nothing may be loaded.
                "4:",
                "vle8.v v1, ({q})",
                "add {q}, {q}, {height}",
                "vwmacc.vx v8, {x0}, v0",
                "lb {y0}, 1({a0})",
                "addi {a0}, {a0}, 2",
                "vwmacc.vx v10, {x1}, v0",
                "lb {y1}, 1({a1})",
                "addi {a1}, {a1}, 2",
                "vwmacc.vx v12, {x2}, v0",
                "lb {y2}, 1({a2})",
                "addi {a2}, {a2}, 2",
                "vwmacc.vx v14, {x3}, v0",
                "lb {y3}, 1({a3})",
                "addi {a3}, {a3}, 2",
                "vwmacc.vx v8, {y0}, v1",
                "vwmacc.vx v10, {y1}, v1",
                "vwmacc.vx v12, {y2}, v1",
                "vwmacc.vx v14, {y3}, v1",
                "vsetvli zero, zero, e16, m2, ta, ma",
                "vwadd.wv v16, v16, v8",
                "addi {f}, {f}, -1",
                "vwadd.wv v20, v20, v10",
                "vwadd.wv v24, v24, v12",
                "vwadd.wv v28, v28, v14",
                "bnez {f}, 2b",
                "vsetvli zero, zero, e32, m4, ta, ma",
                "vle32.v v4, ({scale})",
                "beqz {offset}, 5f",
                "vle32.v v8, ({offset})",
                "5:",
                add_scaled!("v16", "{f0}", "{b0}"),
                add_scaled!("v20", "{f1}", "{b1}"),
                add_scaled!("v24", "{f2}", "{b2}"),
                add_scaled!("v28", "{f3}", "{b3}"),
            ],
                height = in(reg) height,
                f = inout(reg) flushes => _,
                pairs = in(reg) each / 2 - 1,
                q = inout(reg) tile.q.as_ptr().add(index * run * height) => _,
                a0 = inout(reg) a0 => _, a1 = inout(reg) a1 => _,
                a2 = inout(reg) a2 => _, a3 = inout(reg) a3 => _,
                scale = in(reg) tile.scale.as_ptr().add(at),
                offset = in(reg) offset,
                out = inout(reg) out => _,
                row = in(reg) height * 4,
                p = out(reg) _,
                x0 = out(reg) _, x1 = out(reg) _, x2 = out(reg) _, x3 = out(reg) _,
                y0 = out(reg) _, y1 = out(reg) _, y2 = out(reg) _, y3 = out(reg) _,
                f0 = in(freg) factors[0], f1 = in(freg) factors[1],
                f2 = in(freg) factors[2], f3 = in(freg) factors[3],
                b0 = in(freg) below[0], b1 = in(freg) below[1],
                b2 = in(freg) below[2], b3 = in(freg) below[3],
            );
        }
    }
}

/// See [`TileFill`](super::TileFill): [`Tile::fill_columns`], a block of
/// every row at a time, so that what is written stays in the first cache,
/// and eight rows at once.
unsafe fn tile_fill(tile: &mut Tile, ty: TensorType, height: usize, data: &[u8], row_bytes: usize) {
    tile.prepare(ty, height, row_bytes, true);
    tile.run = 1;
    let own = DECODER.get().and_then(|decoder| decoder(ty));
    let decode = own
        .or_else(|| quant::decoder(ty))
        .expect("a quantized type");
    let (block_bytes, block_len) = (ty.block_bytes(), ty.block_len());
    let subs = block_len / 16;
    let count = data.len() / row_bytes;
    let mut groups: [Group; 8] = std::array::from_fn(|_| Group::new());
    for b in 0..row_bytes / block_bytes {
        for first in (0..height).step_by(8) {
            for (r, group) in (first..).zip(groups.iter_mut()) {
                if r >= count {
                    // The rows a tile lacks hold zeros.
                    *group = Group::new();
                    continue;
                }
                let at = r * row_bytes + b * block_bytes;
                decode(&data[at..at + block_bytes], group);
                // The portable fill takes the weights' bias times the scale
                // off each offset. The bias is zero here, but a scale that is
                // no number, in a damaged file, still makes the offset one.
                for (offset, scale) in group.offset[..subs].iter_mut().zip(&group.scale) {
                    *offset -= 0.0 * scale;
                    tile.has_offset |= *offset != 0.0;
                }
            }
            let at = b * subs * height + first;
            // SAFETY: `prepare` sized the tile for whole rows of these
            // blocks, and `first` and the seven rows after it are below its
            // height, a multiple of eight.
            unsafe {
                let q = tile.q.as_mut_ptr().add(b * block_len * height + first);
                interleave(&groups, block_len, q, height);
            }
            for sub in 0..subs {
                let to = at + sub * height..at + sub * height + 8;
                let rows = groups.iter();
                let scales = tile.scale[to.clone()].iter_mut();
                for ((scale, offset), group) in scales.zip(&mut tile.offset[to]).zip(rows) {
                    (*scale, *offset) = (group.scale[sub], group.offset[sub]);
                }
            }
        }
    }
}

/// Writes the first `cols` weights of eight rows by column: eight bytes, one
/// of each row, every `stride` bytes from `out` on, which is a multiple of
/// eight.
///
/// Two rows make 16-bit elements, `a + 256 b`, four 32-bit ones, and eight
/// 64-bit ones, which a store with a stride puts in their places. It takes a
/// step for each element, whatever its size.
unsafe fn interleave(rows: &[Group; 8], cols: usize, out: *mut i8, stride: usize) {
    let [r0, r1, r2, r3, r4, r5, r6, r7] = rows.each_ref().map(|row| row.q.as_ptr());
    // SAFETY: a group holds 256 weights, and the caller guarantees room for
    // eight bytes at every place.
    unsafe {
        rvv!([
            "2:",
            "vsetvli {t}, {n}, e8, m1, ta, ma",
            "vle8.v v0, ({r0})",
            "add {r0}, {r0}, {t}",
            "vle8.v v1, ({r1})",
            "add {r1}, {r1}, {t}",
            "vle8.v v2, ({r2})",
            "add {r2}, {r2}, {t}",
            "vle8.v v3, ({r3})",
            "add {r3}, {r3}, {t}",
            "vle8.v v4, ({r4})",
            "add {r4}, {r4}, {t}",
            "vle8.v v5, ({r5})",
            "add {r5}, {r5}, {t}",
            "vle8.v v6, ({r6})",
            "add {r6}, {r6}, {t}",
            "vle8.v v7, ({r7})",
            "add {r7}, {r7}, {t}",
            "vwaddu.vv v8, v0, v1",
            "vwaddu.vv v10, v2, v3",
            "vwaddu.vv v12, v4, v5",
            "vwaddu.vv v14, v6, v7",
            "vwmaccu.vx v8, {ones}, v1",
            "vwmaccu.vx v10, {ones}, v3",
            "vwmaccu.vx v12, {ones}, v5",
            "vwmaccu.vx v14, {ones}, v7",
            "vsetvli zero, zero, e16, m2, ta, ma",
            "vwaddu.vv v16, v8, v10",
            "vwaddu.vv v20, v12, v14",
            "vwmaccu.vx v16, {ones}, v10",
            "vwmaccu.vx v20, {ones}, v14",
            "vsetvli zero, zero, e32, m4, ta, ma",
            "vwaddu.vv v24, v16, v20",
            "vwmaccu.vx v24, {ones}, v20",
            "vsetvli zero, zero, e64, m8, ta, ma",
            "vsse64.v v24, ({out}), {stride}",
            "mul {s}, {t}, {stride}",
            "add {out}, {out}, {s}",
            "sub {n}, {n}, {t}",
            "bnez {n}, 2b",
        ],
            r0 = inout(reg) r0 => _, r1 = inout(reg) r1 => _, r2 = inout(reg) r2 => _,
            r3 = inout(reg) r3 => _, r4 = inout(reg) r4 => _, r5 = inout(reg) r5 => _,
            r6 = inout(reg) r6 => _, r7 = inout(reg) r7 => _,
            out = inout(reg) out => _, n = inout(reg) cols => _,
            // The largest value of each size, 256 or its like less one.
            stride = in(reg) stride, ones = in(reg) -1isize,
            t = out(reg) _, s = out(reg) _,
        );
    }
}

/// The dot product of a row and activations for formats without a kernel of
/// their own: [`mod@scalar`]'s, with the integers multiplied here.
unsafe fn row_decoded(
    ty: TensorType,
    decode: quant::Decoder,
    sums_of_16: unsafe fn(*const i8, *const i8, usize, *mut i32),
    row: *const u8,
    n: usize,
    act: ActRef,
) -> f32 {
    let (block_bytes, group) = (ty.block_bytes(), ty.block_len());
    // How many sums share a scale of the activations. PTQ1_0 has four such
    // groups in a block, the other formats one.
    let shared = ty.family().group() / 16;
    let mut decoded = Group::new();
    let mut integers = [0i32; 16];
    let mut total = 0.0f32;
    for g in 0..n / group {
        // SAFETY: the caller guarantees `row` holds `n / group` blocks and
        // `act` describes `n` quantized activations.
        unsafe {
            decode(
                slice::from_raw_parts(row.add(g * block_bytes), block_bytes),
                &mut decoded,
            );
            let subs = group / 16;
            sums_of_16(
                decoded.q.as_ptr(),
                act.q.add(g * group),
                subs,
                integers.as_mut_ptr(),
            );
            let sums = slice::from_raw_parts(act.sums.add(g * subs), subs);
            for first in (0..subs).step_by(shared) {
                let mut partial = 0.0f32;
                for sub in first..first + shared {
                    partial += decoded.scale[sub] * integers[sub] as f32
                        + decoded.offset[sub] * sums[sub] as f32;
                }
                total += partial * *act.scale.add((g * subs + first) / shared);
            }
        }
    }
    total
}

/// The kernels that take 32 weights at a time, or 16, for one size of
/// registers. The first three names are the registers that hold 32 elements
/// of 8, 16 and 32 bits, the next three those that hold 16. The numbers of
/// the registers are the same for all sizes, spaced for the largest.
macro_rules! block_kernels {
    ($name:ident, $m8:literal, $m16:literal, $m32:literal, $h8:literal, $h16:literal, $h32:literal) => {
        mod $name {
            use super::*;

            /// The sums of the products of `count` runs of 16 signed bytes.
            unsafe fn sums_of_16(w: *const i8, a: *const i8, count: usize, out: *mut i32) {
                // SAFETY: the caller guarantees `16 * count` bytes behind
                // both pointers and room for `count` sums.
                unsafe {
                    rvv!([
                        "vsetvli {t}, zero, e32, m1, ta, ma",
                        "vmv.v.i v24, 0",
                        "2:",
                        concat!("vsetivli zero, 16, e8, ", $h8, ", ta, ma"),
                        "vle8.v v0, ({w})",
                        "vle8.v v2, ({a})",
                        "vwmul.vv v8, v0, v2",
                        concat!("vsetvli zero, zero, e16, ", $h16, ", ta, ma"),
                        "vwredsum.vs v16, v8, v24",
                        "vsetivli zero, 1, e32, m1, ta, ma",
                        "vse32.v v16, ({out})",
                        "addi {w}, {w}, 16",
                        "addi {a}, {a}, 16",
                        "addi {out}, {out}, 4",
                        "addi {count}, {count}, -1",
                        "bnez {count}, 2b",
                    ],
                        w = inout(reg) w => _, a = inout(reg) a => _, out = inout(reg) out => _,
                        count = inout(reg) count => _, t = out(reg) _,
                    );
                }
            }

            /// Q8_0: blocks of a scale and 32 signed bytes.
            unsafe fn row_q8_0(row: *const u8, n: usize, act: ActRef) -> f32 {
                let mut total = 0.0f32;
                for b in 0..n / 32 {
                    let sum: i64;
                    // SAFETY: the caller guarantees whole blocks, and as many
                    // activations as weights.
                    unsafe {
                        let block = row.add(b * 34);
                        rvv!([
                            concat!("vsetvli zero, {c32}, e8, ", $m8, ", ta, ma"),
                            "vle8.v v0, ({w})",
                            "vle8.v v2, ({a})",
                            "vwmul.vv v8, v0, v2",
                            concat!("vsetvli zero, zero, e32, ", $m32, ", ta, ma"),
                            "vmv.s.x v16, zero",
                            concat!("vsetvli zero, zero, e16, ", $m16, ", ta, ma"),
                            "vwredsum.vs v16, v8, v16",
                            concat!("vsetvli zero, zero, e32, ", $m32, ", ta, ma"),
                            "vmv.x.s {sum}, v16",
                        ],
                            w = in(reg) block.add(2), a = in(reg) act.q.add(b * 32),
                            c32 = in(reg) 32usize, sum = out(reg) sum,
                        );
                        total = add_block(total, half(block), *act.scale.add(b), sum as i32);
                    }
                }
                total
            }

            /// Q4_0: blocks of a scale and 32 nibbles, 8 above the weight.
            /// The low nibbles of the 16 bytes are the first 16 weights.
            unsafe fn row_q4_0(row: *const u8, n: usize, act: ActRef) -> f32 {
                let mut total = 0.0f32;
                for b in 0..n / 32 {
                    let sum: i64;
                    // SAFETY: as in `row_q8_0`.
                    unsafe {
                        let block = row.add(b * 18);
                        rvv!([
                            concat!("vsetivli zero, 16, e8, ", $h8, ", ta, ma"),
                            "vle8.v v0, ({w})",
                            "vand.vi v1, v0, 15",
                            "vsrl.vi v0, v0, 4",
                            "vadd.vi v1, v1, -8",
                            "vadd.vi v0, v0, -8",
                            "vle8.v v2, ({a})",
                            "vle8.v v3, ({more})",
                            "vwmul.vv v8, v1, v2",
                            "vwmacc.vv v8, v0, v3",
                            concat!("vsetvli zero, zero, e32, ", $h32, ", ta, ma"),
                            "vmv.s.x v16, zero",
                            concat!("vsetvli zero, zero, e16, ", $h16, ", ta, ma"),
                            "vwredsum.vs v16, v8, v16",
                            concat!("vsetvli zero, zero, e32, ", $h32, ", ta, ma"),
                            "vmv.x.s {sum}, v16",
                        ],
                            w = in(reg) block.add(2), a = in(reg) act.q.add(b * 32),
                            more = in(reg) act.q.add(b * 32 + 16), sum = out(reg) sum,
                        );
                        total = add_block(total, half(block), *act.scale.add(b), sum as i32);
                    }
                }
                total
            }

            /// A block of 32 nibbles that name levels of `table`: the sum of
            /// the levels times the activations.
            unsafe fn sum_levels(w: *const u8, a: *const i8, table: &[i8; 16]) -> i32 {
                let sum: i64;
                // SAFETY: the caller guarantees 16 bytes of nibbles and 32
                // activations.
                unsafe {
                    rvv!([
                        concat!("vsetivli zero, 16, e8, ", $h8, ", ta, ma"),
                        "vle8.v v6, ({table})",
                        "vle8.v v0, ({w})",
                        "vand.vi v1, v0, 15",
                        "vsrl.vi v0, v0, 4",
                        "vrgather.vv v4, v6, v1",
                        "vrgather.vv v5, v6, v0",
                        "vle8.v v2, ({a})",
                        "vle8.v v3, ({more})",
                        "vwmul.vv v8, v4, v2",
                        "vwmacc.vv v8, v5, v3",
                        concat!("vsetvli zero, zero, e32, ", $h32, ", ta, ma"),
                        "vmv.s.x v16, zero",
                        concat!("vsetvli zero, zero, e16, ", $h16, ", ta, ma"),
                        "vwredsum.vs v16, v8, v16",
                        concat!("vsetvli zero, zero, e32, ", $h32, ", ta, ma"),
                        "vmv.x.s {sum}, v16",
                    ],
                        w = in(reg) w, a = in(reg) a, more = in(reg) a.add(16),
                        table = in(reg) table.as_ptr(), sum = out(reg) sum,
                    );
                }
                sum as i32
            }

            /// IQ4_NL: blocks of a scale and 32 nibbles that name levels.
            unsafe fn row_iq4_nl(row: *const u8, n: usize, act: ActRef) -> f32 {
                let mut total = 0.0f32;
                for b in 0..n / 32 {
                    // SAFETY: as in `row_q8_0`.
                    unsafe {
                        let block = row.add(b * 18);
                        let sum = sum_levels(block.add(2), act.q.add(b * 32), &quant::IQ4_NL_LEVELS);
                        total = add_block(total, half(block), *act.scale.add(b), sum);
                    }
                }
                total
            }

            /// MXFP4: the same with an exponent for a scale.
            unsafe fn row_mxfp4(row: *const u8, n: usize, act: ActRef) -> f32 {
                let mut total = 0.0f32;
                for b in 0..n / 32 {
                    // SAFETY: as in `row_q8_0`.
                    unsafe {
                        let block = row.add(b * 17);
                        let sum = sum_levels(block.add(1), act.q.add(b * 32), &quant::MXFP4_LEVELS);
                        let scale = quant::e8m0_half(*block);
                        total = add_block(total, scale, *act.scale.add(b), sum);
                    }
                }
                total
            }

            /// NVFP4: four scales of 8 bits, then eight bytes of nibbles that
            /// name levels for each 16 weights.
            unsafe fn row_nvfp4(row: *const u8, n: usize, act: ActRef) -> f32 {
                let mut total = 0.0f32;
                let mut sums = [0i32; 4];
                for b in 0..n / 64 {
                    // SAFETY: as in `row_q8_0`, with blocks of 64 weights.
                    unsafe {
                        let block = row.add(b * 36);
                        rvv!([
                            concat!("vsetivli zero, 16, e8, ", $h8, ", ta, ma"),
                            "vle8.v v6, ({table})",
                            "2:",
                            take_levels!($h8),
                            "vle8.v v3, ({a})",
                            "vwmul.vv v8, v4, v3",
                            concat!("vsetvli zero, zero, e32, ", $h32, ", ta, ma"),
                            "vmv.s.x v16, zero",
                            concat!("vsetvli zero, zero, e16, ", $h16, ", ta, ma"),
                            "vwredsum.vs v16, v8, v16",
                            concat!("vsetvli zero, zero, e32, ", $h32, ", ta, ma"),
                            "vmv.x.s {x}, v16",
                            "sw {x}, 0({sums})",
                            "addi {a}, {a}, 16",
                            "addi {sums}, {sums}, 4",
                            "addi {k}, {k}, -1",
                            "bnez {k}, 2b",
                        ],
                            w = inout(reg) block.add(4) => _, a = inout(reg) act.q.add(b * 64) => _,
                            sums = inout(reg) sums.as_mut_ptr() => _, k = inout(reg) 4usize => _,
                            table = in(reg) quant::MXFP4_LEVELS.as_ptr(), x = out(reg) _,
                        );
                        for (run, sum) in sums.iter().enumerate() {
                            let scale = quant::ue4m3_half(*block.add(run));
                            total += *act.scale.add(2 * b + run / 2) * scale * *sum as f32;
                        }
                    }
                }
                total
            }

            /// Q1_0: blocks of a scale and 128 signs, a set bit for plus. The
            /// activations take the signs and are added up.
            unsafe fn row_q1_0(row: *const u8, n: usize, act: ActRef) -> f32 {
                let mut total = 0.0f32;
                for b in 0..n / 128 {
                    // SAFETY: as in `row_q8_0`, with blocks of 128 weights.
                    unsafe {
                        let block = row.add(b * 18);
                        let mut partial = 0.0f32;
                        for g in 0..4 {
                            let sum: i64;
                            rvv!([
                                concat!("vsetvli zero, {c32}, e8, ", $m8, ", ta, ma"),
                                "vlm.v v0, ({signs})",
                                "vle8.v v2, ({a})",
                                "vrsub.vi v4, v2, 0",
                                "vmerge.vvm v4, v4, v2, v0",
                                concat!("vsetvli zero, zero, e16, ", $m16, ", ta, ma"),
                                "vmv.s.x v16, zero",
                                concat!("vsetvli zero, zero, e8, ", $m8, ", ta, ma"),
                                "vwredsum.vs v16, v4, v16",
                                concat!("vsetvli zero, zero, e16, ", $m16, ", ta, ma"),
                                "vmv.x.s {sum}, v16",
                            ],
                                signs = in(reg) block.add(2 + 4 * g),
                                a = in(reg) act.q.add(b * 128 + g * 32),
                                c32 = in(reg) 32usize, sum = out(reg) sum,
                            );
                            partial += *act.scale.add(4 * b + g) * sum as f32;
                        }
                        total += half(block) * partial;
                    }
                }
                total
            }

            /// Q2_0 and PQ2_0: a scale, then `GROUPS` groups of 32 values of 2
            /// bits, 1 above the weight. Q2_0 has two of them, and PQ2_0 four.
            unsafe fn row_pairs<const GROUPS: usize>(
                row: *const u8,
                n: usize,
                act: ActRef,
            ) -> f32 {
                let mut total = 0.0f32;
                for b in 0..n / (32 * GROUPS) {
                    // SAFETY: as in `row_q8_0`, with longer blocks.
                    unsafe {
                        let block = row.add(b * (2 + 8 * GROUPS));
                        let mut partial = 0.0f32;
                        for g in 0..GROUPS {
                            let sum: i64;
                            rvv!([
                                concat!("vsetivli zero, 8, e32, ", $m8, ", ta, ma"),
                                spread_pairs!(),
                                concat!("vsetvli zero, {c32}, e8, ", $m8, ", ta, ma"),
                                "vadd.vi v4, v4, -1",
                                "vle8.v v2, ({a})",
                                "vwmul.vv v8, v4, v2",
                                concat!("vsetvli zero, zero, e32, ", $m32, ", ta, ma"),
                                "vmv.s.x v16, zero",
                                concat!("vsetvli zero, zero, e16, ", $m16, ", ta, ma"),
                                "vwredsum.vs v16, v8, v16",
                                concat!("vsetvli zero, zero, e32, ", $m32, ", ta, ma"),
                                "vmv.x.s {sum}, v16",
                            ],
                                w = in(reg) block.add(2 + 8 * g), pair = in(reg) 0x0303_0303usize,
                                a = in(reg) act.q.add((b * GROUPS + g) * 32),
                                c32 = in(reg) 32usize, sum = out(reg) sum,
                            );
                            partial += *act.scale.add(b * GROUPS + g) * sum as f32;
                        }
                        total += half(block) * partial;
                    }
                }
                total
            }

            /// Eight runs of 32 weights of 4 or 5 bits: the sum of each times
            /// its activations and its scale. `high` holds the fifth bits,
            /// two of each byte for each pair of runs, or is null.
            unsafe fn sum_k(w: *const u8, a: *const i8, scales: &[i16; 8], high: *const u8) -> i32 {
                let sum: i64;
                // SAFETY: the caller guarantees 128 bytes of nibbles, 256
                // activations, and 32 bytes of high bits where there are any.
                unsafe {
                    rvv!([
                        concat!("vsetvli zero, {c32}, e32, ", $m32, ", ta, ma"),
                        "vmv.v.i v16, 0",
                        "beqz {high}, 2f",
                        concat!("vsetvli zero, zero, e8, ", $m8, ", ta, ma"),
                        "vle8.v v24, ({high})",
                        "2:",
                        concat!("vsetvli zero, zero, e8, ", $m8, ", ta, ma"),
                        "vle8.v v2, ({w})",
                        "vle8.v v4, ({a})",
                        "addi {a}, {a}, 32",
                        "vle8.v v6, ({a})",
                        "vand.vi v0, v2, 15",
                        "vsrl.vi v2, v2, 4",
                        "beqz {high}, 3f",
                        "vand.vi v26, v24, 1",
                        "vsll.vi v26, v26, 4",
                        "vor.vv v0, v0, v26",
                        "vand.vi v26, v24, 2",
                        "vsll.vi v26, v26, 3",
                        "vor.vv v2, v2, v26",
                        "vsrl.vi v24, v24, 2",
                        "3:",
                        "vwmul.vv v8, v0, v4",
                        "vwmul.vv v12, v2, v6",
                        "lh {x}, 0({s})",
                        "lh {y}, 2({s})",
                        concat!("vsetvli zero, zero, e16, ", $m16, ", ta, ma"),
                        "vwmacc.vx v16, {x}, v8",
                        "vwmacc.vx v16, {y}, v12",
                        "addi {w}, {w}, 32",
                        "addi {a}, {a}, 32",
                        "addi {s}, {s}, 4",
                        "addi {k}, {k}, -1",
                        "bnez {k}, 2b",
                        concat!("vsetvli zero, zero, e32, ", $m32, ", ta, ma"),
                        "vmv.s.x v0, zero",
                        "vredsum.vs v0, v16, v0",
                        "vmv.x.s {sum}, v0",
                    ],
                        w = inout(reg) w => _, a = inout(reg) a => _,
                        s = inout(reg) scales.as_ptr() => _, k = inout(reg) 4usize => _,
                        high = in(reg) high, c32 = in(reg) 32usize,
                        x = out(reg) _, y = out(reg) _, sum = out(reg) sum,
                    );
                }
                sum as i32
            }

            /// Q4_K and Q5_K: a scale and a scale of minimums, both of 16
            /// bits, eight of each in 6 bits, the fifth bits of Q5_K, and
            /// the nibbles.
            #[inline(always)]
            unsafe fn row_k4<const HIGH: usize>(row: *const u8, n: usize, act: ActRef) -> f32 {
                let bytes = 16 + HIGH + 128;
                let mut total = 0.0f32;
                for b in 0..n / 256 {
                    // SAFETY: as in `row_q8_0`, with blocks of 256 weights and
                    // 16 sums of activations for each.
                    unsafe {
                        let block = row.add(b * bytes);
                        let packed = slice::from_raw_parts(block.add(4), 12);
                        let sums = slice::from_raw_parts(act.sums.add(b * 16), 16);
                        let (mut scales, mut below) = ([0i16; 8], 0i32);
                        for (j, scale) in scales.iter_mut().enumerate() {
                            let (step, minimum) = quant::k4_scale_min(packed, j);
                            *scale = step as i16;
                            below += minimum as i32 * (sums[2 * j] as i32 + sums[2 * j + 1] as i32);
                        }
                        let high = match HIGH {
                            0 => std::ptr::null(),
                            _ => block.add(16),
                        };
                        let sum = sum_k(block.add(16 + HIGH), act.q.add(b * 256), &scales, high);
                        let value = half(block) * sum as f32 - half(block.add(2)) * below as f32;
                        total += value * *act.scale.add(b);
                    }
                }
                total
            }

            unsafe fn row_q4_k(row: *const u8, n: usize, act: ActRef) -> f32 {
                // SAFETY: forwarded contract.
                unsafe { row_k4::<0>(row, n, act) }
            }

            unsafe fn row_q5_k(row: *const u8, n: usize, act: ActRef) -> f32 {
                // SAFETY: forwarded contract.
                unsafe { row_k4::<32>(row, n, act) }
            }

            /// Q6_K: 128 bytes of nibbles, 64 of the two bits above each, 16
            /// signed scales and theirs. A weight is 32 below its 6 bits.
            unsafe fn row_q6_k(row: *const u8, n: usize, act: ActRef) -> f32 {
                let mut total = 0.0f32;
                for b in 0..n / 256 {
                    let sum: i64;
                    // SAFETY: as in `row_k4`.
                    unsafe {
                        let block = row.add(b * 210);
                        rvv!([
                            // The second 16 of 32 lanes, which have a scale
                            // of their own.
                            "vsetivli zero, 1, e64, m1, ta, ma",
                            "vmv.s.x v0, {second}",
                            concat!("vsetvli zero, {c32}, e32, ", $m32, ", ta, ma"),
                            "vmv.v.i v16, 0",
                            "2:",
                            concat!("vsetvli zero, zero, e8, ", $m8, ", ta, ma"),
                            "vle8.v v2, ({w})",
                            "addi {w}, {w}, 32",
                            "vle8.v v4, ({w})",
                            "addi {w}, {w}, 32",
                            "vle8.v v6, ({high})",
                            "addi {high}, {high}, 32",
                            "vand.vi v24, v2, 15",
                            "vsll.vi v26, v6, 4",
                            take_run!($m8, $m16),
                            "vand.vi v24, v4, 15",
                            "vsll.vi v26, v6, 2",
                            take_run!($m8, $m16),
                            "vsrl.vi v24, v2, 4",
                            "vmv.v.v v26, v6",
                            take_run!($m8, $m16),
                            "vsrl.vi v24, v4, 4",
                            "vsrl.vi v26, v6, 2",
                            take_run!($m8, $m16),
                            "addi {k}, {k}, -1",
                            "bnez {k}, 2b",
                            concat!("vsetvli zero, zero, e32, ", $m32, ", ta, ma"),
                            "vmv.s.x v0, zero",
                            "vredsum.vs v0, v16, v0",
                            "vmv.x.s {sum}, v0",
                        ],
                            w = inout(reg) block => _, high = inout(reg) block.add(128) => _,
                            s = inout(reg) block.add(192) => _, a = inout(reg) act.q.add(b * 256) => _,
                            k = inout(reg) 2usize => _, c32 = in(reg) 32usize,
                            second = in(reg) 0xffff_0000usize, pair = in(reg) 0x30usize,
                            zero_point = in(reg) -32isize,
                            x = out(reg) _, y = out(reg) _, sum = out(reg) sum,
                        );
                        total += half(block.add(208)) * *act.scale.add(b) * sum as f32;
                    }
                }
                total
            }

            /// IQ4_XS: a scale, the scales of eight runs of 32 weights in 6
            /// bits, and nibbles that name levels.
            unsafe fn row_iq4_xs(row: *const u8, n: usize, act: ActRef) -> f32 {
                let mut total = 0.0f32;
                for b in 0..n / 256 {
                    let sum: i64;
                    // SAFETY: as in `row_k4`.
                    unsafe {
                        let block = row.add(b * 136);
                        let high = block.add(2).cast::<u16>().read_unaligned();
                        let mut scales = [0i16; 8];
                        for (j, scale) in scales.iter_mut().enumerate() {
                            let low = *block.add(4 + j / 2) >> (4 * (j % 2)) & 15;
                            *scale = (low as i16 | ((high >> (2 * j) & 3) << 4) as i16) - 32;
                        }
                        rvv!([
                            concat!("vsetivli zero, 16, e32, ", $h32, ", ta, ma"),
                            "vmv.v.i v16, 0",
                            concat!("vsetvli zero, zero, e8, ", $h8, ", ta, ma"),
                            "vle8.v v6, ({table})",
                            "2:",
                            concat!("vsetvli zero, zero, e8, ", $h8, ", ta, ma"),
                            "vle8.v v0, ({w})",
                            "vand.vi v1, v0, 15",
                            "vsrl.vi v0, v0, 4",
                            "vrgather.vv v4, v6, v1",
                            "vrgather.vv v5, v6, v0",
                            "vle8.v v2, ({a})",
                            "addi {a}, {a}, 16",
                            "vle8.v v3, ({a})",
                            "vwmul.vv v8, v4, v2",
                            "vwmacc.vv v8, v5, v3",
                            "lh {x}, 0({s})",
                            concat!("vsetvli zero, zero, e16, ", $h16, ", ta, ma"),
                            "vwmacc.vx v16, {x}, v8",
                            "addi {w}, {w}, 16",
                            "addi {a}, {a}, 16",
                            "addi {s}, {s}, 2",
                            "addi {k}, {k}, -1",
                            "bnez {k}, 2b",
                            concat!("vsetvli zero, zero, e32, ", $h32, ", ta, ma"),
                            "vmv.s.x v0, zero",
                            "vredsum.vs v0, v16, v0",
                            "vmv.x.s {sum}, v0",
                        ],
                            w = inout(reg) block.add(8) => _, a = inout(reg) act.q.add(b * 256) => _,
                            s = inout(reg) scales.as_ptr() => _, k = inout(reg) 8usize => _,
                            table = in(reg) quant::IQ4_NL_LEVELS.as_ptr(),
                            x = out(reg) _, sum = out(reg) sum,
                        );
                        total += half(block) * *act.scale.add(b) * sum as f32;
                    }
                }
                total
            }

            /// A row kernel for a format that is decoded first.
            macro_rules! decoded {
                ($kernel:ident, $ty:ident, $decode:path) => {
                    unsafe fn $kernel(row: *const u8, n: usize, act: ActRef) -> f32 {
                        // SAFETY: forwarded contract.
                        unsafe { row_decoded(TensorType::$ty, $decode, sums_of_16, row, n, act) }
                    }
                };
            }
            decoded!(row_q4_1, Q4_1, quant::decode_q4_1);
            decoded!(row_q5_0, Q5_0, quant::decode_q5_0);
            decoded!(row_q5_1, Q5_1, quant::decode_q5_1);
            decoded!(row_q2_k, Q2K, quant::decode_q2_k);
            decoded!(row_q3_k, Q3K, quant::decode_q3_k);
            decoded!(row_iq3_s, Iq3S, quant::decode_iq3_s);
            decoded!(row_iq3_xxs, Iq3Xxs, quant::decode_iq3_xxs);
            decoded!(row_iq2_s, Iq2S, quant::decode_iq2_s);
            decoded!(row_iq2_xs, Iq2Xs, quant::decode_iq2_xs);
            decoded!(row_iq2_xxs, Iq2Xxs, quant::decode_iq2_xxs);
            decoded!(row_iq1_m, Iq1M, quant::decode_iq1_m);
            decoded!(row_iq1_s, Iq1S, quant::decode_iq1_s);
            decoded!(row_tq2_0, Tq2_0, decode_tq2_0);
            decoded!(row_tq1_0, Tq1_0, decode_tq1_0);
            decoded!(row_ptq1_0, Ptq1_0, decode_ptq1_0);

            /// The row kernel for a quantized type.
            pub fn row_quant(ty: TensorType) -> DotQuant {
                match ty {
                    TensorType::Q8_0 => row_q8_0,
                    TensorType::Q4_0 => row_q4_0,
                    TensorType::Q4K => row_q4_k,
                    TensorType::Q5K => row_q5_k,
                    TensorType::Q6K => row_q6_k,
                    TensorType::Iq4Nl => row_iq4_nl,
                    TensorType::Iq4Xs => row_iq4_xs,
                    TensorType::Mxfp4 => row_mxfp4,
                    TensorType::Nvfp4 => row_nvfp4,
                    TensorType::Q1_0 => row_q1_0,
                    TensorType::Q2_0 => row_pairs::<2>,
                    TensorType::Pq2_0 => row_pairs::<4>,
                    TensorType::Q4_1 => row_q4_1,
                    TensorType::Q5_0 => row_q5_0,
                    TensorType::Q5_1 => row_q5_1,
                    TensorType::Q2K => row_q2_k,
                    TensorType::Q3K => row_q3_k,
                    TensorType::Iq3S => row_iq3_s,
                    TensorType::Iq3Xxs => row_iq3_xxs,
                    TensorType::Iq2S => row_iq2_s,
                    TensorType::Iq2Xs => row_iq2_xs,
                    TensorType::Iq2Xxs => row_iq2_xxs,
                    TensorType::Iq1M => row_iq1_m,
                    TensorType::Iq1S => row_iq1_s,
                    TensorType::Tq2_0 => row_tq2_0,
                    TensorType::Tq1_0 => row_tq1_0,
                    TensorType::Ptq1_0 => row_ptq1_0,
                    // Floats, which are no quantized type.
                    other => scalar::row_quant(other),
                }
            }

            /// Splits `runs` runs of 32 bytes into nibbles, and adds `shift`
            /// to each. The high ones of a run go `apart` bytes after its low
            /// ones, and those of the next run `step` bytes after them.
            unsafe fn split_nibbles(
                from: *const u8,
                out: *mut i8,
                runs: usize,
                [apart, step]: [usize; 2],
                shift: isize,
            ) {
                // SAFETY: the caller guarantees `32 * runs` bytes and room
                // for the nibbles in the places it names.
                unsafe {
                    rvv!([
                        concat!("vsetvli zero, {c32}, e8, ", $m8, ", ta, ma"),
                        "2:",
                        "vle8.v v0, ({from})",
                        "vand.vi v2, v0, 15",
                        "vsrl.vi v0, v0, 4",
                        "vadd.vx v2, v2, {shift}",
                        "vadd.vx v0, v0, {shift}",
                        "vse8.v v2, ({out})",
                        "add {out}, {out}, {step}",
                        "vse8.v v0, ({high})",
                        "add {high}, {high}, {step}",
                        "addi {from}, {from}, 32",
                        "addi {runs}, {runs}, -1",
                        "bnez {runs}, 2b",
                    ],
                        from = inout(reg) from => _, out = inout(reg) out => _,
                        high = inout(reg) out.add(apart) => _, step = in(reg) step,
                        runs = inout(reg) runs => _, shift = in(reg) shift, c32 = in(reg) 32usize,
                    );
                }
            }

            /// Adds the bits of `bits` that `mask` picks after a shift to the
            /// 32 weights at `out`: left by `left`, right by `right`.
            unsafe fn add_bits(out: *mut i8, bits: *const u8, [left, right]: [usize; 2], mask: usize) {
                // SAFETY: the caller guarantees 32 bytes behind both.
                unsafe {
                    rvv!([
                        concat!("vsetvli zero, {c32}, e8, ", $m8, ", ta, ma"),
                        "vle8.v v0, ({bits})",
                        "vle8.v v2, ({out})",
                        "vsll.vx v0, v0, {left}",
                        "vsrl.vx v0, v0, {right}",
                        "vand.vx v0, v0, {mask}",
                        "vadd.vv v2, v2, v0",
                        "vse8.v v2, ({out})",
                    ],
                        out = in(reg) out, bits = in(reg) bits, left = in(reg) left,
                        right = in(reg) right, mask = in(reg) mask, c32 = in(reg) 32usize,
                    );
                }
            }

            /// [`quant::decode_q8_0`], whose bytes are the weights.
            fn decode_q8_0(block: &[u8], out: &mut Group) {
                assert!(block.len() == 34);
                // SAFETY: the block holds 32 bytes after its scale, and the
                // group has room for them.
                unsafe {
                    // Written out, since a program built for size would call
                    // `memcpy` for every block.
                    rvv!([
                        concat!("vsetvli zero, {c32}, e8, ", $m8, ", ta, ma"),
                        "vle8.v v0, ({from})",
                        "vse8.v v0, ({out})",
                    ],
                        from = in(reg) block.as_ptr().add(2), out = in(reg) out.q.as_mut_ptr(),
                        c32 = in(reg) 32usize,
                    );
                    out.scale[..2].fill(half(block.as_ptr()));
                }
                out.offset[..2].fill(0.0);
            }

            /// [`quant::decode_q4_0`].
            fn decode_q4_0(block: &[u8], out: &mut Group) {
                assert!(block.len() == 18);
                // SAFETY: the block holds 16 bytes of nibbles after its
                // scale, and the group has room for 32 weights.
                unsafe {
                    rvv!([
                        concat!("vsetivli zero, 16, e8, ", $h8, ", ta, ma"),
                        "vle8.v v0, ({from})",
                        "vand.vi v1, v0, 15",
                        "vsrl.vi v0, v0, 4",
                        "vadd.vi v1, v1, -8",
                        "vadd.vi v0, v0, -8",
                        "vse8.v v1, ({out})",
                        "vse8.v v0, ({more})",
                    ],
                        from = in(reg) block.as_ptr().add(2), out = in(reg) out.q.as_mut_ptr(),
                        more = in(reg) out.q.as_mut_ptr().add(16),
                    );
                    out.scale[..2].fill(half(block.as_ptr()));
                }
                out.offset[..2].fill(0.0);
            }

            /// The scales and offsets of a block of Q4_K or Q5_K.
            fn k4_affine(block: &[u8], out: &mut Group) {
                assert!(block.len() >= 16);
                // SAFETY: two halves at the start of the block.
                let (d, dmin) = unsafe { (half(block.as_ptr()), half(block.as_ptr().add(2))) };
                for j in 0..8 {
                    let (scale, minimum) = quant::k4_scale_min(&block[4..16], j);
                    out.scale[2 * j..2 * j + 2].fill(d * scale as f32);
                    out.offset[2 * j..2 * j + 2].fill(-(dmin * minimum as f32));
                }
            }

            /// [`quant::decode_q4_k`].
            fn decode_q4_k(block: &[u8], out: &mut Group) {
                assert!(block.len() == 144);
                k4_affine(block, out);
                // SAFETY: 128 bytes of nibbles, and room for 256 weights.
                unsafe { split_nibbles(block.as_ptr().add(16), out.q.as_mut_ptr(), 4, [32, 64], 0) };
            }

            /// [`quant::decode_q5_k`].
            fn decode_q5_k(block: &[u8], out: &mut Group) {
                assert!(block.len() == 176);
                k4_affine(block, out);
                // SAFETY: 32 bytes of high bits, 128 of nibbles, and room for
                // 256 weights.
                unsafe {
                    let (high, q) = (block.as_ptr().add(16), out.q.as_mut_ptr());
                    split_nibbles(block.as_ptr().add(48), q, 4, [32, 64], 0);
                    // Bit `run` of each byte is bit 4 of a weight of the run.
                    for run in 0..8usize {
                        let shifts = [4usize.saturating_sub(run), run.saturating_sub(4)];
                        add_bits(q.add(run * 32), high, shifts, 16);
                    }
                }
            }

            /// [`quant::decode_q6_k`].
            fn decode_q6_k(block: &[u8], out: &mut Group) {
                assert!(block.len() == 210);
                // SAFETY: 128 bytes of nibbles, 64 of high bits, 16 scales and
                // theirs, and room for 256 weights.
                unsafe {
                    let (from, q) = (block.as_ptr(), out.q.as_mut_ptr());
                    let d = half(from.add(208));
                    for (sub, scale) in out.scale.iter_mut().enumerate() {
                        *scale = d * (*from.add(192 + sub) as i8) as f32;
                    }
                    // Runs of a half block: the low nibbles of its two runs
                    // of bytes, then the high ones.
                    for half_index in 0..2 {
                        let (high, q) = (from.add(128 + half_index * 32), q.add(half_index * 128));
                        split_nibbles(from.add(half_index * 64), q, 2, [64, 32], -32);
                        for run in 0..4usize {
                            let shifts = [4usize.saturating_sub(2 * run), (2 * run).saturating_sub(4)];
                            add_bits(q.add(run * 32), high, shifts, 0x30);
                        }
                    }
                }
                out.offset.fill(0.0);
            }

            /// [`quant::decode_nvfp4`].
            fn decode_nvfp4(block: &[u8], out: &mut Group) {
                assert!(block.len() == 36);
                // SAFETY: the block holds 32 bytes of nibbles after its four
                // scales, and the group has room for 64 weights.
                unsafe {
                    rvv!([
                        concat!("vsetivli zero, 16, e8, ", $h8, ", ta, ma"),
                        "vle8.v v6, ({table})",
                        "2:",
                        take_levels!($h8),
                        "vse8.v v4, ({out})",
                        "addi {out}, {out}, 16",
                        "addi {k}, {k}, -1",
                        "bnez {k}, 2b",
                    ],
                        w = inout(reg) block.as_ptr().add(4) => _,
                        out = inout(reg) out.q.as_mut_ptr() => _, k = inout(reg) 4usize => _,
                        table = in(reg) quant::MXFP4_LEVELS.as_ptr(),
                    );
                }
                for (scale, &byte) in out.scale.iter_mut().zip(&block[..4]) {
                    *scale = quant::ue4m3_half(byte);
                }
                out.offset[..4].fill(0.0);
            }

            /// [`quant::decode_q1_0`].
            fn decode_q1_0(block: &[u8], out: &mut Group) {
                assert!(block.len() == 18);
                // SAFETY: the block holds 16 bytes of signs after its scale,
                // and the group has room for 128 weights.
                unsafe {
                    rvv!([
                        // Eight registers hold 128 bytes, whatever their size.
                        "vsetvli zero, {c128}, e8, m8, ta, ma",
                        "vlm.v v0, ({signs})",
                        "vmv.v.i v8, -1",
                        "vmerge.vim v8, v8, 1, v0",
                        "vse8.v v8, ({out})",
                    ],
                        signs = in(reg) block.as_ptr().add(2), out = in(reg) out.q.as_mut_ptr(),
                        c128 = in(reg) 128usize,
                    );
                    out.scale[..8].fill(half(block.as_ptr()));
                }
                out.offset[..8].fill(0.0);
            }

            /// [`quant::decode_q2_0`] and [`quant::decode_pq2_0`], whose blocks
            /// have `PARTS` parts of 64 weights: one and two.
            fn decode_pairs<const PARTS: usize>(block: &[u8], out: &mut Group) {
                assert!(block.len() == 2 + 16 * PARTS && PARTS <= 4);
                for part in 0..PARTS {
                    // SAFETY: the block holds 16 bytes of values for each part
                    // after its scale, and the group has room for 256 weights.
                    unsafe {
                    rvv!([
                        // The registers of 16 words are those of 64 bytes.
                        concat!("vsetivli zero, 16, e32, ", $h32, ", ta, ma"),
                        spread_pairs!(),
                        concat!("vsetvli zero, {c64}, e8, ", $h32, ", ta, ma"),
                        "vadd.vi v4, v4, -1",
                        "vse8.v v4, ({out})",
                    ],
                        w = in(reg) block.as_ptr().add(2 + 16 * part),
                        pair = in(reg) 0x0303_0303usize,
                        out = in(reg) out.q.as_mut_ptr().add(64 * part),
                        c64 = in(reg) 64usize,
                    );
                    }
                }
                // SAFETY: the scale is the first two bytes.
                let scale = unsafe { half(block.as_ptr()) };
                out.scale[..4 * PARTS].fill(scale);
                out.offset[..4 * PARTS].fill(0.0);
            }

            /// [`quant::decode_tq2_0`].
            fn decode_tq2_0(block: &[u8], out: &mut Group) {
                assert!(block.len() == 66);
                // SAFETY: the block holds 64 bytes of values before its scale,
                // and the group has room for 256 weights.
                unsafe {
                    rvv!([
                        concat!("vsetvli zero, {c32}, e8, ", $m8, ", ta, ma"),
                        "2:",
                        "vle8.v v0, ({from})",
                        "addi {from}, {from}, 32",
                        "li {n}, 4",
                        "3:",
                        "vand.vi v2, v0, 3",
                        "vsrl.vi v0, v0, 2",
                        "vadd.vi v2, v2, -1",
                        "vse8.v v2, ({out})",
                        "addi {out}, {out}, 32",
                        "addi {n}, {n}, -1",
                        "bnez {n}, 3b",
                        "addi {k}, {k}, -1",
                        "bnez {k}, 2b",
                    ],
                        from = inout(reg) block.as_ptr() => _,
                        out = inout(reg) out.q.as_mut_ptr() => _,
                        k = inout(reg) 2usize => _, n = out(reg) _, c32 = in(reg) 32usize,
                    );
                    out.scale.fill(half(block.as_ptr().add(64)));
                }
                out.offset.fill(0.0);
            }

            /// Writes `digits` digits of each of the `len` bytes at `from`,
            /// 32 at most, less one: digit `n` of byte `m` goes to
            /// `out[n * len + m]`.
            ///
            /// The bytes are fractions of 256, as in [`quant::decode_tq1_0`].
            /// The high byte of three times one is its first digit, and the
            /// low byte is the fraction that the others make.
            unsafe fn trits(from: *const u8, len: usize, digits: usize, out: *mut i8) {
                // SAFETY: the caller guarantees `len` bytes at `from` and room
                // for `digits` times as many at `out`.
                unsafe {
                    rvv!([
                        concat!("vsetvli zero, {len}, e8, ", $m8, ", ta, ma"),
                        "vle8.v v0, ({from})",
                        "2:",
                        "vmulhu.vx v2, v0, {three}",
                        "vmul.vx v0, v0, {three}",
                        "vadd.vi v2, v2, -1",
                        "vse8.v v2, ({out})",
                        "add {out}, {out}, {len}",
                        "addi {digits}, {digits}, -1",
                        "bnez {digits}, 2b",
                    ],
                        from = in(reg) from, len = in(reg) len, three = in(reg) 3usize,
                        digits = inout(reg) digits => _, out = inout(reg) out => _,
                    );
                }
            }

            /// [`quant::decode_tq1_0`].
            fn decode_tq1_0(block: &[u8], out: &mut Group) {
                assert!(block.len() == 54);
                // SAFETY: 52 bytes of digits before the scale, and room for
                // 256 weights.
                unsafe {
                    let (from, q) = (block.as_ptr(), out.q.as_mut_ptr());
                    trits(from, 32, 5, q);
                    trits(from.add(32), 16, 5, q.add(160));
                    trits(from.add(48), 4, 4, q.add(240));
                    out.scale.fill(half(from.add(52)));
                }
                out.offset.fill(0.0);
            }

            /// [`quant::decode_ptq1_0`].
            fn decode_ptq1_0(block: &[u8], out: &mut Group) {
                assert!(block.len() == 28);
                // SAFETY: 26 bytes of digits before the scale, and room for
                // more than 128 weights.
                unsafe {
                    let (from, q) = (block.as_ptr(), out.q.as_mut_ptr());
                    trits(from, 16, 5, q);
                    trits(from.add(16), 8, 5, q.add(80));
                    trits(from.add(24), 2, 4, q.add(120));
                    out.scale[..8].fill(half(from.add(26)));
                }
                out.offset[..8].fill(0.0);
            }

            /// The decoders written for vectors.
            pub fn decoder(ty: TensorType) -> Option<quant::Decoder> {
                Some(match ty {
                    TensorType::Q8_0 => decode_q8_0,
                    TensorType::Q4_0 => decode_q4_0,
                    TensorType::Q4K => decode_q4_k,
                    TensorType::Q5K => decode_q5_k,
                    TensorType::Q6K => decode_q6_k,
                    TensorType::Nvfp4 => decode_nvfp4,
                    TensorType::Q1_0 => decode_q1_0,
                    TensorType::Q2_0 => decode_pairs::<1>,
                    TensorType::Pq2_0 => decode_pairs::<2>,
                    TensorType::Tq2_0 => decode_tq2_0,
                    TensorType::Tq1_0 => decode_tq1_0,
                    TensorType::Ptq1_0 => decode_ptq1_0,
                    _ => return None,
                })
            }

            /// See [`Kernels::gemm`]. A step's 16 outputs take the registers
            /// that hold 16 floats, and six rows of sums stay in others. Fewer
            /// rows are taken one at a time, which gives the same.
            #[allow(clippy::too_many_arguments)]
            pub unsafe fn gemm(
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
                // SAFETY: the caller guarantees `rows` rows of `depth` floats,
                // `a_stride` apart, a panel of `depth` steps, `step` apart, and
                // `cols` floats in each of the `rows` rows of `c`.
                unsafe {
                    if rows == 6 {
                        rvv!([
                            concat!("vsetivli zero, 16, e32, ", $h32, ", ta, ma"),
                            "vmv.v.i v8, 0",
                            "vmv.v.i v12, 0",
                            "vmv.v.i v16, 0",
                            "vmv.v.i v20, 0",
                            "vmv.v.i v24, 0",
                            "vmv.v.i v28, 0",
                            "2:",
                            "vle32.v v4, ({panel})",
                            "flw {x0}, 0({a0})",
                            "flw {x1}, 0({a1})",
                            "flw {x2}, 0({a2})",
                            "flw {x3}, 0({a3})",
                            "flw {x4}, 0({a4})",
                            "flw {x5}, 0({a5})",
                            "vfmacc.vf v8, {x0}, v4",
                            "addi {a0}, {a0}, 4",
                            "vfmacc.vf v12, {x1}, v4",
                            "addi {a1}, {a1}, 4",
                            "vfmacc.vf v16, {x2}, v4",
                            "addi {a2}, {a2}, 4",
                            "vfmacc.vf v20, {x3}, v4",
                            "addi {a3}, {a3}, 4",
                            "vfmacc.vf v24, {x4}, v4",
                            "addi {a4}, {a4}, 4",
                            "vfmacc.vf v28, {x5}, v4",
                            "addi {a5}, {a5}, 4",
                            "add {panel}, {panel}, {step}",
                            "addi {depth}, {depth}, -1",
                            "bnez {depth}, 2b",
                            concat!("vsetvli zero, {cols}, e32, ", $h32, ", ta, ma"),
                            add_output!("v8"),
                            add_output!("v12"),
                            add_output!("v16"),
                            add_output!("v20"),
                            add_output!("v24"),
                            add_output!("v28"),
                        ],
                            panel = inout(reg) panel => _, depth = inout(reg) depth => _,
                            a0 = inout(reg) a => _, a1 = inout(reg) a.add(a_stride) => _,
                            a2 = inout(reg) a.add(2 * a_stride) => _,
                            a3 = inout(reg) a.add(3 * a_stride) => _,
                            a4 = inout(reg) a.add(4 * a_stride) => _,
                            a5 = inout(reg) a.add(5 * a_stride) => _,
                            c = inout(reg) c => _, stride = in(reg) c_stride * 4,
                            cols = in(reg) cols, step = in(reg) step * 4,
                            x0 = out(freg) _, x1 = out(freg) _, x2 = out(freg) _,
                            x3 = out(freg) _, x4 = out(freg) _, x5 = out(freg) _,
                        );
                        return;
                    }
                    for i in 0..rows {
                        rvv!([
                            concat!("vsetivli zero, 16, e32, ", $h32, ", ta, ma"),
                            "vmv.v.i v8, 0",
                            "2:",
                            "vle32.v v4, ({panel})",
                            "flw {x}, 0({a})",
                            "vfmacc.vf v8, {x}, v4",
                            "addi {a}, {a}, 4",
                            "add {panel}, {panel}, {step}",
                            "addi {depth}, {depth}, -1",
                            "bnez {depth}, 2b",
                            concat!("vsetvli zero, {cols}, e32, ", $h32, ", ta, ma"),
                            "vle32.v v4, ({c})",
                            "vfadd.vv v4, v4, v8",
                            "vse32.v v4, ({c})",
                        ],
                            panel = inout(reg) panel => _, depth = inout(reg) depth => _,
                            a = inout(reg) a.add(i * a_stride) => _,
                            c = in(reg) c.add(i * c_stride), cols = in(reg) cols,
                            step = in(reg) step * 4, x = out(freg) _,
                        );
                    }
                }
            }
        }
    };
}

/// A run of 32 weights of Q6_K in `block_kernels`: `v24` has their low
/// nibbles, and bits 4 and 5 of `v26` the two above. They are multiplied by
/// their activations and by the scales of their two halves, and added to the
/// sum in `v16`.
macro_rules! take_run {
    ($m8:literal, $m16:literal) => {
        concat!(
            "vand.vx v26, v26, {pair}
             vor.vv v24, v24, v26
             vadd.vx v24, v24, {zero_point}
             vle8.v v28, ({a})
             addi {a}, {a}, 32
             vwmul.vv v8, v24, v28
             lb {x}, 0({s})
             lb {y}, 1({s})
             addi {s}, {s}, 2
             vsetvli zero, zero, e16, ",
            $m16,
            ", ta, ma
             vmv.v.x v12, {x}
             vmerge.vxm v12, v12, {y}, v0
             vwmacc.vv v16, v8, v12
             vsetvli zero, zero, e8, ",
            $m8,
            ", ta, ma"
        )
    };
}

/// The levels of the 16 weights of NVFP4 at `{w}` in `block_kernels`, from
/// the table in `v6` to `v4`: the low nibbles of eight bytes, then the high
/// ones. Moves on to the next eight bytes.
macro_rules! take_levels {
    ($h8:literal) => {
        concat!(
            "vsetivli zero, 8, e8, ",
            $h8,
            ", ta, ma
             vle8.v v0, ({w})
             addi {w}, {w}, 8
             vsetivli zero, 16, e8, ",
            $h8,
            ", ta, ma
             vand.vi v1, v0, 15
             vsrl.vi v2, v0, 4
             vslideup.vi v1, v2, 8
             vrgather.vv v4, v6, v1"
        )
    };
}

/// The values of 2 bits of the bytes at `{w}` in `block_kernels`, a byte of
/// `v4` for each. A byte becomes a word, and copies of it that are shifted by
/// 6, 12 and 18 bits put its values at the start of the word's four bytes.
macro_rules! spread_pairs {
    () => {
        "vle8.v v2, ({w})
         vzext.vf4 v4, v2
         vsll.vi v8, v4, 12
         vor.vv v4, v4, v8
         vsll.vi v8, v4, 6
         vor.vv v4, v4, v8
         vand.vx v4, v4, {pair}"
    };
}

/// Adds a row of sums to its outputs, and moves on to the next row's.
macro_rules! add_output {
    ($sums:literal) => {
        concat!(
            "vle32.v v4, ({c})
             vfadd.vv v4, v4, ",
            $sums,
            "
             vse32.v v4, ({c})
             add {c}, {c}, {stride}"
        )
    };
}

const _: () = assert!(GEMM_COLS == 16);

block_kernels!(v128, "m2", "m4", "m8", "m1", "m2", "m4");
block_kernels!(v256, "m1", "m2", "m4", "mf2", "m1", "m2");
block_kernels!(v512, "mf2", "m1", "m2", "mf4", "mf2", "m1");

#[cfg(all(test, any(target_os = "linux", target_os = "android")))]
mod tests {
    use super::understand;

    /// The kernels for 16-bit floats give way to portable code without a
    /// word, so a system that is misunderstood would only be slow.
    #[test]
    fn linux_is_understood_whatever_its_age() {
        const VECTORS: u64 = 1 << 2;
        const ZVFH: u64 = 1 << 30;
        const ZVFHMIN: u64 = 1 << 31;
        let cpu = |isa: &str, maker: &str| {
            format!(
                "processor\t: 0\nhart\t\t: 0\nisa\t\t: {isa}\nmmu\t\t: sv39\nmvendorid\t: {maker}\n"
            )
        };
        let k1 = cpu("rv64imafdcv", "0x710");
        let other = cpu("rv64imafdcv", "0x489");
        let named = cpu("rv64imafdcv_zfhmin_zve64d_zvfhmin", "0x489");
        // Its vectors are of version 0.7, under the same letter.
        let early = cpu("rv64imafdcvu", "0x5b7");
        for (extensions, cpuinfo, expected) in [
            // Linux 6.8 and later, with either word for the floats.
            (VECTORS | ZVFHMIN, &other, (true, true)),
            (VECTORS | ZVFH, &other, (true, true)),
            (VECTORS, &other, (true, false)),
            // 6.5 to 6.7, which has none.
            (VECTORS, &k1, (true, true)),
            (VECTORS, &named, (true, true)),
            // Before, when only the list says it.
            (0, &k1, (true, true)),
            (0, &named, (true, true)),
            (0, &early, (false, false)),
            // Without /proc, as in some containers.
            (VECTORS | ZVFH, &String::new(), (true, true)),
        ] {
            assert_eq!(
                understand(extensions, cpuinfo),
                expected,
                "{extensions:#x}, {cpuinfo}"
            );
        }
    }
}
