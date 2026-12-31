//! The engine's hot loops: dot products and element-wise math.
//!
//! Nearly all inference time is spent multiplying weight matrices by
//! activation vectors. Weights stay in their quantized file format. Before a
//! multiply, the activation vector is quantized to 8-bit integers once, and
//! each weight row is then reduced with integer dot products.
//!
//! Four implementations exist, with identical results up to float rounding:
//!
//! | Backend  | Used on                                   |
//! |----------|-------------------------------------------|
//! | `scalar` | Every target. The reference for the tests. |
//! | `x86`    | x86-64 with AVX2, FMA and F16C.           |
//! | `arm`    | AArch64 with NEON, and SDOT when present. |
//! | `riscv`  | 64-bit RISC-V with vectors of version 1.0. |
//!
//! [`best`] picks one when the process starts.

pub mod gemm_q8;
mod scalar;

#[cfg(target_arch = "aarch64")]
mod arm;
#[cfg(target_arch = "riscv64")]
mod riscv;
#[cfg(target_arch = "x86_64")]
mod x86;

use std::ops::Range;
use std::sync::OnceLock;

use crate::tensor::TensorType;
use crate::tensor::quant::{Tile, dequantize_row};
use gemm_q8::GemmQ8;

/// A fast `exp` that loops vectorize, for model code outside the kernels:
/// the Mamba scan and RWKV's decays.
pub(crate) use scalar::{exp_approx, softmax_power, tanh_approx};

/// One activation vector, quantized for integer dot products.
///
/// The vector is split into groups of 32 or 256 values to match the weight
/// format. Each group has its own scale: `value[i] = scale[group] * q[i]`.
#[derive(Clone, Copy)]
pub struct ActRef {
    /// The quantized values, one per element.
    pub q: *const i8,
    /// One scale per group.
    pub scale: *const f32,
    /// The sum of `q` over each run of 16 elements.
    pub sums: *const i16,
    /// `scale * sum(q)` for each group.
    pub wsum: *const f32,
}

/// Dot product of a quantized weight row and a quantized activation vector.
///
/// `n` is the element count, a multiple of the weight type's block length.
pub type DotQuant = unsafe fn(row: *const u8, n: usize, act: ActRef) -> f32;

/// [`DotQuant`] for four activation vectors, whose results it returns. It
/// must give exactly what four calls of the backend's [`DotQuant`] give, so
/// that a token's results never depend on what it is computed with. A
/// backend has one where unpacking a row once for several tokens pays.
pub type DotQuant4 = unsafe fn(row: *const u8, n: usize, acts: &[ActRef; 4]) -> [f32; 4];

/// Rows of floats of a weight matrix, as they are stored.
#[derive(Clone, Copy)]
pub struct FloatRows {
    /// Where the first one starts.
    pub data: *const u8,
    /// The bytes from one to the next.
    pub stride: usize,
    pub count: usize,
}

/// Activation vectors.
#[derive(Clone, Copy)]
pub struct Vectors {
    /// Where the first one starts.
    pub data: *const f32,
    /// The floats from one to the next.
    pub stride: usize,
    pub count: usize,
}

/// Adds the products of rows of floats with activation vectors, over `n`
/// elements of each, to what is at `out`:
///
/// ```text
/// out[v * out_stride + r] += sum over i < n of rows[r][i] * vectors[v][i]
/// ```
///
/// An output is what its row and its vector make, to the bit, whatever other
/// rows and vectors the call has. So a token's results never depend on what
/// it is computed with. For the same reason a row of 16-bit floats gives
/// exactly what the row of [`Widen`]'s floats gives: a batch meets the
/// widened row, and a vector alone the row as it is stored.
pub type MulFloats =
    unsafe fn(rows: FloatRows, vectors: Vectors, n: usize, out: *mut f32, out_stride: usize);

/// Turns a row of 16-bit floats, stored as bytes, into 32-bit ones. Also a
/// row of `Q8_0` blocks, of which `n` elements are a whole number.
pub type Widen = unsafe fn(row: *const u8, out: *mut f32, n: usize);

/// Reduces every row of a [`Tile`] against one quantized activation vector:
///
/// ```text
/// out[r] = sum over i of
///     (scale[i / 16][r] * q[i][r] + offset[i / 16][r]) * act.q[i] * act.scale[i / group]
/// ```
///
/// `sums` holds the sum of `act.q` over each run of 16 elements, or of 32
/// when the tile's scales and offsets come in pairs (`Tile::pairs`). `group`
/// is the group size the activations were quantized with, 32 or 256. `out`
/// receives one float per row of the tile.
pub type TileDot =
    unsafe fn(tile: &Tile, act: ActRef, sums: *const f32, group: usize, out: *mut f32);

/// [`TileDot`] for four activation vectors at once. `out` receives the
/// outputs of each vector in turn, one float per row of the tile.
///
/// It must give exactly what four calls to the backend's [`TileDot`] give,
/// so that a token's results never depend on how its batch is grouped. A
/// backend has one when reading a weight once for several tokens pays.
pub type TileDot4 =
    unsafe fn(tile: &Tile, acts: &[ActRef; 4], sums: &[*const f32; 4], group: usize, out: *mut f32);

/// Fills a tile with the rows in `data`, exactly as [`Tile::fill`] does, or
/// as [`Tile::fill_signed`] does for a backend with signed tiles.
///
/// A backend may decode the formats it cares about with its own
/// instructions. The result must not differ from the portable fill.
pub type TileFill =
    unsafe fn(tile: &mut Tile, ty: TensorType, height: usize, data: &[u8], row_bytes: usize);

/// How to reduce one row of a weight matrix.
#[derive(Clone, Copy)]
pub enum RowDot {
    /// The rows hold floats. Activations are used as they are, and a call
    /// takes several rows.
    Float(MulFloats),
    /// The row holds quantized blocks. Activations are quantized first.
    Quant(DotQuant),
}

/// A set of kernel implementations for one instruction set.
pub struct Kernels {
    /// Short name of the backend, shown by `smallm info` and the benchmark.
    pub name: &'static str,
    dot: unsafe fn(a: *const f32, b: *const f32, n: usize) -> f32,
    axpy: unsafe fn(alpha: f32, x: *const f32, y: *mut f32, n: usize),
    scan_row: ScanRowFn,
    decay_row: DecayRowFn,
    selective_step: SelectiveStepFn,
    sum_squares: unsafe fn(x: *const f32, n: usize) -> f32,
    dot_rows: RowsFn,
    mix_rows: RowsFn,
    dot_rows_half: RowsHalfFn,
    mix_rows_half: RowsHalfFn,
    dot_rows_q8: RowsQ8Fn,
    mix_rows_q8: RowsQ8Fn,
    dot_rows_q4: RowsQ4Fn,
    mix_rows_q4: RowsQ4Fn,
    to_half: unsafe fn(x: *const f32, out: *mut u16, n: usize),
    silu_mul: unsafe fn(gate: *mut f32, up: *const f32, n: usize),
    gelu_mul: unsafe fn(gate: *mut f32, up: *const f32, n: usize),
    gelu_exact: unsafe fn(x: *mut f32, n: usize),
    softmax: unsafe fn(x: *mut f32, n: usize),
    softmax_part: unsafe fn(x: *mut f32, n: usize, top: f32) -> (f32, f32),
    to_q8: ToQ8Fn,
    to_q4: ToQ4Fn,
    hadamard: HadamardFn,
    widen_rows_q8: unsafe fn(rows: &Q8Rows, len: usize, out: *mut f32),
    widen_rows_q4: unsafe fn(rows: &Q4Rows, len: usize, out: *mut f32),
    gemm: GemmFn,
    to_panel: ToPanelFn,
    /// How it multiplies rows by a matrix in `Q8_0`, where that is faster than with
    /// floats.
    pub gemm_q8: Option<GemmQ8>,
    quantize: QuantizeFn,
    mul_f32: MulFloats,
    mul_f16: MulFloats,
    mul_bf16: MulFloats,
    mul_f8: MulFloats,
    /// The rows of floats that those four read side by side for a lone
    /// vector. Such rows come from memory, which is fastest when they are
    /// few, but each has one sum, and a sum alone leaves a core waiting.
    lone_rows: usize,
    widen_f16: Widen,
    widen_bf16: Widen,
    widen_f8: Widen,
    widen_q8: Widen,
    row_quant: fn(TensorType) -> DotQuant,
    row_quant4: fn(TensorType) -> Option<DotQuant4>,
    /// Rows this backend multiplies at once in the batched route. Zero when
    /// it has no kernel worth using for that.
    tile_rows: usize,
    /// True when the tile kernels want signed tiles, from
    /// [`Tile::fill_signed`].
    signed_tiles: bool,
    /// The columns its tiles take at a time ([`Tile::run`]).
    tile_run: usize,
    tile_dot: TileDot,
    /// The kernel for four vectors at once, when the backend has one.
    tile_dot4: Option<TileDot4>,
    tile_fill: TileFill,
}

/// The most rows of `a` that [`Kernels::gemm`] multiplies at once.
pub const GEMM_ROWS: usize = 6;

/// The outputs of a panel of [`Kernels::gemm`]: each step of its depth
/// holds this many floats, one for each output.
pub const GEMM_COLS: usize = 16;

/// See [`Kernels::gemm`].
type GemmFn = unsafe fn(
    a: *const f32,
    a_stride: usize,
    rows: usize,
    panel: *const f32,
    step: usize,
    depth: usize,
    c: *mut f32,
    c_stride: usize,
    cols: usize,
);

/// See [`Kernels::to_panel`].
type ToPanelFn = unsafe fn(rows: *const f32, stride: usize, depth: usize, panel: *mut f32);

/// See [`Kernels::scan_row`].
type ScanRowFn =
    unsafe fn(row: *mut f32, x: *const f32, y: *const f32, decay: f32, gain: f32, n: usize) -> f32;

/// See [`Kernels::decay_row`].
type DecayRowFn = unsafe fn(row: *mut f32, decays: *const f32, x: *const f32, n: usize) -> f32;

/// See [`Kernels::selective_step`]. `bc` holds the element's `b` and `c`.
type SelectiveStepFn = unsafe fn(
    state: *mut f32,
    rates: *const f32,
    deltas: *const f32,
    inputs: *const f32,
    sums: *mut f32,
    bc: [f32; 2],
    n: usize,
);

/// The shape shared by the two attention kernels: `n_queries` vectors on one
/// side, `n` rows on the other, all `len` floats long. `stride` is the
/// distance between the per-query runs of the scalar side.
type RowsFn = unsafe fn(
    per_query: *const f32,
    n_queries: usize,
    rows: *const f32,
    n: usize,
    len: usize,
    out: *mut f32,
    stride: usize,
);

/// [`RowsFn`] with rows of 16-bit floats, as a half-precision key/value
/// cache holds them.
type RowsHalfFn = unsafe fn(
    per_query: *const f32,
    n_queries: usize,
    rows: *const u16,
    n: usize,
    len: usize,
    out: *mut f32,
    stride: usize,
);

/// [`RowsFn`] with rows of 8-bit integers.
type RowsQ8Fn = unsafe fn(
    scalars: *const f32,
    n_queries: usize,
    rows: &Q8Rows,
    len: usize,
    out: *mut f32,
    stride: usize,
);

/// Rows of 8-bit integers, as [`Rows::Q8`] has them, for a [`RowsQ8Fn`].
struct Q8Rows {
    values: *const i8,
    scales: *const f32,
    /// How many rows there are.
    n: usize,
    /// Length of the blocks that were rotated, or 1.
    rotation: usize,
}

/// [`RowsFn`] with rows of 4-bit integers.
type RowsQ4Fn = unsafe fn(
    scalars: *const f32,
    n_queries: usize,
    rows: &Q4Rows,
    len: usize,
    out: *mut f32,
    stride: usize,
);

/// Rows of 4-bit integers, as [`PackedRows`] has them, for a [`RowsQ4Fn`].
struct Q4Rows {
    values: *const u8,
    scales: *const u16,
    /// What every row lacks, `len` floats, or null when that is nothing.
    center: *const f32,
    /// How many rows there are.
    n: usize,
    /// Length of the blocks that were rotated, or 1.
    rotation: usize,
}

/// Elements of a row of 8-bit or 4-bit integers that share a scale.
pub const Q8_GROUP: usize = 32;

/// Bytes that a group of 4-bit integers takes.
pub const Q4_BYTES: usize = Q8_GROUP / 2;

/// See [`Kernels::to_q8`]. The number is the length of the blocks that are
/// rotated.
type ToQ8Fn = unsafe fn(values: &[f32], scales: &mut [f32], out: &mut [i8], rotation: usize);

/// See [`Kernels::to_q4`].
type ToQ4Fn = unsafe fn(values: &[f32], scales: &mut [u16], out: &mut [u8]);

/// The Hadamard transform of every block of `block` elements, a power of two,
/// times `factor`. See [`Kernels::rotate`] and [`Kernels::hadamard`].
type HadamardFn = unsafe fn(values: &mut [f32], block: usize, factor: f32);

/// The row that [`Kernels::to_q8`] rounded, near enough.
pub fn from_q8(values: &[i8], scales: &[f32], out: &mut [f32], rotated: bool) {
    scalar::from_q8(values, scales, out, rotation(out.len(), rotated));
}

/// Length of the blocks a row of `len` elements is rotated in: the largest
/// power of two that divides it, within what is rounded at a time. 1 for a
/// row that is not rotated.
fn rotation(len: usize, rotated: bool) -> usize {
    match rotated && len > 0 {
        true => (1 << len.trailing_zeros()).min(scalar::Q8_PIECE),
        false => 1,
    }
}

/// Rows for the attention kernels, in 32-bit floats, in IEEE 16-bit floats
/// stored as their bits, or in integers of 8 or 4 bits with a scale for every
/// [`Q8_GROUP`] of them.
#[derive(Clone, Copy, Debug)]
pub enum Rows<'a> {
    F32(&'a [f32]),
    F16(&'a [u16]),
    Q8 {
        values: &'a [i8],
        scales: &'a [f32],
        /// Whether the rows were rotated before they were rounded.
        rotated: bool,
    },
    Q4(PackedRows<'a>),
}

/// Rows of 4-bit integers from 0 to 15, which stand for -8 to 7.
///
/// Every row takes whole groups of [`Q8_GROUP`] elements. The lower halves of
/// a group's [`Q4_BYTES`] bytes hold its first sixteen, the upper halves the
/// others.
#[derive(Clone, Copy, Debug)]
pub struct PackedRows<'a> {
    pub values: &'a [u8],
    /// The upper halves of 32-bit floats, one for each group.
    pub scales: &'a [u16],
    /// What was taken from every row before it was rounded, or empty.
    pub center: &'a [f32],
    /// The first of the rows as 8-bit integers with their scales. They count,
    /// and not what `values` has in their place.
    pub kept: (&'a [i8], &'a [f32]),
    /// Whether the rows were rotated before they were rounded.
    pub rotated: bool,
}

impl<'a> PackedRows<'a> {
    /// How many rows of `len` elements there are.
    fn count(&self, len: usize) -> usize {
        self.scales.len() / len.div_ceil(Q8_GROUP)
    }

    /// Some of the rows, which have `len` elements each.
    fn part(&self, rows: Range<usize>, len: usize) -> PackedRows<'a> {
        let groups = len.div_ceil(Q8_GROUP);
        let of_groups = rows.start * groups..rows.end * groups;
        let (values, scales) = self.kept;
        let kept = values.len() / len;
        let kept = rows.start.min(kept)..rows.end.min(kept);
        PackedRows {
            values: &self.values[of_groups.start * Q4_BYTES..of_groups.end * Q4_BYTES],
            scales: &self.scales[of_groups],
            kept: (
                &values[kept.start * len..kept.end * len],
                &scales[kept.start * groups..kept.end * groups],
            ),
            ..*self
        }
    }

    /// The rows that are kept in 8-bit integers, and those behind them as
    /// the kernels take them.
    fn split(&self, len: usize) -> (Rows<'a>, Q4Rows) {
        let kept = Rows::Q8 {
            values: self.kept.0,
            scales: self.kept.1,
            rotated: self.rotated,
        };
        let rest = self.part(self.kept.0.len() / len..self.count(len), len);
        assert!(rest.values.len() >= rest.scales.len() * Q4_BYTES);
        assert!(rest.center.is_empty() || rest.center.len() >= len);
        let raw = Q4Rows {
            values: rest.values.as_ptr(),
            scales: rest.scales.as_ptr(),
            center: match rest.center.is_empty() {
                true => std::ptr::null(),
                false => rest.center.as_ptr(),
            },
            n: rest.count(len),
            rotation: rotation(len, self.rotated),
        };
        (kept, raw)
    }
}

impl<'a> Rows<'a> {
    /// Rows of `len` 8-bit integers as the kernels take them.
    fn q8(values: &'a [i8], scales: &'a [f32], len: usize, rotated: bool) -> Q8Rows {
        let n = values.len() / len;
        assert!(scales.len() >= n * len.div_ceil(Q8_GROUP));
        Q8Rows {
            values: values.as_ptr(),
            scales: scales.as_ptr(),
            n,
            rotation: rotation(len, rotated),
        }
    }
}

impl<'a> Rows<'a> {
    /// Some of the rows, which have `len` elements each.
    pub fn part(&self, rows: Range<usize>, len: usize) -> Rows<'a> {
        let range = rows.start * len..rows.end * len;
        match *self {
            Rows::F32(values) => Rows::F32(&values[range]),
            Rows::F16(values) => Rows::F16(&values[range]),
            Rows::Q8 {
                values,
                scales,
                rotated,
            } => {
                let groups = len.div_ceil(Q8_GROUP);
                Rows::Q8 {
                    values: &values[range],
                    scales: &scales[rows.start * groups..rows.end * groups],
                    rotated,
                }
            }
            Rows::Q4(packed) => Rows::Q4(packed.part(rows, len)),
        }
    }

    /// Whether the rows were rotated before they were rounded.
    pub fn rotated(&self) -> bool {
        match self {
            Rows::Q8 { rotated, .. } => *rotated,
            Rows::Q4(rows) => rows.rotated,
            _ => false,
        }
    }

    /// How many rows of `len` elements there are.
    pub fn count(&self, len: usize) -> usize {
        match self {
            _ if len == 0 => 0,
            Rows::F32(rows) => rows.len() / len,
            Rows::F16(rows) => rows.len() / len,
            Rows::Q8 { values, .. } => values.len() / len,
            Rows::Q4(rows) => rows.count(len),
        }
    }
}

/// Quantizes `n` floats to 8-bit integers in groups of `group` elements.
///
/// Writes `n` values to `q`, `n / group` scales to `scale` and `wsum`, and
/// `n / 16` partial sums to `sums`.
type QuantizeFn = unsafe fn(
    x: *const f32,
    n: usize,
    group: usize,
    q: *mut i8,
    scale: *mut f32,
    sums: *mut i16,
    wsum: *mut f32,
);

impl Kernels {
    /// True for the [`exact`] kernels, which read unrounded activations.
    pub fn is_exact(&self) -> bool {
        std::ptr::eq(self, exact())
    }

    /// Dot product of two float vectors of the same length.
    #[inline]
    pub fn dot(&self, a: &[f32], b: &[f32]) -> f32 {
        let n = a.len().min(b.len());
        // SAFETY: both pointers are valid for `n` reads.
        unsafe { (self.dot)(a.as_ptr(), b.as_ptr(), n) }
    }

    /// `y += alpha * x`.
    #[inline]
    pub fn axpy(&self, alpha: f32, x: &[f32], y: &mut [f32]) {
        let n = x.len().min(y.len());
        // SAFETY: `x` is valid for `n` reads and `y` for `n` writes.
        unsafe { (self.axpy)(alpha, x.as_ptr(), y.as_mut_ptr(), n) }
    }

    /// One token's step of a row of a recurrent state: `row = row * decay +
    /// gain * x`. Returns the new `row . y`.
    #[inline]
    pub fn scan_row(&self, row: &mut [f32], x: &[f32], y: &[f32], decay: f32, gain: f32) -> f32 {
        let n = row.len().min(x.len()).min(y.len());
        // SAFETY: `row` is valid for `n` writes, `x` and `y` for `n` reads.
        unsafe { (self.scan_row)(row.as_mut_ptr(), x.as_ptr(), y.as_ptr(), decay, gain, n) }
    }

    /// Multiplies a row of a recurrent state by `decays`, element by element.
    /// Returns the new `row . x`.
    #[inline]
    pub fn decay_row(&self, row: &mut [f32], decays: &[f32], x: &[f32]) -> f32 {
        let n = row.len().min(decays.len()).min(x.len());
        // SAFETY: `row` is valid for `n` writes, `decays` and `x` for `n`
        // reads.
        unsafe { (self.decay_row)(row.as_mut_ptr(), decays.as_ptr(), x.as_ptr(), n) }
    }

    /// One element of Mamba 1's state over a block of channels, each of
    /// which decays at a rate of its own: `state = state * exp(delta *
    /// rate) + b * input`, and `sums += state * c`, where `bc` is `[b, c]`.
    /// The exponential is `scalar::exp_approx`'s, on as many lanes as there are.
    #[inline]
    pub fn selective_step(
        &self,
        state: &mut [f32],
        rates: &[f32],
        deltas: &[f32],
        inputs: &[f32],
        sums: &mut [f32],
        bc: [f32; 2],
    ) {
        let n = state.len().min(rates.len()).min(deltas.len());
        let n = n.min(inputs.len()).min(sums.len());
        // SAFETY: every slice holds `n` values or more, and the two that are
        // written are borrowed mutably, so they overlap nothing.
        unsafe {
            (self.selective_step)(
                state.as_mut_ptr(),
                rates.as_ptr(),
                deltas.as_ptr(),
                inputs.as_ptr(),
                sums.as_mut_ptr(),
                bc,
                n,
            )
        }
    }

    /// Sum of the squares of `x`.
    #[inline]
    pub fn sum_squares(&self, x: &[f32]) -> f32 {
        // SAFETY: the pointer is valid for `x.len()` reads.
        unsafe { (self.sum_squares)(x.as_ptr(), x.len()) }
    }

    /// Scores every row against every query:
    /// `scores[h * stride + j] = dot(queries[h], rows[j])`.
    ///
    /// `queries` holds `n_queries` vectors of `len` floats, `rows` holds
    /// whole rows of `len` floats, and `scores` holds `n_queries` runs
    /// `stride` apart with room for one score per row.
    #[inline]
    pub fn dot_rows(
        &self,
        queries: &[f32],
        rows: &[f32],
        len: usize,
        scores: &mut [f32],
        stride: usize,
    ) {
        let (n_queries, n) = (queries.len() / len, rows.len() / len);
        if n_queries == 0 || n == 0 {
            return;
        }
        assert!(stride >= n && scores.len() >= (n_queries - 1) * stride + n);
        // SAFETY: the assert above bounds every score index, and the other
        // two slices hold whole vectors.
        unsafe {
            (self.dot_rows)(
                queries.as_ptr(),
                n_queries,
                rows.as_ptr(),
                n,
                len,
                scores.as_mut_ptr(),
                stride,
            )
        }
    }

    /// Adds the product of a few rows of `a` and a panel to a block of `c`,
    /// the step of a matrix multiply that keeps its sums in registers:
    ///
    /// ```text
    /// c[i * c_stride + j] += sum over k of a[i * a_stride + k] * panel[k * GEMM_COLS + j]
    /// ```
    ///
    /// for the `rows` rows of `a`, at most [`GEMM_ROWS`], and the first
    /// `cols` of the panel's [`GEMM_COLS`] outputs. The panel holds the
    /// depth's steps one after another, the outputs of each side by side,
    /// so that one load serves every row. A matrix whose rows are outputs
    /// is packed that way a few rows at a time (see `media/gemm.rs`).
    #[allow(clippy::too_many_arguments)]
    #[inline]
    pub fn gemm(
        &self,
        a: &[f32],
        a_stride: usize,
        rows: usize,
        panel: &[f32],
        c: &mut [f32],
        c_stride: usize,
        cols: usize,
    ) {
        let steps = (panel, GEMM_COLS, panel.len() / GEMM_COLS);
        self.gemm_apart(a, a_stride, rows, steps, c, c_stride, cols);
    }

    /// [`gemm`](Self::gemm) with `depth` steps that lie `step` floats
    /// apart. So a matrix whose columns are the outputs is read as it is,
    /// [`GEMM_COLS`] of its columns at a time. Each step is read whole, also
    /// where fewer outputs are asked for.
    #[allow(clippy::too_many_arguments)]
    #[inline]
    pub fn gemm_apart(
        &self,
        a: &[f32],
        a_stride: usize,
        rows: usize,
        (panel, step, depth): (&[f32], usize, usize),
        c: &mut [f32],
        c_stride: usize,
        cols: usize,
    ) {
        if rows == 0 || depth == 0 {
            return;
        }
        assert!(rows <= GEMM_ROWS && (1..=GEMM_COLS).contains(&cols));
        assert!(panel.len() >= (depth - 1) * step + GEMM_COLS);
        assert!(a_stride >= depth && a.len() >= (rows - 1) * a_stride + depth);
        assert!(c_stride >= cols && c.len() >= (rows - 1) * c_stride + cols);
        // SAFETY: the asserts above bound every read of `a` and the panel,
        // and every write of `c`.
        unsafe {
            (self.gemm)(
                a.as_ptr(),
                a_stride,
                rows,
                panel.as_ptr(),
                step,
                depth,
                c.as_mut_ptr(),
                c_stride,
                cols,
            )
        }
    }

    /// Lays [`GEMM_COLS`] rows side by side, as the panels of
    /// [`gemm`](Self::gemm) hold them:
    /// `panel[k * GEMM_COLS + r] = rows[r * stride + k]`, for as many steps
    /// `k` as the panel has.
    #[inline]
    pub fn to_panel(&self, rows: &[f32], stride: usize, panel: &mut [f32]) {
        let depth = panel.len() / GEMM_COLS;
        assert!(stride >= depth && rows.len() >= (GEMM_COLS - 1) * stride + depth);
        // SAFETY: the assert above bounds every read, and the panel holds
        // `depth` steps.
        unsafe { (self.to_panel)(rows.as_ptr(), stride, depth, panel.as_mut_ptr()) }
    }

    /// Adds a weighted sum of the rows to each output:
    /// `outs[h] += sum over j of weights[h * stride + j] * rows[j]`.
    ///
    /// The shapes mirror [`dot_rows`](Self::dot_rows), with `outs` in the
    /// place of `queries` and `weights` in the place of `scores`.
    #[inline]
    pub fn mix_rows(
        &self,
        weights: &[f32],
        rows: &[f32],
        len: usize,
        outs: &mut [f32],
        stride: usize,
    ) {
        let (n_queries, n) = (outs.len() / len, rows.len() / len);
        if n_queries == 0 || n == 0 {
            return;
        }
        assert!(stride >= n && weights.len() >= (n_queries - 1) * stride + n);
        // SAFETY: as in `dot_rows`.
        unsafe {
            (self.mix_rows)(
                weights.as_ptr(),
                n_queries,
                rows.as_ptr(),
                n,
                len,
                outs.as_mut_ptr(),
                stride,
            )
        }
    }

    /// [`dot_rows`](Self::dot_rows) on rows of any precision. With rows of
    /// integers, the queries are rounded to 8-bit integers first.
    #[inline]
    pub fn dot_rows_any(
        &self,
        queries: &[f32],
        rows: Rows<'_>,
        len: usize,
        scores: &mut [f32],
        stride: usize,
    ) {
        let (n_queries, n) = (queries.len() / len, rows.count(len));
        if n_queries == 0 || n == 0 {
            return;
        }
        assert!(stride >= n && scores.len() >= (n_queries - 1) * stride + n);
        let (queries_at, out) = (queries.as_ptr(), scores.as_mut_ptr());
        match rows {
            Rows::F32(rows) => self.dot_rows(queries, rows, len, scores, stride),
            // SAFETY: as in `dot_rows`.
            Rows::F16(rows) => unsafe {
                (self.dot_rows_half)(queries_at, n_queries, rows.as_ptr(), n, len, out, stride)
            },
            Rows::Q8 {
                values,
                scales,
                rotated,
            } => {
                let rows = Rows::q8(values, scales, len, rotated);
                // SAFETY: as in `dot_rows`, and every group has its scale.
                unsafe { (self.dot_rows_q8)(queries_at, n_queries, &rows, len, out, stride) }
            }
            Rows::Q4(rows) => {
                let (kept, rest) = rows.split(len);
                self.dot_rows_any(queries, kept, len, scores, stride);
                if rest.n > 0 {
                    let behind = &mut scores[kept.count(len)..];
                    let out = behind.as_mut_ptr();
                    // SAFETY: as in `dot_rows`. `split` checked the rows.
                    unsafe { (self.dot_rows_q4)(queries_at, n_queries, &rest, len, out, stride) }
                }
            }
        }
    }

    /// [`mix_rows`](Self::mix_rows) on rows of any precision. What comes out
    /// of rows that were rotated is rotated as well, and
    /// [`rotate`](Self::rotate) turns it back.
    #[inline]
    pub fn mix_rows_any(
        &self,
        weights: &[f32],
        rows: Rows<'_>,
        len: usize,
        outs: &mut [f32],
        stride: usize,
    ) {
        let (n_queries, n) = (outs.len() / len, rows.count(len));
        if n_queries == 0 || n == 0 {
            return;
        }
        assert!(stride >= n && weights.len() >= (n_queries - 1) * stride + n);
        let (weights_at, out) = (weights.as_ptr(), outs.as_mut_ptr());
        match rows {
            Rows::F32(rows) => self.mix_rows(weights, rows, len, outs, stride),
            // SAFETY: as in `dot_rows`.
            Rows::F16(rows) => unsafe {
                (self.mix_rows_half)(weights_at, n_queries, rows.as_ptr(), n, len, out, stride)
            },
            Rows::Q8 {
                values,
                scales,
                rotated,
            } => {
                let rows = Rows::q8(values, scales, len, rotated);
                // SAFETY: as in `dot_rows`, and every group has its scale.
                unsafe { (self.mix_rows_q8)(weights_at, n_queries, &rows, len, out, stride) }
            }
            Rows::Q4(rows) => {
                let (kept, rest) = rows.split(len);
                self.mix_rows_any(weights, kept, len, outs, stride);
                if rest.n > 0 {
                    let weights = weights[kept.count(len)..].as_ptr();
                    let out = outs.as_mut_ptr();
                    // SAFETY: as in `dot_rows`. `split` checked the rows.
                    unsafe { (self.mix_rows_q4)(weights, n_queries, &rest, len, out, stride) }
                }
            }
        }
    }

    /// Rounds `x` to 16-bit floats in `out`, to nearest with ties to even.
    #[inline]
    pub fn to_half(&self, x: &[f32], out: &mut [u16]) {
        let n = x.len().min(out.len());
        // SAFETY: `x` is valid for `n` reads and `out` for `n` writes.
        unsafe { (self.to_half)(x.as_ptr(), out.as_mut_ptr(), n) }
    }

    /// Turns 16-bit floats, as [`to_half`](Self::to_half) makes them, back into
    /// 32-bit ones.
    #[inline]
    pub fn widen_half(&self, x: &[u16], out: &mut [f32]) {
        let n = x.len().min(out.len());
        // SAFETY: `x` holds the two bytes of each of `n` floats, and `out` has
        // room for as many.
        unsafe { (self.widen_f16)(x.as_ptr().cast(), out.as_mut_ptr(), n) }
    }

    /// `gate[i] = silu(gate[i]) * up[i]`, the SwiGLU gate.
    #[inline]
    pub fn silu_mul(&self, gate: &mut [f32], up: &[f32]) {
        let n = gate.len().min(up.len());
        // SAFETY: `gate` is valid for `n` writes and `up` for `n` reads.
        unsafe { (self.silu_mul)(gate.as_mut_ptr(), up.as_ptr(), n) }
    }

    /// `gate[i] = gelu(gate[i]) * up[i]`, the GeGLU gate.
    #[inline]
    pub fn gelu_mul(&self, gate: &mut [f32], up: &[f32]) {
        let n = gate.len().min(up.len());
        // SAFETY: `gate` is valid for `n` writes and `up` for `n` reads.
        unsafe { (self.gelu_mul)(gate.as_mut_ptr(), up.as_ptr(), n) }
    }

    /// `x[i] = gelu(x[i])`, with the error function rather than the tanh that
    /// [`gelu_mul`](Self::gelu_mul) takes for it. Within 2e-7 times `x`.
    #[inline]
    pub fn gelu_exact(&self, x: &mut [f32]) {
        // SAFETY: the pointer is valid for `x.len()` reads and writes.
        unsafe { (self.gelu_exact)(x.as_mut_ptr(), x.len()) }
    }

    /// Replaces `x` with its softmax.
    #[inline]
    pub fn softmax(&self, x: &mut [f32]) {
        // SAFETY: the pointer is valid for `x.len()` reads and writes.
        unsafe { (self.softmax)(x.as_mut_ptr(), x.len()) }
    }

    /// Some of the scores of a softmax that is taken in parts. Replaces them
    /// with the powers of `e` for how far each is from the highest score,
    /// which is `top` or one of theirs, and returns that score and the sum of
    /// the powers. Dividing by the sum of all parts, once those before a new
    /// highest score are scaled down to it, gives the softmax.
    #[inline]
    pub fn softmax_part(&self, x: &mut [f32], top: f32) -> (f32, f32) {
        // SAFETY: the pointer is valid for `x.len()` reads and writes.
        unsafe { (self.softmax_part)(x.as_mut_ptr(), x.len(), top) }
    }

    /// Rounds a row to 8-bit integers, with a scale for every [`Q8_GROUP`]
    /// of them.
    ///
    /// With `rotate` the row is rotated first: the Hadamard transform spreads
    /// what one element holds over many. A product of two vectors stays the
    /// same when both are rotated, and one that stands out no longer takes the
    /// bits of the others. That matters for keys: rounded as they are, those
    /// of Qwen3 0.6B changed its answers three times as much.
    pub fn to_q8(&self, values: &[f32], scales: &mut [f32], out: &mut [i8], rotate: bool) {
        // SAFETY: the function takes slices, and the backend was chosen for
        // this CPU.
        unsafe { (self.to_q8)(values, scales, out, rotation(values.len(), rotate)) }
    }

    /// Rounds a row to 4-bit integers as [`PackedRows`] has them, with a
    /// scale for every [`Q8_GROUP`]. The last group may be cut short, and has
    /// zeros behind its end.
    ///
    /// The end that reaches further from zero gets the integers below it, of
    /// which there is one more. The scale is the best of a few attempts.
    pub fn to_q4(&self, values: &[f32], scales: &mut [u16], out: &mut [u8]) {
        let groups = values.len().div_ceil(Q8_GROUP);
        assert!(scales.len() >= groups && out.len() >= groups * Q4_BYTES);
        // SAFETY: as in `to_q8`.
        unsafe { (self.to_q4)(values, scales, out) }
    }

    /// Turns queries of `len` floats as [`to_q8`](Self::to_q8) rotates rows,
    /// so that their products with such rows are those with the rows before.
    /// It also turns sums of rotated rows back into sums of the rows.
    pub fn rotate(&self, queries: &mut [f32], len: usize) {
        let block = rotation(len, true);
        if block > 1 {
            assert!(queries.len() % len == 0);
            // The rotated products are too large by the length of a block,
            // which the queries take off.
            // SAFETY: as in `to_q8`.
            unsafe { (self.hadamard)(queries, block, 1.0 / block as f32) }
        }
    }

    /// The Hadamard transform of every block of `block` elements, a power of
    /// two, divided by the root of that number. Element `i` of a block becomes
    /// the sum of its elements `j`, with a minus where `i & j` has an odd
    /// number of bits. That keeps the size of the block, and a second transform
    /// gives the values back.
    pub fn hadamard(&self, values: &mut [f32], block: usize) {
        assert!(block.is_power_of_two() && values.len() % block == 0);
        // SAFETY: as in `to_q8`.
        unsafe { (self.hadamard)(values, block, 1.0 / (block as f32).sqrt()) }
    }

    /// Writes rows of `len` elements as 32-bit floats. Those that were
    /// rotated stay so, and meet queries that [`rotate`](Self::rotate)
    /// turned.
    pub fn widen_rows(&self, rows: Rows<'_>, len: usize, out: &mut [f32]) {
        assert!(len > 0);
        let n = rows.count(len) * len;
        assert!(out.len() >= n);
        match rows {
            Rows::F32(rows) => out[..n].copy_from_slice(rows),
            Rows::F16(rows) => self.widen_half(rows, &mut out[..n]),
            Rows::Q8 {
                values,
                scales,
                rotated,
            } => {
                let rows = Rows::q8(values, scales, len, rotated);
                // SAFETY: `Rows::q8` checked the scales, and `out` has room
                // for all of the elements.
                unsafe { (self.widen_rows_q8)(&rows, len, out.as_mut_ptr()) }
            }
            Rows::Q4(rows) => {
                let (kept, rest) = rows.split(len);
                self.widen_rows(kept, len, out);
                let out = out[kept.count(len) * len..].as_mut_ptr();
                // SAFETY: `split` checked the rows, and `out` has room for
                // all of the elements.
                unsafe { (self.widen_rows_q4)(&rest, len, out) }
            }
        }
    }

    /// Quantizes `x` in groups of `group` elements. See [`ActRef`].
    ///
    /// `x.len()` must be a multiple of `group`, and `group` of 16.
    #[inline]
    pub fn quantize(
        &self,
        x: &[f32],
        group: usize,
        q: &mut [i8],
        scale: &mut [f32],
        sums: &mut [i16],
        wsum: &mut [f32],
    ) {
        let n = x.len();
        assert!(
            group % 16 == 0 && n % group == 0,
            "activation length must divide into groups"
        );
        assert!(
            q.len() >= n
                && scale.len() >= n / group
                && sums.len() >= n / 16
                && wsum.len() >= n / group
        );
        // SAFETY: the asserts above guarantee every buffer is large enough.
        unsafe {
            (self.quantize)(
                x.as_ptr(),
                n,
                group,
                q.as_mut_ptr(),
                scale.as_mut_ptr(),
                sums.as_mut_ptr(),
                wsum.as_mut_ptr(),
            )
        }
    }

    /// How many rows a tile for this backend holds. Zero when the backend
    /// should not be given tiles.
    pub fn tile_rows(&self) -> usize {
        self.tile_rows
    }

    /// True when this backend's tiles are signed, filled as
    /// [`Tile::fill_signed`] fills them. Otherwise as [`Tile::fill`] does.
    pub fn signed_tiles(&self) -> bool {
        self.signed_tiles
    }

    /// The columns this backend's tiles take at a time, 4 or 1. Those of 1
    /// are filled as [`Tile::fill_columns`] fills them.
    pub fn tile_run(&self) -> usize {
        self.tile_run
    }

    /// The kernel for tiles of decoded rows.
    pub fn tile_dot(&self) -> TileDot {
        self.tile_dot
    }

    /// The kernel for a tile and four vectors at once, when this backend
    /// has one.
    pub fn tile_dot4(&self) -> Option<TileDot4> {
        self.tile_dot4
    }

    /// Fills `tile` with the rows stored in `data`, `row_bytes` apart, for
    /// this backend's tile kernel. `data` holds at most
    /// [`tile_rows`](Self::tile_rows) whole rows of type `ty`.
    pub fn fill_tile(&self, tile: &mut Tile, ty: TensorType, data: &[u8], row_bytes: usize) {
        assert!(self.tile_rows > 0 && ty.row_bytes(1).is_none());
        assert!(data.len() % row_bytes == 0 && data.len() / row_bytes <= self.tile_rows);
        assert!(row_bytes % ty.block_bytes() == 0);
        // SAFETY: the asserts above are the contract of the fill: whole
        // rows of whole blocks, and no more of them than a tile holds.
        unsafe { (self.tile_fill)(tile, ty, self.tile_rows, data, row_bytes) }
    }

    /// The row kernel for a tensor type.
    pub fn row_dot(&self, ty: TensorType) -> RowDot {
        match ty {
            TensorType::F32 => RowDot::Float(self.mul_f32),
            TensorType::F16 => RowDot::Float(self.mul_f16),
            TensorType::BF16 => RowDot::Float(self.mul_bf16),
            TensorType::F8E4M3 => RowDot::Float(self.mul_f8),
            _ => RowDot::Quant((self.row_quant)(ty)),
        }
    }

    /// The rows of floats to give the kernel of [`row_dot`](Self::row_dot)
    /// at a time for a lone vector: as many as it reads side by side.
    pub fn lone_rows(&self) -> usize {
        self.lone_rows
    }

    /// How to reduce one row of type `ty` against four vectors at once, if
    /// the backend has a kernel for that.
    pub fn row_dot4(&self, ty: TensorType) -> Option<DotQuant4> {
        (self.row_quant4)(ty)
    }

    /// Turns `bytes`, a row of floats of any size, into 32-bit ones.
    pub fn widen(&self, ty: TensorType, bytes: &[u8], out: &mut [f32]) {
        let widen = match ty {
            TensorType::F16 => self.widen_f16,
            TensorType::BF16 => self.widen_bf16,
            TensorType::F8E4M3 => self.widen_f8,
            _ => {
                assert_eq!(ty, TensorType::F32, "only floats can be widened");
                assert_eq!(bytes.len(), out.len() * 4);
                for (value, raw) in out.iter_mut().zip(bytes.chunks_exact(4)) {
                    *value = f32::from_le_bytes([raw[0], raw[1], raw[2], raw[3]]);
                }
                return;
            }
        };
        assert_eq!(bytes.len(), out.len() * ty.block_bytes());
        // SAFETY: `bytes` holds a float of type `ty` for each of `out`.
        unsafe { widen(bytes.as_ptr(), out.as_mut_ptr(), out.len()) }
    }

    /// Turns `bytes`, a part of a row of type `ty` of whole blocks, into
    /// 32-bit floats, as [`dequantize_row`] does. The formats that encoders
    /// of images and sounds come in take the backend's instructions.
    pub fn floats(&self, ty: TensorType, bytes: &[u8], out: &mut [f32]) {
        match ty {
            TensorType::F32 | TensorType::F16 | TensorType::BF16 | TensorType::F8E4M3 => {
                self.widen(ty, bytes, out)
            }
            TensorType::Q8_0 => {
                let (len, size) = (ty.block_len(), ty.block_bytes());
                assert!(out.len() % len == 0 && bytes.len() == out.len() / len * size);
                // SAFETY: `bytes` holds the blocks of all elements of `out`.
                unsafe { (self.widen_q8)(bytes.as_ptr(), out.as_mut_ptr(), out.len()) }
            }
            _ => dequantize_row(ty, bytes, out),
        }
    }

    /// Adds the products of `x` with rows of floats of type `ty` to `out`.
    /// `bytes` starts at the first row, and holds one for every output.
    pub fn mul_floats(&self, ty: TensorType, bytes: &[u8], x: &[f32], out: &mut [f32]) {
        let RowDot::Float(multiply) = self.row_dot(ty) else {
            panic!("{} is not a type of floats", ty.name());
        };
        let stride = ty.row_bytes(x.len()).expect("floats of any width");
        assert!(bytes.len() >= out.len() * stride);
        let rows = FloatRows {
            data: bytes.as_ptr(),
            stride,
            count: out.len(),
        };
        let vector = Vectors {
            data: x.as_ptr(),
            stride: x.len(),
            count: 1,
        };
        // SAFETY: the rows lie in `bytes`, and each has as many elements as
        // `x`.
        unsafe { multiply(rows, vector, x.len(), out.as_mut_ptr(), out.len()) }
    }
}

/// Asks the memory system to start loading `bytes` into the second-level
/// cache, one request per cache line, so that a later read finds them
/// there. A hint: it changes no result, and does nothing on a machine
/// without kernels here.
///
/// The batched multiply reads the rows of each tile once, four rows at a
/// time. Asking for the next tile while the current one is in use hides the
/// wait for memory, which the hardware prefetcher, following one stream
/// best, does not.
pub fn prefetch(bytes: &[u8]) {
    for line in bytes.chunks(64) {
        let address = line.as_ptr();
        // SAFETY: a prefetch reads nothing the program can see and cannot
        // fault. The address is inside `bytes` anyway.
        #[cfg(target_arch = "aarch64")]
        unsafe {
            std::arch::asm!(
                "prfm pldl2keep, [{address}]",
                address = in(reg) address,
                options(nostack, preserves_flags, readonly)
            );
        }
        #[cfg(target_arch = "x86_64")]
        unsafe {
            use std::arch::x86_64::{_MM_HINT_T1, _mm_prefetch};
            _mm_prefetch::<_MM_HINT_T1>(address as *const i8);
        }
        // An instruction that does nothing on a CPU that does not know it.
        #[cfg(target_arch = "riscv64")]
        unsafe {
            std::arch::asm!(
                ".option push",
                ".option arch, +zicbop",
                "prefetch.r 0({address})",
                ".option pop",
                address = in(reg) address,
                options(nostack, preserves_flags, readonly)
            );
        }
        #[cfg(not(any(
            target_arch = "aarch64",
            target_arch = "riscv64",
            target_arch = "x86_64"
        )))]
        let _ = address;
    }
}

/// The portable kernels. Always available.
pub fn scalar() -> &'static Kernels {
    &scalar::KERNELS
}

/// Reference kernels that multiply without rounding the activations.
///
/// They are many times slower than the others. Use them to measure what the
/// 8-bit activation rounding of the fast kernels costs in accuracy.
pub fn exact() -> &'static Kernels {
    &scalar::EXACT
}

/// The fastest kernels this CPU supports.
///
/// The environment variable `SMALLM_KERNELS` overrides the choice with
/// `scalar` or `exact`, which is useful when comparing results.
pub fn best() -> &'static Kernels {
    static BEST: OnceLock<&'static Kernels> = OnceLock::new();
    BEST.get_or_init(|| match std::env::var("SMALLM_KERNELS").as_deref() {
        Ok("scalar") => scalar(),
        Ok("exact") => exact(),
        _ => detect(),
    })
}

/// Every backend this CPU can run, the fastest last. Used by the tests to
/// check each one against the scalar reference.
pub fn available() -> Vec<&'static Kernels> {
    // Targets without a SIMD backend add nothing to the list.
    #[cfg_attr(
        not(any(
            target_arch = "aarch64",
            target_arch = "riscv64",
            target_arch = "x86_64"
        )),
        allow(unused_mut)
    )]
    let mut list = vec![scalar()];
    #[cfg(target_arch = "aarch64")]
    {
        list.push(&arm::KERNELS);
        if std::arch::is_aarch64_feature_detected!("dotprod") {
            list.push(&arm::KERNELS_DOTPROD);
        }
    }
    #[cfg(target_arch = "riscv64")]
    list.extend(riscv::kernels());
    #[cfg(target_arch = "x86_64")]
    {
        if x86::supported() {
            list.push(&x86::KERNELS);
            if x86::has_avx512_vnni() {
                list.push(&x86::KERNELS_AVX512);
            }
            if x86::has_vnni() {
                list.push(&x86::KERNELS_VNNI);
            }
        }
    }
    list
}

/// Picks the best backend for the running CPU.
fn detect() -> &'static Kernels {
    available().last().copied().unwrap_or_else(scalar)
}

#[cfg(test)]
mod tests;
