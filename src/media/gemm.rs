//! Many rows times a matrix, as the encoders of images and sounds
//! multiply: the thousands of patches of an image at once.
//!
//! The engine's multiply takes the dot product of a weight row with each
//! row of a batch, which suits the tens of tokens of a prompt. Thousands of
//! rows do better as a matrix multiply that keeps its sums in registers
//! ([`Kernels::gemm`]): the matrix is cut into panels of [`GEMM_COLS`] of
//! its rows, each packed a block of inputs at a time so that one step of
//! the depth holds a float for each output, and each step's floats serve
//! [`GEMM_ROWS`] rows of `x` at once.
//!
//! Quantized weights turn into floats as they are packed, so the rows of
//! `x` meet every matrix as floats. The engine's multiply rounds the rows
//! to 8 bits for quantized weights, as llama.cpp does, which is fast but
//! leaves rows of most encoders far from what floats give.
//!
//! A unit of work is some blocks of rows of `x` and a block of panels. Its
//! packed panels stay in the first-level cache while every row of a block
//! meets them, and the rows stay in the second-level cache while every
//! panel meets them. Packing costs a unit about as much as a dozen rows, so
//! where there are many rows a unit takes several blocks of them.
//!
//! [`Kernels::gemm`]: crate::kernels::Kernels::gemm

use std::cell::RefCell;

use super::{Projector, SharedOut};
use crate::gguf::Mapping;
use crate::kernels::{GEMM_COLS, GEMM_ROWS, Kernels};
use crate::model::Linear;
use crate::tensor::{Family, TensorType};

/// Inputs packed at a time. A panel of them is 16 KiB.
const DEPTH: usize = 256;

/// Rows of `x` in a block: 192 rows of a block of inputs are 192 KiB.
const ROWS: usize = 32 * GEMM_ROWS;

/// The most blocks of rows in a unit. With four, packing is a fiftieth of
/// the work.
const ROW_BLOCKS: usize = 4;

/// The most panels in a unit: 64 outputs.
const PANELS: usize = 4;

/// The units there should be for each thread, so that none waits long for
/// the last ones.
const UNITS: usize = 4;

/// What a thread keeps between its units.
#[derive(Default)]
struct Scratch {
    /// The unit's panels, a block of inputs of each.
    packed: Vec<f32>,
    /// The unit's outputs, a row of whole panels for each of its rows of
    /// `x`.
    sums: Vec<f32>,
    /// The rows of the matrix that a panel is made of, as floats: a block of
    /// inputs of each.
    rows: Vec<f32>,
}

thread_local! {
    /// Kept from one multiply to the next, as an encoder has hundreds.
    static SCRATCH: RefCell<Scratch> = RefCell::default();
}

/// How the work of `n` rows and `outputs` outputs is cut: the rows and the
/// panels of a unit.
fn unit_of(n: usize, outputs: usize, threads: usize) -> (usize, usize) {
    let wanted = UNITS * threads;
    let (row_blocks, panels) = (n.div_ceil(ROWS), outputs.div_ceil(GEMM_COLS));
    let across = (panels * row_blocks / wanted).clamp(1, PANELS);
    let units = row_blocks * panels.div_ceil(across);
    let down = (units / wanted).clamp(1, ROW_BLOCKS);
    (down * ROWS, across)
}

/// Whether a matrix of this type holds floats, which the engine's multiply
/// keeps as floats too: a few rows meet it faster there.
pub(crate) fn takes(ty: TensorType) -> bool {
    ty.family() == Family::Float
}

/// Whether [`multiply`] can read a matrix of this type: one whose blocks
/// fit whole in a block of packed inputs, which every format's do (blocks
/// of 32, 64, 128 or 256).
pub(crate) fn reads(ty: TensorType) -> bool {
    DEPTH % ty.block_len() == 0
}

/// Multiplies the rows of `x`, `cols` wide, by `linear`, a matrix of any
/// format in `map`, into `out`: a row of `linear.rows` outputs for each row
/// of `x`, with the bias added where there is one.
pub(crate) fn multiply(
    projector: &Projector,
    map: &Mapping,
    x: &[f32],
    cols: usize,
    linear: &Linear,
    out: &mut [f32],
) {
    let (n, outputs, matrix) = (x.len() / cols, linear.rows, &linear.matrix);
    assert!(reads(matrix.ty) && matrix.cols == cols && out.len() == n * outputs);
    let pool = projector.pool();
    let (unit_rows, panels) = unit_of(n, outputs, pool.threads());
    let block = panels * GEMM_COLS;
    let (row_parts, col_parts) = (n.div_ceil(unit_rows), outputs.div_ceil(block));
    let kernels = projector.kernels();
    let first = matrix.offset + linear.first_row * matrix.row_bytes;
    map.wait_for(first..first + outputs * matrix.row_bytes);
    let bytes = map.as_slice();
    let out_at = SharedOut(out.as_mut_ptr());
    pool.run(row_parts * col_parts, &|unit| {
        SCRATCH.with_borrow_mut(|scratch| {
            let Scratch { packed, sums, rows } = scratch;
            // The unit's rows of `x`, and its outputs.
            let first = (unit / col_parts) * unit_rows;
            let taken = first..(first + unit_rows).min(n);
            let start = (unit % col_parts) * block;
            let count = block.min(outputs - start);
            packed.resize(PANELS * DEPTH * GEMM_COLS, 0.0);
            // The sums start from the bias, or from nothing.
            sums.clear();
            for _ in taken.clone() {
                match &linear.bias {
                    Some(bias) => sums.extend_from_slice(&bias[start..start + count]),
                    None => sums.extend(std::iter::repeat_n(0.0, count)),
                }
                sums.extend(std::iter::repeat_n(0.0, block - count));
            }
            for from in (0..cols).step_by(DEPTH) {
                let depth = DEPTH.min(cols - from);
                let size = depth * GEMM_COLS;
                for (index, panel) in packed.chunks_mut(size).enumerate() {
                    let output = index * GEMM_COLS;
                    if output >= count {
                        break;
                    }
                    let lanes = GEMM_COLS.min(count - output);
                    let first = linear.first_row + start + output;
                    pack(
                        kernels,
                        bytes,
                        linear,
                        first..first + lanes,
                        from,
                        rows,
                        panel,
                    );
                }
                // A block of rows meets every panel before the next does.
                for block_first in taken.clone().step_by(ROWS) {
                    let block_end = (block_first + ROWS).min(taken.end);
                    for (index, panel) in packed.chunks(size).enumerate() {
                        let output = index * GEMM_COLS;
                        if output >= count {
                            break;
                        }
                        let width = GEMM_COLS.min(count - output);
                        for group in (block_first..block_end).step_by(GEMM_ROWS) {
                            let size = GEMM_ROWS.min(block_end - group);
                            let last = (group + size - 1) * cols + from + depth;
                            let a = &x[group * cols + from..last];
                            let at = (group - first) * block + output;
                            let c = &mut sums[at..at + (size - 1) * block + width];
                            kernels.gemm(a, cols, size, panel, c, block, width);
                        }
                    }
                }
            }
            for (index, r) in taken.enumerate() {
                // SAFETY: each unit writes the outputs of its own rows and
                // its own block of them, which no other unit writes.
                let target = unsafe { out_at.slice(r * outputs + start, count) };
                target.copy_from_slice(&sums[index * block..index * block + count]);
            }
        });
    });
}

/// Packs inputs of a few rows of a matrix, `from` on, as many as `panel` has
/// steps for: each row is a lane of the panel, and lanes without a row are
/// zeros. `rows` holds the rows as floats in between.
fn pack(
    kernels: &Kernels,
    bytes: &[u8],
    linear: &Linear,
    taken: std::ops::Range<usize>,
    from: usize,
    rows: &mut Vec<f32>,
    panel: &mut [f32],
) {
    let matrix = &linear.matrix;
    let depth = panel.len() / GEMM_COLS;
    // Where the inputs from a place on start in a row, in bytes: a block of
    // packed inputs is whole blocks of the format.
    let bytes_of = |inputs: usize| matrix.ty.row_bytes(inputs).expect("whole blocks");
    let (skipped, len) = (bytes_of(from), bytes_of(depth));
    rows.resize(GEMM_COLS * DEPTH, 0.0);
    for lane in 0..GEMM_COLS {
        let row = &mut rows[lane * DEPTH..][..depth];
        match taken.start + lane {
            index if index < taken.end => {
                let at = matrix.offset + index * matrix.row_bytes + skipped;
                kernels.floats(matrix.ty, &bytes[at..at + len], row);
            }
            _ => row.fill(0.0),
        }
    }
    kernels.to_panel(rows, DEPTH, panel);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::Matrix;
    use crate::tensor::f16::f32_to_f16;

    #[test]
    fn work_is_cut_into_units() {
        // Few rows leave a panel to a unit, and many pack once for several
        // blocks of them.
        assert_eq!(unit_of(143, 896, 8), (ROWS, 1));
        assert_eq!(unit_of(550, 896, 8), (ROWS, 4));
        assert_eq!(unit_of(1025, 1024, 8), (3 * ROWS, 4));
        assert_eq!(unit_of(50_000, 1024, 8), (4 * ROWS, 4));
        assert_eq!(unit_of(1, 1, 1), (ROWS, 1));
    }

    #[test]
    fn many_rows_times_a_matrix_of_floats() {
        let projector = super::super::projector::tests::tiny();
        // Shapes with partial blocks of rows, inputs and outputs, and one
        // with several blocks of rows in a unit.
        let shapes = [
            (1, 3, 5),
            (7, 300, 70),
            (200, 33, 17),
            (13, 512, 64),
            (1700, 5, 33),
        ];
        for (n, cols, outputs) in shapes {
            let value = |i: usize| ((i * 37 % 101) as f32 - 50.0) / 64.0;
            let weights: Vec<f32> = (0..outputs * cols).map(value).collect();
            let x: Vec<f32> = (0..n * cols).map(|i| value(i * 3 + 1)).collect();
            let bias: Vec<f32> = (0..outputs).map(|i| i as f32 * 0.5).collect();
            let half: Vec<u8> = weights
                .iter()
                .flat_map(|&w| f32_to_f16(w).to_le_bytes())
                .collect();
            for (ty, bytes) in [
                (
                    TensorType::F32,
                    weights.iter().flat_map(|w| w.to_le_bytes()).collect(),
                ),
                (TensorType::F16, half),
            ] {
                let row_bytes = ty.row_bytes(cols).unwrap();
                // The map's rows are a row of zeros and the matrix's, which
                // starts a row in.
                let linear = Linear {
                    matrix: Matrix {
                        ty,
                        rows: outputs + 1,
                        cols,
                        offset: 0,
                        row_bytes,
                        scales: None,
                        fold: None,
                    },
                    first_row: 1,
                    rows: outputs,
                    bias: Some(bias.clone()),
                };
                let mut padded = vec![0u8; row_bytes];
                padded.extend(bytes);
                let map = Mapping::from_vec(padded);
                let mut out = vec![0.0; n * outputs];
                multiply(&projector, &map, &x, cols, &linear, &mut out);
                let half = ty == TensorType::F16;
                for r in 0..n {
                    for o in 0..outputs {
                        let weight = |i: usize| match half {
                            true => {
                                crate::tensor::f16::f16_to_f32(f32_to_f16(weights[o * cols + i]))
                            }
                            false => weights[o * cols + i],
                        };
                        let sum: f64 = (0..cols)
                            .map(|i| f64::from(x[r * cols + i]) * f64::from(weight(i)))
                            .sum();
                        let expected = sum + f64::from(bias[o]);
                        let got = f64::from(out[r * outputs + o]);
                        assert!(
                            (got - expected).abs() < 1e-3 * (1.0 + expected.abs()),
                            "{ty:?} {n} {cols} {outputs}: {got} {expected}"
                        );
                    }
                }
            }
        }
    }
}
