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
//! A unit of work is a block of rows of `x` and a block of panels. Its
//! packed panels stay in the first-level cache while every row of the block
//! meets them, and the rows stay in the second-level cache while every
//! panel meets them.
//!
//! [`Kernels::gemm`]: crate::kernels::Kernels::gemm

use std::sync::Mutex;

use super::{Projector, SharedOut};
use crate::gguf::Mapping;
use crate::kernels::{GEMM_COLS, GEMM_ROWS};
use crate::model::Linear;
use crate::tensor::TensorType;
use crate::tensor::quant::dequantize_row;

/// Inputs packed at a time. A panel of them is 16 KiB.
const DEPTH: usize = 256;

/// Rows of `x` in a unit: 192 rows of a block of inputs are 192 KiB.
const ROWS: usize = 32 * GEMM_ROWS;

/// Panels in a unit: 64 outputs.
const PANELS: usize = 4;

/// What a thread keeps between its units.
#[derive(Default)]
struct Scratch {
    /// The unit's panels, a block of inputs of each.
    packed: Vec<f32>,
    /// The unit's outputs, a row of `PANELS * GEMM_COLS` for each of its
    /// rows of `x`.
    sums: Vec<f32>,
    /// A block of inputs of a row of the matrix, as floats.
    row: Vec<f32>,
}

/// Whether a matrix of this type holds floats of 32 or 16 bits, which the
/// engine's multiply keeps as floats too: a few rows meet it faster there.
pub(crate) fn takes(ty: TensorType) -> bool {
    matches!(ty, TensorType::F32 | TensorType::F16 | TensorType::BF16)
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
    // Where the inputs from a place on start in a row, in bytes: a block of
    // packed inputs is whole blocks of the format.
    let bytes_of = |inputs: usize| matrix.ty.row_bytes(inputs).expect("whole blocks");
    let block = PANELS * GEMM_COLS;
    let (row_blocks, col_blocks) = (n.div_ceil(ROWS), outputs.div_ceil(block));
    let kernels = projector.kernels();
    let bytes = map.as_slice();
    let out_at = SharedOut(out.as_mut_ptr());
    let slots: Vec<Mutex<Scratch>> = (0..projector.pool().threads())
        .map(|_| Mutex::default())
        .collect();
    projector
        .pool()
        .run_slotted(row_blocks * col_blocks, &|unit, slot| {
            let mut scratch = slots[slot].lock().unwrap_or_else(|p| p.into_inner());
            let Scratch { packed, sums, row } = &mut *scratch;
            packed.resize(PANELS * DEPTH * GEMM_COLS, 0.0);
            row.resize(DEPTH, 0.0);
            // The block of rows, and the block of outputs.
            let first = (unit / col_blocks) * ROWS;
            let rows = first..(first + ROWS).min(n);
            let start = (unit % col_blocks) * block;
            let count = block.min(outputs - start);
            let panels = count.div_ceil(GEMM_COLS);
            // The sums start from the bias, or from nothing.
            sums.clear();
            for _ in rows.clone() {
                match &linear.bias {
                    Some(bias) => sums.extend_from_slice(&bias[start..start + count]),
                    None => sums.extend(std::iter::repeat_n(0.0, count)),
                }
                sums.extend(std::iter::repeat_n(0.0, block - count));
            }
            for from in (0..cols).step_by(DEPTH) {
                let depth = DEPTH.min(cols - from);
                // Each output's inputs `from..from + depth`, a lane of its
                // panel, zero for the lanes past the matrix.
                for output in 0..panels * GEMM_COLS {
                    let values = &mut row[..depth];
                    if output < count {
                        let index = linear.first_row + start + output;
                        let at = matrix.offset + index * matrix.row_bytes + bytes_of(from);
                        dequantize_row(matrix.ty, &bytes[at..at + bytes_of(depth)], values);
                    } else {
                        values.fill(0.0);
                    }
                    let (panel, lane) = (output / GEMM_COLS, output % GEMM_COLS);
                    let packed = &mut packed[panel * DEPTH * GEMM_COLS..];
                    for (k, &value) in values.iter().enumerate() {
                        packed[k * GEMM_COLS + lane] = value;
                    }
                }
                for panel in 0..panels {
                    let at = panel * DEPTH * GEMM_COLS;
                    let steps = &packed[at..at + depth * GEMM_COLS];
                    let width = GEMM_COLS.min(count - panel * GEMM_COLS);
                    for group in rows.clone().step_by(GEMM_ROWS) {
                        let size = GEMM_ROWS.min(rows.end - group);
                        let a = &x[group * cols + from..(group + size - 1) * cols + from + depth];
                        let at = (group - first) * block + panel * GEMM_COLS;
                        let c = &mut sums[at..at + (size - 1) * block + width];
                        kernels.gemm(a, cols, size, steps, c, block, width);
                    }
                }
            }
            for (index, r) in rows.enumerate() {
                // SAFETY: each unit writes the outputs of its own block of
                // rows and outputs, which no other unit writes.
                let target = unsafe { out_at.slice(r * outputs + start, count) };
                target.copy_from_slice(&sums[index * block..index * block + count]);
            }
        });
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::Matrix;
    use crate::tensor::f16::f32_to_f16;

    #[test]
    fn many_rows_times_a_matrix_of_floats() {
        let projector = super::super::projector::tests::tiny();
        // Shapes with partial blocks of rows, inputs and outputs.
        for (n, cols, outputs) in [(1, 3, 5), (7, 300, 70), (200, 33, 17), (13, 512, 64)] {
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
