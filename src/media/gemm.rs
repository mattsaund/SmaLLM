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
//! leaves rows of most encoders far from what floats give. Where bytes are
//! multiplied faster than floats, a matrix in `Q8_0` stays as it is, and
//! the rows get whole numbers of 16 bits ([`GemmQ8`]). That is as good as
//! floats next to what `Q8_0` has rounded.
//!
//! A unit of work is some blocks of rows of `x` and a block of panels. Its
//! packed panels stay in the first-level cache while every row of a block
//! meets them, and the rows stay in the second-level cache while every
//! panel meets them. Packing costs a unit about as much as a dozen rows, so
//! where there are many rows a unit takes several blocks of them.
//!
//! [`Kernels::gemm`]: crate::kernels::Kernels::gemm

use std::cell::RefCell;
use std::ops::Range;

use super::{Projector, SharedOut};
use crate::gguf::Mapping;
use crate::kernels::gemm_q8::{BLOCK, BLOCK_BYTES, GROUP, GemmQ8, Q8Block, SPLIT_ROWS};
use crate::kernels::{GEMM_COLS, GEMM_ROWS, Kernels};
use crate::model::Linear;
use crate::tensor::{Family, TensorType};

/// Inputs packed at a time. A panel of them is 16 KiB.
const DEPTH: usize = 256;

/// Rows of `x` in a block: 192 rows of a block of inputs are 192 KiB.
const ROWS: usize = 32 * GEMM_ROWS;

/// The most blocks of rows and the most panels in a unit. With four of the
/// former, packing is a fiftieth of the work, and four panels are 64
/// outputs.
const LARGEST_UNIT: (usize, usize) = (4, 4);

/// The same for whole numbers. Packing takes little there, but the rows of
/// `x` are made ready for each unit, so it should have many outputs.
const LARGEST_UNIT_Q8: (usize, usize) = (1, 16);

/// What a panel has where a matrix has no more rows.
const NO_ROW: [u8; DEPTH / BLOCK * BLOCK_BYTES] = [0; DEPTH / BLOCK * BLOCK_BYTES];

/// The units there should be for each thread, so that none waits long for
/// the last ones.
const UNITS: usize = 4;

/// What a thread keeps between its units.
#[derive(Default)]
struct Scratch {
    /// The unit's outputs, a row of whole panels for each of its rows of
    /// `x`.
    sums: Vec<f32>,
    /// The unit's panels, a block of inputs of each.
    packed: Vec<f32>,
    /// The rows of the matrix that a panel is made of, as floats: a block of
    /// inputs of each.
    rows: Vec<f32>,
    /// The panels of a matrix in `Q8_0`.
    blocks: Vec<Q8Block>,
    /// A block of inputs of the rows of `x` as whole numbers, and the step
    /// of each.
    split: Vec<i8>,
    steps: Vec<f32>,
}

thread_local! {
    /// Kept from one multiply to the next, as an encoder has hundreds.
    static SCRATCH: RefCell<Scratch> = RefCell::default();
}

/// How the work of `n` rows and `outputs` outputs is cut: the rows and the
/// panels of a unit, which is no larger than `largest`.
fn unit_of(n: usize, outputs: usize, threads: usize, largest: (usize, usize)) -> (usize, usize) {
    let wanted = UNITS * threads;
    let (row_blocks, panels) = (n.div_ceil(ROWS), outputs.div_ceil(GEMM_COLS));
    let across = (panels * row_blocks / wanted).clamp(1, largest.1);
    let units = row_blocks * panels.div_ceil(across);
    let down = (units / wanted).clamp(1, largest.0);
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
    let (pool, kernels) = (projector.pool(), projector.kernels());
    let whole = kernels.gemm_q8.filter(|_| matrix.ty == TensorType::Q8_0);
    let largest = match whole {
        Some(_) => LARGEST_UNIT_Q8,
        None => LARGEST_UNIT,
    };
    let (unit_rows, panels) = unit_of(n, outputs, pool.threads(), largest);
    let block = panels * GEMM_COLS;
    let (row_parts, col_parts) = (n.div_ceil(unit_rows), outputs.div_ceil(block));
    let first = matrix.offset + linear.first_row * matrix.row_bytes;
    map.wait_for(first..first + outputs * matrix.row_bytes);
    let work = Work {
        kernels,
        bytes: map.as_slice(),
        linear,
        x,
        cols,
        block,
    };
    let out_at = SharedOut(out.as_mut_ptr());
    pool.run(row_parts * col_parts, &|unit| {
        SCRATCH.with_borrow_mut(|scratch| {
            // The unit's rows of `x`, and its outputs.
            let first = (unit / col_parts) * unit_rows;
            let taken = first..(first + unit_rows).min(n);
            let start = (unit % col_parts) * block;
            let count = block.min(outputs - start);
            // The sums start from the bias, or from nothing.
            let sums = &mut scratch.sums;
            sums.clear();
            for _ in taken.clone() {
                match &linear.bias {
                    Some(bias) => sums.extend_from_slice(&bias[start..start + count]),
                    None => sums.extend(std::iter::repeat_n(0.0, count)),
                }
                sums.extend(std::iter::repeat_n(0.0, block - count));
            }
            let made = start..start + count;
            match whole {
                Some(gemm) => work.add_whole(gemm, taken.clone(), made, scratch),
                None => work.add_floats(taken.clone(), made, scratch),
            }
            for (index, r) in taken.enumerate() {
                // SAFETY: each unit writes the outputs of its own rows and
                // its own block of them, which no other unit writes.
                let target = unsafe { out_at.slice(r * outputs + start, count) };
                let row = &scratch.sums[index * block..];
                target.copy_from_slice(&row[..count]);
            }
        });
    });
}

/// How far a product may be from that of floats, for a row `x` of up to [`DEPTH`]
/// inputs and a row of a matrix in `Q8_0` with these weights: half a step for
/// each input, where the inputs get whole numbers.
#[cfg(test)]
pub(crate) fn rounding(projector: &Projector, x: &[f32], weights: &[f32]) -> f32 {
    if projector.kernels().gemm_q8.is_none() {
        return 0.0;
    }
    let largest = x.iter().fold(0.0f32, |largest, x| largest.max(x.abs()));
    let weights: f32 = weights.iter().map(|weight| weight.abs()).sum();
    largest / crate::kernels::gemm_q8::LARGEST / 2.0 * weights
}

/// What every unit of a product works with.
struct Work<'a> {
    kernels: &'a Kernels,
    /// The file with the matrix.
    bytes: &'a [u8],
    linear: &'a Linear,
    x: &'a [f32],
    cols: usize,
    /// The outputs in a row of [`Scratch::sums`].
    block: usize,
}

impl Work<'_> {
    /// Adds the products for `outputs` of the rows `taken` to the sums.
    fn add_floats(&self, taken: Range<usize>, outputs: Range<usize>, scratch: &mut Scratch) {
        let (x, cols, block) = (self.x, self.cols, self.block);
        let Scratch {
            sums, packed, rows, ..
        } = scratch;
        packed.resize(LARGEST_UNIT.1 * DEPTH * GEMM_COLS, 0.0);
        for from in (0..cols).step_by(DEPTH) {
            let depth = DEPTH.min(cols - from);
            let panels = || outputs.clone().step_by(GEMM_COLS);
            let size = depth * GEMM_COLS;
            for (first, panel) in panels().zip(packed.chunks_mut(size)) {
                let last = (first + GEMM_COLS).min(outputs.end);
                self.pack(first..last, from, rows, panel);
            }
            // A block of rows meets every panel before the next does.
            for block_first in taken.clone().step_by(ROWS) {
                let block_end = (block_first + ROWS).min(taken.end);
                for (first, panel) in panels().zip(packed.chunks(size)) {
                    let width = GEMM_COLS.min(outputs.end - first);
                    for group in (block_first..block_end).step_by(GEMM_ROWS) {
                        let size = GEMM_ROWS.min(block_end - group);
                        let last = (group + size - 1) * cols + from + depth;
                        let a = &x[group * cols + from..last];
                        let at = (group - taken.start) * block + first - outputs.start;
                        let c = &mut sums[at..at + (size - 1) * block + width];
                        self.kernels.gemm(a, cols, size, panel, c, block, width);
                    }
                }
            }
        }
    }

    /// The same for a matrix in `Q8_0`, with whole numbers.
    fn add_whole(
        &self,
        gemm: GemmQ8,
        taken: Range<usize>,
        outputs: Range<usize>,
        scratch: &mut Scratch,
    ) {
        let (x, cols, block) = (self.x, self.cols, self.block);
        let Scratch {
            sums,
            blocks,
            split,
            steps,
            ..
        } = scratch;
        // The bytes of a row of `x`, two for each input.
        const WIDTH: usize = 2 * DEPTH;
        blocks.resize(LARGEST_UNIT_Q8.1 * DEPTH / BLOCK, Q8Block::EMPTY);
        split.resize(ROWS * WIDTH, 0);
        for from in (0..cols).step_by(DEPTH) {
            let depth = DEPTH.min(cols - from);
            let panels = || outputs.clone().step_by(GEMM_COLS);
            for (first, panel) in panels().zip(blocks.chunks_mut(depth / BLOCK)) {
                for group in 0..GEMM_COLS / GROUP {
                    let rows = std::array::from_fn(|at| match first + group * GROUP + at {
                        row if row < outputs.end => self.row(row, from, depth),
                        _ => &NO_ROW[..depth / BLOCK * BLOCK_BYTES],
                    });
                    gemm.pack(rows, panel, group);
                }
            }
            for block_first in taken.clone().step_by(ROWS) {
                let block_end = (block_first + ROWS).min(taken.end);
                steps.clear();
                for (row, split) in (block_first..block_end).zip(split.chunks_mut(WIDTH)) {
                    let inputs = &x[row * cols + from..][..depth];
                    steps.push(gemm.split(inputs, &mut split[..2 * depth]));
                }
                for (first, panel) in panels().zip(blocks.chunks(depth / BLOCK)) {
                    for (group, steps) in steps.chunks(SPLIT_ROWS).enumerate() {
                        let group = group * SPLIT_ROWS;
                        let row = block_first - taken.start + group;
                        let c = &mut sums[row * block + first - outputs.start..];
                        gemm.multiply(&split[group * WIDTH..], WIDTH, steps, panel, c, block);
                    }
                }
            }
        }
    }

    /// Inputs of the row `row` of the matrix as they are stored, `depth` from `from` on.
    /// A block of packed inputs is whole blocks of the format.
    fn row(&self, row: usize, from: usize, depth: usize) -> &[u8] {
        let matrix = &self.linear.matrix;
        let bytes_of = |inputs: usize| matrix.ty.row_bytes(inputs).expect("whole blocks");
        let at = matrix.offset + (self.linear.first_row + row) * matrix.row_bytes;
        &self.bytes[at + bytes_of(from)..][..bytes_of(depth)]
    }

    /// Packs inputs of a few rows of the matrix, `from` on, as many as `panel` has
    /// steps for: each row is a lane of the panel, and lanes without a row are
    /// zeros. `rows` holds the rows as floats in between.
    fn pack(&self, taken: Range<usize>, from: usize, rows: &mut Vec<f32>, panel: &mut [f32]) {
        let depth = panel.len() / GEMM_COLS;
        rows.resize(GEMM_COLS * DEPTH, 0.0);
        for (lane, to) in rows.chunks_mut(DEPTH).enumerate() {
            let to = &mut to[..depth];
            match taken.start + lane {
                row if row < taken.end => {
                    let ty = self.linear.matrix.ty;
                    self.kernels.floats(ty, self.row(row, from, depth), to);
                }
                _ => to.fill(0.0),
            }
        }
        self.kernels.to_panel(rows, DEPTH, panel);
    }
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
        assert_eq!(unit_of(143, 896, 8, LARGEST_UNIT), (ROWS, 1));
        assert_eq!(unit_of(550, 896, 8, LARGEST_UNIT), (ROWS, 4));
        assert_eq!(unit_of(1025, 1024, 8, LARGEST_UNIT), (3 * ROWS, 4));
        assert_eq!(unit_of(50_000, 1024, 8, LARGEST_UNIT), (4 * ROWS, 4));
        assert_eq!(unit_of(1, 1, 1, LARGEST_UNIT), (ROWS, 1));
        assert_eq!(unit_of(2520, 1152, 4, LARGEST_UNIT_Q8), (ROWS, 16));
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
