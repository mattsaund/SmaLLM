//! What goes into the weight matrices of a model, added up while it reads.
//!
//! An importance matrix is made of this (`quantize/measure.rs`). It is only gathered
//! when somebody has asked for it, and only for what the CPU computes.

use std::collections::HashMap;

use super::matmul::Target;

/// The sums over the rows that one matrix was multiplied with.
#[derive(Clone, Debug, Default, PartialEq)]
pub(crate) struct Sums {
    /// How many rows there were.
    pub rows: u64,
    /// For each column of the matrix, the numbers that it was multiplied with.
    pub values: Vec<f64>,
    /// The same for their squares.
    pub squares: Vec<f64>,
}

impl Sums {
    /// Adds `rows`, each as wide as the matrix.
    fn add(&mut self, rows: &[f32], cols: usize) {
        self.values.resize(cols, 0.0);
        self.squares.resize(cols, 0.0);
        for row in rows.chunks_exact(cols) {
            let sums = self.values.iter_mut().zip(&mut self.squares);
            for ((sum, squares), &value) in sums.zip(row) {
                let value = f64::from(value);
                *sum += value;
                *squares += value * value;
            }
            self.rows += 1;
        }
    }
}

/// The sums of all matrices, by the places in the file where their first rows are.
/// Each expert has a matrix of its own. Several maps may lie in one matrix, one after
/// the other. They have the same input, and that of the first counts for all of them,
/// since it begins where the matrix does.
#[derive(Default)]
pub(crate) struct Inputs {
    sums: HashMap<usize, Sums>,
}

impl Inputs {
    /// Adds the rows of `x` to the sums of the matrices that they are multiplied
    /// with.
    pub fn add(&mut self, x: &[f32], cols: usize, targets: &[Target<'_>]) {
        for target in targets {
            let rows = match &target.inputs {
                Some(rows) => &x[rows.start * cols..rows.end * cols],
                None => x,
            };
            let (matrix, first) = (&target.linear.matrix, target.linear.first_row);
            let place = matrix.offset + first * matrix.row_bytes;
            self.sums.entry(place).or_default().add(rows, cols);
        }
    }

    /// The sums of the matrix that begins at `place`, which are gone from here then.
    pub fn take(&mut self, place: usize) -> Option<Sums> {
        self.sums.remove(&place)
    }
}
