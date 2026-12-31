//! Where the values of a tensor are in the files of a model, and what is done to them.
//!
//! A tensor of the new file may have the rows of one tensor or of many. Its rows and the
//! values in them may be in another order than in the old files, and may be computed
//! from them. Nothing is read before it is written, so all of that is only noted here.

use std::ops::Range;

use super::weights::{Number, Weights};
use crate::tensor::TensorType;
use crate::tensor::f16::{f16_to_f32, f32_to_f16};

/// Rows of tensors in the files of the model.
pub struct Rows {
    /// The tensors that they are in, with the place of the first value in each.
    from: Vec<(usize, usize)>,
    /// How many rows come from each of those.
    each: usize,
    /// How far a row is from the one before it, and a value from the one before it.
    steps: [usize; 2],
    /// For how many heads the rows are, if they change places. Otherwise 0.
    heads: usize,
    /// The old place of each value in its row, if they change places. Otherwise empty.
    places: Vec<u32>,
    change: Change,
}

/// What is done to the values of a tensor.
#[derive(Clone, Debug, Default, PartialEq)]
pub enum Change {
    #[default]
    Nothing,
    /// This is added to each.
    Plus(f32),
    /// Each is multiplied with these, one after the other. A factor may be for some rows
    /// only.
    Times(Vec<(Range<usize>, f32)>),
    /// The value `x` becomes `-exp(x)`.
    MinusExp,
}

impl Change {
    /// Changes the values of the row `row`. The library computes with the bits that the
    /// tensor has, if they are 16 (`is_half`), and rounds after every step.
    fn apply(&self, row: usize, is_half: bool, values: &mut [f32]) {
        let mut each = |change: &dyn Fn(f32) -> f32| {
            for value in values.iter_mut() {
                *value = change(*value);
                if is_half {
                    *value = f16_to_f32(f32_to_f16(*value));
                }
            }
        };
        match self {
            Change::Nothing => {}
            Change::Plus(plus) => each(&|value| value + plus),
            Change::Times(factors) => {
                for (_, factor) in factors.iter().filter(|(rows, _)| rows.contains(&row)) {
                    each(&|value| value * factor);
                }
            }
            Change::MinusExp => each(&|value| -(f64::from(value).exp() as f32)),
        }
    }
}

/// How the rows of a matrix lie in a tensor.
#[derive(Clone, Copy)]
pub struct Grid {
    /// The number of the tensor.
    pub index: usize,
    /// How far a row is from the one before it, and a value from the one before it.
    pub steps: [usize; 2],
}

impl Grid {
    /// The same matrix with its columns for rows.
    fn turned(self) -> Grid {
        let [down, right] = self.steps;
        Grid {
            steps: [right, down],
            ..self
        }
    }
}

/// A matrix that is in no file, but is the product of two that are.
#[derive(Clone, Copy)]
pub struct Product {
    /// The first has the rows of the product, and the second its columns.
    pub factors: [Grid; 2],
    /// How many columns the first has, and rows the second.
    pub rank: usize,
    /// How many columns the product has.
    pub cols: usize,
}

impl Rows {
    /// `each` rows with `cols` values from each of these tensors. They start at the row
    /// that is given with it.
    pub fn new(from: Vec<(usize, usize)>, each: usize, cols: usize) -> Rows {
        let place = |(index, row)| (index, row * cols);
        Rows {
            from: from.into_iter().map(place).collect(),
            each: each.max(1),
            steps: [cols, 1],
            heads: 0,
            places: Vec::new(),
            change: Change::Nothing,
        }
    }

    /// The columns of matrices, `each` from each. Such a matrix has `width` columns. The
    /// place of the first value is given with it.
    pub fn turned(from: Vec<(usize, usize)>, each: usize, width: usize) -> Rows {
        Rows::stepped(from, each, [1, width])
    }

    /// `each` rows from each of these tensors. The place of the first value is given with
    /// each. `steps` says how far it is from there to the next row and to the next value.
    pub fn stepped(from: Vec<(usize, usize)>, each: usize, steps: [usize; 2]) -> Rows {
        Rows {
            from,
            each: each.max(1),
            steps,
            heads: 0,
            places: Vec::new(),
            change: Change::Nothing,
        }
    }

    /// Gives the rows of `heads` heads the order in which the model was trained.
    pub fn for_heads(self, heads: usize) -> Rows {
        Rows { heads, ..self }
    }

    /// Takes the values of each row from these places.
    pub fn with_places(self, places: Vec<u32>) -> Rows {
        Rows { places, ..self }
    }

    pub fn changed(self, change: Change) -> Rows {
        Rows { change, ..self }
    }

    /// Multiplies the values with one more factor.
    pub fn times(mut self, factor: f32) -> Rows {
        if factor != 1.0 {
            let one = (0..usize::MAX, factor);
            match &mut self.change {
                Change::Times(factors) => factors.push(one),
                change => *change = Change::Times(vec![one]),
            }
        }
        self
    }

    /// How many rows come from each tensor.
    pub fn each(&self) -> usize {
        self.each
    }

    /// The numbers of the tensors that they are in.
    pub fn tensors(&self) -> impl Iterator<Item = usize> + '_ {
        self.from.iter().map(|(index, _)| *index)
    }

    /// The same rows of the tensor with the number `index`.
    pub fn of_tensor(mut self, index: usize) -> Rows {
        self.from.iter_mut().for_each(|from| from.0 = index);
        self
    }

    /// The columns of these rows, of which there are `count`, for rows of one tensor.
    pub fn turned_around(self, count: usize) -> Rows {
        let [down, right] = self.steps;
        Rows {
            each: count,
            steps: [right, down],
            ..self
        }
    }

    /// Finds the two matrices whose product has these rows, where the tensors that they are
    /// in are products themselves, which `of` knows. The first matrix has a row for each of
    /// these, and the second a column for each of their values. With `is_stacked` there is
    /// such a pair for each tensor, one after the other. Returns `None` if there are no two
    /// matrices for all of them.
    pub fn factors(
        &self,
        is_stacked: bool,
        of: &dyn Fn(usize) -> Option<Product>,
    ) -> Option<[Rows; 2]> {
        let (mut lefts, mut rights) = (Vec::new(), Vec::new());
        let mut shape = None;
        for &(index, first) in &self.from {
            let product = of(index)?;
            let [mut left, mut right] = product.factors;
            let (mut row, mut col) = (first / product.cols, first % product.cols);
            let [mut down, across] = self.steps;
            if across == 1 {
                // Rows of the product.
                if self.each > 1 && down % product.cols != 0 {
                    return None;
                }
                down /= product.cols;
            } else if across == product.cols {
                // Its columns. They are the rows of the product of the two, turned and in
                // the other order.
                (left, right) = (right.turned(), left.turned());
                (row, col) = (col, row);
            } else {
                return None;
            }
            let steps = [down * left.steps[0], left.steps[1]];
            let own = (steps, right.steps, product.rank);
            if *shape.get_or_insert(own) != own {
                return None;
            }
            lefts.push((left.index, row * left.steps[0]));
            rights.push((right.index, col * right.steps[1]));
        }
        if !is_stacked {
            rights.dedup();
        }
        let (left_steps, right_steps, rank) = shape?;
        let is_linear = matches!(self.change, Change::Nothing | Change::Times(_));
        if !is_linear || (!is_stacked && rights.len() != 1) {
            return None;
        }
        let left = Rows {
            from: lefts,
            each: self.each,
            steps: left_steps,
            heads: self.heads,
            places: Vec::new(),
            change: self.change.clone(),
        };
        let right = Rows {
            from: rights,
            each: rank,
            steps: right_steps,
            heads: 0,
            places: self.places.clone(),
            change: Change::Nothing,
        };
        Some([left, right])
    }

    /// These rows and then those of `other`, for two tensors whose values are not changed.
    pub fn followed_by(self, other: Rows) -> Rows {
        let one_by_one = |rows: &Rows| -> Vec<(usize, usize)> {
            let row = |at: usize| {
                let (index, first) = rows.from[at / rows.each];
                (index, first + at % rows.each * rows.steps[0])
            };
            (0..rows.from.len() * rows.each).map(row).collect()
        };
        Rows {
            from: [one_by_one(&self), one_by_one(&other)].concat(),
            each: 1,
            ..self
        }
    }

    /// Whether they are the same as in the files, and have numbers of the type `ty` there.
    pub fn are_as_in(&self, weights: &Weights, ty: TensorType) -> bool {
        let old = |(index, _): &(usize, usize)| weights.list[*index].number;
        self.change == Change::Nothing
            && self.from.iter().all(|from| old(from) == Number::Weight(ty))
    }

    /// Reads the row `row` into `out`. One after the last has only zeros.
    pub fn read(&self, weights: &Weights, row: usize, out: &mut [f32]) {
        let Some(&(index, first)) = self.from.get(row / self.each) else {
            return out.fill(0.0);
        };
        let old = match (row % self.each, self.heads) {
            (row, 0) => row,
            (row, heads) => old_place(row, self.each / heads),
        };
        let [down, right] = self.steps;
        let first = first + old * down;
        if self.places.is_empty() {
            weights.read(index, first, right, out);
        } else {
            let mut values = vec![0.0; out.len()];
            weights.read(index, first, right, &mut values);
            for (value, old) in out.iter_mut().zip(&self.places) {
                *value = values[*old as usize];
            }
        }
        let is_half = weights.list[index].number == Number::Weight(TensorType::F16);
        self.change.apply(row, is_half, out);
    }
}

/// Where the row `row` is in the files of Hugging Face's library. A head has `each`.
///
/// Two neighbors were turned together when the model was trained. The library turns the
/// first half of a head with the second one.
pub fn old_place(row: usize, each: usize) -> usize {
    let (head, row) = (row / each * each, row % each);
    head + row % 2 * (each / 2) + row / 2
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rows_of_a_head_find_their_old_places() {
        // Two heads of six rows.
        let old: Vec<usize> = (0..12).map(|row| old_place(row, 6)).collect();
        assert_eq!(old, [0, 3, 1, 4, 2, 5, 6, 9, 7, 10, 8, 11]);
    }

    #[test]
    fn rows_follow_those_of_another_tensor() {
        let first = Rows::new(vec![(7, 0), (7, 4)], 2, 10);
        let rows = first.followed_by(Rows::new(vec![(8, 1)], 3, 10));
        let places = [(7, 0), (7, 10), (7, 40), (7, 50), (8, 10), (8, 20), (8, 30)];
        assert_eq!(rows.from, places);
        assert_eq!(rows.each, 1);
    }

    #[test]
    fn factors_are_for_their_rows() {
        let change = Change::Times(vec![(0..9, 2.0), (3..5, 10.0)]);
        let after = |row: usize| {
            let mut values = [1.0, -3.0];
            change.apply(row, false, &mut values);
            values
        };
        assert_eq!(after(2), [2.0, -6.0]);
        assert_eq!(after(4), [20.0, -60.0]);
        assert_eq!(after(5), [2.0, -6.0]);
    }

    /// 1/3 is another number with 16 bits, and what is computed with it is rounded again.
    #[test]
    fn half_numbers_stay_half() {
        let third = f16_to_f32(f32_to_f16(1.0 / 3.0));
        let change = Change::Times(vec![(0..1, 1.1), (0..1, 1.1)]);
        let mut values = [third];
        change.apply(0, true, &mut values);
        let once = f16_to_f32(f32_to_f16(third * 1.1));
        assert_eq!(values, [f16_to_f32(f32_to_f16(once * 1.1))]);

        let mut values = [0.0, 1.0];
        Change::MinusExp.apply(0, false, &mut values);
        assert_eq!(values, [-1.0, -std::f32::consts::E]);
    }
}
