//! Blocks of positions that are pooled into one row each (DeepSeek V4, Hy 4
//! Flash).
//!
//! Each position has a value and a gate for every channel of the row. The
//! gates of a block become weights by a softmax, channel by channel, and the
//! row is the sum of the values with them:
//!
//! ```text
//! weight = softmax over the block of (gate + bias of the place in it)
//! row    = norm(sum over the block of weight * value)
//! ```
//!
//! Where blocks overlap, a row is made of its own block and of the one
//! before. Each position then has a value and a gate for either.
//!
//! The sums are kept as they grow, three numbers per channel: the largest
//! gate so far, the sum of the weights relative to it, and the sum of the
//! values with those weights. So a block that is not complete takes the same
//! room whatever its length, and a position leaves nothing else behind. All
//! zeros is a pool without positions.

use super::rms_norm_in_place;
use crate::kernels::{Kernels, exp_approx};
use crate::model::blocks::PoolWeights;
use crate::model::config::POOL_FLOATS;

/// Adds a position to the pool in `state`. Without gates it weighs as much as
/// any other.
fn add(state: &mut [f32], values: &[f32], gates: &[f32]) {
    let width = values.len();
    let (tops, sums) = state.split_at_mut(width);
    let (weights, totals) = sums.split_at_mut(width);
    if gates.is_empty() {
        for ((weight, total), value) in weights.iter_mut().zip(totals).zip(values) {
            *weight += 1.0;
            *total += value;
        }
        return;
    }
    let pool = tops.iter_mut().zip(weights).zip(totals);
    for (((top, weight), total), (&value, &gate)) in pool.zip(values.iter().zip(gates)) {
        // The first position is the largest whatever its gate.
        let before = if *weight == 0.0 { gate } else { *top };
        let after = before.max(gate);
        let shrink = exp_approx(before - after);
        let own = exp_approx(gate - after);
        *top = after;
        *weight = *weight * shrink + own;
        *total = *total * shrink + own * value;
    }
}

/// Writes what the pool in `state` comes to.
fn result(state: &[f32], out: &mut [f32]) {
    let width = out.len();
    let sums = state[width..2 * width].iter().zip(&state[2 * width..]);
    for (out, (weight, total)) in out.iter_mut().zip(sums) {
        *out = total / weight;
    }
}

/// The blocks of one kind of row.
pub(super) struct Blocks<'a> {
    /// Positions per block.
    pub ratio: usize,
    /// A row is also made of the block before.
    pub overlap: bool,
    /// Width of a row.
    pub width: usize,
    /// Added to the gates, by the place of a position in its block. Empty
    /// for nothing.
    pub places: &'a [f32],
    /// The gains of the rows' norm. Empty for rows without one.
    pub norm: &'a [f32],
}

impl<'a> Blocks<'a> {
    /// The blocks of `ratio` positions that `pool` makes rows of.
    pub fn of(pool: &'a PoolWeights, ratio: usize, overlap: bool) -> Blocks<'a> {
        Blocks {
            ratio,
            overlap,
            width: pool.width,
            places: &pool.places,
            norm: &pool.norm,
        }
    }

    /// Values, and gates, that each position has.
    pub fn inputs(&self) -> usize {
        self.width * if self.overlap { 2 } else { 1 }
    }

    fn normalize(&self, kernels: &Kernels, eps: f32, row: &mut [f32]) {
        if !self.norm.is_empty() {
            rms_norm_in_place(kernels, row, self.norm, eps);
        }
    }

    /// Adds the position `position` to its block's pool, in `state`. When it
    /// is the last of the block, appends the row to `rows`, normalized, and
    /// returns its number.
    pub fn add(
        &self,
        kernels: &Kernels,
        eps: f32,
        position: usize,
        (values, gates): (&[f32], &mut [f32]),
        state: &mut [f32],
        rows: &mut Vec<f32>,
    ) -> Option<usize> {
        let (inputs, width) = (self.inputs(), self.width);
        if self.ratio == 1 {
            // Nothing is pooled.
            let start = rows.len();
            rows.extend_from_slice(values);
            self.normalize(kernels, eps, &mut rows[start..]);
            return Some(position);
        }
        let place = position % self.ratio;
        if let Some(bias) = self.places.get(place * inputs..(place + 1) * inputs) {
            for (gate, bias) in gates.iter_mut().zip(bias) {
                *gate += bias;
            }
        }
        let each = POOL_FLOATS * width;
        let (this, next) = state.split_at_mut(each);
        if self.overlap {
            // The first half of a position's values is for the next row, the
            // second for this one.
            add(this, &values[width..], &gates[width..]);
            add(next, &values[..width], &gates[..width]);
        } else {
            add(this, values, gates);
        }
        if place + 1 < self.ratio {
            return None;
        }
        let start = rows.len();
        rows.resize(start + width, 0.0);
        let row = &mut rows[start..];
        result(this, row);
        self.normalize(kernels, eps, row);
        if self.overlap {
            this.copy_from_slice(next);
            next.fill(0.0);
        } else {
            this.fill(0.0);
        }
        Some(position / self.ratio)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kernels;
    use crate::testing::Rng;

    /// The softmax of `gates` over the positions, and the sum of `values`
    /// with it, one channel at a time.
    fn plain(values: &[&[f32]], gates: &[Vec<f32>]) -> Vec<f64> {
        (0..values[0].len())
            .map(|channel| {
                let gate = |row: &Vec<f32>| row[channel] as f64;
                let top = gates.iter().map(gate).fold(f64::NEG_INFINITY, f64::max);
                let weights: Vec<f64> = gates.iter().map(|row| (gate(row) - top).exp()).collect();
                let pooled = values.iter().zip(&weights);
                let sum: f64 = pooled
                    .map(|(row, weight)| row[channel] as f64 * weight)
                    .sum();
                sum / weights.iter().sum::<f64>()
            })
            .collect()
    }

    #[test]
    fn running_sums_are_the_softmax_of_whole_blocks() {
        let mut rng = Rng(21);
        let (ratio, width) = (4, 5);
        for overlap in [false, true] {
            let inputs = width * if overlap { 2 } else { 1 };
            let places = rng.floats(ratio * inputs, -2.0, 2.0);
            let blocks = Blocks {
                ratio,
                overlap,
                width,
                places: &places,
                norm: &[1.0; 5],
            };
            let count = 3 * ratio + 2;
            let values = rng.floats(count * inputs, -2.0, 2.0);
            // Gates far apart, and far below zero, as well.
            let gates: Vec<f32> = (0..count * inputs)
                .map(|index| match index % 7 {
                    0 => rng.range(-200.0, -150.0),
                    1 => rng.range(20.0, 60.0),
                    _ => rng.range(-3.0, 3.0),
                })
                .collect();
            let mut state = vec![0.0; POOL_FLOATS * inputs];
            let (mut rows, mut finished) = (Vec::new(), Vec::new());
            for position in 0..count {
                let at = position * inputs..(position + 1) * inputs;
                let row = (&values[at.clone()], &mut gates[at].to_vec()[..]);
                let done = blocks.add(kernels::best(), 0.0, position, row, &mut state, &mut rows);
                finished.extend(done);
            }
            assert_eq!(finished, [0, 1, 2]);
            for (block, row) in rows.chunks_exact(width).enumerate() {
                // What each position of this block and the one before has
                // for the row.
                let (mut of_values, mut of_gates) = (Vec::new(), Vec::new());
                let mut take = |position: usize, first: usize| {
                    let at = position * inputs + first..position * inputs + first + width;
                    let place = (position % ratio) * inputs + first;
                    let bias = &places[place..place + width];
                    of_values.push(&values[at.clone()]);
                    of_gates.push(gates[at].iter().zip(bias).map(|(g, b)| g + b).collect());
                };
                for position in (block * ratio).saturating_sub(ratio)..block * ratio {
                    if overlap {
                        take(position, 0);
                    }
                }
                for position in block * ratio..(block + 1) * ratio {
                    take(position, if overlap { width } else { 0 });
                }
                let want = plain(&of_values, &of_gates);
                let size = (want.iter().map(|v| v * v).sum::<f64>() / width as f64).sqrt();
                for (got, want) in row.iter().zip(&want) {
                    let want = want / size;
                    assert!((*got as f64 - want).abs() < 1e-4, "{got} is not {want}");
                }
            }
        }
    }
}
