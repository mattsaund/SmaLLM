//! Attention over a window that moves along with a sound.
//!
//! An encoder that hears a sound in stretches keeps what the next rows still
//! see: the keys and values of the rows before them. Those of Voxtral Realtime
//! see 750 rows in each of 32 blocks. That is 200 megabytes of 16-bit floats,
//! and a stretch brings 16 new rows. Unpacking, moving and packing all of it
//! for each stretch took longer than the rest of the encoder.
//!
//! A [`Window`] keeps the rows as the step of the matrix multiply reads them,
//! in panels of sixteen. They go around in a ring: a new row takes the place of
//! the oldest. So each is packed once and never moves, and attention unpacks a
//! few kilobytes at a time. The place of a row follows from its number alone.
//! What a row gives is therefore the same whatever stretch it came in.

use std::ops::Range;
use std::sync::Mutex;

use super::{Projector, SharedOut};
use crate::kernels::{GEMM_COLS, GEMM_ROWS};

/// The rows that a step takes at least, if there are as many. The ring has
/// room for them beside the rows that the first of them sees.
const STEP: usize = 16;

/// Rows of values that are unpacked at a time, 8 kilobytes of them.
const ROWS_AT_ONCE: usize = 128;

/// The keys and values that the next rows of a sound see.
pub(crate) struct Window {
    heads: usize,
    /// The width of a head.
    dim: usize,
    /// The rows that one sees, itself among them.
    reach: usize,
    /// The places of the ring, whole panels of them.
    room: usize,
    /// The rows so far. Row `n` is at place `n % room`.
    rows: usize,
    /// For each head, panels of sixteen places: the first number of each, then
    /// the second of each, and so on.
    keys: Vec<u16>,
    /// For each head, the first sixteen numbers of each place, then the next
    /// sixteen of each, and so on.
    values: Vec<u16>,
}

impl Window {
    /// A window for `heads` heads of `dim` numbers. A row sees itself and the
    /// `reach - 1` rows before it.
    pub fn new(heads: usize, dim: usize, reach: usize) -> Window {
        let reach = reach.max(1);
        let room = (reach - 1 + STEP).next_multiple_of(GEMM_COLS);
        let padded = dim.next_multiple_of(GEMM_COLS);
        Window {
            heads,
            dim,
            reach,
            room,
            rows: 0,
            keys: vec![0; heads * room * dim],
            values: vec![0; heads * room * padded],
        }
    }

    /// Attention of the next rows to those they see. The queries, keys and
    /// values have a row of all heads for each, and so does `out`, which is
    /// overwritten.
    pub fn attend(&mut self, projector: &Projector, [q, k, v]: [&[f32]; 3], out: &mut [f32]) {
        let rows = (self.room - self.reach + 1) * self.heads * self.dim;
        let steps = q.chunks(rows).zip(k.chunks(rows)).zip(v.chunks(rows));
        for (((q, k), v), out) in steps.zip(out.chunks_mut(rows)) {
            self.step(projector, [q, k, v], out);
        }
    }

    /// [`attend`](Self::attend) for so few rows that all they see is in the
    /// ring at once.
    fn step(&mut self, projector: &Projector, [q, k, v]: [&[f32]; 3], out: &mut [f32]) {
        let (dim, room) = (self.dim, self.room);
        let width = self.heads * dim;
        let count = q.len() / width;
        let (first, end) = (self.rows, self.rows + count);
        // The places that have a row, in whole panels.
        let used = end.min(room).next_multiple_of(GEMM_COLS);
        let padded = dim.next_multiple_of(GEMM_COLS);
        let scale = 1.0 / (dim as f32).sqrt();
        let hidden: Vec<[Range<usize>; 2]> =
            (first..end).map(|row| self.hidden(row, used)).collect();
        let kernels = projector.kernels();
        let keys = self.keys.chunks_exact_mut(room * dim);
        let values = self.values.chunks_exact_mut(room * padded);
        let kept: Vec<_> = keys.zip(values).map(Mutex::new).collect();
        let out = SharedOut(out.as_mut_ptr());
        projector.pool().run(self.heads, &|head| {
            let mut kept = kept[head].lock().unwrap_or_else(|p| p.into_inner());
            let (keys, values) = &mut *kept;
            // The new rows take their places.
            let mut half = vec![0u16; dim];
            for row in 0..count {
                let place = (first + row) % room;
                let own = row * width + head * dim..row * width + (head + 1) * dim;
                kernels.to_half(&k[own.clone()], &mut half);
                let panel = place / GEMM_COLS * GEMM_COLS * dim;
                let lane = keys[panel + place % GEMM_COLS..].iter_mut();
                for (to, &value) in lane.step_by(GEMM_COLS).zip(&half) {
                    *to = value;
                }
                for (part, value) in v[own].chunks(GEMM_COLS).enumerate() {
                    let at = (part * room + place) * GEMM_COLS;
                    kernels.to_half(value, &mut values[at..at + value.len()]);
                }
            }
            // The score of each place for each query, then its weight.
            let mut scores = vec![0.0f32; count * used];
            let mut panel = vec![0.0f32; dim * GEMM_COLS];
            let panels = keys[..used * dim].chunks_exact(dim * GEMM_COLS);
            for (index, keys) in panels.enumerate() {
                kernels.widen_half(keys, &mut panel);
                for group in (0..count).step_by(GEMM_ROWS) {
                    let size = GEMM_ROWS.min(count - group);
                    let a = &q[group * width + head * dim..][..(size - 1) * width + dim];
                    let at = group * used + index * GEMM_COLS;
                    let c = &mut scores[at..at + (size - 1) * used + GEMM_COLS];
                    kernels.gemm(a, width, size, &panel, c, used, GEMM_COLS);
                }
            }
            for (scores, hidden) in scores.chunks_exact_mut(used).zip(&hidden) {
                scores.iter_mut().for_each(|score| *score *= scale);
                for places in hidden {
                    scores[places.clone()].fill(f32::NEG_INFINITY);
                }
                kernels.softmax(scores);
                for places in hidden {
                    scores[places.clone()].fill(0.0);
                }
            }
            // The values by those weights.
            let mut mixed = vec![0.0f32; count * padded];
            let mut block = [0.0f32; ROWS_AT_ONCE * GEMM_COLS];
            for part in 0..padded / GEMM_COLS {
                for from in (0..used).step_by(ROWS_AT_ONCE) {
                    let depth = ROWS_AT_ONCE.min(used - from);
                    let block = &mut block[..depth * GEMM_COLS];
                    let at = (part * room + from) * GEMM_COLS;
                    kernels.widen_half(&values[at..at + depth * GEMM_COLS], block);
                    for group in (0..count).step_by(GEMM_ROWS) {
                        let size = GEMM_ROWS.min(count - group);
                        let a = &scores[group * used + from..][..(size - 1) * used + depth];
                        let at = group * padded + part * GEMM_COLS;
                        let c = &mut mixed[at..at + (size - 1) * padded + GEMM_COLS];
                        kernels.gemm(a, used, size, block, c, padded, GEMM_COLS);
                    }
                }
            }
            for (row, mixed) in mixed.chunks_exact(padded).enumerate() {
                // SAFETY: each head writes its own part of each row.
                let target = unsafe { out.slice(row * width + head * dim, dim) };
                target.copy_from_slice(&mixed[..dim]);
            }
        });
        self.rows = end;
    }

    /// The places among the first `used` that row `row` does not see: those of
    /// the rows after it, and of the ones that have left its window. They
    /// follow its own place around the ring.
    fn hidden(&self, row: usize, used: usize) -> [Range<usize>; 2] {
        let seen = (row + 1).min(self.reach);
        let start = (row + 1) % self.room;
        let end = start + self.room - seen;
        let to_end = start.min(used)..end.min(used);
        [to_end, 0..end.saturating_sub(self.room).min(used)]
    }
}

#[cfg(test)]
mod tests {
    use super::super::projector::tests::tiny_on;
    use super::super::vit::attend_band;
    use super::*;
    use crate::tensor::f16::{f16_to_f32, f32_to_f16};
    use crate::testing::Rng;

    /// The attention of `rows` rows that come `stretch` at a time.
    fn moving(
        projector: &Projector,
        (heads, dim, reach): (usize, usize, usize),
        rows: [&[f32]; 3],
        stretch: usize,
    ) -> Vec<f32> {
        let mut window = Window::new(heads, dim, reach);
        let mut out = vec![7.0f32; rows[0].len()];
        let len = stretch * heads * dim;
        for (index, out) in out.chunks_mut(len).enumerate() {
            let part = rows.map(|rows| &rows[index * len..][..out.len()]);
            window.attend(projector, part, out);
        }
        out
    }

    #[test]
    fn a_moving_window_is_a_band() {
        let projector = tiny_on(3);
        let mut rng = Rng(5);
        // Heads of whole panels and of a part of one. Windows shorter than a
        // step, of whole panels, and longer than the sound.
        for (heads, dim, reach) in [(3, 16, 50), (4, 20, 1), (2, 5, 33), (1, 32, 500)] {
            let n = 150;
            let width = heads * dim;
            let q = rng.floats(n * width, -1.0, 1.0);
            // Numbers that 16 bits hold, so that both see the same.
            let mut halves = || -> Vec<f32> {
                let floats = rng.floats(n * width, -1.0, 1.0);
                let halves = floats.into_iter().map(f32_to_f16);
                halves.map(f16_to_f32).collect()
            };
            let (k, v) = (halves(), halves());
            let mut want = vec![0.0f32; n * width];
            let scale = 1.0 / (dim as f32).sqrt();
            let before = (reach - 1, 0);
            attend_band(
                &projector,
                &q,
                &k,
                &v,
                (heads, n),
                before,
                scale,
                None,
                &mut want,
            );
            let shape = (heads, dim, reach);
            let whole = moving(&projector, shape, [&q, &k, &v], n);
            for (index, (got, want)) in whole.iter().zip(&want).enumerate() {
                let at = (index / width, index % width);
                assert!(
                    (got - want).abs() < 2e-5,
                    "{shape:?} at {at:?}: {got} {want}"
                );
            }
            // The stretches make no difference, not in the last digit.
            for stretch in [1, 7, 16, 40] {
                let pieces = moving(&projector, shape, [&q, &k, &v], stretch);
                assert!(pieces == whole, "{shape:?} in stretches of {stretch}");
            }
        }
    }
}
