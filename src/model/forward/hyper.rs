//! Hyper-connections: models that carry several residual streams.
//!
//! Every token has `n` streams, `x_1` to `x_n`, which start as copies of its
//! embedding. A half of a block, attention or the feed-forward network,
//! reads one vector, a weighted sum of the streams. Its output joins every
//! stream, by a weight of its own, and the streams mix as it does. A learned
//! map of all streams together makes these weights anew for every token:
//!
//! ```text
//! c      = W * x / rms(x)                         x: the streams, end to end
//! read   = sigmoid(c * scale + base) + floor      one per stream
//! write  = top * sigmoid(c * scale + base) + floor
//! mix    = sinkhorn(c * scale + base)             one per pair of streams
//! h      = half(norm(sum over s of read_s * x_s))
//! x_d    = write_d * h + sum over s of mix_ds * x_s
//! ```
//!
//! Without a constraint, streams that mix in every block would grow or fade
//! over a deep model. Sinkhorn's matrices have rows and columns that add up
//! to one (DeepSeek calls that a manifold constraint, mHC). Hy 4 leaves out
//! the mixing instead, so each stream keeps what it has. Raon 1 makes the
//! matrix of what its rows and columns have beside an equal share, and then
//! takes it part of the way from one that keeps every stream:
//!
//! ```text
//! E      = H Z H^T                       Z: c, as a matrix one smaller
//! B      = I / 2 + 1 / 2n
//! mix    = I + gamma * (B + E / max(1, 1 + max(-E / B)) - I)
//! ```
//!
//! The columns of `H`, Helmert's matrix, add up to zero, so that `E` changes
//! no sum.
//!
//! Qwen 4 Exp reads every channel of every stream with a weight of its own,
//! of the streams normalized one by one, and its blocks have no other norms:
//!
//! ```text
//! y_s    = norm_s(x_s)
//! g      = up(silu(down(y) / n))                  one per stream and channel
//! h      = half(sum over s of y_s * sigmoid(g_s) / n)
//! write  = 2 * sigmoid(inject(y) / n)             one per stream
//! x_d    = x_d + write_d * h
//! ```
//!
//! NemoChonk's weights are the same for every token. Its mixtures of experts
//! read the streams as they were before the block, with weights of their own,
//! where the expert that every token goes through reads them after attention:
//!
//! ```text
//! h      = norm(sum over s of read_s * x_s)
//! x_d    = write_d * half(h) + sum over s of mix_ds * x_s
//! ```
//!
//! The usual loop of `forward.rs` runs these models too. What its blocks
//! read from the hidden state `x` is gathered there from the streams, and
//! their outputs go to the streams, which this file keeps. At the end the
//! streams become one again.

use std::ops::Range;

use super::{LayerRun, Pass, Phase, SharedOutput, each_row, rms_norm_in_place};
use crate::kernels::exp_approx;
use crate::model::config::{Config, Hyper, MAX_STREAMS, Merge, Mixing};
use crate::model::hyper::{ChannelWeights, HyperSite, HyperWeights};
use crate::model::matmul::Target;
use crate::model::weights::Linear;

/// Buffers of the streams, sized for a full batch. Empty for models with
/// one.
#[derive(Default)]
pub(super) struct HyperScratch {
    /// Every token's streams, side by side.
    streams: Vec<f32>,
    /// What the map of a half makes for each token: the weights to read, to
    /// write and to mix with.
    weights: Vec<f32>,
    /// For models that read with the weights of the half before, those.
    lagged: Vec<f32>,
    /// For models that weigh every channel, the streams of each token
    /// normalized, what their weights are made of, with what the weights to
    /// write with are after that, and the weights.
    normed: Vec<f32>,
    low: Vec<f32>,
    channels: Vec<f32>,
}

impl HyperScratch {
    /// Buffers for batches of up to `batch` tokens.
    pub fn new(config: &Config, batch: usize) -> HyperScratch {
        let Some(hyper) = &config.hyper else {
            return HyperScratch::default();
        };
        let n = hyper.streams;
        HyperScratch {
            streams: vec![0.0; batch * n * config.n_embd],
            weights: vec![0.0; batch * hyper.outputs()],
            lagged: vec![0.0; if hyper.lagged { batch * n } else { 0 }],
            ..HyperScratch::default()
        }
    }
}

impl HyperScratch {
    /// The streams of `rows` of the batch, `width` floats for each of them.
    pub fn rows(&mut self, rows: Range<usize>, width: usize) -> &mut [f32] {
        &mut self.streams[rows.start * width..rows.end * width]
    }
}

impl Pass<'_, '_> {
    fn hyper(&self) -> &Hyper {
        let hyper = self.config.hyper.as_ref();
        hyper.expect("a model with their weights has hyper-connections")
    }

    /// Starts every stream from the embeddings in `x`.
    pub(super) fn hyper_start(&mut self, x: &[f32], s: &mut HyperScratch) {
        let (d, n) = (self.config.n_embd, self.hyper().streams);
        let rows = s.streams.chunks_exact_mut(n * d).zip(x.chunks_exact(d));
        for (streams, row) in rows.take(self.count) {
            for stream in streams.chunks_exact_mut(d) {
                stream.copy_from_slice(row);
            }
        }
        // The first half reads the first stream where the weights lag.
        s.lagged.fill(0.0);
        s.lagged.iter_mut().step_by(n).for_each(|one| *one = 1.0);
    }

    /// Makes the weights of the half at `site` for `rows` of the batch, and
    /// gathers what it reads to `x`, which holds these rows.
    pub(super) fn hyper_read(
        &mut self,
        site: &HyperSite,
        rows: Range<usize>,
        x: &mut [f32],
        s: &mut HyperScratch,
    ) {
        let map = match (&site.map, &site.channels) {
            (None, _) => return self.hyper_sum(&site.base, rows, x, s),
            (Some(down), Some(channels)) => return self.hyper_weigh(down, channels, rows, x, s),
            (Some(map), None) => map,
        };
        let (hyper, kernels, pool) = (*self.hyper(), self.engine.kernels, self.engine.pool);
        let (d, n, eps) = (self.config.n_embd, hyper.streams, hyper.eps);
        let width = map.rows;
        let streams = &s.streams[rows.start * n * d..rows.end * n * d];
        let weights = &mut s.weights[rows.start * width..rows.end * width];
        self.multiply(streams, n * d, &mut [Target::new(map, &mut *weights)]);

        let lagged = match hyper.lagged {
            true => &mut s.lagged[rows.start * n..rows.end * n],
            false => &mut [],
        };
        let (weights, lagged, out) = (
            SharedOutput(weights.as_mut_ptr()),
            SharedOutput(lagged.as_mut_ptr()),
            SharedOutput(x[..rows.len() * d].as_mut_ptr()),
        );
        each_row(pool, rows.len(), n * d, &|row| {
            let streams = &streams[row * n * d..(row + 1) * n * d];
            // SAFETY: these hold `rows.len()` rows, and each goes to one
            // thread. `lagged` does so in models that lag.
            let (weights, out) =
                unsafe { (weights.slice(row * width, width), out.slice(row * d, d)) };
            // The map is linear, so its output is scaled in the place of
            // what it reads.
            let norm = 1.0 / (kernels.sum_squares(streams) / streams.len() as f32 + eps).sqrt();
            settle(&hyper, site, norm, weights);
            let mut read = [0.0; MAX_STREAMS];
            read[..n].copy_from_slice(&weights[..n]);
            if hyper.lagged {
                // SAFETY: as above.
                read[..n].swap_with_slice(unsafe { lagged.slice(row * n, n) });
            }
            out.fill(0.0);
            for (stream, &weight) in streams.chunks_exact(d).zip(&read) {
                kernels.axpy(weight, stream, out);
            }
        });
        self.lap(Phase::Norm);
    }

    /// Gathers the streams of `rows` to `x` with the same weights for every
    /// token, the first of `read`.
    pub(super) fn hyper_sum(
        &mut self,
        read: &[f32],
        rows: Range<usize>,
        x: &mut [f32],
        s: &HyperScratch,
    ) {
        let (kernels, n) = (self.engine.kernels, self.hyper().streams);
        let d = self.config.n_embd;
        let streams = &s.streams[rows.start * n * d..rows.end * n * d];
        let out = SharedOutput(x[..rows.len() * d].as_mut_ptr());
        each_row(self.engine.pool, rows.len(), n * d, &|row| {
            // SAFETY: `x` holds `rows.len()` rows, and each goes to one thread.
            let out = unsafe { out.slice(row * d, d) };
            out.fill(0.0);
            let streams = &streams[row * n * d..(row + 1) * n * d];
            for (stream, &weight) in streams.chunks_exact(d).zip(read) {
                kernels.axpy(weight, stream, out);
            }
        });
        self.lap(Phase::Norm);
    }

    /// The same where every channel has a weight of its own, which `down`
    /// starts to make.
    fn hyper_weigh(
        &mut self,
        down: &Linear,
        w: &ChannelWeights,
        rows: Range<usize>,
        x: &mut [f32],
        s: &mut HyperScratch,
    ) {
        let (hyper, kernels, pool) = (*self.hyper(), self.engine.kernels, self.engine.pool);
        let (d, n, eps, share) = (
            self.config.n_embd,
            hyper.streams,
            hyper.eps,
            1.0 / hyper.streams as f32,
        );
        let (count, wide, rank) = (rows.len(), n * d, down.rows);
        s.normed.resize(count * wide, 0.0);
        s.low.resize(count * (rank + n), 0.0);
        s.channels.resize(count * wide, 0.0);
        let streams = &s.streams[rows.start * wide..rows.end * wide];
        let normed = SharedOutput(s.normed.as_mut_ptr());
        each_row(pool, count, wide, &|row| {
            let of_row = row * wide..(row + 1) * wide;
            // SAFETY: there is a row for each token, which goes to one thread.
            let normed = unsafe { normed.slice(of_row.start, wide) };
            normed.copy_from_slice(&streams[of_row]);
            let gains = w.norm.chunks_exact(d);
            for (stream, gain) in normed.chunks_exact_mut(d).zip(gains) {
                rms_norm_in_place(kernels, stream, gain, eps);
            }
        });

        let (low, writes) = s.low.split_at_mut(count * rank);
        let mut targets = vec![Target::new(down, &mut *low)];
        if let Some(write) = &w.write {
            targets.push(Target::new(write, &mut *writes));
        }
        self.multiply(&s.normed, wide, &mut targets);
        if w.write.is_some() {
            let width = hyper.outputs();
            let weights = &mut s.weights[rows.start * width..rows.end * width];
            let made = writes.chunks_exact(n);
            for (weights, made) in weights.chunks_exact_mut(width).zip(made) {
                for (weight, value) in weights[n..].iter_mut().zip(made) {
                    *weight = hyper.write_scale * sigmoid(value * share);
                }
            }
        }
        for value in low.iter_mut() {
            let x = *value * share;
            *value = x / (1.0 + exp_approx(-x));
        }
        self.multiply(low, rank, &mut [Target::new(&w.up, &mut s.channels)]);

        let (normed, channels) = (&s.normed, &s.channels);
        let out = SharedOutput(x[..count * d].as_mut_ptr());
        each_row(pool, count, wide, &|row| {
            // SAFETY: as above.
            let out = unsafe { out.slice(row * d, d) };
            out.fill(0.0);
            let of_row = row * wide..(row + 1) * wide;
            let weights = channels[of_row.clone()].chunks_exact(d);
            for (stream, weights) in normed[of_row].chunks_exact(d).zip(weights) {
                for ((out, x), weight) in out.iter_mut().zip(stream).zip(weights) {
                    *out += x / (1.0 + exp_approx(-weight));
                }
            }
            out.iter_mut().for_each(|value| *value *= share);
        });
        self.lap(Phase::Norm);
    }

    /// Writes the output of the half of a block at `site`, the rows of `h`, to
    /// the streams of the active rows, after its norm if it has one.
    fn hyper_write(
        &mut self,
        site: &HyperSite,
        active: &Range<usize>,
        h: &mut [f32],
        post_norm: Option<&[f32]>,
        s: &mut HyperScratch,
    ) {
        let (hyper, kernels) = (*self.hyper(), self.engine.kernels);
        // How far a matrix of Helmert's is from keeping every stream.
        let far = sigmoid(site.scale.last().copied().unwrap_or(0.0));
        let (d, n, eps) = (self.config.n_embd, hyper.streams, self.config.norm_eps);
        let width = hyper.outputs();
        let weights = &s.weights[active.start * width..active.end * width];
        let streams = &mut s.streams[active.start * n * d..active.end * n * d];
        let (streams, h) = (
            SharedOutput(streams.as_mut_ptr()),
            SharedOutput(h[..active.len() * d].as_mut_ptr()),
        );
        each_row(self.engine.pool, active.len(), n * d, &|row| {
            // SAFETY: both hold the active rows, and each goes to one thread.
            let (streams, h) = unsafe { (streams.slice(row * n * d, n * d), h.slice(row * d, d)) };
            if let Some(gain) = post_norm {
                rms_norm_in_place(kernels, h, gain, eps);
            }
            let weights = match hyper.mixing {
                Mixing::Fixed => &site.base[..],
                _ => &weights[row * width..(row + 1) * width],
            };
            join(&hyper, far, weights, h, streams);
        });
    }

    /// What comes between the halves of a block: the first one's output, in
    /// `h`, goes to the streams, and what the second reads to `x`. Both hold
    /// the active rows. A block without a second half ends with this.
    pub(super) fn hyper_between(
        &mut self,
        run: &LayerRun,
        w: &HyperWeights,
        (x, h): (&mut [f32], &mut [f32]),
        post_norm: Option<&[f32]>,
        s: &mut HyperScratch,
    ) {
        let (first, second) = &w.layers[run.index];
        self.hyper_write(first, &run.active, h, post_norm, s);
        match second {
            Some(second) => self.hyper_read(second, run.active.clone(), x, s),
            None => self.hyper_steer(run, s),
        }
    }

    /// What ends a block: the second half's output goes to the streams.
    pub(super) fn hyper_after(
        &mut self,
        run: &LayerRun,
        w: &HyperWeights,
        h: &mut [f32],
        post_norm: Option<&[f32]>,
        s: &mut HyperScratch,
    ) {
        let site = w.layers[run.index].1.as_ref();
        let site = site.expect("a block with a second half has its weights");
        self.hyper_write(site, &run.active, h, post_norm, s);
        self.hyper_steer(run, s);
    }

    /// Adds the control vectors of a block to the streams it leaves.
    fn hyper_steer(&mut self, run: &LayerRun, s: &mut HyperScratch) {
        let width = self.hyper().streams * self.config.n_embd;
        let streams = &mut s.streams[run.active.start * width..run.active.end * width];
        self.steer(run.index, streams);
    }

    /// Makes one hidden state of the streams of `rows`, in the same rows of
    /// `x`.
    pub(super) fn hyper_end(
        &mut self,
        w: &HyperWeights,
        rows: Range<usize>,
        x: &mut [f32],
        s: &mut HyperScratch,
    ) {
        if rows.is_empty() {
            return;
        }
        let hyper = *self.hyper();
        let (d, n) = (self.config.n_embd, hyper.streams);
        if let Some(head) = &w.head {
            let x = &mut x[rows.start * d..];
            return self.hyper_read(head, rows, x, s);
        }
        let mean = [1.0 / n as f32; MAX_STREAMS];
        for row in rows {
            let weights = match hyper.merge {
                Merge::Last => &s.lagged[row * n..(row + 1) * n],
                _ => &mean[..n],
            };
            let out = &mut x[row * d..(row + 1) * d];
            let streams = &s.streams[row * n * d..(row + 1) * n * d];
            out.fill(0.0);
            for (stream, &weight) in streams.chunks_exact(d).zip(weights) {
                self.engine.kernels.axpy(weight, stream, out);
            }
        }
        self.lap(Phase::Norm);
    }
}

/// Makes a token's weights of what the map at `site` put out for it, in
/// place. `norm` is one over the size of what the map read.
fn settle(hyper: &Hyper, site: &HyperSite, norm: f32, weights: &mut [f32]) {
    let n = hyper.streams;
    // The outputs come in up to three kinds, each with a scale of its own.
    let kinds = [0..n, n..2 * n, 2 * n..weights.len()];
    for (kind, &scale) in kinds.into_iter().zip(&site.scale) {
        for (value, base) in weights[kind.clone()].iter_mut().zip(&site.base[kind]) {
            *value = *value * norm * scale + base;
        }
    }
    for (index, value) in weights.iter_mut().take(2 * n).enumerate() {
        *value = match index < n {
            true => sigmoid(*value) + hyper.read_floor,
            false => hyper.write_scale * sigmoid(*value) + hyper.write_floor,
        };
    }
    if let (
        Mixing::Sinkhorn {
            rounds, eps, limit, ..
        },
        Some(mix),
    ) = (hyper.mixing, weights.get_mut(2 * n..))
    {
        mix.iter_mut()
            .for_each(|value| *value = value.clamp(-limit, limit));
        sinkhorn(mix, n, rounds, eps);
    }
}

fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

/// Makes a matrix whose rows and columns add up to one of the `(n - 1)^2`
/// numbers in `z`, as the top of this file has it. `far` is `gamma` there.
fn helmert(z: &[f32], n: usize, far: f32) -> [f32; MAX_STREAMS * MAX_STREAMS] {
    let mut all = [0.0; MAX_STREAMS * MAX_STREAMS];
    let (m, matrix) = (n - 1, &mut all[..n * n]);
    let mut basis = [[0.0f32; MAX_STREAMS]; MAX_STREAMS];
    for column in 0..m {
        let scale = 1.0 / (((column + 1) * (column + 2)) as f32).sqrt();
        for row in &mut basis[..=column] {
            row[column] = scale;
        }
        basis[column + 1][column] = -((column + 1) as f32) * scale;
    }
    // H Z, and then that by the transpose of H.
    let mut half = [[0.0f32; MAX_STREAMS]; MAX_STREAMS];
    for (out, basis) in half[..n].iter_mut().zip(&basis) {
        for (z, weight) in z.chunks_exact(m).zip(basis) {
            for (out, z) in out.iter_mut().zip(z) {
                *out += weight * z;
            }
        }
    }
    let even = |target: usize, source: usize| {
        let own = if target == source { 0.5 } else { 0.0 };
        own + 0.5 / n as f32
    };
    let mut most = 0.0f32;
    for (target, row) in matrix.chunks_exact_mut(n).enumerate() {
        for (source, out) in row.iter_mut().enumerate() {
            let products = half[target][..m].iter().zip(&basis[source]);
            *out = products.map(|(a, b)| a * b).sum();
            most = most.max(-*out / even(target, source));
        }
    }
    let shrink = 1.0 / (1.0 + most);
    for (target, row) in matrix.chunks_exact_mut(n).enumerate() {
        for (source, out) in row.iter_mut().enumerate() {
            let kept = if target == source { 1.0 } else { 0.0 };
            *out = kept + far * (even(target, source) + *out * shrink - kept);
        }
    }
    all
}

/// Turns the numbers of a square matrix into weights whose rows and columns
/// add up to about one: a softmax of each row, and then the columns and the
/// rows divided by their sums in turn, ending with the columns.
fn sinkhorn(matrix: &mut [f32], n: usize, rounds: usize, eps: f32) {
    for row in matrix.chunks_exact_mut(n) {
        let top = row.iter().fold(f32::NEG_INFINITY, |top, &v| top.max(v));
        row.iter_mut()
            .for_each(|value| *value = (*value - top).exp());
        let share = 1.0 / row.iter().sum::<f32>();
        row.iter_mut()
            .for_each(|value| *value = *value * share + eps);
    }
    for round in 0..rounds {
        if round > 0 {
            for row in matrix.chunks_exact_mut(n) {
                let share = 1.0 / row.iter().fold(eps, |sum, value| sum + value);
                row.iter_mut().for_each(|value| *value *= share);
            }
        }
        for column in 0..n {
            let mut sum = eps;
            for value in matrix[column..].iter().step_by(n) {
                sum += value;
            }
            let share = 1.0 / sum;
            for value in matrix[column..].iter_mut().step_by(n) {
                *value *= share;
            }
        }
    }
}

/// Adds the output `h` of a half of a block to a token's streams, which mix
/// as it does. `weights` are what [`settle`] made of the half's map. `far` is
/// as in [`helmert`].
fn join(hyper: &Hyper, far: f32, weights: &[f32], h: &[f32], streams: &mut [f32]) {
    /// Columns that mix at once, few enough to stay in registers and the
    /// nearest cache.
    const COLUMNS: usize = 64;
    let (d, n) = (h.len(), hyper.streams);
    let write = &weights[n..2 * n];
    let made;
    let (over_sources, mix) = match hyper.mixing {
        Mixing::None => {
            for (stream, &weight) in streams.chunks_exact_mut(d).zip(write) {
                for (value, h) in stream.iter_mut().zip(h) {
                    *value += weight * h;
                }
            }
            return;
        }
        Mixing::Fixed => (true, &weights[2 * n..]),
        Mixing::Sinkhorn { over_sources, .. } => (over_sources, &weights[2 * n..]),
        Mixing::Helmert => {
            made = helmert(&weights[2 * n..], n, far);
            (true, &made[..n * n])
        }
    };
    let mut kept = [[0.0f32; COLUMNS]; MAX_STREAMS];
    for start in (0..d).step_by(COLUMNS) {
        let len = COLUMNS.min(d - start);
        for (stream, kept) in streams.chunks_exact(d).zip(&mut kept) {
            kept[..len].copy_from_slice(&stream[start..start + len]);
        }
        for (target, stream) in streams.chunks_exact_mut(d).enumerate() {
            let out = &mut stream[start..start + len];
            for (out, h) in out.iter_mut().zip(&h[start..]) {
                *out = write[target] * h;
            }
            for (source, kept) in kept[..n].iter().enumerate() {
                let weight = match over_sources {
                    true => mix[target * n + source],
                    false => mix[source * n + target],
                };
                for (out, kept) in out.iter_mut().zip(kept) {
                    *out += weight * kept;
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testing::Rng;

    fn hyper(streams: usize, mixing: Mixing) -> Hyper {
        Hyper {
            streams,
            eps: 1e-6,
            read_floor: 1e-6,
            write_scale: 2.0,
            write_floor: 0.0,
            rank: 0,
            mixing,
            merge: Merge::Mean,
            lagged: false,
        }
    }

    #[test]
    fn mixing_matrices_add_up_to_one_both_ways() {
        let mut rng = Rng(11);
        for n in [2, 4, 7] {
            let start = rng.floats(n * n, -4.0, 4.0);
            let mut matrix = start.clone();
            sinkhorn(&mut matrix, n, 40, 1e-6);
            for index in 0..n {
                let row: f32 = matrix[index * n..(index + 1) * n].iter().sum();
                let column: f32 = matrix[index..].iter().step_by(n).sum();
                assert!((row - 1.0).abs() < 1e-3, "row {index} of {n}: {row}");
                assert!((column - 1.0).abs() < 1e-3, "column {index}: {column}");
            }
            // One round is the softmax of every row and then the columns
            // divided by their sums.
            let mut once = start.clone();
            sinkhorn(&mut once, n, 1, 0.0);
            let mut plain = vec![0.0f64; n * n];
            for (row, out) in start.chunks_exact(n).zip(plain.chunks_exact_mut(n)) {
                let sum: f64 = row.iter().map(|v| (*v as f64).exp()).sum();
                for (out, v) in out.iter_mut().zip(row) {
                    *out = (*v as f64).exp() / sum;
                }
            }
            for column in 0..n {
                let sum: f64 = plain[column..].iter().step_by(n).sum();
                for (got, want) in once[column..]
                    .iter()
                    .step_by(n)
                    .zip(plain[column..].iter().step_by(n))
                {
                    assert!((*got as f64 - want / sum).abs() < 1e-5);
                }
            }
        }
    }

    #[test]
    fn matrices_of_coordinates_add_up_to_one_both_ways() {
        let mut rng = Rng(3);
        for n in [2, 4, 5, 16] {
            let m = n - 1;
            // Small coordinates, and ones that have to be scaled down.
            for reach in [0.05, 3.0] {
                let (z, far) = (rng.floats(m * m, -reach, reach), 0.7f32);
                let matrix = &helmert(&z, n, far)[..n * n];
                for index in 0..n {
                    let row: f32 = matrix[index * n..(index + 1) * n].iter().sum();
                    let column: f32 = matrix[index..].iter().step_by(n).sum();
                    assert!((row - 1.0).abs() < 1e-5, "row {index} of {n}: {row}");
                    assert!((column - 1.0).abs() < 1e-5, "column {index}: {column}");
                }
                assert!(matrix.iter().all(|weight| *weight >= -1e-6));
                // The same in f64, entry by entry.
                let basis = |row: usize, column: usize| -> f64 {
                    let scale = 1.0 / (((column + 1) * (column + 2)) as f64).sqrt();
                    match row {
                        row if row <= column => scale,
                        row if row == column + 1 => -((column + 1) as f64) * scale,
                        _ => 0.0,
                    }
                };
                let entry = |target: usize, source: usize| -> f64 {
                    let products = (0..m * m)
                        .map(|at| basis(target, at / m) * z[at] as f64 * basis(source, at % m));
                    products.sum()
                };
                let even = |target: usize, source: usize| {
                    let own = if target == source { 0.5 } else { 0.0 };
                    own + 0.5 / n as f64
                };
                let pairs = (0..n * n).map(|at| (at / n, at % n));
                let most = pairs
                    .clone()
                    .map(|(t, s)| -entry(t, s) / even(t, s))
                    .fold(0.0, f64::max);
                for ((target, source), got) in pairs.zip(matrix) {
                    let kept = if target == source { 1.0 } else { 0.0 };
                    let whole = even(target, source) + entry(target, source) / (1.0 + most);
                    let want = kept + far as f64 * (whole - kept);
                    assert!((*got as f64 - want).abs() < 1e-5, "{got} is not {want}");
                }
            }
        }
    }

    #[test]
    fn halves_join_every_stream_as_they_mix() {
        let mut rng = Rng(5);
        // Widths that end within a block of columns, and at one.
        for (n, d) in [(4, 64), (4, 150), (3, 7), (2, 1)] {
            for over_sources in [false, true] {
                let mixing = Mixing::Sinkhorn {
                    rounds: 3,
                    eps: 1e-6,
                    limit: 30.0,
                    over_sources,
                };
                let hyper = hyper(n, mixing);
                let weights = rng.floats(hyper.outputs(), -1.0, 1.0);
                let (h, before) = (rng.floats(d, -2.0, 2.0), rng.floats(n * d, -2.0, 2.0));
                let mut after = before.clone();
                join(&hyper, 0.0, &weights, &h, &mut after);
                for target in 0..n {
                    for column in 0..d {
                        let mut want = weights[n + target] as f64 * h[column] as f64;
                        for source in 0..n {
                            let mix = match over_sources {
                                true => weights[2 * n + target * n + source],
                                false => weights[2 * n + source * n + target],
                            };
                            want += mix as f64 * before[source * d + column] as f64;
                        }
                        let got = after[target * d + column] as f64;
                        assert!((got - want).abs() < 1e-5, "{got} is not {want}");
                    }
                }
            }
            // Without mixing, every stream keeps what it has.
            let hyper = hyper(n, Mixing::None);
            let weights = rng.floats(hyper.outputs(), -1.0, 1.0);
            let (h, before) = (rng.floats(d, -2.0, 2.0), rng.floats(n * d, -2.0, 2.0));
            let mut after = before.clone();
            join(&hyper, 0.0, &weights, &h, &mut after);
            for (index, (got, kept)) in after.iter().zip(&before).enumerate() {
                let want = kept + weights[n + index / d] * h[index % d];
                assert!((got - want).abs() < 1e-6);
            }
        }
    }
}
