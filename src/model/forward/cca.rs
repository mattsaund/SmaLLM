//! Compressed convolutional attention (ZAYA1).
//!
//! Queries and keys are convolved over the last positions before they meet,
//! and values come from two positions. From the projections `q`, `k` and `v`
//! of a token, with all heads of `q` and then of `k` as channels:
//!
//! ```text
//! m      = a[0] * (q k)[-1] + a[1] * (q k) + bias      per channel
//! c      = W[0] m[-1] + W[1] m + bias                  per head
//! q      = unit(c + (q + k of its group) / 2)
//! k      = unit(c + mean of those of its group) * temperature
//! v      = first half of v, second half of v[-1]
//! ```
//!
//! `unit` scales a head to the length `sqrt(head size)`. The rest is
//! attention as usual. A token so reads the projections of the two tokens
//! before it, which are kept as the inputs of a short convolution are (see
//! `conv.rs`): per position the channels of `q` and `k`, then the second half
//! of `v`.

use super::{AttentionScratch, LayerRun, Pass, Phase, Query, Target, attend, rotate};
use crate::model::config::{Config, LayerSpec};
use crate::model::weights::{CcaWeights, Linear};

/// Positions before its own that a token reads.
pub(in crate::model) const CCA_ROWS: usize = 2;

/// The channels that the convolutions mix: every head of the queries and the
/// keys.
fn channels(spec: &LayerSpec) -> usize {
    spec.q_dim() + spec.kv_dim()
}

/// Floats kept per position: the channels, then the second half of the
/// values.
pub(in crate::model) fn cca_kept(spec: &LayerSpec) -> usize {
    channels(spec) + spec.kv_dim() / 2
}

/// Buffers of this attention, sized for a full batch. Empty for models
/// without it.
#[derive(Default)]
pub(super) struct CcaScratch {
    /// What the rows before the batch kept, then a row per token.
    history: Vec<f32>,
    /// The first convolution's output, group by group, and in a group the
    /// position before every conversation's first, then its tokens.
    mixed: Vec<f32>,
    /// The second one's two halves, group by group.
    earlier: Vec<f32>,
    current: Vec<f32>,
}

impl CcaScratch {
    /// Buffers for batches of `batch` tokens.
    pub fn new(config: &Config, batch: usize) -> CcaScratch {
        if !config.cca {
            return CcaScratch::default();
        }
        let most = |f: fn(&LayerSpec) -> usize| config.layers.iter().map(f).max().unwrap_or(0);
        let (channels, kept) = (most(channels), most(cca_kept));
        CcaScratch {
            history: vec![0.0; (CCA_ROWS + batch) * kept],
            // Every conversation has a token at least.
            mixed: vec![0.0; 2 * batch * channels],
            earlier: vec![0.0; batch * channels],
            current: vec![0.0; batch * channels],
        }
    }
}

impl Pass<'_, '_> {
    /// Compressed convolutional attention. Reads the normalized inputs in
    /// `h` and leaves the block's output for the active rows at the start of
    /// `h`.
    pub(super) fn cca(
        &mut self,
        run: &LayerRun,
        w: &CcaWeights,
        h: &mut [f32],
        a: &mut AttentionScratch,
        s: &mut CcaScratch,
    ) {
        let (config, rope, spec) = (self.config, self.rope, run.spec);
        let (d, count, n_active) = (config.n_embd, self.count, run.active.len());
        let (q_dim, kv_dim, width) = (spec.q_dim(), spec.kv_dim(), spec.head_dim);
        let (channels, kept, half) = (channels(spec), cca_kept(spec), kv_dim / 2);
        let groups = channels / width;

        let q = &mut a.q[..count * q_dim];
        let k = &mut a.k[..count * kv_dim];
        let v = &mut a.v[..count * kv_dim];
        self.multiply(
            &h[..count * d],
            d,
            &mut [
                Target::new(&w.q, &mut *q),
                Target::new(&w.k, &mut *k),
                Target::new(&w.v, &mut *v),
            ],
        );
        self.lap(Phase::Project);

        // Every conversation's rows go after what its earlier ones kept, and
        // through the first convolution. A later conversation's rows take the
        // place of the last rows of the one before it.
        let steps = count + self.parts.len();
        let mixed = &mut s.mixed[..groups * steps * width];
        let mut step = 0;
        for part in self.parts.iter_mut() {
            let tokens = part.rows.clone();
            let rows = tokens.start * kept..(CCA_ROWS + tokens.end) * kept;
            let history = &mut s.history[rows];
            let (before, fresh) = history.split_at_mut(CCA_ROWS * kept);
            let conv = &mut part.context.conv;
            conv.read(run.index, part.first_position, before);
            for (row, token) in fresh.chunks_exact_mut(kept).zip(tokens.clone()) {
                row[..q_dim].copy_from_slice(&q[token * q_dim..(token + 1) * q_dim]);
                row[q_dim..channels].copy_from_slice(&k[token * kv_dim..(token + 1) * kv_dim]);
                let delayed = token * kv_dim + half..(token + 1) * kv_dim;
                row[channels..].copy_from_slice(&v[delayed]);
            }
            for (at, pair) in history.windows(2 * kept).step_by(kept).enumerate() {
                let (earlier, current) = pair.split_at(kept);
                for group in 0..groups {
                    let out = &mut mixed[(group * steps + step + at) * width..][..width];
                    for (element, out) in out.iter_mut().enumerate() {
                        let c = group * width + element;
                        *out = earlier[c] * w.conv[2 * c]
                            + current[c] * w.conv[2 * c + 1]
                            + w.conv_bias[c];
                    }
                }
            }
            conv.write(run.index, part.first_position, tokens.len(), history);
            // The second half of the values moves one token on.
            for token in tokens.clone().rev() {
                let row = token - tokens.start + CCA_ROWS - 1;
                let delayed = &history[row * kept + channels..][..half];
                v[token * kv_dim + half..(token + 1) * kv_dim].copy_from_slice(delayed);
            }
            step += tokens.len() + 1;
        }

        // The second convolution: two matrices per group, one for the
        // position before and one for the position itself.
        let of = |matrices: usize, group: usize| Linear {
            matrix: w.groups,
            first_row: (matrices * groups + group) * width,
            rows: width,
            bias: None,
        };
        let linears: Vec<[Linear; 2]> = (0..groups).map(|g| [of(0, g), of(1, g)]).collect();
        let mut targets = Vec::with_capacity(2 * groups * self.parts.len());
        let size = count * channels;
        let (mut earlier, mut current) = (&mut s.earlier[..size], &mut s.current[..size]);
        for (group, [before, own]) in linears.iter().enumerate() {
            let mut step = group * steps;
            for part in self.parts.iter() {
                let n = part.rows.len();
                let (first, rest) = std::mem::take(&mut earlier).split_at_mut(n * width);
                let (second, others) = std::mem::take(&mut current).split_at_mut(n * width);
                (earlier, current) = (rest, others);
                targets.push(Target {
                    linear: before,
                    out: first,
                    inputs: Some(step..step + n),
                });
                targets.push(Target {
                    linear: own,
                    out: second,
                    inputs: Some(step + 1..step + 1 + n),
                });
                step += n + 1;
            }
        }
        self.multiply(mixed, width, &mut targets);
        drop(targets);
        self.lap(Phase::Project);

        // Each head joins what the query and the key of its group have in
        // common, and is scaled to a fixed length. Then positions.
        let convolved = |group: usize, token: usize, element: usize| {
            let at = (group * count + token) * width + element;
            s.earlier[at] + s.current[at] + w.groups_bias[group * width + element]
        };
        let shared = spec.n_head / spec.n_head_kv;
        let length = (width as f32).sqrt();
        let unit = |head: &mut [f32], factor: f32| {
            let sum: f32 = head.iter().map(|value| value * value).sum();
            let scale = length / sum.sqrt().max(1e-6) * factor;
            head.iter_mut().for_each(|value| *value *= scale);
        };
        for part in self.parts.iter_mut() {
            for token in part.rows.clone() {
                let q = &mut q[token * q_dim..(token + 1) * q_dim];
                let k = &mut k[token * kv_dim..(token + 1) * kv_dim];
                let angles = rope.row(run.index, token);
                let query_groups = q.chunks_exact_mut(shared * width);
                for (group, (queries, key)) in
                    query_groups.zip(k.chunks_exact_mut(width)).enumerate()
                {
                    for head in queries.chunks_exact_mut(width) {
                        for (q, k) in head.iter_mut().zip(key.iter()) {
                            *q = (*q + k) * 0.5;
                        }
                    }
                    key.fill(0.0);
                    for head in queries.chunks_exact(width) {
                        key.iter_mut().zip(head).for_each(|(k, q)| *k += q);
                    }
                    for (element, k) in key.iter_mut().enumerate() {
                        *k = *k / shared as f32 + convolved(spec.n_head + group, token, element);
                    }
                    unit(key, w.temperature[group]);
                    rotate(&mut key[..spec.rope_dims], angles, config.rope);
                    for (head, query) in queries.chunks_exact_mut(width).enumerate() {
                        for (element, q) in query.iter_mut().enumerate() {
                            *q += convolved(group * shared + head, token, element);
                        }
                        unit(query, 1.0);
                        rotate(&mut query[..spec.rope_dims], angles, config.rope);
                    }
                }
                let position = part.position(token);
                let value = &v[token * kv_dim..(token + 1) * kv_dim];
                part.context.kv.write(run.index, position, k, value);
            }
        }
        self.lap(Phase::Rotate);
        if n_active == 0 {
            return;
        }

        let out = &mut a.attended[..n_active * q_dim];
        let queries = &q[run.active.start * q_dim..run.active.end * q_dim];
        let query = Query {
            window: spec.window,
            ..Query::plain(queries, run.active.start)
        };
        attend(
            &self.engine,
            self.parts,
            run.index,
            spec,
            &query,
            &a.slots,
            out,
        );
        self.lap(Phase::Attention);
        let projected = &mut h[..n_active * d];
        self.multiply(out, q_dim, &mut [Target::new(&w.out, projected)]);
        self.lap(Phase::AttentionOut);
    }
}
