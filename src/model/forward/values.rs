//! Attention values that are more than a projection of what a block reads.
//!
//! - Ricursive: the projection reads a blend of the token's embedding and the
//!   block's input, `x0 + (h - x0) * mix`, with a learned mix per block.
//! - Limite: an embedding of the token made for this joins the values. A gate
//!   per key/value head scales it. And each head's output loses its part
//!   along the token's own value (exclusive self-attention).
//! - K2 Horizon: a router picks a few experts for each token, and the values
//!   are their projections, through a SiLU, summed with the router's weights.
//! - Quark: parts of the first block's values for the same token join those
//!   of every other block, `v[g] * gate[g] + sum(v0[h] * part[g][h])` for its
//!   head `g`. What the block reads makes the gates and the parts.

use super::mixture::{group_by_expert, multiply_by_experts};
use super::{LayerRun, Pass, Phase, Target, choose, read_row};
use crate::kernels::exp_approx;
use crate::model::config::{Config, LayerSpec};
use crate::model::weights::{FirstValues, Linear, MixerWeights, ValueExperts, Values, Weights};

/// Buffers of the values of one batch. Empty for models whose values are
/// plain projections.
#[derive(Default)]
pub(super) struct ValueScratch {
    /// What joins the values from outside of the blocks, one row per token:
    /// the embeddings as the first block reads them, or the value embeddings.
    embedded: Vec<f32>,
    /// What the value projection reads (Ricursive).
    input: Vec<f32>,
    /// A gate per token and key/value head (Limite).
    gates: Vec<f32>,
    /// The values of the first block, one row per token of the batch (Quark).
    first: Vec<f32>,
    /// The gates of a later block for each token, and the parts of those
    /// values that it takes.
    parts: Vec<f32>,
    experts: ExpertScratch,
}

/// Buffers of routed values. Empty for models without them.
#[derive(Default)]
struct ExpertScratch {
    /// The router's scores, one row per token.
    scores: Vec<f32>,
    taken: Vec<bool>,
    /// Each token's experts and weights.
    chosen: Vec<(usize, f32)>,
    /// The same sorted by expert: the token, and its weight for the expert.
    pairs: Vec<(usize, f32)>,
    /// Where each expert's pairs end, then the next free place of each.
    places: Vec<usize>,
    /// The input of every pair, and what its expert makes of it.
    inputs: Vec<f32>,
    outputs: Vec<f32>,
}

impl ValueScratch {
    /// Buffers for batches of `batch` tokens.
    pub fn new(config: &Config, weights: &Weights, batch: usize) -> ValueScratch {
        let mut scratch = ValueScratch::default();
        let d = config.n_embd;
        for (layer, spec) in weights.layers.iter().zip(&config.layers) {
            let MixerWeights::Attention(attention) = &layer.mixer else {
                continue;
            };
            match attention.values.as_deref() {
                Some(Values::Residual(_)) => {
                    scratch.embedded.resize(batch * d, 0.0);
                    scratch.input.resize(batch * d, 0.0);
                }
                Some(Values::Embedded(_)) => {
                    scratch.embedded.resize(batch * spec.kv_dim(), 0.0);
                    scratch.gates.resize(batch * spec.n_head_kv, 0.0);
                }
                Some(Values::Experts(experts)) => {
                    let pairs = batch * experts.routing.used;
                    let s = &mut scratch.experts;
                    s.scores.resize(batch * experts.routing.count, 0.0);
                    s.inputs.resize(pairs * d, 0.0);
                    s.outputs.resize(pairs * spec.kv_dim(), 0.0);
                }
                Some(Values::First) => scratch.first.resize(batch * spec.kv_dim(), 0.0),
                Some(Values::AfterFirst(first)) => {
                    let len = scratch.parts.len().max(batch * first.parts.rows);
                    scratch.parts.resize(len, 0.0);
                }
                None => {}
            }
        }
        scratch
    }
}

impl Pass<'_, '_> {
    /// Reads what joins the values from outside of the blocks, for every
    /// token of the batch. `x` holds the embeddings.
    pub(super) fn start_values(&mut self, x: &[f32], s: &mut ValueScratch) {
        if s.embedded.is_empty() {
            return;
        }
        match &self.weights.extras.value_embd {
            Some(matrix) => {
                let tokens = self.parts.iter().flat_map(|part| part.tokens);
                for (row, &token) in s.embedded.chunks_exact_mut(matrix.cols).zip(tokens) {
                    read_row(self.engine.map, matrix, token as usize, row);
                }
            }
            None => s.embedded[..x.len()].copy_from_slice(x),
        }
    }

    /// Makes or completes the values `v` of the rows that a block reads.
    /// `project` is the value projection, where there is one, and `h` the
    /// normalized input.
    pub(super) fn values(
        &mut self,
        run: &LayerRun,
        values: &Values,
        project: Option<&Linear>,
        h: &[f32],
        v: &mut [f32],
        s: &mut ValueScratch,
    ) {
        let d = self.config.n_embd;
        let rows = run.inputs.clone();
        let h = &h[rows.start * d..rows.end * d];
        match values {
            Values::Residual(mix) => {
                let input = &mut s.input[..h.len()];
                let embedded = &s.embedded[rows.start * d..rows.end * d];
                for ((out, h), x0) in input.iter_mut().zip(h).zip(embedded) {
                    *out = x0 + (h - x0) * mix;
                }
                let project = project.expect("the blend goes through a projection");
                self.multiply(input, d, &mut [Target::new(project, v)]);
            }
            Values::Embedded(gate) => {
                let (heads, kv_dim) = (gate.rows, run.spec.kv_dim());
                let gates = &mut s.gates[..rows.len() * heads];
                self.multiply(h, d, &mut [Target::new(gate, &mut *gates)]);
                let embedded = &s.embedded[rows.start * kv_dim..rows.end * kv_dim];
                let width = kv_dim / heads;
                let parts = v.chunks_exact_mut(width).zip(embedded.chunks_exact(width));
                for ((value, embedded), gate) in parts.zip(gates) {
                    let scale = 1.0 / (1.0 + (-*gate).exp());
                    self.engine.kernels.axpy(scale, embedded, value);
                }
            }
            Values::Experts(experts) => self.routed_values(experts, run.spec, h, v, s),
            Values::First => {
                let kv_dim = run.spec.kv_dim();
                s.first[rows.start * kv_dim..rows.end * kv_dim].copy_from_slice(v);
            }
            Values::AfterFirst(first) => self.first_values(run, first, h, v, s),
        }
        self.lap(Phase::Project);
    }

    /// Scales the values of each head, and adds what they take from those of
    /// the first block.
    fn first_values(
        &mut self,
        run: &LayerRun,
        w: &FirstValues,
        h: &[f32],
        v: &mut [f32],
        s: &mut ValueScratch,
    ) {
        let (d, kernels) = (self.config.n_embd, self.engine.kernels);
        let (heads, width) = (run.spec.n_head_kv, run.spec.head_dim);
        let parts = &mut s.parts[..run.inputs.len() * w.parts.rows];
        self.multiply(h, d, &mut [Target::new(&w.parts, &mut *parts)]);
        let scale = 1.0 / (d as f32).sqrt();
        let first_dim = w.heads * width;
        let first = &s.first[run.inputs.start * first_dim..];
        let rows = v.chunks_exact_mut(heads * width);
        let rows = rows.zip(first.chunks_exact(first_dim));
        for ((v, first), parts) in rows.zip(parts.chunks_exact(w.parts.rows)) {
            let (gates, parts) = parts.split_at(heads);
            let taken = parts.chunks_exact(w.heads);
            let taken = taken.zip(w.always.chunks_exact(w.heads));
            for ((value, gate), taken) in v.chunks_exact_mut(width).zip(gates).zip(taken) {
                let gate = 2.0 / (1.0 + (-gate * scale).exp());
                value.iter_mut().for_each(|value| *value *= gate);
                let taken = taken.0.iter().zip(taken.1);
                for (first, (part, always)) in first.chunks_exact(width).zip(taken) {
                    kernels.axpy((part * scale).tanh() + always, first, value);
                }
            }
        }
    }

    /// Values from experts. The tokens are sorted by expert, and every expert
    /// in use runs in one multiply, each on its own tokens.
    fn routed_values(
        &mut self,
        w: &ValueExperts,
        spec: &LayerSpec,
        h: &[f32],
        v: &mut [f32],
        s: &mut ValueScratch,
    ) {
        let s = &mut s.experts;
        let (kernels, d, kv_dim) = (self.engine.kernels, self.config.n_embd, spec.kv_dim());
        let (count, used) = (w.routing.count, w.routing.used);
        let rows = h.len() / d;
        let scores = &mut s.scores[..rows * count];
        self.multiply(h, d, &mut [Target::new(&w.router, &mut *scores)]);
        s.chosen.clear();
        for row in scores.chunks_exact_mut(count) {
            let bias = w.choice_bias.as_deref();
            let taken = &mut s.taken;
            choose(kernels, &w.routing, bias, None, row, taken, &mut s.chosen);
        }

        // Sort the pairs of token and expert by expert.
        let groups = group_by_expert(&s.chosen, count, used, &mut s.places, &mut s.pairs);
        let total = s.pairs.len();
        let inputs = &mut s.inputs[..total * d];
        for (input, (row, _)) in inputs.chunks_exact_mut(d).zip(&s.pairs) {
            input.copy_from_slice(&h[row * d..(row + 1) * d]);
        }
        let outputs = &mut s.outputs[..total * kv_dim];
        multiply_by_experts(
            &self.engine,
            self.acts,
            &w.experts,
            &groups,
            inputs,
            outputs,
        );

        v[..rows * kv_dim].fill(0.0);
        for (output, &(row, weight)) in outputs.chunks_exact(kv_dim).zip(&s.pairs) {
            let value = &mut v[row * kv_dim..(row + 1) * kv_dim];
            for (value, &x) in value.iter_mut().zip(output) {
                *value += x / (1.0 + exp_approx(-x)) * weight;
            }
        }
    }
}

/// Takes from each head's output its part along the token's own value, as
/// much of it as the head's `alpha` says. `out` and `v` hold one row per
/// token.
pub(super) fn exclude_own_value(
    out: &mut [f32],
    v: &[f32],
    spec: &LayerSpec,
    alpha: &[f32],
    eps: f32,
) {
    let (q_dim, kv_dim, width) = (spec.q_dim(), spec.kv_dim(), spec.head_dim);
    let shared = spec.n_head / spec.n_head_kv;
    for (out, v) in out.chunks_exact_mut(q_dim).zip(v.chunks_exact(kv_dim)) {
        let groups = out.chunks_exact_mut(shared * width);
        let alphas = alpha.chunks_exact(shared);
        for ((heads, own), alphas) in groups.zip(v.chunks_exact(width)).zip(alphas) {
            let length = own.iter().map(|value| value * value).sum::<f32>().sqrt();
            let scale = 1.0 / length.max(eps);
            for (head, alpha) in heads.chunks_exact_mut(width).zip(alphas) {
                let along: f32 = head.iter().zip(own).map(|(y, v)| y * v).sum();
                let part = along * scale * alpha * scale;
                for (value, own) in head.iter_mut().zip(own) {
                    *value -= part * own;
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_head_loses_its_part_along_the_own_value() {
        // Two heads share one value of length 5.
        let spec = LayerSpec::plain(2, 1, 2);
        let mut out = [5.0, 10.0, 1.0, 0.0];
        exclude_own_value(&mut out, &[3.0, 4.0], &spec, &[1.0, 0.5], 1e-6);
        // Along (0.6, 0.8): 11 of the first, 0.6 of the second.
        let expected = [5.0 - 6.6, 10.0 - 8.8, 1.0 - 0.18, -0.24];
        for (got, expected) in out.iter().zip(expected) {
            assert!((got - expected).abs() < 1e-5, "{got} vs {expected}");
        }
        // What is left has nothing along the value when alpha is one.
        assert!((out[0] * 3.0 + out[1] * 4.0).abs() < 1e-5);
    }
}
