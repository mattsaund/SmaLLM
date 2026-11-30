//! The blocks of Gemma 3n, which carry several residual streams at once.
//!
//! One stream is active: attention and the feed-forward network read it and
//! add to it. A router looks at it twice in each block. Before the block it
//! mixes the streams into a prediction of each one (`predict`). After the
//! block it decides how far the active stream's change, the innovation,
//! corrects every prediction (`correct`). The other streams also take the
//! block's per-layer input. At the ends of the model, projections make the
//! streams from the embeddings and merge them again.
//!
//! Beside attention runs LAuReL, a learned low-rank residual, and the
//! feed-forward gates of the first layers are sparse: only values far above
//! a token's average pass.

use std::ops::Range;

use super::{
    AttentionScratch, LayerRun, Pass, PerLayerScratch, Phase, add_residual, rms_norm,
    rms_norm_in_place,
};
use crate::model::config::LayerSpec;
use crate::model::matmul::Target;
use crate::model::weights::{Altup, AltupLayer, FeedForward, MixerWeights};

/// Buffers of the streams, sized for a full batch. Empty for models with
/// one.
#[derive(Default)]
pub(super) struct AltupScratch {
    /// Every stream's rows, stream after stream, and their predictions.
    streams: Vec<f32>,
    predictions: Vec<f32>,
    /// The router's inputs, its outputs, and what they decide.
    routed: Vec<f32>,
    modes: Vec<f32>,
    coefs: Vec<f32>,
    /// LAuReL's output, its low-rank form, and the block's active rows.
    laurel: Vec<f32>,
    low: Vec<f32>,
    block: Vec<f32>,
    /// The gate and the output of the per-layer inputs.
    gate: Vec<f32>,
    update: Vec<f32>,
}

impl AltupScratch {
    /// Buffers for batches of `batch` tokens, `d` wide, with per-layer
    /// inputs `per` wide.
    pub fn new(w: &Altup, batch: usize, d: usize, per: usize) -> AltupScratch {
        let n = w.streams();
        let rank = w.layers.iter().map(|l| l.laurel_l.rows).max().unwrap_or(0);
        AltupScratch {
            streams: vec![0.0; n * batch * d],
            predictions: vec![0.0; n * batch * d],
            routed: vec![0.0; batch * d],
            modes: vec![0.0; batch * n],
            coefs: vec![0.0; batch * n * n],
            laurel: vec![0.0; batch * d],
            low: vec![0.0; batch * rank],
            block: vec![0.0; batch * d],
            gate: vec![0.0; batch * per],
            update: vec![0.0; batch * d],
        }
    }
}

/// The session's buffers that a block shares with other models' blocks.
pub(super) struct Buffers<'a> {
    pub h: &'a mut [f32],
    pub attention: &'a mut AttentionScratch,
    pub gate: &'a mut [f32],
    pub up: &'a mut [f32],
    pub per_layer: &'a PerLayerScratch,
}

/// The length of a vector.
fn magnitude(x: &[f32]) -> f32 {
    x.iter().map(|v| v * v).sum::<f32>().sqrt()
}

/// Keeps what stands far above a row's average and drops the rest: what is
/// more than `spread` standard deviations over the mean, less that bar.
pub(super) fn sparsify(row: &mut [f32], spread: f32) {
    let n = row.len() as f32;
    let mean = row.iter().sum::<f32>() / n;
    let squares: f32 = row.iter().map(|v| (v - mean) * (v - mean)).sum();
    let bar = mean + (squares / (n - 1.0)).sqrt() * spread;
    row.iter_mut().for_each(|v| *v = (*v - bar).max(0.0));
}

impl Pass<'_, '_> {
    /// Runs every block on the embeddings in `x`, and leaves the merged
    /// hidden state of the `wanted` rows there.
    pub(super) fn altup(
        &mut self,
        w: &Altup,
        x: &mut [f32],
        s: &mut AltupScratch,
        mut buffers: Buffers<'_>,
        state_end: usize,
        wanted: Range<usize>,
    ) {
        let (d, count, n) = (self.config.n_embd, self.count, w.streams());
        let whole = count * d;
        // The active stream is the embedding, the others projections of it,
        // as long as it is.
        s.streams[..whole].copy_from_slice(&x[..whole]);
        for (linear, stream) in w
            .proj
            .iter()
            .zip(s.streams[whole..].chunks_exact_mut(whole))
        {
            self.multiply(&x[..whole], d, &mut [Target::new(linear, &mut *stream)]);
            for (row, like) in stream.chunks_exact_mut(d).zip(x.chunks_exact(d)) {
                let scale = magnitude(like) / magnitude(row);
                row.iter_mut().for_each(|value| *value *= scale);
            }
        }

        let (layers, specs) = (&self.weights.layers, &self.config.layers);
        for (index, spec) in specs.iter().enumerate() {
            // As in the usual loop: rows matter until the last block that
            // keeps state, then only the wanted ones do.
            let active = match index + 1 < state_end {
                true => 0..count,
                false => wanted.clone(),
            };
            let inputs = match spec.owns_kv() {
                true => 0..count,
                false => active.clone(),
            };
            if inputs.is_empty() {
                continue;
            }
            let run = LayerRun {
                index,
                spec,
                inputs,
                active,
            };
            self.altup_block(&run, &layers[index], &w.layers[index], s, &mut buffers);
        }

        // The streams other than the active one go back through projections
        // of their own, and the average of all is the output.
        let rows = wanted.start * d..wanted.end * d;
        if rows.is_empty() {
            return;
        }
        x[rows.clone()].copy_from_slice(&s.streams[rows.clone()]);
        for (index, linear) in w.unembed.iter().enumerate() {
            let stream = &s.streams[(index + 1) * whole..][rows.clone()];
            let out = &mut s.update[..rows.len()];
            self.multiply(stream, d, &mut [Target::new(linear, &mut *out)]);
            let like = s.streams[rows.clone()].chunks_exact(d);
            for ((row, like), sum) in out
                .chunks_exact(d)
                .zip(like)
                .zip(x[rows.clone()].chunks_exact_mut(d))
            {
                let scale = magnitude(like) / magnitude(row);
                for (sum, value) in sum.iter_mut().zip(row) {
                    *sum += value * scale;
                }
            }
        }
        let share = 1.0 / n as f32;
        x[rows].iter_mut().for_each(|value| *value *= share);
        self.lap(Phase::Logits);
    }

    /// The router's view of the rows in `s.block` or of the active stream's,
    /// whichever `rows` holds: one number per stream and row, in `s.modes`.
    fn altup_route(&mut self, w: &AltupLayer, rows: &[f32], s_modes: &mut [f32], norm: &mut [f32]) {
        let (kernels, d) = (self.engine.kernels, self.config.n_embd);
        let eps = self.config.norm_eps;
        let scale = 1.0 / d as f32;
        for (row, out) in rows.chunks_exact(d).zip(norm.chunks_exact_mut(d)) {
            rms_norm(kernels, row, &w.router_norm, eps, out);
            out.iter_mut().for_each(|value| *value *= scale);
        }
        let norm = &norm[..rows.len()];
        self.multiply(norm, d, &mut [Target::new(&w.router, &mut *s_modes)]);
        s_modes.iter_mut().for_each(|value| *value = value.tanh());
    }

    /// One block, on every stream.
    fn altup_block(
        &mut self,
        run: &LayerRun<'_>,
        layer: &crate::model::weights::Layer,
        w: &AltupLayer,
        s: &mut AltupScratch,
        b: &mut Buffers<'_>,
    ) {
        let config = self.config;
        let kernels = self.engine.kernels;
        let (d, eps, count) = (config.n_embd, config.norm_eps, self.count);
        let (whole, n) = (count * d, w.router.rows);
        let spec: &LayerSpec = &config.layers[run.index];
        let (inputs, n_active) = (run.inputs.clone(), run.active.len());

        // Predictions of every stream, for the rows attention reads.
        let n_inputs = inputs.len();
        let modes = &mut s.modes[..n_inputs * n];
        let source = &s.streams[inputs.start * d..inputs.end * d];
        self.altup_route(w, source, modes, &mut s.routed);
        let coefs = &mut s.coefs[..n_inputs * n * n];
        self.multiply(modes, n, &mut [Target::new(&w.predict, &mut *coefs)]);
        for (row, coefs) in inputs.clone().zip(coefs.chunks_exact(n * n)) {
            for (stream, coefs) in coefs.chunks_exact(n).enumerate() {
                let at = stream * whole + row * d;
                let out = &mut s.predictions[at..at + d];
                out.copy_from_slice(&s.streams[at..at + d]);
                for (other, &coef) in coefs.iter().enumerate() {
                    let at = other * whole + row * d;
                    kernels.axpy(coef, &s.streams[at..at + d], out);
                }
            }
        }
        let attn_norm = layer.attn_norm.as_ref().expect("Gemma 3n has this norm");
        for row in inputs {
            let at = row * d..(row + 1) * d;
            let out = &mut b.h[at.clone()];
            rms_norm(kernels, &s.predictions[at], &attn_norm.gain, eps, out);
        }
        self.lap(Phase::Norm);

        // LAuReL reads what attention reads.
        let active = run.active.start * d..run.active.end * d;
        if n_active > 0 {
            let rank = w.laurel_l.rows;
            let low = &mut s.low[..n_active * rank];
            let laurel = &mut s.laurel[..n_active * d];
            let normed = &b.h[active.clone()];
            self.multiply(normed, d, &mut [Target::new(&w.laurel_l, &mut *low)]);
            self.multiply(low, rank, &mut [Target::new(&w.laurel_r, &mut *laurel)]);
            for (row, own) in laurel.chunks_exact_mut(d).zip(normed.chunks_exact(d)) {
                rms_norm_in_place(kernels, row, &w.laurel_norm, eps);
                for (value, own) in row.iter_mut().zip(own) {
                    *value += own;
                }
            }
        }
        match &layer.mixer {
            MixerWeights::Attention(weights) => self.attention(run, weights, b.h, b.attention),
            _ => unreachable!("Gemma 3n's blocks attend"),
        }
        if n_active == 0 {
            return;
        }

        // Attention and LAuReL join the active stream's prediction, then the
        // feed-forward network does.
        let block = &mut s.block[..n_active * d];
        let h = &mut b.h[..n_active * d];
        block.copy_from_slice(&s.predictions[active.clone()]);
        let post = layer.attn_post_norm.as_deref();
        add_residual((kernels, self.engine.pool), block, h, post, d, eps, 1.0);
        for (value, laurel) in block.iter_mut().zip(&s.laurel) {
            *value = (*value + laurel) * std::f32::consts::FRAC_1_SQRT_2;
        }
        let ffn_norm = layer.ffn_norm.as_ref().expect("Gemma 3n has this norm");
        for (out, row) in h.chunks_exact_mut(d).zip(block.chunks_exact(d)) {
            rms_norm(kernels, row, &ffn_norm.gain, eps, out);
        }
        match &layer.ffn {
            FeedForward::Dense(dense) => self.dense(dense, spec, h, b.gate, b.up),
            _ => unreachable!("Gemma 3n's networks are gated"),
        }
        let post = layer.ffn_post_norm.as_deref();
        add_residual((kernels, self.engine.pool), block, h, post, d, eps, 1.0);

        // How far the active stream came from its prediction corrects every
        // stream, by what the router says.
        let modes = &mut s.modes[..n_active * n];
        self.altup_route(w, block, modes, &mut s.routed);
        let coefs = &mut s.coefs[..n_active * n];
        self.multiply(modes, n, &mut [Target::new(&w.correct, &mut *coefs)]);
        let innovation = &mut s.routed[..n_active * d];
        for ((out, new), old) in innovation
            .iter_mut()
            .zip(&*block)
            .zip(&s.predictions[active.clone()])
        {
            *out = new - old;
        }
        for stream in 0..n {
            let at = stream * whole + active.start..stream * whole + active.end;
            let (out, predicted) = (&mut s.streams[at.clone()], &s.predictions[at]);
            out.copy_from_slice(predicted);
            let rows = out.chunks_exact_mut(d).zip(innovation.chunks_exact(d));
            for ((row, innovation), coefs) in rows.zip(coefs.chunks_exact(n)) {
                kernels.axpy(coefs[stream] + 1.0, innovation, row);
            }
        }

        // The other streams take the block's per-layer input, gated by the
        // active one.
        let per_layer = layer.per_layer.as_ref().expect("Gemma 3n has these");
        let (per, width) = (
            config.per_layer_embd,
            config.per_layer_embd * config.n_layer,
        );
        for ((out, value), scale) in h
            .iter_mut()
            .zip(&s.streams[active.clone()])
            .zip(w.correct_scale.iter().cycle())
        {
            *out = value * scale;
        }
        let gate = &mut s.gate[..n_active * per];
        self.multiply(h, d, &mut [Target::new(&per_layer.gate, &mut *gate)]);
        for (gate, token) in gate.chunks_exact_mut(per).zip(run.active.clone()) {
            let start = token * width + run.index * per;
            kernels.gelu_mul(gate, &b.per_layer.inputs[start..start + per]);
        }
        let update = &mut s.update[..n_active * d];
        self.multiply(gate, per, &mut [Target::new(&per_layer.proj, &mut *update)]);
        for row in update.chunks_exact_mut(d) {
            rms_norm_in_place(kernels, row, &per_layer.post_norm, eps);
        }
        for stream in 1..n {
            let at = stream * whole + active.start..stream * whole + active.end;
            kernels.axpy(1.0, update, &mut s.streams[at]);
        }
        self.lap(Phase::Norm);
    }
}
