//! Engram: what a model has learned of a few tokens in a row, looked up in a
//! table (DeepSeek V4.1, Hy 4 Flash, Qwen 4 Exp).
//!
//! The last few tokens are hashed, two of them, three of them and so on, and
//! each hash picks rows of a table that is larger than the rest of the
//! model. In front of some layers a map of these rows joins every residual
//! stream, as far as a gate lets it:
//!
//! ```text
//! key, value = rows * W
//! s          = sum over the channels of norm(x) * norm(key) * gate / sqrt(d)
//! x         += value * sigmoid(sign(s) * sqrt(|s|))
//! ```
//!
//! Hy 4 Flash normalizes the rows and the value, and adds an offset to each
//! channel's gate. Qwen 4 Exp also convolves what each stream gets with what
//! it got every few positions before, `n` of them, the most tokens that are
//! hashed together:
//!
//! ```text
//! y_t        = value_t * gate_t
//! x_t       += y_t + silu(sum over taps k of w_k * norm(y_(t - k n)))
//! ```

use std::ops::Range;

use super::hyper::HyperScratch;
use super::mamba::convolve_part;
use super::{Pass, Phase, SharedOutput, each_row, read_row, rms_norm_in_place, rms_norm_unit};
use crate::kernels::Kernels;
use crate::model::engram::{EngramLayerWeights, EngramTable};
use crate::model::matmul::Target;
use crate::model::media::is_media;
use crate::tensor::f16::e4m3_to_f32;

/// What Hy 4 Flash's norms divide by at least.
const NORM_EPS: f32 = f32::EPSILON;

/// Buffers of Engram, empty until there is one.
#[derive(Default)]
pub(super) struct EngramScratch {
    /// Each token's rows of the table, side by side.
    rows: Vec<f32>,
    /// Each token's keys, one for every stream, and its value.
    keys: Vec<f32>,
    values: Vec<f32>,
    /// What a convolution reads, rows that were kept and then one for each
    /// token, and what it makes of them.
    history: Vec<f32>,
    convolved: Vec<f32>,
}

impl Pass<'_, '_> {
    /// Adds to the streams of `rows` of the batch what Engram has for the
    /// layer, if it is in front of it.
    pub(super) fn engram(
        &mut self,
        layer: usize,
        rows: Range<usize>,
        streams: &mut HyperScratch,
        s: &mut EngramScratch,
    ) {
        let (config, weights) = (self.config, self.weights);
        let (Some(engram), Some(table)) = (&config.engram, &weights.extras.engram) else {
            return;
        };
        let Some(index) = engram.layers.iter().position(|own| own.layer == layer) else {
            return;
        };
        let (own, w) = (&engram.layers[index], &table.layers[index]);
        let (kernels, map) = (self.engine.kernels, self.engine.map);
        let (d, width, columns) = (config.n_embd, engram.width, engram.columns());
        let (wide, all) = (columns * width, w.key.rows);

        // The rows of every token. Nothing stands for some tokens, which
        // take nothing from the table.
        s.rows.resize(rows.len() * wide, 0.0);
        let (mut picked, mut known) = (Vec::new(), vec![true; rows.len()]);
        // Rows of media pass through untouched, as the models' codes shut
        // their gates (DeepSeek V4.1, Hy 4 Flash).
        let mut media = vec![false; rows.len()];
        let mut before: Vec<u32> = Vec::new();
        for part in self.parts.iter() {
            let first = rows.start.max(part.rows.start);
            for row in first..rows.end.min(part.rows.end) {
                let at = row - part.rows.start;
                // The few tokens before this one, from the batch or earlier.
                before.clear();
                let earlier = &part.context.tokens;
                let missing = engram.tokens.saturating_sub(at);
                before.extend(&earlier[earlier.len().saturating_sub(missing)..]);
                before.extend(&part.tokens[at.saturating_sub(engram.tokens)..at]);
                let known = &mut known[row - rows.start];
                *known = engram.hash(own, part.tokens[at], &before, &mut picked);
                media[row - rows.start] = is_media(part.tokens[at]);
                let out = &mut s.rows[(row - rows.start) * wide..][..wide];
                for (&number, out) in picked.iter().zip(out.chunks_exact_mut(width)) {
                    match &table.table {
                        EngramTable::Rows(matrix) => read_row(map, matrix, number, out),
                        EngramTable::Bytes(start) => {
                            let bytes = &map.as_slice()[start + number * width..][..width];
                            for (out, &byte) in out.iter_mut().zip(bytes) {
                                *out = e4m3_to_f32(byte);
                            }
                        }
                    }
                }
                if table.scale != 1.0 {
                    out.iter_mut().for_each(|value| *value *= table.scale);
                }
                if let Some(norms) = &w.norms {
                    for (row, gain) in out
                        .chunks_exact_mut(width)
                        .zip(norms.rows.chunks_exact(width))
                    {
                        rms_norm_in_place(kernels, row, gain, NORM_EPS);
                    }
                }
            }
        }
        s.keys.resize(rows.len() * all, 0.0);
        s.values.resize(rows.len() * d, 0.0);
        let mut maps = [
            Target::new(&w.key, &mut s.keys),
            Target::new(&w.value, &mut s.values),
        ];
        self.multiply(&s.rows, wide, &mut maps);

        let eps = match w.norms {
            Some(_) => NORM_EPS,
            None => config.norm_eps,
        };
        // A layer with a convolution keeps its part for every token, so these
        // are all rows of the batch. Those kept from before come first.
        let (pool, count) = (self.engine.pool, rows.len());
        let kept = engram.kept() * all;
        let wanted = if w.conv.is_some() { all } else { 0 };
        s.history.resize(kept + count * wanted, 0.0);
        s.convolved.resize(count * wanted, 0.0);
        let streams = streams.rows(rows, all);
        let shared = [
            &mut *streams,
            &mut s.keys[..],
            &mut s.values[..],
            &mut s.history[..],
        ]
        .map(|buffer| SharedOutput(buffer.as_mut_ptr()));
        each_row(pool, count, all, &|row| {
            if media[row] || !known[row] && w.norms.is_some() {
                return;
            }
            // SAFETY: all of them hold a row for each token, after those kept
            // in the last, and each goes to one thread.
            let [streams, keys, value, normed] = unsafe {
                [
                    shared[0].slice(row * all, all),
                    shared[1].slice(row * all, all),
                    shared[2].slice(row * d, d),
                    shared[3].slice(kept + row * wanted, wanted),
                ]
            };
            join(kernels, w, eps, (keys, value), streams, normed);
        });
        if let Some(conv) = &w.conv {
            for part in self.parts.iter_mut() {
                let state = part.context.recurrent.block(layer);
                let (_, state) = state.split_at_mut(state.len() - kept);
                let kernel = (&conv.kernel[..], &conv.bias[..]);
                let (history, out) = (&mut s.history, &mut s.convolved);
                convolve_part(pool, &part.rows, history, kernel, engram.tokens, state, out);
            }
            for (value, added) in streams.iter_mut().zip(&s.convolved) {
                *value += added;
            }
        }
        self.lap(Phase::Embed);
    }
}

/// Adds a token's value to its streams by the gates that its keys give them.
/// What a convolution reads of that goes to `normed`.
fn join(
    kernels: &Kernels,
    w: &EngramLayerWeights,
    eps: f32,
    (keys, value): (&mut [f32], &mut [f32]),
    streams: &mut [f32],
    normed: &mut [f32],
) {
    let d = value.len();
    let square = match w.conv {
        Some(_) => kernels.sum_squares(value) / d as f32,
        None => 0.0,
    };
    if let Some(norms) = &w.norms {
        rms_norm_in_place(kernels, value, &norms.value, eps);
    }
    for (index, (stream, key)) in streams
        .chunks_exact_mut(d)
        .zip(keys.chunks_exact_mut(d))
        .enumerate()
    {
        let of_stream = index * d..(index + 1) * d;
        // The stream is normalized on the way, and the key in its place.
        rms_norm_unit(kernels, key, eps);
        for (key, gate) in key.iter_mut().zip(&w.gate[of_stream.clone()]) {
            *key *= gate;
        }
        let norm = 1.0 / (kernels.sum_squares(stream) / d as f32 + eps).sqrt();
        let dot = kernels.dot(stream, key) * norm / (d as f32).sqrt();
        let root = dot.abs().max(1e-6).sqrt().copysign(dot);
        let gate = 1.0 / (1.0 + (-root).exp());
        match &w.norms {
            None => kernels.axpy(gate, value, stream),
            Some(norms) => {
                let channels = stream.iter_mut().zip(&*value);
                for ((x, value), offset) in channels.zip(&norms.offset[of_stream.clone()]) {
                    *x += value * (gate + offset);
                }
            }
        }
        if let Some(conv) = &w.conv {
            let scale = gate / (gate * gate * square + eps).sqrt();
            let gains = value.iter().zip(&conv.norm[of_stream.clone()]);
            for (out, (value, gain)) in normed[of_stream].iter_mut().zip(gains) {
                *out = value * scale * gain;
            }
        }
    }
}
