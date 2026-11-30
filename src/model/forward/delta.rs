//! Gated delta nets: linear attention with a state that forgets and is
//! corrected (Qwen3-Next, Qwen3.5).
//!
//! A block projects the normalized hidden state `h` to queries, keys and
//! values, and runs each of their channels through a short convolution over
//! the last few positions. Each head keeps a square matrix `S`, which maps
//! keys to values. A token first decays it, then moves what it answers for
//! the token's key toward the token's value, and then reads it with the
//! token's query:
//!
//! ```text
//! q k v  = silu(conv(h * Wqkv))            q and k of unit length per head
//! S      = S * exp(a * softplus(h * Walpha + bias))
//! S      = S + beta * (v - S k) k^T        beta = sigmoid(h * Wbeta)
//! y      = S q / sqrt(width)
//! mix    = norm(y) * silu(h * Wz) * Wout
//! ```
//!
//! The scan is sequential over positions but independent between heads, so
//! the threads split it by heads, and each runs every token of the batch
//! through its heads one at a time. A head's matrix, 64 KB at a width of
//! 128, then stays in the core's cache.
//!
//! The state lives in the session's [`RecurrentState`]: per block, the
//! convolution's inputs at the last `conv_kernel - 1` positions, then each
//! head's matrix, one row per element of the value.
//!
//! [`RecurrentState`]: crate::model::recurrent::RecurrentState

use std::ops::Range;

use super::mamba::{active_rows, convolve_part, softplus, split};
use super::{LayerRun, Pass, Phase, SharedOutput, rms_norm_in_place};
use crate::kernels::Kernels;
use crate::model::config::{DeltaNet, Mixer};
use crate::model::matmul::Target;
use crate::model::weights::{DeltaGates, DeltaWeights};
use crate::threads::ThreadPool;

/// Buffers of the delta nets, sized for a full batch. Empty for models
/// without them.
#[derive(Default)]
pub(super) struct DeltaScratch {
    /// The convolution's inputs: the saved ones, then one row per token.
    history: Vec<f32>,
    /// Its output, one row per token: queries, keys, values.
    signal: Vec<f32>,
    /// What each head's decay and correction are made of, two per head and
    /// token: betas of all heads, then alphas. Then the same once more, for
    /// models that store them in another order.
    gates: Vec<f32>,
    ordered: Vec<f32>,
    /// The output gate of each active token, then the gated output.
    z: Vec<f32>,
    /// The scan's output for each active token.
    y: Vec<f32>,
}

impl DeltaScratch {
    /// Buffers for batches of `batch` tokens through blocks of this shape.
    pub fn new(shape: &DeltaNet, batch: usize) -> DeltaScratch {
        let (rows, channels) = (shape.conv_kernel - 1, shape.conv_channels());
        DeltaScratch {
            history: vec![0.0; (rows + batch) * channels],
            signal: vec![0.0; batch * channels],
            gates: vec![0.0; batch * 2 * shape.heads],
            ordered: vec![0.0; batch * 2 * shape.heads],
            z: vec![0.0; batch * shape.value_dim()],
            y: vec![0.0; batch * shape.value_dim()],
        }
    }
}

impl Pass<'_, '_> {
    /// A gated delta net. Reads the normalized inputs in `h`, folds every
    /// token into the block's state, and leaves the block's output for the
    /// active rows at the start of `h`.
    pub(super) fn delta_net(
        &mut self,
        run: &LayerRun,
        w: &DeltaWeights,
        h: &mut [f32],
        s: &mut DeltaScratch,
    ) {
        let Mixer::DeltaNet(shape) = run.spec.mixer else {
            unreachable!("delta weights belong to a delta net");
        };
        let (kernels, pool) = (self.engine.kernels, self.engine.pool);
        let (d, eps) = (self.config.n_embd, self.config.norm_eps);
        let (count, n_active) = (self.count, run.active.len());
        let (rows, channels, heads) = (shape.conv_kernel - 1, shape.conv_channels(), shape.heads);
        let value_dim = shape.value_dim();

        // The queries, keys and values of every token go into the
        // convolution's history, after the saved inputs. The state needs
        // the gates of every token too, the output gate only active ones.
        let history = &mut s.history[..(rows + count) * channels];
        let gates = &mut s.gates[..count * 2 * heads];
        let z = &mut s.z[..n_active * value_dim];
        let mut kept = vec![Target::new(&w.qkv, &mut history[rows * channels..])];
        let (betas, alphas) = gates.split_at_mut(count * heads);
        match &w.gates {
            DeltaGates::Apart(beta, alpha) => {
                kept.push(Target::new(beta, betas));
                kept.push(Target::new(alpha, alphas));
            }
            DeltaGates::Grouped(both) => {
                kept.push(Target::new(both, &mut s.ordered[..count * 2 * heads]));
            }
        }
        self.project(h, run, kept, vec![Target::new(&w.z, &mut *z)]);
        self.lap(Phase::Project);
        if let DeltaGates::Grouped(_) = &w.gates {
            // Each key head's betas, then its alphas.
            let per_key = heads / shape.key_heads;
            for (token, row) in s.ordered[..count * 2 * heads]
                .chunks_exact(2 * heads)
                .enumerate()
            {
                for (group, both) in row.chunks_exact(2 * per_key).enumerate() {
                    let at = token * heads + group * per_key;
                    s.gates[at..at + per_key].copy_from_slice(&both[..per_key]);
                    let at = count * heads + at;
                    s.gates[at..at + per_key].copy_from_slice(&both[per_key..]);
                }
            }
        }

        let signal = &mut s.signal[..count * channels];
        for part in self.parts.iter_mut() {
            let state = part.context.recurrent.block(run.index);
            let kernel = (&w.conv[..], &w.conv_bias[..]);
            let conv_state = &mut state[..rows * channels];
            convolve_part(pool, &part.rows, history, kernel, conv_state, signal);
        }

        // Queries and keys have unit length per head.
        let key_width = 2 * shape.key_heads * shape.width;
        for row in signal.chunks_exact_mut(channels) {
            for head in row[..key_width].chunks_exact_mut(shape.width) {
                let scale = 1.0 / (kernels.sum_squares(head) + eps).sqrt();
                head.iter_mut().for_each(|value| *value *= scale);
            }
        }
        let (betas, alphas) = s.gates[..count * 2 * heads].split_at(count * heads);
        let y = &mut s.y[..n_active * value_dim];
        for part in self.parts.iter_mut() {
            let tokens = part.rows.clone();
            let of = |width: usize| tokens.start * width..tokens.end * width;
            let (active, outputs) = active_rows(&tokens, &run.active);
            let scan = Scan {
                kernels,
                shape,
                signal: &signal[of(channels)],
                betas: &betas[of(heads)],
                alphas: &alphas[of(heads)],
                rates: &w.rates,
                alpha_bias: &w.alpha_bias,
                count: tokens.len(),
                active,
            };
            let state = &mut part.context.recurrent.block(run.index)[rows * channels..];
            let y = &mut y[outputs.start * value_dim..outputs.end * value_dim];
            scan.run(pool, state, y);
        }

        // The output of each head, normalized, under the SiLU of z.
        for head in y.chunks_exact_mut(shape.width) {
            rms_norm_in_place(kernels, head, &w.norm, eps);
        }
        kernels.silu_mul(z, y);
        self.lap(Phase::Attention);
        self.multiply(
            z,
            value_dim,
            &mut [Target::new(&w.out, &mut h[..n_active * d])],
        );
        self.lap(Phase::AttentionOut);
    }
}

/// What a scan over one batch reads. Every thread shares it.
struct Scan<'a> {
    kernels: &'static Kernels,
    shape: DeltaNet,
    /// The convolved queries, keys and values of every token.
    signal: &'a [f32],
    /// Each head's correction and decay for every token, before the sigmoid
    /// and the softplus.
    betas: &'a [f32],
    alphas: &'a [f32],
    /// Each head's decay rate, negative, and the bias on its alphas.
    rates: &'a [f32],
    alpha_bias: &'a [f32],
    /// Tokens in the batch.
    count: usize,
    /// Tokens whose output is wanted.
    active: Range<usize>,
}

impl Scan<'_> {
    /// Runs every token through every head's matrix in `state`, and writes
    /// the active tokens' outputs to `y`.
    fn run(&self, pool: &ThreadPool, state: &mut [f32], y: &mut [f32]) {
        let shape = self.shape;
        let (width, heads, value_dim) = (shape.width, shape.heads, shape.value_dim());
        let (channels, key_dim) = (shape.conv_channels(), shape.key_heads * shape.width);
        let matrix = width * width;
        let scale = 1.0 / (width as f32).sqrt();
        let states = SharedOutput(state.as_mut_ptr());
        let outputs = SharedOutput(y.as_mut_ptr());
        split(pool, heads, 2 * self.count * matrix, &|range| {
            for head in range {
                // SAFETY: each piece updates the matrices of its own heads,
                // and writes their outputs only.
                let state = unsafe { states.slice(head * matrix, matrix) };
                let key_head = shape.key_head(head) * width;
                for token in 0..self.count {
                    let signal = &self.signal[token * channels..(token + 1) * channels];
                    let q = &signal[key_head..key_head + width];
                    let k = &signal[key_dim + key_head..][..width];
                    let v = &signal[2 * key_dim + head * width..][..width];
                    let beta = 1.0 / (1.0 + (-self.betas[token * heads + head]).exp());
                    let alpha = self.alphas[token * heads + head] + self.alpha_bias[head];
                    let decay = (self.rates[head] * softplus(alpha)).exp();
                    let mut out = match self.active.contains(&token) {
                        true => {
                            let at = (token - self.active.start) * value_dim + head * width;
                            // SAFETY: as above.
                            Some(unsafe { outputs.slice(at, width) })
                        }
                        false => None,
                    };
                    for (index, (row, &v)) in state.chunks_exact_mut(width).zip(v).enumerate() {
                        let known = decay * self.kernels.dot(row, k);
                        let gain = beta * (v - known);
                        let read = self.kernels.scan_row(row, k, q, decay, gain);
                        if let Some(out) = &mut out {
                            out[index] = read * scale;
                        }
                    }
                }
            }
        });
    }
}
