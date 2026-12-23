//! Lightning attention: linear attention whose state forgets at a fixed rate
//! (MiniMax-01).
//!
//! A block projects the normalized hidden state `h` to queries, keys and
//! values, through a SiLU. Each head keeps a square matrix `S` that maps keys
//! to values. A token decays it, adds what its key maps to, and reads it with
//! its query:
//!
//! ```text
//! q k v  = silu(h * Wqkv)
//! S      = S * decay + v k^T               a fixed decay per head and layer
//! y      = S q
//! mix    = (norm(y) * sigmoid(h * Wg)) * Wout
//! ```
//!
//! llama.cpp computes a batch at once, with a matrix of decays between its
//! tokens. Token by token is the same sum, and takes the kernel that the
//! other scans use. The threads split the heads (see `delta.rs`).
//!
//! The state lives in the session's [`RecurrentState`]: each head's matrix,
//! one row per element of the value.
//!
//! [`RecurrentState`]: crate::model::recurrent::RecurrentState

use super::mamba::{active_rows, split};
use super::{LayerRun, Pass, Phase, SharedOutput, rms_norm_in_place};
use crate::kernels::{Kernels, exp_approx};
use crate::model::config::{Lightning, Mixer};
use crate::model::matmul::Target;
use crate::model::weights::LightningWeights;

/// Buffers of lightning attention, sized for a full batch. Empty for models
/// without it.
#[derive(Default)]
pub(super) struct LightningScratch {
    /// Each token's queries, keys and values, head by head.
    qkv: Vec<f32>,
    /// The output gate and the output of each active token.
    gate: Vec<f32>,
    y: Vec<f32>,
}

impl LightningScratch {
    /// Buffers for batches of `batch` tokens through blocks of this shape.
    pub fn new(shape: &Lightning, batch: usize) -> LightningScratch {
        let width = shape.heads * shape.width;
        LightningScratch {
            qkv: vec![0.0; batch * 3 * width],
            gate: vec![0.0; batch * width],
            y: vec![0.0; batch * width],
        }
    }
}

impl Pass<'_, '_> {
    /// Lightning attention. Reads the normalized inputs in `h`, folds every
    /// token into the block's state, and leaves the block's output for the
    /// active rows at the start of `h`.
    pub(super) fn lightning(
        &mut self,
        run: &LayerRun,
        w: &LightningWeights,
        h: &mut [f32],
        s: &mut LightningScratch,
    ) {
        let Mixer::Lightning(shape) = run.spec.mixer else {
            unreachable!("lightning weights belong to lightning attention");
        };
        let (kernels, pool) = (self.engine.kernels, self.engine.pool);
        let (d, eps) = (self.config.n_embd, self.config.norm_eps);
        let (count, n_active) = (self.count, run.active.len());
        let (heads, width) = (shape.heads, shape.width);
        let (dim, matrix) = (heads * width, width * width);

        let qkv = &mut s.qkv[..count * 3 * dim];
        let gate = &mut s.gate[..n_active * dim];
        let kept = vec![Target::new(&w.qkv, &mut *qkv)];
        self.project(h, run, kept, vec![Target::new(&w.gate, &mut *gate)]);
        let values = SharedOutput(qkv.as_mut_ptr());
        split(pool, qkv.len(), 1, &|range| {
            // SAFETY: the ranges are disjoint and lie inside `qkv`.
            let values = unsafe { values.slice(range.start, range.len()) };
            values
                .iter_mut()
                .for_each(|value| *value /= 1.0 + exp_approx(-*value));
        });
        self.lap(Phase::Project);

        let qkv = &*qkv;
        let y = &mut s.y[..n_active * dim];
        for part in self.parts.iter_mut() {
            let tokens = part.rows.clone();
            let (active, outputs) = active_rows(&tokens, &run.active);
            let block = part.context.recurrent.block(run.index);
            let (state, guesses) = (block.state, block.guesses);
            // The tokens of the last batch that stayed go first.
            let certain = block.kept.scan.array(0, 3 * dim, block.certain);
            let qkv = &qkv[tokens.start * 3 * dim..tokens.end * 3 * dim];
            let y = &mut y[outputs.start * dim..outputs.end * dim];
            assert!(state.len() >= heads * matrix);
            let states = SharedOutput(state.as_mut_ptr());
            let results = SharedOutput(y.as_mut_ptr());
            let count = block.certain + tokens.len();
            split(pool, heads, 2 * count * matrix, &|range| {
                let mut copy = Vec::new();
                for head in range {
                    // SAFETY: each piece updates the matrices of its own
                    // heads, and writes their outputs only.
                    let mut state = unsafe { states.slice(head * matrix, matrix) };
                    let decay = w.decays[head];
                    let own = 3 * head * width..3 * (head + 1) * width;
                    for row in certain.chunks_exact(3 * dim) {
                        step(kernels, state, &row[own.clone()], decay, None);
                    }
                    if guesses {
                        copy.clear();
                        copy.extend_from_slice(state);
                        state = &mut copy;
                    }
                    for (index, row) in qkv.chunks_exact(3 * dim).enumerate() {
                        let out = active.contains(&index).then(|| {
                            let at = (index - active.start) * dim + head * width;
                            // SAFETY: as above.
                            unsafe { results.slice(at, width) }
                        });
                        step(kernels, state, &row[own.clone()], decay, out);
                    }
                }
            });
            if guesses {
                let room = block.kept.scan.room(tokens.len(), 3 * dim);
                room.copy_from_slice(qkv);
            }
        }

        // The output of all heads, normalized together, under its gate.
        for (row, gate) in y.chunks_exact_mut(dim).zip(gate.chunks_exact(dim)) {
            rms_norm_in_place(kernels, row, &w.norm, eps);
            for (value, &gate) in row.iter_mut().zip(gate) {
                *value /= 1.0 + exp_approx(-gate);
            }
        }
        self.lap(Phase::Attention);
        self.multiply(y, dim, &mut [Target::new(&w.out, &mut h[..n_active * d])]);
        self.lap(Phase::AttentionOut);
    }
}

/// One token through one head's matrix in `state`: its query, key and value
/// in a row. What it reads goes to `out`, if it is wanted.
fn step(
    kernels: &Kernels,
    state: &mut [f32],
    qkv: &[f32],
    decay: f32,
    mut out: Option<&mut [f32]>,
) {
    let width = qkv.len() / 3;
    let (q, rest) = qkv.split_at(width);
    let (k, v) = rest.split_at(width);
    for (element, (row, &v)) in state.chunks_exact_mut(width).zip(v).enumerate() {
        let read = kernels.scan_row(row, k, q, decay, v);
        if let Some(out) = &mut out {
            out[element] = read;
        }
    }
}

/// What each head keeps of its state from one token to the next, in layer
/// `layer` of `n_layer`, as llama.cpp computes it. The rates fall from head
/// to head, and from the first layer to the last.
pub(in crate::model) fn decays(heads: usize, layer: usize, n_layer: usize) -> Vec<f32> {
    let start = 2f32.powf(-(2f32.powf(-((heads as f32).log2() - 3.0))));
    let depth = layer as f64 / (n_layer.max(2) - 1) as f64;
    let scale = (1.0 - depth + 1e-5) as f32;
    (0..heads)
        .map(|head| (-(start * start.powf(head as f32)) * scale).exp())
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn later_heads_and_layers_forget_less() {
        // Eight heads: the rates are 1/2, 1/4, and so on.
        let first = decays(8, 0, 5);
        for (head, decay) in first.iter().enumerate() {
            let rate = 0.5f32.powi(head as i32 + 1) * (1.0 + 1e-5);
            assert!((decay - (-rate).exp()).abs() < 1e-6, "head {head}: {decay}");
        }
        assert!(first.windows(2).all(|pair| pair[0] < pair[1]));
        let last = decays(8, 4, 5);
        assert!(last.iter().all(|decay| *decay > 0.999_99));
        // A model of one layer has a rate all the same.
        assert_eq!(decays(8, 0, 1), decays(8, 0, 2));
    }
}
