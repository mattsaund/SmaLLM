//! Attention over depth: halves of blocks that read more than the residual
//! stream before them (Inkling, Kimi K3, ZONOS3).
//!
//! Blocks come in groups. The first block of each keeps the stream as it is
//! aside and starts a new one from what its attention puts out. In ZONOS3
//! every half of a block is a group of its own. What a half of a block reads
//! is then a sum of the kept streams and the current one, which a learned
//! vector weighs for every token:
//!
//! ```text
//! score_s = query . (x_s / rms(x_s))      x_s: a kept stream, or the current
//! read    = sum over s of softmax(score)_s * x_s
//! ```
//!
//! Inkling, which runs its blocks in `forward/inkling.rs`, sums the streams
//! normalized. The others sum them as they are, and run in the usual loop,
//! where `x` is the current stream.

use std::cell::RefCell;
use std::ops::Range;

use super::{LayerRun, Pass, Phase, SharedOutput, rms_norm_unit};
use crate::kernels::Kernels;
use crate::model::weights::ResidualQueries;
use crate::threads::ThreadPool;

/// Tokens a thread takes at once. Each is a few thousand floats.
const TOKENS: usize = 4;

thread_local! {
    /// The streams of the token this thread mixes.
    static MIX: RefCell<MixScratch> = RefCell::default();
}

/// Buffers of one mix.
#[derive(Default)]
struct MixScratch {
    /// One token's streams, normalized.
    states: Vec<f32>,
    scores: Vec<f32>,
}

/// Saved residual streams, with their buffers reused from one batch to the
/// next.
#[derive(Default)]
pub(super) struct Streams {
    pub kept: Vec<Vec<f32>>,
    spare: Vec<Vec<f32>>,
}

impl Streams {
    /// Keeps a copy of `rows`.
    pub fn push(&mut self, rows: &[f32]) {
        let mut stream = self.spare.pop().unwrap_or_default();
        stream.clear();
        stream.extend_from_slice(rows);
        self.kept.push(stream);
    }

    /// Lets go of every stream after the first `len`.
    pub fn truncate(&mut self, len: usize) {
        while self.kept.len() > len {
            if let Some(stream) = self.kept.pop() {
                self.spare.push(stream);
            }
        }
    }
}

/// How streams are weighed and summed.
pub(super) struct Mix<'a> {
    pub kernels: &'a Kernels,
    pub pool: &'a ThreadPool,
    /// Width of a stream.
    pub d: usize,
    /// Epsilon of the streams' norms.
    pub eps: f32,
    /// Multiplier on their scores.
    pub scale: f32,
    /// They are summed as they are, and not normalized.
    pub raw: bool,
}

impl Mix<'_> {
    /// Mixes the streams of `rows` of the batch, once by each of `queries`.
    /// `kept` holds every row of the batch, and `current` these rows. So does
    /// `out` for each query, one after the other.
    pub fn run(
        &self,
        (kept, current): (&[Vec<f32>], &[f32]),
        queries: &[f32],
        rows: Range<usize>,
        out: &mut [f32],
    ) {
        let (kernels, d, n_rows) = (self.kernels, self.d, rows.len());
        let n_states = kept.len() + 1;
        assert_eq!(out.len(), queries.len() / d * n_rows * d);
        let out = SharedOutput(out.as_mut_ptr());
        self.pool.ranges(n_rows, TOKENS, &|range| {
            MIX.with_borrow_mut(|s| {
                s.states.resize(n_states * d, 0.0);
                s.scores.resize(n_states, 0.0);
                for index in range {
                    // The newest stream first, as llama.cpp stacks Inkling's,
                    // and the current one last.
                    let row = (rows.start + index) * d..(rows.start + index + 1) * d;
                    let sources = || {
                        let kept = kept.iter().rev().map(|stream| &stream[row.clone()]);
                        kept.chain(std::iter::once(&current[index * d..(index + 1) * d]))
                    };
                    for (state, source) in s.states.chunks_exact_mut(d).zip(sources()) {
                        state.copy_from_slice(source);
                        rms_norm_unit(kernels, state, self.eps);
                    }
                    for (q, query) in queries.chunks_exact(d).enumerate() {
                        let states = s.states.chunks_exact(d);
                        for (score, state) in s.scores.iter_mut().zip(states.clone()) {
                            *score = kernels.dot(state, query) * self.scale;
                        }
                        kernels.softmax(&mut s.scores);
                        // SAFETY: each token has a row of its own for every
                        // query, inside `out` by the assertion above.
                        let target = unsafe { out.slice((q * n_rows + index) * d, d) };
                        target.fill(0.0);
                        for ((&weight, state), raw) in s.scores.iter().zip(states).zip(sources()) {
                            let stream = if self.raw { raw } else { state };
                            kernels.axpy(weight, stream, target);
                        }
                    }
                }
            });
        });
    }
}

/// What the blocks keep of a batch. Empty for models with one stream.
#[derive(Default)]
pub(super) struct ResidualScratch {
    streams: Streams,
    /// What a half of a block reads, one row per token of the batch.
    read: Vec<f32>,
}

impl Pass<'_, '_> {
    /// What a half of a block reads, its attention (0) or its network (1), one
    /// row per token of the batch. A half that starts a group leaves the
    /// current stream in `x` empty.
    pub(super) fn read_half<'s>(
        &mut self,
        run: &LayerRun,
        half: usize,
        w: &ResidualQueries,
        x: &mut [f32],
        s: &'s mut ResidualScratch,
    ) -> &'s [f32] {
        let (group, d, number) = (
            self.config.residual_group,
            self.config.n_embd,
            2 * run.index + half,
        );
        if number == 0 {
            s.streams.truncate(0);
        }
        let rows = match half {
            0 => run.inputs.clone(),
            _ => run.active.clone(),
        };
        let current = &x[rows.start * d..rows.end * d];
        self.read_depth(&w.layers[run.index][half], rows, current, s);
        if number % group == 0 {
            let x = &mut x[..self.count * d];
            s.streams.push(x);
            x.fill(0.0);
        }
        &s.read
    }

    /// Mixes what is kept and the current stream of `rows`, which `x` holds,
    /// as `query` weighs them. The result has a row for every token of the
    /// batch.
    pub(super) fn read_depth<'s>(
        &mut self,
        query: &[f32],
        rows: Range<usize>,
        x: &[f32],
        s: &'s mut ResidualScratch,
    ) -> &'s [f32] {
        let d = self.config.n_embd;
        s.read.resize(self.count * d, 0.0);
        let mix = Mix {
            kernels: self.engine.kernels,
            pool: self.engine.pool,
            d,
            eps: self.config.norm_eps,
            scale: 1.0,
            raw: true,
        };
        let at = rows.start * d..rows.end * d;
        mix.run((&s.streams.kept, x), query, rows, &mut s.read[at]);
        self.lap(Phase::Norm);
        &s.read
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn depth_attention_weighs_normalized_streams() {
        // One kept stream and the current one, width 2. The second token of
        // the batch is mixed.
        let kept = vec![vec![9.0, 9.0, 2.0, 0.0]];
        let current = [0.0, 3.0];
        // A query that prefers the first element.
        let query = [10.0, 0.0];
        let pool = ThreadPool::new(2);
        let mix = |raw: bool, scale: f32| {
            let mut out = [0.0; 2];
            let mix = Mix {
                kernels: crate::kernels::best(),
                pool: &pool,
                d: 2,
                eps: 0.0,
                scale,
                raw,
            };
            mix.run((&kept, &current), &query, 1..2, &mut out);
            out
        };
        // Normalized, the streams are (sqrt 2, 0) and (0, sqrt 2).
        let root = 2f32.sqrt();
        let weigh = |scale: f32| {
            let first = (10.0 * root * scale).exp();
            first / (first + 1.0)
        };
        let (first, out) = (weigh(0.1), mix(false, 0.1));
        assert!((out[0] - first * root).abs() < 1e-4, "{out:?}");
        assert!((out[1] - (1.0 - first) * root).abs() < 1e-4, "{out:?}");
        // The sum may be of the streams as they are.
        let out = mix(true, 0.1);
        assert!((out[0] - first * 2.0).abs() < 1e-4, "{out:?}");
        assert!((out[1] - (1.0 - first) * 3.0).abs() < 1e-4, "{out:?}");
    }
}
