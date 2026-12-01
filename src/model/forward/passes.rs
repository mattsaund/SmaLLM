//! What happens between the passes of blocks that run several times.
//!
//! Every run of a block is a layer with a cache of its own, so the usual
//! loop runs them all. Only the hidden state takes another way from one pass
//! to the next.
//!
//! Nanbeige goes on from what the last pass put out, normalized.
//!
//! HRM-Text has two states per token, a low and a high one. A pass of either
//! stack reads their sum, and its output, normalized without gains, takes the
//! place of its own state:
//!
//! ```text
//! high = embedding, low = a learned vector
//! for every high cycle
//!     for every low cycle   low = norm(low stack(high + low))
//!     high = norm(high stack(high + low))
//! ```

use super::{Pass, SharedOutput, each_row, normalize_rows, rms_norm_unit};
use crate::model::config::{Config, Passes};

/// The states of HRM-Text, one row per token of a batch. Empty for other
/// models.
#[derive(Default)]
pub(super) struct PassScratch {
    low: Vec<f32>,
    high: Vec<f32>,
}

impl PassScratch {
    /// Buffers for batches of `batch` tokens.
    pub fn new(config: &Config, batch: usize) -> PassScratch {
        match config.passes {
            Some(Passes::Hierarchy { .. }) => PassScratch {
                low: vec![0.0; batch * config.n_embd],
                high: vec![0.0; batch * config.n_embd],
            },
            _ => PassScratch::default(),
        }
    }
}

impl Pass<'_, '_> {
    /// Makes what the first pass reads of the embeddings in `x`.
    pub(super) fn start_passes(&mut self, x: &mut [f32], s: &mut PassScratch) {
        if let Some(Passes::Hierarchy { .. }) = self.config.passes {
            let d = self.config.n_embd;
            let start = &self.weights.extras.low_state;
            s.high[..x.len()].copy_from_slice(x);
            for (row, low) in x.chunks_exact_mut(d).zip(s.low.chunks_exact_mut(d)) {
                low.copy_from_slice(start);
                for (value, low) in row.iter_mut().zip(start) {
                    *value += low;
                }
            }
        }
    }

    /// Makes what the next pass reads of what layer `index` left in `x`, when
    /// it is the last one of a pass. `h` is scratch. The norm after the last
    /// pass is the output norm's work.
    pub(super) fn end_pass(
        &mut self,
        index: usize,
        x: &mut [f32],
        h: &mut [f32],
        s: &mut PassScratch,
    ) {
        let config = self.config;
        let Some(passes) = config.passes else { return };
        if !passes.ends_at(index) || index + 1 == config.n_layer {
            return;
        }
        let (kernels, pool) = (self.engine.kernels, self.engine.pool);
        match passes {
            Passes::Repeated { norm: false, .. } => {}
            Passes::Repeated { norm: true, .. } => {
                let h = &mut h[..x.len()];
                normalize_rows(kernels, pool, config, x, &self.weights.output_norm, h);
                x.copy_from_slice(h);
            }
            Passes::Hierarchy { .. } => {
                let (d, eps) = (config.n_embd, config.norm_eps);
                let (own, other) = match passes.is_high(index) {
                    true => (&mut s.high, &s.low),
                    false => (&mut s.low, &s.high),
                };
                let rows = x.len() / d;
                assert!(own.len() >= x.len() && other.len() >= x.len());
                let own = SharedOutput(own.as_mut_ptr());
                let x = SharedOutput(x.as_mut_ptr());
                each_row(pool, rows, d, &|row| {
                    let at = row * d;
                    // SAFETY: all of them hold `rows` rows, and each row goes
                    // to one thread.
                    let (x, own) = unsafe { (x.slice(at, d), own.slice(at, d)) };
                    rms_norm_unit(kernels, x, eps);
                    own.copy_from_slice(x);
                    for (value, other) in x.iter_mut().zip(&other[at..at + d]) {
                        *value += other;
                    }
                });
            }
        }
    }
}
