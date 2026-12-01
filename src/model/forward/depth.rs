//! Routing with a state that goes from block to block (ZAYA1).
//!
//! A block's router makes a narrow vector of each token, joins it with the
//! one of the block before, and scores the experts through a small network of
//! it. One score more than there are experts is for none of them:
//!
//! ```text
//! r      = h * Win + bias + r of the block before * mix
//! t      = gelu(gelu(norm(r) * W1 + bias) * W2 + bias)
//! scores = softmax(t * Wout)
//! ```
//!
//! The expert with the best score plus bias computes the token, weighed by its
//! score, unless the score of none is better.

use super::{NO_EXPERT, Pass, Phase, Target, gelu_exact, rms_norm_in_place};
use crate::model::weights::{DepthRouter, Experts};

/// Buffers of the routers, sized for a full batch. Empty for other models.
#[derive(Default)]
pub(super) struct DepthScratch {
    /// The vector of the last block's router for each row of the batch.
    state: Vec<f32>,
    /// The network's input and hidden layers, and the scores.
    hidden: Vec<f32>,
    next: Vec<f32>,
    scores: Vec<f32>,
}

impl DepthScratch {
    /// Buffers for batches of `batch` tokens, and routers that make vectors
    /// of `width` and score `count` experts.
    pub fn new(batch: usize, width: usize, count: usize) -> DepthScratch {
        DepthScratch {
            state: vec![0.0; batch * width],
            hidden: vec![0.0; batch * width],
            next: vec![0.0; batch * width],
            scores: vec![0.0; batch * (count + 1)],
        }
    }
}

impl Pass<'_, '_> {
    /// Chooses an expert for each row of `h`, with its weight, or none.
    pub(super) fn route_by_depth(
        &mut self,
        w: &Experts,
        router: &DepthRouter,
        h: &[f32],
        s: &mut DepthScratch,
        chosen: &mut Vec<(usize, f32)>,
    ) {
        let (kernels, d, eps) = (
            self.engine.kernels,
            self.config.n_embd,
            self.config.norm_eps,
        );
        let (rows, width, count) = (h.len() / d, router.norm.len(), router.out.rows);
        let hidden = &mut s.hidden[..rows * width];
        self.multiply(h, d, &mut [Target::new(&w.router, &mut *hidden)]);
        let state = &mut s.state[self.first * width..(self.first + rows) * width];
        if let Some(mix) = &router.mix {
            for (row, state) in hidden
                .chunks_exact_mut(width)
                .zip(state.chunks_exact(width))
            {
                for ((value, state), mix) in row.iter_mut().zip(state).zip(mix) {
                    *value += state * mix;
                }
            }
        }
        state.copy_from_slice(hidden);
        for row in hidden.chunks_exact_mut(width) {
            rms_norm_in_place(kernels, row, &router.norm, eps);
        }
        let next = &mut s.next[..rows * width];
        self.multiply(hidden, width, &mut [Target::new(&router.first, &mut *next)]);
        next.iter_mut()
            .for_each(|value| *value = gelu_exact(*value));
        self.multiply(
            next,
            width,
            &mut [Target::new(&router.second, &mut *hidden)],
        );
        hidden
            .iter_mut()
            .for_each(|value| *value = gelu_exact(*value));
        let scores = &mut s.scores[..rows * count];
        self.multiply(hidden, width, &mut [Target::new(&router.out, &mut *scores)]);
        for scores in scores.chunks_exact_mut(count) {
            kernels.softmax(scores);
            chosen.push(pick(scores, &router.bias));
        }
        self.lap(Phase::FeedForwardUp);
    }
}

/// The expert with the best score and bias, and its score. The last score is
/// for [`NO_EXPERT`], and wins when it is better.
fn pick(scores: &[f32], bias: &[f32]) -> (usize, f32) {
    let key = |index: usize| scores[index] + bias[index];
    let none = scores.len() - 1;
    let mut best = 0;
    for expert in 1..none {
        if key(expert) > key(best) {
            best = expert;
        }
    }
    match key(none) > key(best) {
        true => (NO_EXPERT, scores[none]),
        false => (best, scores[best]),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn no_expert_can_be_the_best_choice() {
        let scores = [0.1, 0.4, 0.2, 0.3];
        assert_eq!(pick(&scores, &[0.0; 4]), (1, 0.4));
        // Biases change the choice and not the weight.
        assert_eq!(pick(&scores, &[0.5, 0.0, 0.0, 0.0]), (0, 0.1));
        assert_eq!(pick(&scores, &[0.0, 0.0, 0.0, 0.2]), (NO_EXPERT, 0.3));
        // A tie is the expert's.
        assert_eq!(pick(&[0.5, 0.5], &[0.0; 2]), (0, 0.5));
    }
}
