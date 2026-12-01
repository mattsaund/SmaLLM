//! What some mixtures of experts add to the usual one, which is in
//! `forward.rs`:
//!
//! - A router that reads the block's input as it is before attention
//!   (SmallThinker), or normalized once more (ZONOS3).
//! - Experts that work in a space of their own, narrower than the hidden
//!   state (Nemotron 3 Super, Maion Coder, Muse Spark). The rows are
//!   projected into it once, and the sum of the experts' outputs is
//!   projected back.
//! - A norm of what each expert puts out (Muse Spark).
//! - A second mixture on what the first one puts out (GroveMoE).
//!
//! And what runs the experts that are in other places: those of values (K2
//! Horizon), and of encoders.

use std::ops::Range;

use super::join::multiply_each;
use super::{
    ActScratch, Engine, ExpertScratch, NO_EXPERT, Pass, Phase, Target, add_experts,
    rms_norm_in_place, rms_norm_unit,
};
use crate::model::config::{LayerSpec, Routing};
use crate::model::weights::{ExpertMatrix, Experts, Latent, Linear};

impl Pass<'_, '_> {
    /// The scores of a router that reads the rows `x` of the hidden state as
    /// they are before attention. Does nothing for other routers.
    pub(super) fn route_early(&mut self, w: &Experts, x: &[f32], s: &mut ExpertScratch) {
        let early = self.config.routing.is_some_and(|routing| routing.early);
        if early && !x.is_empty() {
            let d = self.config.n_embd;
            let scores = &mut s.scores[..x.len() / d * w.router.rows];
            self.multiply(x, d, &mut [Target::new(&w.router, scores)]);
            self.lap(Phase::FeedForwardUp);
        }
    }

    /// The router's scores for the rows of `h`, and what experts that work in
    /// a space of their own read. Both read the rows, so they run together.
    pub(super) fn enter_latent(
        &mut self,
        w: &Experts,
        latent: &Latent,
        routing: &Routing,
        h: &[f32],
        s: &mut ExpertScratch,
    ) {
        let (kernels, config) = (self.engine.kernels, self.config);
        let (d, width) = (config.n_embd, w.width());
        let rows = h.len() / d;
        let scores = &mut s.scores[..rows * routing.count];
        let inputs = &mut s.latent[..rows * width];
        let mut targets = vec![Target::new(&latent.down, &mut *inputs)];
        if routing.normed {
            // Where the output goes later, there is room for the input now.
            let read = &mut s.latent_out[..h.len()];
            read.copy_from_slice(h);
            for row in read.chunks_exact_mut(d) {
                rms_norm_unit(kernels, row, config.norm_eps);
            }
            self.multiply(read, d, &mut [Target::new(&w.router, scores)]);
        } else if !routing.early {
            targets.push(Target::new(&w.router, scores));
        }
        self.multiply(h, d, &mut targets);
        if let Some(gain) = &latent.norm {
            for row in inputs.chunks_exact_mut(width) {
                rms_norm_in_place(kernels, row, gain, config.norm_eps);
            }
        }
    }

    /// Runs the experts chosen for `rows` rows on what
    /// [`enter_latent`](Self::enter_latent) made of them.
    pub(super) fn run_latent(
        &mut self,
        w: &Experts,
        spec: &LayerSpec,
        rows: usize,
        s: &mut ExpertScratch,
    ) {
        // The experts use the rest of the scratch meanwhile.
        let buffer = std::mem::take(&mut s.latent);
        self.run_experts(w, spec, spec.experts_used, &buffer[..rows * w.width()], s);
        s.latent = buffer;
    }

    /// Adds what those experts put out to the rows of `h`.
    pub(super) fn leave_latent(&mut self, latent: &Latent, h: &mut [f32], s: &mut ExpertScratch) {
        let (kernels, config) = (self.engine.kernels, self.config);
        let (d, width) = (config.n_embd, latent.down.rows);
        let mut buffer = std::mem::take(&mut s.latent);
        let sum = &mut buffer[..h.len() / d * width];
        sum.fill(0.0);
        add_experts(self.engine.pool, sum, width, s);
        if let Some(gain) = &latent.sum_norm {
            for row in sum.chunks_exact_mut(width) {
                rms_norm_in_place(kernels, row, gain, config.norm_eps);
            }
        }
        let out = &mut s.latent_out[..h.len()];
        self.multiply(sum, width, &mut [Target::new(&latent.up, &mut *out)]);
        for (value, added) in h.iter_mut().zip(out.iter()) {
            *value += added;
        }
        s.latent = buffer;
        self.lap(Phase::FeedForwardDown);
    }

    /// Multiplies what each expert put out, the rows of `out`, by `gain`, and
    /// normalizes it.
    pub(super) fn normalize_experts(&self, gain: &[f32], out: &mut [f32]) {
        for row in out.chunks_exact_mut(gain.len()) {
            multiply_each(row, gain);
            rms_norm_unit(self.engine.kernels, row, self.config.post_eps());
        }
    }

    /// Adds what GroveMoE's chunk experts make of the rows of `h`, which hold
    /// what its experts put out. A row goes through the chunk experts of the
    /// experts it went through.
    ///
    /// llama.cpp weighs chunk expert number `c` by the probability of expert
    /// number `c`, and not by that of the experts that share it. So does
    /// this. The scratch still holds the probabilities and the choice.
    pub(super) fn chunk_experts(
        &mut self,
        w: &Experts,
        spec: &LayerSpec,
        routing: &Routing,
        h: &mut [f32],
        s: &mut ExpertScratch,
    ) {
        let chunks = routing.chunks.expect("a model with chunk experts");
        let d = self.config.n_embd;
        let rows = s.chosen.chunks_exact_mut(routing.used);
        for (weights, probabilities) in rows.zip(s.scores.chunks_exact(routing.count)) {
            for (expert, weight) in weights.iter_mut() {
                *expert /= chunks.size;
                *weight = probabilities[*expert];
            }
            // The floor is llama.cpp's, as in `choose`.
            let sum = weights.iter().map(|w| w.1).sum::<f32>().max(6.103_515_6e-5);
            let scale = routing.scale * chunks.scale / sum;
            weights.iter_mut().for_each(|w| w.1 *= scale);
            // Experts of one row that share a chunk expert run it once, with
            // both their weights. Running it twice would make larger batches
            // of rows than there are, which round in other ways.
            for index in 1..weights.len() {
                let (earlier, rest) = weights.split_at_mut(index);
                let (expert, weight) = rest[0];
                if let Some(first) = earlier.iter_mut().find(|first| first.0 == expert) {
                    first.1 += weight;
                    rest[0].0 = NO_EXPERT;
                }
            }
        }
        self.run_experts(w, spec, routing.used, h, s);
        add_experts(self.engine.pool, h, d, s);
    }
}

/// Sorts what `chosen` says, `used` experts and weights per token, by expert.
/// `pairs` gets each choice's token and weight, and the result says which
/// experts are in use and where the choices of each lie in `pairs`.
pub(in crate::model) fn group_by_expert(
    chosen: &[(usize, f32)],
    count: usize,
    used: usize,
    places: &mut Vec<usize>,
    pairs: &mut Vec<(usize, f32)>,
) -> Vec<(usize, Range<usize>)> {
    places.clear();
    places.resize(count, 0);
    for &(expert, _) in chosen {
        places[expert] += 1;
    }
    let mut groups = Vec::with_capacity(count.min(chosen.len()));
    let mut start = 0;
    for (expert, place) in places.iter_mut().enumerate() {
        let end = start + *place;
        if end > start {
            groups.push((expert, start..end));
        }
        // From here on, where the expert's next choice goes.
        *place = start;
        start = end;
    }
    pairs.clear();
    pairs.resize(chosen.len(), (0, 0.0));
    for (index, &(expert, weight)) in chosen.iter().enumerate() {
        pairs[places[expert]] = (index / used, weight);
        places[expert] += 1;
    }
    groups
}

/// Multiplies each row of `x` by its expert's matrix. `groups` are the experts
/// in use, and the rows of each, as [`group_by_expert`] has them.
pub(in crate::model) fn multiply_by_experts(
    engine: &Engine<'_>,
    acts: &mut ActScratch,
    matrix: &ExpertMatrix,
    groups: &[(usize, Range<usize>)],
    x: &[f32],
    out: &mut [f32],
) {
    let maps: Vec<Linear> = groups.iter().map(|group| matrix.expert(group.0)).collect();
    let mut targets = Vec::with_capacity(groups.len());
    let mut rest = out;
    for ((_, rows), linear) in groups.iter().zip(&maps) {
        let (part, tail) = std::mem::take(&mut rest).split_at_mut(rows.len() * matrix.rows);
        rest = tail;
        targets.push(Target {
            linear,
            out: part,
            inputs: Some(rows.clone()),
        });
    }
    engine.multiply(acts, x, matrix.matrix.cols, &mut targets);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn choices_are_sorted_by_expert() {
        // Three tokens, two experts each, of five.
        let chosen = [(4, 0.1), (1, 0.2), (1, 0.3), (0, 0.4), (4, 0.5), (1, 0.6)];
        let (mut places, mut pairs) = (Vec::new(), Vec::new());
        let groups = group_by_expert(&chosen, 5, 2, &mut places, &mut pairs);
        assert_eq!(groups, [(0, 0..1), (1, 1..4), (4, 4..6)]);
        let expected = [(1, 0.4), (0, 0.2), (1, 0.3), (2, 0.6), (0, 0.1), (2, 0.5)];
        assert_eq!(pairs, expected);
    }
}
