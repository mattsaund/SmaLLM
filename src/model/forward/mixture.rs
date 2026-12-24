//! What some mixtures of experts add to the usual one, which is in
//! `forward.rs`:
//!
//! - A router that reads the block's input as it is before attention
//!   (SmallThinker), or normalized once more (ZONOS3).
//! - Experts that work in a space of their own, narrower than the hidden
//!   state (Nemotron 3 Super, Maion Coder, Muse Spark). The rows are
//!   projected into it once, and the sum of the experts' outputs is
//!   projected back. In NemoChonk that starts before attention, as the router
//!   does.
//! - A norm of what each expert puts out (Muse Spark, Ergo).
//! - A second mixture beside the first one (GroveMoE).
//!
//! And what runs the experts that are in other places: those of values (K2
//! Horizon), and of encoders.

use std::ops::Range;

use super::join::multiply_each;
use super::{
    ActScratch, Engine, ExpertScratch, NO_EXPERT, Pass, Phase, Target, add_experts, read_row,
    rms_norm_in_place, rms_norm_unit,
};
use crate::model::config::{LayerSpec, Routing};
use crate::model::weights::{ExpertMatrix, Experts, Latent, Linear, Matrix};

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

    /// The same for a router whose experts work in a space of their own. What
    /// they read is made as well. `rows` are those of the hidden state, which
    /// have a norm for this.
    pub(super) fn enter_early(&mut self, w: &Experts, rows: &mut [f32], s: &mut ExpertScratch) {
        let (Some(latent), Some(routing)) = (&w.latent, &self.config.routing) else {
            return;
        };
        let (kernels, d, eps) = (
            self.engine.kernels,
            self.config.n_embd,
            self.config.norm_eps,
        );
        let gain = latent.early_norm.iter().flat_map(|gain| gain.chunks(d));
        for (row, gain) in rows.chunks_exact_mut(d).zip(gain.cycle()) {
            rms_norm_in_place(kernels, row, gain, eps);
        }
        let routing = Routing {
            count: w.count(),
            ..*routing
        };
        self.enter_latent(w, latent, &routing, rows, s);
        self.lap(Phase::FeedForwardUp);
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
        } else {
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

    /// Normalizes what each expert put out, the rows of `out`, and multiplies
    /// it by that expert's row of `gains` (Ergo). The rows are in the order of
    /// `groups`, each of which one of `experts` ran on. `gain` is scratch.
    pub(super) fn normalize_each(
        &self,
        gains: &Matrix,
        groups: &[Range<usize>],
        experts: &[usize],
        out: &mut [f32],
        gain: &mut Vec<f32>,
    ) {
        let (kernels, width) = (self.engine.kernels, gains.cols);
        gain.resize(width, 0.0);
        for (group, &expert) in groups.iter().zip(experts) {
            read_row(self.engine.map, gains, expert, gain);
            let rows = &mut out[group.start * width..group.end * width];
            for row in rows.chunks_exact_mut(width) {
                rms_norm_in_place(kernels, row, gain, self.config.norm_eps);
            }
        }
    }

    /// Adds what GroveMoE's chunk experts put out to `h`, which holds what its
    /// experts did. They read the same rows, which `experts` has kept in the
    /// scratch, and a row goes through the chunk experts of the experts it
    /// went through, with the weights of those. The scratch still holds the
    /// choice.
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
        for weights in s.chosen.chunks_exact_mut(routing.used) {
            for (expert, weight) in weights.iter_mut() {
                *expert /= chunks.size;
                *weight *= chunks.scale;
            }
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
        // The experts use the rest of the scratch meanwhile.
        let input = std::mem::take(&mut s.latent_out);
        self.run_experts(w, spec, routing.used, &input[..h.len()], s);
        s.latent_out = input;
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
