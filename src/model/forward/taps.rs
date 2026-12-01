//! Dense connections: blocks that read a mix of the inputs of earlier blocks
//! (Limite).
//!
//! A block taps the inputs of a few layers, its own among them. From its own
//! input, a small network makes two weights for each of them. With the first
//! ones it mixes what attention reads, and with the second ones what the
//! attention output joins:
//!
//! ```text
//! w       = gelu(norm(x) * Wdown) * Wup + bias
//! source  = sum over taps of w[tap] * input[tap]
//! x       = sum over taps of w[taps + tap] * input[tap]
//! ```

use super::{LayerRun, Pass, Phase, SharedOutput, Target, each_row, gelu_exact, normalize_rows};
use crate::model::config::{Config, MAX_TAPS};
use crate::model::weights::{Layer, Norm, Weights};

/// Buffers of the dense connections. Empty for models without them.
#[derive(Default)]
pub(super) struct TapScratch {
    /// For each layer, the place its input is kept in. `None` when no layer
    /// taps it.
    places: Vec<Option<usize>>,
    /// The kept inputs, place after place, a row per token of the batch. A
    /// place is used again once the last layer that taps it ran.
    kept: Vec<f32>,
    /// Floats of a place.
    place: usize,
    /// The narrow side of the small network, and the weights.
    low: Vec<f32>,
    weights: Vec<f32>,
    /// The normalized input, then what attention reads.
    source: Vec<f32>,
}

impl TapScratch {
    /// Buffers for batches of `batch` tokens.
    pub fn new(config: &Config, weights: &Weights, batch: usize) -> TapScratch {
        let taps: Vec<&[usize]> = config.layers.iter().map(|spec| &spec.taps[..]).collect();
        if taps.iter().all(|taps| taps.is_empty()) {
            return TapScratch::default();
        }
        let (places, n_places) = places(&taps);
        let low = weights
            .layers
            .iter()
            .filter_map(|layer| layer.taps.as_ref());
        let low = low.map(|taps| taps.down.rows).max().unwrap_or(0);
        let n_taps = taps.iter().map(|taps| taps.len()).max().unwrap_or(0);
        let place = batch * config.n_embd;
        TapScratch {
            places,
            kept: vec![0.0; n_places * place],
            place,
            low: vec![0.0; batch * low],
            weights: vec![0.0; batch * 2 * n_taps],
            source: vec![0.0; place],
        }
    }
}

/// For each layer, the place to keep its input in, given the layers that each
/// one taps, and how many places that takes.
fn places(taps: &[&[usize]]) -> (Vec<Option<usize>>, usize) {
    // The last layer that taps each.
    let mut last = vec![None; taps.len()];
    for (layer, taps) in taps.iter().enumerate() {
        for &tap in *taps {
            last[tap] = Some(layer);
        }
    }
    let mut places = vec![None; taps.len()];
    let mut free: Vec<usize> = Vec::new();
    let mut count = 0;
    for layer in 0..taps.len() {
        if last[layer].is_some() {
            places[layer] = Some(free.pop().unwrap_or_else(|| {
                count += 1;
                count - 1
            }));
        }
        // What this layer is the last to tap is done with.
        let done = (0..=layer).filter(|&earlier| last[earlier] == Some(layer));
        free.extend(done.filter_map(|earlier| places[earlier]));
    }
    (places, count)
}

impl Pass<'_, '_> {
    /// Keeps the block's input for the layers that tap it. A block with taps
    /// gets what its attention reads returned, one row per token of the
    /// batch, and what the attention output joins in `x`.
    pub(super) fn tap<'s>(
        &mut self,
        run: &LayerRun,
        layer: &Layer,
        x: &mut [f32],
        s: &'s mut TapScratch,
    ) -> Option<&'s [f32]> {
        let d = self.config.n_embd;
        let x = &mut x[..self.count * d];
        if let Some(place) = s.places.get(run.index).copied().flatten() {
            s.kept[place * s.place..][..x.len()].copy_from_slice(x);
        }
        let taps = layer.taps.as_ref()?;
        let (kernels, pool) = (self.engine.kernels, self.engine.pool);
        let source = &mut s.source[..x.len()];
        normalize_rows(kernels, pool, self.config, x, &Norm::default(), source);
        let rank = taps.down.rows;
        let low = &mut s.low[..self.count * rank];
        self.multiply(source, d, &mut [Target::new(&taps.down, &mut *low)]);
        low.iter_mut().for_each(|value| *value = gelu_exact(*value));
        let wide = taps.up.rows;
        let weights = &mut s.weights[..self.count * wide];
        self.multiply(low, rank, &mut [Target::new(&taps.up, &mut *weights)]);

        // Where the inputs of the tapped layers are kept. Their own places
        // were checked when the weights were bound.
        let n_taps = run.spec.taps.len();
        let mut kept = [0; MAX_TAPS];
        for (at, &tap) in kept.iter_mut().zip(&run.spec.taps) {
            *at = s.places[tap].unwrap_or(0) * s.place;
        }
        let kept = &kept[..n_taps];
        let inputs = &s.kept;
        let rows = self.count;
        let shared = (
            SharedOutput(source.as_mut_ptr()),
            SharedOutput(x.as_mut_ptr()),
        );
        each_row(pool, rows, d, &|row| {
            let at = row * d;
            let weights = &weights[row * wide..(row + 1) * wide];
            // SAFETY: both hold `rows` rows, and each row goes to one thread.
            let mixes = unsafe { [shared.0.slice(at, d), shared.1.slice(at, d)] };
            for (mix, weights) in mixes.into_iter().zip(weights.chunks_exact(n_taps)) {
                mix.fill(0.0);
                for (&place, &weight) in kept.iter().zip(weights) {
                    kernels.axpy(weight, &inputs[place + at..place + at + d], mix);
                }
            }
        });
        self.lap(Phase::Norm);
        Some(&s.source)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn places_are_used_again_once_nothing_taps_them() {
        // Layer 1 taps 0 and itself, layer 2 taps 0 and itself, layer 4 taps 1
        // and 3.
        let taps: [&[usize]; 5] = [&[], &[0, 1], &[0, 2], &[], &[1, 3]];
        let (places, count) = places(&taps);
        // Layer 0 is done with after layer 2, and layer 2's own input too, so
        // layer 3 takes the place of one of them. Nothing taps layer 4.
        assert_eq!(count, 3);
        assert_eq!(places[0], Some(0));
        assert_eq!(places[1], Some(1));
        assert_eq!(places[2], Some(2));
        assert!(places[3] == Some(0) || places[3] == Some(2));
        assert_eq!(places[4], None);
        // Nothing overlaps while it is needed.
        assert_ne!(places[1], places[3]);
    }
}
