//! Rotary positions: the angles of every pair, and the tables of one batch.

use super::Model;
use super::config::{Config, LayerSpec, Mixer, Rope, Yarn};

/// The rotary tables of one set of rotary settings.
struct RopeKind {
    /// Elements of a head that rotate.
    dims: usize,
    /// Angle per position of each rotated pair.
    freqs: Vec<f64>,
    /// What every rotated value is multiplied by: the model's rotary
    /// attention factor, and YaRN's.
    scale: f32,
    /// `(cos, sin)` of every pair, for each token of the batch.
    table: Vec<f32>,
}

/// The rotary position tables for the batch being evaluated. Layers with
/// the same rotary settings share one table.
pub(super) struct RopeTables {
    kinds: Vec<RopeKind>,
    /// The table each layer reads. Unused for layers without attention.
    of_layer: Vec<usize>,
}

impl RopeTables {
    pub(super) fn new(config: &Config, factors: Option<&[f32]>) -> RopeTables {
        let mut kinds = Vec::new();
        let mut settings = Vec::new();
        let mut of_layer = Vec::with_capacity(config.n_layer);
        for layer in &config.layers {
            if layer.mixer != Mixer::Attention {
                of_layer.push(0);
                continue;
            }
            let factors = factors.filter(|_| layer.rope_factors);
            let key = (
                layer.rope_dims,
                layer.rope_base.to_bits(),
                layer.rope_scale.to_bits(),
                factors.is_some(),
                layer.stretched,
            );
            let index = match settings.iter().position(|seen| *seen == key) {
                Some(index) => index,
                None => {
                    settings.push(key);
                    // YaRN scales rotated values up by a tenth of the log of
                    // how far the layer stretches positions, as llama.cpp
                    // does.
                    let yarn = config.yarn.as_ref().filter(|_| layer.stretched);
                    let scale = match yarn {
                        Some(yarn) => {
                            let stretch = 1.0 / layer.rope_scale;
                            yarn.attn_factor * (1.0 + 0.1 * stretch.ln())
                        }
                        None => 1.0,
                    };
                    let attn_factor = match layer.stretched {
                        true => config.rope_attn_factor,
                        false => 1.0,
                    };
                    let mut freqs = frequencies(layer, factors, yarn);
                    if let Some(sections) = config.rope_sections {
                        keep_still(&mut freqs, sections);
                    }
                    kinds.push(RopeKind {
                        dims: layer.rope_dims,
                        freqs,
                        scale: scale * attn_factor,
                        table: Vec::new(),
                    });
                    kinds.len() - 1
                }
            };
            of_layer.push(index);
        }
        RopeTables { kinds, of_layer }
    }

    /// Empties the tables, for a new batch.
    pub(super) fn clear(&mut self) {
        for kind in &mut self.kinds {
            kind.table.clear();
        }
    }

    /// Adds `count` tokens starting at `first_position` to the batch.
    ///
    /// Angles are computed in double precision. A position far into a long
    /// context times a high frequency loses most of its fraction in f32.
    pub(super) fn fill(&mut self, first_position: usize, count: usize) {
        for kind in &mut self.kinds {
            for index in 0..count {
                let position = (first_position + index) as f64;
                for frequency in &kind.freqs {
                    let (sin, cos) = (position * frequency).sin_cos();
                    kind.table.push(cos as f32 * kind.scale);
                    kind.table.push(sin as f32 * kind.scale);
                }
            }
        }
    }

    /// Which of [`back`](Self::back)'s tables is layer `layer`'s.
    pub(super) fn kind(&self, layer: usize) -> usize {
        self.of_layer[layer]
    }

    /// Elements that rotate under each set of rotary settings.
    pub(super) fn dims(&self) -> impl Iterator<Item = usize> {
        self.kinds.iter().map(|kind| kind.dims)
    }

    /// The table of one set of rotary settings: the angles of each token of
    /// the batch, one token after another.
    pub(super) fn table(&self, kind: usize) -> &[f32] {
        &self.kinds[kind].table
    }

    /// What the settings are, for telling contexts apart that were made with
    /// other ones.
    pub(super) fn settings(&self) -> impl Iterator<Item = (f32, &[f64])> {
        self.kinds.iter().map(|kind| (kind.scale, &kind.freqs[..]))
    }

    /// `(cos, sin)` of every pair for a rotation back by `delta` positions,
    /// one table for each set of rotary settings.
    pub(super) fn back(&self, delta: usize) -> Vec<Vec<f32>> {
        self.kinds
            .iter()
            .map(|kind| {
                kind.freqs
                    .iter()
                    .flat_map(|frequency| {
                        let (sin, cos) = (-(delta as f64) * frequency).sin_cos();
                        [cos as f32, sin as f32]
                    })
                    .collect()
            })
            .collect()
    }

    /// The `(cos, sin)` pairs of `layer` at `position`, for a row that
    /// stands for a block of positions from there on.
    pub(super) fn at(&self, layer: usize, position: usize) -> Vec<f32> {
        let kind = &self.kinds[self.of_layer[layer]];
        let angles = kind.freqs.iter().map(|freq| position as f64 * freq);
        angles
            .flat_map(|angle| {
                let (sin, cos) = angle.sin_cos();
                [cos as f32 * kind.scale, sin as f32 * kind.scale]
            })
            .collect()
    }

    /// The `(cos, sin)` pairs of `layer` for token `index` of the batch.
    pub(super) fn row(&self, layer: usize, index: usize) -> &[f32] {
        let kind = &self.kinds[self.of_layer[layer]];
        &kind.table[index * kind.dims..(index + 1) * kind.dims]
    }
}

/// The rotary divisors a session of `n_ctx` tokens uses: a LongRoPE model's
/// long ones when the session reaches past the model's original context,
/// as llama.cpp chooses them.
pub(super) fn rope_factors(model: &Model, n_ctx: usize) -> Option<&[f32]> {
    let weights = model.weights();
    match &weights.rope_factors_long {
        Some(long) if n_ctx > model.config().long_context_after => Some(long),
        _ => weights.rope_factors.as_deref(),
    }
}

/// The angle per position of each rotated pair of a layer's heads.
///
/// Under YaRN, the pairs that turn many times over the original context
/// keep their frequency, the ones that turn few times are scaled like the
/// rest, and a linear ramp blends the two in between. The ramp's ends are
/// computed as in ggml, from the pairs that make `beta_fast` and
/// `beta_slow` turns.
fn frequencies(layer: &LayerSpec, factors: Option<&[f32]>, yarn: Option<&Yarn>) -> Vec<f64> {
    let dims = layer.rope_dims;
    let base = layer.rope_base as f64;
    let scale = layer.rope_scale as f64;
    // The pairs at which the ramp starts and ends, and how much of it counts.
    let ramp = yarn.map(|yarn| {
        let pair = |turns: f32| {
            let context = yarn.original_context as f64;
            dims as f64 * (context / (turns as f64 * 2.0 * std::f64::consts::PI)).ln()
                / (2.0 * base.ln())
        };
        let low = pair(yarn.beta_fast).floor().max(0.0);
        let high = pair(yarn.beta_slow).ceil().min(dims as f64 - 1.0);
        (low, high, yarn.share as f64)
    });
    (0..dims / 2)
        .map(|i| {
            let exponent = -2.0 * i as f64 / dims as f64;
            let divisor = factors.map_or(1.0, |f| f[i] as f64);
            let kept = base.powf(exponent) / divisor;
            let scaled = kept * scale;
            match ramp {
                // How much of the kept frequency to use: all of it below
                // the ramp, none above.
                Some((low, high, share)) => {
                    let along = (i as f64 - low) / (high - low).max(0.001);
                    let keep = (1.0 - along.clamp(0.0, 1.0)) * share;
                    scaled * (1.0 - keep) + kept * keep
                }
                None => scaled,
            }
        })
        .collect()
}

/// Takes the rotation off the pairs that rotate by the fourth number of a
/// position (M-RoPE), which is zero for text. The sections of pairs repeat
/// along a head that is wider than all four.
fn keep_still(freqs: &mut [f64], sections: [usize; 4]) {
    let all: usize = sections.iter().sum();
    let first = all - sections[3];
    for (pair, frequency) in freqs.iter_mut().enumerate() {
        if pair % all >= first {
            *frequency = 0.0;
        }
    }
}

/// Takes back what [`rotate`] did with the same table, which has no scale.
pub(super) fn rotate_back(vector: &mut [f32], table: &[f32], rope: Rope) {
    let half = vector.len() / 2;
    for (index, angle) in table.chunks_exact(2).enumerate() {
        let (first, second) = match rope {
            Rope::Pairs => (2 * index, 2 * index + 1),
            Rope::Halves => (index, index + half),
        };
        let (a, b) = (vector[first], vector[second]);
        vector[first] = a * angle[0] + b * angle[1];
        vector[second] = b * angle[0] - a * angle[1];
    }
}

/// Rotates the rotary part of one head by its position.
pub(super) fn rotate(vector: &mut [f32], table: &[f32], rope: Rope) {
    let half = vector.len() / 2;
    match rope {
        Rope::Pairs => {
            for (pair, angle) in vector.chunks_exact_mut(2).zip(table.chunks_exact(2)) {
                let (x0, x1) = (pair[0], pair[1]);
                pair[0] = x0 * angle[0] - x1 * angle[1];
                pair[1] = x0 * angle[1] + x1 * angle[0];
            }
        }
        Rope::Halves => {
            let (low, high) = vector.split_at_mut(half);
            for ((x0, x1), angle) in low.iter_mut().zip(high).zip(table.chunks_exact(2)) {
                let (a, b) = (*x0, *x1);
                *x0 = a * angle[0] - b * angle[1];
                *x1 = a * angle[1] + b * angle[0];
            }
        }
    }
}
