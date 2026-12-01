//! How the output of half a block joins the hidden state where it is not
//! simply added to it, and gates on the attention output that go through a
//! softplus.
//!
//! Beam keeps a running average of its halves' outputs, with factors that
//! change from half to half. MiMo V2 scales what attention adds. Muse Spark
//! has factors for each channel, for the hidden state and for the output.
//! ZAYA1 also shifts the hidden state, and Limite scales that alone.

use super::mamba::softplus;
use super::{Pass, SharedOutput, each_row, rms_norm_in_place, rms_norm_unit};
use crate::model::weights::{Factor, Join};

impl Factor {
    /// Multiplies a row of channels.
    fn multiply(&self, row: &mut [f32]) {
        match self {
            Factor::One(factor) if *factor == 1.0 => {}
            Factor::One(factor) => row.iter_mut().for_each(|value| *value *= factor),
            Factor::Each(factors) => multiply_each(row, factors),
        }
    }
}

/// Multiplies each channel of a row by its own factor.
pub(super) fn multiply_each(row: &mut [f32], factors: &[f32]) {
    for (value, factor) in row.iter_mut().zip(factors) {
        *value *= factor;
    }
}

impl Pass<'_, '_> {
    /// Makes the hidden state `x` into `stream * x + shift + branch *
    /// update`, where `update` is the output of half a block, which is
    /// normalized first when the model has a norm for it.
    pub(super) fn join(
        &self,
        join: &Join,
        x: &mut [f32],
        update: &mut [f32],
        post_norm: Option<&[f32]>,
    ) {
        let (config, kernels) = (self.config, self.engine.kernels);
        let (d, eps) = (config.n_embd, config.post_eps());
        let rows = x.len().min(update.len()) / d;
        let (x, update) = (
            SharedOutput(x.as_mut_ptr()),
            SharedOutput(update.as_mut_ptr()),
        );
        each_row(self.engine.pool, rows, d, &|row| {
            // SAFETY: both hold `rows` rows, and each goes to one thread.
            let (row, update) = unsafe { (x.slice(row * d, d), update.slice(row * d, d)) };
            match post_norm {
                Some(gain) if config.post_gain_first => {
                    multiply_each(update, gain);
                    rms_norm_unit(kernels, update, eps);
                }
                Some(gain) => rms_norm_in_place(kernels, update, gain, eps),
                None => {}
            }
            join.stream.multiply(row);
            for (value, shift) in row.iter_mut().zip(&join.shift) {
                *value += shift;
            }
            join.branch.multiply(update);
            for (value, delta) in row.iter_mut().zip(update.iter()) {
                *value += delta;
            }
        });
    }
}

/// Scales an attention output by `ln(1 + e^(sharpness * gate)) / sharpness`.
/// There is one gate for every element, or one for every head, which its
/// elements share.
pub(super) fn softplus_gates(out: &mut [f32], gates: &[f32], sharpness: f32) {
    let open = |gate: f32| softplus(gate * sharpness) / sharpness;
    if out.len() == gates.len() {
        for (value, &gate) in out.iter_mut().zip(gates) {
            *value *= open(gate);
        }
        return;
    }
    let width = out.len() / gates.len().max(1);
    for (head, &gate) in out.chunks_exact_mut(width.max(1)).zip(gates) {
        let scale = open(gate);
        head.iter_mut().for_each(|value| *value *= scale);
    }
}
