//! What a GGUF file says about how to run a Gemma.
//!
//! Every one of them has settings that the one before it did not have. The layers of a
//! Gemma 3n and a Gemma 4 differ from each other: most only see what is near and are
//! narrower, and the last ones take the keys and values of earlier layers.

use std::f32::consts::SQRT_2;
use std::f64::consts::FRAC_2_SQRT_PI;

use super::config::{few, times};
use super::family::Kind;
use super::settings::{Settings, Told};
use crate::error::{Error, Result};
use crate::json::Json;

impl Settings {
    /// The settings of the first two Gemmas.
    pub fn tell_gemma(&self, file_type: u32, told: &mut Told<'_>) -> Result<()> {
        let config = &self.config;
        told.whole(
            "context_length",
            config.needed(&["max_position_embeddings"])?,
        );
        told.whole("embedding_length", config.needed(&["hidden_size"])?);
        told.whole("block_count", self.layers);
        told.whole(
            "feed_forward_length",
            config.needed(&["intermediate_size"])?,
        );
        told.whole("attention.head_count", self.heads()?);
        told.whole("attention.head_count_kv", self.key_heads()?);
        told.maybe_real(
            "attention.layer_norm_rms_epsilon",
            config.number("rms_norm_eps"),
        );
        told.whole("attention.key_length", config.needed(&["head_dim"])?);
        told.whole("attention.value_length", config.needed(&["head_dim"])?);
        told.set("general.file_type", file_type);
        told.maybe_real("rope.freq_base", self.rope.number("rope_theta"));
        if self.family.kind == Kind::Gemma2 {
            for key in ["attn_logit_softcapping", "final_logit_softcapping"] {
                told.maybe_real(key, config.number(key));
            }
            told.whole(
                "attention.sliding_window",
                config.needed(&["sliding_window"])?,
            );
        }
        Ok(())
    }

    /// Fills in what the settings of a Gemma 3n may say shortly or not at all: how wide
    /// each layer is, and how many activations it sets to zero.
    pub fn complete_gemma3n(&mut self) {
        /// The first layers of those that have more set most of them to zero.
        const SPARSE: usize = 10;
        let layers = self.layers;
        let config = &mut self.config;
        if let Some(size) = config.get("intermediate_size").cloned() {
            if size.as_array().is_none() {
                config.set("intermediate_size", Json::Array(vec![size; layers]));
            }
        }
        if config.get("activation_sparsity_pattern").is_none() {
            let sparse = if layers > SPARSE { SPARSE } else { 0 };
            let share = |layer| Json::Real(if layer < sparse { 0.95 } else { 0.0 });
            let shares = (0..layers).map(share).collect();
            config.set("activation_sparsity_pattern", Json::Array(shares));
        }
    }

    /// What a Gemma 3 says beyond the usual settings, and those after it.
    pub fn tell_gemma3(&self, told: &mut Told<'_>) -> Result<()> {
        let config = &self.config;
        let cap = config.number("final_logit_softcapping");
        told.maybe_real("final_logit_softcapping", cap.filter(|cap| *cap != 0.0));
        if config.whole("sliding_window_pattern") != Some(1) {
            told.whole(
                "attention.sliding_window",
                config.needed(&["sliding_window"])?,
            );
        }
        match self.family.kind {
            Kind::Gemma3n => self.tell_gemma3n(told),
            Kind::Gemma4 => self.tell_gemma4(told),
            _ => Ok(()),
        }
    }

    fn tell_gemma3n(&self, told: &mut Told<'_>) -> Result<()> {
        for (key, setting) in [
            ("altup.active_idx", "altup_active_idx"),
            ("altup.num_inputs", "altup_num_inputs"),
            (
                "embedding_length_per_layer_input",
                "hidden_size_per_layer_input",
            ),
            ("attention.shared_kv_layers", "num_kv_shared_layers"),
        ] {
            told.whole(key, self.config.needed(&[setting])?);
        }
        let shares = self.config.get("activation_sparsity_pattern");
        let shares = shares.and_then(Json::as_array).unwrap_or_default();
        let limits = shares.iter().filter_map(Json::as_f64).map(limit_of);
        let limits: Result<Vec<f32>> = limits.collect();
        told.set("activation_sparsity_scale", &limits?[..]);
        let slides = self.sliding_layers();
        told.set("attention.sliding_window_pattern", &slides[..]);
        Ok(())
    }

    fn tell_gemma4(&self, told: &mut Told<'_>) -> Result<()> {
        let config = &self.config;
        let shared = config.needed(&["num_kv_shared_layers"])?;
        told.whole("attention.shared_kv_layers", shared);
        // The small ones have a second table of tokens, with something for each layer.
        let per_layer = config.whole("hidden_size_per_layer_input").unwrap_or(0);
        told.whole("embedding_length_per_layer_input", per_layer);
        let slides = self.sliding_layers();
        told.set("attention.sliding_window_pattern", &slides[..]);
        let head = config.needed(&["head_dim"])?;
        let full_head = self.head_of_full()?;
        for (key, width) in [
            ("attention.key_length", full_head),
            ("attention.value_length", full_head),
            ("attention.key_length_swa", head),
            ("attention.value_length_swa", head),
        ] {
            told.whole(key, width);
        }
        let of_expert = config.first(&["expert_intermediate_size", "moe_intermediate_size"]);
        told.maybe_whole(
            "expert_feed_forward_length",
            of_expert.and_then(Json::as_usize),
        );
        let is_wider = config.get("use_double_wide_mlp").and_then(Json::as_bool);
        if is_wider == Some(true) {
            let width = config.needed(&["intermediate_size"])?;
            let (wide, own) = (times(2, width)?, self.layers.saturating_sub(shared));
            let of_layer = |layer| match layer < own {
                true => width as i32,
                false => wide as i32,
            };
            let widths: Vec<i32> = (0..self.layers).map(of_layer).collect();
            told.set("feed_forward_length", &widths[..]);
        }
        let full = self.of_full("num_global_key_value_heads", "num_key_value_heads");
        if let (Some(full), Some(near)) = (full, config.whole("num_key_value_heads")) {
            let of_layer = |slides: &bool| if *slides { near as i32 } else { full as i32 };
            let heads: Vec<i32> = slides.iter().map(of_layer).collect();
            told.set("attention.head_count_kv", &heads[..]);
        }
        // Only a part of a head is turned in the layers that see everything. That is what
        // the tensor `rope_freqs` is for.
        told.whole("rope.dimension_count", full_head);
        let part = self.rope.number("partial_rotary_factor").unwrap_or(1.0);
        told.whole("rope.dimension_count_swa", (head as f64 * part) as usize);
        Ok(())
    }

    /// The width of a head in the layers of a Gemma 4 that see everything.
    pub fn head_of_full(&self) -> Result<usize> {
        let head = self.of_full("global_head_dim", "head_dim");
        let missing = || Error::format("config.json does not say global_head_dim");
        few(head.ok_or_else(missing)?, "values in a head")
    }

    /// A setting of the layers that see everything. It is under `key`, or in a list with
    /// the settings of single layers.
    fn of_full(&self, key: &str, inner: &str) -> Option<usize> {
        if let Some(value) = self.config.whole(key) {
            return Some(value);
        }
        let Json::Object(layers) = self.config.get("per_layer_config")? else {
            return None;
        };
        let slides = self.sliding_layers();
        let of_layer = |(layer, settings): &(String, Json)| {
            let sees_all = slides.get(layer.parse::<usize>().ok()?) == Some(&false);
            settings.get(inner)?.as_usize().filter(|_| sees_all)
        };
        layers.iter().find_map(of_layer)
    }
}

/// How far from the mean, in standard deviations, an activation has to be so that this
/// share of all is below it. Gemma 3n sets those below to zero.
///
/// It is the inverse of the normal distribution, found with Newton's method. The steps
/// start in the middle and never go too far, since the slope only falls from there.
fn limit_of(share: f64) -> Result<f32> {
    let y = 2.0 * f64::from(share as f32) - 1.0;
    if y.abs() == 1.0 {
        return Ok(y as f32 * f32::INFINITY);
    }
    if y.is_nan() || y.abs() > 1.0 {
        return Err(Error::format(format!(
            "config.json has {share} where a share of the activations belongs"
        )));
    }
    let mut x = 0.0;
    for _ in 0..100 {
        x += (y - erf(x)) * (x * x).exp() / FRAC_2_SQRT_PI;
    }
    Ok(x as f32 * SQRT_2)
}

/// The error function, by its series. That is exact enough for the small numbers here.
fn erf(x: f64) -> f64 {
    let (mut term, mut sum) = (x, x);
    for n in 1..100 {
        term *= -x * x / f64::from(n);
        sum += term / f64::from(2 * n + 1);
    }
    sum * FRAC_2_SQRT_PI
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Those of a table of the normal distribution.
    #[test]
    fn limits_are_those_of_a_table() {
        assert_eq!(limit_of(0.95).unwrap(), 1.6448536);
        assert_eq!(limit_of(0.05).unwrap(), -1.6448536);
        assert!((limit_of(0.999).unwrap() - 3.090232).abs() < 1e-5);
        assert_eq!(limit_of(0.0).unwrap(), f32::NEG_INFINITY);
        assert_eq!(limit_of(0.5).unwrap(), 0.0);
        assert!(limit_of(1.5).is_err());
    }
}
