//! How a model turns its queries and keys by their positions.
//!
//! Every model of today tells the order of its tokens by that. Models say in several
//! places how they do it. Those for long texts stretch the waves, each in its own way.

use std::f32::consts::PI;

use super::config::Config;
use super::facts::Facts;
use super::family::Kind;
use super::settings::{Settings, Told};
use crate::error::{Error, Result};
use crate::json::Json;

/// A tensor that the model's files do not have: its name and its values.
pub type Made = (&'static str, Vec<f32>);

impl Settings {
    /// The settings of the rotation for layers that see everything.
    pub fn rope_of_full(&self) -> Config {
        let full = self.rope.get("full_attention");
        full.and_then(Config::from_json)
            .unwrap_or_else(|| self.rope.clone())
    }

    /// How a model turns its queries and keys, and which of its layers do.
    pub fn tell_rope(&self, told: &mut Told<'_>) -> Result<()> {
        let rope = self.rope_of_full();
        let factor = rope.number("factor");
        match (rope.text("rope_type"), factor) {
            (Some("linear"), Some(factor)) => {
                told.set("rope.scaling.type", "linear");
                told.real("rope.scaling.factor", factor);
            }
            (Some("yarn"), Some(factor)) => {
                told.set("rope.scaling.type", "yarn");
                told.real("rope.scaling.factor", factor);
                told.whole(
                    "rope.scaling.original_context_length",
                    rope.needed(&["original_max_position_embeddings"])?,
                );
                if let Some(truncate) = rope.get("truncate").and_then(Json::as_bool) {
                    told.set("rope.scaling.yarn_truncate", truncate);
                }
                let attention = rope.first(&["attention_factor", "attn_factor"]);
                for (key, value) in [
                    ("yarn_ext_factor", rope.number("extrapolation_factor")),
                    ("yarn_attn_factor", attention.and_then(Json::as_f64)),
                    ("yarn_beta_fast", rope.number("beta_fast")),
                    ("yarn_beta_slow", rope.number("beta_slow")),
                ] {
                    told.maybe_real(&format!("rope.scaling.{key}"), value);
                }
            }
            (Some("su" | "longrope"), _) => told.set("rope.scaling.type", "longrope"),
            // Those of Llama 3 and Gemma 4 become a tensor. A dynamic one is computed anew
            // for each length, and does nothing within the length of the training. For
            // Hunyuan see `tell_stretched`. The one for images follows below.
            (
                None
                | Some(
                    "default" | "llama3" | "linear" | "yarn" | "dynamic" | "xdrope" | "mrope"
                    | "proportional",
                ),
                _,
            ) => {}
            (Some(other), _) => {
                return Err(Error::unsupported(format!(
                    "positions that are scaled in the way {other:?}"
                )));
            }
        }
        // How many waves tell the time, the row and the column of a part of an image.
        if let Some(sections) = self.rope.get("mrope_section").and_then(Json::as_array) {
            let sections = sections.iter().filter_map(Json::as_usize);
            let mut sections: Vec<i32> = sections.map(|waves| waves as i32).collect();
            sections.resize(4, 0);
            told.set("rope.dimension_sections", &sections[..]);
        }
        told.maybe_real("rope.freq_base", rope.number("rope_theta"));
        let sliding = self.rope.get("sliding_attention");
        let sliding = sliding.and_then(|sliding| sliding.get("rope_theta")?.as_f64());
        told.maybe_real("rope.freq_base_swa", sliding);
        if let Some(layers) = self.config.get("no_rope_layers").and_then(Json::as_array) {
            let turns: Vec<bool> = match layers.len() == self.layers {
                // A number for each layer, which is zero for those that do not.
                true => layers
                    .iter()
                    .map(|turns| turns.as_f64() != Some(0.0))
                    .collect(),
                // The numbers of those that do not.
                false => {
                    let without: Vec<_> = layers.iter().filter_map(Json::as_usize).collect();
                    (0..self.layers)
                        .map(|layer| !without.contains(&layer))
                        .collect()
                }
            };
            if !layers.is_empty() {
                told.set("attention.rope_pattern", &turns[..]);
            }
        }
        Ok(())
    }

    /// How Hunyuan stretches all waves by a fixed factor for long texts.
    pub fn tell_stretched(&self, told: &mut Told<'_>) -> Result<()> {
        // For texts of this length, whatever the other settings say.
        const LONGEST: usize = 256 * 1024;
        let kind = self.rope.text("rope_type");
        if !matches!(kind, Some("dynamic" | "xdrope")) {
            return Ok(());
        }
        let alpha = self.rope.number("alpha").unwrap_or(50.0);
        let base = self.rope.number("rope_theta").unwrap_or(10000.0);
        let head = self.head()? as f64;
        told.real("rope.freq_base", base * alpha.powf(head / (head - 2.0)));
        told.set("rope.scaling.type", "none");
        told.real("rope.scaling.factor", 1.0);
        if kind == Some("dynamic") {
            told.whole("rope.scaling.original_context_length", LONGEST);
            told.whole("context_length", LONGEST);
        }
        Ok(())
    }

    /// How many of the values of a head are turned.
    pub fn turned(&self) -> Result<usize> {
        let part = self.rope.number("partial_rotary_factor").unwrap_or(1.0);
        let width = self.config.needed(&["hidden_size", "n_embd"])?;
        Ok((part * width as f64) as usize / self.heads()?)
    }

    /// For how many positions the model was trained, before it was stretched.
    pub fn trained_on(&self) -> Result<usize> {
        self.rope.needed(&["original_max_position_embeddings"])
    }

    /// The tensors that follow from the settings. How a long Phi 3 scales what it reads
    /// is said along with them.
    pub fn made(&self, facts: &mut Facts) -> Result<Vec<Made>> {
        let rope = self.rope_of_full();
        let is_llama3 = rope.text("rope_type").is_some_and(|kind| kind == "llama3");
        match self.family.kind {
            Kind::Llama
            | Kind::Ministral3
            | Kind::Granite
            | Kind::GraniteHybrid
            | Kind::Apertus
            | Kind::Exaone
            | Kind::Exaone4
                if is_llama3 =>
            {
                let factors = llama3_factors(&rope, self.head()?);
                Ok(vec![("rope_freqs.weight", factors)])
            }
            Kind::Phi3 | Kind::PhiExperts => {
                let made = self.long_factors()?;
                if !made.is_empty() {
                    let scale = self.scale_of_long()? as f32;
                    facts.set(format!("{}.rope.scaling.attn_factor", self.name), scale);
                }
                Ok(made)
            }
            Kind::MiniCpm => self.long_factors(),
            Kind::Gemma4 | Kind::Lfm3 => {
                let head = match self.family.kind {
                    Kind::Gemma4 => self.head_of_full()?,
                    _ => self.head()?,
                };
                Ok(vec![("rope_freqs.weight", self.factors_of_part(head))])
            }
            _ => Ok(Vec::new()),
        }
    }

    /// The factors of a model that turns only the first part of each head in the layers
    /// that see everything. The waves of the others get so long that they never turn.
    fn factors_of_part(&self, head: usize) -> Vec<f32> {
        const NEVER: f32 = 1e30;
        let part = self.rope_of_full().number("partial_rotary_factor");
        let turned = (head as f64 * part.unwrap_or(1.0)) as usize / 2;
        let factor = |wave| if wave < turned { 1.0 } else { NEVER };
        (0..head / 2).map(factor).collect()
    }

    /// The factors for each frequency of a Phi 3 or a MiniCPM with a long context: for texts
    /// that are longer than those of the first training, and for others.
    fn long_factors(&self) -> Result<Vec<Made>> {
        let list = |key: &str| -> Option<Vec<f32>> {
            let values = self.rope.get(key)?.as_array()?;
            values
                .iter()
                .map(|value| Some(value.as_f64()? as f32))
                .collect()
        };
        let Some(long) = list("long_factor").filter(|long| !long.is_empty()) else {
            return Ok(Vec::new());
        };
        let short = list("short_factor").unwrap_or_default();
        let expected = self.turned()? / 2;
        if long.len() != expected || short.len() != expected {
            return Err(Error::format(format!(
                "config.json has {} and {} factors for {expected} frequencies",
                long.len(),
                short.len()
            )));
        }
        Ok(vec![
            ("rope_factors_long.weight", long),
            ("rope_factors_short.weight", short),
        ])
    }

    /// What a Phi 3 with a long context multiplies its turned queries and keys with.
    fn scale_of_long(&self) -> Result<f64> {
        let trained_on = self.trained_on()? as f64;
        let longest = self
            .config
            .needed(&["n_positions", "max_position_embeddings"])?;
        let scale = longest as f64 / trained_on;
        match self.rope.text("rope_type") {
            _ if scale <= 1.0 => Ok(1.0),
            Some("longrope") => Ok((1.0 + scale.ln() / trained_on.ln()).sqrt()),
            kind => Err(Error::unsupported(format!(
                "positions that are scaled in the way {kind:?}"
            ))),
        }
    }
}

/// Gathers how a model turns its queries and keys. Older files have that beside the
/// other settings, newer ones in a list of its own.
pub fn rope_of(config: &Config) -> Config {
    let own = match config.has("rope_parameters") {
        true => config.get("rope_parameters"),
        false => config.get("rope_scaling"),
    };
    let mut rope = own.and_then(Config::from_json).unwrap_or_default();
    if rope.has("full_attention") || rope.has("sliding_attention") {
        return rope;
    }
    if let Some(theta) = config.first(&[
        "local_rope_theta",
        "rope_local_theta",
        "rope_theta_local",
        "swa_rope_theta",
        "rope_local_base_freq",
    ]) {
        let sliding = Json::object([("rope_theta", theta.clone())]);
        rope.set("sliding_attention", sliding);
    }
    let global = config.first(&[
        "global_rope_theta",
        "rope_global_theta",
        "rope_theta_global",
        "rope_theta",
        "rotary_emb_base",
    ]);
    let part = config.first(&["partial_rotary_factor", "rope_pct", "rope_percent"]);
    for (key, value) in [
        ("rope_theta", global.cloned()),
        ("rope_type", rope.get("type").cloned()),
        ("partial_rotary_factor", part.cloned()),
        (
            "original_max_position_embeddings",
            config.get("original_max_position_embeddings").cloned(),
        ),
    ] {
        if let (false, Some(value)) = (rope.has(key), value) {
            rope.set(key, value);
        }
    }
    // Other names of the same way.
    let is_long = rope.get("long_factor").is_some();
    if matches!(rope.text("rope_type"), Some("su")) || is_long {
        rope.set("rope_type", Json::string("longrope"));
    }
    rope
}

/// What Llama 3 and those after it multiply the length of each wave with. The short
/// ones stay as they were in the training on short texts, the long ones are stretched,
/// and those in between by part.
///
/// llama.cpp's converter computes them with 32 bits. The steps are the same here, for
/// the same last bit.
fn llama3_factors(rope: &Config, head: usize) -> Vec<f32> {
    let setting = |key: &str, usual: f64| rope.number(key).unwrap_or(usual);
    let base = setting("rope_theta", 10000.0);
    let factor = setting("factor", 8.0) as f32;
    let (low, high) = (
        setting("low_freq_factor", 1.0),
        setting("high_freq_factor", 4.0),
    );
    let trained_on = setting("original_max_position_embeddings", 8192.0);
    let of_wave = |index: usize| {
        let exponent = (2 * index) as f32 / head as f32;
        let turn = 1.0 / base.powf(exponent.into()) as f32;
        let wave = 1.0 / turn * (2.0 * PI);
        if f64::from(wave) < trained_on / high {
            1.0
        } else if f64::from(wave) > trained_on / low {
            factor
        } else {
            let share = 1.0 / wave * trained_on as f32;
            let smooth = (share - low as f32) / (high - low) as f32;
            1.0 / ((1.0 - smooth) / factor + smooth)
        }
    };
    (0..head / 2).map(of_wave).collect()
}
