//! Models that keep what they have read in a state, at least in some of their layers.
//!
//! Such a recurrent layer does not look back at every token. Mamba, Falcon-H1 and
//! Granite 4 have one kind of them, Qwen3-Next and Qwen3.5 have another one. This has
//! their settings, and what becomes of their tensors beyond a new name.

use super::family::Kind;
use super::rows::{Change, Rows};
use super::settings::{Settings, Told};
use crate::error::{Error, Result};
use crate::json::Json;

/// The context of a model that has no limit. It is what llama.cpp's converter says.
const ENDLESS: usize = 1 << 20;

/// The sizes of a Mamba 2.
pub struct Mamba2 {
    /// How many values the state of a layer is computed with.
    pub inner: usize,
    /// In how many groups these are scaled.
    pub groups: usize,
}

/// The heads of a linear attention, as Qwen3-Next and Qwen3.5 have it.
///
/// Several heads for values share one for keys. Hugging Face's library has those that
/// share one next to each other. In a GGUF file of a Qwen3.5 the first of each come
/// first, then the second of each, and so on. Then the heads for keys can be used one
/// after the other, again and again. A Qwen3-Next keeps its order.
struct LinearHeads {
    /// How many heads for keys there are, and how wide one is.
    keys: [usize; 2],
    values: [usize; 2],
}

impl LinearHeads {
    /// How many heads for values share one for keys.
    fn share(&self) -> usize {
        self.values[0] / self.keys[0]
    }

    /// Where each of the values of the heads was, if a head has `width` of them. The first
    /// `before` are for something else, and stay.
    fn places(&self, before: usize, width: usize) -> Vec<usize> {
        let old = |place: usize| {
            let (head, at) = (place / width, place % width);
            let old = head % self.keys[0] * self.share() + head / self.keys[0];
            before + old * width + at
        };
        (0..before)
            .chain((0..self.values[0] * width).map(old))
            .collect()
    }
}

impl Settings {
    /// The first of these settings that is a whole number other than zero. Models with
    /// attention as well put a prefix before the names.
    fn of_mamba(&self, names: &[&str]) -> Option<usize> {
        let prefixed: Vec<String> = names.iter().map(|name| format!("mamba_{name}")).collect();
        let prefixed = prefixed.iter().map(|name| &name[..]);
        let mut all = names.iter().copied().chain(prefixed);
        let key = all.find(|name| self.config.has(name))?;
        self.config.whole(key).filter(|value| *value != 0)
    }

    /// Which layers are recurrent.
    pub fn recurrent_layers(&self) -> Result<Vec<bool>> {
        let types = self.config.get("layer_types").and_then(Json::as_array);
        let of_type = |name: &str| -> Option<Vec<bool>> {
            let is_it = |kind: &Json| kind.as_str() == Some(name);
            Some(types?.iter().map(is_it).collect())
        };
        let layers = 0..self.layers;
        match self.family.kind {
            Kind::QwenLinear => {
                let every = self.config.whole("full_attention_interval").unwrap_or(4);
                let by_turns = || {
                    layers
                        .map(|layer| (layer + 1) % every.max(1) != 0)
                        .collect()
                };
                Ok(of_type("linear_attention").unwrap_or_else(by_turns))
            }
            Kind::GraniteHybrid => {
                let listed = self.config.get("attn_layer_indices");
                let listed = listed.and_then(Json::as_array).unwrap_or_default();
                let mut attend: Vec<usize> = match of_type("attention") {
                    Some(of_type) => (0..of_type.len()).filter(|at| of_type[*at]).collect(),
                    None => listed.iter().filter_map(Json::as_usize).collect(),
                };
                if types.is_none() && attend.is_empty() {
                    let period = self.config.needed(&["attn_layer_period"])?.max(1);
                    let offset = self.config.needed(&["attn_layer_offset"])?;
                    attend = layers
                        .clone()
                        .filter(|layer| layer % period == offset)
                        .collect();
                }
                Ok(layers.map(|layer| !attend.contains(&layer)).collect())
            }
            Kind::Mamba | Kind::Mamba2 | Kind::FalconH1 => Ok(vec![true; self.layers]),
            _ => Ok(vec![false; self.layers]),
        }
    }

    /// The sizes of its recurrent layers, if they are those of a Mamba 2.
    pub fn mamba2(&self) -> Result<Option<Mamba2>> {
        let width = || self.config.needed(&["hidden_size", "d_model", "dim"]);
        let expand = || self.of_mamba(&["expand"]).unwrap_or(2);
        let inner = match self.family.kind {
            Kind::GraniteHybrid => expand() * width()?,
            Kind::Mamba2 | Kind::FalconH1 => {
                let own = self
                    .config
                    .first(&["mamba_d_ssm", "intermediate_size", "d_inner"]);
                match own.and_then(Json::as_usize).filter(|inner| *inner != 0) {
                    Some(inner) => inner,
                    None => expand() * width()?,
                }
            }
            _ => return Ok(None),
        };
        let groups = self.of_mamba(&["n_groups"]).unwrap_or(1);
        if inner % groups != 0 {
            return Err(Error::format(format!(
                "config.json has {inner} values in {groups} groups"
            )));
        }
        Ok(Some(Mamba2 { inner, groups }))
    }

    /// The settings of a Mamba.
    pub fn tell_mamba(&self, file_type: u32, told: &mut Told<'_>) -> Result<()> {
        let width = self.config.needed(&["hidden_size", "d_model"])?;
        let inner = self.of_mamba(&["intermediate_size", "d_inner"]);
        let inner = inner.unwrap_or(2 * width);
        if inner != 2 * width {
            return Err(Error::unsupported(format!(
                "a Mamba with {inner} inner values for {width} outer ones"
            )));
        }
        let rank = self.of_mamba(&["time_step_rank", "dt_rank"]);
        told.whole("context_length", ENDLESS);
        told.whole("embedding_length", width);
        // It has neither of these two.
        told.whole("feed_forward_length", 0);
        told.whole("attention.head_count", 0);
        told.whole("block_count", self.layers);
        told.whole(
            "ssm.conv_kernel",
            self.of_mamba(&["conv_kernel", "d_conv"]).unwrap_or(4),
        );
        told.whole("ssm.inner_size", inner);
        told.whole(
            "ssm.state_size",
            self.of_mamba(&["state_size", "d_state"]).unwrap_or(16),
        );
        told.whole("ssm.time_step_rank", rank.unwrap_or(width.div_ceil(16)));
        told.real("attention.layer_norm_rms_epsilon", self.epsilon_of_mamba());
        let is_falcon = self.config.text("model_type") == Some("falcon_mamba");
        told.set("ssm.dt_b_c_rms", is_falcon);
        told.set("general.file_type", file_type);
        Ok(())
    }

    /// The settings of a Mamba 2. Falcon-H1 has the other ones as well.
    pub fn tell_mamba2(&self, file_type: u32, told: &mut Told<'_>) -> Result<()> {
        let config = &self.config;
        let inner = self.mamba2()?.map_or(0, |sizes| sizes.inner);
        let head = config.first(&["mamba_d_head", "head_dim"]);
        let head = head.and_then(Json::as_usize).filter(|head| *head != 0);
        let head = head.unwrap_or(64);
        told.whole("context_length", ENDLESS);
        told.whole(
            "embedding_length",
            config.needed(&["hidden_size", "d_model", "dim"])?,
        );
        told.whole("feed_forward_length", 0);
        told.whole("attention.head_count", 0);
        told.whole("block_count", self.layers);
        told.whole(
            "ssm.conv_kernel",
            self.of_mamba(&["conv_kernel", "d_conv"]).unwrap_or(4),
        );
        told.whole("ssm.inner_size", inner);
        told.whole(
            "ssm.state_size",
            self.of_mamba(&["state_size", "d_state"]).unwrap_or(128),
        );
        told.whole("ssm.time_step_rank", inner / head);
        told.whole("ssm.group_count", self.of_mamba(&["n_groups"]).unwrap_or(1));
        told.real("attention.layer_norm_rms_epsilon", self.epsilon_of_mamba());
        told.set("general.file_type", file_type);
        if self.family.kind == Kind::FalconH1 {
            told.whole("vocab_size", config.needed(&["vocab_size"])?);
            let context = config.whole("max_position_embeddings").unwrap_or(0);
            told.whole("context_length", context);
            told.whole(
                "feed_forward_length",
                config.needed(&["intermediate_size"])?,
            );
            told.whole("attention.head_count", self.heads()?);
            told.whole("attention.head_count_kv", self.key_heads()?);
            let head = config.needed(&["head_dim"])?;
            told.whole("attention.key_length", head);
            told.whole("attention.value_length", head);
            told.maybe_real("rope.freq_base", self.rope.number("rope_theta"));
        }
        Ok(())
    }

    fn epsilon_of_mamba(&self) -> f64 {
        let epsilon = self.config.first(&["layer_norm_epsilon", "rms_norm_eps"]);
        let epsilon = epsilon.and_then(Json::as_f64);
        epsilon.filter(|epsilon| *epsilon != 0.0).unwrap_or(1e-5)
    }

    /// What a Granite 4 says beyond an older one. It does so without recurrent layers, too.
    pub fn tell_granite_hybrid(&self, told: &mut Told<'_>) -> Result<()> {
        let config = &self.config;
        let needed = |names: &[&str]| {
            let value = self.of_mamba(names);
            value.ok_or_else(|| {
                Error::format(format!("config.json does not say mamba_{}", names[0]))
            })
        };
        told.whole("ssm.conv_kernel", needed(&["conv_kernel", "d_conv"])?);
        told.whole("ssm.state_size", needed(&["state_size", "d_state"])?);
        told.whole("ssm.group_count", needed(&["n_groups", "num_groups"])?);
        told.whole(
            "ssm.inner_size",
            self.mamba2()?.map_or(0, |sizes| sizes.inner),
        );
        told.whole("ssm.time_step_rank", needed(&["n_heads", "num_heads"])?);
        let turned = config
            .whole("attn_rotary_emb")
            .filter(|turned| *turned != 0);
        told.maybe_whole("rope.dimension_count", turned);
        let recurrent = self.recurrent_layers()?;
        let heads = self.key_heads()? as i32;
        let of_layer = |is_recurrent: &bool| if *is_recurrent { 0 } else { heads };
        let heads: Vec<i32> = recurrent.iter().map(of_layer).collect();
        told.set("attention.head_count_kv", &heads[..]);
        // A state knows what came first. So only Bamba turns its queries and keys as well.
        let turns =
            config.class() == Some("BambaForCausalLM") || !recurrent.iter().any(|is_it| *is_it);
        told.set("rope.scaling.finetuned", turns);
        if !turns && !config.has("max_position_embeddings") {
            told.whole("context_length", ENDLESS);
        }
        Ok(())
    }

    /// The heads of the recurrent layers of a Qwen.
    fn linear_heads(&self) -> Result<LinearHeads> {
        let size = |key: &str| self.config.needed(&[key]);
        let heads = LinearHeads {
            keys: [size("linear_num_key_heads")?, size("linear_key_head_dim")?],
            values: [
                size("linear_num_value_heads")?,
                size("linear_value_head_dim")?,
            ],
        };
        let [keys, values] = [heads.keys, heads.values];
        if [keys, values].concat().contains(&0) || values[0] % keys[0] != 0 {
            return Err(Error::format(format!(
                "config.json has {} heads for values and {} for keys",
                values[0], keys[0]
            )));
        }
        Ok(heads)
    }

    /// What a Qwen with recurrent layers says beyond one with experts.
    pub fn tell_linear(&self, told: &mut Told<'_>) -> Result<()> {
        let config = &self.config;
        let heads = self.linear_heads()?;
        if self.guessing > 0 {
            told.whole("nextn_predict_layers", self.guessing);
        }
        told.whole(
            "ssm.conv_kernel",
            config.needed(&["linear_conv_kernel_dim"])?,
        );
        told.whole("ssm.state_size", heads.keys[1]);
        told.whole("ssm.group_count", heads.keys[0]);
        told.whole("ssm.time_step_rank", heads.values[0]);
        told.whole("ssm.inner_size", heads.values[0] * heads.values[1]);
        // Hugging Face's library fills them in for this one.
        if self.name == "qwen3next" || config.get("layer_types").is_some() {
            let mut recurrent = self.recurrent_layers()?;
            if recurrent.len() != self.layers {
                return Err(Error::format(format!(
                    "config.json has {} layer_types for {} layers",
                    recurrent.len(),
                    self.layers
                )));
            }
            recurrent.resize(self.layers + self.guessing, false);
            told.set("attention.recurrent_layers", &recurrent[..]);
        }
        let every = config.whole("full_attention_interval").unwrap_or(4);
        told.whole("full_attention_interval", every);
        let part = self.rope.number("partial_rotary_factor").unwrap_or(0.25);
        told.whole(
            "rope.dimension_count",
            (self.head()? as f64 * part) as usize,
        );
        // Qwen3.5 tells the places in an image from those in a text, also where its
        // settings do not say how.
        if self.name != "qwen3next" && !self.rope.has("mrope_section") {
            told.set("rope.dimension_sections", &[11, 11, 10, 0][..]);
        }
        Ok(())
    }

    /// The name of a tensor of the layers of a Qwen that guess ahead, among those of its
    /// other layers. `name` is the one without `mtp.` before it.
    pub fn name_of_guessing(&self, name: &str) -> Option<String> {
        if let Some((layer, place)) = name
            .strip_prefix("layers.")
            .and_then(|rest| rest.split_once('.'))
        {
            let layer = self.layers + layer.parse::<usize>().ok()?;
            return Some(format!("model.layers.{layer}.{place}"));
        }
        let (place, ending) = name.split_once('.')?;
        let place = match place {
            "fc" => "eh_proj",
            "pre_fc_norm_embedding" => "enorm",
            "pre_fc_norm_hidden" => "hnorm",
            "norm" => "shared_head.norm",
            _ => return None,
        };
        Some(format!("model.layers.{}.{place}.{ending}", self.layers))
    }

    /// The rows of a tensor of a linear attention, in their new order. `place` is where it
    /// is in its layer, and `index` and `shape` are those of the old tensor.
    pub fn rows_of_linear(
        &self,
        place: &str,
        index: usize,
        shape: &[usize],
    ) -> Result<Option<Rows>> {
        let Some(place) = place.strip_prefix("linear_attn.") else {
            return Ok(None);
        };
        let heads = self.linear_heads()?;
        if self.name == "qwen3next" || heads.share() == 1 {
            return Ok(None);
        }
        let keys = 2 * heads.keys[0] * heads.keys[1];
        let (before, width) = match place {
            "in_proj_qkv.weight" | "conv1d.weight" => (keys, heads.values[1]),
            "in_proj_z.weight" | "out_proj.weight" => (0, heads.values[1]),
            "in_proj_a.weight" | "in_proj_b.weight" | "A_log" | "dt_proj.bias" => (0, 1),
            _ => return Ok(None),
        };
        let places = heads.places(before, width);
        let cols = shape.last().copied().unwrap_or(1);
        let is_by_value = shape.len() == 1 || place == "out_proj.weight";
        let changing = if is_by_value { cols } else { shape[0] };
        if changing != places.len() {
            return Err(Error::format(format!(
                "tensor linear_attn.{place} has the shape {shape:?}, and {} values were \
                 expected for its heads",
                places.len()
            )));
        }
        Ok(Some(if is_by_value {
            let rows = shape.iter().rev().skip(1).product();
            let places = places.into_iter().map(|place| place as u32).collect();
            Rows::new(vec![(index, 0)], rows, cols).with_places(places)
        } else {
            let from = places.into_iter().map(|row| (index, row)).collect();
            Rows::new(from, 1, cols)
        }))
    }

    /// The rows of the two matrices that Qwen3-Next has in one: the one for queries, keys
    /// and values, and the one for the gate. It has all four for the first head, then all
    /// for the second one, and so on.
    pub fn parts_of_linear(
        &self,
        index: usize,
        shape: &[usize],
    ) -> Result<[Vec<(usize, usize)>; 2]> {
        let heads = self.linear_heads()?;
        let (key, value) = (heads.keys[1], heads.share() * heads.values[1]);
        let head = 2 * key + 2 * value;
        if shape.len() != 2 || shape[0] != heads.keys[0] * head {
            return Err(Error::format(format!(
                "tensor linear_attn.in_proj_qkvz has the shape {shape:?}, which does not \
                 fit its heads"
            )));
        }
        let of_all = |start: usize, len: usize| {
            let of_head = move |at: usize| (index, at / len * head + start + at % len);
            (0..heads.keys[0] * len).map(of_head)
        };
        let rows = of_all(0, key)
            .chain(of_all(key, key))
            .chain(of_all(2 * key, value));
        let rows = rows.collect();
        Ok([rows, of_all(2 * key + value, value).collect()])
    }

    /// What the weights of a Falcon-H1 are multiplied with. It was trained with factors
    /// for each part of a layer, and GGUF files have them in the weights.
    pub fn factors_of_falcon(&self, name: &str) -> Result<Change> {
        let config = &self.config;
        let number = |key: &str| -> Result<f64> {
            let value = config.number(key);
            value.ok_or_else(|| Error::format(format!("config.json does not say {key}")))
        };
        let from_list = |key: &str, at: usize| -> Result<f64> {
            let list = config.get(key).and_then(Json::as_array);
            let value = list.and_then(|list| list.get(at)?.as_f64());
            value.ok_or_else(|| Error::format(format!("config.json does not say all of {key}")))
        };
        let factors = match () {
            _ if name.contains("down_proj") => vec![from_list("mlp_multipliers", 1)?],
            _ if name.contains("gate_proj") => vec![from_list("mlp_multipliers", 0)?],
            _ if name.contains("k_proj") => {
                vec![
                    number("key_multiplier")?,
                    number("attention_in_multiplier")?,
                ]
            }
            _ if name.contains("q_proj") || name.contains("v_proj") => {
                vec![number("attention_in_multiplier")?]
            }
            _ if name.contains("o_proj") => vec![number("attention_out_multiplier")?],
            _ if name.contains("out_proj") => vec![number("ssm_out_multiplier")?],
            _ if name.contains("in_proj") => vec![number("ssm_in_multiplier")?],
            _ if name.contains("lm_head") => vec![number("lm_head_multiplier")?],
            _ if name.contains("embed_tokens") => vec![number("embedding_multiplier")?],
            _ => return Ok(Change::Nothing),
        };
        let mut factors: Vec<_> = factors
            .into_iter()
            .map(|factor| (0..usize::MAX, factor as f32))
            .collect();
        if name.contains(".in_proj") {
            // Its rows are for the gate, for what is read, for what goes into the state and
            // comes out of it, and for how long that is kept. Each has a factor of its own.
            let inner = self.mamba2()?.map_or(0, |sizes| sizes.inner);
            let state = config.needed(&["mamba_n_groups"])? * config.needed(&["mamba_d_state"])?;
            let mut start = 0_usize;
            for (at, len) in [inner, inner, state, state, usize::MAX]
                .into_iter()
                .enumerate()
            {
                let end = start.saturating_add(len);
                factors.push((start..end, from_list("ssm_multipliers", at)? as f32));
                start = end;
            }
        }
        Ok(Change::Times(factors))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn heads_for_values_change_places() {
        // Two heads for keys with three for values each, which have two values each.
        let heads = LinearHeads {
            keys: [2, 4],
            values: [6, 2],
        };
        let old = heads.places(0, 1);
        assert_eq!(old, [0, 3, 1, 4, 2, 5]);
        let old = heads.places(1, 2);
        assert_eq!(old, [0, 1, 2, 7, 8, 3, 4, 9, 10, 5, 6, 11, 12]);
    }
}
