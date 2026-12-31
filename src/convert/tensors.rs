//! What becomes of the tensors of a model.
//!
//! Most only get another name and other numbers. Some are made of several, like the
//! experts of a layer, which are one tensor in a GGUF file. Others are taken apart, or
//! their rows change places. A [`Part`] says that for one tensor of the new file, and
//! its rows are read when they are written.

use std::collections::BTreeMap;

use super::family::Kind;
use super::names::{gguf_name, layer_of};
use super::settings::{Made, Settings};
use super::weights::{Number, Weights};
use crate::error::{Error, Result};
use crate::json::Json;
use crate::tensor::TensorType;
use crate::tensor::f16::{f16_to_f32, f32_to_f16};

/// A tensor of the new file.
pub struct Part {
    pub name: String,
    /// Its shape. The values of a row come first, as everywhere in this engine.
    pub dims: Vec<usize>,
    pub ty: TensorType,
    values: Values,
}

/// Where the values of a tensor come from.
enum Values {
    /// They are here.
    Made(Vec<f32>),
    /// They are in the files of the model.
    Read(Rows),
}

/// Rows of tensors in the files of the model.
struct Rows {
    /// The tensors with the first row of each, which follow one another.
    from: Vec<(usize, usize)>,
    /// How many rows come from each.
    each: usize,
    /// For how many heads the rows of a tensor are, if they change places. Otherwise 0.
    heads: usize,
    /// What is added to every value.
    plus: f32,
}

impl Part {
    /// How many values a row has.
    pub fn cols(&self) -> usize {
        self.dims.first().copied().unwrap_or(1)
    }

    pub fn rows(&self) -> usize {
        self.dims.iter().skip(1).product()
    }

    /// How many bytes it gets in the new file.
    pub fn size(&self) -> usize {
        self.ty.row_bytes(self.cols()).unwrap_or(0) * self.rows()
    }

    /// A line on it: its name, its shape and its type.
    pub fn describe(&self) -> String {
        let shape = format!("{:?}", self.dims);
        format!("{:<36} {shape:<20} {}", self.name, self.ty.name())
    }

    /// Whether its type has room for all that its values have.
    pub fn is_exact(&self, weights: &Weights) -> bool {
        match &self.values {
            Values::Read(rows) if self.ty != TensorType::F32 => {
                let old = |(index, _): &(usize, usize)| weights.list[*index].number;
                rows.from
                    .iter()
                    .all(|from| old(from) == Number::Weight(self.ty))
            }
            _ => true,
        }
    }

    /// Reads the row `row` into `out`.
    pub fn read(&self, weights: &Weights, row: usize, out: &mut [f32]) {
        let rows = match &self.values {
            Values::Made(values) => return out.copy_from_slice(values),
            Values::Read(rows) => rows,
        };
        let (index, first) = rows.from[row / rows.each];
        let row = row % rows.each;
        if self.dims.len() < 2 && rows.heads > 0 {
            // The values of a bias change places like the rows of the matrix.
            let count = out.len();
            for (place, value) in out.iter_mut().enumerate() {
                let old = old_row(place, count / rows.heads);
                weights.read(index, old, std::slice::from_mut(value));
            }
            return;
        }
        let row = match rows.heads {
            0 => row,
            heads => old_row(row, rows.each / heads),
        };
        weights.read(index, (first + row) * out.len(), out);
        if rows.plus != 0.0 {
            // The library adds with the bits that the tensor has, if they are 16.
            let is_half = weights.list[index].number == Number::Weight(TensorType::F16);
            for value in out {
                *value += rows.plus;
                if is_half {
                    *value = f16_to_f32(f32_to_f16(*value));
                }
            }
        }
    }
}

/// Where the row `row` is in the files of Hugging Face's library. A head has `each`.
///
/// Two neighbors were turned together when the model was trained. The library turns the
/// first half of a head with the second one.
fn old_row(row: usize, each: usize) -> usize {
    let (head, row) = (row / each * each, row % each);
    head + row % 2 * (each / 2) + row / 2
}

/// Tensors of the new file, in the order in which llama.cpp's converter writes them.
pub struct Parts<'a> {
    settings: &'a Settings,
    weights: &'a Weights,
    /// The type of a matrix.
    ty: TensorType,
    list: Vec<Part>,
    /// The experts of a layer that have come so far, by their number and their matrix.
    experts: BTreeMap<usize, BTreeMap<(usize, String), usize>>,
}

/// The type that the matrices of a model have already: that of the first one, if it
/// has 16 bits.
pub fn usual_type(settings: &Settings, weights: &Weights) -> Option<TensorType> {
    let read = weights
        .list
        .iter()
        .filter(|weight| name_of(settings, &weight.name).is_some());
    read.filter(|weight| weight.shape.len() > 1)
        .find_map(|weight| match weight.number {
            Number::Weight(ty) if ty != TensorType::F32 => Some(ty),
            _ => None,
        })
}

/// The name of a tensor among those of the text model. `None` for one that is not
/// needed for text.
fn name_of(settings: &Settings, name: &str) -> Option<String> {
    const OTHERS: [&str; 11] = [
        "mlp",
        "vit.",
        "vpm.",
        "siglip2.",
        "conformer.",
        "connector.",
        "merger.",
        "resampler.",
        "sound_encoder.",
        "sound_projection.",
        "speech_embeddings.",
    ];
    const OF_OTHERS: [&str; 15] = [
        "visual.",
        "vision.",
        "audio.",
        "talker.",
        "vision_",
        "audio_",
        "token2wav.",
        "code2wav.",
        "projector.",
        "pre_mm_projector_norm",
        "image_newline",
        "view_seperator",
        "patch_embed",
        "patch_merger.",
        "patch_merge_mlp.",
    ];
    // What the engine computes itself.
    const COMPUTED: [&str; 3] = [
        ".attention.masked_bias",
        ".attention.bias",
        ".rotary_emb.inv_freq",
    ];
    let short = name.strip_prefix("model.").unwrap_or(name);
    if OTHERS.iter().any(|start| short.starts_with(start))
        || OF_OTHERS.iter().any(|part| short.contains(part))
        || COMPUTED.iter().any(|end| name.ends_with(end))
    {
        return None;
    }
    // The first Gemmas score tokens with the table that reads them.
    let shares = matches!(settings.family.kind, Kind::Gemma | Kind::Gemma2);
    if shares && name == "lm_head.weight" {
        return None;
    }
    Some(name.replace("language_model.", ""))
}

impl<'a> Parts<'a> {
    /// Lists the tensors of the new file, whose matrices get the type `ty`. The table
    /// of tokens has a row for each of `tokens`. `made` are those that no file has.
    pub fn list(
        settings: &'a Settings,
        weights: &'a Weights,
        ty: TensorType,
        tokens: usize,
        made: Vec<Made>,
    ) -> Result<Vec<Part>> {
        let mut parts = Parts {
            settings,
            weights,
            ty,
            list: Vec::new(),
            experts: BTreeMap::new(),
        };
        for (name, values) in made {
            let (name, dims) = (name.to_string(), vec![values.len()]);
            parts.add(name, dims, Values::Made(values));
        }
        for (index, weight) in weights.list.iter().enumerate() {
            if let Some(name) = name_of(settings, &weight.name) {
                parts.convert(index, &name, tokens)?;
            }
        }
        match parts.experts.iter().find(|(_, left)| !left.is_empty()) {
            Some((layer, left)) => Err(Error::format(format!(
                "layer {layer} has {} matrices of experts where its {} experts need three each",
                left.len(),
                settings.experts()
            ))),
            None => Ok(parts.list),
        }
    }

    fn add(&mut self, name: String, dims: Vec<usize>, values: Values) {
        // What is small, or is computed with 32 bits in any case.
        const PLAIN: [&str; 3] = ["ffn_gate_inp", "ffn_gate_inp_shexp", "shortconv.conv"];
        let place = layer_of_gguf(&name).unwrap_or(&name);
        let place = place.strip_suffix(".weight");
        let is_plain = dims.len() < 2
            || place.is_none_or(|place| place.ends_with("_norm") || PLAIN.contains(&place));
        self.list.push(Part {
            ty: if is_plain { TensorType::F32 } else { self.ty },
            name,
            dims,
            values,
        });
    }

    /// Adds what becomes of the tensor `index`, which is called `name` in the text
    /// model.
    fn convert(&mut self, index: usize, name: &str, tokens: usize) -> Result<()> {
        let kind = self.settings.family.kind;
        if let Some((layer, place)) = layer_of(name) {
            if let Some((expert, matrix)) = expert_of(place) {
                let experts = self.experts.entry(layer).or_default();
                experts.insert((expert, matrix.to_string()), index);
                return self.join_experts(layer);
            }
            if let Some(joined) = joined_of(place, self.settings.experts() > 0) {
                return self.split(index, layer, joined);
            }
        }
        if let Some([yes, no]) = self.settings.answers {
            // It scores two tokens and no others.
            let is_tied = self.settings.config.get("tie_word_embeddings");
            let is_tied = is_tied.and_then(Json::as_bool) == Some(true);
            let scores = if is_tied { "embed_tokens" } else { "lm_head" };
            let shape = &self.weights.list[index].shape;
            if name.contains(scores) && shape.len() == 2 && yes.max(no) < shape[0] {
                let dims = vec![shape[1], 2];
                let rows = Rows {
                    from: vec![(index, yes), (index, no)],
                    each: 1,
                    heads: 0,
                    plus: 0.0,
                };
                self.add("cls.output.weight".to_string(), dims, Values::Read(rows));
                if !is_tied {
                    return Ok(());
                }
            }
        }
        let new = gguf_name(self.settings, name).ok_or_else(|| {
            Error::unsupported(format!(
                "tensor {name}, which no {} is known to have",
                self.settings.config.class().unwrap_or("such model")
            ))
        })?;
        let mut dims = self.weights.list[index].shape.clone();
        if new.ends_with("shortconv.conv.weight") && dims.len() == 3 {
            dims.remove(1);
        }
        dims.reverse();
        if kind == Kind::Gemma3 && new == "token_embd.weight" && dims.len() == 2 {
            dims[1] = dims[1].min(tokens);
        }
        let heads = match () {
            _ if !kind.is_reordered() => 0,
            _ if new.contains(".attn_q.") => self.settings.heads()?,
            _ if new.contains(".attn_k.") => self.settings.key_heads()?,
            _ => 0,
        };
        let outputs = dims.get(1).or(dims.first()).copied().unwrap_or(0);
        if heads > 0 && (outputs == 0 || outputs % (2 * heads) != 0) {
            return Err(Error::format(format!(
                "tensor {name} has {outputs} rows, which do not fit {heads} heads"
            )));
        }
        let is_shifted = kind.has_norms_less_one() && name.ends_with("norm.weight");
        let rows = Rows {
            from: vec![(index, 0)],
            each: dims.iter().skip(1).product(),
            heads,
            plus: if is_shifted { 1.0 } else { 0.0 },
        };
        self.add(new, dims, Values::Read(rows));
        Ok(())
    }

    /// Makes one tensor of each of the three matrices of the experts of a layer, once
    /// all of them have come.
    fn join_experts(&mut self, layer: usize) -> Result<()> {
        let count = self.settings.experts();
        let experts = self.experts.entry(layer).or_default();
        if experts.len() < 3 * count.max(1) {
            return Ok(());
        }
        let experts = std::mem::take(experts);
        // In the order of their old names, as llama.cpp has them.
        for (old, new) in [
            ("down_proj", "ffn_down_exps"),
            ("gate_proj", "ffn_gate_exps"),
            ("up_proj", "ffn_up_exps"),
            ("w1", "ffn_gate_exps"),
            ("w2", "ffn_down_exps"),
            ("w3", "ffn_up_exps"),
        ] {
            let of_expert = |expert: usize| experts.get(&(expert, old.to_string())).copied();
            let Some(first) = of_expert(0) else {
                continue;
            };
            let shape = &self.weights.list[first].shape;
            let mut from = Vec::with_capacity(count);
            for expert in 0..count {
                let index = of_expert(expert);
                match index.filter(|index| self.weights.list[*index].shape == *shape) {
                    Some(index) if shape.len() == 2 => from.push((index, 0)),
                    _ => {
                        return Err(Error::format(format!(
                            "expert {expert} of layer {layer} has no {old} like the others"
                        )));
                    }
                }
            }
            let rows = Rows {
                from,
                each: shape[0],
                heads: 0,
                plus: 0.0,
            };
            let dims = vec![shape[1], shape[0], count];
            let name = format!("blk.{layer}.{new}.weight");
            self.add(name, dims, Values::Read(rows));
        }
        Ok(())
    }

    /// Makes two tensors of one that has the rows of both, one after the other for each
    /// expert.
    fn split(&mut self, index: usize, layer: usize, names: [&str; 2]) -> Result<()> {
        let weight = &self.weights.list[index];
        let (experts, rows, cols) = match weight.shape[..] {
            [experts, rows, cols] => (experts, rows, cols),
            [rows, cols] => (1, rows, cols),
            _ => (0, 0, 0),
        };
        if rows == 0 || rows % 2 != 0 {
            return Err(Error::format(format!(
                "tensor {} has no two halves",
                weight.name
            )));
        }
        let mut dims = vec![cols, rows / 2];
        if weight.shape.len() == 3 {
            dims.push(experts);
        }
        for (half, name) in names.iter().enumerate() {
            let first = |expert: usize| (index, expert * rows + half * (rows / 2));
            let rows = Rows {
                from: (0..experts).map(first).collect(),
                each: rows / 2,
                heads: 0,
                plus: 0.0,
            };
            let name = format!("blk.{layer}.{name}.weight");
            self.add(name, dims.clone(), Values::Read(rows));
        }
        Ok(())
    }
}

/// The place of a tensor in its layer, from its name in a GGUF file.
fn layer_of_gguf(name: &str) -> Option<&str> {
    let (_, place) = name.strip_prefix("blk.")?.split_once('.')?;
    Some(place)
}

/// The number of the expert that a matrix belongs to, and what it is called there.
fn expert_of(place: &str) -> Option<(usize, &str)> {
    let place = place
        .strip_prefix("mlp.experts.")
        .or_else(|| place.strip_prefix("block_sparse_moe.experts."))?;
    let (expert, matrix) = place.strip_suffix(".weight")?.split_once('.')?;
    Some((expert.parse().ok()?, matrix))
}

/// The two tensors that Granite has in one. A model without experts only has the shared
/// one, which is a plain feed forward part then.
fn joined_of(place: &str, has_experts: bool) -> Option<[&'static str; 2]> {
    match (place, has_experts) {
        ("block_sparse_moe.input_linear.weight", _) => Some(["ffn_gate_exps", "ffn_up_exps"]),
        ("shared_mlp.input_linear.weight", true) => Some(["ffn_gate_shexp", "ffn_up_shexp"]),
        ("shared_mlp.input_linear.weight", false) => Some(["ffn_gate", "ffn_up"]),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rows_of_a_head_find_their_old_places() {
        // Two heads of six rows.
        let old: Vec<usize> = (0..12).map(|row| old_row(row, 6)).collect();
        assert_eq!(old, [0, 3, 1, 4, 2, 5, 6, 9, 7, 10, 8, 11]);
    }

    #[test]
    fn experts_have_numbers() {
        let place = "block_sparse_moe.experts.12.w3.weight";
        assert_eq!(expert_of(place), Some((12, "w3")));
        assert_eq!(
            expert_of("mlp.experts.0.up_proj.weight"),
            Some((0, "up_proj"))
        );
        assert_eq!(expert_of("mlp.gate.weight"), None);
    }
}
