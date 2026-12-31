//! What becomes of the tensors of a model.
//!
//! Most only get another name and other numbers. Some are made of several, like the
//! experts of a layer, which are one tensor in a GGUF file. Others are taken apart (see
//! `apart.rs`), or their rows change places. A [`Part`] says that for one tensor of the
//! new file, and its rows are read when they are written.

use std::collections::BTreeMap;

use super::facts::Facts;
use super::family::Kind;
use super::hybrids::Mamba2;
use super::names::{gguf_name, layer_of};
use super::packed::Packed;
use super::rope::Made;
use super::rows::{Change, Rows, old_place};
use super::settings::Settings;
use super::weights::{Number, Weights};
use crate::error::{Error, Result};
use crate::tensor::{TensorType, quant::dequantize_row};

/// A tensor of the new file.
pub struct Part {
    pub name: String,
    /// Its shape. The values of a row come first, as everywhere in this engine.
    pub dims: Vec<usize>,
    pub ty: TensorType,
    pub values: Values,
}

/// Where the values of a tensor come from.
pub enum Values {
    /// They are here.
    Made(Vec<f32>),
    /// They are in the files of the model.
    Read(Rows),
    /// They are there with 4 bits each, and stay so.
    Packed(Packed),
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
            Values::Read(rows) if self.ty != TensorType::F32 => rows.are_as_in(weights, self.ty),
            _ => true,
        }
    }

    /// Reads the row `row` into `out`.
    pub fn read(&self, weights: &Weights, row: usize, out: &mut [f32]) {
        match &self.values {
            Values::Made(values) => out.copy_from_slice(values),
            Values::Read(rows) => rows.read(weights, row, out),
            Values::Packed(_) => {
                let mut packed = vec![0; self.ty.row_bytes(out.len()).unwrap_or(0)];
                self.read_packed(weights, row, &mut packed);
                dequantize_row(self.ty, &packed, out);
            }
        }
    }

    /// Reads the row `row` as the new file has it, if its values are packed already.
    /// Returns whether they are.
    pub fn read_packed(&self, weights: &Weights, row: usize, out: &mut [u8]) -> bool {
        match &self.values {
            Values::Packed(packed) => {
                packed.read(weights, row, out);
                true
            }
            _ => false,
        }
    }
}

/// Tensors of the new file, in the order in which llama.cpp's converter writes them.
pub struct Parts<'a> {
    pub settings: &'a Settings,
    pub weights: &'a Weights,
    /// The type of a matrix.
    ty: TensorType,
    /// Which layers are recurrent.
    recurrent: Vec<bool>,
    /// The sizes of those, if they are like a Mamba 2.
    mamba2: Option<Mamba2>,
    list: Vec<Part>,
    /// The experts of a layer that have come so far, by their number and their matrix.
    experts: BTreeMap<usize, BTreeMap<(usize, String), usize>>,
    /// The first half of a matrix that is made of two, once it has come. It may be the
    /// upper one or the lower one.
    halves: BTreeMap<String, Half>,
    /// What has come so far of each tensor that is made of several others, one after the
    /// other, by their numbers.
    stacks: BTreeMap<String, BTreeMap<usize, usize>>,
    /// The table of tokens, once it has come.
    table: Option<usize>,
}

/// Half of a matrix that is made of two.
struct Half {
    is_upper: bool,
    rows: Rows,
    dims: Vec<usize>,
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
    const OF_OTHERS: [&str; 16] = [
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
        "patch_embedding",
        "patch_merger.",
        "patch_merge_mlp.",
    ];
    // What an LFM3 hears and speaks with.
    const OF_LFM3: [&str; 9] = [
        "encoder.",
        "mlp.",
        "codebook_embedding.",
        "depth_embeddings.",
        "depth_linear.",
        "depthformer.",
        "mask_embedding",
        "model.codebook_embedding.",
        "model.depth_decoder.",
    ];
    // What the engine computes itself.
    const COMPUTED: [&str; 5] = [
        ".attention.masked_bias",
        ".attention.bias",
        ".attn.masked_bias",
        ".attn.bias",
        ".rotary_emb.inv_freq",
    ];
    let short = name.strip_prefix("model.").unwrap_or(name);
    if OTHERS.iter().any(|start| short.starts_with(start))
        || OF_OTHERS.iter().any(|part| short.contains(part))
        || COMPUTED.iter().any(|end| name.ends_with(end))
    {
        return None;
    }
    let mut name = name.replace("language_model.", "");
    // These are biases, though their names do not end like those of the others.
    for (old, new) in [
        ("e_score_correction_bias", "e_score_correction.bias"),
        (".expert_bias", ".expert_bias.bias"),
    ] {
        if let Some(start) = name.strip_suffix(old) {
            name = format!("{start}{new}");
        }
    }
    match settings.family.kind {
        // The first Gemmas score tokens with the table that reads them.
        Kind::Gemma | Kind::Gemma2 if name == "lm_head.weight" => return None,
        Kind::Hunyuan if name == "lm_head.weight" && settings.is_tied() => return None,
        Kind::Llama => name = name.replace("text_model.", ""),
        Kind::Qwen | Kind::QwenExperts => name = name.replace("thinker.", ""),
        Kind::QwenLinear => {
            let guesses = ["model.mtp.", "mtp."];
            let guesses = guesses.iter().find_map(|start| name.strip_prefix(start));
            if let Some(place) = guesses {
                if settings.is_inner_qwen() {
                    return None;
                }
                name = settings.name_of_guessing(place).unwrap_or(name);
            }
            name = name.replace(".dt_bias", ".dt_proj.bias");
        }
        Kind::Granite | Kind::GraniteHybrid => {
            let of_images = ["image_", "layerwise_projectors", "spatial_projectors"];
            if name.starts_with("encoder.") || of_images.iter().any(|part| name.contains(part)) {
                return None;
            }
        }
        Kind::Lfm2 => name = name.replace("lfm.", "model."),
        Kind::Ernie | Kind::ErnieExperts => {
            name = name.replace("ernie.", "model.");
            // These guess the tokens after the next one. No engine for GGUF files does so.
            if name.starts_with("model.mtp_") {
                return None;
            }
        }
        // These are settings in a GGUF file.
        Kind::Apertus if name.contains(".act_fn.") => return None,
        Kind::Gemma3n if name.ends_with("_scale") => name.push_str(".weight"),
        Kind::Gemma4 => {
            let is_of_experts = name.contains(".experts.") && !name.ends_with(".weight");
            if is_of_experts || name.ends_with(".layer_scalar") {
                name.push_str(".weight");
            }
        }
        Kind::Lfm3 => {
            if OF_LFM3.iter().any(|start| name.starts_with(start)) {
                return None;
            }
            name = name.replace("lfm.", "model.");
        }
        Kind::GptOss => {
            // These come before all others, see `add_packed`.
            if name.ends_with("_blocks") || name.ends_with("_scales") {
                return None;
            }
            if let Some(start) = name.strip_suffix("_proj_bias") {
                name = format!("{start}_proj.bias");
            }
            if name.ends_with(".sinks") {
                name.push_str(".weight");
            }
        }
        Kind::NemotronH => {
            if let Some(place) = name.strip_prefix("mtp.layers.") {
                name = settings.name_of_guessing_nemotron(place).unwrap_or(name);
            }
        }
        Kind::DeepSeek2 => {
            // The layers that guess ahead are of no use to llama.cpp but for GLM's.
            let layers = settings.layers + settings.guessing;
            let is_after_all = layer_of(&name).is_some_and(|(layer, _)| layer >= layers);
            if is_after_all || (name == "lm_head.weight" && settings.is_tied()) {
                return None;
            }
        }
        _ => {}
    }
    if matches!(
        settings.family.kind,
        Kind::Mamba2 | Kind::FalconH1 | Kind::GraniteHybrid | Kind::NemotronH
    ) {
        for (start, short) in [("model.backbone", "backbone"), ("model.lm_head", "lm_head")] {
            if let Some(rest) = name.strip_prefix(start) {
                name = format!("{short}{rest}");
            }
        }
        name = name.replace(".dt_bias", ".dt_proj.bias");
    }
    // Packed experts.
    if name.ends_with("mlp.experts.gate_up_proj") || name.ends_with("mlp.experts.down_proj") {
        name.push_str(".weight");
    }
    Some(name)
}

/// Tells how the activation function of an Apertus is bent. Each layer has four numbers
/// for that, which are tensors in its files.
pub fn tell_curves(settings: &Settings, weights: &Weights, facts: &mut Facts) -> Result<()> {
    if settings.family.kind != Kind::Apertus {
        return Ok(());
    }
    for number in ["alpha_n", "alpha_p", "beta", "eps"] {
        let of_layer = |layer: usize| {
            let name = format!("model.layers.{layer}.mlp.act_fn.{number}");
            let index = weights.find(&name);
            let index = index.ok_or_else(|| Error::format(format!("tensor {name} is missing")))?;
            let mut value = [0.0];
            weights.read(index, 0, 1, &mut value);
            Ok(value[0])
        };
        let values: Result<Vec<f32>> = (0..settings.layers).map(of_layer).collect();
        facts.set(format!("xielu.{number}"), &values?[..]);
    }
    Ok(())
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
            recurrent: settings.recurrent_layers()?,
            mamba2: settings.mamba2()?,
            list: Vec::new(),
            experts: BTreeMap::new(),
            halves: BTreeMap::new(),
            stacks: BTreeMap::new(),
            table: None,
        };
        for (name, values) in made {
            let (name, dims) = (name.to_string(), vec![values.len()]);
            parts.add(name, dims, Values::Made(values));
        }
        if settings.family.kind == Kind::GptOss {
            parts.add_packed()?;
        }
        for (index, weight) in weights.list.iter().enumerate() {
            if let Some(name) = name_of(settings, &weight.name) {
                parts.convert(index, &name, tokens)?;
            }
        }
        let mut left = parts.halves.keys().chain(parts.stacks.keys());
        if let Some(name) = left.next() {
            return Err(Error::format(format!(
                "one of the tensors that make {name} is missing"
            )));
        }
        match parts.experts.iter().find(|(_, left)| !left.is_empty()) {
            Some((layer, left)) => Err(Error::format(format!(
                "layer {layer} has {} matrices of experts where its {} experts need {} each",
                left.len(),
                settings.experts(),
                parts.matrices_of_expert()
            ))),
            None => Ok(parts.list),
        }
    }

    /// Adds a tensor of the new file.
    pub fn add(&mut self, name: String, dims: Vec<usize>, values: Values) {
        // What is small, or is computed with 32 bits in any case.
        const PLAIN: [&str; 7] = [
            "ffn_gate_inp",
            "ffn_gate_inp_shexp",
            "shortconv.conv",
            "ssm_conv1d",
            "position_embd",
            "altup_correct_coef",
            "altup_predict_coef",
        ];
        let place = layer_of_gguf(&name).unwrap_or(&name);
        let place = place.strip_suffix(".weight");
        // The gate of the experts that a Nemotron-H guesses with keeps the type of the
        // others. That is what llama.cpp's converter does with it, as the layer has another
        // number in the original.
        let guesses = self.settings.family.kind == Kind::NemotronH
            && name == format!("blk.{}.ffn_gate_inp.weight", self.settings.layers);
        let is_plain = dims.len() < 2
            || place.is_none_or(|place| place.ends_with("_norm") || PLAIN.contains(&place))
                && !guesses;
        self.list.push(Part {
            ty: match values {
                Values::Packed(_) => TensorType::Mxfp4,
                _ if is_plain => TensorType::F32,
                _ => self.ty,
            },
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
            if self.take_apart(index, layer, place)? {
                return Ok(());
            }
        }
        if let Some((name, number, count)) = self.stack_of(name)? {
            return self.stack(name, count, number, index);
        }
        if self.settings.answers.is_some() && self.add_answers(index, name) {
            return Ok(());
        }
        let new = gguf_name(self.settings, name).ok_or_else(|| {
            Error::unsupported(format!(
                "tensor {name}, which no {} is known to have",
                self.settings.config.class().unwrap_or("such model")
            ))
        })?;
        match new.as_str() {
            "token_embd.weight" => self.table = Some(index),
            // Many a Mamba has its table of tokens twice.
            "output.weight" if kind == Kind::Mamba => {
                let is_table = |table| self.weights.are_equal(table, index);
                if self.table.is_some_and(is_table) {
                    return Ok(());
                }
            }
            _ => {}
        }
        if kind == Kind::Cohere2 && new.ends_with(".bias") {
            return match self.weights.is_zero(index) {
                true => Ok(()),
                false => Err(Error::unsupported(format!(
                    "{name} is a bias other than zero, which a Cohere 2 has no use for"
                ))),
            };
        }
        let dims = self.dims_of(index, &new, tokens);
        let rows = match layer_of(name) {
            Some((_, place)) => {
                let shape = &self.weights.list[index].shape;
                self.settings.rows_of_linear(place, index, shape)?
            }
            None => None,
        };
        let rows = match rows {
            Some(rows) => rows,
            None => self.rows_of(index, name, &new, &dims)?,
        };
        let is_less_one = kind.has_norms_less_one()
            && name.ends_with("norm.weight")
            && !name.ends_with("linear_attn.norm.weight");
        let change = match kind {
            _ if is_less_one => Change::Plus(1.0),
            _ if name.ends_with(".A_log") => Change::MinusExp,
            Kind::FalconH1 => self.settings.factors_of_falcon(name)?,
            _ => Change::Nothing,
        };
        self.add_or_join(new, dims, rows.changed(change));
        Ok(())
    }

    /// The shape of the tensor `index` in the new file, where it is called `new`.
    fn dims_of(&self, index: usize, new: &str, tokens: usize) -> Vec<usize> {
        let mut dims = self.weights.list[index].shape.clone();
        let place = layer_of_gguf(new).unwrap_or(new);
        // A convolution has one input for each output.
        let is_convolution = matches!(place, "shortconv.conv.weight" | "ssm_conv1d.weight");
        if is_convolution && dims.len() == 3 {
            dims.remove(1);
        }
        dims.reverse();
        match (&self.mamba2, place) {
            (Some(_), "ssm_a" | "ssm_d") if dims.len() == 1 => dims.insert(0, 1),
            (Some(sizes), "ssm_norm.weight") if dims == [sizes.inner] => {
                dims = vec![sizes.inner / sizes.groups, sizes.groups];
            }
            _ => {}
        }
        match (self.settings.family.kind, new) {
            (Kind::Gemma3 | Kind::Gemma4, "token_embd.weight") if dims.len() == 2 => {
                dims[1] = dims[1].min(tokens);
            }
            // The tokens that stand for images and sounds have no rows of their own.
            (Kind::Gemma3n, "token_embd.weight" | "per_layer_token_embd.weight")
                if dims.len() == 2 =>
            {
                let all = self.settings.config.whole("vocab_size").unwrap_or(0);
                // They are few. A wrong number must not fill the drive with zeros, and is
                // found when the vocabulary has another one.
                dims[1] = dims[1].max(all.min(2 * dims[1]));
            }
            _ => {}
        }
        dims
    }

    /// The rows of the tensor `index`, which has the shape `dims` in the new file. Those of
    /// queries and keys may change places.
    fn rows_of(&self, index: usize, name: &str, new: &str, dims: &[usize]) -> Result<Rows> {
        let cols = dims.first().copied().unwrap_or(1);
        let mut count = dims.iter().skip(1).product();
        let shape = &self.weights.list[index].shape;
        match self.settings.family.kind {
            // Rows that are not there are zeros.
            Kind::Gemma3n if shape.len() == 2 => count = shape[0],
            Kind::GptNeoX if new.contains(".attn_qkv.") => {
                return self.gather_heads(index, name);
            }
            _ => {}
        }
        let rows = Rows::new(vec![(index, 0)], count, cols);
        let heads = match () {
            _ if !self.settings.family.kind.is_reordered() => return Ok(rows),
            _ if new.contains(".attn_q.") => self.settings.heads()?,
            _ if new.contains(".attn_k.") => self.settings.key_heads()?,
            _ => return Ok(rows),
        };
        let outputs = dims.get(1).copied().unwrap_or(cols);
        if heads == 0 || outputs == 0 || outputs % (2 * heads) != 0 {
            return Err(Error::format(format!(
                "tensor {name} has {outputs} rows, which do not fit {heads} heads"
            )));
        }
        Ok(match dims.len() {
            // The values of a bias change places like the rows of the matrix.
            1 => {
                let old = |place| old_place(place, outputs / heads) as u32;
                rows.with_places((0..outputs).map(old).collect())
            }
            _ => rows.for_heads(heads),
        })
    }

    /// The rows of the matrix or the bias for queries, keys and values of a GPT-NeoX. It has
    /// the three of a head next to each other. A GGUF file has the queries of all heads
    /// first, then the keys, then the values.
    fn gather_heads(&self, index: usize, name: &str) -> Result<Rows> {
        let heads = self.settings.heads()?;
        let shape = &self.weights.list[index].shape;
        let rows = shape.first().copied().unwrap_or(0);
        if rows == 0 || rows % (3 * heads) != 0 || shape.len() > 2 {
            return Err(Error::format(format!(
                "tensor {name} has the shape {shape:?}, which does not fit {heads} heads"
            )));
        }
        let each = rows / (3 * heads);
        // Where a head has what comes next.
        let old = (0..3).flat_map(|part| (0..heads).map(move |head| (3 * head + part) * each));
        Ok(match shape.get(1) {
            Some(cols) => Rows::new(old.map(|row| (index, row)).collect(), each, *cols),
            None => {
                let places = old.flat_map(|first| first as u32..(first + each) as u32);
                Rows::new(vec![(index, 0)], 1, rows).with_places(places.collect())
            }
        })
    }

    /// What the tensor `name` is a part of, if several of them are one tensor in a GGUF
    /// file. Returns the name of that one, the number of this part, and how many there are.
    fn stack_of(&self, name: &str) -> Result<Option<(String, usize, usize)>> {
        let number = |name: &str, start: &str| -> Option<usize> {
            name.strip_prefix(start)?
                .strip_suffix(".weight")?
                .parse()
                .ok()
        };
        match self.settings.family.kind {
            // It has each token in four forms, and a matrix for each but the first.
            Kind::Gemma3n => {
                for (start, new) in [
                    ("model.altup_projections.", "altup_proj.weight"),
                    (
                        "model.altup_unembed_projections.",
                        "altup_unembd_proj.weight",
                    ),
                ] {
                    if let Some(number) = number(name, start) {
                        return Ok(Some((new.to_string(), number, 3)));
                    }
                }
            }
            // The larger ones have a norm for each head.
            Kind::StableLm => {
                let (settings, layer) = (self.settings, layer_of(name));
                for (start, new, heads) in [
                    ("q_layernorm", "attn_q_norm", settings.heads()?),
                    ("k_layernorm", "attn_k_norm", settings.key_heads()?),
                ] {
                    let start = format!("self_attn.{start}.norms.");
                    let of_head =
                        layer.and_then(|(layer, place)| Some((layer, number(place, &start)?)));
                    if let Some((layer, head)) = of_head {
                        return Ok(Some((format!("blk.{layer}.{new}.weight"), head, heads)));
                    }
                }
            }
            _ => {}
        }
        Ok(None)
    }

    /// Notes that the tensor `index` is the one with this number among the `count` that
    /// make `name`. Once all have come it is added.
    fn stack(&mut self, name: String, count: usize, number: usize, index: usize) -> Result<()> {
        let stack = self.stacks.entry(name.clone()).or_default();
        stack.insert(number, index);
        if stack.len() < count {
            return Ok(());
        }
        let stack = std::mem::take(stack);
        self.stacks.remove(&name);
        let shape = &self.weights.list[index].shape;
        let are_alike = stack.iter().enumerate().all(|(at, (number, index))| {
            at == *number && self.weights.list[*index].shape == *shape
        });
        let mut dims: Vec<usize> = shape.iter().rev().copied().collect();
        let Some((&cols, true)) = dims.first().map(|cols| (cols, are_alike)) else {
            return Err(Error::format(format!(
                "the {count} tensors that make {name} are not alike"
            )));
        };
        let rows = dims[1..].iter().product();
        let from = stack.into_values().map(|index| (index, 0)).collect();
        dims.push(count);
        self.add(name, dims, Values::Read(Rows::new(from, rows, cols)));
        Ok(())
    }

    /// Adds a tensor, or keeps it until the other half of what it is a part of has come.
    ///
    /// The recurrent layers of a Qwen3.5 compute two pairs of matrices from the same
    /// values. It is quicker to have each pair in one.
    fn add_or_join(&mut self, name: String, dims: Vec<usize>, rows: Rows) {
        let joined = match layer_of_blocks(&name) {
            Some((layer, place)) if self.recurrent.get(layer) == Some(&true) => match place {
                "attn_qkv.weight" => Some(("attn_qkv_gate", true, layer)),
                "attn_gate.weight" => Some(("attn_qkv_gate", false, layer)),
                "ssm_beta.weight" => Some(("ssm_beta_alpha", true, layer)),
                "ssm_alpha.weight" => Some(("ssm_beta_alpha", false, layer)),
                _ => None,
            },
            _ => None,
        };
        let joined = joined.filter(|_| matches!(self.settings.name, "qwen35" | "qwen35moe"));
        let Some((joined, is_upper, layer)) = joined else {
            return self.add(name, dims, Values::Read(rows));
        };
        let joined = format!("blk.{layer}.{joined}.weight");
        let half = Half {
            is_upper,
            rows,
            dims,
        };
        let Some(other) = self.halves.remove(&joined) else {
            self.halves.insert(joined, half);
            return;
        };
        let (upper, lower) = match other.is_upper {
            true => (other, half),
            false => (half, other),
        };
        let count = |half: &Half| half.dims.get(1).copied().unwrap_or(1);
        let dims = vec![upper.dims[0], count(&upper) + count(&lower)];
        let rows = upper.rows.followed_by(lower.rows);
        self.add(joined, dims, Values::Read(rows));
    }

    /// Adds the scores of a model that answers with one of two tokens and scores no others.
    /// Returns whether the tensor is needed for nothing else.
    fn add_answers(&mut self, index: usize, name: &str) -> bool {
        let Some([yes, no]) = self.settings.answers else {
            return false;
        };
        let is_tied = self.settings.is_tied();
        let scores = if is_tied { "embed_tokens" } else { "lm_head" };
        let shape = &self.weights.list[index].shape;
        if !name.contains(scores) || shape.len() != 2 || yes.max(no) >= shape[0] {
            return false;
        }
        let dims = vec![shape[1], 2];
        let rows = Rows::new(vec![(index, yes), (index, no)], 1, shape[1]);
        self.add("cls.output.weight".to_string(), dims, Values::Read(rows));
        !is_tied
    }

    /// How many matrices an expert has. Those of a Nemotron-H have none for a gate.
    fn matrices_of_expert(&self) -> usize {
        match self.settings.family.kind {
            Kind::NemotronH => 2,
            _ => 3,
        }
    }

    /// Makes one tensor of each of the matrices of the experts of a layer, once all of
    /// them have come.
    fn join_experts(&mut self, layer: usize) -> Result<()> {
        let count = self.settings.experts();
        let all = self.matrices_of_expert() * count.max(1);
        let experts = self.experts.entry(layer).or_default();
        if experts.len() < all {
            return Ok(());
        }
        let experts = std::mem::take(experts);
        // In the order of their old names, as llama.cpp has them for most models.
        let mut matrices = [
            ("down_proj", "ffn_down_exps"),
            ("gate_proj", "ffn_gate_exps"),
            ("up_proj", "ffn_up_exps"),
            ("w1", "ffn_gate_exps"),
            ("w2", "ffn_down_exps"),
            ("w3", "ffn_up_exps"),
        ];
        if self.settings.family.kind == Kind::ErnieExperts {
            matrices[..3].rotate_left(1);
        }
        for (old, new) in matrices {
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
            let rows = Rows::new(from, shape[0], shape[1]);
            let dims = vec![shape[1], shape[0], count];
            let name = format!("blk.{layer}.{new}.weight");
            self.add(name, dims, Values::Read(rows));
        }
        Ok(())
    }
}

/// The number of the layer and the place in it, from the name in a GGUF file.
fn layer_of_blocks(name: &str) -> Option<(usize, &str)> {
    let (layer, place) = name.strip_prefix("blk.")?.split_once('.')?;
    Some((layer.parse().ok()?, place))
}

/// Only the place.
fn layer_of_gguf(name: &str) -> Option<&str> {
    layer_of_blocks(name).map(|(_, place)| place)
}

/// The number of the expert that a matrix belongs to, and what it is called there.
fn expert_of(place: &str) -> Option<(usize, &str)> {
    let place = [
        "mlp.experts.",
        "block_sparse_moe.experts.",
        "feed_forward.experts.",
        "mixer.experts.",
    ]
    .iter()
    .find_map(|start| place.strip_prefix(start))?;
    let (expert, matrix) = place.strip_suffix(".weight")?.split_once('.')?;
    Some((expert.parse().ok()?, matrix))
}

#[cfg(test)]
mod tests {
    use super::*;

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
