//! LoRA adapters in the form of Hugging Face's PEFT library.
//!
//! Training may leave a model as it is and put what it learned beside it. For some of the
//! matrices it then has two small ones, `A` and `B`, and the model computes as if
//! `gain * B A` was added to the large one. This makes the GGUF file of them that
//! `--lora` takes, as llama.cpp's `convert_lora_to_gguf.py` does.
//!
//! A GGUF file may have the rows of a matrix in another order than the original model, its
//! columns for rows, or several matrices in one. What is added has to follow. So the large
//! matrices are listed as if they were in the files, and the converter says where each of
//! their rows goes. `B` has a row for each of them and `A` a column for each of their
//! values, so that says where those go, too.
//!
//! The settings of an adapter may ask for another gain than the usual one, for all
//! matrices (`use_rslora`) or for some (`alpha_pattern`). llama.cpp's converter does not
//! look there, and such an adapter is too weak or too strong with its file. The one that is
//! made here has the right gain.

use std::path::{Path, PathBuf};

use super::config::Config;
use super::family::Kind;
use super::rows::{Grid, Product};
use super::settings::Settings;
use super::tensors::{Part, Parts, Values};
use super::weights::{Number, Weights};
use super::{Options, read_json};
use crate::error::{Error, Result};
use crate::gguf::Gguf;
use crate::json::Json;
use crate::quantize::Mix;
use crate::tensor::TensorType;
use crate::tokenizer::Regex;

/// The settings and the weights of an adapter.
const CONFIG: &str = "adapter_config.json";
const WEIGHTS: &str = "adapter_model.safetensors";

/// Settings for adapters that are more than two small matrices beside each large one, or
/// have those in another form.
const BEYOND: [&str; 5] = [
    "use_dora",
    "lora_bias",
    "layer_replication",
    "use_qalora",
    "use_bdlora",
];

/// Ways to begin a training that take a part out of the model itself. Such an adapter does
/// not fit the model as it was published. PEFT can save one that does.
const OUT_OF_MODEL: [&str; 6] = ["pissa", "olora", "corda", "astra", "loftq", "lora_ga"];

/// An adapter that is to be converted.
pub struct Adapter {
    pub weights: Weights,
    pub parts: Vec<Part>,
    /// What the model that it is for is called in GGUF files.
    pub architecture: &'static str,
    pub mix: Mix,
    /// The gain times the rank, as a GGUF file has it.
    pub alpha: f32,
    /// The tokens that turn it on, if it waits for some.
    pub invocation: Vec<u32>,
}

/// What a tensor of an adapter is.
#[derive(Clone, Copy, PartialEq)]
enum Role {
    /// One of the two matrices, `A` or `B`.
    Half(usize),
    /// The same for a table whose rows are looked up. Their product has its columns for
    /// rows.
    HalfOfTable(usize),
    /// A norm that replaces the one of the model.
    Norm,
    /// A matrix of the model, as it was.
    Model,
}

/// What a tensor of the model is changed with.
enum Source {
    /// The tensor with this number.
    Whole(usize),
    /// The product of two of them, and what it is multiplied with before the usual gain.
    Product(Product, f32),
}

/// Whether there is an adapter in `folder`, and no model.
pub fn is_in(folder: &Path) -> bool {
    folder.join(CONFIG).is_file()
}

/// The files that an adapter in `folder` is made of.
pub fn files_in(folder: &Path) -> [PathBuf; 2] {
    [CONFIG, WEIGHTS].map(|name| folder.join(name))
}

impl Adapter {
    /// Reads the adapter in `folder`, and decides what becomes of each tensor. The model that
    /// it is for may be here as `file` already.
    pub fn read(folder: &Path, options: &Options, file: Option<&Gguf>) -> Result<Adapter> {
        let config = read_json(&folder.join(CONFIG))?;
        check(&config)?;
        let base = match file {
            Some(file) => Config::of_file(file)?,
            None => base_of(&config, options.base.as_deref())?,
        };
        let mut settings = Settings::of(base)?;
        let path = folder.join(WEIGHTS);
        if !path.is_file() {
            return Err(Error::invalid(format!(
                "{} has no {WEIGHTS}. Weights in other files, such as adapter_model.bin, \
                 cannot be read",
                folder.display()
            )));
        }
        let weights = Weights::of_adapter(&path)?;
        let strength = Strength::read(&config)?;
        let (sources, large, alpha) = sources(&settings, &weights, &strength)?;
        settings.look_at(&large);
        let (mix, ty) = type_of(&weights, options.mix)?;
        let list = Parts::list(&settings, &large, ty, usize::MAX, Vec::new())?;
        Ok(Adapter {
            parts: take_apart(list, &sources, &large, ty)?,
            weights,
            architecture: settings.name,
            mix,
            alpha,
            invocation: invocation(&config)?,
        })
    }
}

/// Refuses adapters that a GGUF file has no place for.
fn check(config: &Json) -> Result<()> {
    let kind = config.get("peft_type").and_then(Json::as_str);
    let kind = kind.unwrap_or("LORA");
    if kind != "LORA" {
        return Err(Error::unsupported(format!(
            "converting an adapter of the kind {kind}"
        )));
    }
    let is_set = |key: &&&str| match config.get(key) {
        None | Some(Json::Null | Json::Bool(false)) => false,
        Some(Json::Array(list)) => !list.is_empty(),
        Some(Json::Object(members)) => !members.is_empty(),
        Some(_) => true,
    };
    if let Some(key) = BEYOND.iter().find(is_set) {
        return Err(Error::unsupported(format!(
            "converting an adapter that was trained with {key}"
        )));
    }
    let start = config.get("init_lora_weights").and_then(Json::as_str);
    let start = start.unwrap_or_default().to_ascii_lowercase();
    if OUT_OF_MODEL.iter().any(|name| start.starts_with(name)) {
        return Err(Error::invalid(format!(
            "the adapter was trained with init_lora_weights={start}, so it only fits a model \
             that was changed for it. PEFT saves one for the usual model with \
             save_pretrained(..., path_initial_model_for_weight_conversion=...)"
        )));
    }
    Ok(())
}

/// The settings of the model that the adapter is for. It is a GGUF file, or a folder with a
/// `config.json`.
fn base_of(config: &Json, given: Option<&Path>) -> Result<Config> {
    let name = config.get("base_model_name_or_path").and_then(Json::as_str);
    let name = name.filter(|name| !name.is_empty());
    let has_settings = |folder: &Path| folder.join("config.json").is_file();
    match (given, name.map(Path::new)) {
        (Some(given), _) if given.is_file() => Config::of_file(&Gguf::open(given)?),
        (Some(given), _) if !has_settings(given) => Err(Error::invalid(format!(
            "{} has no config.json of a model",
            given.display()
        ))),
        (Some(folder), _) => Config::read(folder),
        (None, Some(folder)) if has_settings(folder) => Config::read(folder),
        _ => Err(Error::invalid(format!(
            "it is an adapter for {}. Give that model with --base: its GGUF file, or its folder, \
             of which only config.json is needed",
            name.unwrap_or("a model that it does not name")
        ))),
    }
}

/// The tokens that turn the adapter on.
fn invocation(config: &Json) -> Result<Vec<u32>> {
    let token = |token: &Json| u32::try_from(token.as_usize()?).ok();
    let tokens = config.get("alora_invocation_tokens").map(Json::as_array);
    let tokens = tokens.flatten().unwrap_or_default();
    let tokens: Option<Vec<u32>> = tokens.iter().map(token).collect();
    let tokens =
        tokens.ok_or_else(|| Error::format("alora_invocation_tokens is no list of tokens"))?;
    let text = config.get("invocation_string").and_then(Json::as_str);
    if tokens.is_empty() && text.is_some_and(|text| !text.is_empty()) {
        return Err(Error::unsupported(
            "an adapter that a text turns on (invocation_string). It needs the tokens of that \
             text as alora_invocation_tokens",
        ));
    }
    Ok(tokens)
}

/// The type of the new file, which is also the one of its matrices.
fn type_of(weights: &Weights, wanted: Option<Mix>) -> Result<(Mix, TensorType)> {
    let matrix = weights.list.iter().find(|weight| weight.shape.len() > 1);
    Ok(match (wanted, matrix.map(|matrix| matrix.number)) {
        (Some(Mix::F16), _) | (None, Some(Number::Weight(TensorType::F16))) => {
            (Mix::F16, TensorType::F16)
        }
        (Some(Mix::Bf16), _) | (None, Some(Number::Weight(TensorType::BF16))) => {
            (Mix::Bf16, TensorType::BF16)
        }
        (Some(Mix::F32) | None, _) => (Mix::F32, TensorType::F32),
        (Some(Mix::Q8_0), _) => (Mix::Q8_0, TensorType::Q8_0),
        (Some(_), _) => {
            return Err(Error::unsupported(
                "an adapter with other types than F32, F16, BF16 and Q8_0",
            ));
        }
    })
}

/// How much of the products is added: the gain times the rank.
struct Strength {
    alpha: f64,
    /// Another one for the modules whose names end like this. The first that fits counts.
    patterns: Vec<(Regex, f64)>,
    /// Whether it is divided by the root of the rank, and not by the rank.
    by_root: bool,
}

impl Strength {
    fn read(config: &Json) -> Result<Strength> {
        let alpha = config.get("lora_alpha").and_then(Json::as_f64);
        let alpha = alpha.filter(|alpha| *alpha != 0.0);
        let alpha =
            alpha.ok_or_else(|| Error::format(format!("{CONFIG} does not say a lora_alpha")))?;
        let mut patterns = Vec::new();
        if let Some(Json::Object(members)) = config.get("alpha_pattern") {
            for (pattern, alpha) in members {
                let wrong = || Error::format(format!("alpha_pattern: {pattern:?} is wrong"));
                let regex = Regex::new(&format!("(?:.*\\.)?(?:{pattern})$"));
                let regex = regex.map_err(|_| wrong())?;
                patterns.push((regex, alpha.as_f64().ok_or_else(wrong)?));
            }
        }
        Ok(Strength {
            alpha,
            patterns,
            by_root: config.get("use_rslora").and_then(Json::as_bool) == Some(true),
        })
    }

    /// The one for the matrix `name`, whose two small ones have this rank.
    fn of(&self, name: &str, rank: usize) -> f64 {
        let module = name.strip_suffix(".weight").unwrap_or(name);
        let fits = |regex: &Regex| {
            let mut fits = false;
            regex.replace(module, &mut |found| {
                fits |= found.len() == module.len();
                String::new()
            });
            fits
        };
        let own = self.patterns.iter().find(|(regex, _)| fits(regex));
        let alpha = own.map_or(self.alpha, |(_, alpha)| *alpha);
        match self.by_root {
            true => alpha * (rank as f64).sqrt(),
            false => alpha,
        }
    }
}

/// What the tensor `name` of an adapter is, and the name of the one of the model that it
/// belongs to.
fn role_of(name: &str) -> Option<(Role, String)> {
    let name = name.replace("base_model.model.", "");
    for (ending, role) in [
        (".lora_A.weight", Role::Half(0)),
        (".lora_B.weight", Role::Half(1)),
        (".lora_embedding_A", Role::HalfOfTable(0)),
        (".lora_embedding_B", Role::HalfOfTable(1)),
        (".base_layer.weight", Role::Model),
    ] {
        if let Some(start) = name.strip_suffix(ending) {
            return Some((role, format!("{start}.weight")));
        }
    }
    // The tools that take an adapter out of a trained model add its norms.
    let is_norm = name.contains("_layernorm") || name.contains(".norm");
    is_norm.then_some((Role::Norm, name))
}

/// Lists what is changed in the model: with what, and the tensors themselves, of which only
/// the names and shapes are known. The last value is the strength that the new file has.
/// Where it is another one, that is made up for in the product.
fn sources(
    settings: &Settings,
    weights: &Weights,
    strength: &Strength,
) -> Result<(Vec<Source>, Weights, f32)> {
    let (mut sources, mut large) = (Vec::new(), Vec::new());
    // The two halves of each matrix, and whether it is a table.
    let mut pairs: Vec<(String, [Option<usize>; 2], bool)> = Vec::new();
    for (index, weight) in weights.list.iter().enumerate() {
        let (role, name) = role_of(&weight.name).ok_or_else(|| unknown(&weight.name))?;
        let (half, is_table) = match role {
            Role::Half(half) => (half, false),
            Role::HalfOfTable(half) => (half, true),
            Role::Norm => {
                large.push((name, weight.number, weight.shape.clone()));
                sources.push(Source::Whole(index));
                continue;
            }
            Role::Model => continue,
        };
        let place = pairs.iter().position(|(other, _, _)| *other == name);
        let place = place.unwrap_or_else(|| {
            pairs.push((name, [None; 2], is_table));
            pairs.len() - 1
        });
        pairs[place].1[half] = Some(index);
    }
    let mut alpha = None;
    for (name, halves, is_table) in pairs {
        let [Some(a), Some(b)] = halves else {
            return Err(Error::format(format!(
                "the adapter has only one of the two matrices for {name}"
            )));
        };
        let shape = |index: usize| &weights.list[index].shape[..];
        let (&[rank, inputs], &[outputs, other]) = (shape(a), shape(b)) else {
            return Err(Error::unsupported(format!(
                "an adapter for {name}, which is no plain matrix"
            )));
        };
        if rank != other || rank == 0 {
            return Err(Error::format(format!(
                "the two matrices for {name} do not fit each other"
            )));
        }
        // GPT-2 has its matrices the other way around, with a row for each input.
        let is_turned = is_table || settings.family.kind == Kind::Gpt2 && name.contains(".c_");
        let (rows, cols, factors) = match is_turned {
            false => (outputs, inputs, [(b, [rank, 1]), (a, [inputs, 1])]),
            true => (inputs, outputs, [(a, [1, inputs]), (b, [1, rank])]),
        };
        let product = Product {
            factors: factors.map(|(index, steps)| Grid { index, steps }),
            rank,
            cols,
        };
        let own = strength.of(&name, rank);
        let alpha = *alpha.get_or_insert(own);
        large.push((name, weights.list[a].number, vec![rows, cols]));
        sources.push(Source::Product(product, (own / alpha) as f32));
    }
    let alpha = alpha.unwrap_or(strength.alpha) as f32;
    Ok((sources, Weights::of_shapes(large), alpha))
}

/// Why a tensor that is neither `A` nor `B` keeps an adapter from being converted.
fn unknown(name: &str) -> Error {
    let tables = ["embed_tokens", "lm_head"];
    match tables.iter().any(|table| name.contains(table)) {
        true => Error::unsupported(format!(
            "an adapter with a table of tokens of its own ({name}), as it gets when tokens are \
             added. Merge it into the model and convert that"
        )),
        false => Error::unsupported(format!("tensor {name}, which is no part of a LoRA adapter")),
    }
}

/// Makes the two small matrices of each tensor in `list`. Those are the tensors of the new
/// model, made of the `large` ones.
fn take_apart(
    list: Vec<Part>,
    sources: &[Source],
    large: &Weights,
    ty: TensorType,
) -> Result<Vec<Part>> {
    let mut parts = Vec::new();
    let mut is_used = vec![false; sources.len()];
    for part in list {
        let Part {
            name, dims, values, ..
        } = part;
        let Values::Read(rows) = values else {
            continue;
        };
        rows.tensors().for_each(|index| is_used[index] = true);
        let product = |index: usize| match &sources[index] {
            Source::Product(product, _) => Some(*product),
            Source::Whole(_) => None,
        };
        let first = rows.tensors().next().unwrap_or(0);
        let more = match &sources[first] {
            Source::Product(_, more) => *more,
            // A norm stays one, and is computed with 32 bits in any case.
            Source::Whole(index) => {
                parts.push(Part {
                    name,
                    dims,
                    ty: TensorType::F32,
                    values: Values::Read(rows.of_tensor(*index)),
                });
                continue;
            }
        };
        let is_stacked = dims.len() > 2;
        let factors = rows
            .factors(is_stacked, &product)
            .filter(|_| dims.len() > 1);
        let [left, right] = factors.ok_or_else(|| {
            Error::unsupported(format!(
                "an adapter for {name}, which is made of more than one matrix"
            ))
        })?;
        let rank = right.each();
        let of_all = |first: usize, second: usize| [&[first, second][..], &dims[2..]].concat();
        let left = (of_all(rank, dims[1]), left.times(more));
        // The rows of a table are looked up, and not multiplied with. So it is the first of
        // the two matrices that has a row for each token.
        let halves = match name.ends_with("token_embd.weight") {
            true => [left, (vec![rank, dims[0]], right.turned_around(dims[0]))],
            false => [(of_all(dims[0], rank), right), left],
        };
        for (half, (dims, rows)) in ["lora_a", "lora_b"].iter().zip(halves) {
            // A row with few values has no 8-bit form.
            let has_no_blocks = ty == TensorType::Q8_0 && dims[0] % 32 != 0;
            parts.push(Part {
                name: format!("{name}.{half}"),
                dims,
                ty: if has_no_blocks { TensorType::F16 } else { ty },
                values: Values::Read(rows),
            });
        }
    }
    // What an adapter changes in the parts for images and sounds has no place here. All else
    // must have found one.
    let is_lost = |(index, used): (usize, &bool)| {
        let name = &large.list[index].name;
        (!used && name.contains("lm_head")).then_some(name)
    };
    if let Some(name) = is_used.iter().enumerate().find_map(is_lost) {
        return Err(Error::unsupported(format!(
            "an adapter for {name}. The model scores tokens with the table that it reads them \
             with, and that is not changed"
        )));
    }
    match parts.is_empty() {
        true => Err(Error::invalid(
            "the adapter changes nothing in a language model",
        )),
        false => Ok(parts),
    }
}
