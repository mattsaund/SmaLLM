//! What a GGUF file says about how to run a model, from the settings in `config.json`.
//!
//! Most models have the same settings, under one of a few names each
//! ([`Settings::tell_usual`]). What a family has beyond that is in
//! [`Settings::tell`]. The keys come in the order in which llama.cpp's converter writes
//! them.

use std::f32::consts::PI;
use std::path::Path;

use super::config::Config;
use super::facts::{Fact, Facts};
use super::family::{Family, Kind};
use super::{read_json, vocab};
use crate::error::{Error, Result};
use crate::json::Json;

/// The settings of a model that is converted.
pub struct Settings {
    pub family: &'static Family,
    pub config: Config,
    /// How it turns queries and keys by their positions. Models say that in several
    /// places.
    rope: Config,
    /// How many layers it has.
    pub layers: usize,
    /// The tokens `yes` and `no` of a model that says whether a text answers a question.
    pub answers: Option<[usize; 2]>,
}

/// The pooling of a model that ranks texts by a score.
const RANK: usize = 4;

/// What Qwen3's rerankers are asked, in the words of their makers.
const RERANK: &str = "<|im_start|>system\n\
    Judge whether the Document meets the requirements based on the Query and the Instruct \
    provided. Note that the answer can only be \"yes\" or \"no\".<|im_end|>\n\
    <|im_start|>user\n\
    <Instruct>: Given a web search query, retrieve relevant passages that answer the query\n\
    <Query>: {query}\n\
    <Document>: {document}<|im_end|>\n\
    <|im_start|>assistant\n<think>\n\n</think>\n\n";

/// A tensor that the model's files do not have: its name and its values.
pub type Made = (&'static str, Vec<f32>);

impl Settings {
    /// Reads the settings of the model in `folder`.
    pub fn read(folder: &Path) -> Result<Settings> {
        let mut config = Config::read(folder)?;
        let family = Family::of(&config)?;
        config.complete(family.defaults());
        if config.get("quantization_config").is_some() {
            return Err(Error::unsupported(
                "converting a model whose weights are quantized already",
            ));
        }
        let layers = config.needed(&["num_hidden_layers", "n_layers", "n_layer", "num_layers"])?;
        let answers = match family.name == "qwen3" && is_reranker(&config, folder) {
            true => Some(vocab::ids_of(folder, ["yes", "no"])?),
            false => None,
        };
        let mut settings = Settings {
            family,
            rope: rope_of(&config),
            config,
            layers,
            answers,
        };
        settings.complete()?;
        Ok(settings)
    }

    /// Fills in what follows from other settings.
    fn complete(&mut self) -> Result<()> {
        let heads = self.heads()?;
        let config = &mut self.config;
        if config.get("num_key_value_heads").is_none() {
            config.set("num_key_value_heads", Json::Whole(heads as i128));
        }
        let computes_head = matches!(self.family.name, "llama" | "arcee" | "seed_oss")
            && !matches!(
                config.class(),
                Some("MistralForCausalLM" | "MixtralForCausalLM")
            );
        if computes_head && config.get("head_dim").is_none() {
            let width = config.needed(&["hidden_size"])? / heads;
            config.set("head_dim", Json::Whole(width as i128));
        }
        match self.family.kind {
            // The larger ones have no use for theirs.
            Kind::Granite => config.remove("head_dim"),
            Kind::Lfm2 => {
                let size = feed_forward_of_lfm2(config)?;
                config.set("computed_feed_forward", Json::Whole(size as i128));
            }
            _ if self.family.name == "smollm3" && config.get("no_rope_layers").is_none() => {
                let every = config.needed(&["no_rope_layer_interval"])?.max(1);
                let turns = |layer| Json::Whole(((layer + 1) % every != 0).into());
                config.set(
                    "no_rope_layers",
                    Json::Array((0..self.layers).map(turns).collect()),
                );
            }
            _ => {}
        }
        Ok(())
    }

    /// How many heads the attention has.
    pub fn heads(&self) -> Result<usize> {
        let heads = self.config.needed(&["num_attention_heads", "n_head"])?;
        match heads {
            0 => Err(Error::format("config.json says that there are no heads")),
            heads => Ok(heads),
        }
    }

    /// How many heads its keys have.
    pub fn key_heads(&self) -> Result<usize> {
        self.config.needed(&["num_key_value_heads"])
    }

    /// How many experts each layer has, if it has any.
    pub fn experts(&self) -> usize {
        let count = self.config.first(&["num_local_experts", "num_experts"]);
        count.and_then(Json::as_usize).unwrap_or(0)
    }

    /// The width of a head, for a model that does not say it.
    fn head(&self) -> Result<usize> {
        match self.config.whole("head_dim") {
            Some(head) => Ok(head),
            None => Ok(self.config.needed(&["hidden_size"])? / self.heads()?),
        }
    }

    /// The settings of the rotation for layers that see everything.
    fn rope_of_full(&self) -> Config {
        let full = self.rope.get("full_attention");
        full.and_then(Config::from_json)
            .unwrap_or_else(|| self.rope.clone())
    }

    /// Writes down the settings of a model whose files get the type `file_type`.
    /// `folder` is where the model is.
    pub fn tell(&self, file_type: u32, folder: &Path, facts: &mut Facts) -> Result<()> {
        let config = &self.config;
        let mut told = Told {
            family: self.family.name,
            facts,
        };
        match self.family.kind {
            Kind::Gemma | Kind::Gemma2 => self.tell_gemma(file_type, &mut told)?,
            Kind::Phi2 => self.tell_phi2(file_type, &mut told)?,
            Kind::Phi3 | Kind::PhiExperts => self.tell_phi3(file_type, &mut told)?,
            _ => self.tell_usual(file_type, &mut told)?,
        }
        match self.family.kind {
            Kind::Llama | Kind::Ministral3 | Kind::Granite => {
                told.whole("vocab_size", config.needed(&["vocab_size"])?);
                told.whole("rope.dimension_count", self.head()?);
            }
            Kind::QwenExperts => {
                told.maybe_whole(
                    "expert_feed_forward_length",
                    config.whole("moe_intermediate_size"),
                );
                told.maybe_whole(
                    "expert_shared_feed_forward_length",
                    config.whole("shared_expert_intermediate_size"),
                );
            }
            Kind::Gemma3 => {
                // These are said a second time there, and keep their places.
                told.maybe_real(
                    "final_logit_softcapping",
                    config
                        .number("final_logit_softcapping")
                        .filter(|cap| *cap != 0.0),
                );
                if config.whole("sliding_window_pattern") != Some(1) {
                    told.whole(
                        "attention.sliding_window",
                        config.needed(&["sliding_window"])?,
                    );
                }
            }
            Kind::PhiExperts => {
                told.whole(
                    "expert_used_count",
                    config.needed(&["num_experts_per_tok"])?,
                );
                told.whole("expert_count", self.experts());
            }
            Kind::Olmo => {
                told.real("attention.layer_norm_epsilon", 1e-5);
                told.maybe_real("attention.clamp_kqv", config.number("clip_qkv"));
            }
            Kind::Olmo2 if config.has("sliding_window") => {
                told.whole(
                    "attention.sliding_window",
                    config.needed(&["sliding_window"])?,
                );
                let slides = self.sliding_layers();
                told.set("attention.sliding_window_pattern", &slides[..]);
            }
            Kind::OlmoExperts => told.real("attention.layer_norm_rms_epsilon", 1e-5),
            Kind::Lfm2 => {
                told.whole("vocab_size", config.needed(&["vocab_size"])?);
                told.whole("shortconv.l_cache", config.needed(&["conv_L_cache"])?);
            }
            _ => {}
        }
        match self.family.kind {
            Kind::Ministral3 if config.text("model_type") == Some("ministral3") => {
                let needed = |key: &str| {
                    let value = self.rope.number(key);
                    value.ok_or_else(|| Error::format(format!("config.json does not say {key}")))
                };
                told.real(
                    "rope.scaling.yarn_log_multiplier",
                    needed("mscale_all_dim")?,
                );
                told.real(
                    "attention.temperature_scale",
                    needed("llama_4_scaling_beta")?,
                );
            }
            Kind::Granite => {
                for (key, setting) in [
                    ("attention.scale", "attention_multiplier"),
                    ("embedding_scale", "embedding_multiplier"),
                    ("residual_scale", "residual_multiplier"),
                    ("logit_scale", "logits_scaling"),
                ] {
                    told.maybe_real(key, config.number(setting).filter(|scale| *scale != 0.0));
                }
                if self.family.name == "granitemoe" {
                    let shared = config.whole("shared_intermediate_size");
                    told.maybe_whole(
                        "expert_shared_feed_forward_length",
                        shared.filter(|size| *size != 0),
                    );
                }
            }
            Kind::Qwen => {
                told.maybe_whole("pooling_type", pooling_of(folder)?);
                if self.answers.is_some() {
                    told.whole("pooling_type", RANK);
                    let labels = ["yes", "no"].map(str::to_string);
                    told.set("classifier.output_labels", &labels[..]);
                    told.set("tokenizer.chat_template.rerank", RERANK);
                    let names = ["rerank".to_string()];
                    told.set("tokenizer.chat_templates", &names[..]);
                }
            }
            _ if self.family.name == "arcee" => {
                told.maybe_whole("pooling_type", pooling_of(folder)?)
            }
            _ => {}
        }
        Ok(())
    }

    /// The settings that most models have.
    fn tell_usual(&self, file_type: u32, told: &mut Told<'_>) -> Result<()> {
        let config = &self.config;
        let whole = |keys: &[&str]| config.first(keys).and_then(Json::as_usize);
        let real = |keys: &[&str]| config.first(keys).and_then(Json::as_f64);
        told.whole("block_count", self.layers);
        told.maybe_whole(
            "context_length",
            whole(&["max_position_embeddings", "n_ctx", "n_positions"]),
        );
        told.maybe_whole("embedding_length", whole(&["hidden_size", "n_embd", "dim"]));
        let feed_forward = match self.family.kind {
            Kind::Lfm2 => whole(&["computed_feed_forward"]),
            _ => whole(&["intermediate_size", "n_inner", "hidden_dim"]),
        };
        told.maybe_whole("feed_forward_length", feed_forward);
        told.whole("attention.head_count", self.heads()?);
        match self.family.kind {
            // Layers without attention have no heads.
            Kind::Lfm2 => {
                let heads = self.key_heads()? as i32;
                let of_layer = |kind: &String| if kind == "conv" { 0 } else { heads };
                let heads: Vec<i32> = self.layer_types().iter().map(of_layer).collect();
                told.set("attention.head_count_kv", &heads[..]);
            }
            _ => told.whole("attention.head_count_kv", self.key_heads()?),
        }
        let sees_all = [("is_causal", false), ("use_bidirectional_attention", true)]
            .iter()
            .any(|(key, value)| config.get(key).and_then(Json::as_bool) == Some(*value));
        if sees_all {
            told.set("attention.causal", false);
        }
        self.tell_rope(told)?;
        told.maybe_real(
            "attention.layer_norm_rms_epsilon",
            real(&["rms_norm_eps", "norm_eps"]),
        );
        told.maybe_real(
            "attention.layer_norm_epsilon",
            real(&["layer_norm_eps", "layer_norm_epsilon", "norm_epsilon"]),
        );
        told.maybe_whole(
            "expert_count",
            whole(&["num_local_experts", "num_experts", "n_routed_experts"]),
        );
        told.maybe_whole(
            "expert_used_count",
            whole(&["num_experts_per_tok", "num_experts_per_token"]),
        );
        if let Some(head) = config.whole("head_dim") {
            told.whole("attention.key_length", head);
            told.whole("attention.value_length", head);
        }
        told.set("general.file_type", file_type);
        Ok(())
    }

    /// How a model turns its queries and keys, and which of its layers do.
    fn tell_rope(&self, told: &mut Told<'_>) -> Result<()> {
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
            // The one of Llama 3 becomes a tensor. A dynamic one is computed anew for
            // each length, and does nothing within the length of the training.
            (None | Some("default" | "llama3" | "linear" | "yarn" | "dynamic"), _) => {}
            (Some(other), _) => {
                return Err(Error::unsupported(format!(
                    "positions that are scaled in the way {other:?}"
                )));
            }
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

    /// The settings of the first two Gemmas.
    fn tell_gemma(&self, file_type: u32, told: &mut Told<'_>) -> Result<()> {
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
            told.maybe_real(
                "attn_logit_softcapping",
                config.number("attn_logit_softcapping"),
            );
            told.maybe_real(
                "final_logit_softcapping",
                config.number("final_logit_softcapping"),
            );
            told.whole(
                "attention.sliding_window",
                config.needed(&["sliding_window"])?,
            );
        }
        Ok(())
    }

    /// The settings of Phi 1 and 2.
    fn tell_phi2(&self, file_type: u32, told: &mut Told<'_>) -> Result<()> {
        let config = &self.config;
        let (width, heads) = (config.needed(&["hidden_size", "n_embd"])?, self.heads()?);
        told.whole(
            "context_length",
            config.needed(&["n_positions", "max_position_embeddings"])?,
        );
        told.whole("embedding_length", width);
        told.whole("feed_forward_length", 4 * width);
        told.whole("block_count", self.layers);
        told.whole("attention.head_count", heads);
        told.whole("attention.head_count_kv", heads);
        let epsilon = config.first(&["layer_norm_epsilon", "layer_norm_eps"]);
        told.maybe_real(
            "attention.layer_norm_epsilon",
            epsilon.and_then(Json::as_f64),
        );
        told.whole("rope.dimension_count", self.turned()?);
        told.set("general.file_type", file_type);
        told.set("tokenizer.ggml.add_bos_token", false);
        Ok(())
    }

    /// The settings of Phi 3 and 4, also of those with experts.
    fn tell_phi3(&self, file_type: u32, told: &mut Told<'_>) -> Result<()> {
        let config = &self.config;
        told.whole(
            "context_length",
            config.needed(&["n_positions", "max_position_embeddings"])?,
        );
        told.whole("rope.scaling.original_context_length", self.trained_on()?);
        told.whole("embedding_length", config.needed(&["hidden_size"])?);
        told.whole(
            "feed_forward_length",
            config.needed(&["intermediate_size"])?,
        );
        told.whole("block_count", self.layers);
        told.whole("attention.head_count", self.heads()?);
        told.whole("attention.head_count_kv", self.key_heads()?);
        told.maybe_real(
            "attention.layer_norm_rms_epsilon",
            config.number("rms_norm_eps"),
        );
        told.whole("rope.dimension_count", self.turned()?);
        told.maybe_real("rope.freq_base", self.rope_of_full().number("rope_theta"));
        told.set("general.file_type", file_type);
        // None at all is a zero there, which tells Phi 4 from the others.
        let window = config.whole("sliding_window").unwrap_or(0);
        told.whole("attention.sliding_window", window);
        Ok(())
    }

    /// How many of the values of a head are turned.
    fn turned(&self) -> Result<usize> {
        let part = self.rope.number("partial_rotary_factor").unwrap_or(1.0);
        let width = self.config.needed(&["hidden_size", "n_embd"])?;
        Ok((part * width as f64) as usize / self.heads()?)
    }

    /// For how many positions the model was trained, before it was stretched.
    fn trained_on(&self) -> Result<usize> {
        self.rope.needed(&["original_max_position_embeddings"])
    }

    /// What kind each layer is.
    fn layer_types(&self) -> Vec<String> {
        if let Some(types) = self.config.get("layer_types").and_then(Json::as_array) {
            let text = |kind: &Json| kind.as_str().unwrap_or("").to_string();
            return types.iter().map(text).collect();
        }
        let full = self.config.get("full_attn_idxs").and_then(Json::as_array);
        let full: Option<Vec<usize>> =
            full.map(|full| full.iter().filter_map(Json::as_usize).collect());
        let kind = |layer: usize| match &full {
            Some(full) if !full.contains(&layer) => "conv".to_string(),
            _ => "full_attention".to_string(),
        };
        (0..self.layers).map(kind).collect()
    }

    /// Which layers of OLMo 3 only see what is near.
    fn sliding_layers(&self) -> Vec<bool> {
        match self.config.get("layer_types").is_some() {
            true => {
                let types = self.layer_types();
                types
                    .iter()
                    .map(|kind| kind == "sliding_attention")
                    .collect()
            }
            false => (0..self.layers).map(|layer| (layer + 1) % 4 != 0).collect(),
        }
    }

    /// The tensors that follow from the settings. How a long Phi 3 scales what it reads
    /// is said along with them.
    pub fn made(&self, facts: &mut Facts) -> Result<Vec<Made>> {
        let rope = self.rope_of_full();
        let is_llama3 = rope.text("rope_type").is_some_and(|kind| kind == "llama3");
        match self.family.kind {
            Kind::Llama | Kind::Ministral3 | Kind::Granite if is_llama3 => {
                let factors = llama3_factors(&rope, self.head()?);
                Ok(vec![("rope_freqs.weight", factors)])
            }
            Kind::Phi3 | Kind::PhiExperts => self.long_factors(facts),
            _ => Ok(Vec::new()),
        }
    }

    /// The factors for each frequency of a Phi 3 with a long context: for texts that
    /// are longer than those of the first training, and for others.
    fn long_factors(&self, facts: &mut Facts) -> Result<Vec<Made>> {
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
        let trained_on = self.trained_on()? as f64;
        let longest = self
            .config
            .needed(&["n_positions", "max_position_embeddings"])?;
        let scale = longest as f64 / trained_on;
        let attention = match self.rope.text("rope_type") {
            _ if scale <= 1.0 => 1.0,
            Some("longrope") => (1.0 + scale.ln() / trained_on.ln()).sqrt(),
            kind => {
                return Err(Error::unsupported(format!(
                    "positions that are scaled in the way {kind:?}"
                )));
            }
        };
        facts.set(
            format!("{}.rope.scaling.attn_factor", self.family.name),
            attention as f32,
        );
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
}

/// Writes facts about a model of one family.
struct Told<'a> {
    family: &'static str,
    facts: &'a mut Facts,
}

impl Told<'_> {
    /// Says `fact` under `key`, which belongs to the family unless it says otherwise.
    fn set(&mut self, key: &str, fact: impl Into<Fact>) {
        match key.starts_with("general.") || key.starts_with("tokenizer.") {
            true => self.facts.set(key, fact),
            false => self.facts.set(format!("{}.{key}", self.family), fact),
        }
    }

    fn whole(&mut self, key: &str, value: usize) {
        self.set(key, value as u32);
    }

    fn real(&mut self, key: &str, value: f64) {
        self.set(key, value as f32);
    }

    fn maybe_whole(&mut self, key: &str, value: Option<usize>) {
        if let Some(value) = value {
            self.whole(key, value);
        }
    }

    fn maybe_real(&mut self, key: &str, value: Option<f64>) {
        if let Some(value) = value {
            self.real(key, value);
        }
    }
}

/// Gathers how a model turns its queries and keys. Older files have that beside the
/// other settings, newer ones in a list of its own.
fn rope_of(config: &Config) -> Config {
    let own = match config.has("rope_parameters") {
        true => config.get("rope_parameters"),
        false => config.get("rope_scaling"),
    };
    let mut rope = own.and_then(Config::from_json).unwrap_or_default();
    if rope.has("full_attention") || rope.has("sliding_attention") {
        return rope;
    }
    if let Some(theta) = config.first(&["local_rope_theta", "rope_local_base_freq"]) {
        let sliding = Json::object([("rope_theta", theta.clone())]);
        rope.set("sliding_attention", sliding);
    }
    let global = config.first(&["global_rope_theta", "rope_theta", "rotary_emb_base"]);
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

/// Whether a Qwen3 was trained to say how well a text answers a question. Nothing but its
/// name tells it from the others.
fn is_reranker(config: &Config, folder: &Path) -> bool {
    let readme = std::fs::read_to_string(folder.join("README.md")).unwrap_or_default();
    let title = readme.to_lowercase().contains("# qwen3-reranker");
    let folder = folder.file_name().and_then(|name| name.to_str());
    let names = [folder, config.text("_name_or_path")];
    let is_its = |name: &str| name.to_lowercase().contains("qwen3-reranker");
    title || names.into_iter().flatten().any(is_its)
}

/// The width of the feed forward part of an LFM2, which its settings give as that of a
/// plain one.
fn feed_forward_of_lfm2(config: &Config) -> Result<usize> {
    let size = config.needed(&["block_ff_dim", "intermediate_size"])?;
    if config
        .get("block_auto_adjust_ff_dim")
        .and_then(Json::as_bool)
        != Some(true)
    {
        return Ok(size);
    }
    let factor = config.number("block_ffn_dim_multiplier").unwrap_or(1.0);
    let size = (factor * (2 * size / 3) as f64) as usize;
    let multiple = config.needed(&["block_multiple_of"])?.max(1);
    Ok(size.next_multiple_of(multiple))
}

/// How a model for embeddings makes one vector of a text, if the model in `folder` is
/// one: 1 for the mean of all, 2 for the first token and 3 for the last.
fn pooling_of(folder: &Path) -> Result<Option<usize>> {
    let modules = folder.join("modules.json");
    if !modules.is_file() {
        return Ok(None);
    }
    let modules = read_json(&modules)?;
    let is_pooling = |module: &&Json| {
        let kind = module.get("type").and_then(Json::as_str);
        kind.is_some_and(|kind| kind.ends_with("Pooling"))
    };
    let pooling = modules
        .as_array()
        .and_then(|modules| modules.iter().find(is_pooling));
    let Some(path) = pooling.and_then(|module| module.get("path")?.as_str()) else {
        return Ok(None);
    };
    let settings = read_json(&folder.join(path).join("config.json"))?;
    let says = |key: &str| settings.get(key).and_then(Json::as_bool) == Some(true);
    match settings.get("pooling_mode").and_then(Json::as_str) {
        _ if says("pooling_mode_mean_tokens") => Ok(Some(1)),
        _ if says("pooling_mode_cls_token") => Ok(Some(2)),
        _ if says("pooling_mode_lasttoken") => Ok(Some(3)),
        Some("mean") => Ok(Some(1)),
        Some("cls") => Ok(Some(2)),
        Some("lasttoken") => Ok(Some(3)),
        _ => Err(Error::unsupported(
            "a model that makes its embeddings neither of all tokens nor of the first or last",
        )),
    }
}
