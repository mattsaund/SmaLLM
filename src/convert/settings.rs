//! What a GGUF file says about how to run a model, from the settings in `config.json`.
//!
//! Most models have the same settings, under one of a few names each
//! ([`Settings::tell_usual`]). What a family has beyond that is in [`Settings::tell`].
//! Gemmas, models with experts, those with recurrent layers and some older ones have
//! files of their own for that. The keys come in the order in which llama.cpp's
//! converter writes them.

use std::path::Path;

use super::config::{Config, few};
use super::facts::{Fact, Facts};
use super::family::{Family, Kind};
use super::rope::rope_of;
use super::weights::Weights;
use super::{inside, read_json, vocab};
use crate::error::{Error, Result};
use crate::json::Json;

/// The settings of a model that is converted.
pub struct Settings {
    pub family: &'static Family,
    /// What GGUF files call the model. That is the name of its family, but for a Granite 4
    /// without recurrent layers.
    pub name: &'static str,
    pub config: Config,
    /// How it turns queries and keys by their positions. Models say that in several
    /// places.
    pub rope: Config,
    /// How many layers it has.
    pub layers: usize,
    /// How many layers come after those, which guess the tokens after the next one.
    pub guessing: usize,
    /// The tokens `yes` and `no` of a model that says whether a text answers a question.
    pub answers: Option<[usize; 2]>,
}

/// The pooling of a model that ranks texts by a score.
const RANK: usize = 4;

/// How the scores of experts become their shares, as GGUF files number it.
const SOFTMAX: usize = 1;
pub const SIGMOID: usize = 2;
const SQRT_SOFTPLUS: usize = 4;

/// What Qwen3's rerankers are asked, in the words of their makers.
const RERANK: &str = "<|im_start|>system\n\
    Judge whether the Document meets the requirements based on the Query and the Instruct \
    provided. Note that the answer can only be \"yes\" or \"no\".<|im_end|>\n\
    <|im_start|>user\n\
    <Instruct>: Given a web search query, retrieve relevant passages that answer the query\n\
    <Query>: {query}\n\
    <Document>: {document}<|im_end|>\n\
    <|im_start|>assistant\n<think>\n\n</think>\n\n";

impl Settings {
    /// Reads the settings of the model in `folder`.
    pub fn read(folder: &Path) -> Result<Settings> {
        let mut settings = Settings::for_adapter(folder)?;
        let packed = settings.config.get("quantization_config");
        let method = packed.and_then(|packed| packed.get("quant_method")?.as_str());
        // The experts of gpt-oss stay as they are.
        let is_known = settings.family.kind == Kind::GptOss && method == Some("mxfp4");
        if packed.is_some() && !is_known {
            return Err(Error::unsupported(
                "converting a model whose weights are quantized already",
            ));
        }
        if settings.name == "qwen3" && is_reranker(&settings.config, folder) {
            settings.answers = Some(vocab::ids_of(folder, ["yes", "no"])?);
        }
        Ok(settings)
    }

    /// Reads those of a model that an adapter is for. Only its `config.json` has to be
    /// there, and its weights may be quantized.
    pub fn for_adapter(folder: &Path) -> Result<Settings> {
        let mut config = Config::read(folder)?;
        let family = Family::of(&config)?;
        config.complete(family.defaults());
        // The later Nemotrons list what each layer is.
        let listed = config.get("layers_block_type").and_then(Json::as_array);
        if let Some(count) = listed.map(<[Json]>::len) {
            config.set("num_hidden_layers", Json::Whole(count as i128));
        }
        let layers = config.needed(&["n_layers", "num_hidden_layers", "n_layer", "num_layers"])?;
        let layers = few(layers, "layers")?;
        let mut settings = Settings {
            family,
            name: family.name,
            rope: rope_of(&config),
            config,
            layers,
            guessing: 0,
            answers: None,
        };
        settings.complete()?;
        Ok(settings)
    }

    /// Takes from the weights of the model what `config.json` does not say for sure: how
    /// many of its layers guess ahead. A model that was trained further may have lost them.
    pub fn look_at(&mut self, weights: &Weights) {
        if self.family.kind != Kind::QwenLinear || self.is_inner_qwen() {
            return;
        }
        let guessing = weights.list.iter().filter_map(|weight| {
            let name = weight.name.strip_prefix("model.").unwrap_or(&weight.name);
            let layer = name.strip_prefix("mtp.layers.")?.split('.').next()?;
            few(layer.parse().ok()?, "layers").ok()
        });
        self.guessing = guessing.max().map_or(0, |last| last + 1);
    }

    /// Whether it is a Qwen3.5 without its last part. The layers that guess ahead need
    /// that.
    pub fn is_inner_qwen(&self) -> bool {
        self.config.class() == Some("Qwen3_5TextModel")
    }

    /// Fills in what follows from other settings.
    fn complete(&mut self) -> Result<()> {
        few(self.experts(), "experts")?;
        if let Some(multiple) = self.multiple_of_tokens()? {
            let tokens = self.config.needed(&["vocab_size"])?;
            let filled = tokens.next_multiple_of(multiple.max(1));
            self.config.set("vocab_size", Json::Whole(filled as i128));
            // A Granite still says how many it has without the ones that fill up.
            let tokens = Json::Whole(tokens as i128);
            self.config.set("unfilled_vocab_size", tokens);
        }
        if matches!(self.family.kind, Kind::Mamba | Kind::Mamba2) {
            return Ok(());
        }
        let heads = self.heads()?;
        let config = &mut self.config;
        if config
            .first(&["num_key_value_heads", "n_kv_heads"])
            .is_none()
        {
            config.set("num_key_value_heads", Json::Whole(heads as i128));
        }
        let computes_head = matches!(
            self.family.name,
            "llama" | "arcee" | "seed_oss" | "ernie4_5" | "cohere2" | "nemotron"
        ) && !matches!(
            config.class(),
            Some("MistralForCausalLM" | "MixtralForCausalLM")
        );
        if computes_head && config.get("head_dim").is_none() {
            let width = config.needed(&["hidden_size"])? / heads;
            config.set("head_dim", Json::Whole(width as i128));
        }
        match self.family.kind {
            // The larger ones have no use for theirs.
            Kind::Granite | Kind::GraniteHybrid => config.remove("head_dim"),
            // It was trained on longer texts than the usual setting says.
            Kind::Cohere => {
                let longest = config.first(&["model_max_length", "max_position_embeddings"]);
                if let Some(longest) = longest.cloned() {
                    config.set("max_position_embeddings", longest);
                }
            }
            Kind::Lfm2 => {
                let size = feed_forward_of_lfm2(config)?;
                config.set("computed_feed_forward", Json::Whole(size as i128));
            }
            Kind::Gemma3n => self.complete_gemma3n(),
            Kind::NemotronH => self.complete_nemotron_h()?,
            // Their last layers guess the tokens after the next one.
            Kind::GlmExperts | Kind::DeepSeek2 => {
                let is_deepseek = self.family.kind == Kind::DeepSeek2;
                let is_glm = config.class() == Some("Glm4MoeLiteForCausalLM");
                if !is_deepseek || is_glm {
                    let guessing = config.whole("num_nextn_predict_layers");
                    self.guessing = few(guessing.unwrap_or(0), "layers that guess")?;
                }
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
        if self.family.kind == Kind::GraniteHybrid && !self.recurrent_layers()?.contains(&true) {
            let used = ["num_experts_per_tok", "num_experts_per_token"];
            let used = self.config.first(&used).and_then(Json::as_usize);
            self.name = match used.unwrap_or(0) {
                0 => "granite",
                _ => "granitemoe",
            };
        }
        Ok(())
    }

    /// The number of tokens of some models is a multiple of this one. The last ones may
    /// have no meaning.
    fn multiple_of_tokens(&self) -> Result<Option<usize>> {
        let own = || self.config.whole("pad_vocab_size_multiple");
        Ok(match self.family.kind {
            Kind::Mamba => Some(own().unwrap_or(8)),
            Kind::Mamba2 => Some(own().unwrap_or(16)),
            Kind::GraniteHybrid if self.recurrent_layers()?.contains(&true) => Some(8),
            Kind::NemotronH => Some(8),
            _ => None,
        })
    }

    /// Whether it scores tokens with the table that reads them.
    pub fn is_tied(&self) -> bool {
        let is_tied = self.config.get("tie_word_embeddings");
        is_tied.and_then(Json::as_bool) == Some(true)
    }

    /// How many heads the attention has.
    pub fn heads(&self) -> Result<usize> {
        let heads = self
            .config
            .needed(&["num_attention_heads", "n_head", "n_heads"])?;
        match heads {
            0 => Err(Error::format("config.json says that there are no heads")),
            heads => few(heads, "heads"),
        }
    }

    /// How many heads its keys have.
    pub fn key_heads(&self) -> Result<usize> {
        let heads = self.config.needed(&["num_key_value_heads", "n_kv_heads"])?;
        few(heads, "heads for keys")
    }

    /// How many experts each layer has, if it has any.
    pub fn experts(&self) -> usize {
        let names = [
            "num_local_experts",
            "num_experts",
            "moe_num_experts",
            "n_routed_experts",
        ];
        let count = self.config.first(&names);
        count.and_then(Json::as_usize).unwrap_or(0)
    }

    /// The width of a head, for a model that does not say it.
    pub fn head(&self) -> Result<usize> {
        let head = match self.config.whole("head_dim") {
            Some(head) => head,
            None => self.config.needed(&["hidden_size"])? / self.heads()?,
        };
        few(head, "values in a head")
    }

    /// Writes down the settings of a model whose files get the type `file_type`.
    /// `folder` is where the model is.
    pub fn tell(&self, file_type: u32, folder: &Path, facts: &mut Facts) -> Result<()> {
        let mut told = Told {
            family: self.name,
            facts,
        };
        match self.family.kind {
            Kind::Gemma | Kind::Gemma2 => self.tell_gemma(file_type, &mut told)?,
            Kind::Phi2 => self.tell_phi2(file_type, &mut told)?,
            Kind::Gpt2 => self.tell_gpt2(file_type, &mut told)?,
            Kind::GptNeoX => self.tell_neox(&mut told)?,
            Kind::StableLm => self.tell_stablelm(file_type, &mut told)?,
            Kind::Phi3 | Kind::PhiExperts => self.tell_phi3(file_type, &mut told)?,
            Kind::Mamba => self.tell_mamba(file_type, &mut told)?,
            Kind::Mamba2 | Kind::FalconH1 => self.tell_mamba2(file_type, &mut told)?,
            _ => self.tell_usual(file_type, &mut told)?,
        }
        match self.family.kind {
            Kind::Llama | Kind::Ministral3 | Kind::Apertus => self.tell_llama(&mut told)?,
            Kind::Granite | Kind::GraniteHybrid | Kind::NemotronH => {
                self.tell_granite(&mut told)?
            }
            Kind::Qwen => self.tell_qwen(folder, &mut told)?,
            Kind::Gemma3 | Kind::Gemma3n | Kind::Gemma4 => self.tell_gemma3(&mut told)?,
            Kind::GlmExperts | Kind::DeepSeek | Kind::DeepSeek2 => self.tell_experts(&mut told)?,
            _ => self.tell_own(&mut told)?,
        }
        match self.name {
            "arcee" | "qwen35" => told.maybe_whole("pooling_type", pooling_of(folder)?),
            "qwen3vl" | "qwen3vlmoe" => {
                told.whole("n_deepstack_layers", self.layers_with_images());
            }
            _ => {}
        }
        Ok(())
    }

    /// What Llama says beyond the usual settings, and those that are like it.
    fn tell_llama(&self, told: &mut Told<'_>) -> Result<()> {
        let config = &self.config;
        let tokens = config.needed(&["unfilled_vocab_size", "vocab_size"])?;
        told.whole("vocab_size", tokens);
        told.whole("rope.dimension_count", self.head()?);
        if self.family.kind == Kind::Ministral3 && config.text("model_type") == Some("ministral3") {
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
        Ok(())
    }

    /// What Granite says beyond the usual settings.
    fn tell_granite(&self, told: &mut Told<'_>) -> Result<()> {
        let config = &self.config;
        self.tell_llama(told)?;
        for (key, setting) in [
            ("attention.scale", "attention_multiplier"),
            ("embedding_scale", "embedding_multiplier"),
            ("residual_scale", "residual_multiplier"),
            ("logit_scale", "logits_scaling"),
        ] {
            told.maybe_real(key, config.number(setting).filter(|scale| *scale != 0.0));
        }
        if self.family.name != "granite" {
            let shared = config.whole("shared_intermediate_size");
            told.maybe_whole(
                "expert_shared_feed_forward_length",
                shared.filter(|size| *size != 0),
            );
        }
        match self.family.kind {
            Kind::Granite => Ok(()),
            _ => self.tell_granite_hybrid(told),
        }
    }

    /// What Qwen says beyond the usual settings. Some make embeddings or rank texts.
    fn tell_qwen(&self, folder: &Path, told: &mut Told<'_>) -> Result<()> {
        if self.name == "qwen2vl" {
            return Ok(());
        }
        told.maybe_whole("pooling_type", pooling_of(folder)?);
        if self.answers.is_some() {
            told.whole("pooling_type", RANK);
            let labels = ["yes", "no"].map(str::to_string);
            told.set("classifier.output_labels", &labels[..]);
            told.set("tokenizer.chat_template.rerank", RERANK);
            let names = ["rerank".to_string()];
            told.set("tokenizer.chat_templates", &names[..]);
        }
        Ok(())
    }

    /// What the other families say beyond the usual settings.
    fn tell_own(&self, told: &mut Told<'_>) -> Result<()> {
        let config = &self.config;
        let whole = |key: &str| config.needed(&[key]);
        let number = |key: &str| {
            let value = config.number(key);
            value.ok_or_else(|| Error::format(format!("config.json does not say {key}")))
        };
        match self.family.kind {
            Kind::QwenExperts | Kind::QwenLinear => {
                told.maybe_whole(
                    "expert_feed_forward_length",
                    config.whole("moe_intermediate_size"),
                );
                told.maybe_whole(
                    "expert_shared_feed_forward_length",
                    config.whole("shared_expert_intermediate_size"),
                );
                if self.family.kind == Kind::QwenLinear {
                    self.tell_linear(told)?;
                }
            }
            Kind::PhiExperts => {
                told.whole("expert_used_count", whole("num_experts_per_tok")?);
                told.whole("expert_count", self.experts());
            }
            Kind::Olmo => {
                told.real("attention.layer_norm_epsilon", 1e-5);
                told.maybe_real("attention.clamp_kqv", config.number("clip_qkv"));
            }
            Kind::Olmo2 if config.has("sliding_window") => {
                told.whole("attention.sliding_window", whole("sliding_window")?);
                let slides = self.sliding_layers();
                told.set("attention.sliding_window_pattern", &slides[..]);
            }
            Kind::OlmoExperts => told.real("attention.layer_norm_rms_epsilon", 1e-5),
            Kind::Lfm2 => {
                told.whole("vocab_size", whole("vocab_size")?);
                told.whole("shortconv.l_cache", whole("conv_L_cache")?);
            }
            Kind::Lfm2Experts => {
                told.whole(
                    "expert_feed_forward_length",
                    whole("moe_intermediate_size")?,
                );
                told.whole("leading_dense_block_count", whole("num_dense_layers")?);
                told.whole("expert_gating_func", SIGMOID);
                told.whole("vocab_size", whole("vocab_size")?);
                told.whole("shortconv.l_cache", whole("conv_L_cache")?);
            }
            Kind::Lfm3 => {
                told.whole("rope.dimension_count", whole("head_dim")?);
                let slides = self.sliding_layers();
                told.set("attention.sliding_window_pattern", &slides[..]);
                told.whole("attention.sliding_window", whole("sliding_window")?);
                told.whole("shortconv.l_cache", whole("conv_L_cache")?);
            }
            Kind::GptOss => {
                told.whole("attention.sliding_window", whole("sliding_window")?);
                told.whole("expert_feed_forward_length", whole("intermediate_size")?);
            }
            Kind::Nemotron => self.tell_nemotron(told)?,
            Kind::Exaone => told.whole("rope.dimension_count", self.turned()?),
            Kind::Exaone4 => {
                told.whole("vocab_size", whole("vocab_size")?);
                if let Some(window) = config.whole("sliding_window") {
                    told.whole("attention.sliding_window", window);
                    let slides = self.sliding_layers();
                    told.set("attention.sliding_window_pattern", &slides[..]);
                }
            }
            Kind::ErnieExperts => {
                told.whole("expert_count", self.experts());
                told.whole("expert_used_count", whole("moe_k")?);
                told.whole("interleave_moe_layer_step", whole("moe_layer_interval")?);
                told.whole("leading_dense_block_count", whole("moe_layer_start_index")?);
                told.maybe_whole(
                    "expert_feed_forward_length",
                    config.whole("moe_intermediate_size"),
                );
                if let Some(shared) = config.whole("moe_num_shared_experts") {
                    told.whole("expert_shared_count", shared);
                    if shared > 0 {
                        // Nothing reads this, and it is what llama.cpp's converter says.
                        let size = whole("intermediate_size")? / self.key_heads()?.max(1);
                        told.whole("expert_shared_feed_forward_length", size);
                    }
                }
            }
            Kind::Hunyuan => self.tell_stretched(told)?,
            Kind::Cohere => {
                told.real("logit_scale", number("logit_scale")?);
                told.set("rope.scaling.type", "none");
            }
            Kind::Cohere2 => {
                told.real("logit_scale", number("logit_scale")?);
                told.whole("attention.sliding_window", whole("sliding_window")?);
                told.whole("vocab_size", whole("vocab_size")?);
                let width = whole("hidden_size")? / self.heads()?;
                let turned = config.number("rotary_pct").unwrap_or(1.0) * width as f64;
                told.whole("rope.dimension_count", turned as usize);
                told.set("rope.scaling.type", "none");
            }
            Kind::Glm4 => {
                let part = self.rope.number("partial_rotary_factor").unwrap_or(0.5);
                let turned = self.head()? as f64 * part;
                told.whole("rope.dimension_count", turned as usize);
            }
            Kind::MiniCpm => {
                told.real("embedding_scale", number("scale_emb")?);
                let depth = (self.layers as f64).sqrt();
                told.real("residual_scale", number("scale_depth")? / depth);
                let width = whole("hidden_size")? as f64;
                told.real("logit_scale", width / number("dim_model_base")?);
            }
            _ => {}
        }
        Ok(())
    }

    /// What Nemotron says beyond the usual settings.
    fn tell_nemotron(&self, told: &mut Told<'_>) -> Result<()> {
        let config = &self.config;
        told.whole("vocab_size", config.needed(&["vocab_size"])?);
        let epsilon = [
            "layer_norm_eps",
            "layer_norm_epsilon",
            "norm_epsilon",
            "norm_eps",
        ];
        let epsilon = config.first(&epsilon).and_then(Json::as_f64);
        told.maybe_real("attention.layer_norm_epsilon", epsilon);
        let part = self.rope.number("partial_rotary_factor").unwrap_or(1.0);
        let turned = part * self.head()? as f64;
        told.whole("rope.dimension_count", turned as usize);
        let factor = config.number("factor").or(self.rope.number("factor"));
        let kind = if factor.is_some() { "linear" } else { "none" };
        told.set("rope.scaling.type", kind);
        told.maybe_real("rope.scaling.factor", factor);
        Ok(())
    }

    /// After how many of its layers a Qwen3-VL adds what it sees in an image once more.
    fn layers_with_images(&self) -> usize {
        let vision = self.config.get("vision_config");
        let layers = vision.and_then(|vision| vision.get("deepstack_visual_indexes")?.as_array());
        layers.map_or(3, <[Json]>::len)
    }

    /// The settings that most models have.
    fn tell_usual(&self, file_type: u32, told: &mut Told<'_>) -> Result<()> {
        let config = &self.config;
        let whole = |keys: &[&str]| config.first(keys).and_then(Json::as_usize);
        let real = |keys: &[&str]| config.first(keys).and_then(Json::as_f64);
        told.whole("block_count", self.layers + self.guessing);
        told.maybe_whole(
            "context_length",
            whole(&[
                "max_position_embeddings",
                "n_ctx",
                "n_positions",
                "max_length",
                "max_sequence_length",
                "model_max_length",
            ]),
        );
        told.maybe_whole("embedding_length", whole(&["hidden_size", "n_embd", "dim"]));
        let feed_forward = match self.family.kind {
            Kind::Lfm2 => config.get("computed_feed_forward"),
            _ => config.first(&[
                "prefix_dense_intermediate_size",
                "dense_intermediate_size",
                "intermediate_size",
                "n_inner",
                "hidden_dim",
            ]),
        };
        match feed_forward {
            // One for each layer.
            Some(Json::Array(sizes)) => {
                let sizes = sizes.iter().filter_map(Json::as_usize);
                let sizes: Vec<i32> = sizes.map(|size| size as i32).collect();
                told.set("feed_forward_length", &sizes[..]);
            }
            size => told.maybe_whole("feed_forward_length", size.and_then(Json::as_usize)),
        }
        told.whole("attention.head_count", self.heads()?);
        match self.family.kind {
            // Layers without attention have no heads.
            Kind::Lfm2 | Kind::Lfm2Experts | Kind::Lfm3 => {
                let heads = self.key_heads()? as i32;
                let attends = |kind: &str| match self.family.kind {
                    Kind::Lfm2Experts => kind == "full_attention",
                    _ => kind != "conv",
                };
                let of_layer = |kind: &String| if attends(kind) { heads } else { 0 };
                let heads: Vec<i32> = self.layer_types().iter().map(of_layer).collect();
                told.set("attention.head_count_kv", &heads[..]);
            }
            // The short vector that it keeps, see `ShortHeads`.
            Kind::DeepSeek2 => told.whole("attention.head_count_kv", 1),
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
        if self.family.kind != Kind::Hunyuan {
            told.maybe_whole(
                "expert_count",
                whole(&["num_local_experts", "num_experts", "n_routed_experts"]),
            );
        }
        told.maybe_whole(
            "expert_used_count",
            whole(&[
                "num_experts_per_tok",
                "num_experts_per_token",
                "top_k_experts",
            ]),
        );
        told.maybe_whole("expert_group_count", whole(&["n_group"]));
        told.maybe_whole("expert_group_used_count", whole(&["topk_group"]));
        self.tell_score(told)?;
        if let Some(head) = config.whole("head_dim") {
            told.whole("attention.key_length", head);
            told.whole("attention.value_length", head);
        }
        told.set("general.file_type", file_type);
        Ok(())
    }

    /// How the scores of experts become their shares, if the model says that.
    fn tell_score(&self, told: &mut Told<'_>) -> Result<()> {
        let score = self.config.first(&[
            "score_function",
            "scoring_func",
            "score_func",
            "moe_router_activation",
            "moe_router_activation_func",
            "expert_selection_fn",
            "router_score_func",
            "router_score_function",
        ]);
        let Some(score) = score.and_then(Json::as_str) else {
            return Ok(());
        };
        told.whole(
            "expert_gating_func",
            match score {
                "softmax" => SOFTMAX,
                "sigmoid" => SIGMOID,
                "sqrtsoftplus" => SQRT_SOFTPLUS,
                _ => {
                    return Err(Error::unsupported(format!(
                        "experts whose scores go through {score:?}"
                    )));
                }
            },
        );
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

    /// Which layers only see what is near. A model may say it for each, by a letter for
    /// each in turns, or by which one of so many sees everything.
    pub fn sliding_layers(&self) -> Vec<bool> {
        match self.config.get("layer_types").is_some() {
            true => {
                let types = self.layer_types();
                types
                    .iter()
                    .map(|kind| kind == "sliding_attention")
                    .collect()
            }
            false => {
                let pattern = self.config.get("sliding_window_pattern");
                let letters = pattern.and_then(Json::as_str).unwrap_or("").as_bytes();
                let every = pattern.and_then(Json::as_usize).unwrap_or(4);
                let slides = |layer: usize| match letters {
                    [] => every == 0 || (layer + 1) % every != 0,
                    letters => letters[layer % letters.len()] == b'L',
                };
                (0..self.layers).map(slides).collect()
            }
        }
    }
}

/// Writes facts about a model of one family.
pub struct Told<'a> {
    pub family: &'static str,
    pub facts: &'a mut Facts,
}

impl Told<'_> {
    /// Says `fact` under `key`, which belongs to the family unless it says otherwise.
    pub fn set(&mut self, key: &str, fact: impl Into<Fact>) {
        match key.starts_with("general.") || key.starts_with("tokenizer.") {
            true => self.facts.set(key, fact),
            false => self.facts.set(format!("{}.{key}", self.family), fact),
        }
    }

    pub fn whole(&mut self, key: &str, value: usize) {
        self.set(key, u32::try_from(value).unwrap_or(u32::MAX));
    }

    pub fn real(&mut self, key: &str, value: f64) {
        self.set(key, value as f32);
    }

    pub fn maybe_whole(&mut self, key: &str, value: Option<usize>) {
        if let Some(value) = value {
            self.whole(key, value);
        }
    }

    pub fn maybe_real(&mut self, key: &str, value: Option<f64>) {
        if let Some(value) = value {
            self.real(key, value);
        }
    }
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
    let size = (factor * (2 * size / 3) as f64) as u32 as usize;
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
    let settings = read_json(&inside(folder, path)?.join("config.json"))?;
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
