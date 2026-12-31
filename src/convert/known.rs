//! The settings of a model that is here as a GGUF file, for an adapter that is made for it.
//!
//! An adapter only has what training changed. What the matrices of its model are called in
//! a GGUF file, and in what order their rows are, follows from the settings of that model.
//! Its `config.json` has them. The GGUF file has them too, by other names, and is what most
//! people have.

use super::config::{Config, few};
use super::family::{FAMILIES, Kind};
use crate::error::{Error, Result};
use crate::gguf::{Gguf, Value};
use crate::json::Json;

/// What `config.json` calls a number, and what a GGUF file calls it, after the name of the
/// architecture.
const NUMBERS: [(&str, &str); 16] = [
    ("hidden_size", "embedding_length"),
    ("num_attention_heads", "attention.head_count"),
    ("num_key_value_heads", "attention.head_count_kv"),
    ("head_dim", "attention.key_length"),
    ("intermediate_size", "feed_forward_length"),
    ("max_position_embeddings", "context_length"),
    ("num_local_experts", "expert_count"),
    ("num_nextn_predict_layers", "nextn_predict_layers"),
    // The short vector of DeepSeek 2, and what is made of it.
    ("kv_lora_rank", "attention.kv_lora_rank"),
    ("qk_rope_head_dim", "rope.dimension_count"),
    ("v_head_dim", "attention.value_length_mla"),
    // The recurrent layers of a Qwen.
    ("linear_num_key_heads", "ssm.group_count"),
    ("linear_key_head_dim", "ssm.state_size"),
    ("linear_num_value_heads", "ssm.time_step_rank"),
    ("full_attention_interval", "full_attention_interval"),
    ("moe_intermediate_size", "expert_feed_forward_length"),
];

/// Nemotrons with experts have another name in GGUF files.
const WITH_EXPERTS: &str = "nemotron_h_moe";

impl Config {
    /// What an adapter for the model in `file` has to know of it.
    pub fn of_file(file: &Gguf) -> Result<Config> {
        let name = file.get_str("general.architecture").unwrap_or_default();
        let number = |key: &str| largest(file, &format!("{name}.{key}"));
        let own = name.strip_suffix("_moe").filter(|_| name == WITH_EXPERTS);
        let own = own.unwrap_or(name);
        let family = FAMILIES.iter().find(|family| family.name == own);
        // The factors of a Falcon-H1 are in its weights, and nothing else says them.
        let family = family.filter(|family| family.kind != Kind::FalconH1);
        let family = family.ok_or_else(|| {
            Error::unsupported(format!(
                "an adapter for a model of the kind {name} without the config.json of that model"
            ))
        })?;
        let mut config = Config::default();
        let mut set = |key: &str, value: usize| config.set(key, Json::Whole(value as i128));
        for (key, theirs) in NUMBERS {
            if let Some(value) = number(theirs) {
                set(key, value);
            }
        }
        let blocks = number("block_count").unwrap_or(0);
        let guessing = number("nextn_predict_layers").unwrap_or(0);
        // Some models say something of each, so a list is made with that many entries.
        let layers = few(blocks.saturating_sub(guessing), "layers")?;
        set("num_hidden_layers", layers);
        let table = file.tensor("token_embd.weight");
        set("vocab_size", table.map_or(0, |table| table.rows()));
        if let (Some(key), Some(turned)) = (
            number("attention.key_length_mla"),
            number("rope.dimension_count"),
        ) {
            set("qk_nope_head_dim", key.saturating_sub(turned));
        }
        if let (Some(all), Some(heads)) = (number("ssm.inner_size"), number("ssm.time_step_rank")) {
            set("linear_value_head_dim", all / heads.max(1));
        }
        if name == WITH_EXPERTS {
            set(
                "num_experts_per_tok",
                number("expert_used_count").unwrap_or(1),
            );
        }

        // Of those that share the name with DeepSeek 2, only the files of GLM-4.7-Flash have
        // layers that guess ahead.
        let class = match family.kind {
            Kind::DeepSeek2 if guessing > 0 => "Glm4MoeLiteForCausalLM",
            _ => family.classes[0],
        };
        config.set("architectures", Json::Array(vec![Json::string(class)]));
        let is_tied = file.tensor("output.weight").is_none();
        config.set("tie_word_embeddings", Json::Bool(is_tied));
        let kinds = |of: &dyn Fn(usize) -> &'static str| {
            Json::Array((0..layers).map(|layer| Json::string(of(layer))).collect())
        };
        // The number of heads for keys, or the width of the feed forward part, in a layer.
        let of_layer = |key: &str, layer: usize| {
            let list = file.get_array(&format!("{name}.{key}"))?;
            list.unsigned(layer)
        };
        let attends = |layer: usize| of_layer("attention.head_count_kv", layer) != Some(0);
        // The recurrent layers of the others are those of a Mamba 2.
        let is_mamba2 = matches!(
            family.kind,
            Kind::Mamba2 | Kind::GraniteHybrid | Kind::NemotronH
        );
        if let Some(inner) = number("ssm.inner_size").filter(|_| is_mamba2) {
            let heads = number("ssm.time_step_rank").unwrap_or(1).max(1);
            let width = number("embedding_length").unwrap_or(1).max(1);
            for (key, value) in [
                ("mamba_d_ssm", inner),
                ("mamba_expand", inner / width),
                ("mamba_num_heads", heads),
                ("mamba_head_dim", inner / heads),
                ("mamba_n_groups", number("ssm.group_count").unwrap_or(1)),
            ] {
                config.set(key, Json::Whole(value as i128));
            }
        }
        match family.kind {
            Kind::QwenLinear => {
                let recurrent = file.get_array(&format!("{name}.attention.recurrent_layers"));
                if let Some(recurrent) = recurrent {
                    let is_it = |layer: usize| recurrent.number(layer) != Some(0.0);
                    let kind = |layer: usize| match is_it(layer) {
                        true => "linear_attention",
                        false => "full_attention",
                    };
                    config.set("layer_types", kinds(&kind));
                }
            }
            // Such a file says that they have one head for keys, which makes the size of their
            // cache come out right. All of them have as many as for queries.
            Kind::DeepSeek2 => {
                let heads = config.get("num_attention_heads").cloned();
                config.set("num_key_value_heads", heads.unwrap_or(Json::Null));
            }
            Kind::GraniteHybrid => {
                let kind = |layer: usize| if attends(layer) { "attention" } else { "mamba" };
                config.set("layer_types", kinds(&kind));
            }
            Kind::NemotronH => {
                let kind = |layer: usize| match of_layer("feed_forward_length", layer) {
                    Some(0) | None if attends(layer) => "attention",
                    Some(0) | None => "mamba",
                    Some(_) => "moe",
                };
                config.set("layers_block_type", kinds(&kind));
            }
            _ => {}
        }
        Ok(config)
    }
}

/// A whole number of a file, or the largest one if each layer has its own.
fn largest(file: &Gguf, key: &str) -> Option<usize> {
    match file.get(key)? {
        Value::Array(list) => {
            let numbers = (0..list.len()).filter_map(|index| list.unsigned(index));
            usize::try_from(numbers.max()?).ok()
        }
        value => usize::try_from(value.as_u64()?).ok(),
    }
}
