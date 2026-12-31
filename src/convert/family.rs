//! The families of models that can be converted.

use super::config::Config;
use crate::error::{Error, Result};
use crate::json::Json;

/// Families that are alike in how they are converted.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    Llama,
    Ministral3,
    Granite,
    Qwen,
    QwenExperts,
    Gemma,
    Gemma2,
    Gemma3,
    Phi2,
    Phi3,
    PhiExperts,
    Olmo,
    Olmo2,
    OlmoExperts,
    SeedOss,
    Lfm2,
}

impl Kind {
    /// Whether `post_attention_layernorm` is a norm of the attention. Elsewhere it is
    /// the one before the feed forward part, whatever its name.
    pub fn has_norm_after_attention(self) -> bool {
        matches!(
            self,
            Kind::Gemma2 | Kind::Gemma3 | Kind::Olmo2 | Kind::SeedOss
        )
    }

    /// Whether the rows of its queries and keys are in the order that Hugging Face's
    /// library computes with. GGUF files have them as they were trained.
    pub fn is_reordered(self) -> bool {
        matches!(
            self,
            Kind::Llama | Kind::Ministral3 | Kind::Granite | Kind::Olmo
        )
    }

    /// Whether its files have the norms less one.
    pub fn has_norms_less_one(self) -> bool {
        matches!(self, Kind::Gemma | Kind::Gemma2 | Kind::Gemma3)
    }
}

/// A family of models.
pub struct Family {
    /// What `config.json` calls its models.
    pub classes: &'static [&'static str],
    /// What GGUF files call it.
    pub name: &'static str,
    pub kind: Kind,
    /// What Hugging Face's library takes for settings that `config.json` leaves out.
    defaults: &'static str,
}

/// Every family.
pub const FAMILIES: [Family; 24] = [
    Family {
        classes: &["LlamaForCausalLM", "LLaMAForCausalLM"],
        name: "llama",
        kind: Kind::Llama,
        defaults: "vocab_size=32000 max_position_embeddings=2048 rms_norm_eps=1e-6 \
                   rope_theta=10000.0",
    },
    Family {
        classes: &["MistralForCausalLM"],
        name: "llama",
        kind: Kind::Llama,
        defaults: "vocab_size=32000 num_key_value_heads=8 max_position_embeddings=131072 \
                   rms_norm_eps=1e-6 rope_theta=10000.0",
    },
    Family {
        classes: &["MixtralForCausalLM"],
        name: "llama",
        kind: Kind::Llama,
        defaults: "vocab_size=32000 num_key_value_heads=8 max_position_embeddings=131072 \
                   rms_norm_eps=1e-5 rope_theta=1000000.0 num_experts_per_tok=2 \
                   num_local_experts=8",
    },
    Family {
        classes: &["Mistral3ForConditionalGeneration", "Ministral3ForCausalLM"],
        name: "mistral3",
        kind: Kind::Ministral3,
        defaults: "vocab_size=32000 num_key_value_heads=8 max_position_embeddings=131072 \
                   rms_norm_eps=1e-6 rope_theta=10000.0",
    },
    Family {
        classes: &["SmolLM3ForCausalLM"],
        name: "smollm3",
        kind: Kind::Llama,
        defaults: "vocab_size=128256 num_key_value_heads=4 max_position_embeddings=32768 \
                   rms_norm_eps=1e-6 rope_theta=2000000.0 no_rope_layer_interval=4",
    },
    Family {
        classes: &["ArceeForCausalLM"],
        name: "arcee",
        kind: Kind::Llama,
        defaults: "vocab_size=32000 max_position_embeddings=4096 rms_norm_eps=1e-5 \
                   rope_theta=10000.0",
    },
    Family {
        classes: &["GraniteForCausalLM"],
        name: "granite",
        kind: Kind::Granite,
        defaults: "vocab_size=32000 max_position_embeddings=2048 rms_norm_eps=1e-6 \
                   rope_theta=10000.0 embedding_multiplier=1.0 logits_scaling=1.0 \
                   residual_multiplier=1.0 attention_multiplier=1.0",
    },
    Family {
        classes: &["GraniteMoeForCausalLM", "GraniteMoeSharedForCausalLM"],
        name: "granitemoe",
        kind: Kind::Granite,
        defaults: "vocab_size=32000 max_position_embeddings=2048 rms_norm_eps=1e-6 \
                   rope_theta=10000.0 embedding_multiplier=1.0 logits_scaling=1.0 \
                   residual_multiplier=1.0 attention_multiplier=1.0 num_local_experts=8 \
                   num_experts_per_tok=2",
    },
    Family {
        classes: &["Qwen2ForCausalLM", "Qwen2Model"],
        name: "qwen2",
        kind: Kind::Qwen,
        defaults: "vocab_size=151936 num_key_value_heads=32 max_position_embeddings=32768 \
                   rms_norm_eps=1e-6 rope_theta=10000.0",
    },
    Family {
        classes: &["Qwen3ForCausalLM", "Qwen3Model"],
        name: "qwen3",
        kind: Kind::Qwen,
        defaults: "vocab_size=151936 num_key_value_heads=32 max_position_embeddings=32768 \
                   rms_norm_eps=1e-6 rope_theta=10000.0 head_dim=128",
    },
    Family {
        classes: &["Qwen2MoeForCausalLM"],
        name: "qwen2moe",
        kind: Kind::QwenExperts,
        defaults: "vocab_size=151936 num_key_value_heads=16 max_position_embeddings=32768 \
                   rms_norm_eps=1e-6 rope_theta=10000.0 moe_intermediate_size=1408 \
                   shared_expert_intermediate_size=5632 num_experts_per_tok=4 num_experts=60",
    },
    Family {
        classes: &["Qwen3MoeForCausalLM"],
        name: "qwen3moe",
        kind: Kind::QwenExperts,
        defaults: "vocab_size=151936 num_key_value_heads=4 max_position_embeddings=32768 \
                   rms_norm_eps=1e-6 rope_theta=10000.0 moe_intermediate_size=768 \
                   num_experts_per_tok=8 num_experts=128",
    },
    Family {
        classes: &["GemmaForCausalLM"],
        name: "gemma",
        kind: Kind::Gemma,
        defaults: "vocab_size=256000 num_key_value_heads=16 head_dim=256 \
                   max_position_embeddings=8192 rms_norm_eps=1e-6 rope_theta=10000.0",
    },
    Family {
        classes: &["Gemma2ForCausalLM"],
        name: "gemma2",
        kind: Kind::Gemma2,
        defaults: "vocab_size=256000 num_key_value_heads=4 head_dim=256 \
                   max_position_embeddings=8192 rms_norm_eps=1e-6 rope_theta=10000.0 \
                   sliding_window=4096 attn_logit_softcapping=50.0 final_logit_softcapping=30.0",
    },
    Family {
        classes: &["Gemma3ForCausalLM", "Gemma3ForConditionalGeneration"],
        name: "gemma3",
        kind: Kind::Gemma3,
        // The files of the larger ones say little more than how large they are.
        defaults: "vocab_size=262208 hidden_size=2304 intermediate_size=9216 \
                   num_hidden_layers=26 num_attention_heads=8 num_key_value_heads=4 \
                   head_dim=256 max_position_embeddings=131072 rms_norm_eps=1e-6 \
                   rope_theta=1000000.0 rope_local_base_freq=10000.0 sliding_window=4096",
    },
    Family {
        classes: &["PhiForCausalLM"],
        name: "phi2",
        kind: Kind::Phi2,
        defaults: "vocab_size=51200 max_position_embeddings=2048 layer_norm_eps=1e-5 \
                   partial_rotary_factor=0.5",
    },
    Family {
        classes: &["Phi3ForCausalLM"],
        name: "phi3",
        kind: Kind::Phi3,
        defaults: "vocab_size=32064 max_position_embeddings=4096 \
                   original_max_position_embeddings=4096 rms_norm_eps=1e-5 rope_theta=10000.0 \
                   partial_rotary_factor=1.0",
    },
    Family {
        classes: &["PhiMoEForCausalLM"],
        name: "phimoe",
        kind: Kind::PhiExperts,
        defaults: "vocab_size=32064 num_key_value_heads=8 max_position_embeddings=131072 \
                   rms_norm_eps=1e-5 rope_theta=1000000.0 num_experts_per_tok=2 \
                   num_local_experts=16",
    },
    Family {
        classes: &["OlmoForCausalLM", "OLMoForCausalLM"],
        name: "olmo",
        kind: Kind::Olmo,
        defaults: "vocab_size=50304 max_position_embeddings=2048 rope_theta=10000.0",
    },
    Family {
        classes: &["Olmo2ForCausalLM"],
        name: "olmo2",
        kind: Kind::Olmo2,
        defaults: "vocab_size=50304 max_position_embeddings=2048 rms_norm_eps=1e-5 \
                   rope_theta=10000.0",
    },
    Family {
        classes: &["Olmo3ForCausalLM"],
        name: "olmo2",
        kind: Kind::Olmo2,
        defaults: "vocab_size=50304 max_position_embeddings=2048 rms_norm_eps=1e-5 \
                   rope_theta=10000.0 sliding_window=4096",
    },
    Family {
        classes: &["OlmoeForCausalLM"],
        name: "olmoe",
        kind: Kind::OlmoExperts,
        defaults: "vocab_size=50304 max_position_embeddings=4096 rms_norm_eps=1e-5 \
                   rope_theta=10000.0 num_experts_per_tok=8 num_experts=64",
    },
    Family {
        classes: &["SeedOssForCausalLM"],
        name: "seed_oss",
        kind: Kind::SeedOss,
        defaults: "vocab_size=155136 num_key_value_heads=8 max_position_embeddings=524288 \
                   rms_norm_eps=1e-6 rope_theta=10000.0 head_dim=128",
    },
    Family {
        classes: &["Lfm2ForCausalLM", "LFM2ForCausalLM"],
        name: "lfm2",
        kind: Kind::Lfm2,
        defaults: "vocab_size=65536 num_key_value_heads=8 max_position_embeddings=128000 \
                   norm_eps=1e-5 rope_theta=1000000.0 conv_L_cache=3 block_multiple_of=256 \
                   block_ffn_dim_multiplier=1.0 block_auto_adjust_ff_dim=true",
    },
];

impl Family {
    /// The family of a model, by what its `config.json` calls it.
    pub fn of(config: &Config) -> Result<&'static Family> {
        let class = config.class().ok_or_else(|| {
            Error::format("config.json does not say of what architecture the model is")
        })?;
        let family = FAMILIES
            .iter()
            .find(|family| family.classes.contains(&class));
        family.ok_or_else(|| {
            let known: Vec<&str> = FAMILIES.iter().map(|family| family.classes[0]).collect();
            Error::unsupported(format!(
                "converting a {class}. These can be converted: {}",
                known.join(", ")
            ))
        })
    }

    /// The settings that `config.json` may leave out, and what they are then.
    pub fn defaults(&self) -> impl Iterator<Item = (&'static str, Json)> {
        self.defaults.split_whitespace().filter_map(|setting| {
            let (key, value) = setting.split_once('=')?;
            Some((key, Json::parse(value).ok()?))
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_default_is_a_value() {
        for family in &FAMILIES {
            let settings = family.defaults.split_whitespace().count();
            assert_eq!(family.defaults().count(), settings, "{}", family.name);
        }
    }
}
