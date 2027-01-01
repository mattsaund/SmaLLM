//! What a GGUF file says about how to run a GLM-4.5 or a DeepSeek, whose layers are made of
//! experts.

use super::config::plus;
use super::family::Kind;
use super::settings::{SIGMOID, Settings, Told};
use crate::error::Result;
use crate::json::Json;

/// The size of the vectors that a DeepSeek 2 keeps, if its settings do not say it.
const USUAL_RANK: usize = 512;

/// The heads of a DeepSeek 2.
///
/// It keeps one short vector for each token in place of the keys and values of all
/// heads. A matrix makes those of it when they are needed. A part of the keys, which
/// tells the positions, is kept apart from that.
pub struct ShortHeads {
    pub heads: usize,
    /// How many values of a key are made of the short vector, and how many tell the
    /// position.
    pub key: [usize; 2],
    pub value: usize,
    /// How many values the short vector has.
    pub rank: usize,
}

impl Settings {
    /// What those with experts in most of their layers say beyond the usual settings.
    pub fn tell_experts(&self, told: &mut Told<'_>) -> Result<()> {
        match self.family.kind {
            Kind::GlmExperts => self.tell_glm(told),
            Kind::DeepSeek => self.tell_deepseek(told),
            _ => self.tell_deepseek2(told),
        }
    }

    fn tell_glm(&self, told: &mut Told<'_>) -> Result<()> {
        let config = &self.config;
        let part = self.rope.number("partial_rotary_factor").unwrap_or(0.5);
        let turned = self.head()? as f64 * part;
        told.whole("rope.dimension_count", turned as usize);
        for (key, setting) in [
            ("expert_count", "n_routed_experts"),
            ("expert_feed_forward_length", "moe_intermediate_size"),
            ("expert_shared_count", "n_shared_experts"),
            ("leading_dense_block_count", "first_k_dense_replace"),
        ] {
            told.maybe_whole(key, config.whole(setting));
        }
        told.whole("expert_gating_func", SIGMOID);
        told.maybe_real(
            "expert_weights_scale",
            config.number("routed_scaling_factor"),
        );
        let adds_up = config.get("norm_topk_prob").and_then(Json::as_bool);
        if let Some(adds_up) = adds_up {
            told.set("expert_weights_norm", adds_up);
        }
        let guessing = config.whole("num_nextn_predict_layers");
        told.maybe_whole("nextn_predict_layers", guessing);
        Ok(())
    }

    fn tell_deepseek(&self, told: &mut Told<'_>) -> Result<()> {
        let whole = |key: &str| self.config.needed(&[key]);
        told.whole("rope.dimension_count", self.head()?);
        told.set("rope.scaling.type", "none");
        told.whole("leading_dense_block_count", whole("first_k_dense_replace")?);
        told.whole("vocab_size", whole("vocab_size")?);
        told.whole(
            "expert_feed_forward_length",
            whole("moe_intermediate_size")?,
        );
        told.real("expert_weights_scale", 1.0);
        told.whole("expert_count", whole("n_routed_experts")?);
        told.whole("expert_shared_count", whole("n_shared_experts")?);
        Ok(())
    }

    fn tell_deepseek2(&self, told: &mut Told<'_>) -> Result<()> {
        let config = &self.config;
        let experts = config.whole("n_routed_experts");
        let dense = config.whole("first_k_dense_replace");
        let dense = dense.unwrap_or(if experts.is_some() { 0 } else { self.layers });
        told.whole("leading_dense_block_count", dense);
        told.whole("vocab_size", config.needed(&["vocab_size"])?);
        told.maybe_whole("attention.q_lora_rank", config.whole("q_lora_rank"));
        let ShortHeads {
            key: [key, turned],
            value,
            rank,
            ..
        } = self.short_heads()?;
        // For the engine the short vector is the only head, and has all that is kept.
        for (name, width) in [
            ("attention.kv_lora_rank", rank),
            ("attention.key_length", plus(rank, turned)?),
            ("attention.value_length", rank),
            ("attention.key_length_mla", plus(key, turned)?),
            ("attention.value_length_mla", value),
        ] {
            told.whole(name, width);
        }
        told.whole(
            "expert_feed_forward_length",
            config.needed(&["moe_intermediate_size", "intermediate_size"])?,
        );
        told.maybe_whole("expert_count", experts);
        told.whole(
            "expert_shared_count",
            config.whole("n_shared_experts").unwrap_or(0),
        );
        told.maybe_real(
            "expert_weights_scale",
            config.number("routed_scaling_factor"),
        );
        if config.get("norm_topk_prob").and_then(Json::as_bool) == Some(true) {
            told.set("expert_weights_norm", true);
        }
        told.whole("rope.dimension_count", turned);
        // A tenth of it, which is how the first files for DeepSeek 2 had it.
        let scale = self.rope.number("mscale_all_dim");
        told.maybe_real(
            "rope.scaling.yarn_log_multiplier",
            scale.map(|scale| 0.1 * scale),
        );
        if self.guessing > 0 {
            told.whole("nextn_predict_layers", self.guessing);
        }
        Ok(())
    }

    /// The heads of a DeepSeek 2.
    pub fn short_heads(&self) -> Result<ShortHeads> {
        let config = &self.config;
        Ok(ShortHeads {
            heads: self.key_heads()?,
            key: [
                config.needed(&["qk_nope_head_dim"])?,
                config.needed(&["qk_rope_head_dim"])?,
            ],
            value: config.needed(&["v_head_dim"])?,
            rank: config.whole("kv_lora_rank").unwrap_or(USUAL_RANK),
        })
    }
}
