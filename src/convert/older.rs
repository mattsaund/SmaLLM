//! What a GGUF file says about how to run GPT-2, GPT-NeoX, StableLM, and Phi 1 and 2.
//!
//! llama.cpp learned to run these before most models had the settings of Llama. So each
//! of them has a few settings, in an order of its own.

use super::config::times;
use super::settings::{Settings, Told};
use crate::error::Result;
use crate::json::Json;

impl Settings {
    /// The settings of GPT-2.
    pub fn tell_gpt2(&self, file_type: u32, told: &mut Told<'_>) -> Result<()> {
        let config = &self.config;
        let width = config.needed(&["n_embd"])?;
        told.whole("block_count", self.layers);
        told.whole("context_length", config.needed(&["n_ctx", "n_positions"])?);
        told.whole("embedding_length", width);
        told.whole("feed_forward_length", times(4, width)?);
        told.whole("attention.head_count", self.heads()?);
        told.maybe_real(
            "attention.layer_norm_epsilon",
            config.number("layer_norm_epsilon"),
        );
        told.set("general.file_type", file_type);
        Ok(())
    }

    /// The settings of GPT-NeoX and Pythia.
    pub fn tell_neox(&self, told: &mut Told<'_>) -> Result<()> {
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
        let part = config.number("rotary_pct").unwrap_or(1.0);
        told.whole("rope.dimension_count", self.part_of_head(part)?);
        told.whole("attention.head_count", self.heads()?);
        told.set("use_parallel_residual", self.is_parallel());
        told.maybe_real(
            "attention.layer_norm_epsilon",
            config.number("layer_norm_eps"),
        );
        told.set("hidden_activation", config.text("hidden_act").unwrap_or(""));
        Ok(())
    }

    /// The settings of StableLM.
    pub fn tell_stablelm(&self, file_type: u32, told: &mut Told<'_>) -> Result<()> {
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
        let part = self.rope.number("partial_rotary_factor").unwrap_or(1.0);
        told.whole("rope.dimension_count", self.part_of_head(part)?);
        told.whole("attention.head_count", self.heads()?);
        told.whole("attention.head_count_kv", self.key_heads()?);
        told.set("use_parallel_residual", self.is_parallel());
        let epsilon = config.first(&["layer_norm_eps", "norm_eps"]);
        told.maybe_real(
            "attention.layer_norm_epsilon",
            epsilon.and_then(Json::as_f64),
        );
        told.set("general.file_type", file_type);
        told.maybe_real("rope.freq_base", self.rope.number("rope_theta"));
        Ok(())
    }

    /// The settings of Phi 1 and 2.
    pub fn tell_phi2(&self, file_type: u32, told: &mut Told<'_>) -> Result<()> {
        let config = &self.config;
        let (width, heads) = (config.needed(&["hidden_size", "n_embd"])?, self.heads()?);
        told.whole(
            "context_length",
            config.needed(&["n_positions", "max_position_embeddings"])?,
        );
        told.whole("embedding_length", width);
        told.whole("feed_forward_length", times(4, width)?);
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

    /// How many values are in this part of a head.
    fn part_of_head(&self, part: f64) -> Result<usize> {
        let head = self.config.needed(&["hidden_size"])? / self.heads()?;
        Ok((part * head as f64) as usize)
    }

    /// Whether the two parts of a layer read the same values, and not the second one what
    /// the first one made.
    fn is_parallel(&self) -> bool {
        let is_parallel = self.config.get("use_parallel_residual");
        is_parallel.and_then(Json::as_bool).unwrap_or(true)
    }
}
