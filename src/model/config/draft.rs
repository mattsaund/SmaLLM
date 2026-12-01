//! The settings of draft models, which guess the next tokens of another
//! model from what that one makes of the text. `model/draft.rs` runs them.

use super::arch::Settings;
use super::{Activation, Config};
use crate::error::{Error, Result};

/// The most tokens a block of guesses may have.
const MAX_BLOCK: usize = 256;

/// How a model guesses the next tokens of another one, its target.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Draft {
    pub kind: DraftKind,
    /// The layers of the target whose inputs it reads. The number of layers
    /// stands for what the last one puts out.
    pub layers: Vec<usize>,
    /// Width of the target's hidden state.
    pub width: usize,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DraftKind {
    /// EAGLE-3 guesses one token after another. Its only block attends to
    /// pairs: what it makes of the target's hidden state, and the embedding
    /// of the token that follows.
    Eagle {
        /// What it reads of the target is normalized first.
        norm_first: bool,
        /// The first of a pair is normalized for the residual stream as well.
        norm_residual: bool,
    },
    /// DFlash guesses a block at once. Mask tokens behind the last token
    /// attend to each other, and to keys and values that each layer makes of
    /// the target's hidden states.
    Block {
        /// Tokens of a block, the last token included.
        size: usize,
        mask: u32,
    },
    /// Gemma 4's assistant guesses one token after another. Its layers attend
    /// to the keys and values of two of the target's.
    Assistant,
}

/// The width of a target's hidden state, where a model that wide can be. A
/// damaged file may name any number, and sizes are computed from it.
fn target_width(width: usize) -> Result<usize> {
    match (1..=1 << 20).contains(&width) {
        true => Ok(width),
        false => Err(Error::format("a draft model for a target of no such width")),
    }
}

impl Draft {
    /// Floats that attention reads for every token, in a model that is `d`
    /// wide: the hidden state, or a pair.
    pub fn reads(&self, d: usize) -> usize {
        match self.kind {
            DraftKind::Eagle { .. } => 2 * d,
            _ => d,
        }
    }

    /// Reads which layers of the target are read, at most 64 of them.
    fn layers(settings: &Settings<'_>) -> Result<Vec<usize>> {
        let layers = settings.meta.usize_array("target_layers");
        let layers = layers.filter(|layers| !layers.is_empty() && layers.len() <= 64);
        layers.ok_or_else(|| Error::format("a draft model that does not say what it reads"))
    }

    /// The settings of EAGLE-3.
    pub(super) fn eagle(config: &mut Config, settings: &Settings<'_>) -> Result<()> {
        let meta = &settings.meta;
        let layers = Draft::layers(settings)?;
        if config.n_layer != 1 || layers.len() != 3 {
            return Err(Error::format(
                "EAGLE-3 reads three layers, and has one block",
            ));
        }
        let told = |key: &str| meta.bool(key).unwrap_or(false);
        config.draft = Some(Draft {
            kind: DraftKind::Eagle {
                norm_first: told("norm_before_fc"),
                norm_residual: told("norm_before_residual"),
            },
            layers,
            width: target_width(meta.required("target_hidden_size")?)?,
        });
        Ok(())
    }

    /// The settings of DFlash.
    pub(super) fn block(config: &mut Config, settings: &Settings<'_>) -> Result<()> {
        let meta = &settings.meta;
        let has = |name: &str| meta.file.tensor(name).is_some();
        let given = |key: &str| meta.file.get(&meta.key(key)).is_some();
        for (there, what) in [
            (has("markov_w1.weight"), "a Markov head (DSpark)"),
            (has("selector_hidden.weight"), "a selector (DFlash 2)"),
            (meta.file.get("lilicorr.hidden_size").is_some(), "LiLiCorr"),
            (
                has("blk.0.ctx_mix.weight"),
                "blocks that mix what they read",
            ),
            (given("hyper_connection.count"), "DeepSeek V4's blocks"),
            (given("attention.kv_lora_rank"), "Mistral Large 4's blocks"),
        ] {
            if there {
                return Err(Error::unsupported(format!("DFlash with {what}")));
            }
        }
        config.causal = meta.bool("attention.causal").unwrap_or(false);
        config.activation = match meta.text("hidden_activation") {
            None | Some("silu") => Activation::Silu,
            Some("gelu" | "gelu_pytorch_tanh") => Activation::Gelu,
            Some("swigluoai") => Activation::SwigluOai,
            Some(other) => return Err(Error::unsupported(format!("DFlash with {other}"))),
        };
        let scale = |key: &str| meta.f32(key).filter(|&scale| scale != 0.0);
        config.embedding_scale = scale("embedding_scale").unwrap_or(1.0);
        config.required = &["attn_norm", "ffn_norm", "attn_q_norm", "attn_k_norm"];
        // Keys serve as values where there are none, and are normalized for
        // that.
        let values = |index: usize| has(&format!("blk.{index}.attn_v.weight"));
        config.value_norm = !values(0);
        let windows = meta.window_pattern(config.n_layer, 0);
        let rotates = meta.flags("attention.rope_pattern", config.n_layer);
        for (index, layer) in config.layers.iter_mut().enumerate() {
            if values(index) == config.value_norm {
                return Err(Error::unsupported("DFlash with values in some layers"));
            }
            if windows[index] {
                layer.window = settings.window;
            }
            if !rotates[index] {
                layer.rope_dims = 0;
                layer.rope_factors = false;
            }
            if let Some(scale) = scale("attention.scale") {
                layer.attention_scale = scale;
            }
            // A norm of what attention puts out would take the scale off.
            if !has(&format!("blk.{index}.post_attention_norm.weight")) {
                layer.attn_scales[1] = scale("attention.value_scale").unwrap_or(1.0);
            }
        }
        let mask = meta.file.get_usize("tokenizer.ggml.mask_token_id");
        let mask = mask.filter(|&mask| mask < config.n_vocab);
        let size = meta.usize("block_size").unwrap_or(16);
        if !(2..=MAX_BLOCK).contains(&size) {
            return Err(Error::format(format!("DFlash: blocks of {size} tokens")));
        }
        config.draft = Some(Draft {
            kind: DraftKind::Block {
                size,
                mask: mask.ok_or_else(|| Error::format("DFlash: no mask token"))? as u32,
            },
            layers: Draft::layers(settings)?,
            width: config.n_embd,
        });
        Ok(())
    }

    /// The settings of Gemma 4's assistant. The caches that its layers read
    /// are numbered: that of the target's last windowed layer, and that of
    /// its last layer.
    pub(super) fn assistant(config: &mut Config, settings: &Settings<'_>) -> Result<()> {
        config.activation = Activation::Gelu;
        for (layer, local) in settings.windows(config, 0) {
            // A window ends with the last token, which is not in the cache.
            if local && settings.window < 2 {
                return Err(Error::format("a window without any tokens before the last"));
            }
            if local {
                settings.make_local(layer);
            }
            layer.attention_scale = 1.0;
            layer.kv_source = Some(usize::from(!local));
        }
        // It reads the target's embeddings, as the target scales them.
        let width = target_width(settings.meta.required("embedding_length_out")?)?;
        config.embedding_scale = (width as f32).sqrt();
        config.draft = Some(Draft {
            kind: DraftKind::Assistant,
            layers: Vec::new(),
            width,
        });
        Ok(())
    }
}

impl Config {
    /// Whether attention reads the cache of another model.
    pub fn borrows_cache(&self) -> bool {
        let kind = self.draft.as_ref().map(|draft| draft.kind);
        kind == Some(DraftKind::Assistant)
    }

    /// Tokens that must fit in one batch, whatever its size.
    pub fn least_batch(&self) -> usize {
        match self.draft.as_ref().map(|draft| draft.kind) {
            Some(DraftKind::Block { size, .. }) => size,
            _ => 1,
        }
    }
}
