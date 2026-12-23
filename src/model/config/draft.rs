//! The settings of draft models, which guess the next tokens of another
//! model from what that one makes of the text. `model/draft.rs` runs them.

use super::arch::Settings;
use super::{Activation, Config};
use crate::error::{Error, Result};

/// The most tokens a block of guesses may have.
const MAX_BLOCK: usize = 256;

/// How a model guesses the next tokens of another one, its target.
#[derive(Clone, Debug, PartialEq)]
pub struct Draft {
    pub kind: DraftKind,
    /// The layers of the target whose inputs it reads. The number of layers
    /// stands for what the last one puts out.
    pub layers: Vec<usize>,
    /// Width of the target's hidden state.
    pub width: usize,
    /// What the small convolutions over a block of guesses reach over
    /// (DFlash 2 and LiLiCorr).
    pub smear: Option<Reach>,
}

/// The reach of DFlash 2's convolutions, which stand around attention and
/// around the network of each layer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Reach {
    /// The tokens that one sees: itself, and those before it.
    pub tokens: usize,
    /// How many numbers of a row share a weight that depends on the token.
    pub group: usize,
}

/// How the places of a block become tokens (`model/draft/heads.rs`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Head {
    /// Each place stands for itself (DFlash).
    Alone,
    /// The best tokens of a place are weighed by the one chosen before
    /// (DFlash 2).
    Selector(Selector),
    /// All tokens of a place are (DSpark).
    Chain(Chain),
    /// The best tokens of all places are read together, and then weighed by
    /// the one chosen before (LiLiCorr).
    Lattice(Lattice),
}

/// How DSpark weighs the tokens of a place by the one chosen before.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Chain {
    /// The numbers it knows of each token.
    pub rank: usize,
    /// The first guess is made in the place of the last token of the text.
    /// Otherwise that is the place of the first mask, as in DFlash.
    pub at_last: bool,
    /// It tells how likely each guess is right.
    pub tells: bool,
}

/// The sizes of LiLiCorr's transformer.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Lattice {
    /// How many of the best tokens of a place it reads.
    pub choices: usize,
    pub width: usize,
    pub heads: usize,
    pub layers: usize,
    /// Width of its networks.
    pub network: usize,
    /// The numbers of the rows that two tokens are compared by.
    pub factors: usize,
    /// The least length that such a row is divided by.
    pub least: f32,
    /// What the products of two of them are multiplied by.
    pub scale: f32,
}

/// How DFlash 2 weighs the best tokens of a place by the one chosen before.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Selector {
    /// How many of the best it weighs.
    pub choices: usize,
    /// The numbers it knows of each token.
    pub rank: usize,
    /// Whether the scores are pressed into their range after that, rather
    /// than before.
    pub capped_last: bool,
}

#[derive(Clone, Copy, Debug, PartialEq)]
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
        head: Head,
    },
    /// Gemma 4's assistant guesses one token after another. Its layers attend
    /// to the keys and values of two of the target's.
    Assistant,
    /// A block in the target's own file that was trained along with it, to
    /// predict the token after the next one (multi-token prediction). It is
    /// built as the target's layers are, and reads the target's last hidden
    /// state and the next token. It goes on from what it puts out itself.
    Predictor,
}

/// The architectures whose blocks for multi-token prediction this engine
/// runs.
const PREDICTING: [&str; 2] = ["qwen35", "qwen35moe"];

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

    /// The settings of the block for multi-token prediction of a model that
    /// has `layers` before it and is `width` wide.
    pub(super) fn predictor(arch: &str, layers: usize, width: usize) -> Option<Draft> {
        PREDICTING.contains(&arch).then(|| Draft {
            kind: DraftKind::Predictor,
            layers: vec![layers],
            width,
            smear: None,
        })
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
            smear: None,
        });
        Ok(())
    }

    /// The settings of DFlash and of the kinds made from it.
    pub(super) fn block(config: &mut Config, settings: &Settings<'_>) -> Result<()> {
        let meta = &settings.meta;
        let has = |name: &str| meta.file.tensor(name).is_some();
        let given = |key: &str| meta.file.get(&meta.key(key)).is_some();
        for (there, what) in [
            (
                has("blk.0.ctx_mix.weight") || has("joint_proj.weight"),
                "a head that reads the text (Inkling 2)",
            ),
            (has("mask_embd.weight"), "a mask for each place"),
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
            Some("gelu") => Activation::GeluExact,
            Some("gelu_pytorch_tanh") => Activation::Gelu,
            Some("swigluoai") => Activation::SwigluOai,
            Some(other) => return Err(Error::unsupported(format!("DFlash with {other}"))),
        };
        let scale = |key: &str| meta.f32(key).filter(|&scale| scale != 0.0);
        config.embedding_scale = scale("embedding_scale").unwrap_or(1.0);
        config.required = &["attn_norm", "ffn_norm"];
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
        let count = |key: &str| meta.usize(key).unwrap_or(0);
        let head = Head::of(settings, size)?;
        if let Head::Selector(_) = head {
            // It adds to scores as the target would make them.
            config.logit_scale = 1.0 / scale("logit_scale").unwrap_or(1.0);
            config.logit_softcap = scale("final_logit_softcapping").unwrap_or(0.0);
        }
        let reach = Reach {
            tokens: count("conv_kernel_size"),
            group: count("conv_group_size"),
        };
        let smear = Some(reach).filter(|reach| reach.tokens > 0 && reach.group > 0);
        let smeared = matches!(head, Head::Selector(_)) || has("blk.0.attn_conv_base");
        if smear.is_none() && smeared {
            return Err(Error::format("DFlash 2: no size of its convolutions"));
        }
        if smear.is_some_and(|reach| reach.tokens > size || config.n_embd % reach.group != 0) {
            return Err(Error::format("DFlash: convolutions of no such size"));
        }
        config.draft = Some(Draft {
            kind: DraftKind::Block {
                size,
                mask: mask.ok_or_else(|| Error::format("DFlash: no mask token"))? as u32,
                head,
            },
            layers: Draft::layers(settings)?,
            width: config.n_embd,
            smear,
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
            smear: None,
        });
        Ok(())
    }
}

impl Head {
    /// What the settings and the weights of a file name, for blocks of `size`
    /// tokens.
    fn of(settings: &Settings<'_>, size: usize) -> Result<Head> {
        /// The most of the best tokens of a place that any kind weighs.
        const MOST: usize = 256;
        let (meta, file) = (&settings.meta, settings.meta.file);
        let count = |key: &str| meta.usize(key).unwrap_or(0);
        let told = |key: &str| meta.bool(key);
        if let Some(before) = file.tensor("markov_w1.weight") {
            if told("has_markov_context") == Some(true) {
                let what = "DSpark with a head that reads the text (Inkling 2)";
                return Err(Error::unsupported(what));
            }
            return Ok(Head::Chain(Chain {
                rank: before.cols(),
                at_last: told("sample_from_anchor").unwrap_or(true),
                tells: file.tensor("conf_proj.weight").is_some(),
            }));
        }
        if file.tensor("selector_hidden.weight").is_some() {
            let selector = Selector {
                choices: count("selector_top_k"),
                rank: count("selector_rank"),
                capped_last: told("selector_softcap_after_correction").unwrap_or(false),
            };
            return match (1..=MOST).contains(&selector.choices) && selector.rank > 0 {
                true => Ok(Head::Selector(selector)),
                false => Err(Error::format("DFlash 2: a selector of no such size")),
            };
        }
        if file.get("lilicorr.hidden_size").is_none() {
            return Ok(Head::Alone);
        }
        let count = |key: &str| file.get_usize(&format!("lilicorr.{key}")).unwrap_or(0);
        let number = |key: &str| file.get_f32(&format!("lilicorr.{key}"));
        let lattice = Lattice {
            choices: count("candidate_topk"),
            width: count("hidden_size"),
            heads: count("num_heads"),
            layers: count("num_layers"),
            network: count("mlp_hidden_size"),
            factors: count("factor_dim"),
            least: number("vector_eps").unwrap_or(0.0),
            scale: number("logit_scale").unwrap_or(0.0),
        };
        let sizes = [lattice.width, lattice.network, lattice.factors];
        let fits = (1..=MOST).contains(&lattice.choices)
            && (1..=64).contains(&lattice.layers)
            && sizes.iter().all(|size| (1..=1 << 16).contains(size))
            && lattice.heads > 0
            && lattice.width % lattice.heads == 0
            && lattice.heads * ((size - 1) * lattice.choices).pow(2) <= 1 << 28
            && lattice.least > 0.0
            && lattice.scale.is_finite();
        match fits {
            true => Ok(Head::Lattice(lattice)),
            false => Err(Error::format("LiLiCorr: a transformer of no such size")),
        }
    }

    /// The tokens of a block before the place of the first guess.
    pub fn before_first(&self) -> usize {
        match self {
            Head::Chain(chain) if chain.at_last => 0,
            _ => 1,
        }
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
