//! Encoder models: BERT and its relatives, the encoder of T5, and those of
//! speech models.
//!
//! An encoder reads its whole input at once, every token seeing every other
//! one. An embedding model makes one vector of what comes out, which places
//! texts of similar meaning near each other. A reranker makes a score of how
//! well a document answers a query. T5's decoder attends to it (`cross.rs`).
//! There is no cache and no generation, so this is a pass of its own, built
//! from the same matrix engine and kernels as the decoder's.
//!
//! A BERT block normalizes after each step. T5's blocks normalize before, as
//! decoders do:
//!
//! ```text
//! x = norm(x + attention(x))           every token sees every other one
//! x = norm(x + network(x))             BERT
//!
//! x = x + attention(norm(x))           T5
//! x = x + network(norm(x))
//! ```
//!
//! BERT adds learned position embeddings to its input. nomic-bert and
//! jina-bert-v3 rotate queries and keys instead. In jina-bert-v2 and in T5,
//! the scores change with the distance (`distance.rs`).
//!
//! Kokoro reads phonemes with an ALBERT: a BERT whose blocks are one block
//! that runs several times, and whose embeddings are narrower than that. The
//! blocks of Tiny Voca normalize before as T5's do, and have a convolution
//! over the positions around in front of their networks. Its synthesizer has
//! more of them, and the heads of some decision models have blocks like them
//! (`encoder/stack.rs`).
//!
//! A graphics card can run the blocks of BERT, nomic-bert and Jina's models, for
//! many texts at once (`encoder/card.rs`).

mod card;
mod pass;
mod stack;
#[cfg(test)]
mod tests;

use crate::error::{Error, Result};
use crate::gguf::{Gguf, TensorInfo};
use crate::gpu::{DeviceChoice, DeviceInfo};
use crate::kernels::{self, Kernels};
use crate::threads::{ThreadPool, default_batch_threads};

use super::config::{Activation, Config, Gating, LayerSpec, MAX_RUNS, Rope, Routing};
use super::distance::{Distances, slopes};
use super::embed::Pooling;
use super::forward::{normalize_rows, read_row};
use super::matmul::{ActScratch, Engine, Target};
use super::session::Input;
use super::weights::{
    Dense, Experts, Linear, Matrix, Norm, experts, matrix, norm, optional_norm, taps_first, vector,
    whole,
};
use super::{Model, SPEECH};
pub(super) use card::Card;
use pass::embeddings;
pub(super) use pass::{activate, convolve, read};
pub(crate) use stack::{Stack, StackShape};

/// Encoder architectures, as named in `general.architecture`. T5 is not
/// among them: it has a decoder too, and generates text.
pub const ENCODERS: [&str; 8] = [
    "bert",
    "nomic-bert",
    "nomic-bert-moe",
    "jina-bert-v2",
    "jina-bert-v3",
    "t5encoder",
    "kokoro",
    "tiny-voca",
];

/// The activation of a reranker's classifier.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ClassifierActivation {
    Tanh,
    Gelu,
    Silu,
}

/// How an encoder knows where its tokens are.
enum Places {
    /// A learned vector per position joins the embeddings.
    Learned(Matrix),
    /// Queries and keys rotate: the first `dims` elements of each head, with
    /// angles from `base`, times `scale`.
    Rotated {
        dims: usize,
        base: f32,
        scale: f32,
        rope: Rope,
    },
    /// Scores fall with the distance, by a slope per head (ALiBi), of which
    /// `steepest` gives the others.
    Sloped { slopes: Vec<f32>, steepest: f32 },
    /// Scores move by what each block learned for the distance (T5).
    Distances,
    /// Not at all (the heads of decision models).
    Unknown,
}

/// What a block has after its attention.
enum Network {
    Dense(Box<Dense>),
    /// A mixture of experts (nomic-bert-moe).
    Experts(Box<Experts>),
}

/// The weights of one encoder block.
struct EncoderLayer {
    q: Linear,
    k: Linear,
    v: Linear,
    /// Norms of the queries and keys of all heads together (some models of
    /// jina-bert-v2).
    q_norm: Option<Norm>,
    k_norm: Option<Norm>,
    out: Linear,
    /// The norms of what attention and the network read or, in BERT, of what
    /// they add up to.
    attn_norm: Norm,
    ffn_norm: Norm,
    /// A norm of what attention and its norm add up to with the input again
    /// (some models of jina-bert-v2).
    attn_norm_2: Option<Norm>,
    /// What T5 adds to the scores. Blocks without any use the first one's.
    distances: Option<Distances>,
    /// The convolution of what the network reads: its kernel, tap by tap, and
    /// what is added after it (Tiny Voca).
    conv: Option<(Vec<f32>, Vec<f32>)>,
    network: Network,
}

/// What becomes of an encoder's output in an embedding or reranking model.
struct Head {
    pooling: Pooling,
    /// What a pooled output goes through: the output projections of a model
    /// made with Sentence Transformers.
    dense: Vec<Linear>,
    /// A reranker's classifier: a dense layer, then the output layer. It
    /// reads the average of all tokens or the first one.
    classifier: Option<Linear>,
    classifier_out: Option<Linear>,
    classifier_activation: ClassifierActivation,
    averaged: bool,
}

/// An encoder's weights and shape.
pub struct Encoder {
    n_head: usize,
    head_dim: usize,
    /// The widest network of a block.
    n_ff: usize,
    /// Multiplier on attention scores before the softmax.
    scale: f32,
    /// Blocks normalize what their halves read, not what they add up to.
    pre_norms: bool,
    activation: Activation,
    places: Places,
    token_embd: Matrix,
    /// The embedding of token type zero, added to every token.
    token_type: Option<Vec<f32>>,
    embd_norm: Option<Norm>,
    /// From the part of the embeddings that is used to the width of the
    /// blocks (Kokoro).
    projection: Option<Linear>,
    /// The blocks, and how many run. They start over where there are fewer.
    layers: Vec<EncoderLayer>,
    runs: usize,
    output_norm: Option<Norm>,
    /// The expert settings, for a model with experts.
    routing: Option<Routing>,
    head: Head,
}

/// The sizes that every encoder's file gives.
struct Sizes {
    d: usize,
    n_layer: usize,
    n_ff: usize,
    n_head: usize,
    head_dim: usize,
    n_ctx_train: usize,
}

impl Sizes {
    fn read(file: &Gguf, arch: &str) -> Result<Sizes> {
        let key = |suffix: &str| format!("{arch}.{suffix}");
        let required = |suffix: &str| {
            file.get_usize(&key(suffix))
                .filter(|&value| value > 0 && value < 1 << 20)
                .ok_or_else(|| {
                    Error::format(format!("missing or invalid metadata: {}", key(suffix)))
                })
        };
        let (d, n_head) = (
            required("embedding_length")?,
            required("attention.head_count")?,
        );
        if n_head > 1 << 16 {
            return Err(Error::format(format!("{n_head} attention heads")));
        }
        let head_dim = match file.get_usize(&key("attention.key_length")) {
            Some(width) if width > 0 && width < 1 << 14 => width,
            Some(_) => return Err(Error::format("the heads have an impossible width")),
            None if d % n_head == 0 => d / n_head,
            None => return Err(Error::format("the heads do not divide the embedding")),
        };
        if file
            .get_usize(&key("attention.value_length"))
            .is_some_and(|width| width != head_dim)
        {
            return Err(Error::unsupported(
                "attention with different key and value widths",
            ));
        }
        Ok(Sizes {
            d,
            n_layer: required("block_count")?,
            n_ff: required("feed_forward_length")?,
            n_head,
            head_dim,
            n_ctx_train: required("context_length")?,
        })
    }

    /// Width of all heads' queries together.
    fn inner(&self) -> usize {
        self.n_head * self.head_dim
    }

    /// A model of this shape, for the parts of the program that show one.
    /// The decoder's forward pass never runs it.
    fn describe(&self, file: &Gguf, arch: &str, n_vocab: usize) -> Config {
        let layer = LayerSpec {
            rope_dims: 0,
            rope_base: 0.0,
            rope_factors: false,
            n_ff: self.n_ff,
            ..LayerSpec::plain(self.n_head, self.n_head, self.head_dim)
        };
        let layers = vec![layer; self.n_layer];
        Config::plain(file, arch, n_vocab, self.n_ctx_train, self.d, layers)
    }
}

impl Encoder {
    /// Binds an encoder model, and describes it as a [`Config`].
    pub fn bind(file: &Gguf, arch: &str, n_vocab: usize) -> Result<(Config, Encoder)> {
        match arch {
            "t5encoder" => {
                let sizes = Sizes::read(file, arch)?;
                let token_embd = matrix(file, "token_embd.weight", n_vocab, sizes.d)?;
                let encoder = Encoder::bind_t5(file, arch, token_embd)?;
                let config = Config {
                    norm_eps: t5_eps(file, arch)?,
                    activation: encoder.activation,
                    ..sizes.describe(file, arch, n_vocab)
                };
                Ok((config, encoder))
            }
            _ => Encoder::bind_bert(file, arch, n_vocab),
        }
    }

    /// Binds the encoder of T5, or a model that is one alone.
    pub(super) fn bind_t5(file: &Gguf, arch: &str, token_embd: Matrix) -> Result<Encoder> {
        let sizes = Sizes::read(file, arch)?;
        let (d, inner, n_head) = (sizes.d, sizes.inner(), sizes.n_head);
        let buckets = file
            .get_usize(&format!("{arch}.attention.relative_buckets_count"))
            .unwrap_or(0);
        let mut layers = Vec::with_capacity(sizes.n_layer);
        let mut ungated = false;
        for index in 0..sizes.n_layer {
            let name = |part: &str| format!("enc.blk.{index}.{part}");
            let distances = match file.tensor(&name("attn_rel_b.weight")) {
                None if index > 0 => None,
                _ => Some(Distances::bind(
                    file,
                    &name("attn_rel_b.weight"),
                    n_head,
                    buckets,
                    true,
                )?),
            };
            let gate = match file.tensor(&name("ffn_gate.weight")) {
                Some(_) => Some(whole(file, &name("ffn_gate"), sizes.n_ff, d)?),
                None => None,
            };
            if index > 0 && ungated != gate.is_none() {
                return Err(Error::unsupported("blocks with and without gates"));
            }
            ungated = gate.is_none();
            layers.push(EncoderLayer {
                q: whole(file, &name("attn_q"), inner, d)?,
                k: whole(file, &name("attn_k"), inner, d)?,
                v: whole(file, &name("attn_v"), inner, d)?,
                q_norm: None,
                k_norm: None,
                out: whole(file, &name("attn_o"), d, inner)?,
                attn_norm: norm(file, &name("attn_norm"), d)?,
                ffn_norm: norm(file, &name("ffn_norm"), d)?,
                attn_norm_2: None,
                distances,
                conv: None,
                network: Network::Dense(Box::new(Dense::plain(
                    gate,
                    whole(file, &name("ffn_up"), sizes.n_ff, d)?,
                    whole(file, &name("ffn_down"), d, sizes.n_ff)?,
                ))),
            });
        }
        Ok(Encoder {
            n_head,
            head_dim: sizes.head_dim,
            n_ff: sizes.n_ff,
            scale: 1.0,
            pre_norms: true,
            activation: t5_activation(ungated),
            places: Places::Distances,
            token_embd,
            token_type: None,
            embd_norm: None,
            projection: None,
            layers,
            runs: sizes.n_layer,
            output_norm: Some(norm(file, "enc.output_norm", d)?),
            routing: None,
            head: Head::bind(file, arch, d)?,
        })
    }

    /// Binds BERT or a relative of it.
    fn bind_bert(file: &Gguf, arch: &str, n_vocab: usize) -> Result<(Config, Encoder)> {
        let sizes = Sizes::read(file, arch)?;
        let key = |suffix: &str| format!("{arch}.{suffix}");
        let (d, n_head, inner) = (sizes.d, sizes.n_head, sizes.inner());
        let voca = arch == "tiny-voca";
        if file.get_bool(&key("attention.causal")) == Some(true) {
            return Err(Error::unsupported("encoder models with causal attention"));
        }
        let routing = match arch {
            "nomic-bert-moe" => bert_routing(file, arch)?,
            _ => None,
        };
        // Experts are in every block whose number leaves one, as llama.cpp
        // has it.
        let every = file.get_usize(&key("moe_every_n_layers")).unwrap_or(0);
        let has_experts = |index: usize| every > 0 && index % every == 1;
        // The embeddings of Kokoro are as wide as those of its positions, and
        // its one block runs again and again.
        let positions = file.tensor("position_embd.weight");
        let (width, blocks) = match (arch, positions) {
            ("kokoro", Some(positions)) => (positions.cols(), 1),
            _ => (d, sizes.n_layer),
        };
        if width > d || (blocks < sizes.n_layer && sizes.n_layer > MAX_RUNS) {
            return Err(Error::format(format!(
                "embeddings of {width} for {} layers of {d}",
                sizes.n_layer
            )));
        }

        let mut layers = Vec::with_capacity(blocks);
        for index in 0..blocks {
            let name = |part: &str| format!("blk.{index}.{part}");
            let network = match &routing {
                Some(routing) if has_experts(index) => {
                    let experts = experts(file, index, d, routing, true)?;
                    if !experts.usual(routing.count) {
                        return Err(Error::unsupported("such experts in an encoder"));
                    }
                    Network::Experts(Box::new(experts))
                }
                _ => Network::Dense(Box::new(bert_network(file, &name("ffn"), d, sizes.n_ff)?)),
            };
            layers.push(bert_layer(file, &name, (voca, voca), d, inner, network)?);
        }

        let places = match arch {
            "bert" | "kokoro" => {
                let rows = positions
                    .ok_or_else(|| Error::format("missing tensor: position_embd.weight"))?
                    .rows();
                Places::Learned(matrix(file, "position_embd.weight", rows, width)?)
            }
            "jina-bert-v2" => Places::Sloped {
                slopes: slopes(n_head, 8.0),
                steepest: 8.0,
            },
            _ => rotation(file, arch, sizes.head_dim)?,
        };
        let token_type = match file.tensor("token_types.weight") {
            Some(tensor) => {
                let types = matrix(file, "token_types.weight", tensor.rows(), d)?;
                if types.rows == 0 {
                    return Err(Error::format("no token types"));
                }
                let mut row = vec![0.0; d];
                read_row(file.mapping(), &types, 0, &mut row);
                Some(row)
            }
            None => None,
        };
        let activation = match arch {
            "nomic-bert" => Activation::Silu,
            "tiny-voca" => Activation::GeluExact,
            _ => Activation::Gelu,
        };
        let mut config = Config {
            norm_eps: file
                .get_f32(&key("attention.layer_norm_epsilon"))
                .unwrap_or(1e-12),
            activation,
            layer_norm: true,
            routing,
            ..sizes.describe(file, arch, n_vocab)
        };
        for (spec, layer) in config.layers.iter_mut().zip(&layers) {
            if let Places::Rotated {
                dims, base, scale, ..
            } = places
            {
                (spec.rope_dims, spec.rope_base, spec.rope_scale) = (dims, base, scale);
            }
            if let Network::Experts(experts) = &layer.network {
                spec.n_ff_expert = experts.up.rows;
            }
        }
        let encoder = Encoder {
            n_head,
            head_dim: sizes.head_dim,
            n_ff: sizes.n_ff,
            scale: 1.0 / (sizes.head_dim as f32).sqrt(),
            pre_norms: voca,
            activation,
            places,
            token_embd: matrix(file, "token_embd.weight", n_vocab, d)?,
            token_type,
            embd_norm: match voca {
                true => None,
                false => Some(norm(file, "token_embd_norm", width)?),
            },
            projection: match arch {
                "kokoro" => Some(whole(file, "token_embd_proj", d, width)?),
                _ => None,
            },
            layers,
            runs: sizes.n_layer,
            output_norm: match voca {
                true => Some(norm(file, "output_norm", d)?),
                false => None,
            },
            routing,
            head: Head::bind(file, arch, d)?,
        };
        Ok((config, encoder))
    }

    /// How the model pools its output.
    pub fn pooling(&self) -> Pooling {
        self.head.pooling
    }

    /// The number of blocks that run.
    pub fn n_layer(&self) -> usize {
        self.runs
    }

    /// Whether the model has what makes scores.
    pub(super) fn ranks(&self) -> bool {
        self.head.classifier.is_some() || self.head.classifier_out.is_some()
    }

    /// The token embeddings.
    pub(super) fn token_embd(&self) -> Matrix {
        self.token_embd
    }

    /// The most tokens one input may have.
    pub fn max_tokens(&self) -> Option<usize> {
        match &self.places {
            Places::Learned(positions) => Some(positions.rows),
            _ => None,
        }
    }

    /// Checks that the encoder can read `input`.
    pub(super) fn check(&self, config: &Config, input: Input<'_>) -> Result<()> {
        let n = input.positions(config.n_embd)?;
        if n == 0 {
            return Err(Error::invalid("the input is empty"));
        }
        if let Some(limit) = self.max_tokens().filter(|&limit| n > limit) {
            return Err(Error::invalid(format!(
                "the input is {n} tokens, and this model reads at most {limit}"
            )));
        }
        let Input::Tokens(tokens) = input else {
            return Ok(());
        };
        let unknown = |token: &&u32| **token as usize >= config.n_vocab;
        match tokens.iter().find(unknown) {
            Some(bad) => Err(Error::invalid(format!(
                "token id {bad} is outside the vocabulary"
            ))),
            None => Ok(()),
        }
    }

    /// What block `index` adds to its scores, in T5.
    fn distances(&self, index: usize) -> Option<&Distances> {
        let own = self.layers[index].distances.as_ref();
        own.or(self.layers[0].distances.as_ref())
    }
}

/// The epsilon of T5's norms.
pub(super) fn t5_eps(file: &Gguf, arch: &str) -> Result<f32> {
    let key = format!("{arch}.attention.layer_norm_rms_epsilon");
    file.get_f32(&key)
        .ok_or_else(|| Error::format(format!("missing or invalid metadata: {key}")))
}

/// What T5's networks activate with: GELU behind gates (Flan-T5), and a plain
/// ReLU without (the first T5).
pub(super) fn t5_activation(ungated: bool) -> Activation {
    match ungated {
        true => Activation::Relu,
        false => Activation::Gelu,
    }
}

/// How an encoder that rotates does it. The file may scale positions
/// linearly, and no other way.
fn rotation(file: &Gguf, arch: &str, head_dim: usize) -> Result<Places> {
    let key = |suffix: &str| format!("{arch}.rope.{suffix}");
    let number = |suffix: &str| file.get_f32(&key(suffix));
    let dims = file.get_usize(&key("dimension_count")).unwrap_or(head_dim);
    if dims > head_dim || dims % 2 != 0 {
        return Err(Error::format(format!(
            "{dims} rotary elements do not fit a head of {head_dim}"
        )));
    }
    let factor = number("scaling.factor").or_else(|| number("scale_linear"));
    let scale = match file.get_str(&key("scaling.type")) {
        Some("none") => 1.0,
        None | Some("linear") => match factor.unwrap_or(0.0) {
            0.0 => 1.0,
            factor => 1.0 / factor,
        },
        Some(other) => {
            return Err(Error::unsupported(format!(
                "rotary position scaling '{other}' in an encoder"
            )));
        }
    };
    Ok(Places::Rotated {
        dims,
        base: number("freq_base").unwrap_or(10000.0),
        scale,
        rope: match arch {
            "tiny-voca" => Rope::Pairs,
            _ => Rope::Halves,
        },
    })
}

/// Binds a block of BERT or a relative of it, whose tensors `name` names, and
/// that has `network` after its attention. Tiny Voca's blocks have norms
/// before their halves (`pre_norms`), and a convolution of what their networks
/// read (`convolves`).
fn bert_layer(
    file: &Gguf,
    name: &dyn Fn(&str) -> String,
    (pre_norms, convolves): (bool, bool),
    d: usize,
    inner: usize,
    network: Network,
) -> Result<EncoderLayer> {
    let norms = match pre_norms {
        true => ["attn_norm", "ffn_norm"],
        false => ["attn_output_norm", "layer_output_norm"],
    };
    let (q, k, v) = if file.tensor(&name("attn_qkv.weight")).is_some() {
        let fused = whole(file, &name("attn_qkv"), 3 * inner, d)?;
        (
            fused.part(0, inner),
            fused.part(inner, inner),
            fused.part(2 * inner, inner),
        )
    } else {
        (
            whole(file, &name("attn_q"), inner, d)?,
            whole(file, &name("attn_k"), inner, d)?,
            whole(file, &name("attn_v"), inner, d)?,
        )
    };
    Ok(EncoderLayer {
        q,
        k,
        v,
        q_norm: optional_norm(file, &name("attn_q_norm"), inner)?,
        k_norm: optional_norm(file, &name("attn_k_norm"), inner)?,
        out: whole(file, &name("attn_output"), d, inner)?,
        attn_norm: norm(file, &name(norms[0]), d)?,
        ffn_norm: norm(file, &name(norms[1]), d)?,
        attn_norm_2: optional_norm(file, &name("attn_norm_2"), d)?,
        distances: None,
        conv: match convolves {
            true => Some((
                taps_first(file, &name("ssm_conv1d.weight"), 7, d)?,
                vector(file, &name("ssm_conv1d.bias"), d)?,
            )),
            false => None,
        },
        network,
    })
}

/// The experts of nomic-bert-moe, which are weighed by a softmax over all of
/// them.
fn bert_routing(file: &Gguf, arch: &str) -> Result<Option<Routing>> {
    let count = |what: &str| file.get_usize(&format!("{arch}.{what}")).unwrap_or(0);
    let (count, used) = (count("expert_count"), count("expert_used_count"));
    if count == 0 {
        return Ok(None);
    }
    if used == 0 || used > count || count > 1 << 16 {
        return Err(Error::format(format!(
            "{used} of {count} experts per token"
        )));
    }
    Ok(Some(Routing::plain(count, used, Gating::Softmax)))
}

/// Binds the network of a BERT block. Its gate is a tensor of its own, the
/// first half of a double-height up matrix, or missing.
fn bert_network(file: &Gguf, prefix: &str, d: usize, n_ff: usize) -> Result<Dense> {
    let part = |role: &str| format!("{prefix}_{role}");
    let down = whole(file, &part("down"), d, n_ff)?;
    let rows = file
        .tensor(&format!("{}.weight", part("up")))
        .map_or(0, TensorInfo::rows);
    let (gate, up) = if file.tensor(&format!("{}.weight", part("gate"))).is_some() {
        let gate = whole(file, &part("gate"), n_ff, d)?;
        (Some(gate), whole(file, &part("up"), n_ff, d)?)
    } else if rows == 2 * n_ff {
        let both = whole(file, &part("up"), rows, d)?;
        (Some(both.part(0, n_ff)), both.part(n_ff, n_ff))
    } else {
        (None, whole(file, &part("up"), n_ff, d)?)
    };
    Ok(Dense::plain(gate, up, down))
}

impl Head {
    fn bind(file: &Gguf, arch: &str, d: usize) -> Result<Head> {
        let key = |suffix: &str| format!("{arch}.{suffix}");
        let classifier_activation = match file.get_str(&key("classifier.activation")) {
            None | Some("tanh") => ClassifierActivation::Tanh,
            Some("gelu") => ClassifierActivation::Gelu,
            Some("silu") => ClassifierActivation::Silu,
            Some(other) => {
                return Err(Error::unsupported(format!(
                    "classifier activation '{other}'"
                )));
            }
        };
        // The classifier of a jina-bert-v2 reranker is one row, whose
        // output is the score.
        let classifier = match file.tensor("cls.weight").map(TensorInfo::rows) {
            Some(1) => Some(whole(file, "cls", 1, d)?),
            Some(_) => Some(whole(file, "cls", d, d)?),
            None => None,
        };
        let scores_alone = classifier.as_ref().is_some_and(|linear| linear.rows == 1);
        let classifier_out = match file.tensor("cls.output.weight") {
            Some(tensor) => {
                let width = classifier.as_ref().map_or(d, |linear| linear.rows);
                Some(whole(file, "cls.output", tensor.rows(), width)?)
            }
            None => None,
        };
        // None and mean both average here: one vector per text. What speech
        // is made of is every token's.
        let pooling = match Pooling::of(file, arch)? {
            Some(pooling) => pooling,
            None if scores_alone => Pooling::Rank,
            None if SPEECH.contains(&arch) => Pooling::Each,
            None => Pooling::Mean,
        };
        if pooling == Pooling::Rank && classifier.is_none() && classifier_out.is_none() {
            return Err(Error::format("a reranker without a classifier"));
        }
        let mut dense = Vec::new();
        let width = file.get_usize(&key("embedding_length_out")).unwrap_or(0);
        let width = if width == 0 { d } else { width };
        match file.tensor("dense_2.weight") {
            Some(_) => dense.push(whole(file, "dense_2", width, d)?),
            None if width == d => {}
            None => return Err(Error::format("missing tensor: dense_2.weight")),
        }
        Ok(Head {
            pooling,
            dense,
            classifier,
            classifier_out,
            classifier_activation,
            averaged: file.get_usize(&key("classifier.pooling_type")) == Some(1),
        })
    }

    /// Makes one vector, or a reranker's scores, of the rows of `x`.
    fn pool(
        &self,
        engine: &Engine<'_>,
        acts: &mut ActScratch,
        x: &[f32],
        d: usize,
        pooling: Pooling,
    ) -> Vec<f32> {
        let mut apply = |linear: &Linear, x: &[f32]| {
            let cols = linear.matrix.cols;
            let mut out = vec![0.0; x.len() / cols * linear.rows];
            engine.multiply(acts, x, cols, &mut [Target::new(linear, &mut out)]);
            out
        };
        let n = x.len() / d;
        let averaged = match pooling {
            Pooling::Mean => true,
            Pooling::Rank => self.averaged,
            Pooling::Cls | Pooling::Last | Pooling::Each => false,
        };
        let mut pooled = match pooling {
            _ if averaged => {
                let mut sum = vec![0.0f32; d];
                for row in x.chunks_exact(d) {
                    sum.iter_mut().zip(row).for_each(|(s, v)| *s += v);
                }
                sum.iter_mut().for_each(|s| *s /= n as f32);
                sum
            }
            Pooling::Last => x[(n - 1) * d..].to_vec(),
            Pooling::Each => x.to_vec(),
            _ => x[..d].to_vec(),
        };
        if pooling != Pooling::Rank {
            for linear in &self.dense {
                pooled = apply(linear, &pooled);
            }
            return pooled;
        }
        if let Some(classifier) = &self.classifier {
            pooled = apply(classifier, &pooled);
            let each = |pooled: &mut [f32], activation: fn(f32) -> f32| {
                pooled
                    .iter_mut()
                    .for_each(|value| *value = activation(*value));
            };
            match self.classifier_activation {
                ClassifierActivation::Tanh => each(&mut pooled, f32::tanh),
                ClassifierActivation::Gelu => kernels::best().gelu_exact(&mut pooled),
                ClassifierActivation::Silu => each(&mut pooled, |x| x / (1.0 + (-x).exp())),
            }
        }
        match &self.classifier_out {
            Some(out) => apply(out, &pooled),
            None => pooled,
        }
    }
}

/// Runs an encoder model. Holds a thread pool between calls, and the blocks that
/// run on a graphics card.
pub(super) struct Runner {
    kernels: &'static Kernels,
    pool: ThreadPool,
    acts: ActScratch,
    card: Option<Card>,
}

impl Runner {
    /// Prepares to run on `threads` threads. Zero picks one per physical
    /// core: reading a whole input at once is the arithmetic work every core
    /// helps with.
    pub fn new(threads: usize) -> Result<Runner> {
        let threads = if threads == 0 {
            default_batch_threads()
        } else {
            threads
        };
        if threads > 4096 {
            return Err(Error::invalid("thread count out of range"));
        }
        Ok(Runner {
            kernels: kernels::best(),
            pool: ThreadPool::new(threads),
            acts: ActScratch::default(),
            card: None,
        })
    }

    /// Has a graphics card of `choice` run the blocks of `model` from now on, if one
    /// can. The CPU does otherwise.
    pub fn run_on(&mut self, model: &Model, choice: &DeviceChoice) -> Result<()> {
        self.card = Card::open(model, choice)?;
        Ok(())
    }

    /// The graphics card that runs the blocks, if one does.
    pub fn card(&self) -> Option<&DeviceInfo> {
        let card = self.card.as_ref().filter(|card| !card.has_failed());
        card.map(Card::info)
    }

    /// How many of the first `inputs` are read together, one at least.
    pub fn at_once(&self, inputs: &[Vec<u32>]) -> usize {
        match self.card() {
            Some(_) => Card::at_once(inputs.iter().map(Vec::len)),
            None => 1,
        }
    }

    /// What `model`, an encoder with adapters of these `scales`, makes of each of
    /// the `inputs`, pooled as `pooling` says.
    pub fn embed(
        &mut self,
        model: &Model,
        scales: &[f32],
        inputs: &[Input<'_>],
        pooling: Pooling,
    ) -> Result<Vec<Vec<f32>>> {
        let (config, encoder) = (model.config(), model.encoder().expect("an encoder"));
        for input in inputs {
            encoder.check(config, *input)?;
        }
        let d = config.n_embd;
        let engine = Engine {
            kernels: self.kernels,
            pool: &self.pool,
            map: model.gguf().mapping(),
            adapters: model.adapters(),
            scales,
            tiles: true,
        };
        let acts = &mut self.acts;
        let lens = inputs.iter().map(|input| input.positions(d));
        let lens = lens.collect::<Result<Vec<usize>>>()?;
        let mut made = Vec::with_capacity(inputs.len());
        while made.len() < inputs.len() {
            let first = made.len();
            // The next texts side by side on the card, or one on the CPU.
            if let Some(card) = self.card.as_mut().filter(|card| !card.has_failed()) {
                let next = first..first + Card::at_once(lens[first..].iter().copied());
                let mut x = Vec::with_capacity(d * lens[next.clone()].iter().sum::<usize>());
                for (input, len) in inputs[next.clone()].iter().zip(&lens[next.clone()]) {
                    x.extend(embeddings(&engine, acts, config, encoder, *input, *len));
                }
                if let Some(x) = card.run((config, encoder), x, &lens[next.clone()]) {
                    let mut out = vec![0.0; x.len()];
                    let last = &encoder.layers[encoder.layers.len() - 1].ffn_norm;
                    normalize_rows(self.kernels, &self.pool, config, &x, last, &mut out);
                    let mut rest = &out[..];
                    for len in &lens[next] {
                        let (text, others) = rest.split_at(len * d);
                        made.push(encoder.head.pool(&engine, acts, text, d, pooling));
                        rest = others;
                    }
                    continue;
                }
            }
            let x = read(&engine, acts, config, encoder, inputs[first]);
            made.push(encoder.head.pool(&engine, acts, &x, d, pooling));
        }
        Ok(made)
    }
}
