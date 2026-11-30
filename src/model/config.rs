//! A model's hyperparameters, read from GGUF metadata.
//!
//! Every supported architecture is a decoder-only stack of blocks. Each
//! block first mixes information across positions, with attention or with a
//! short convolution, and then runs a feed-forward network. This file turns
//! the architecture name and its metadata into a few model-wide switches and
//! one [`LayerSpec`] per block, so the forward pass has no per-architecture
//! code. The rules of each architecture are in `config/arch.rs`.

mod arch;
mod meta;

use crate::error::{Error, Result};
use crate::gguf::Gguf;

use super::embed::Pooling;

pub use arch::ARCHITECTURES;
use arch::Settings;
use meta::Meta;

/// Which two elements of an attention head a rotary embedding rotates
/// together.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Rope {
    /// Neighbors: elements `2i` and `2i + 1`.
    Pairs,
    /// Halves: elements `i` and `i + rope_dims / 2`.
    Halves,
}

/// The activation inside the feed-forward gate.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Activation {
    Silu,
    Gelu,
    /// GELU with the error function, which [`Gelu`](Activation::Gelu)
    /// approximates (ModernBERT).
    GeluExact,
    /// OpenAI's SwiGLU (gpt-oss): the gate is capped at 7 and goes through
    /// `x * sigmoid(1.702 * x)`, and the up projection is clamped to
    /// `[-7, 7]` and has one added.
    SwigluOai,
    /// Inkling's SiTU: `beta * tanh(gate / beta) * sigmoid(gate)`, times
    /// the up projection soft-capped the same way at `linear`. A `linear`
    /// of zero leaves the up projection as it is.
    Situ {
        beta: f32,
        linear: f32,
    },
    /// The square of the positive part.
    ReluSquared,
    /// Apertus's xIELU: a quadratic above zero and an integrated exponential
    /// below, with learned parameters.
    Xielu {
        alpha_n: f32,
        alpha_p: f32,
        beta: f32,
        eps: f32,
    },
}

/// Queries scaled up with the position (Mistral 3), so that attention stays
/// sharp over long contexts: `1 + scale * ln(1 + floor((position + offset) /
/// floor))`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Temperature {
    pub scale: f32,
    pub offset: f32,
    /// Positions before the scale changes.
    pub floor: f32,
}

impl Temperature {
    /// The factor on the query at `position`.
    pub fn at(&self, position: usize) -> f32 {
        let steps = ((position as f32 + self.offset) / self.floor).floor();
        ((steps as f64 + 1.0).ln() * self.scale as f64 + 1.0) as f32
    }
}

/// How a mixture of experts turns the router's scores into weights.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Gating {
    /// A softmax over every expert's score.
    Softmax,
    /// A sigmoid of each score on its own.
    Sigmoid,
    /// A softmax over the scores of the chosen experts only.
    SoftmaxChosen,
}

/// How the mixture-of-experts layers pick and weigh their experts.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Routing {
    /// Experts in each mixture layer.
    pub count: usize,
    /// Experts each token goes through.
    pub used: usize,
    pub gating: Gating,
    /// Divide the chosen experts' weights by their sum.
    pub normalize: bool,
    /// Multiplier on the weights. One for none.
    pub scale: f32,
    /// The weights multiply what the experts read, not what they put out
    /// (Llama 4).
    pub weigh_inputs: bool,
    /// Groups the experts are split into, for routing limited to the best
    /// groups (DeepSeek V3). Zero or one for no groups.
    pub groups: usize,
    /// Groups a token's experts may come from.
    pub groups_used: usize,
}

/// YaRN, a way to stretch rotary positions over a longer context than the
/// model was trained with. Low frequencies are scaled down to fit the
/// longer context, high ones are kept as they are, and a ramp blends the
/// two in between. Rotated values are also scaled up a little.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Yarn {
    /// The context length the model was trained with before stretching.
    pub original_context: usize,
    /// Rotations over the original context below which a pair is kept as
    /// it is. Pairs that turn fewer times than `beta_slow` are scaled.
    pub beta_fast: f32,
    pub beta_slow: f32,
    /// Multiplier on rotated values, before the part each layer's scaling
    /// adds. One for most models: see `RopeTables::new`.
    pub attn_factor: f32,
}

/// The shape of multi-head latent attention (DeepSeek V2 and V3).
///
/// Each position stores one small latent vector and one rotary key that
/// every head shares. A head's own key and value are projections of that
/// latent. The engine never computes them: it moves each query into the
/// latent space instead (see `forward/mla.rs`). So the cache holds
/// `kv_rank + rope_dims` floats per position and layer, which is that
/// layer's `head_dim`, and the layer has one key/value head.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Mla {
    /// Width of the latent vector.
    pub kv_rank: usize,
    /// Elements at the start of each query and key head that do not
    /// rotate. The rotary part follows, `rope_dims` wide.
    pub nope_dims: usize,
    /// Width of each value head.
    pub value_dims: usize,
}

/// How a block mixes information across positions.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mixer {
    /// Attention over earlier positions, with a key/value cache.
    Attention,
    /// A short causal convolution over the last few positions, gated, as in
    /// Liquid AI's LFM models. It keeps a small state instead of a cache.
    ShortConv,
    /// A Mamba block: a short convolution, then a scan that folds every
    /// position into a recurrent state of fixed size (see `forward/mamba.rs`).
    Mamba(Ssm),
    /// A gated delta net: linear attention through a matrix per head that
    /// every token decays and corrects (see `forward/delta.rs`).
    DeltaNet(DeltaNet),
    /// Nothing: the block is its feed-forward network alone (Nemotron-H).
    None,
    /// RWKV-6's time mixing ("Finch"): a recurrent state per head that
    /// every token decays and adds to. See `rwkv.rs`.
    Rwkv6,
    /// RWKV-7's time mixing ("Goose"), which also removes from the state
    /// what a token replaces.
    Rwkv7,
}

/// The shape of a Mamba block, a selective state space model.
///
/// The block widens the hidden state to `inner` channels. A short causal
/// convolution mixes each channel with its last few positions, and a scan
/// then carries a state of `state` floats per channel from one position to
/// the next. How fast that state decays depends on the token, through a
/// time step the block computes for each one.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Ssm {
    /// Mamba 2: the channels form heads, and the state of a head decays by
    /// one rate per token. In Mamba 1, every channel is a head of its own,
    /// and each element of its state decays at its own rate.
    pub mamba2: bool,
    /// Channels of the widened signal.
    pub inner: usize,
    /// Floats of state per channel.
    pub state: usize,
    /// Positions the convolution sums, the current one included.
    pub conv_kernel: usize,
    /// Mamba 1: the width the time step is projected down to and back up
    /// from. Mamba 2: the number of heads, each with one time step.
    pub dt_rank: usize,
    /// Groups of heads that share the input and output maps of the state,
    /// B and C. One in Mamba 1.
    pub groups: usize,
    /// The time step, B and C are RMS-normalized, without gains, before
    /// they are used (Falcon Mamba).
    pub dt_b_c_norm: bool,
}

impl Ssm {
    /// Heads, each with one time step per token.
    pub fn heads(&self) -> usize {
        if self.mamba2 {
            self.dt_rank
        } else {
            self.inner
        }
    }

    /// Channels the convolution mixes: the signal, and in Mamba 2 also the
    /// B and C of every group, which go through it with the signal.
    pub fn conv_channels(&self) -> usize {
        if self.mamba2 {
            self.inner + 2 * self.groups * self.state
        } else {
            self.inner
        }
    }

    /// Floats a block keeps between positions: the convolution's inputs at
    /// the last `conv_kernel - 1` positions, then the scan's state.
    pub fn state_floats(&self) -> usize {
        (self.conv_kernel - 1) * self.conv_channels() + self.inner * self.state
    }
}

/// The shape of a gated delta net (Qwen3-Next, Qwen3.5).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DeltaNet {
    /// Heads, each with a matrix of its own.
    pub heads: usize,
    /// Heads of queries and keys. Fewer than `heads` when they are shared.
    pub key_heads: usize,
    /// Heads that share queries and keys lie next to each other
    /// (Qwen3-Next). Otherwise the key heads repeat in order.
    pub grouped: bool,
    /// Width of a key and of a value head.
    pub width: usize,
    /// Positions the convolution sums, the current one included.
    pub conv_kernel: usize,
}

impl DeltaNet {
    /// Width of all heads' values.
    pub fn value_dim(&self) -> usize {
        self.heads * self.width
    }

    /// The query and key head that head `index` reads.
    pub fn key_head(&self, index: usize) -> usize {
        match self.grouped {
            true => index / (self.heads / self.key_heads),
            false => index % self.key_heads,
        }
    }

    /// Channels the convolution mixes: queries, keys and values.
    pub fn conv_channels(&self) -> usize {
        2 * self.key_heads * self.width + self.value_dim()
    }

    /// Floats a block keeps between positions: the convolution's inputs at
    /// the last `conv_kernel - 1` positions, then each head's matrix.
    pub fn state_floats(&self) -> usize {
        (self.conv_kernel - 1) * self.conv_channels() + self.heads * self.width * self.width
    }
}

/// The settings of Inkling 2 (Thinking Machines), which no other
/// architecture shares. `inkling.rs` has the forward pass.
///
/// Inkling has no rotary embeddings. Each query head also makes a short
/// vector, which a learned table turns into a bias for every distance
/// between positions. Queries and keys are capped in length. Short
/// convolutions run over the keys, the values and both block outputs. And
/// the input of each block attends over the outputs of the earlier groups
/// of blocks, instead of reading one residual stream.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Inkling {
    /// Elements of each head's relative-position query.
    pub rel_len: usize,
    /// Distances the bias table of a full-attention layer covers. Longer
    /// ones get no bias. A windowed layer's table covers its window.
    pub rel_extent: usize,
    /// The longest a query or key head may be. Longer ones are scaled down.
    pub qk_clip: f32,
    /// The same cap for the relative-position queries.
    pub rel_clip: f32,
    /// Full-attention queries grow with the log of the position past this,
    /// `1 + alpha * ln(max(1, (position + 1) / floor))`.
    pub log_floor: f32,
    pub log_alpha: f32,
    /// Layers in one group. The first layer of a group starts a new
    /// residual stream, and the earlier one joins those the inputs attend
    /// over.
    pub block: usize,
    /// Positions each short convolution sums, the current one included.
    pub conv_taps: usize,
    /// Rows of the embedding and output matrices, which are padded past the
    /// vocabulary.
    pub n_vocab_padded: usize,
    /// The repeated layers of Inkling 2 Mini. `None` for Inkling 2.
    pub looped: Option<Loop>,
}

/// Layers that run several times over (Inkling 2 Mini). The layers from
/// `start` to `end` run `passes` times. Each pass after the first starts
/// from the same input as the first, and gated messages from the previous
/// pass join its layers' inputs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Loop {
    pub start: usize,
    pub end: usize,
    pub passes: usize,
    /// Width of the gates' low-rank bottleneck.
    pub rank: usize,
}

impl Inkling {
    /// Cache slots: one per layer, and one more per repeated layer for each
    /// pass after the first. Each slot keeps its own keys, values and
    /// convolution inputs.
    pub fn slots(&self, n_layer: usize) -> usize {
        match self.looped {
            Some(lp) => n_layer + (lp.passes - 1) * (lp.end - lp.start),
            None => n_layer,
        }
    }

    /// The layer whose weights cache slot `slot` runs, as llama.cpp numbers
    /// the slots: the layers first, then each later pass's repeats.
    pub fn layer_of_slot(&self, n_layer: usize, slot: usize) -> usize {
        match self.looped {
            Some(lp) if slot >= n_layer => lp.start + (slot - n_layer) % (lp.end - lp.start),
            _ => slot,
        }
    }

    /// Floats of convolution input a slot keeps per position: the key and
    /// value projections, then the attention and feed-forward outputs.
    pub fn conv_channels(&self, n_embd: usize, kv_dim: usize) -> usize {
        2 * kv_dim + 2 * n_embd
    }
}

/// The settings of RWKV blocks.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Rwkv {
    /// Width of one head. Each head keeps a square matrix of this width.
    pub head_size: usize,
    /// The hidden state is halved after every this many blocks (RWKV-6).
    /// Zero for never.
    pub rescale_every: usize,
}

/// The shape of one block.
#[derive(Clone, Debug, PartialEq)]
pub struct LayerSpec {
    pub mixer: Mixer,
    /// A Mamba block beside the mixer, which adds to its output
    /// (Falcon-H1).
    pub beside: Option<Ssm>,
    /// Attention heads. Zero in convolution blocks.
    pub n_head: usize,
    /// Key and value heads. Fewer than `n_head` when query heads share them
    /// (grouped-query attention).
    pub n_head_kv: usize,
    /// Width of one attention head.
    pub head_dim: usize,
    /// Elements at the start of each head that rotate by position. The rest
    /// pass through.
    pub rope_dims: usize,
    /// Rotary frequency base.
    pub rope_base: f32,
    /// Multiplier on every rotary angle. One unless the model was trained
    /// with linear position scaling.
    pub rope_scale: f32,
    /// Divide the rotary frequencies by the model's `rope_freqs.weight`.
    pub rope_factors: bool,
    /// YaRN and the rotary attention factor apply to the layer. They do not
    /// in OLMo 3's windowed layers.
    pub stretched: bool,
    /// Positions the layer looks back, itself included. Zero for all.
    pub window: usize,
    /// The layer whose keys and values this layer reads, when it computes
    /// none of its own.
    pub kv_source: Option<usize>,
    /// Multiplier on attention scores before the softmax.
    pub attention_scale: f32,
    /// Feed-forward gates below this many standard deviations over a row's
    /// mean are dropped (Gemma 3n). Zero for none.
    pub sparsity: f32,
    /// The layer's own feed-forward activation, when its parameters differ
    /// from layer to layer (Apertus). `None` for the model's.
    pub activation: Option<Activation>,
    /// Width of the feed-forward layer. Zero until the weights are bound,
    /// when the file does not state it. In a mixture-of-experts layer it is
    /// the width of the shared expert, or zero when there is none.
    pub n_ff: usize,
    /// Width of each expert in a mixture-of-experts layer, set when the
    /// weights are bound. Zero in other layers.
    pub n_ff_expert: usize,
}

impl LayerSpec {
    /// An attention block that rotates whole heads, at the usual base.
    pub(super) fn plain(n_head: usize, n_head_kv: usize, head_dim: usize) -> LayerSpec {
        LayerSpec {
            mixer: Mixer::Attention,
            beside: None,
            n_head,
            n_head_kv,
            head_dim,
            rope_dims: head_dim,
            rope_base: 10000.0,
            rope_scale: 1.0,
            rope_factors: true,
            stretched: true,
            window: 0,
            kv_source: None,
            attention_scale: 1.0 / (head_dim as f32).sqrt(),
            sparsity: 0.0,
            activation: None,
            n_ff: 0,
            n_ff_expert: 0,
        }
    }

    /// Width of the query projection: all heads side by side.
    pub fn q_dim(&self) -> usize {
        self.n_head * self.head_dim
    }

    /// Width of the key and value projections.
    pub fn kv_dim(&self) -> usize {
        self.n_head_kv * self.head_dim
    }

    /// True when the layer computes and stores keys and values.
    pub fn owns_kv(&self) -> bool {
        self.mixer == Mixer::Attention && self.kv_source.is_none()
    }
}

/// Everything the forward pass needs to know about a model's shape.
#[derive(Clone, Debug)]
pub struct Config {
    /// The architecture name from the file.
    pub arch: String,
    /// The model's display name, when the file has one.
    pub name: String,
    /// Tokens in the vocabulary.
    pub n_vocab: usize,
    /// The context length the model was trained with.
    pub n_ctx_train: usize,
    /// Width of the hidden state.
    pub n_embd: usize,
    /// Number of blocks.
    pub n_layer: usize,
    /// The shape of each block.
    pub layers: Vec<LayerSpec>,
    /// Epsilon inside every RMS normalization.
    pub norm_eps: f32,
    /// How rotary embeddings pair up elements.
    pub rope: Rope,
    /// The feed-forward activation.
    pub activation: Activation,
    /// Multiplier on token embeddings.
    pub embedding_scale: f32,
    /// Token embeddings are normalized before the first block, which then
    /// may have no norm before its attention (ModernBERT).
    pub embedding_norm: bool,
    /// Soft cap applied to the output logits. Zero for none.
    pub logit_softcap: f32,
    /// Value vectors are RMS-normalized, without a learned gain, before
    /// they are stored. Gemma 4 does this.
    pub value_norm: bool,
    /// Width of the short convolution, in positions. Zero when the model has
    /// no convolution blocks.
    pub conv_kernel: usize,
    /// Width of each layer's slice of the per-layer token embeddings. Zero
    /// for models without them. Gemma 4 has them.
    pub per_layer_embd: usize,
    /// Multiplier on each block's output before it joins the hidden state
    /// (Granite). One for none.
    pub residual_scale: f32,
    /// The logits are divided by this (Granite). One for none.
    pub logit_scale: f32,
    /// Soft cap on attention scores, `cap * tanh(score / cap)` (Gemma 2).
    /// Zero for none.
    pub attention_softcap: f32,
    /// Multiplier on rotated queries and keys, which LongRoPE models such as
    /// Phi-3 use to keep attention sharp at long context. One for none.
    pub rope_attn_factor: f32,
    /// The context length a LongRoPE model was trained with before its
    /// context was extended. Longer sessions use its long rotary divisors.
    /// Zero for models without them.
    pub long_context_after: usize,
    /// YaRN's settings, for models that stretch their positions that way.
    pub yarn: Option<Yarn>,
    /// LayerNorm, where most models use RMS norm (Phi-2).
    pub layer_norm: bool,
    /// Norms have learned gains. OLMo 1's have none.
    pub learned_gains: bool,
    /// Blocks normalize what their halves read. OLMo 2 and EXAONE 4 only
    /// normalize what they put out.
    pub pre_norms: bool,
    /// The tensors of the norms before attention and before the feed-forward
    /// network, which some models name after their place.
    pub attn_norm: &'static str,
    pub ffn_norm: &'static str,
    /// Query and key norms come after rotation (Hunyuan).
    pub norm_after_rotation: bool,
    /// Queries, keys and values are clamped to this (OLMo 1). Zero for
    /// unclamped.
    pub clamp_qkv: f32,
    /// Queries grow with the position, for models trained that way. In
    /// Llama 4 only those of the layers without rotation do.
    pub temperature: Option<Temperature>,
    /// Windowed layers see the part of the context that is as long as their
    /// window and that the position falls in, not the last positions
    /// (Llama 4).
    pub chunked: bool,
    /// Queries and keys of rotated layers are normalized, without learned
    /// gains, after their rotation (Llama 4 Scout).
    pub unit_qk: bool,
    /// The model carries several residual streams (Gemma 3n). See
    /// `forward/altup.rs`.
    pub altup: bool,
    /// A learned vector per position joins the embeddings (GPT-2).
    pub learned_positions: bool,
    /// Tokens only attend to earlier ones. Not so in some embedding models,
    /// which read their whole input at once.
    pub causal: bool,
    /// How an embedding or reranking model pools its output.
    pub pooling: Option<Pooling>,
    /// Attention and the feed-forward network run side by side, and both add
    /// to the hidden state (Phi-2). The network reads what attention reads,
    /// or the hidden state behind a norm of its own (GPT-NeoX).
    pub parallel: bool,
    /// The feed-forward network is `down(act(up(x)))`, without a gate
    /// (Phi-2). So are the experts (Nemotron 3).
    pub ungated: bool,
    /// Every block is one half of a usual one: a mixer alone or a
    /// feed-forward network alone (Nemotron-H).
    pub halves: bool,
    /// The expert settings, for models with mixture-of-experts layers.
    pub routing: Option<Routing>,
    /// The settings of RWKV blocks, for RWKV models.
    pub rwkv: Option<Rwkv>,
    /// The latent attention shape, for models whose attention layers use
    /// it (DeepSeek V2 and V3).
    pub mla: Option<Mla>,
    /// Inkling 2's settings, for Inkling models.
    pub inkling: Option<Inkling>,
}

impl Config {
    /// A model that differs in nothing from what most of them have.
    pub(super) fn plain(
        file: &Gguf,
        arch: &str,
        n_vocab: usize,
        n_ctx_train: usize,
        n_embd: usize,
        layers: Vec<LayerSpec>,
    ) -> Config {
        Config {
            arch: arch.to_string(),
            name: file.get_str("general.name").unwrap_or("").to_string(),
            n_vocab,
            n_ctx_train,
            n_embd,
            n_layer: layers.len(),
            layers,
            norm_eps: 1e-5,
            rope: Rope::Halves,
            activation: Activation::Silu,
            embedding_scale: 1.0,
            logit_softcap: 0.0,
            value_norm: false,
            conv_kernel: 0,
            per_layer_embd: 0,
            residual_scale: 1.0,
            logit_scale: 1.0,
            attention_softcap: 0.0,
            rope_attn_factor: 1.0,
            long_context_after: 0,
            yarn: None,
            layer_norm: false,
            learned_gains: true,
            pre_norms: true,
            attn_norm: "attn_norm",
            ffn_norm: "ffn_norm",
            norm_after_rotation: false,
            clamp_qkv: 0.0,
            temperature: None,
            chunked: false,
            unit_qk: false,
            altup: false,
            learned_positions: false,
            embedding_norm: false,
            causal: true,
            pooling: None,
            parallel: false,
            ungated: false,
            halves: false,
            routing: None,
            rwkv: None,
            mla: None,
            inkling: None,
        }
    }

    /// Reads the configuration of a model file. `n_vocab` comes from the
    /// tokenizer, which is loaded first.
    pub fn from_gguf(file: &Gguf, n_vocab: usize) -> Result<Config> {
        let arch = file
            .get_str("general.architecture")
            .ok_or_else(|| Error::format("the file does not name its architecture"))?
            .to_string();
        if !ARCHITECTURES.contains(&arch.as_str()) {
            return Err(Error::unsupported(format!(
                "model architecture '{arch}' (supported: {})",
                ARCHITECTURES.join(", ")
            )));
        }
        let meta = Meta { file, arch: &arch };

        let n_ctx_train = meta.required("context_length")?;
        let n_embd = meta.required("embedding_length")?;
        // A file with multi-token prediction counts its extra blocks as
        // layers. They come last, and this engine does not run them.
        let n_layer = meta
            .required("block_count")?
            .checked_sub(meta.usize("nextn_predict_layers").unwrap_or(0))
            .filter(|&layers| layers > 0)
            .ok_or_else(|| Error::format("more prediction blocks than blocks"))?;
        // Guard the sizes that later multiply into buffer lengths.
        for (what, value) in [("layers", n_layer), ("embedding width", n_embd)] {
            if value > 1 << 20 {
                return Err(Error::format(format!(
                    "implausible number of {what}: {value}"
                )));
            }
        }
        let mut n_head = meta.per_layer("attention.head_count", n_layer)?;
        // RWKV files give the width of a head and a head count of zero.
        let rwkv_head_size = meta.usize("wkv.head_size").unwrap_or(0);
        if rwkv_head_size > 0 && n_head.iter().all(|&heads| heads == 0) {
            n_head = vec![n_embd / rwkv_head_size; n_layer];
        }
        let n_head_kv = meta
            .per_layer("attention.head_count_kv", n_layer)
            .unwrap_or_else(|_| n_head.clone());
        let n_ff = meta
            .per_layer("feed_forward_length", n_layer)
            .unwrap_or_else(|_| vec![0; n_layer]);
        // Mamba models have no attention, and some hybrids none in some
        // blocks, which their files say with zero heads.
        let some_free = matches!(
            arch.as_str(),
            "mamba" | "mamba2" | "nemotron_h" | "nemotron_h_moe" | "jamba"
        );
        if n_head
            .iter()
            .any(|&heads| (heads == 0 && !some_free) || heads > 1 << 16)
        {
            return Err(Error::format(format!(
                "missing or invalid metadata: {arch}.attention.head_count"
            )));
        }
        let routing = meta.routing()?;

        // Head widths: one for full attention, and maybe another for the
        // sliding-window layers.
        let head_dim = meta
            .usize("attention.key_length")
            .filter(|&width| width > 0)
            .unwrap_or_else(|| n_embd / n_head.iter().copied().max().unwrap_or(0).max(1));
        let head_dim_local = meta.usize("attention.key_length_swa").unwrap_or(head_dim);
        for (key, width) in [
            ("attention.value_length", head_dim),
            ("attention.value_length_swa", head_dim_local),
        ] {
            // Latent attention has values of their own width, see `Mla`.
            let latent = matches!(arch.as_str(), "deepseek2" | "mistral4");
            if !latent && meta.usize(key).is_some_and(|value| value != width) {
                return Err(Error::unsupported(
                    "attention with different key and value widths",
                ));
            }
        }
        let rope_dims = meta.usize("rope.dimension_count").unwrap_or(head_dim);
        let rope_dims_local = meta
            .usize("rope.dimension_count_swa")
            .unwrap_or(head_dim_local.min(rope_dims));
        let rope_base = meta.f32("rope.freq_base").unwrap_or(10000.0);
        // The windowed layers of these rotate like their others, unless the
        // file says otherwise. Elsewhere they default to a base of 10000.
        let default_local_base = match arch.as_str() {
            "gemma2" | "gpt-oss" | "olmo2" | "exaone4" | "cohere2" | "mellum" | "llama4"
            | "afmoe" | "spark2_5" => rope_base,
            _ => 10000.0,
        };
        let rope_base_local = meta.f32("rope.freq_base_swa").unwrap_or(default_local_base);
        let rope_scale = meta.rope_scale()?;
        let window = meta.usize("attention.sliding_window").unwrap_or(0);

        let layers = (0..n_layer)
            .map(|layer| LayerSpec {
                rope_dims,
                rope_base,
                rope_scale,
                n_ff: n_ff[layer],
                ..LayerSpec::plain(n_head[layer], n_head_kv[layer], head_dim)
            })
            .collect();
        let mut config = Config {
            norm_eps: meta.f32("attention.layer_norm_rms_epsilon").unwrap_or(1e-5),
            rope_attn_factor: meta.f32("rope.scaling.attn_factor").unwrap_or(1.0),
            long_context_after: meta
                .usize("rope.scaling.original_context_length")
                .unwrap_or(n_ctx_train),
            yarn: meta.yarn(n_ctx_train),
            routing,
            causal: meta.bool("attention.causal").unwrap_or(true),
            pooling: Pooling::of(file, &arch)?,
            ..Config::plain(file, &arch, n_vocab, n_ctx_train, n_embd, layers)
        };
        let settings = Settings {
            meta,
            window,
            rope_scale,
            local_head_dim: head_dim_local,
            local_rope_dims: rope_dims_local,
            local_rope_base: rope_base_local,
            rwkv_head_size,
        };
        arch::apply(&mut config, &settings)?;
        config.check()?;
        Ok(config)
    }

    /// Checks the shapes that the forward pass relies on.
    fn check(&self) -> Result<()> {
        for (index, layer) in self.layers.iter().enumerate() {
            if layer.mixer != Mixer::Attention {
                continue;
            }
            if layer.head_dim == 0 || layer.head_dim % 2 != 0 || layer.head_dim > 1 << 14 {
                return Err(Error::format(format!(
                    "layer {index}: attention head width {} must be even and non-zero",
                    layer.head_dim
                )));
            }
            if layer.n_head_kv == 0 || layer.n_head % layer.n_head_kv != 0 {
                return Err(Error::format(format!(
                    "layer {index}: {} heads cannot share {} key/value heads",
                    layer.n_head, layer.n_head_kv
                )));
            }
            if layer.rope_dims > layer.head_dim || layer.rope_dims % 2 != 0 {
                return Err(Error::format(format!(
                    "layer {index}: {} rotary elements do not fit a head of {}",
                    layer.rope_dims, layer.head_dim
                )));
            }
            if let Some(source) = layer.kv_source {
                let owner = &self.layers[source];
                let same = owner.owns_kv()
                    && owner.n_head_kv == layer.n_head_kv
                    && owner.head_dim == layer.head_dim;
                if source >= index || !same {
                    return Err(Error::format(format!(
                        "layer {index} cannot read the keys and values of layer {source}"
                    )));
                }
            }
        }
        if let Some(routing) = &self.routing {
            if routing.used == 0 || routing.used > routing.count || routing.count > 1 << 16 {
                return Err(Error::format(format!(
                    "{} of {} experts per token",
                    routing.used, routing.count
                )));
            }
            // The chosen groups must hold enough experts to choose from.
            let groups = routing.groups;
            if groups > 1
                && (routing.count % groups != 0
                    || routing.groups_used == 0
                    || routing.groups_used > groups
                    || routing.used > routing.groups_used * (routing.count / groups))
            {
                return Err(Error::format(format!(
                    "{} experts in {groups} groups, {} of them used, cannot give {} experts",
                    routing.count, routing.groups_used, routing.used
                )));
            }
        }
        if self.conv_kernel == 1 || self.conv_kernel > 64 {
            return Err(Error::format(format!(
                "a short convolution of {} positions",
                self.conv_kernel
            )));
        }
        Ok(())
    }

    /// The widest of each per-layer size, for sizing buffers.
    pub fn max_q_dim(&self) -> usize {
        self.layers.iter().map(LayerSpec::q_dim).max().unwrap_or(0)
    }

    pub fn max_kv_dim(&self) -> usize {
        self.layers.iter().map(LayerSpec::kv_dim).max().unwrap_or(0)
    }

    pub fn max_n_ff(&self) -> usize {
        self.layers
            .iter()
            .map(|layer| layer.n_ff)
            .max()
            .unwrap_or(0)
    }

    pub fn max_head_dim(&self) -> usize {
        self.layers
            .iter()
            .map(|layer| layer.head_dim)
            .max()
            .unwrap_or(0)
    }

    /// The first attention block, which stands for the model in summaries.
    pub fn attention(&self) -> Option<&LayerSpec> {
        self.layers
            .iter()
            .find(|layer| layer.mixer == Mixer::Attention)
    }

    /// Number of blocks of each mixer: attention, then convolution.
    pub fn mixers(&self) -> (usize, usize) {
        let count = |mixer: Mixer| {
            self.layers
                .iter()
                .filter(|layer| layer.mixer == mixer)
                .count()
        };
        (count(Mixer::Attention), count(Mixer::ShortConv))
    }
}

#[cfg(test)]
mod tests;
