//! A model's hyperparameters, read from GGUF metadata.
//!
//! Every supported architecture is a decoder-only stack of blocks. Each
//! block first mixes information across positions, with attention or with a
//! short convolution, and then runs a feed-forward network. This file turns
//! the architecture name and its metadata into a few model-wide switches and
//! one [`LayerSpec`] per block, so the forward pass has no per-architecture
//! code. The rules of each architecture are in `config/arch.rs`.

mod arch;
mod blocks;
mod draft;
mod engram;
mod hyper;
mod indexer;
mod meta;

use std::ops::Range;

use crate::error::{Error, Result};
use crate::gguf::{Gguf, TensorInfo};

use super::embed::Pooling;

use arch::Settings;
pub(crate) use arch::own_names;
pub use arch::{ARCHITECTURES, MAX_RUNS};
pub use blocks::{BlockRows, Candidates, Compress, POOL_FLOATS, RowSlot};
pub use draft::{Chain, Draft, DraftKind, Head, Lattice, Reach, Selector};
pub use engram::{Engram, EngramLayer};
pub use hyper::{Hyper, MAX_STREAMS, Merge, Mixing};
pub use indexer::{Index, Indexer};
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
    /// GELU's quick form, `x * sigmoid(1.702 * x)`, of CLIP's encoders of images.
    GeluQuick,
    /// OpenAI's SwiGLU (gpt-oss): the gate is capped at 7 and goes through
    /// `x * sigmoid(1.702 * x)`, and the up projection is clamped to
    /// `[-7, 7]` and has one added.
    SwigluOai,
    /// SiLU of a gate that is capped at `gate`, times the up projection
    /// clamped to `up` both ways (DeepSeek V4, Ling 3, Step 3.5). See
    /// `Activation::silu_clamped`.
    SiluClamped {
        gate: f32,
        up: f32,
    },
    /// Inkling's SiTU: `beta * tanh(gate / beta) * sigmoid(gate)`, times
    /// the up projection soft-capped the same way at `linear`. A `linear`
    /// of zero leaves the up projection as it is.
    Situ {
        beta: f32,
        linear: f32,
    },
    /// The positive part (SmallThinker, T5).
    Relu,
    /// The square of the positive part.
    ReluSquared,
    /// The same of what a soft cap leaves, `cap * tanh(x / cap)`
    /// (NemoChonk).
    ReluSquaredCapped(f32),
    /// Apertus's xIELU: a quadratic above zero and an integrated exponential
    /// below, with learned parameters.
    Xielu {
        alpha_n: f32,
        alpha_p: f32,
        beta: f32,
        eps: f32,
    },
}

impl Activation {
    /// SwiGLU that a limit keeps from growing large. The up projection is
    /// clamped to the limit, and the gate is capped at it, before its SiLU or
    /// `after` it. `None` for a limit that is not above a millionth, which is
    /// none.
    ///
    /// SiLU grows where it is positive, so capping what it puts out is the
    /// same as capping what it reads, at the point where it reaches the
    /// limit. That point is found here, by halving.
    pub(super) fn silu_clamped(limit: f32, after: bool) -> Option<Activation> {
        if !(limit > 1e-6 && limit.is_finite()) {
            return None;
        }
        let silu = |x: f64| x / (1.0 + (-x).exp());
        let (mut low, mut high) = (0.0, limit as f64 + 1.0);
        for _ in 0..100 {
            let middle = (low + high) / 2.0;
            match silu(middle) < limit as f64 {
                true => low = middle,
                false => high = middle,
            }
        }
        Some(Activation::SiluClamped {
            gate: if after { high as f32 } else { limit },
            up: limit,
        })
    }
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
    /// The scale is an exponent instead, and the factor changes with every
    /// position (Beam): `(1 + (position + offset) / floor) ^ scale`.
    pub power: bool,
    /// Only layers without rotation scale their queries (Llama 4, Beam).
    pub unrotated: bool,
}

impl Temperature {
    /// The factor on the query at `position`.
    pub fn at(&self, position: usize) -> f32 {
        if self.power {
            let steps = (position as f64 + self.offset as f64) / self.floor as f64;
            return (steps.ln_1p() * self.scale as f64).exp() as f32;
        }
        let steps = ((position as f32 + self.offset) / self.floor).floor();
        ((steps as f64 + 1.0).ln() * self.scale as f64 + 1.0) as f32
    }
}

/// The tokens that an output matrix has rows for. The others of a vocabulary
/// are only read, and never an answer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Scored {
    All,
    /// As many as the matrix has rows, from the first one on (Moshi).
    First,
    /// As many, up to the last one (Qwen3-TTS).
    Last,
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
    /// The square root of each score's softplus (DeepSeek V4).
    SqrtSoftplus,
}

/// How the mixture-of-experts layers pick and weigh their experts.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Routing {
    /// Experts in each mixture layer, or in the one with the most.
    pub count: usize,
    /// Experts each token goes through, or the most in any layer. See
    /// [`LayerSpec::experts_used`].
    pub used: usize,
    pub gating: Gating,
    /// Divide the chosen experts' weights by their sum.
    pub normalize: bool,
    /// Added to that sum. Zero where a small number is the least that the
    /// sum may be instead.
    pub sum_eps: f32,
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
    /// Experts are chosen by the router's scores, with the choice bias, and
    /// not by the weights made of them (Kolibri, GroveMoE).
    pub by_scores: bool,
    /// The router reads the block's input as it was before attention
    /// (SmallThinker).
    pub early: bool,
    /// What the router reads is RMS-normalized once more, without gains
    /// (ZONOS3).
    pub normed: bool,
    /// Multiplier on the sum of the chosen experts and the network that
    /// every token goes through, where a layer has one (Cohere 2 MoE, Grok
    /// 2). One for none.
    pub shared_scale: f32,
    /// The second mixture of GroveMoE.
    pub chunks: Option<Chunks>,
}

impl Routing {
    /// Experts whose weights are as they come, without anything more to it.
    pub(super) fn plain(count: usize, used: usize, gating: Gating) -> Routing {
        Routing {
            count,
            used,
            gating,
            normalize: false,
            sum_eps: 0.0,
            scale: 1.0,
            weigh_inputs: false,
            groups: 0,
            groups_used: 0,
            by_scores: false,
            early: false,
            normed: false,
            shared_scale: 1.0,
            chunks: None,
        }
    }
}

/// GroveMoE's chunk experts, a second mixture beside the first one, which
/// reads the same. `size` experts next to each other share one chunk expert,
/// and a token goes through those of its experts, with their weights.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Chunks {
    pub size: usize,
    /// Multiplier on their output.
    pub scale: f32,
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
    /// How much of the kept frequencies the ramp blends in. One for all.
    pub share: f32,
    /// Multiplier on rotated values, before the part each layer's scaling
    /// adds. One for most models: see `RopeTables::new`.
    pub attn_factor: f32,
}

/// The shape of multi-head latent attention (DeepSeek V2 and V3).
///
/// Each position stores one small latent vector and one key that every head
/// shares. A head's own key and value are projections of that latent. The
/// engine never computes them: it moves each query into the latent space
/// instead (see `forward/mla.rs`). So the cache holds `kv_rank +
/// shared_dims` floats per position and layer, which is that layer's
/// `head_dim`, and the layer has one key/value head.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Mla {
    /// Width of the latent vector.
    pub kv_rank: usize,
    /// Elements at the start of each query and key head that come from the
    /// latent, and never rotate.
    pub nope_dims: usize,
    /// Elements after them, whose key all heads share. They rotate, unless
    /// the layer's `rope_dims` is zero (Kimi Linear).
    pub shared_dims: usize,
    /// Width of each value head.
    pub value_dims: usize,
}

impl Mla {
    /// Width of a query or key head.
    pub fn key_dims(&self) -> usize {
        self.nope_dims + self.shared_dims
    }
}

/// What the norms of queries and keys are, in models that have them.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum QkNorms {
    /// RMS norms, of those the file has gains for.
    Rms,
    /// RMS norms of both, and the one the file has no gains for has none
    /// (Domyn-Edge, Talkie, Limite).
    RmsOfBoth,
    /// RMS norms of each head, whose gains are its own and lie one head after
    /// another in the file (K2 Horizon).
    RmsOfHeads,
    /// RMS norms of each half of a head (SenseNova U1).
    RmsOfHalves,
    /// LayerNorms with this epsilon.
    Layer(f32),
}

/// How a block mixes information across positions.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Mixer {
    /// Attention over earlier positions, with a key/value cache.
    Attention,
    /// A linear map in the place of attention, which mixes nothing (DeciLM).
    Linear,
    /// A short causal convolution over the last few positions, gated, as in
    /// Liquid AI's LFM models. It keeps a small state instead of a cache.
    ShortConv,
    /// A Mamba block: a short convolution, then a scan that folds every
    /// position into a recurrent state of fixed size (see `forward/mamba.rs`).
    Mamba(Ssm),
    /// A delta net: linear attention through a matrix per head that every
    /// token decays and corrects (see `forward/delta.rs`).
    DeltaNet(DeltaNet),
    /// Lightning attention: the same with a fixed decay and no correction
    /// (see `forward/lightning.rs`).
    Lightning(Lightning),
    /// Nothing: the block is its feed-forward network alone (Nemotron-H).
    None,
    /// RWKV-6's time mixing ("Finch"): a recurrent state per head that
    /// every token decays and adds to. See `rwkv.rs`.
    Rwkv6,
    /// RWKV-7's time mixing ("Goose"), which also removes from the state
    /// what a token replaces.
    Rwkv7,
}

/// What runs beside the attention of a block and reads the same.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Beside {
    /// A Mamba block. The outputs are added (Falcon-H1).
    Mamba(Ssm),
    /// A short convolution. The output is a blend of both, with a share for
    /// each channel (Quark).
    ShortConv,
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
    /// Heads of a PLaMo 2 block. It makes the time step, B and C as Mamba 1
    /// does, and the state of a head decays by one rate per token as in Mamba
    /// 2. Zero in other blocks.
    pub plamo_heads: usize,
}

impl Ssm {
    /// Heads, each with one time step per token.
    pub fn heads(&self) -> usize {
        match (self.mamba2, self.plamo_heads) {
            (true, _) => self.dt_rank,
            (false, 0) => self.inner,
            (false, heads) => heads,
        }
    }

    /// Whether a head's state decays by one rate per token.
    pub fn decays_by_head(&self) -> bool {
        self.mamba2 || self.plamo_heads > 0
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

/// The shape of a delta net: a gated one (Qwen3-Next, Qwen3.5), Kimi's delta
/// attention (Kimi Linear, Ling 3), or delta products (NemoChonk).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DeltaNet {
    /// Heads, each with a matrix of its own.
    pub heads: usize,
    /// Heads of queries and keys. Fewer than `heads` when they are shared.
    pub key_heads: usize,
    /// Heads that share queries and keys lie next to each other
    /// (Qwen3-Next). Otherwise the key heads repeat in order.
    pub grouped: bool,
    /// Width of a query and of a key head.
    pub width: usize,
    /// Width of a value head. It is the same in all but NemoChonk.
    pub value_width: usize,
    /// Positions the convolution sums, the current one included.
    pub conv_kernel: usize,
    /// The narrow side of maps that come as two (Kimi's).
    pub rank: usize,
    /// Added to the squared length of queries and keys when they are scaled
    /// to unit length.
    pub unit_eps: f32,
    /// A sigmoid gates the output (Kimi's, Qwen 4 Exp), not a SiLU.
    pub sigmoid: bool,
    pub kind: DeltaKind,
}

/// What sets the delta nets of two families apart.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum DeltaKind {
    /// Qwen's. A token decays a head's whole matrix by one factor,
    /// `exp(rate * softplus(x))`.
    Gated,
    /// Kimi's delta attention. Every element of the keys decays by a factor
    /// of its own.
    Kimi { decay: Decay },
    /// Gated delta products (NemoChonk). A token decays a head's matrix as in
    /// [`Gated`](DeltaKind::Gated) and then corrects it `updates` times, each
    /// with a key, a value and a beta of its own. The exponent of a decay is
    /// at least `floor`. The gate comes before the norm of the output, which
    /// has gains for every head.
    Products { updates: usize, floor: f32 },
}

/// What Kimi's delta attention makes a factor of. The rate of `Softplus` is
/// below zero, and the others are above.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Decay {
    /// `exp(rate * softplus(x))`.
    Softplus,
    /// `exp(-softplus(rate * x))` (Raon 1).
    Inside,
    /// `exp(bound * sigmoid(rate * x))`, which a bound below zero keeps above
    /// `exp(bound)` (Ling 3, Kimi K3).
    Bounded(f32),
}

impl DeltaNet {
    /// Width of all heads' values.
    pub fn value_dim(&self) -> usize {
        self.heads * self.value_width
    }

    /// How often a token corrects a head's matrix.
    pub fn updates(&self) -> usize {
        match self.kind {
            DeltaKind::Products { updates, .. } => updates,
            DeltaKind::Gated | DeltaKind::Kimi { .. } => 1,
        }
    }

    /// Gates that a token corrects the matrices of all heads by.
    pub fn betas(&self) -> usize {
        self.heads * self.updates()
    }

    /// Floats of a head's matrix, which has a row for each element of a value.
    pub fn matrix(&self) -> usize {
        self.value_width * self.width
    }

    /// Factors a token decays the matrices of all heads by.
    pub fn decays(&self) -> usize {
        match self.kind {
            DeltaKind::Gated | DeltaKind::Products { .. } => self.heads,
            DeltaKind::Kimi { .. } => self.heads * self.width,
        }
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
        let updates = self.updates();
        (1 + updates) * self.key_heads * self.width + updates * self.value_dim()
    }

    /// Floats a block keeps between positions: the convolution's inputs at
    /// the last `conv_kernel - 1` positions, then each head's matrix.
    pub fn state_floats(&self) -> usize {
        (self.conv_kernel - 1) * self.conv_channels() + self.heads * self.matrix()
    }
}

/// The shape of lightning attention (MiniMax-01).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Lightning {
    pub heads: usize,
    /// Width of a query, key and value head. Each head keeps a square matrix
    /// of this width.
    pub width: usize,
}

impl Lightning {
    /// Floats a block keeps between positions.
    pub fn state_floats(&self) -> usize {
        self.heads * self.width * self.width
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

/// The settings of Metis 16, which no other architecture shares. `metis.rs`
/// binds its weights, and `forward/metis.rs` has the forward pass.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Metis {
    /// Residual streams of a token.
    pub streams: usize,
    /// Width of the keys and the values in the memory across depth.
    pub memory: usize,
    /// Width of what routers read beside the experts' input.
    pub route: usize,
    /// Width of the space that the experts work in.
    pub latent: usize,
    /// Rank of the map beside an attention block's projection.
    pub rank: usize,
    /// The largest logit, both ways, of going on after a pass.
    pub limit: f32,
    /// The epsilon of the norms in Mamba blocks. Zero for the model's.
    pub ssm_norm_eps: f32,
}

/// Adapters that are part of a model and that control tokens switch on
/// (Granite Switch). See `forward/switch.rs`.
#[derive(Clone, Debug, PartialEq)]
pub struct Switch {
    /// The control tokens in order, each with the number of its adapter, from
    /// one, and the token whose embedding takes the place of its own.
    pub tokens: Vec<(u32, usize, u32)>,
    /// How many adapters there are.
    pub adapters: usize,
    pub rank: usize,
    /// How far a control token's score is above zero, and any other's below.
    pub gain: f32,
}

impl Switch {
    /// The adapter of a control token, and the token embedded in its place.
    pub fn find(&self, token: u32) -> Option<(usize, u32)> {
        let (first, last) = (self.tokens.first()?, self.tokens.last()?);
        if token < first.0 || token > last.0 {
            return None;
        }
        let at = self.tokens.binary_search_by_key(&token, |entry| entry.0);
        at.ok().map(|at| (self.tokens[at].1, self.tokens[at].2))
    }
}

/// Blocks that run several times over, with a cache of their own each time.
///
/// Every run counts as a layer of the model, and the runs of a block share
/// its weights (see [`Config::block_of`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Passes {
    /// The model's blocks run one pass after another (Nanbeige).
    Repeated {
        blocks: usize,
        /// The hidden state goes through the output norm between passes.
        norm: bool,
    },
    /// Two stacks of blocks take turns on two states (HRM-Text). The low
    /// stack runs `cycles` times for every time the high one does. Each
    /// reads the sum of both states and replaces its own.
    Hierarchy {
        /// Blocks of one stack. The low stack's come first in the file.
        blocks: usize,
        cycles: usize,
    },
}

impl Passes {
    /// Blocks of one pass.
    fn blocks(&self) -> usize {
        match *self {
            Passes::Repeated { blocks, .. } | Passes::Hierarchy { blocks, .. } => blocks,
        }
    }

    /// The block of the file that layer `index` runs.
    pub fn block_of(&self, index: usize) -> usize {
        let block = index % self.blocks();
        match self.is_high(index) {
            true => self.blocks() + block,
            false => block,
        }
    }

    /// Whether layer `index` is the last one of a pass.
    pub fn ends_at(&self, index: usize) -> bool {
        (index + 1) % self.blocks() == 0
    }

    /// Whether layer `index` is one of a high stack.
    pub fn is_high(&self, index: usize) -> bool {
        match *self {
            Passes::Repeated { .. } => false,
            Passes::Hierarchy { blocks, cycles } => index / blocks % (cycles + 1) == cycles,
        }
    }
}

/// What sets a decoder apart that attends to what an encoder made, beside
/// what it wrote itself. See `cross.rs`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Cross {
    /// The token that the decoder starts with.
    pub start: u32,
    /// Whose rows it attends to.
    pub source: CrossSource,
}

/// What the decoder of a model with two stacks attends to.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CrossSource {
    /// What the encoder in the model's file makes of the prompt (T5).
    Prompt {
        /// Ranges of distances that have a bias of their own.
        buckets: usize,
    },
    /// The rows that the encoder in a file of its own makes of a sound
    /// (Cohere Transcribe).
    Media,
}

/// How a diffusion model fills in an answer. See `diffuse.rs`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Diffusion {
    /// The token in the place of one that is still to be filled in.
    pub mask: Option<u32>,
    /// What scores a token comes out at the one before it, as in the models
    /// these were made from.
    pub shifted: bool,
    /// The answer is filled in block by block.
    pub blocks: bool,
}

/// The families of decision models. Each was trained on prompts of its own,
/// and its answers are read in a place of its own. A file names its family in
/// `<architecture>.decision.type`. What sets them apart in the prompt and the
/// answer is in `decide/family.rs`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DecisionFamily {
    /// Its head compares the options of all questions of a request with
    /// their questions.
    Clef,
    /// vLLM's Decision 2. Its head compares the options of one question with
    /// the question.
    Decision2,
    /// These answer with the logits of a code for each option, such as `A`.
    OpenJev,
    Lev,
    Nimble,
    PplxDecider,
    H2oLightning,
    /// This one writes text too.
    GraniteSwitch,
    /// The same, read both ways: every token of the prompt sees the others.
    VllmD3,
    /// Read both ways too, and its answer is at a mask token.
    Nemotron,
    /// Liquid AI's D1. A code may have several tokens.
    Lfm2D1,
    /// D1 on LFM3, which reads up to 16 questions after one state, both ways.
    Lfm3D1,
    Lfm3D1Omni,
    /// It compares what comes out at the end of each option with what comes
    /// out at the end of the prompt.
    Kev,
    /// Two more blocks score each option at a mark of its own.
    Laya,
    Lfm2D1Omni,
    /// It tells whether a text says what an image shows.
    MiniCpmOcrJev,
}

impl DecisionFamily {
    /// Every family, by the name that files have for it.
    const NAMES: [(&'static str, DecisionFamily); 17] = [
        ("clef", DecisionFamily::Clef),
        ("vllm-decision2", DecisionFamily::Decision2),
        ("openjev", DecisionFamily::OpenJev),
        ("lev", DecisionFamily::Lev),
        ("nimble", DecisionFamily::Nimble),
        ("pplx-decider", DecisionFamily::PplxDecider),
        ("h2o-lightning", DecisionFamily::H2oLightning),
        ("granite-switch", DecisionFamily::GraniteSwitch),
        ("vllm-d3", DecisionFamily::VllmD3),
        ("nvidia-nemotron-decision", DecisionFamily::Nemotron),
        ("lfm2-d1", DecisionFamily::Lfm2D1),
        ("lfm3-d1", DecisionFamily::Lfm3D1),
        ("lfm3-d1-omni", DecisionFamily::Lfm3D1Omni),
        ("kev", DecisionFamily::Kev),
        ("laya", DecisionFamily::Laya),
        ("lfm2-d1-omni", DecisionFamily::Lfm2D1Omni),
        ("openbmb-minicpm-ocr-jev", DecisionFamily::MiniCpmOcrJev),
    ];

    /// The family that a file calls `name`.
    pub fn from_name(name: &str) -> Option<DecisionFamily> {
        let found = DecisionFamily::NAMES
            .iter()
            .find(|(known, _)| *known == name);
        found.map(|&(_, family)| family)
    }

    /// What files call it.
    pub fn name(self) -> &'static str {
        let found = DecisionFamily::NAMES
            .iter()
            .find(|(_, known)| *known == self);
        found.map_or("", |&(name, _)| name)
    }

    /// Whether its models write text as well.
    pub fn writes(self) -> bool {
        self == DecisionFamily::GraniteSwitch
    }

    /// Whether its head has blocks, which a file counts as the last ones of
    /// the model.
    pub fn adds_blocks(self) -> bool {
        matches!(self, DecisionFamily::Laya | DecisionFamily::Lfm2D1Omni)
    }
}

/// The settings of a decision model. See `decide.rs`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Decision {
    pub family: DecisionFamily,
    /// What the norms of its head add to the variance.
    pub eps: f32,
    /// The attention heads of its head, if that has any.
    pub heads: usize,
    /// The blocks of its head, and those that come before them in Clef's.
    pub blocks: usize,
    pub routing: usize,
}

/// The settings of RWKV blocks.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Rwkv {
    /// Width of one head. Each head keeps a square matrix of this width.
    pub head_size: usize,
    /// The hidden state is halved after every this many blocks (RWKV-6).
    /// Zero for never.
    pub rescale_every: usize,
    /// The blocks are Qwen's, with the time mixing in the place of attention:
    /// RMS norms, and a gated network that does not read the previous token
    /// (RWKV's distillations of Qwen).
    pub qwen: bool,
    /// Heads of keys and values, which as many heads share as it takes.
    pub kv_heads: usize,
}

impl Rwkv {
    /// Inputs of the previous token that a block keeps, to the time mixing
    /// and to the channel mixing.
    pub fn shifts(&self) -> usize {
        match self.qwen {
            true => 1,
            false => 2,
        }
    }
}

/// The most layers whose inputs one layer may mix.
pub const MAX_TAPS: usize = 16;

/// The shape of one block.
#[derive(Clone, Debug, PartialEq)]
pub struct LayerSpec {
    pub mixer: Mixer,
    /// What runs beside the mixer, when it is attention.
    pub beside: Option<Beside>,
    /// Attention heads. Zero in convolution blocks.
    pub n_head: usize,
    /// Key and value heads. Fewer than `n_head` when query heads share them
    /// (grouped-query attention).
    pub n_head_kv: usize,
    /// Width of one attention head.
    pub head_dim: usize,
    /// Width of one head's values, when it is not that of its keys (MiMo
    /// V2). Zero for the same. See [`value_width`](Self::value_width).
    pub value_dim: usize,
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
    /// The layers whose inputs this layer mixes (Limite). Empty for a layer
    /// that reads its own.
    pub taps: Vec<usize>,
    /// Multiplier on attention scores before the softmax.
    pub attention_scale: f32,
    /// The block has no feed-forward network, as its file says (DeciLM).
    pub bare: bool,
    /// Feed-forward gates below this many standard deviations over a row's
    /// mean are dropped (Gemma 3n). Zero for none.
    pub sparsity: f32,
    /// The layer's own feed-forward activation, when its parameters differ
    /// from layer to layer (Apertus). `None` for the model's.
    pub activation: Option<Activation>,
    /// The same for a layer's experts, without those that every token goes
    /// through.
    pub expert_activation: Option<Activation>,
    /// Experts each token goes through, in a mixture-of-experts layer.
    pub experts_used: usize,
    /// The latent attention shape, for layers whose attention is of that
    /// kind (DeepSeek V2 and V3).
    pub mla: Option<Mla>,
    /// The indexer that chooses what the layer's tokens attend to, when it
    /// has one or uses that of an earlier layer.
    pub index: Option<Index>,
    /// The rows that stand for blocks of positions, where the layer attends
    /// to them beside those of a window (DeepSeek V4).
    pub block_rows: Option<BlockRows>,
    /// Floats that the layer keeps between positions beside what its mixer
    /// keeps, to pool blocks of them or for a convolution over what Engram
    /// looks up.
    pub pool_floats: usize,
    /// Multipliers on the hidden state and on what attention adds to it
    /// (Beam). Ones for none.
    pub attn_scales: [f32; 2],
    /// The same for the feed-forward network.
    pub ffn_scales: [f32; 2],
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
            value_dim: 0,
            rope_dims: head_dim,
            rope_base: 10000.0,
            rope_scale: 1.0,
            rope_factors: true,
            stretched: true,
            window: 0,
            kv_source: None,
            taps: Vec::new(),
            attention_scale: 1.0 / (head_dim as f32).sqrt(),
            bare: false,
            sparsity: 0.0,
            activation: None,
            expert_activation: None,
            experts_used: 0,
            mla: None,
            index: None,
            block_rows: None,
            pool_floats: 0,
            attn_scales: [1.0; 2],
            ffn_scales: [1.0; 2],
            n_ff: 0,
            n_ff_expert: 0,
        }
    }

    /// The shape of the layer's Mamba block, which is its mixer or beside it.
    pub fn ssm(&self) -> Option<Ssm> {
        match (self.mixer, self.beside) {
            (Mixer::Mamba(ssm), _) | (_, Some(Beside::Mamba(ssm))) => Some(ssm),
            _ => None,
        }
    }

    /// Whether the layer has a short convolution, as its mixer or beside it.
    pub fn convolves(&self) -> bool {
        self.mixer == Mixer::ShortConv || self.beside == Some(Beside::ShortConv)
    }

    /// Width of the query projection: all heads side by side.
    pub fn q_dim(&self) -> usize {
        self.n_head * self.head_dim
    }

    /// Width of the key projection, and of the value projection where values
    /// are as wide as keys.
    pub fn kv_dim(&self) -> usize {
        self.n_head_kv * self.head_dim
    }

    /// Width of one head's values.
    pub fn value_width(&self) -> usize {
        match self.value_dim {
            0 => self.head_dim,
            width => width,
        }
    }

    /// Width of the value projection.
    pub fn v_dim(&self) -> usize {
        self.n_head_kv * self.value_width()
    }

    /// Width of the attention output before its projection: the values of
    /// all heads side by side.
    pub fn out_dim(&self) -> usize {
        self.n_head * self.value_width()
    }

    /// True when the layer computes and stores keys and values.
    pub fn owns_kv(&self) -> bool {
        self.mixer == Mixer::Attention && self.kv_source.is_none()
    }

    /// The indexer of the layer's own, if it has one. `layer` is its number.
    pub fn own_index(&self, layer: usize) -> Option<Index> {
        self.index.filter(|index| index.source == layer)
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
    /// That of the norms inside attention, where it is another one: of
    /// latents (Raon 1), or of queries and keys (ZONOS3).
    pub inner_eps: Option<f32>,
    /// How rotary embeddings pair up elements.
    pub rope: Rope,
    /// The feed-forward activation.
    pub activation: Activation,
    /// Multiplier on token embeddings.
    pub embedding_scale: f32,
    /// It is not for rows that take their place (Gemma 3 and later).
    pub scales_tokens: bool,
    /// Token embeddings are normalized before the first block, which then
    /// may have no norm before its attention (ModernBERT).
    pub embedding_norm: bool,
    /// Token embeddings are RMS-normalized, without gains (Muse Glimmer,
    /// Limite, Muse Spark).
    pub unit_embeddings: bool,
    /// The embeddings join the output of every block, scaled by the block's
    /// `output_scale` (Talkie).
    pub embedding_skips: bool,
    /// Each head's output is RMS-normalized, without gains, before it is
    /// gated and projected (Muse Spark).
    pub unit_heads: bool,
    /// Soft cap applied to the output logits. Zero for none.
    pub logit_softcap: f32,
    /// The tokens that the output matrix scores.
    pub scored: Scored,
    /// Tokens that are never an answer, whose logits are minus infinity: the
    /// image tokens of Chameleon, and those that the output matrix has no row
    /// for. Empty for most models.
    pub masked_tokens: Range<usize>,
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
    /// What the outputs of a block's halves join is their normalized input,
    /// times this (MiniMax-01). `None` for the input itself.
    pub norm_residual: Option<f32>,
    /// The logits are divided by this (Granite). One for none.
    pub logit_scale: f32,
    /// Soft cap on attention scores, `cap * tanh(score / cap)` (Gemma 2).
    /// Zero for none.
    pub attention_softcap: f32,
    /// The steepest bias by distance on attention scores (ALiBi), which some
    /// models have in place of rotation. Zero for none. See `distance.rs`.
    pub alibi: f32,
    /// Pairs of each head that rotate by the time, the row, the column and
    /// the fourth number of a position, for image models that rotate that
    /// way (M-RoPE). The fourth number of a text position is zero.
    pub rope_sections: Option<[usize; 4]>,
    /// The sections take turns pair by pair, as in Qwen3-VL's M-RoPE, rather
    /// than following each other.
    pub rope_interleaved: bool,
    /// How many rows of sound the text of a model that transcribes as it
    /// hears lags behind (Voxtral Realtime). Its layers scale what their
    /// networks read by a function of it.
    pub realtime_delay: Option<usize>,
    /// The rotary base of the second half of each head in a model that turns
    /// it by the place in an image (SenseNova U1): its first quarter by the
    /// line and its second by the column, counted from zero, each its own
    /// rotation of halves. Text holds both at zero, so it does not turn.
    pub spatial_rope: Option<f32>,
    /// Whether the blocks read the rows of an image with maps of their own
    /// (CogVLM's visual experts). Such an image's rows after its first share
    /// one place, which the session gives them.
    pub visual_experts: bool,
    /// Blocks after which rows of media add more of their own (Qwen3-VL's
    /// deepstack). A row of media is then this many more rows of the width
    /// of the model side by side after its embedding, and block `i` adds
    /// the one after `i` others to what it puts out. Zero for none.
    pub deepstack: usize,
    /// Which of those each block adds after it, where the file says
    /// (Granite Vision 4.1): one for the first after the embedding, zero
    /// for none. Empty for Qwen3-VL's order above.
    pub deepstack_map: Vec<usize>,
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
    /// The tensors of the norms of what attention and the feed-forward
    /// network put out, for models that have them.
    pub post_norms: [&'static str; 2],
    /// Epsilon of those norms, when they have one of their own (Muse Glimmer,
    /// Muse Spark). See [`post_eps`](Self::post_eps).
    pub post_norm_eps: Option<f32>,
    /// The gains of those norms multiply what they read (Muse Spark).
    pub post_gain_first: bool,
    /// Attention outputs are RMS-normalized, without gains, before they join
    /// the hidden state (Muse Spark).
    pub unit_post_norm: bool,
    /// Tensors that every block must have, though other models may leave
    /// them out.
    pub required: &'static [&'static str],
    /// What the norms of queries and keys are.
    pub qk_norms: QkNorms,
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
    /// RMS norms run over this many equal parts of a row on their own (K2
    /// Horizon).
    pub norm_groups: usize,
    /// Gates on the attention output go through a softplus of this sharpness
    /// `s`, `ln(1 + e^(s * gate)) / s` (Laguna, K2 Horizon). Zero for a
    /// sigmoid, as most models have it.
    pub softplus_gates: f32,
    /// The shortest length that a value is normalized by when a head's part
    /// along its own is taken out (Limite).
    pub own_value_eps: f32,
    /// How values are routed to experts, in models that do (K2 Horizon).
    pub value_routing: Option<Routing>,
    /// The logits become `scale * sigmoid((logit + shift) / temperature)`
    /// with these three (Limite).
    pub logit_sigmoid: Option<[f32; 3]>,
    /// The model carries several residual streams (Gemma 3n). See
    /// `forward/altup.rs`.
    pub altup: bool,
    /// A learned vector per position joins the embeddings (GPT-2).
    pub learned_positions: bool,
    /// The output matrix makes embeddings of what comes out, not logits
    /// (EmbeddingGemma 2).
    pub output_embeds: bool,
    /// Tokens only attend to earlier ones. Not so in some embedding models,
    /// which read their whole input at once.
    pub causal: bool,
    /// Layers with a window look back only, also in a model whose other
    /// layers attend both ways (D1 on LFM3).
    pub windows_look_back: bool,
    /// The short convolutions read as many positions after a token as before
    /// it (D1 Omni on LFM2).
    pub centered_conv: bool,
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
    /// Every block has experts beside its feed-forward network, which read
    /// the block's input (Arctic).
    pub experts_beside: bool,
    /// The values of the first block join those of every other one (Quark).
    pub first_values: bool,
    /// The settings of RWKV blocks, for RWKV models.
    pub rwkv: Option<Rwkv>,
    /// Inkling 2's settings, for Inkling models.
    pub inkling: Option<Inkling>,
    /// Hyper-connections, for models with several residual streams.
    pub hyper: Option<Hyper>,
    /// What the indexers of models with sparse attention have in common.
    pub indexer: Option<Indexer>,
    /// Attention over rows that stand for blocks of positions (DeepSeek V4).
    pub compress: Option<Compress>,
    /// The first layers whose experts are chosen by the token and not by its
    /// scores (DeepSeek V4).
    pub hash_layers: usize,
    /// Cache slots that follow those of the layers, for rows that are no
    /// layer's keys and values: the keys of indexers, and rows that stand for
    /// blocks of positions. Blocks that run several times have none of them,
    /// since each run is a layer (see `passes`).
    pub slots: Vec<RowSlot>,
    /// The table that some models look n-grams up in.
    pub engram: Option<Engram>,
    /// Metis 16's settings, for Metis models.
    pub metis: Option<Metis>,
    /// Halves of blocks in a group, where the first one of each keeps the
    /// residual stream aside and starts a new one (Kimi K3, ZONOS3). Halves
    /// then read the kept ones as well, see `forward/residuals.rs`. Zero for
    /// models with one stream.
    pub residual_group: usize,
    /// How the blocks run several times, in models where they do. Every run
    /// is a layer, with the cache slot of one.
    pub passes: Option<Passes>,
    /// The adapters that are part of the model, when there are some.
    pub switch: Option<Switch>,
    /// Queries and keys are convolved over the last positions, and values
    /// come from two of them (ZAYA1). See `forward/cca.rs`.
    pub cca: bool,
    /// What a decoder with an encoder attends to. The layers are then those
    /// of the decoder.
    pub cross: Option<Cross>,
    /// The settings of a diffusion model.
    pub diffusion: Option<Diffusion>,
    /// The settings of a decision model.
    pub decision: Option<Decision>,
    /// How a draft model guesses for another model.
    pub draft: Option<Draft>,
    /// What the tensors of a block are called before its number, and what its
    /// attention calls its output projection.
    pub block_prefix: &'static str,
    pub attn_out: &'static str,
}

impl Config {
    /// Whether the rows of media take positions of four numbers, the time,
    /// the line, the column and a fourth: in models that turn parts of a
    /// head by the place in an image (M-RoPE, and SenseNova U1's halves),
    /// and in CogVLM, whose image rows share a place.
    pub fn places_media(&self) -> bool {
        self.rope_sections.is_some() || self.spatial_rope.is_some() || self.visual_experts
    }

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
            inner_eps: None,
            rope: Rope::Halves,
            activation: Activation::Silu,
            embedding_scale: 1.0,
            scales_tokens: false,
            logit_softcap: 0.0,
            scored: Scored::All,
            masked_tokens: 0..0,
            value_norm: false,
            conv_kernel: 0,
            per_layer_embd: 0,
            residual_scale: 1.0,
            norm_residual: None,
            logit_scale: 1.0,
            attention_softcap: 0.0,
            alibi: 0.0,
            rope_sections: None,
            rope_interleaved: false,
            realtime_delay: None,
            spatial_rope: None,
            visual_experts: false,
            deepstack: 0,
            deepstack_map: Vec::new(),
            rope_attn_factor: 1.0,
            long_context_after: 0,
            yarn: None,
            layer_norm: false,
            learned_gains: true,
            pre_norms: true,
            attn_norm: "attn_norm",
            ffn_norm: "ffn_norm",
            post_norms: ["post_attention_norm", "post_ffw_norm"],
            post_norm_eps: None,
            post_gain_first: false,
            unit_post_norm: false,
            required: &[],
            qk_norms: QkNorms::Rms,
            norm_after_rotation: false,
            clamp_qkv: 0.0,
            temperature: None,
            chunked: false,
            unit_qk: false,
            norm_groups: 1,
            softplus_gates: 0.0,
            own_value_eps: 0.0,
            value_routing: None,
            logit_sigmoid: None,
            altup: false,
            learned_positions: false,
            output_embeds: false,
            embedding_norm: false,
            unit_embeddings: false,
            embedding_skips: false,
            unit_heads: false,
            causal: true,
            windows_look_back: false,
            centered_conv: false,
            pooling: None,
            parallel: false,
            ungated: false,
            halves: false,
            routing: None,
            experts_beside: false,
            first_values: false,
            rwkv: None,
            inkling: None,
            hyper: None,
            indexer: None,
            compress: None,
            hash_layers: 0,
            slots: Vec::new(),
            engram: None,
            metis: None,
            residual_group: 0,
            passes: None,
            switch: None,
            cca: false,
            cross: None,
            diffusion: None,
            decision: None,
            draft: None,
            block_prefix: "blk",
            attn_out: "attn_output",
        }
    }

    /// Blocks of one pass, which is all of them in most models.
    pub fn blocks(&self) -> usize {
        self.passes.map_or(self.n_layer, |passes| passes.blocks())
    }

    /// The block of the file whose weights layer `index` uses.
    pub fn block_of(&self, index: usize) -> usize {
        self.passes.map_or(index, |passes| passes.block_of(index))
    }

    /// Reads the configuration of a model file. `n_vocab` comes from the
    /// tokenizer, which is loaded first.
    pub fn from_gguf(file: &Gguf, n_vocab: usize) -> Result<Config> {
        Config::read(file, n_vocab, false)
    }

    /// Whether a file has blocks for multi-token prediction and none of the
    /// model that they are for. llama.cpp's converter writes such files, named
    /// `mtp-<model>.gguf`.
    pub fn is_predictor(file: &Gguf) -> bool {
        let arch = file.get_str("general.architecture").unwrap_or("");
        let block = Meta { file, arch }.predictor();
        let first = |tensor: &TensorInfo| tensor.name.starts_with("blk.0.");
        block.is_some_and(|block| block > 0) && !file.tensors().iter().any(first)
    }

    /// The block that a file may have for multi-token prediction, and the
    /// configuration of a draft model with this block alone. The first one,
    /// where there are several. `None` for a file without one, and for those
    /// that this engine does not run.
    pub fn of_predictor(file: &Gguf, n_vocab: usize) -> Result<Option<(usize, Config)>> {
        let arch = file.get_str("general.architecture").unwrap_or("");
        let meta = Meta { file, arch };
        let Some(block) = meta.predictor() else {
            return Ok(None);
        };
        let Some(draft) = Draft::predictor(arch, block, meta.required("embedding_length")?) else {
            return Ok(None);
        };
        // The rules see it as one more layer of the model.
        let mut config = Config::read(file, n_vocab, true)?;
        config.layers = vec![config.layers.swap_remove(block)];
        config.n_layer = 1;
        config.draft = Some(draft);
        // Its residual stream is a single one, also where the model has more
        // (NemoChonk).
        config.hyper = None;
        if let Some(indexer) = config.indexer {
            config.slots.clear();
            config.index_layers(indexer, 1, &[true])?;
        }
        // Without a norm for the row that comes into the block, its router
        // reads what the network does.
        if let Some(routing) = &mut config.routing {
            let norm = format!("blk.{block}.ffn_pre_exp_norm.weight");
            routing.early &= file.tensor(&norm).is_some();
        }
        Ok(Some((block, config)))
    }

    /// Reads the configuration of the layers, and `with_predictors` of the
    /// blocks for multi-token prediction as well.
    fn read(file: &Gguf, n_vocab: usize, with_predictors: bool) -> Result<Config> {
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
        // layers, and so do some decision models with those of their heads.
        // They come last, and are no part of the model itself.
        let blocks = meta.required("block_count")?;
        let trained = blocks
            .checked_sub(meta.prediction_blocks(blocks))
            .and_then(|own| own.checked_sub(meta.decision_blocks()))
            .filter(|&layers| layers > 0)
            .ok_or_else(|| Error::format("no blocks beside those for other things"))?;
        let n_layer = if with_predictors { blocks } else { trained };
        // Guard the sizes that later multiply into buffer lengths. Two of them
        // do in 32 bits.
        let plausible = |what: &str, value: usize, most: usize| match value > most {
            true => Err(Error::format(format!("implausible {what}: {value}"))),
            false => Ok(()),
        };
        plausible("number of layers", n_layer, 1 << 20)?;
        plausible("embedding width", n_embd, 1 << 20)?;
        for part in ["key_length", "value_length"] {
            for key in [part.to_string(), format!("{part}_swa")] {
                let width = meta.usize(&format!("attention.{key}")).unwrap_or(0);
                plausible("width of a head", width, 1 << 14)?;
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
        for &width in &n_ff {
            plausible("feed-forward width", width, 1 << 20)?;
        }
        for &heads in &n_head_kv {
            plausible("number of key/value heads", heads, 1 << 16)?;
        }
        // Mamba models have no attention, and some hybrids none in some
        // blocks, which their files say with zero heads.
        let some_free = matches!(
            arch.as_str(),
            "mamba" | "mamba2" | "nemotron_h" | "nemotron_h_moe" | "jamba" | "deci" | "plamo2"
        );
        if n_head
            .iter()
            .any(|&heads| (heads == 0 && !some_free) || heads > 1 << 16)
        {
            return Err(Error::format(format!(
                "missing or invalid metadata: {arch}.attention.head_count"
            )));
        }
        let experts_used = meta.experts_used(n_layer)?;
        let routing = meta.routing(&experts_used)?;

        // Head widths: one for full attention, and maybe another for the
        // sliding-window layers.
        let head_dim = meta
            .usize("attention.key_length")
            .filter(|&width| width > 0)
            .unwrap_or_else(|| n_embd / n_head.iter().copied().max().unwrap_or(0).max(1));
        let head_dim_local = meta.usize("attention.key_length_swa").unwrap_or(head_dim);
        // Values are as wide as keys unless the file says otherwise. Latent
        // attention says it in other ways, see `Mla`.
        let latent = meta.usize("attention.kv_lora_rank").is_some();
        let own_width = |key: &str, width: usize| {
            let value = meta.usize(key).filter(|_| !latent);
            value.map(|value| if value == width { 0 } else { value })
        };
        let value_dim = own_width("attention.value_length", head_dim).unwrap_or(0);
        let value_dim_local =
            own_width("attention.value_length_swa", head_dim_local).unwrap_or(value_dim);
        let rope_dims = meta.usize("rope.dimension_count").unwrap_or(head_dim);
        let rope_dims_local = meta
            .usize("rope.dimension_count_swa")
            .unwrap_or(head_dim_local.min(rope_dims));
        let rope_base = meta.f32("rope.freq_base").unwrap_or(10000.0);
        // The windowed layers of these rotate like their others, unless the
        // file says otherwise. Elsewhere they default to a base of 10000.
        let default_local_base = match arch.as_str() {
            "gemma2" | "gpt-oss" | "olmo2" | "exaone4" | "cohere2" | "mellum" | "llama4"
            | "afmoe" | "spark2_5" | "muse-glimmer" | "ricursive" | "limite" => rope_base,
            _ => 10000.0,
        };
        let rope_base_local = meta.f32("rope.freq_base_swa").unwrap_or(default_local_base);
        let rope_scale = meta.rope_scale()?;
        let window = meta.usize("attention.sliding_window").unwrap_or(0);

        let layers = (0..n_layer)
            .map(|layer| LayerSpec {
                value_dim,
                experts_used: experts_used[layer],
                rope_dims,
                rope_base,
                rope_scale,
                n_ff: n_ff[layer],
                ..LayerSpec::plain(n_head[layer], n_head_kv[layer], head_dim)
            })
            .collect();
        let mut config = Config {
            // Files of the first Qwen and of EXAONE may name the other one.
            norm_eps: meta
                .f32("attention.layer_norm_rms_epsilon")
                .or_else(|| meta.f32("attention.layer_norm_epsilon"))
                .unwrap_or(1e-5),
            rope_attn_factor: meta.rope_attn_factor(),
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
            local_value_dim: value_dim_local,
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
            if layer.value_dim > 1 << 14 {
                return Err(Error::format(format!(
                    "layer {index}: implausible value head width {}",
                    layer.value_dim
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
            if let Some(indexer) = self.indexer.filter(|_| layer.index.is_some()) {
                let heads = !indexer.per_head || indexer.heads == layer.n_head_kv;
                if !heads || layer.rope_dims > indexer.width {
                    return Err(Error::format(format!(
                        "layer {index}: an indexer of {} heads of {} does not fit its attention",
                        indexer.heads, indexer.width
                    )));
                }
            }
            if let Some(source) = layer.kv_source.filter(|_| !self.borrows_cache()) {
                let same = self.layers[..index].get(source).is_some_and(|owner| {
                    owner.owns_kv()
                        && owner.n_head_kv == layer.n_head_kv
                        && owner.head_dim == layer.head_dim
                        && owner.value_width() == layer.value_width()
                });
                if !same {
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
        // Only plain attention has values of another width than its keys.
        let other = self.layers.iter().any(|layer| layer.value_dim != 0);
        if other
            && (self.inkling.is_some()
                || self.metis.is_some()
                || self.compress.is_some()
                || self.switch.is_some()
                || self.cca)
        {
            return Err(Error::unsupported(
                "such attention with different key and value widths",
            ));
        }
        if self.masked_tokens.end > self.n_vocab {
            return Err(Error::format(format!(
                "a vocabulary of {} without the tokens the model never answers with",
                self.n_vocab
            )));
        }
        let convolves = self.layers.iter().any(LayerSpec::convolves);
        if self.conv_kernel == 1 || self.conv_kernel > 64 || (convolves && self.conv_kernel == 0) {
            return Err(Error::format(format!(
                "a short convolution of {} positions",
                self.conv_kernel
            )));
        }
        Ok(())
    }

    /// Epsilon of the norms of what the halves of a block put out.
    pub fn post_eps(&self) -> f32 {
        self.post_norm_eps.unwrap_or(self.norm_eps)
    }

    /// The width of a row of an image: the embedding, and the rows that the
    /// deepstack blocks add after it.
    pub fn media_width(&self) -> usize {
        self.n_embd * (1 + self.deepstack)
    }

    /// Which part of a row of media block `layer` adds to what it puts out,
    /// counted in embeddings: for the first blocks of Qwen3-VL the one after
    /// the embedding and `layer` others, and for Granite Vision 4.1 the one its
    /// file names. Zero for none.
    pub fn deepstack_at(&self, layer: usize) -> usize {
        match self.deepstack_map.is_empty() {
            true if layer < self.deepstack => layer + 1,
            true => 0,
            false => self.deepstack_map.get(layer).copied().unwrap_or(0),
        }
    }

    /// Whether the model reads rows of media of this width. Those that are
    /// the embedding alone, as Qwen3-Omni's and Clef Omni's of sounds are,
    /// bring nothing to the deepstack blocks.
    pub fn takes_media_of(&self, width: usize) -> bool {
        width == self.media_width() || width == self.n_embd
    }

    /// The widest of each per-layer size, for sizing buffers.
    pub fn max_q_dim(&self) -> usize {
        self.layers.iter().map(LayerSpec::q_dim).max().unwrap_or(0)
    }

    pub fn max_kv_dim(&self) -> usize {
        self.layers.iter().map(LayerSpec::kv_dim).max().unwrap_or(0)
    }

    pub fn max_v_dim(&self) -> usize {
        self.layers.iter().map(LayerSpec::v_dim).max().unwrap_or(0)
    }

    pub fn max_out_dim(&self) -> usize {
        self.layers
            .iter()
            .map(LayerSpec::out_dim)
            .max()
            .unwrap_or(0)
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
