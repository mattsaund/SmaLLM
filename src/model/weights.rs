//! Binds the tensors of a model file to the roles the forward pass uses.
//!
//! Weight matrices are never copied. A [`Matrix`] records where a tensor
//! sits in the file mapping, and the kernels read it from there. Only the
//! small vectors, norm weights, biases and convolution kernels, are expanded
//! to f32.
//!
//! Binding checks every shape against the configuration, so the forward
//! pass can index without further checks.

use crate::error::{Error, Result};
use crate::gguf::{Gguf, TensorInfo};
use crate::tensor::TensorType;
use crate::tensor::quant::dequantize_row;

use super::config::{Config, DeltaNet, LayerSpec, Mixer, Mla, Ssm};
use super::inkling::InklingWeights;

/// A weight matrix stored in the model file, one row after another.
#[derive(Clone, Copy, Debug)]
pub struct Matrix {
    /// Element type of the stored rows.
    pub ty: TensorType,
    /// Number of rows: the output width.
    pub rows: usize,
    /// Elements per row: the input width.
    pub cols: usize,
    /// Byte offset of the first row from the start of the file.
    pub offset: usize,
    /// Bytes per row.
    pub row_bytes: usize,
}

/// A linear map: a run of rows of a matrix, plus an optional bias.
///
/// Most maps use a whole matrix. A model that stores its query, key and
/// value projections as one tensor yields three maps over that matrix.
#[derive(Clone, Debug)]
pub struct Linear {
    pub matrix: Matrix,
    /// First row of the matrix this map uses.
    pub first_row: usize,
    /// Number of rows: the output width of the map.
    pub rows: usize,
    pub bias: Option<Vec<f32>>,
}

/// The learned part of a norm. Either may be missing.
#[derive(Default)]
pub struct Norm {
    /// One factor per channel. Empty for none.
    pub gain: Vec<f32>,
    /// Added after it. Empty for none.
    pub bias: Vec<f32>,
}

/// The weights of an attention block.
pub struct AttentionWeights {
    /// The queries. Twice as many rows when the model gates every output
    /// (Qwen3-Next): each head's query, then its gate.
    pub q: Linear,
    /// Keys and values. `None` in a layer that reads another layer's cache.
    /// The value map is `None` when the keys, before their norm and
    /// rotation, serve as values (Gemma 4).
    pub kv: Option<(Linear, Option<Linear>)>,
    /// Normalization of queries and keys, when the model has it: per head,
    /// or over all heads at once when the weight is that wide.
    pub q_norm: Option<Vec<f32>>,
    pub k_norm: Option<Vec<f32>>,
    /// Gates on the attention output, when the model has them: one per head
    /// or one per output, which is scaled by the sigmoid of its gate.
    pub gate: Option<Linear>,
    /// The gains of an RMS norm of what the output projection reads
    /// (BitNet).
    pub sub_norm: Option<Vec<f32>>,
    /// One learned score per head that joins every softmax as if it were
    /// another position with no value (gpt-oss). It lets a head attend to
    /// nothing.
    pub sinks: Option<Vec<f32>>,
    pub out: Linear,
}

/// The weights of a short convolution block.
///
/// The file stores one input projection whose output is three vectors side
/// by side. They are bound as three maps: the input gate `b`, the output
/// gate `c` and the signal `x`.
pub struct ConvWeights {
    pub b: Linear,
    pub c: Linear,
    pub x: Linear,
    /// The kernel, tap by tap: `kernel[tap * n_embd + channel]`. The last
    /// tap applies to the current position.
    pub kernel: Vec<f32>,
    pub out_proj: Linear,
}

/// The weights of a Mamba block.
///
/// One input projection yields the output gate `z` and the signal `x` that
/// the convolution reads, and in Mamba 2 also each head's time step. They
/// are bound as maps over that one matrix. In Mamba 2 the signal also
/// carries B and C of every group, after the channels.
pub struct MambaWeights {
    pub z: Linear,
    pub x: Linear,
    /// The convolution kernel, tap by tap: `conv[tap * channels + channel]`.
    /// The last tap applies to the current position.
    pub conv: Vec<f32>,
    /// Added to the convolution's output. Zeros when the file has none.
    pub conv_bias: Vec<f32>,
    /// Mamba 1 projects the convolved signal to the time step in low-rank
    /// form, and to B and C. Mamba 2 has none of these.
    pub low_rank: Option<LowRank>,
    /// The time step before its softplus, with its bias. Mamba 1 projects
    /// it up from the low-rank form, one per channel. Mamba 2 takes it from
    /// the block's input, one per head: rows of the input projection.
    pub dt: Linear,
    /// How fast the state decays, as negative rates: one per channel and
    /// element of the state in Mamba 1, element by element, `a[element *
    /// inner + channel]`, and one per head in Mamba 2.
    pub a: Vec<f32>,
    /// Weight of the skip from the signal to the output: one per channel in
    /// Mamba 1, one per head in Mamba 2.
    pub d: Vec<f32>,
    /// Mamba 2: the gain of the RMS norm that each group's share of the
    /// output gets before the output projection.
    pub norm: Option<Vec<f32>>,
    pub out: Linear,
}

/// Mamba 1's projection of the convolved signal, as three maps over one
/// matrix: the time step in low-rank form, B and C.
pub struct LowRank {
    pub dt: Linear,
    pub b: Linear,
    pub c: Linear,
    /// The gains of the RMS norms they get before they are used (Jamba).
    pub gains: Option<[Vec<f32>; 3]>,
}

/// The weights of a gated delta net.
pub struct DeltaWeights {
    /// Queries, keys and values, side by side.
    pub qkv: Linear,
    /// The output gate.
    pub z: Linear,
    /// Each head's correction and decay.
    pub gates: DeltaGates,
    /// Added to what the decay is made of, one per head.
    pub alpha_bias: Vec<f32>,
    /// Each head's decay rate, negative.
    pub rates: Vec<f32>,
    /// The convolution kernel, tap by tap: `conv[tap * channels + channel]`.
    pub conv: Vec<f32>,
    /// Zeros, the bias that the convolution does not have.
    pub conv_bias: Vec<f32>,
    /// The gain of the norm that each head's output gets.
    pub norm: Vec<f32>,
    pub out: Linear,
}

/// How a delta net's file stores what its heads' corrections (betas) and
/// decays (alphas) are made of.
pub enum DeltaGates {
    /// Betas and alphas of all heads.
    Apart(Linear, Linear),
    /// For each key head, the betas of the heads that read it, then their
    /// alphas (Qwen3-Next).
    Grouped(Linear),
}

/// RWKV's time mixing, the part of an RWKV block that mixes positions.
///
/// Every projection reads the block's normalized input moved part of the
/// way toward the previous token's, by a learned amount per channel. This is
/// called token shift. A recurrent state per head takes the place of
/// attention. See `rwkv.rs`.
pub struct TimeMix {
    pub receptance: Linear,
    pub key: Linear,
    pub value: Linear,
    pub output: Linear,
    /// Weight and bias of the norm of each head's output.
    pub head_norm: (Vec<f32>, Vec<f32>),
    pub version: TimeMixVersion,
}

/// What differs between the time mixing of RWKV versions.
pub enum TimeMixVersion {
    V6(TimeMix6),
    V7(TimeMix7),
}

/// The parts of RWKV-6's time mixing. How far each input moves toward the
/// previous token depends on the token: a low-rank map adds to the learned
/// amounts. So does the decay of the state.
pub struct TimeMix6 {
    /// How far the input of that low-rank map moves.
    pub lerp_x: Vec<f32>,
    /// The low-rank map: down to five times its rank, then one map back up
    /// for each of the five inputs.
    pub mix_down: Linear,
    pub mix_up: [Linear; 5],
    /// The learned amounts of the five inputs, one after another: decay,
    /// key, value, receptance and gate.
    pub lerp: Vec<f32>,
    pub gate: Linear,
    /// The decay: this base plus a low-rank map of the decay's input.
    pub decay: Vec<f32>,
    pub decay_down: Linear,
    pub decay_up: Linear,
    /// The bonus each head gives the current token, per key channel.
    pub first: Vec<f32>,
}

/// The parts of RWKV-7's time mixing. Its low-rank maps each take an input
/// of their own: `{name}0 + {name}2 * f({name}1 * x)`.
pub struct TimeMix7 {
    /// How far each input moves toward the previous token: receptance,
    /// decay, key, value, in-context learning rate, then gate when there is
    /// one.
    pub lerp: Vec<f32>,
    /// The decay.
    pub w0: Vec<f32>,
    pub w1: Linear,
    pub w2: Linear,
    /// The in-context learning rate: how much of what a key held a token
    /// replaces.
    pub a0: Vec<f32>,
    pub a1: Linear,
    pub a2: Linear,
    /// How much of the first block's value each channel takes. `None` in
    /// the first block.
    pub value_mix: Option<(Vec<f32>, Linear, Linear)>,
    /// The gate on the output.
    pub g1: Linear,
    pub g2: Linear,
    /// Per-channel scales of the normalized key that is removed from the
    /// state, of the key's change by the learning rate, and of the bonus
    /// for the current token.
    pub k_k: Vec<f32>,
    pub k_a: Vec<f32>,
    pub r_k: Vec<f32>,
}

/// One matrix per attention head, stored in one tensor, one head's rows
/// after another's.
#[derive(Clone, Copy, Debug)]
pub struct HeadMatrix {
    pub matrix: Matrix,
    /// Rows of one head's matrix.
    pub rows: usize,
    /// Rows from one head's matrix to the next.
    pub stride: usize,
    /// Row where head zero's matrix starts.
    pub offset: usize,
}

impl HeadMatrix {
    /// Head `index`'s matrix as a linear map.
    pub fn head(&self, index: usize) -> Linear {
        Linear {
            matrix: self.matrix,
            first_row: index * self.stride + self.offset,
            rows: self.rows,
            bias: None,
        }
    }
}

/// How a latent attention block moves the unrotated part of each query
/// head into the latent space: through the transpose of the key half of
/// the head's up-projection.
pub enum Absorb {
    /// `attn_k_b`, which newer files store transposed already: per head,
    /// one row per latent element. An ordinary multiply applies it.
    Rows(HeadMatrix),
    /// The key half of an older file's `attn_kv_b`: per head, one row per
    /// element of the query's unrotated part. Each row is added to the
    /// result, scaled by its element of the query.
    Columns(HeadMatrix),
}

/// The weights of a latent attention block (DeepSeek V2 and V3). See
/// [`Mla`] for the shape.
pub struct MlaWeights {
    /// The compression of the hidden state that queries are made from, and
    /// its norm. `None` when `q` reads the hidden state itself.
    pub q_a: Option<(Linear, Vec<f32>)>,
    /// Every head's query: the unrotated part, then the rotary part.
    pub q: Linear,
    /// The latent, then the rotary key that all heads share.
    pub kv_a: Linear,
    /// Normalization of the latent.
    pub kv_a_norm: Vec<f32>,
    pub absorb: Absorb,
    /// The value half of each head's up-projection: from the latent the
    /// head attended to, to its value.
    pub values: HeadMatrix,
    pub out: Linear,
}

/// What a block mixes positions with.
pub enum MixerWeights {
    Attention(AttentionWeights),
    ShortConv(ConvWeights),
    Mla(MlaWeights),
    Mamba(Box<MambaWeights>),
    Delta(Box<DeltaWeights>),
    /// No mixer: the block is its feed-forward network alone (Nemotron-H).
    None,
    /// RWKV blocks run a path of their own, in `rwkv.rs`.
    Rwkv(Box<TimeMix>),
}

/// A layer's part of the per-layer token embeddings (Gemma 4).
pub struct PerLayerWeights {
    /// Projects the hidden state down to the per-layer width.
    pub gate: Linear,
    /// Projects it back up.
    pub proj: Linear,
    pub post_norm: Vec<f32>,
}

/// A feed-forward network: `down(act(gate(x)) * up(x))`, or without a gate
/// `down(act(up(x)))`.
pub struct Dense {
    pub gate: Option<Linear>,
    pub up: Linear,
    pub down: Linear,
    /// The gains of an RMS norm of what the down projection reads (BitNet).
    pub sub_norm: Option<Vec<f32>>,
}

/// The same matrix of every expert, stored back to back in one tensor.
#[derive(Clone, Copy, Debug)]
pub struct ExpertMatrix {
    pub matrix: Matrix,
    /// Rows of one expert's matrix.
    pub rows: usize,
    /// Rows from one expert's matrix to the next.
    pub stride: usize,
    /// Row where expert zero's matrix starts.
    pub offset: usize,
}

impl ExpertMatrix {
    /// Expert `index`'s matrix as a linear map.
    pub fn expert(&self, index: usize) -> Linear {
        Linear {
            matrix: self.matrix,
            first_row: index * self.stride + self.offset,
            rows: self.rows,
            bias: None,
        }
    }
}

/// A mixture of experts: each token goes through a few of many small
/// feed-forward networks, chosen by a router.
pub struct Experts {
    /// Scores every expert for a token.
    pub router: Linear,
    /// Added to the scores when experts are chosen, but not when their
    /// outputs are weighed (LFM2 MoE).
    pub choice_bias: Option<Vec<f32>>,
    /// `None` when the experts have no gates (Nemotron 3).
    pub gate: Option<ExpertMatrix>,
    pub up: ExpertMatrix,
    pub down: ExpertMatrix,
    /// Each expert's biases on its gate, up and down projections (gpt-oss):
    /// one row per expert. They stay in the file until a row is used.
    pub biases: Option<[Matrix; 3]>,
    /// One multiplier per expert on the outputs of its gate, up and down
    /// projections. Conversions from NVFP4 keep each expert's global scale
    /// apart from its weights this way (Inkling). A fused gate and up share
    /// one.
    pub scales: [Option<Vec<f32>>; 3],
    /// A network that every token goes through as well (Qwen2 MoE), with
    /// an optional gate: one score per token, through a sigmoid.
    pub shared: Option<(Dense, Option<Linear>)>,
}

/// RWKV's channel mixing, its feed-forward network:
/// `value(relu(key(x))^2)`. Its inputs move toward the previous token's, as
/// in the time mixing.
pub struct ChannelMix {
    /// How far the key's input moves toward the previous token.
    pub lerp_k: Vec<f32>,
    pub key: Linear,
    pub value: Linear,
    /// RWKV-6 scales the output by the sigmoid of a receptance, whose input
    /// moves by its own amounts.
    pub receptance: Option<(Vec<f32>, Linear)>,
}

/// The feed-forward part of a block.
pub enum FeedForward {
    Dense(Box<Dense>),
    Experts(Box<Experts>),
    /// No feed-forward network: the block is its mixer alone (Mamba).
    None,
    /// RWKV blocks run a path of their own, in `rwkv.rs`.
    ChannelMix(Box<ChannelMix>),
}

/// The weights of one block.
pub struct Layer {
    /// The norm of what the mixer reads. `None` in models that normalize
    /// only what it puts out.
    pub attn_norm: Option<Norm>,
    pub mixer: MixerWeights,
    /// A Mamba block that reads what the mixer reads and adds to what it
    /// puts out (Falcon-H1).
    pub beside: Option<Box<MambaWeights>>,
    /// Normalization of the mixer's output, when the model has it.
    pub attn_post_norm: Option<Vec<f32>>,
    /// The norm of what the feed-forward network reads. `None` when it reads
    /// what attention reads, or the hidden state as it is.
    pub ffn_norm: Option<Norm>,
    pub ffn: FeedForward,
    /// Normalization of the feed-forward output, when the model has it.
    pub ffn_post_norm: Option<Vec<f32>>,
    pub per_layer: Option<PerLayerWeights>,
    /// A multiplier on the block's output, when the model has one.
    pub output_scale: Option<f32>,
}

/// The weights of Gemma 3n's residual streams. See `forward/altup.rs`.
pub struct Altup {
    /// Makes each stream after the first from the embeddings.
    pub proj: Vec<Linear>,
    /// Takes each of them back before they are merged.
    pub unembed: Vec<Linear>,
    pub layers: Vec<AltupLayer>,
}

impl Altup {
    /// Residual streams, the active one included.
    pub fn streams(&self) -> usize {
        self.proj.len() + 1
    }

    fn bind(file: &Gguf, config: &Config) -> Result<Altup> {
        let d = config.n_embd;
        let streams = file
            .tensor("blk.0.altup_router.weight")
            .map_or(0, TensorInfo::rows);
        if !(2..=16).contains(&streams) {
            return Err(Error::format(format!("{streams} residual streams")));
        }
        let each = |name: &str| -> Result<Vec<Linear>> {
            let matrix = stacked(file, name, streams - 1, d, d)?;
            let map = |index: usize| Linear {
                matrix,
                first_row: index * d,
                rows: d,
                bias: None,
            };
            Ok((0..streams - 1).map(map).collect())
        };
        let layer = |index: usize| -> Result<AltupLayer> {
            let name = |part: &str| format!("blk.{index}.{part}");
            let rank = file
                .tensor(&name("laurel_l.weight"))
                .map_or(0, TensorInfo::rows);
            Ok(AltupLayer {
                router: whole(file, &name("altup_router"), streams, d)?,
                router_norm: vector(file, &name("altup_router_norm.weight"), d)?,
                predict: whole(
                    file,
                    &name("altup_predict_coef"),
                    streams * streams,
                    streams,
                )?,
                correct: whole(file, &name("altup_correct_coef"), streams, streams)?,
                correct_scale: vector(file, &name("altup_correct_scale.weight"), d)?,
                laurel_l: whole(file, &name("laurel_l"), rank, d)?,
                laurel_r: whole(file, &name("laurel_r"), d, rank)?,
                laurel_norm: vector(file, &name("laurel_post_norm.weight"), d)?,
            })
        };
        Ok(Altup {
            proj: each("altup_proj.weight")?,
            unembed: each("altup_unembd_proj.weight")?,
            layers: (0..config.n_layer).map(layer).collect::<Result<_>>()?,
        })
    }
}

/// What a block of Gemma 3n has on top of a usual one.
pub struct AltupLayer {
    /// Scores the streams for a token, from the active one.
    pub router: Linear,
    pub router_norm: Vec<f32>,
    /// From those scores to how every stream predicts every other.
    pub predict: Linear,
    /// From those scores to how far each prediction is corrected.
    pub correct: Linear,
    /// What the active stream is scaled by before it gates the per-layer
    /// input.
    pub correct_scale: Vec<f32>,
    /// The low-rank residual beside attention, down and up.
    pub laurel_l: Linear,
    pub laurel_r: Linear,
    pub laurel_norm: Vec<f32>,
}

/// What an embedding or reranking model applies to its pooled output.
pub struct Head {
    /// Projections, one after the other (EmbeddingGemma).
    pub dense: Vec<Linear>,
    /// What a reranker's output goes through before the scores: a projection,
    /// GELU and a norm (ModernBERT). It is then the average of all tokens'.
    pub prediction: Option<(Linear, Norm)>,
    /// A reranker's scores.
    pub classifier: Option<Linear>,
}

impl Head {
    fn bind(file: &Gguf, d: usize) -> Result<Head> {
        // The widths come from the tensors.
        let mut width = d;
        let mut next = |name: &str| -> Result<Option<Linear>> {
            let Some(tensor) = file.tensor(&format!("{name}.weight")) else {
                return Ok(None);
            };
            let linear = whole(file, name, tensor.rows(), width)?;
            width = linear.rows;
            Ok(Some(linear))
        };
        let dense = [next("dense_2")?, next("dense_3")?];
        let prediction = match next("cls")? {
            Some(linear) => {
                let mut norm = norm(file, "cls.norm", d)?;
                norm.bias.resize(d, 0.0);
                Some((linear, norm))
            }
            None => None,
        };
        Ok(Head {
            dense: dense.into_iter().flatten().collect(),
            prediction,
            classifier: next("cls.output")?,
        })
    }
}

/// Token embeddings that give every layer its own extra input (Gemma 4).
pub struct PerLayerInputs {
    /// One row per token: every layer's slice side by side.
    pub token_embd: Matrix,
    /// Projects the main embedding to the same shape.
    pub model_proj: Linear,
    /// Normalizes each layer's slice of that projection.
    pub proj_norm: Vec<f32>,
}

/// All weights of a model.
pub struct Weights {
    /// Token embeddings, one row per token.
    pub token_embd: Matrix,
    /// The output projection. The same matrix as `token_embd` when the
    /// model ties them.
    pub output: Linear,
    pub output_norm: Norm,
    /// A learned vector per position, added to the embeddings (GPT-2).
    pub positions: Option<Matrix>,
    /// What an embedding model applies to its pooled output.
    pub head: Head,
    /// Per-frequency divisors for rotary angles, when the model has them.
    pub rope_factors: Option<Vec<f32>>,
    /// The divisors a LongRoPE model uses past its original context. Its
    /// short ones are in `rope_factors`.
    pub rope_factors_long: Option<Vec<f32>>,
    pub layers: Vec<Layer>,
    pub per_layer_inputs: Option<PerLayerInputs>,
    /// The residual streams of Gemma 3n.
    pub altup: Option<Altup>,
    /// Weight and bias of a layer norm of the token embeddings (RWKV).
    pub embd_norm: Option<(Vec<f32>, Vec<f32>)>,
    /// Everything else of an Inkling model, whose blocks are bound by
    /// `inkling.rs`. `layers` is empty then.
    pub inkling: Option<InklingWeights>,
}

impl Weights {
    /// Binds every tensor the configuration calls for. Fills in each
    /// layer's `n_ff` when the metadata left it out.
    pub fn bind(file: &Gguf, config: &mut Config) -> Result<Weights> {
        let d = config.n_embd;

        // Inkling pads its embedding and output matrices past the
        // vocabulary. Only the rows of real tokens are read.
        let vocab_rows = config
            .inkling
            .map_or(config.n_vocab, |inkling| inkling.n_vocab_padded);
        let token_embd = matrix(file, "token_embd.weight", vocab_rows, d)?;
        let output_matrix = match file.tensor("output.weight") {
            Some(_) => matrix(file, "output.weight", vocab_rows, d)?,
            None => token_embd,
        };
        let output = Linear {
            matrix: output_matrix,
            first_row: 0,
            rows: config.n_vocab,
            bias: optional_vector(file, "output.bias", config.n_vocab)?,
        };
        // LFM2 files name the final norm after the embeddings, and NeoBERT's
        // after the encoder.
        let output_norm = match file.tensor("output_norm.weight") {
            None if file.tensor("enc.output_norm.weight").is_some() => {
                norm(file, "enc.output_norm", d)?
            }
            None if config.learned_gains => norm(file, "token_embd_norm", d)?,
            None => Norm::default(),
            Some(_) => norm(file, "output_norm", d)?,
        };
        let positions = match config.learned_positions {
            true => Some(matrix(file, "position_embd.weight", config.n_ctx_train, d)?),
            false => None,
        };
        let head = Head::bind(file, d)?;
        if config.inkling.is_some() {
            let inkling = super::inkling::bind(file, config)?;
            return Ok(Weights {
                token_embd,
                output,
                output_norm,
                positions,
                head,
                rope_factors: None,
                rope_factors_long: None,
                layers: Vec::new(),
                per_layer_inputs: None,
                altup: None,
                embd_norm: None,
                inkling: Some(inkling),
            });
        }
        // One table of rotary divisors serves every layer that uses one, so
        // those layers must rotate the same number of elements.
        let mut rotating = config.layers.iter().filter(|layer| {
            layer.mixer == Mixer::Attention && layer.rope_factors && layer.rope_dims > 0
        });
        let rope_factors = match rotating.next() {
            Some(first) if file.tensor("rope_freqs.weight").is_some() => {
                if rotating.any(|layer| layer.rope_dims != first.rope_dims) {
                    return Err(Error::unsupported(
                        "rotary divisors for layers that rotate different widths",
                    ));
                }
                optional_vector(file, "rope_freqs.weight", first.rope_dims / 2)?
            }
            _ => None,
        };
        // LongRoPE (Phi-3) stores short and long divisors under other names.
        let rotated = config
            .layers
            .iter()
            .find(|layer| layer.mixer == Mixer::Attention)
            .map_or(0, |layer| layer.rope_dims / 2);
        let rope_factors = match rope_factors {
            Some(factors) => Some(factors),
            None => optional_vector(file, "rope_factors_short.weight", rotated)?,
        };
        let rope_factors_long = optional_vector(file, "rope_factors_long.weight", rotated)?;

        let per_layer = config.per_layer_embd;
        let per_layer_inputs = if per_layer > 0 {
            let width = per_layer * config.n_layer;
            Some(PerLayerInputs {
                token_embd: matrix(file, "per_layer_token_embd.weight", config.n_vocab, width)?,
                model_proj: whole(file, "per_layer_model_proj", width, d)?,
                proj_norm: vector(file, "per_layer_proj_norm.weight", per_layer)?,
            })
        } else {
            None
        };
        // RWKV normalizes the embeddings, and so does ModernBERT.
        let embd_norm = if config.rwkv.is_some() || config.embedding_norm {
            let bias = optional_vector(file, "token_embd_norm.bias", d)?;
            Some((
                vector(file, "token_embd_norm.weight", d)?,
                bias.unwrap_or_else(|| vec![0.0; d]),
            ))
        } else {
            None
        };

        let mut layers = Vec::with_capacity(config.n_layer);
        for (index, spec) in config.layers.iter_mut().enumerate() {
            let name = |part: &str| format!("blk.{index}.{part}");
            let layer_whole =
                |part: &str, rows: usize, cols: usize| whole(file, &name(part), rows, cols);

            let mixer = match spec.mixer {
                Mixer::Attention if config.mla.is_some() => {
                    let shape = config
                        .mla
                        .expect("the arm requires a latent attention shape");
                    MixerWeights::Mla(mla(file, index, d, spec, &shape)?)
                }
                Mixer::Attention => {
                    let (q_dim, kv_dim) = (spec.q_dim(), spec.kv_dim());
                    let owns_kv = spec.owns_kv();
                    // Query, key and value are separate tensors or one fused
                    // tensor. A layer that reads another layer's cache has
                    // only a query.
                    let (q, kv) = if file.tensor(&name("attn_qkv.weight")).is_some() {
                        let fused = matrix(file, &name("attn_qkv.weight"), q_dim + 2 * kv_dim, d)?;
                        let bias =
                            optional_vector(file, &name("attn_qkv.bias"), q_dim + 2 * kv_dim)?;
                        let part = |first_row: usize, rows: usize| Linear {
                            matrix: fused,
                            first_row,
                            rows,
                            bias: bias
                                .as_ref()
                                .map(|b| b[first_row..first_row + rows].to_vec()),
                        };
                        (
                            part(0, q_dim),
                            Some((part(q_dim, kv_dim), Some(part(q_dim + kv_dim, kv_dim)))),
                        )
                    } else {
                        // With a gate for every output, each head's gate
                        // rows follow its query rows.
                        let gated = file
                            .tensor(&name("attn_q.weight"))
                            .is_some_and(|tensor| tensor.rows() == 2 * q_dim);
                        let q_rows = if gated { 2 * q_dim } else { q_dim };
                        let q = layer_whole("attn_q", q_rows, d)?;
                        let kv = if owns_kv {
                            let k = layer_whole("attn_k", kv_dim, d)?;
                            // Gemma 4 may leave out the values, and then the
                            // keys serve as values.
                            let v = match file.tensor(&name("attn_v.weight")) {
                                None if config.value_norm => None,
                                _ => Some(layer_whole("attn_v", kv_dim, d)?),
                            };
                            Some((k, v))
                        } else {
                            None
                        };
                        (q, kv)
                    };
                    let unit_qk = config.unit_qk && spec.rope_dims > 0;
                    // Norms of queries and keys are RMS norms here.
                    if config.layer_norm && file.tensor(&name("attn_q_norm.weight")).is_some() {
                        return Err(Error::unsupported("LayerNorm of queries and keys"));
                    }
                    MixerWeights::Attention(AttentionWeights {
                        q,
                        kv: if owns_kv { kv } else { None },
                        q_norm: match unit_qk {
                            true => Some(vec![1.0; spec.head_dim]),
                            false => {
                                let part = name("attn_q_norm.weight");
                                head_norm(file, &part, spec.head_dim, q_dim)?
                            }
                        },
                        k_norm: match unit_qk {
                            true => Some(vec![1.0; spec.head_dim]),
                            false => {
                                let part = name("attn_k_norm.weight");
                                head_norm(file, &part, spec.head_dim, kv_dim)?
                            }
                        },
                        gate: match file.tensor(&name("attn_gate.weight")) {
                            Some(tensor) if tensor.rows() == q_dim => {
                                Some(layer_whole("attn_gate", q_dim, d)?)
                            }
                            Some(_) => Some(layer_whole("attn_gate", spec.n_head, d)?),
                            None => None,
                        },
                        sub_norm: optional_vector(file, &name("attn_sub_norm.weight"), q_dim)?,
                        sinks: optional_vector(file, &name("attn_sinks.weight"), spec.n_head)?,
                        out: layer_whole("attn_output", d, q_dim)?,
                    })
                }
                Mixer::ShortConv => {
                    let taps = config.conv_kernel;
                    let kernel = taps_first(file, &name("shortconv.conv.weight"), taps, d)?;
                    let in_proj = layer_whole("shortconv.in_proj", 3 * d, d)?;
                    let part = |index: usize| Linear {
                        matrix: in_proj.matrix,
                        first_row: index * d,
                        rows: d,
                        bias: in_proj
                            .bias
                            .as_ref()
                            .map(|bias| bias[index * d..(index + 1) * d].to_vec()),
                    };
                    MixerWeights::ShortConv(ConvWeights {
                        b: part(0),
                        c: part(1),
                        x: part(2),
                        kernel,
                        out_proj: layer_whole("shortconv.out_proj", d, d)?,
                    })
                }
                Mixer::Mamba(ssm) => MixerWeights::Mamba(Box::new(mamba(file, index, d, &ssm)?)),
                Mixer::DeltaNet(shape) => {
                    MixerWeights::Delta(Box::new(delta_net(file, index, d, &shape)?))
                }
                Mixer::Rwkv6 | Mixer::Rwkv7 => {
                    MixerWeights::Rwkv(Box::new(time_mix(file, index, spec.mixer, d)?))
                }
                Mixer::None => MixerWeights::None,
            };
            let beside = match spec.beside {
                Some(ssm) => Some(Box::new(mamba(file, index, d, &ssm)?)),
                None => None,
            };

            // Mamba and Mamba 2 blocks are their mixer alone, and so are most
            // of Nemotron-H's. Granite 4.0 H gives its Mamba blocks a
            // feed-forward network.
            let alone = matches!(spec.mixer, Mixer::Mamba(_)) || config.halves;
            let bare = match spec.mixer {
                Mixer::None => false,
                _ => alone && file.tensor(&name("ffn_norm.weight")).is_none(),
            };
            let ffn = match &config.routing {
                _ if bare => FeedForward::None,
                // RWKV blocks end with a channel mix.
                _ if matches!(spec.mixer, Mixer::Rwkv6 | Mixer::Rwkv7) => {
                    let mix = channel_mix(file, index, d, spec.mixer)?;
                    spec.n_ff = mix.key.rows;
                    FeedForward::ChannelMix(Box::new(mix))
                }
                Some(routing) if file.tensor(&name("ffn_gate_inp.weight")).is_some() => {
                    let experts = experts(file, index, d, routing.count, config.ungated)?;
                    spec.n_ff_expert = experts.up.rows;
                    spec.n_ff = experts
                        .shared
                        .as_ref()
                        .map_or(0, |(shared, _)| shared.down.matrix.cols);
                    FeedForward::Experts(Box::new(experts))
                }
                _ => {
                    if spec.n_ff == 0 {
                        spec.n_ff = file
                            .tensor(&name("ffn_down.weight"))
                            .map(TensorInfo::cols)
                            .ok_or_else(|| {
                                Error::format(format!(
                                    "missing tensor: {}",
                                    name("ffn_down.weight")
                                ))
                            })?;
                    }
                    let sizes = [d, spec.n_ff];
                    let network = dense(file, &name("ffn"), "", sizes, config.ungated)?;
                    FeedForward::Dense(Box::new(network))
                }
            };

            let per_layer_weights = if per_layer > 0 {
                Some(PerLayerWeights {
                    gate: layer_whole("inp_gate", per_layer, d)?,
                    proj: layer_whole("proj", d, per_layer)?,
                    post_norm: vector(file, &name("post_norm.weight"), d)?,
                })
            } else {
                None
            };

            // RWKV's layer norms always have biases.
            if matches!(spec.mixer, Mixer::Rwkv6 | Mixer::Rwkv7) {
                for part in [config.attn_norm, config.ffn_norm] {
                    vector(file, &name(&format!("{part}.bias")), d)?;
                }
            }
            // Mamba blocks without a feed-forward network, and blocks that
            // run both halves side by side on one norm (Phi-2), have no norm
            // before it. A norm after attention is of its output, unless the
            // feed-forward norm goes by that name (gpt-oss).
            let part_norm = |part: &str| -> Result<Norm> {
                match config.learned_gains {
                    true => norm(file, &name(part), d),
                    false => Ok(Norm::default()),
                }
            };
            // A block that is its feed-forward network alone has one norm,
            // under the usual name of the first.
            let ffn_norm = match spec.mixer {
                Mixer::None => config.attn_norm,
                _ => config.ffn_norm,
            };
            let ffn_tensor = gains(file, &name(ffn_norm));
            let shares = config.parallel && file.tensor(&ffn_tensor).is_none();
            let ffn_norm = if bare || shares || !config.pre_norms {
                None
            } else {
                Some(part_norm(ffn_norm)?)
            };
            let attn_post_norm = if config.ffn_norm == "post_attention_norm" {
                None
            } else {
                optional_vector(file, &gains(file, &name("post_attention_norm")), d)?
            };
            layers.push(Layer {
                attn_norm: match config.pre_norms && spec.mixer != Mixer::None {
                    // The norm of the embeddings may be all the first block
                    // has.
                    true if config.embedding_norm
                        && file.tensor(&gains(file, &name(config.attn_norm))).is_none() =>
                    {
                        None
                    }
                    true => Some(part_norm(config.attn_norm)?),
                    false => None,
                },
                mixer,
                beside,
                attn_post_norm,
                ffn_norm,
                ffn,
                ffn_post_norm: optional_vector(file, &gains(file, &name("post_ffw_norm")), d)?,
                per_layer: per_layer_weights,
                output_scale: optional_vector(file, &name("layer_output_scale.weight"), 1)?
                    .map(|scale| scale[0]),
            });
        }
        Ok(Weights {
            token_embd,
            output,
            output_norm,
            positions,
            head,
            rope_factors,
            rope_factors_long,
            layers,
            per_layer_inputs,
            altup: match config.altup {
                true => Some(Altup::bind(file, config)?),
                false => None,
            },
            embd_norm,
            inkling: None,
        })
    }
}

impl Weights {
    /// The decoder weights of an encoder model, which has none: only its
    /// token embeddings, shared with the encoder.
    pub(super) fn for_encoder(token_embd: Matrix) -> Weights {
        Weights {
            token_embd,
            output: Linear {
                matrix: token_embd,
                first_row: 0,
                rows: token_embd.rows,
                bias: None,
            },
            output_norm: Norm::default(),
            positions: None,
            head: Head {
                prediction: None,
                dense: Vec::new(),
                classifier: None,
            },
            rope_factors: None,
            rope_factors_long: None,
            layers: Vec::new(),
            per_layer_inputs: None,
            altup: None,
            embd_norm: None,
            inkling: None,
        }
    }
}

/// Binds the time mixing of RWKV block `index`.
fn time_mix(file: &Gguf, index: usize, mixer: Mixer, d: usize) -> Result<TimeMix> {
    let name = |part: &str| format!("blk.{index}.{part}");
    let square = |part: &str| whole(file, &name(part), d, d);
    let version = if mixer == Mixer::Rwkv6 {
        TimeMixVersion::V6(time_mix6(file, index, d)?)
    } else {
        TimeMixVersion::V7(time_mix7(file, index, d)?)
    };
    Ok(TimeMix {
        receptance: square("time_mix_receptance")?,
        key: square("time_mix_key")?,
        value: square("time_mix_value")?,
        output: square("time_mix_output")?,
        head_norm: (
            vector(file, &name("time_mix_ln.weight"), d)?,
            vector(file, &name("time_mix_ln.bias"), d)?,
        ),
        version,
    })
}

/// Binds the parts of RWKV-6's time mixing in block `index`.
fn time_mix6(file: &Gguf, index: usize, d: usize) -> Result<TimeMix6> {
    let name = |part: &str| format!("blk.{index}.{part}");
    // The low-rank map of the token shift: five parts of the same rank.
    let mix_down = from_width(file, &name("time_mix_w1"), d)?;
    if mix_down.rows % 5 != 0 {
        return Err(Error::format(format!(
            "{} cannot split into five parts",
            name("time_mix_w1.weight")
        )));
    }
    let rank = mix_down.rows / 5;
    let up = stacked(file, &name("time_mix_w2.weight"), 5, d, rank)?;
    let mix_up = std::array::from_fn(|part| Linear {
        matrix: up,
        first_row: part * d,
        rows: d,
        bias: None,
    });
    // Newer files store the five learned amounts as one tensor.
    let lerp = match file.tensor(&name("time_mix_lerp_fused.weight")) {
        Some(_) => vector(file, &name("time_mix_lerp_fused.weight"), 5 * d)?,
        None => {
            let mut fused = Vec::with_capacity(5 * d);
            for part in ["w", "k", "v", "r", "g"] {
                fused.extend(vector(
                    file,
                    &name(&format!("time_mix_lerp_{part}.weight")),
                    d,
                )?);
            }
            fused
        }
    };
    let decay_down = from_width(file, &name("time_mix_decay_w1"), d)?;
    Ok(TimeMix6 {
        lerp_x: vector(file, &name("time_mix_lerp_x.weight"), d)?,
        mix_down,
        mix_up,
        lerp,
        gate: whole(file, &name("time_mix_gate"), d, d)?,
        decay: vector(file, &name("time_mix_decay.weight"), d)?,
        decay_up: whole(file, &name("time_mix_decay_w2"), d, decay_down.rows)?,
        decay_down,
        first: vector(file, &name("time_mix_first.weight"), d)?,
    })
}

/// Binds the parts of RWKV-7's time mixing in block `index`. The first
/// block's files hold stand-ins for the value mix, which it does not use.
fn time_mix7(file: &Gguf, index: usize, d: usize) -> Result<TimeMix7> {
    let name = |part: &str| format!("blk.{index}.{part}");
    // A low-rank map: down to the rank the file has, then back up to `d`.
    let low_rank = |letter: &str| -> Result<(Linear, Linear)> {
        let down = from_width(file, &name(&format!("time_mix_{letter}1")), d)?;
        let up = whole(file, &name(&format!("time_mix_{letter}2")), d, down.rows)?;
        Ok((down, up))
    };
    let base = |letter: &str| vector(file, &name(&format!("time_mix_{letter}0.weight")), d);
    let (w1, w2) = low_rank("w")?;
    let (a1, a2) = low_rank("a")?;
    let (g1, g2) = low_rank("g")?;
    let value_mix = match index {
        0 => None,
        _ => {
            let (v1, v2) = low_rank("v")?;
            Some((base("v")?, v1, v2))
        }
    };
    Ok(TimeMix7 {
        lerp: vector(file, &name("time_mix_lerp_fused.weight"), 6 * d)?,
        w0: base("w")?,
        w1,
        w2,
        a0: base("a")?,
        a1,
        a2,
        value_mix,
        g1,
        g2,
        k_k: vector(file, &name("time_mix_k_k.weight"), d)?,
        k_a: vector(file, &name("time_mix_k_a.weight"), d)?,
        r_k: vector(file, &name("time_mix_r_k.weight"), d)?,
    })
}

/// Binds the matrix `{base}.weight` that maps `d` inputs to as many outputs
/// as the file has rows.
fn from_width(file: &Gguf, base: &str, d: usize) -> Result<Linear> {
    let name = format!("{base}.weight");
    let rows = file
        .tensor(&name)
        .map(TensorInfo::rows)
        .filter(|&rows| rows > 0)
        .ok_or_else(|| Error::format(format!("missing or empty tensor: {name}")))?;
    whole(file, base, rows, d)
}

/// Binds the channel mixing of RWKV block `index`.
fn channel_mix(file: &Gguf, index: usize, d: usize, mixer: Mixer) -> Result<ChannelMix> {
    let name = |part: &str| format!("blk.{index}.{part}");
    let key = from_width(file, &name("channel_mix_key"), d)?;
    let receptance = match mixer {
        Mixer::Rwkv6 => Some((
            vector(file, &name("channel_mix_lerp_r.weight"), d)?,
            whole(file, &name("channel_mix_receptance"), d, d)?,
        )),
        _ => None,
    };
    Ok(ChannelMix {
        lerp_k: vector(file, &name("channel_mix_lerp_k.weight"), d)?,
        value: whole(file, &name("channel_mix_value"), d, key.rows)?,
        key,
        receptance,
    })
}

/// Binds a feed-forward network of input and inner widths `[d, n_ff]`:
/// `{prefix}_gate{suffix}`, `{prefix}_up{suffix}` and
/// `{prefix}_down{suffix}`. The gate is its own tensor, or the first half of
/// a double-height up matrix, unless there is none.
fn dense(
    file: &Gguf,
    prefix: &str,
    suffix: &str,
    [d, n_ff]: [usize; 2],
    ungated: bool,
) -> Result<Dense> {
    let part = |role: &str| format!("{prefix}_{role}{suffix}");
    let (gate, up) = if ungated {
        (None, whole(file, &part("up"), n_ff, d)?)
    } else if file.tensor(&format!("{}.weight", part("gate"))).is_some() {
        (
            Some(whole(file, &part("gate"), n_ff, d)?),
            whole(file, &part("up"), n_ff, d)?,
        )
    } else {
        let fused = matrix(file, &format!("{}.weight", part("up")), 2 * n_ff, d)?;
        let half = |first_row: usize| Linear {
            matrix: fused,
            first_row,
            rows: n_ff,
            bias: None,
        };
        (Some(half(0)), half(n_ff))
    };
    // Older BitNet files keep a scale apart from each matrix.
    if file.tensor(&format!("{}.scale", part("up"))).is_some() {
        return Err(Error::unsupported("matrices with scales of their own"));
    }
    Ok(Dense {
        gate,
        up,
        down: whole(file, &part("down"), d, n_ff)?,
        sub_norm: optional_vector(file, &format!("{}.weight", part("sub_norm")), n_ff)?,
    })
}

/// Binds the experts of layer `index`, and its shared expert if it has one.
pub(super) fn experts(
    file: &Gguf,
    index: usize,
    d: usize,
    count: usize,
    ungated: bool,
) -> Result<Experts> {
    let name = |part: &str| format!("blk.{index}.{part}");
    let down = file.tensor(&name("ffn_down_exps.weight")).ok_or_else(|| {
        Error::format(format!("missing tensor: {}", name("ffn_down_exps.weight")))
    })?;
    let n_ff = down.cols();
    // Gate and up are separate tensors, or one with each expert's gate
    // rows followed by its up rows.
    let fused = file.tensor(&name("ffn_gate_up_exps.weight")).is_some();
    let scale = |part: &str| optional_vector(file, &name(part), count);
    let scales = if fused {
        let shared = scale("ffn_gate_up_exps.scale")?;
        [shared.clone(), shared, scale("ffn_down_exps.scale")?]
    } else {
        [
            scale("ffn_gate_exps.scale")?,
            scale("ffn_up_exps.scale")?,
            scale("ffn_down_exps.scale")?,
        ]
    };
    let (gate, up) = if fused {
        let fused = stacked(file, &name("ffn_gate_up_exps.weight"), count, 2 * n_ff, d)?;
        let half = |offset: usize| ExpertMatrix {
            matrix: fused,
            rows: n_ff,
            stride: 2 * n_ff,
            offset,
        };
        (Some(half(0)), half(n_ff))
    } else {
        let each = |part: &str| -> Result<ExpertMatrix> {
            Ok(ExpertMatrix {
                matrix: stacked(file, &name(part), count, n_ff, d)?,
                rows: n_ff,
                stride: n_ff,
                offset: 0,
            })
        };
        let gate = match ungated {
            true => None,
            false => Some(each("ffn_gate_exps.weight")?),
        };
        (gate, each("ffn_up_exps.weight")?)
    };
    let shared = match file.tensor(&name("ffn_down_shexp.weight")) {
        Some(tensor) => {
            let n_shared = tensor.cols();
            let gate = match file.tensor(&name("ffn_gate_inp_shexp.weight")) {
                Some(_) => Some(whole(file, &name("ffn_gate_inp_shexp"), 1, d)?),
                None => None,
            };
            let sizes = [d, n_shared];
            let network = dense(file, &name("ffn"), "_shexp", sizes, ungated)?;
            Some((network, gate))
        }
        None => None,
    };
    // Nemotron 3 Super runs its experts in a smaller space.
    if file.tensor(&name("ffn_latent_down.weight")).is_some() {
        return Err(Error::unsupported("experts in a latent space"));
    }
    let biases = if file.tensor(&name("ffn_down_exps.bias")).is_some() {
        Some([
            matrix(file, &name("ffn_gate_exps.bias"), count, n_ff)?,
            matrix(file, &name("ffn_up_exps.bias"), count, n_ff)?,
            matrix(file, &name("ffn_down_exps.bias"), count, d)?,
        ])
    } else {
        None
    };
    Ok(Experts {
        // The router's bias, when it has one, is added to every score.
        router: whole(file, &name("ffn_gate_inp"), count, d)?,
        choice_bias: optional_vector(file, &name("exp_probs_b.bias"), count)?,
        gate,
        up,
        biases,
        scales,
        down: ExpertMatrix {
            matrix: stacked(file, &name("ffn_down_exps.weight"), count, d, n_ff)?,
            rows: d,
            stride: d,
            offset: 0,
        },
        shared,
    })
}

/// Reads the kernel of a short convolution over `channels` channels. It is
/// stored channel by channel, and the convolution reads it tap by tap.
fn taps_first(file: &Gguf, name: &str, taps: usize, channels: usize) -> Result<Vec<f32>> {
    let stored = vector(file, name, taps * channels)?;
    let mut kernel = vec![0.0; taps * channels];
    for channel in 0..channels {
        for tap in 0..taps {
            kernel[tap * channels + channel] = stored[channel * taps + tap];
        }
    }
    Ok(kernel)
}

/// Binds the gated delta net of layer `index`. Its projections are separate
/// tensors, or fused in pairs: queries, keys and values with the output
/// gate, and betas with alphas.
fn delta_net(file: &Gguf, index: usize, d: usize, shape: &DeltaNet) -> Result<DeltaWeights> {
    let name = |part: &str| format!("blk.{index}.{part}");
    let (heads, value_dim, channels) = (shape.heads, shape.value_dim(), shape.conv_channels());
    let halves = |part: &str, first: usize, second: usize| -> Result<(Linear, Linear)> {
        let fused = matrix(file, &name(&format!("{part}.weight")), first + second, d)?;
        let rows = |first_row: usize, rows: usize| Linear {
            matrix: fused,
            first_row,
            rows,
            bias: None,
        };
        Ok((rows(0, first), rows(first, second)))
    };
    let has = |part: &str| file.tensor(&name(part)).is_some();
    let (qkv, z) = if has("attn_qkv_gate.weight") {
        halves("attn_qkv_gate", channels, value_dim)?
    } else {
        (
            whole(file, &name("attn_qkv"), channels, d)?,
            whole(file, &name("attn_gate"), value_dim, d)?,
        )
    };
    let gates = if has("ssm_ba.weight") {
        DeltaGates::Grouped(whole(file, &name("ssm_ba"), 2 * heads, d)?)
    } else if has("ssm_beta_alpha.weight") {
        let (beta, alpha) = halves("ssm_beta_alpha", heads, heads)?;
        DeltaGates::Apart(beta, alpha)
    } else {
        DeltaGates::Apart(
            whole(file, &name("ssm_beta"), heads, d)?,
            whole(file, &name("ssm_alpha"), heads, d)?,
        )
    };
    Ok(DeltaWeights {
        qkv,
        z,
        gates,
        alpha_bias: vector(file, &name("ssm_dt.bias"), heads)?,
        rates: vector(file, &name("ssm_a"), heads)?,
        conv: taps_first(
            file,
            &name("ssm_conv1d.weight"),
            shape.conv_kernel,
            channels,
        )?,
        conv_bias: vec![0.0; channels],
        norm: vector(file, &name("ssm_norm.weight"), shape.width)?,
        out: whole(file, &name("ssm_out"), d, value_dim)?,
    })
}

/// Binds the Mamba block of layer `index`. The input projection is split
/// the way llama.cpp reads it: the signal, then the gate, in Mamba 1. The
/// gate, then the signal with B and C, then the time steps, in Mamba 2.
fn mamba(file: &Gguf, index: usize, d: usize, ssm: &Ssm) -> Result<MambaWeights> {
    let name = |part: &str| format!("blk.{index}.{part}");
    let (inner, state, heads, taps) = (ssm.inner, ssm.state, ssm.heads(), ssm.conv_kernel);
    let channels = ssm.conv_channels();
    let rows_of = |matrix: Matrix, first_row: usize, rows: usize| Linear {
        matrix,
        first_row,
        rows,
        bias: None,
    };

    let conv = taps_first(file, &name("ssm_conv1d.weight"), taps, channels)?;
    let conv_bias = optional_vector(file, &name("ssm_conv1d.bias"), channels)?
        .unwrap_or_else(|| vec![0.0; channels]);
    let out = whole(file, &name("ssm_out"), d, inner)?;

    if ssm.mamba2 {
        let in_proj = matrix(file, &name("ssm_in.weight"), inner + channels + heads, d)?;
        let mut dt = rows_of(in_proj, inner + channels, heads);
        dt.bias = Some(vector(file, &name("ssm_dt.bias"), heads)?);
        return Ok(MambaWeights {
            z: rows_of(in_proj, 0, inner),
            x: rows_of(in_proj, inner, channels),
            conv,
            conv_bias,
            low_rank: None,
            dt,
            a: vector(file, &name("ssm_a"), heads)?,
            d: vector(file, &name("ssm_d"), heads)?,
            norm: optional_vector(file, &name("ssm_norm.weight"), inner)?,
            out,
        });
    }
    let in_proj = matrix(file, &name("ssm_in.weight"), 2 * inner, d)?;
    let rank = ssm.dt_rank;
    let x_proj = matrix(file, &name("ssm_x.weight"), rank + 2 * state, inner)?;
    // Stored channel by channel. The scan reads them element by element.
    let stored = vector(file, &name("ssm_a"), inner * state)?;
    let mut a = vec![0.0; inner * state];
    for channel in 0..inner {
        for element in 0..state {
            a[element * inner + channel] = stored[channel * state + element];
        }
    }
    Ok(MambaWeights {
        z: rows_of(in_proj, inner, inner),
        x: rows_of(in_proj, 0, inner),
        conv,
        conv_bias,
        low_rank: Some(LowRank {
            dt: rows_of(x_proj, 0, rank),
            b: rows_of(x_proj, rank, state),
            c: rows_of(x_proj, rank + state, state),
            gains: match file.tensor(&name("ssm_dt_norm.weight")) {
                Some(_) => Some([
                    vector(file, &name("ssm_dt_norm.weight"), rank)?,
                    vector(file, &name("ssm_b_norm.weight"), state)?,
                    vector(file, &name("ssm_c_norm.weight"), state)?,
                ]),
                None => None,
            },
        }),
        dt: whole(file, &name("ssm_dt"), inner, rank)?,
        a,
        d: vector(file, &name("ssm_d"), inner)?,
        norm: None,
        out,
    })
}

/// Binds the latent attention block of layer `index`.
///
/// Queries come from the hidden state directly (`attn_q`), or through a
/// compression (`attn_q_a`, its norm, `attn_q_b`). The up-projection from
/// the latent to every head's key and value is one tensor in older files
/// (`attn_kv_b`, each head's key rows then its value rows). Newer files
/// store its two halves apart, the key half transposed (`attn_k_b`,
/// `attn_v_b`). Both are bound where they lie, without copying.
fn mla(file: &Gguf, index: usize, d: usize, spec: &LayerSpec, shape: &Mla) -> Result<MlaWeights> {
    let name = |part: &str| format!("blk.{index}.{part}");
    let n_head = spec.n_head;
    let (rank, nope, value) = (shape.kv_rank, shape.nope_dims, shape.value_dims);
    let q_width = n_head * (nope + spec.rope_dims);
    let (q_a, q) = match file.tensor(&name("attn_q_a.weight")) {
        Some(tensor) => {
            let q_rank = tensor.rows();
            let q_a = whole(file, &name("attn_q_a"), q_rank, d)?;
            let norm = vector(file, &name("attn_q_a_norm.weight"), q_rank)?;
            let q = whole(file, &name("attn_q_b"), q_width, q_rank)?;
            (Some((q_a, norm)), q)
        }
        None => (None, whole(file, &name("attn_q"), q_width, d)?),
    };
    let (absorb, values) = if file.tensor(&name("attn_k_b.weight")).is_some() {
        let per_head = |part: &str, rows: usize, cols: usize| -> Result<HeadMatrix> {
            Ok(HeadMatrix {
                matrix: stacked(file, &name(part), n_head, rows, cols)?,
                rows,
                stride: rows,
                offset: 0,
            })
        };
        (
            Absorb::Rows(per_head("attn_k_b.weight", rank, nope)?),
            per_head("attn_v_b.weight", value, rank)?,
        )
    } else {
        let stride = nope + value;
        let both = matrix(file, &name("attn_kv_b.weight"), n_head * stride, rank)?;
        let half = |rows: usize, offset: usize| HeadMatrix {
            matrix: both,
            rows,
            stride,
            offset,
        };
        (Absorb::Columns(half(nope, 0)), half(value, nope))
    };
    Ok(MlaWeights {
        q_a,
        q,
        kv_a: whole(file, &name("attn_kv_a_mqa"), rank + spec.rope_dims, d)?,
        kv_a_norm: vector(file, &name("attn_kv_a_norm.weight"), rank)?,
        absorb,
        values,
        out: whole(file, &name("attn_output"), d, n_head * value)?,
    })
}

/// Binds a tensor that holds one `rows` by `cols` matrix per expert, as one
/// tall matrix.
fn stacked(file: &Gguf, name: &str, count: usize, rows: usize, cols: usize) -> Result<Matrix> {
    let (tensor, ty) = supported(file, name)?;
    if tensor.dims != [cols, rows, count] {
        return Err(Error::format(format!(
            "tensor {name} has shape {:?}, expected [{cols}, {rows}, {count}]",
            tensor.dims
        )));
    }
    let row_bytes = ty
        .row_bytes(cols)
        .ok_or_else(|| Error::format(format!("tensor {name} has a bad row size")))?;
    Ok(Matrix {
        ty,
        rows: rows * count,
        cols,
        offset: tensor.offset,
        row_bytes,
    })
}

/// Binds the whole matrix `{name}.weight`, with `{name}.bias` when there is
/// one.
pub(super) fn whole(file: &Gguf, name: &str, rows: usize, cols: usize) -> Result<Linear> {
    Ok(Linear {
        matrix: matrix(file, &format!("{name}.weight"), rows, cols)?,
        first_row: 0,
        rows,
        bias: optional_vector(file, &format!("{name}.bias"), rows)?,
    })
}

/// Looks up a tensor and requires a type this engine computes with.
fn supported<'a>(file: &'a Gguf, name: &str) -> Result<(&'a TensorInfo, TensorType)> {
    let tensor = file
        .tensor(name)
        .ok_or_else(|| Error::format(format!("missing tensor: {name}")))?;
    let ty = tensor.ty.ok_or_else(|| {
        Error::unsupported(format!(
            "tensor {name} uses the {} format",
            tensor.type_name()
        ))
    })?;
    Ok((tensor, ty))
}

/// Binds the matrix `name`, which must have exactly `rows` by `cols`
/// elements.
pub(super) fn matrix(file: &Gguf, name: &str, rows: usize, cols: usize) -> Result<Matrix> {
    let (tensor, ty) = supported(file, name)?;
    // A single row may be stored as a vector.
    let shape_ok = match tensor.dims.len() {
        1 => rows == 1 && tensor.dims[0] == cols,
        2 => tensor.cols() == cols && tensor.rows() == rows,
        _ => false,
    };
    if !shape_ok {
        return Err(Error::format(format!(
            "tensor {name} has shape {:?}, expected [{cols}, {rows}]",
            tensor.dims
        )));
    }
    // The file reader already checked that `cols` divides into whole blocks.
    let row_bytes = ty
        .row_bytes(cols)
        .ok_or_else(|| Error::format(format!("tensor {name} has a bad row size")))?;
    Ok(Matrix {
        ty,
        rows,
        cols,
        offset: tensor.offset,
        row_bytes,
    })
}

/// The tensor of a norm's gains: `{name}.weight`, or just `{name}` as the
/// files of some models have it (PLaMo 3, Falcon-H1).
fn gains(file: &Gguf, name: &str) -> String {
    match file.tensor(name) {
        Some(_) => name.to_string(),
        None => format!("{name}.weight"),
    }
}

/// Reads the norm `{name}.weight`, with `{name}.bias` when there is one.
fn norm(file: &Gguf, name: &str, len: usize) -> Result<Norm> {
    Ok(Norm {
        gain: vector(file, &gains(file, name), len)?,
        bias: optional_vector(file, &format!("{name}.bias"), len)?.unwrap_or_default(),
    })
}

/// Reads the vector `name` of `len` elements as f32. A tensor of any shape
/// with that many elements will do.
pub(super) fn vector(file: &Gguf, name: &str, len: usize) -> Result<Vec<f32>> {
    let (tensor, ty) = supported(file, name)?;
    if tensor.n_elements() != len {
        return Err(Error::format(format!(
            "tensor {name} has {} elements, expected {len}",
            tensor.n_elements()
        )));
    }
    let mut values = vec![0.0; len];
    dequantize_row(ty, file.tensor_data(tensor), &mut values);
    Ok(values)
}

/// A norm of queries or keys: one head wide, applied to each head, or as
/// wide as all heads together (OLMoE), applied to the whole vector.
fn head_norm(
    file: &Gguf,
    name: &str,
    head_dim: usize,
    all_heads: usize,
) -> Result<Option<Vec<f32>>> {
    match file.tensor(name) {
        Some(tensor) if tensor.n_elements() == all_heads => vector(file, name, all_heads).map(Some),
        _ => optional_vector(file, name, head_dim),
    }
}

/// Like [`vector`], for tensors a model may leave out.
pub(super) fn optional_vector(file: &Gguf, name: &str, len: usize) -> Result<Option<Vec<f32>>> {
    match file.tensor(name) {
        Some(_) => vector(file, name, len).map(Some),
        None => Ok(None),
    }
}
